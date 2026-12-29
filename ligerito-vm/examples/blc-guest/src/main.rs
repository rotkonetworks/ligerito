//! SectorLambda 8-bit Binary Lambda Calculus (`Blc`) Krivine VM in `#![no_std]` RV32I Rust.
//!
//! Features:
//! - Iterative MSB-first BLC bit parser (`00 = ABS`, `01 = APP`, `1...0 = VAR`).
//! - Flat packed bytecode (`tag | (data << 8)` per `u32` word).
//! - Refcount-GC Krivine machine with bump + free-list closure allocation and iterative GC.
//! - Monadic 8-bit Church-list I/O (`BIT0 = λλ1`, `BIT1 = λλ0`, `NIL = λλ0`).
//!
//! Input ABI at `ADVICE_BASE = 0x0020_0000` (inside `[0x0020_0000, 0x0020_0400)`):
//! - `+0`: `u16 prog_bits` (informational bit count; parser stops at top-level term end)
//! - `+2`: `u16 stdin_len` (number of raw bytes following `prog_bytes`)
//! - `+4`: `u16 prog_bytes_len`
//! - `+6`: `u16 reserved`
//! - `+8`: `prog_bytes[0..prog_bytes_len]` followed immediately by `stdin_bytes[0..stdin_len]`
//!
//! Output ABI at `OUT_BUF = 0x0010_0000`:
//! - `OUT_BUF[0]`: `out_len` (`0..=32`)
//! - `OUT_BUF[1..9]`: up to 32 output bytes (little-endian words)
//! - Returns `out_len` in `a0` (`x10`), or `0xffff_xxxx` on error.

#![no_std]
#![no_main]

use core::arch::global_asm;
use core::panic::PanicInfo;
use core::ptr::{addr_of_mut, read_volatile, write_volatile};

const ADVICE_BASE: u32 = 0x0020_0000;
const MAX_TERMS: usize = 1280;
const MAX_CLOSURES: usize = 768;
const MAX_PARSE_STACK: usize = 64;
const MAX_GC_WORK: usize = 128;
const MAX_OUT_BYTES: usize = 32;

const TAG_ABS: u32 = 0;
const TAG_APP: u32 = 1;
const TAG_VAR: u32 = 2;
const TAG_NIL_HIT: u32 = 3;
const TAG_CONS_HIT: u32 = 4;
const TAG_B0_HIT: u32 = 5;
const TAG_B1_HIT: u32 = 6;

const ERR_PARSE: u32 = 0xffff_0001;
const ERR_TERMS: u32 = 0xffff_0002;
const ERR_CLOSURES: u32 = 0xffff_0003;
const ERR_GC_WORK: u32 = 0xffff_0004;

/// Output buffer pinned at exact address `0x0010_0000`: `[out_len, out_words[0..8]]`.
#[no_mangle]
#[link_section = ".data.outbuf"]
static mut OUT_BUF: [u32; 9] = [0; 9];

/// Flat packed bytecode arena: `tag | (data << 8)`.
static mut TERMS: [u32; MAX_TERMS] = [0; MAX_TERMS];
/// Closure pool: `[term, env, next, refs]`. Index `0` is `NULL`.
static mut CLOSURES: [[u16; 4]; MAX_CLOSURES] = [[0; 4]; MAX_CLOSURES];
static mut PARSE_STACK: [u16; MAX_PARSE_STACK] = [0; MAX_PARSE_STACK];
static mut GC_WORK: [u16; MAX_GC_WORK] = [0; MAX_GC_WORK];

struct Vm {
    term_count: u16,
    next_free: u16,
    free_head: u16,
    t_nil: u16,
    t_bit0: u16,
    t_bit1: u16,
    t_sent_nil: u16,
    t_sent_cons: u16,
    t_sent_b0: u16,
    t_sent_b1: u16,
    err: u32,
}

impl Vm {
    #[inline]
    unsafe fn emit(&mut self, tag: u32, data: u16) -> u16 {
        let idx = self.term_count as usize;
        if idx >= MAX_TERMS {
            self.err = ERR_TERMS;
            return 0;
        }
        (*addr_of_mut!(TERMS))[idx] = tag | ((data as u32) << 8);
        self.term_count += 1;
        idx as u16
    }

    #[inline]
    unsafe fn alloc_cl(&mut self, term: u16, env: u16, next: u16) -> u16 {
        let closures = &mut *addr_of_mut!(CLOSURES);
        let idx = if self.free_head != 0 {
            let i = self.free_head;
            self.free_head = closures[i as usize][2];
            i
        } else {
            let i = self.next_free as usize;
            if i >= MAX_CLOSURES {
                self.err = ERR_CLOSURES;
                return 0;
            }
            self.next_free += 1;
            i as u16
        };
        closures[idx as usize] = [term, env, next, 1];
        idx
    }

    #[inline]
    unsafe fn incref(&mut self, idx: u16) {
        if idx != 0 {
            let closures = &mut *addr_of_mut!(CLOSURES);
            closures[idx as usize][3] = closures[idx as usize][3].wrapping_add(1);
        }
    }

    unsafe fn decref(&mut self, root: u16) {
        if root == 0 {
            return;
        }
        let closures = &mut *addr_of_mut!(CLOSURES);
        let work = &mut *addr_of_mut!(GC_WORK);
        let mut sp = 0usize;
        work[sp] = root;
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let mut p = work[sp];
            while p != 0 {
                let c = &mut closures[p as usize];
                c[3] = c[3].wrapping_sub(1);
                if c[3] != 0 {
                    break;
                }
                let env = c[1];
                let nxt = c[2];
                c[2] = self.free_head;
                self.free_head = p;
                if nxt != 0 {
                    if sp >= MAX_GC_WORK {
                        self.err = ERR_GC_WORK;
                        return;
                    }
                    work[sp] = nxt;
                    sp += 1;
                }
                p = env;
            }
        }
    }

    unsafe fn parse_blc(&mut self, prog_ptr: *const u8, prog_bytes_len: usize) {
        let stack = &mut *addr_of_mut!(PARSE_STACK);
        let terms = &mut *addr_of_mut!(TERMS);
        let mut byte_pos = 0usize;
        let mut bit_pos = 0u8;
        let mut sp = 0usize;

        let mut next_bit = || -> u8 {
            if byte_pos >= prog_bytes_len {
                return 0;
            }
            let b = read_volatile(prog_ptr.add(byte_pos));
            let bit = (b >> (7 - bit_pos)) & 1;
            bit_pos += 1;
            if bit_pos == 8 {
                bit_pos = 0;
                byte_pos += 1;
            }
            bit
        };

        loop {
            if self.err != 0 {
                return;
            }
            let b1 = next_bit();
            if b1 == 0 {
                let b2 = next_bit();
                if b2 == 0 {
                    self.emit(TAG_ABS, 0);
                } else {
                    let app_idx = self.emit(TAG_APP, 0);
                    if sp >= MAX_PARSE_STACK {
                        self.err = ERR_PARSE;
                        return;
                    }
                    stack[sp] = app_idx;
                    sp += 1;
                }
            } else {
                let mut var_idx = 0u16;
                while next_bit() != 0 {
                    var_idx += 1;
                }
                self.emit(TAG_VAR, var_idx);
                if sp == 0 {
                    break;
                }
                sp -= 1;
                let app_idx = stack[sp] as usize;
                terms[app_idx] = TAG_APP | ((self.term_count as u32) << 8);
            }
        }
    }

    unsafe fn init_builtins(&mut self) {
        // NIL = λλ0
        self.t_nil = self.emit(TAG_ABS, 0);
        self.emit(TAG_ABS, 0);
        self.emit(TAG_VAR, 0);
        // BIT0 = λλ1 (true)
        self.t_bit0 = self.emit(TAG_ABS, 0);
        self.emit(TAG_ABS, 0);
        self.emit(TAG_VAR, 1);
        // BIT1 = λλ0 (false)
        self.t_bit1 = self.emit(TAG_ABS, 0);
        self.emit(TAG_ABS, 0);
        self.emit(TAG_VAR, 0);
        // Sentinels for driving lazy Church lists & bits
        self.t_sent_nil = self.emit(TAG_NIL_HIT, 0);
        self.t_sent_cons = self.emit(TAG_ABS, 0);
        self.emit(TAG_ABS, 0);
        self.emit(TAG_CONS_HIT, 0);
        self.t_sent_b0 = self.emit(TAG_B0_HIT, 0);
        self.t_sent_b1 = self.emit(TAG_B1_HIT, 0);
    }

    unsafe fn emit_cons(&mut self, head: u16, tail: u16) -> u16 {
        let root = self.emit(TAG_ABS, 0);
        self.emit(TAG_APP, tail);
        self.emit(TAG_APP, head);
        self.emit(TAG_VAR, 0);
        root
    }

    unsafe fn emit_byte(&mut self, b: u8) -> u16 {
        let mut cur = self.t_nil;
        let mut i = 0u8;
        while i < 8 {
            let bit = (b >> i) & 1;
            let h = if bit != 0 { self.t_bit1 } else { self.t_bit0 };
            cur = self.emit_cons(h, cur);
            i += 1;
        }
        cur
    }

    unsafe fn emit_stream(&mut self, ptr: *const u8, len: usize) -> u16 {
        let mut cur = self.t_nil;
        let mut i = len;
        while i > 0 {
            i -= 1;
            let b = read_volatile(ptr.add(i));
            let bt = self.emit_byte(b);
            cur = self.emit_cons(bt, cur);
        }
        cur
    }

    unsafe fn force_list(
        &mut self,
        mut ip: u16,
        mut env: u16,
        arg_term: u16,
        has_arg: bool,
    ) -> Option<((u16, u16), (u16, u16))> {
        let terms = &*addr_of_mut!(TERMS);
        let c_nil = self.alloc_cl(self.t_sent_nil, 0, 0);
        let mut cont = self.alloc_cl(self.t_sent_cons, 0, c_nil);
        if has_arg {
            cont = self.alloc_cl(arg_term, 0, cont);
        }
        if self.err != 0 {
            return None;
        }
        loop {
            let word = terms[ip as usize];
            let tag = word & 0xff;
            let data = (word >> 8) as u16;
            match tag {
                TAG_APP => {
                    self.incref(env);
                    cont = self.alloc_cl(data, env, cont);
                    if self.err != 0 {
                        return None;
                    }
                    ip += 1;
                }
                TAG_ABS => {
                    let closures = &mut *addr_of_mut!(CLOSURES);
                    let t = cont;
                    cont = closures[t as usize][2];
                    closures[t as usize][2] = env;
                    env = t;
                    ip += 1;
                }
                TAG_VAR => {
                    let closures = &*addr_of_mut!(CLOSURES);
                    let mut e = env;
                    let mut k = data;
                    while k > 0 {
                        e = closures[e as usize][2];
                        k -= 1;
                    }
                    ip = closures[e as usize][0];
                    let ne = closures[e as usize][1];
                    self.incref(ne);
                    self.decref(env);
                    env = ne;
                    if self.err != 0 {
                        return None;
                    }
                }
                TAG_NIL_HIT => {
                    self.decref(env);
                    self.decref(cont);
                    return None;
                }
                TAG_CONS_HIT => {
                    let closures = &*addr_of_mut!(CLOSURES);
                    let t_cl = closures[env as usize];
                    let h_cl = closures[t_cl[2] as usize];
                    let h = (h_cl[0], h_cl[1]);
                    let t = (t_cl[0], t_cl[1]);
                    self.incref(h.1);
                    self.incref(t.1);
                    self.decref(env);
                    self.decref(cont);
                    return Some((h, t));
                }
                _ => {
                    self.err = ERR_PARSE;
                    return None;
                }
            }
        }
    }

    unsafe fn force_bit(&mut self, mut ip: u16, mut env: u16) -> u8 {
        let terms = &*addr_of_mut!(TERMS);
        let c1 = self.alloc_cl(self.t_sent_b1, 0, 0);
        let mut cont = self.alloc_cl(self.t_sent_b0, 0, c1);
        if self.err != 0 {
            return 0;
        }
        loop {
            let word = terms[ip as usize];
            let tag = word & 0xff;
            let data = (word >> 8) as u16;
            match tag {
                TAG_APP => {
                    self.incref(env);
                    cont = self.alloc_cl(data, env, cont);
                    if self.err != 0 {
                        return 0;
                    }
                    ip += 1;
                }
                TAG_ABS => {
                    let closures = &mut *addr_of_mut!(CLOSURES);
                    let t = cont;
                    cont = closures[t as usize][2];
                    closures[t as usize][2] = env;
                    env = t;
                    ip += 1;
                }
                TAG_VAR => {
                    let closures = &*addr_of_mut!(CLOSURES);
                    let mut e = env;
                    let mut k = data;
                    while k > 0 {
                        e = closures[e as usize][2];
                        k -= 1;
                    }
                    ip = closures[e as usize][0];
                    let ne = closures[e as usize][1];
                    self.incref(ne);
                    self.decref(env);
                    env = ne;
                    if self.err != 0 {
                        return 0;
                    }
                }
                TAG_B0_HIT => {
                    self.decref(env);
                    self.decref(cont);
                    return 0;
                }
                TAG_B1_HIT => {
                    self.decref(env);
                    self.decref(cont);
                    return 1;
                }
                _ => {
                    self.err = ERR_PARSE;
                    return 0;
                }
            }
        }
    }
}

global_asm!(
    ".section .text.start",
    ".globl _start",
    "_start:",
    "    li sp, 0x00200400",
    "    jal ra, rust_main",
    "    ecall",
);

#[no_mangle]
#[inline(never)]
pub extern "C" fn rust_main() -> u32 {
    unsafe {
        let hdr0 = read_volatile(ADVICE_BASE as *const u32);
        let hdr1 = read_volatile((ADVICE_BASE + 4) as *const u32);
        let _prog_bits = (hdr0 & 0xffff) as usize;
        let stdin_len = (hdr0 >> 16) as usize;
        let prog_bytes_len = (hdr1 & 0xffff) as usize;
        let prog_ptr = (ADVICE_BASE + 8) as *const u8;
        let stdin_ptr = prog_ptr.add(prog_bytes_len);

        let mut vm = Vm {
            term_count: 0,
            next_free: 1,
            free_head: 0,
            t_nil: 0,
            t_bit0: 0,
            t_bit1: 0,
            t_sent_nil: 0,
            t_sent_cons: 0,
            t_sent_b0: 0,
            t_sent_b1: 0,
            err: 0,
        };

        vm.parse_blc(prog_ptr, prog_bytes_len);
        vm.init_builtins();
        let stream = vm.emit_stream(stdin_ptr, stdin_len);
        if vm.err != 0 {
            return vm.err;
        }

        let out_ptr = addr_of_mut!(OUT_BUF) as *mut u8;
        let mut out_len = 0usize;
        let mut res = vm.force_list(0, 0, stream, true);
        while let Some(((mut bt, mut be), (nt, ne))) = res {
            if vm.err != 0 {
                return vm.err;
            }
            let mut byte_val = 0u8;
            let mut bit_i = 0u8;
            let mut hit_nil = false;
            while bit_i < 8 {
                match vm.force_list(bt, be, 0, false) {
                    None => {
                        hit_nil = true;
                        break;
                    }
                    Some(((bit_t, bit_e), (nbt, nbe))) => {
                        let bit = vm.force_bit(bit_t, bit_e);
                        byte_val = (byte_val << 1) | bit;
                        bt = nbt;
                        be = nbe;
                    }
                }
                if vm.err != 0 {
                    return vm.err;
                }
                bit_i += 1;
            }
            if !hit_nil {
                vm.decref(be);
            }
            if out_len < MAX_OUT_BYTES {
                write_volatile(out_ptr.add(4 + out_len), byte_val);
                out_len += 1;
            }
            res = vm.force_list(nt, ne, 0, false);
        }
        if vm.err != 0 {
            return vm.err;
        }
        write_volatile(addr_of_mut!(OUT_BUF) as *mut u32, out_len as u32);
        out_len as u32
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}
