#![no_std]
#![no_main]

use core::arch::global_asm;
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

/// Private advice + stack region: `[0x0020_0000, 0x0020_0100)` (64 words = 256 bytes).
/// - Words `0..4` (`0x0020_0000..0x0020_0010`): private advice bytes (`[i8/u8]`).
/// - Stack grows downward from `0x0020_0100`.
pub const ADVICE_BASE: u32 = 0x0020_0000;
pub const STACK_TOP: u32 = 0x0020_0100;

/// Public `.rodata` tag string (exercises `AUIPC` + `LBU` from non-zero `RAM` segment).
static TAG: &[u8; 4] = b"LVM!";

/// Public `.data` scratch buffer (exercises `SB`, `SH`, `LH`, `LHU`, `LB`, `LBU`).
#[no_mangle]
static mut SCRATCH: [u32; 2] = [0x1122_3344, 0x0000_0000];

global_asm!(
    ".section .text.start",
    ".globl _start",
    "_start:",
    "    li sp, 0x00200100",
    "    jal ra, rust_main",
    "    ecall",
);

/// Non-inlined helper forcing real `JAL` / `JALR` call & return instructions
/// and stack/register calling convention.
#[no_mangle]
#[inline(never)]
extern "C" fn mix_bytes(tag_b: u8, adv_s: i8, adv_u: u8, h_lo: u16, h_hi: i16) -> u32 {
    let mut acc = (tag_b as u32).wrapping_add(adv_u as u32);
    acc = acc.wrapping_add((adv_s as i32) as u32);
    acc = acc.wrapping_add(h_lo as u32);
    acc = acc.wrapping_add((h_hi as i32) as u32);
    acc
}

/// Entry called from `_start`. Returns checksum in `a0` (`x10`).
#[no_mangle]
#[inline(never)]
pub extern "C" fn rust_main() -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    unsafe {
        // Read `.rodata` bytes via pointer (`AUIPC` + `LBU`).
        let tag_ptr = TAG.as_ptr();
        while i < 4 {
            acc = acc.wrapping_add(read_volatile(tag_ptr.add(i)) as u32);
            i += 1;
        }

        // Read private advice bytes with both signed (`LB`) and unsigned (`LBU`).
        let adv_ptr = ADVICE_BASE as *const u8;
        let adv_s = read_volatile(adv_ptr.add(0) as *const i8);
        let adv_u = read_volatile(adv_ptr.add(1));

        // Sub-word stores & loads on `.data` buffer (`SB`, `SH`, `LH`, `LHU`).
        let scratch_ptr = core::ptr::addr_of_mut!(SCRATCH) as *mut u8;
        write_volatile(scratch_ptr.add(1), adv_u); // SB lane 1 of word 0
        let h_ptr = scratch_ptr.add(4) as *mut u16;
        write_volatile(h_ptr, 0x8005u16); // SH lo half of word 1
        write_volatile(h_ptr.add(1), 0xFFFEu16); // SH hi half of word 1

        let h_lo = read_volatile(h_ptr); // LHU
        let h_hi = read_volatile(h_ptr.add(1) as *const i16); // LH (-2)
        let b0 = read_volatile(scratch_ptr.add(0)); // LBU (0x44)
        let b1 = read_volatile(scratch_ptr.add(1)); // LBU (adv_u)

        acc = acc.wrapping_add(b0 as u32).wrapping_add(b1 as u32);
        acc = acc.wrapping_add(mix_bytes(read_volatile(tag_ptr), adv_s, adv_u, h_lo, h_hi));
    }
    acc
}

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}
