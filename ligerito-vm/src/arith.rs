//! RV32I 1-cycle constraint synthesis (Phase 1) and multiplicative offline memory checking
//! over `GF(2^128)` (Phase 2).
//!
//! Security notes:
//! - Additive LogUp is NEVER used in characteristic 2 (`1 + 1 = 0`).
//! - Phase 2 uses multiplicative grand products over `GF(2^128)` with post-`cm_1` Fiat-Shamir
//!   challenges `(alpha, beta, gamma)` and fingerprint `h(addr, val, ts) = addr + α·val + β·ts + γ`.
//! - Every instruction fetch is bound to the verifier's ROM `program.instrs` via an exact one-hot
//!   selector tied to `pc_bits`.
//! - Register file uses 3 strictly increasing timestamps per cycle (`3t+1`, `3t+2`, `3t+3`) so
//!   self-referencing instructions like `ADD x1, x1, x1` are sound with zero special cases.

use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};

use crate::cs::{fe, Cs, Lin, Var, ONE};
use crate::isa::{ExecutionTrace, Program, Statement, VmError};

// Legacy RV32I-only opcode selector width (RV32M uses the BitZ-native `bitz_vm` prover).
const NUM_RV32I_OPCODES: usize = 37;

// Opcode indices matching `isa::Instr::decode`.
const OP_ADD: usize = 0;
const OP_SUB: usize = 1;
const OP_XOR: usize = 2;
const OP_OR: usize = 3;
const OP_AND: usize = 4;
const OP_SLL: usize = 5;
const OP_SRL: usize = 6;
const OP_SRA: usize = 7;
const OP_SLT: usize = 8;
const OP_SLTU: usize = 9;
const OP_ADDI: usize = 10;
const OP_XORI: usize = 11;
const OP_ORI: usize = 12;
const OP_ANDI: usize = 13;
const OP_SLLI: usize = 14;
const OP_SRLI: usize = 15;
const OP_SRAI: usize = 16;
const OP_SLTI: usize = 17;
const OP_SLTIU: usize = 18;
const OP_LUI: usize = 19;
const OP_BEQ: usize = 20;
const OP_BNE: usize = 21;
const OP_BLT: usize = 22;
const OP_BGE: usize = 23;
const OP_BLTU: usize = 24;
const OP_BGEU: usize = 25;
const OP_JAL: usize = 26;
const OP_JALR: usize = 27;
const OP_LW: usize = 28;
const OP_SW: usize = 29;
const OP_HALT: usize = 30;
const OP_LB: usize = 31;
const OP_LH: usize = 32;
const OP_LBU: usize = 33;
const OP_LHU: usize = 34;
const OP_SB: usize = 35;
const OP_SH: usize = 36;

/// Per-cycle tuples exposed from Phase 1 to Phase 2 offline memory checking.
#[derive(Clone, Debug)]
pub struct CycleMemIo {
    pub cycle: usize,
    pub rs1_idx: Var,
    pub rs1_val: Var,
    pub rs1_prev_ts: Var,
    pub rs2_idx: Var,
    pub rs2_val: Var,
    pub rs2_prev_ts: Var,
    pub rd_idx: Var,
    pub rd_old_val: Var,
    pub rd_new_val: Var,
    pub rd_prev_ts: Var,
    pub mem_active: Var,
    pub mem_addr: Var,
    pub mem_old_val: Var,
    pub mem_new_val: Var,
    pub mem_prev_ts: Var,
}

/// Handles passed from [`synthesize_phase1`] into [`synthesize_phase2`].
#[derive(Clone, Debug)]
pub struct Phase1Io {
    pub cycles: Vec<CycleMemIo>,
    pub final_reg_ts: [Var; 32],
    pub advice_init: Vec<Var>,
    pub advice_final_val: Vec<Var>,
    pub advice_final_ts: Vec<Var>,
    pub pub_final_ram_ts: Vec<Var>,
}

/// Bit width sufficient to hold all register/RAM timestamps (`<= 3 * num_cycles + 3`).
pub fn ts_bit_width(num_cycles: usize) -> usize {
    let max_ts = (3usize.saturating_mul(num_cycles).saturating_add(4)) as u32;
    (max_ts.next_power_of_two().trailing_zeros() as usize).clamp(8, 32)
}

#[inline]
fn bit_of(v: u32, i: usize) -> bool {
    ((v >> i) & 1) == 1
}

/// Allocate `width` boolean variables representing `value` LSB-first.
fn alloc_bits_n(cs: &mut Cs, value: u32, width: usize) -> Vec<Var> {
    (0..width).map(|i| cs.alloc_bit(bit_of(value, i))).collect()
}

/// Pack two equal-length bit slices shifted left by `offset` bits into a single `Lin`.
fn pack_pair_shifted(a: &[Var], b: &[Var], offset: usize) -> Lin {
    let mut lin = Lin(Vec::with_capacity(a.len() + b.len()));
    for (i, &v) in a.iter().enumerate() {
        debug_assert!(offset + i < 128);
        lin.0.push((v, F::from(1u128 << (offset + i))));
    }
    for (i, &v) in b.iter().enumerate() {
        debug_assert!(offset + i < 128);
        lin.0.push((v, F::from(1u128 << (offset + i))));
    }
    lin
}

/// Enforce unsigned `bits < bound` via a ripple-borrow subtractor (1 constraint per bit).
fn enforce_lt_const(cs: &mut Cs, bits: &[Var], value: u32, bound: u32) {
    let mut borrow_val = false;
    let mut borrow_lin = Lin::zero();
    for (i, &a) in bits.iter().enumerate() {
        let b = bit_of(bound, i);
        let av = bit_of(value, i);
        let next_b = (!av && b) || ((!av || b) && borrow_val);
        let next_var = cs.alloc(if next_b { F::one() } else { F::zero() });
        if !b {
            // (a + 1) * borrow = next_var
            cs.constrain(
                Lin::var(a).add_const(F::one()),
                borrow_lin.clone(),
                Lin::var(next_var),
            );
        } else {
            // a * borrow = next_var + a + 1
            cs.constrain(
                Lin::var(a),
                borrow_lin.clone(),
                Lin::var(next_var).add_var(a).add_const(F::one()),
            );
        }
        borrow_val = next_b;
        borrow_lin = Lin::var(next_var);
    }
    // Require final borrow == 1 (i.e. value < bound).
    cs.enforce_eq(borrow_lin, Lin::constant(F::one()));
}

/// Compute boolean variable `le == 1` iff unsigned `bits <= bound` for ANY `bound in 0..=u32::MAX`.
/// Uses the same ripple-borrow transition initialized with `borrow_in = 1` (zero overflow even at `u32::MAX`).
fn alloc_le_const(cs: &mut Cs, bits: &[Var], value: u32, bound: u32) -> Var {
    let mut borrow_val = true;
    let mut borrow_lin = Lin::constant(F::one());
    for (i, &a) in bits.iter().enumerate() {
        let b = bit_of(bound, i);
        let av = bit_of(value, i);
        let next_b = (!av && b) || ((!av || b) && borrow_val);
        let next_var = cs.alloc(if next_b { F::one() } else { F::zero() });
        if !b {
            cs.constrain(
                Lin::var(a).add_const(F::one()),
                borrow_lin.clone(),
                Lin::var(next_var),
            );
        } else {
            cs.constrain(
                Lin::var(a),
                borrow_lin.clone(),
                Lin::var(next_var).add_var(a).add_const(F::one()),
            );
        }
        borrow_val = next_b;
        borrow_lin = Lin::var(next_var);
    }
    match borrow_lin.0.as_slice() {
        &[(v, _)] => v,
        _ => unreachable!(),
    }
}

/// Add a 2-bit unsigned value `(b0, b1)` to a 32-bit unsigned integer `a_bits`, returning `(sum_bits, carry_out)`.
fn ripple_add_2bit(
    cs: &mut Cs,
    a_bits: &[Var; 32],
    a_val: u32,
    b0: Var,
    b0_val: bool,
    b1: Var,
    b1_val: bool,
) -> ([Var; 32], Var) {
    let mut sum_bits = [0usize; 32];
    // Bit 0: half-adder (a0 + b0)
    let a0 = bit_of(a_val, 0);
    let s0 = cs.alloc(if a0 ^ b0_val { F::one() } else { F::zero() });
    cs.enforce_eq(Lin::var(s0), Lin::var(a_bits[0]).add_var(b0));
    sum_bits[0] = s0;
    let c1_val = a0 && b0_val;
    let c1 = cs.mul(Lin::var(a_bits[0]), Lin::var(b0));

    // Bit 1: full-adder (a1 + b1 + c1)
    let a1 = bit_of(a_val, 1);
    let s1 = cs.alloc(if a1 ^ b1_val ^ c1_val { F::one() } else { F::zero() });
    cs.enforce_eq(
        Lin::var(s1),
        Lin::var(a_bits[1]).add_var(b1).add_var(c1),
    );
    sum_bits[1] = s1;
    let mut c_val = (a1 && b1_val) || (c1_val && (a1 ^ b1_val));
    let mut c_var = cs.alloc(if c_val { F::one() } else { F::zero() });
    cs.constrain(
        Lin::var(a_bits[1]).add_var(c1),
        Lin::var(b1).add_var(c1),
        Lin::var(c_var).add_var(c1),
    );

    // Bits 2..32: half-adders (a_i + c_i)
    for i in 2..32 {
        let ai = bit_of(a_val, i);
        let si = cs.alloc(if ai ^ c_val { F::one() } else { F::zero() });
        cs.enforce_eq(Lin::var(si), Lin::var(a_bits[i]).add_var(c_var));
        sum_bits[i] = si;
        let next_c = ai && c_val;
        let next_var = cs.mul(Lin::var(a_bits[i]), Lin::var(c_var));
        c_val = next_c;
        c_var = next_var;
    }
    (sum_bits, c_var)
}

/// 32-bit ripple-carry adder/subtractor using 1 constraint per bit.
/// Returns `(sum_bits, carry_out_var)` representing `a + b_eff + c_in`.
fn ripple_add_sub(
    cs: &mut Cs,
    a_bits: &[Var; 32],
    a_val: u32,
    b_bits: &[Var; 32],
    b_val: u32,
    sub_lin: &Lin,
    is_sub: bool,
) -> ([Var; 32], Var) {
    let mut sum_bits = [0usize; 32];
    let mut c_val = is_sub;
    let mut c_lin = sub_lin.clone();
    for i in 0..32 {
        let av = bit_of(a_val, i);
        let bv = bit_of(b_val, i) ^ is_sub;
        let sv = av ^ bv ^ c_val;
        let next_c = (av && bv) || (c_val && (av ^ bv));

        let s_var = cs.alloc(if sv { F::one() } else { F::zero() });
        let mut b_eff = Lin(Vec::with_capacity(1 + sub_lin.0.len()));
        b_eff.0.push((b_bits[i], F::one()));
        b_eff.0.extend_from_slice(&sub_lin.0);
        // s = a + b_eff + c
        let mut s_rhs = Lin(Vec::with_capacity(1 + b_eff.0.len() + c_lin.0.len()));
        s_rhs.0.push((a_bits[i], F::one()));
        s_rhs.0.extend_from_slice(&b_eff.0);
        s_rhs.0.extend_from_slice(&c_lin.0);
        cs.enforce_eq(Lin::var(s_var), s_rhs);

        let nc_var = cs.alloc(if next_c { F::one() } else { F::zero() });
        // MAJ(a, b_eff, c) = (a + c) * (b_eff + c) + c
        let mut ac = Lin(Vec::with_capacity(1 + c_lin.0.len()));
        ac.0.push((a_bits[i], F::one()));
        ac.0.extend_from_slice(&c_lin.0);
        let mut bc = Lin(Vec::with_capacity(b_eff.0.len() + c_lin.0.len()));
        bc.0.extend_from_slice(&b_eff.0);
        bc.0.extend_from_slice(&c_lin.0);
        let mut ncc = Lin(Vec::with_capacity(1 + c_lin.0.len()));
        ncc.0.push((nc_var, F::one()));
        ncc.0.extend_from_slice(&c_lin.0);
        cs.constrain(ac, bc, ncc);

        sum_bits[i] = s_var;
        c_val = next_c;
        c_lin = Lin::var(nc_var);
    }
    let c_out = match c_lin.0.as_slice() {
        &[(v, _)] => v,
        _ => unreachable!(),
    };
    (sum_bits, c_out)
}

/// Pure 32-bit ripple-carry addition `a + b` (1 constraint/bit + 1 packed var).
fn ripple_add_32(cs: &mut Cs, a_bits: &[Var; 32], a_val: u32, b_bits: &[Var; 32], b_val: u32) -> [Var; 32] {
    let mut sum_bits = [0usize; 32];
    let mut c_val = false;
    let mut c_lin = Lin::zero();
    for i in 0..32 {
        let av = bit_of(a_val, i);
        let bv = bit_of(b_val, i);
        let sv = av ^ bv ^ c_val;
        let next_c = (av && bv) || (c_val && (av ^ bv));
        let s_var = cs.alloc(if sv { F::one() } else { F::zero() });
        let mut s_rhs = Lin(Vec::with_capacity(2 + c_lin.0.len()));
        s_rhs.0.push((a_bits[i], F::one()));
        s_rhs.0.push((b_bits[i], F::one()));
        s_rhs.0.extend_from_slice(&c_lin.0);
        cs.enforce_eq(Lin::var(s_var), s_rhs);
        let nc_var = cs.alloc(if next_c { F::one() } else { F::zero() });
        let mut ac = Lin(Vec::with_capacity(1 + c_lin.0.len()));
        ac.0.push((a_bits[i], F::one()));
        ac.0.extend_from_slice(&c_lin.0);
        let mut bc = Lin(Vec::with_capacity(1 + c_lin.0.len()));
        bc.0.push((b_bits[i], F::one()));
        bc.0.extend_from_slice(&c_lin.0);
        let mut ncc = Lin(Vec::with_capacity(1 + c_lin.0.len()));
        ncc.0.push((nc_var, F::one()));
        ncc.0.extend_from_slice(&c_lin.0);
        cs.constrain(ac, bc, ncc);
        sum_bits[i] = s_var;
        c_val = next_c;
        c_lin = Lin::var(nc_var);
    }
    sum_bits
}

/// Pure 32-bit ripple-carry increment by constant `4` (`pc + 4`).
fn ripple_add_const_4(cs: &mut Cs, a_bits: &[Var; 32], a_val: u32) -> [Var; 32] {
    let mut sum_bits = [0usize; 32];
    sum_bits[0] = a_bits[0];
    sum_bits[1] = a_bits[1];
    // Bit 2: a[2] + 1, carry_3 = a[2]
    let s2 = cs.alloc(if !bit_of(a_val, 2) { F::one() } else { F::zero() });
    cs.enforce_eq(Lin::var(s2), Lin::var(a_bits[2]).add_const(F::one()));
    sum_bits[2] = s2;

    let mut c_val = bit_of(a_val, 2);
    let mut c_var = a_bits[2];
    for i in 3..32 {
        let av = bit_of(a_val, i);
        let sv = av ^ c_val;
        let next_c = av && c_val;
        let s_var = cs.alloc(if sv { F::one() } else { F::zero() });
        cs.enforce_eq(Lin::var(s_var), Lin::var(a_bits[i]).add_var(c_var));
        let nc_var = cs.mul(Lin::var(a_bits[i]), Lin::var(c_var));
        sum_bits[i] = s_var;
        c_val = next_c;
        c_var = nc_var;
    }
    sum_bits
}

/// Allocate `is_zero ∈ {0, 1}` such that `is_zero == 1` iff `x == 0` (2 constraints).
fn alloc_is_zero(cs: &mut Cs, x: Var) -> Var {
    let xv = cs.values[x];
    let (is_z, inv_v) = if cs.witness_present {
        if xv == F::zero() {
            (F::one(), F::zero())
        } else {
            (F::zero(), xv.inv())
        }
    } else {
        (F::zero(), F::zero())
    };
    let is_zero = cs.alloc(is_z);
    let inv = cs.alloc(inv_v);
    // is_zero * x = 0
    cs.constrain(Lin::var(is_zero), Lin::var(x), Lin::zero());
    // x * inv = 1 + is_zero
    cs.constrain(Lin::var(x), Lin::var(inv), Lin::var(is_zero).add_const(F::one()));
    is_zero
}

/// Sum of one-hot opcode selectors (linear combination with coefficient 1 each).
#[inline]
fn op_sum(sel_op: &[Var; NUM_RV32I_OPCODES], ops: &[usize]) -> Lin {
    let mut l = Lin(Vec::with_capacity(ops.len()));
    for &op in ops {
        l.0.push((sel_op[op], F::one()));
    }
    l
}

/// Synthesize Phase 1 constraints for all `stmt.num_cycles` RV32I cycles.
pub fn synthesize_phase1(
    cs: &mut Cs,
    program: &Program,
    stmt: &Statement,
    trace: Option<&ExecutionTrace>,
) -> Result<Phase1Io, VmError> {
    if let Some(tr) = trace {
        if tr.cycles.len() != stmt.num_cycles {
            return Err(VmError::InvalidStatement(
                "trace cycle count mismatch".into(),
            ));
        }
    }
    let ts_bits = ts_bit_width(stmt.num_cycles);
    let num_prog = program.instrs.len();
    if program.instrs.iter().any(|ins| ins.is_muldiv()) {
        return Err(VmError::InvalidInstruction(
            "RV32M programs require prove_vm_bitz / verify_vm_bitz".into(),
        ));
    }
    let mut prev_next_pc_var: Option<Var> = None;
    let mut prev_gas_bits: Option<[Var; 32]> = None;
    let mut prev_halted_var: Option<Var> = None;
    let mut prev_oog_var: Option<Var> = None;
    let mut cycles_io = Vec::with_capacity(stmt.num_cycles);

    // Precompute encoded program words for ROM lookup.
    let rom_pcs: Vec<F> = (0..num_prog)
        .map(|i| fe((program.base_pc as u128) + (i as u128) * 4))
        .collect();
    let rom_words: Vec<F> = program.instrs.iter().map(|ins| fe(ins.encode_u128())).collect();

    for t in 0..stmt.num_cycles {
        let rec = trace.map(|tr| &tr.cycles[t]);
        if let Some(r) = rec {
            if r.instr.is_muldiv() {
                return Err(VmError::InvalidInstruction(
                    "RV32M instructions require the BitZ-native prover (prove_vm_bitz)".into(),
                ));
            }
        }

        // 1. PC and ROM fetch
        let pc_val = rec.map_or(program.entry_pc, |r| r.pc);
        let pc_bits = cs.alloc_u32_bits(pc_val);
        let pc_var = cs.alloc_packed_bits(&pc_bits);

        if let Some(p_next) = prev_next_pc_var {
            cs.enforce_eq(Lin::var(pc_var), Lin::var(p_next));
        } else {
            cs.enforce_eq(Lin::var(pc_var), Lin::constant(fe(program.entry_pc as u128)));
        }

        // Exact one-hot ROM selector tied to `pc_bits`.
        let pc_idx = (pc_val.wrapping_sub(program.base_pc) / 4) as usize;
        let mut sel_pc = Vec::with_capacity(num_prog);
        let mut rom_pc_lin = Lin(Vec::with_capacity(num_prog));
        let mut rom_word_lin = Lin(Vec::with_capacity(num_prog));
        for i in 0..num_prog {
            let active = rec.is_some() && pc_idx == i;
            let s = cs.alloc_bit(active);
            sel_pc.push(s);
            let rpc = rom_pcs[i];
            if rpc != F::zero() {
                rom_pc_lin.0.push((s, rpc));
            }
            let rwd = rom_words[i];
            if rwd != F::zero() {
                rom_word_lin.0.push((s, rwd));
            }
        }
        cs.enforce_one_hot(&sel_pc);
        cs.enforce_eq(Lin::var(pc_var), rom_pc_lin);
        let instr_word = cs.alloc(rec.map_or(F::zero(), |r| fe(r.instr.encode_u128())));
        cs.enforce_eq(Lin::var(instr_word), rom_word_lin);

        // 2. Decode instruction fields injectively from `instr_word`.
        let decoded = rec.map(|r| r.instr.decode());
        let op_idx = decoded.map_or(OP_HALT, |d| d.op);
        let rd_u8 = decoded.map_or(0, |d| d.rd);
        let rs1_u8 = decoded.map_or(0, |d| d.rs1);
        let rs2_u8 = decoded.map_or(0, |d| d.rs2);
        let imm_u32 = decoded.map_or(0, |d| d.imm);

        let mut sel_op = [0usize; NUM_RV32I_OPCODES];
        let mut op_enc_lin = Lin(Vec::with_capacity(NUM_RV32I_OPCODES + 5 + 5 + 5 + 32));
        for k in 0..NUM_RV32I_OPCODES {
            let s = cs.alloc_bit(rec.is_some() && op_idx == k);
            sel_op[k] = s;
            let kc = fe(k as u128);
            if kc != F::zero() {
                op_enc_lin.0.push((s, kc));
            }
        }
        cs.enforce_one_hot(&sel_op);

        let rd_bits_v = alloc_bits_n(cs, rd_u8 as u32, 5);
        let rs1_bits_v = alloc_bits_n(cs, rs1_u8 as u32, 5);
        let rs2_bits_v = alloc_bits_n(cs, rs2_u8 as u32, 5);
        let imm_bits_v = cs.alloc_u32_bits(imm_u32);

        for (i, &b) in rd_bits_v.iter().enumerate() {
            op_enc_lin.0.push((b, F::from(1u128 << (6 + i))));
        }
        for (i, &b) in rs1_bits_v.iter().enumerate() {
            op_enc_lin.0.push((b, F::from(1u128 << (11 + i))));
        }
        for (i, &b) in rs2_bits_v.iter().enumerate() {
            op_enc_lin.0.push((b, F::from(1u128 << (16 + i))));
        }
        for (i, &b) in imm_bits_v.iter().enumerate() {
            op_enc_lin.0.push((b, F::from(1u128 << (21 + i))));
        }
        cs.enforce_eq(Lin::var(instr_word), op_enc_lin);

        // Native weighted gas metering (allocated AFTER sel_pc / sel_op to preserve cycle-0 slot indices).
        let (gas_bits, gas_before_u32) = match prev_gas_bits {
            Some(bits) => (bits, rec.map_or(0, |r| r.gas_before)),
            None => {
                let mut zero_bits = [0usize; 32];
                for b in &mut zero_bits {
                    let v = cs.alloc_bit(false);
                    cs.enforce_zero(Lin::var(v));
                    *b = v;
                }
                (zero_bits, 0u32)
            }
        };
        let halted_var = match prev_halted_var {
            Some(v) => v,
            None => {
                let v = cs.alloc_bit(false);
                cs.enforce_zero(Lin::var(v));
                v
            }
        };
        let oog_var = match prev_oog_var {
            Some(v) => v,
            None => {
                let v = cs.alloc_bit(false);
                cs.enforce_zero(Lin::var(v));
                v
            }
        };
        let halted_before = rec.is_some_and(|r| r.halted_before);
        let live_b = rec.is_some() && !halted_before;
        let live_lin = Lin::var(halted_var).add_const(F::one());
        // 2-bit opcode cost schedule: ALU/shifts/cmp/Lui=1, branches/jumps=2, RAM=3, Halt=0.
        let cost_b0_lin = op_sum(
            &sel_op,
            &[
                OP_ADD, OP_SUB, OP_XOR, OP_OR, OP_AND, OP_SLL, OP_SRL, OP_SRA, OP_SLT, OP_SLTU,
                OP_ADDI, OP_XORI, OP_ORI, OP_ANDI, OP_SLLI, OP_SRLI, OP_SRAI, OP_SLTI, OP_SLTIU,
                OP_LUI, OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU, OP_SW, OP_SB, OP_SH,
            ],
        );
        let cost_b1_lin = op_sum(
            &sel_op,
            &[
                OP_BEQ, OP_BNE, OP_BLT, OP_BGE, OP_BLTU, OP_BGEU, OP_JAL, OP_JALR,
                OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU, OP_SW, OP_SB, OP_SH,
            ],
        );
        let eff_b0 = cs.mul(live_lin.clone(), cost_b0_lin);
        let eff_b1 = cs.mul(live_lin.clone(), cost_b1_lin);
        let eff_cost = if live_b {
            rec.map_or(0, |r| r.instr.gas_cost())
        } else {
            0
        };
        let eff_b0_val = (eff_cost & 1) == 1;
        let eff_b1_val = (eff_cost & 2) == 2;
        let (tent_gas_bits, gas_ovf) = ripple_add_2bit(
            cs,
            &gas_bits,
            gas_before_u32,
            eff_b0,
            eff_b0_val,
            eff_b1,
            eff_b1_val,
        );
        let tent_gas_val = gas_before_u32.wrapping_add(eff_cost);
        let le_limit = alloc_le_const(cs, &tent_gas_bits, tent_gas_val, stmt.gas_limit);
        let fits = cs.mul(Lin::var(le_limit), Lin::var(gas_ovf).add_const(F::one()));
        let exec_ok = cs.mul(live_lin.clone(), Lin::var(fits));
        let oog_now = cs.mul(live_lin.clone(), Lin::var(fits).add_const(F::one()));

        let mut next_gas_bits = [0usize; 32];
        for i in 0..32 {
            next_gas_bits[i] = cs.select(
                exec_ok,
                Lin::var(tent_gas_bits[i]),
                Lin::var(gas_bits[i]),
            );
        }
        let halt_now = cs.mul(live_lin, Lin::var(sel_op[OP_HALT]).add_var(oog_now));
        let next_halted = cs.alloc(if cs.witness_present {
            cs.values[halted_var].add(&cs.values[halt_now])
        } else {
            F::zero()
        });
        cs.enforce_eq(Lin::var(next_halted), Lin::var(halted_var).add_var(halt_now));
        let next_oog = cs.alloc(if cs.witness_present {
            cs.values[oog_var].add(&cs.values[oog_now])
        } else {
            F::zero()
        });
        cs.enforce_eq(Lin::var(next_oog), Lin::var(oog_var).add_var(oog_now));

        prev_gas_bits = Some(next_gas_bits);
        prev_halted_var = Some(next_halted);
        prev_oog_var = Some(next_oog);

        // Final cycle MUST be halted (clean Halt or OOG), matching expected gas & OOG flag.
        if t + 1 == stmt.num_cycles {
            cs.enforce_eq(Lin::var(next_halted), Lin::constant(F::one()));
            cs.enforce_eq(
                Lin::var(next_oog),
                Lin::constant(if stmt.expected_out_of_gas {
                    F::one()
                } else {
                    F::zero()
                }),
            );
            cs.enforce_eq(
                cs.pack_bits(&next_gas_bits),
                Lin::constant(fe(stmt.expected_gas_used as u128)),
            );
        }

        let rd_idx_var = cs.alloc_packed_bits(&rd_bits_v);
        let rs1_idx_var = cs.alloc_packed_bits(&rs1_bits_v);
        let rs2_idx_var = cs.alloc_packed_bits(&rs2_bits_v);
        let imm_var = cs.alloc_packed_bits(&imm_bits_v);

        // rd_is_zero = Π_{b=0}^4 (1 + rd_bits[b])
        let mut p = Lin::var(rd_bits_v[0]).add_const(F::one());
        for b in 1..5 {
            let pv = cs.mul(p, Lin::var(rd_bits_v[b]).add_const(F::one()));
            p = Lin::var(pv);
        }
        let rd_is_zero = match p.0.as_slice() {
            &[(v, _)] => v,
            _ => unreachable!(),
        };
        let rd_is_nonzero = Lin::var(rd_is_zero).add_const(F::one());

        // 3. Register operand values and timestamp monotonicity checks.
        let rs1_val_u32 = rec.map_or(0, |r| r.rs1_val);
        let rs2_val_u32 = rec.map_or(0, |r| r.rs2_val);
        let rd_old_u32 = rec.map_or(0, |r| r.rd_old_val);
        let rs1_pts_u32 = rec.map_or(0, |r| r.rs1_prev_ts);
        let rs2_pts_u32 = rec.map_or(0, |r| r.rs2_prev_ts);
        let rd_pts_u32 = rec.map_or(0, |r| r.rd_prev_ts);

        let rs1_bits = cs.alloc_u32_bits(rs1_val_u32);
        let rs2_bits = cs.alloc_u32_bits(rs2_val_u32);
        let rs1_val = cs.alloc_packed_bits(&rs1_bits);
        let rs2_val = cs.alloc_packed_bits(&rs2_bits);
        let rd_old_val = cs.alloc(fe(rd_old_u32 as u128));

        let rs1_pts_bits = alloc_bits_n(cs, rs1_pts_u32, ts_bits);
        let rs1_prev_ts = cs.alloc_packed_bits(&rs1_pts_bits);
        enforce_lt_const(cs, &rs1_pts_bits, rs1_pts_u32, (3 * t + 1) as u32);

        let rs2_pts_bits = alloc_bits_n(cs, rs2_pts_u32, ts_bits);
        let rs2_prev_ts = cs.alloc_packed_bits(&rs2_pts_bits);
        enforce_lt_const(cs, &rs2_pts_bits, rs2_pts_u32, (3 * t + 2) as u32);

        let rd_pts_bits = alloc_bits_n(cs, rd_pts_u32, ts_bits);
        let rd_prev_ts = cs.alloc_packed_bits(&rd_pts_bits);
        enforce_lt_const(cs, &rd_pts_bits, rd_pts_u32, (3 * t + 3) as u32);

        // 4. Select operand B (`imm` for I-type / Jalr / loads / stores, else `rs2`).
        let use_imm_lin = op_sum(
            &sel_op,
            &[
                OP_ADDI, OP_XORI, OP_ORI, OP_ANDI, OP_SLLI, OP_SRLI, OP_SRAI, OP_SLTI, OP_SLTIU,
                OP_JALR, OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU, OP_SW, OP_SB, OP_SH,
            ],
        );
        let use_imm_var = cs.alloc(if cs.witness_present {
            use_imm_lin.eval(&cs.values)
        } else {
            F::zero()
        });
        cs.enforce_eq(Lin::var(use_imm_var), use_imm_lin);
        let use_imm_b = rec.is_some()
            && matches!(
                op_idx,
                OP_ADDI
                    | OP_XORI
                    | OP_ORI
                    | OP_ANDI
                    | OP_SLLI
                    | OP_SRLI
                    | OP_SRAI
                    | OP_SLTI
                    | OP_SLTIU
                    | OP_JALR
                    | OP_LW
                    | OP_LB
                    | OP_LH
                    | OP_LBU
                    | OP_LHU
                    | OP_SW
                    | OP_SB
                    | OP_SH
            );
        let op_b_val = if use_imm_b { imm_u32 } else { rs2_val_u32 };
        let mut op_b_bits = [0usize; 32];
        for i in 0..32 {
            op_b_bits[i] = cs.select(use_imm_var, Lin::var(imm_bits_v[i]), Lin::var(rs2_bits[i]));
        }

        // 5. Shared 32-bit ripple-carry adder/subtractor.
        let is_sub_lin = op_sum(
            &sel_op,
            &[
                OP_SUB, OP_SLT, OP_SLTU, OP_SLTI, OP_SLTIU, OP_BEQ, OP_BNE, OP_BLT, OP_BGE,
                OP_BLTU, OP_BGEU,
            ],
        );
        let is_sub_b = rec.is_some()
            && matches!(
                op_idx,
                OP_SUB
                    | OP_SLT
                    | OP_SLTU
                    | OP_SLTI
                    | OP_SLTIU
                    | OP_BEQ
                    | OP_BNE
                    | OP_BLT
                    | OP_BGE
                    | OP_BLTU
                    | OP_BGEU
            );
        let (sum_bits, carry_out) =
            ripple_add_sub(cs, &rs1_bits, rs1_val_u32, &op_b_bits, op_b_val, &is_sub_lin, is_sub_b);
        let add_sub_val = cs.alloc_packed_bits(&sum_bits);

        // Exact unsigned/signed `<` and `==` flags from `rs1 - op_b`.
        let lt_unsigned_lin = Lin::var(carry_out).add_const(F::one());
        let sign_diff_lin = Lin::var(rs1_bits[31]).add_var(op_b_bits[31]);
        let sign_adj = cs.mul(sign_diff_lin, Lin::var(rs1_bits[31]).add(&lt_unsigned_lin));
        let lt_signed_lin = lt_unsigned_lin.clone().add_var(sign_adj);
        let is_eq = alloc_is_zero(cs, add_sub_val);

        // 6. Bitwise XOR, AND, OR.
        let mut xor_bits = [0usize; 32];
        let mut and_bits = [0usize; 32];
        let mut or_bits = [0usize; 32];
        for i in 0..32 {
            let x = cs.alloc(
                if bit_of(rs1_val_u32 ^ op_b_val, i) {
                    F::one()
                } else {
                    F::zero()
                },
            );
            cs.enforce_eq(Lin::var(x), Lin::var(rs1_bits[i]).add_var(op_b_bits[i]));
            let a = cs.mul(Lin::var(rs1_bits[i]), Lin::var(op_b_bits[i]));
            let o = cs.alloc(
                if bit_of(rs1_val_u32 | op_b_val, i) {
                    F::one()
                } else {
                    F::zero()
                },
            );
            cs.enforce_eq(Lin::var(o), Lin::var(x).add_var(a));
            xor_bits[i] = x;
            and_bits[i] = a;
            or_bits[i] = o;
        }
        let xor_val = cs.alloc_packed_bits(&xor_bits);
        let and_val = cs.alloc_packed_bits(&and_bits);
        let or_val = cs.alloc_packed_bits(&or_bits);

        // 7. Unified 5-stage barrel shifter (SLL, SRL, SRA, SLLI, SRLI, SRAI).
        let is_left_lin = op_sum(&sel_op, &[OP_SLL, OP_SLLI]);
        let is_left = cs.alloc(if cs.witness_present {
            is_left_lin.eval(&cs.values)
        } else {
            F::zero()
        });
        cs.enforce_eq(Lin::var(is_left), is_left_lin);
        let is_sra_lin = op_sum(&sel_op, &[OP_SRA, OP_SRAI]);
        let fill_bit = cs.mul(is_sra_lin, Lin::var(rs1_bits[31]));

        let mut cur = [0usize; 32];
        for i in 0..32 {
            cur[i] = cs.select(is_left, Lin::var(rs1_bits[31 - i]), Lin::var(rs1_bits[i]));
        }
        for stage in 0..5 {
            let shift = 1usize << stage;
            let sh = op_b_bits[stage];
            let mut next = [0usize; 32];
            for i in 0..32 {
                let shifted_in = if i + shift < 32 {
                    Lin::var(cur[i + shift])
                } else {
                    Lin::var(fill_bit)
                };
                next[i] = cs.select(sh, shifted_in, Lin::var(cur[i]));
            }
            cur = next;
        }
        let mut shift_bits = [0usize; 32];
        for i in 0..32 {
            shift_bits[i] = cs.select(is_left, Lin::var(cur[31 - i]), Lin::var(cur[i]));
        }
        let shift_val = cs.alloc_packed_bits(&shift_bits);

        // 8. Control flow: pc + 4, pc + imm, jalr_target = (rs1 + imm) & !1.
        let pc_p4_bits = ripple_add_const_4(cs, &pc_bits, pc_val);
        let pc_p4_val = cs.alloc_packed_bits(&pc_p4_bits);
        let pc_pimm_bits = ripple_add_32(cs, &pc_bits, pc_val, &imm_bits_v, imm_u32);
        let pc_pimm_val = cs.alloc_packed_bits(&pc_pimm_bits);
        let jalr_target = Lin::var(add_sub_val).add_var(sum_bits[0]);

        let t_beq = cs.mul(Lin::var(sel_op[OP_BEQ]), Lin::var(is_eq));
        let t_bne = cs.mul(
            Lin::var(sel_op[OP_BNE]),
            Lin::var(is_eq).add_const(F::one()),
        );
        let t_blt = cs.mul(Lin::var(sel_op[OP_BLT]), lt_signed_lin.clone());
        let t_bge = cs.mul(
            Lin::var(sel_op[OP_BGE]),
            lt_signed_lin.clone().add_const(F::one()),
        );
        let t_bltu = cs.mul(Lin::var(sel_op[OP_BLTU]), lt_unsigned_lin.clone());
        let t_bgeu = cs.mul(
            Lin::var(sel_op[OP_BGEU]),
            lt_unsigned_lin.clone().add_const(F::one()),
        );
        let mut take_rel = Lin(Vec::with_capacity(7));
        for v in [
            sel_op[OP_JAL],
            t_beq,
            t_bne,
            t_blt,
            t_bge,
            t_bltu,
            t_bgeu,
        ] {
            take_rel.0.push((v, F::one()));
        }
        let take_rel_var = cs.alloc(if cs.witness_present {
            take_rel.eval(&cs.values)
        } else {
            F::zero()
        });
        cs.enforce_eq(Lin::var(take_rel_var), take_rel);

        let npc_1 = cs.select(take_rel_var, Lin::var(pc_pimm_val), Lin::var(pc_p4_val));
        let npc_2 = cs.select(sel_op[OP_JALR], jalr_target, Lin::var(npc_1));
        let npc_exec = cs.select(sel_op[OP_HALT], Lin::var(pc_var), Lin::var(npc_2));
        let next_pc_var = cs.select(exec_ok, Lin::var(npc_exec), Lin::var(pc_var));
        prev_next_pc_var = Some(next_pc_var);

        // 9. RAM access (Lw / Lb / Lh / Lbu / Lhu / Sw / Sb / Sh), gated by `exec_ok`.
        let is_mem_op = op_sum(
            &sel_op,
            &[
                OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU, OP_SW, OP_SB, OP_SH,
            ],
        );
        let mem_active = cs.mul(Lin::var(exec_ok), is_mem_op);
        let mem_inactive = Lin::var(mem_active).add_const(F::one());

        let mem_addr = cs.alloc(rec.map_or(F::zero(), |r| fe(r.mem_addr as u128)));
        let mem_old_u32 = rec.map_or(0, |r| r.mem_old_val);
        let mem_old_bits = cs.alloc_u32_bits(mem_old_u32);
        let mem_old_val = cs.alloc_packed_bits(&mem_old_bits);
        let mem_pts_u32 = rec.map_or(0, |r| r.mem_prev_ts);
        let mem_pts_bits = alloc_bits_n(cs, mem_pts_u32, ts_bits);
        let mem_prev_ts = cs.alloc_packed_bits(&mem_pts_bits);

        // Alignment checks per access width, gated by `exec_ok`.
        let exec_word_mem = cs.mul(Lin::var(exec_ok), op_sum(&sel_op, &[OP_LW, OP_SW]));
        let exec_half_mem = cs.mul(
            Lin::var(exec_ok),
            op_sum(&sel_op, &[OP_LH, OP_LHU, OP_SH]),
        );
        cs.constrain(Lin::var(exec_word_mem), Lin::var(sum_bits[0]), Lin::zero());
        cs.constrain(Lin::var(exec_word_mem), Lin::var(sum_bits[1]), Lin::zero());
        cs.constrain(Lin::var(exec_half_mem), Lin::var(sum_bits[0]), Lin::zero());

        // Word-aligned effective address `(rs1 + imm) & !3` in GF(2^128) monomial basis.
        let aligned_addr_lin = Lin::var(add_sub_val)
            .add_var(sum_bits[0])
            .add_scaled(sum_bits[1], fe(2));
        cs.enforce_eq_if(Lin::var(mem_active), Lin::var(mem_addr), aligned_addr_lin);
        enforce_lt_const(cs, &mem_pts_bits, mem_pts_u32, (t + 1) as u32);

        // Inactive: zero canonical fields so no garbage floats in witness.
        cs.constrain(mem_inactive.clone(), Lin::var(mem_addr), Lin::zero());
        cs.constrain(mem_inactive.clone(), Lin::var(mem_old_val), Lin::zero());
        cs.constrain(mem_inactive, Lin::var(mem_prev_ts), Lin::zero());

        // Sub-word load extraction: byte mux (2-level on sum_bits[0], sum_bits[1]) and half mux (sum_bits[1]).
        let mut sel_byte = [0usize; 8];
        for b in 0..8 {
            let lo_half = cs.select(
                sum_bits[0],
                Lin::var(mem_old_bits[8 + b]),
                Lin::var(mem_old_bits[b]),
            );
            let hi_half = cs.select(
                sum_bits[0],
                Lin::var(mem_old_bits[24 + b]),
                Lin::var(mem_old_bits[16 + b]),
            );
            sel_byte[b] = cs.select(sum_bits[1], Lin::var(hi_half), Lin::var(lo_half));
        }
        let mut sel_half = [0usize; 16];
        for b in 0..16 {
            sel_half[b] = cs.select(
                sum_bits[1],
                Lin::var(mem_old_bits[16 + b]),
                Lin::var(mem_old_bits[b]),
            );
        }
        let lbu_lin = cs.pack_bits(&sel_byte);
        let lb_lin = lbu_lin.clone().add_scaled(sel_byte[7], fe(0xffff_ff00));
        let lhu_lin = cs.pack_bits(&sel_half);
        let lh_lin = lhu_lin.clone().add_scaled(sel_half[15], fe(0xffff_0000));

        // Sub-word store write-merge: exact mutually-exclusive lane deltas over char 2.
        let lane3 = cs.mul(Lin::var(sum_bits[1]), Lin::var(sum_bits[0]));
        let lane2 = Lin::var(sum_bits[1]).add_var(lane3);
        let lane1 = Lin::var(sum_bits[0]).add_var(lane3);
        let lane0 = Lin::constant(F::one())
            .add_var(sum_bits[0])
            .add_var(sum_bits[1])
            .add_var(lane3);

        let sb_l0 = cs.mul(Lin::var(sel_op[OP_SB]), lane0);
        let sb_l1 = cs.mul(Lin::var(sel_op[OP_SB]), lane1);
        let sb_l2 = cs.mul(Lin::var(sel_op[OP_SB]), lane2);
        let sb_l3 = cs.mul(Lin::var(sel_op[OP_SB]), Lin::var(lane3));
        let sh_lo = cs.mul(
            Lin::var(sel_op[OP_SH]),
            Lin::var(sum_bits[1]).add_const(F::one()),
        );
        let sh_hi = cs.mul(Lin::var(sel_op[OP_SH]), Lin::var(sum_bits[1]));

        let d_sw = cs.mul(
            Lin::var(sel_op[OP_SW]),
            Lin::var(rs2_val).add_var(mem_old_val),
        );
        let d_sb0 = cs.mul(
            Lin::var(sb_l0),
            pack_pair_shifted(&rs2_bits[0..8], &mem_old_bits[0..8], 0),
        );
        let d_sb1 = cs.mul(
            Lin::var(sb_l1),
            pack_pair_shifted(&rs2_bits[0..8], &mem_old_bits[8..16], 8),
        );
        let d_sb2 = cs.mul(
            Lin::var(sb_l2),
            pack_pair_shifted(&rs2_bits[0..8], &mem_old_bits[16..24], 16),
        );
        let d_sb3 = cs.mul(
            Lin::var(sb_l3),
            pack_pair_shifted(&rs2_bits[0..8], &mem_old_bits[24..32], 24),
        );
        let d_sh0 = cs.mul(
            Lin::var(sh_lo),
            pack_pair_shifted(&rs2_bits[0..16], &mem_old_bits[0..16], 0),
        );
        let d_sh1 = cs.mul(
            Lin::var(sh_hi),
            pack_pair_shifted(&rs2_bits[0..16], &mem_old_bits[16..32], 16),
        );
        let mut mem_new_lin = Lin(Vec::with_capacity(8));
        for v in [
            mem_old_val,
            d_sw,
            d_sb0,
            d_sb1,
            d_sb2,
            d_sb3,
            d_sh0,
            d_sh1,
        ] {
            mem_new_lin.0.push((v, F::one()));
        }
        let mem_new_val = cs.mul(Lin::var(mem_active), mem_new_lin);

        // 10. Dispatch rd_write_val across the mutually exclusive result classes.
        let s_add = cs.mul(op_sum(&sel_op, &[OP_ADD, OP_SUB, OP_ADDI]), Lin::var(add_sub_val));
        let s_xor = cs.mul(op_sum(&sel_op, &[OP_XOR, OP_XORI]), Lin::var(xor_val));
        let s_or = cs.mul(op_sum(&sel_op, &[OP_OR, OP_ORI]), Lin::var(or_val));
        let s_and = cs.mul(op_sum(&sel_op, &[OP_AND, OP_ANDI]), Lin::var(and_val));
        let s_sh = cs.mul(
            op_sum(
                &sel_op,
                &[OP_SLL, OP_SRL, OP_SRA, OP_SLLI, OP_SRLI, OP_SRAI],
            ),
            Lin::var(shift_val),
        );
        let s_slt = cs.mul(op_sum(&sel_op, &[OP_SLT, OP_SLTI]), lt_signed_lin);
        let s_sltu = cs.mul(op_sum(&sel_op, &[OP_SLTU, OP_SLTIU]), lt_unsigned_lin);
        let s_lui = cs.mul(Lin::var(sel_op[OP_LUI]), Lin::var(imm_var));
        let s_jmp = cs.mul(op_sum(&sel_op, &[OP_JAL, OP_JALR]), Lin::var(pc_p4_val));
        let s_lw = cs.mul(Lin::var(sel_op[OP_LW]), Lin::var(mem_old_val));
        let s_lb = cs.mul(Lin::var(sel_op[OP_LB]), lb_lin);
        let s_lbu = cs.mul(Lin::var(sel_op[OP_LBU]), lbu_lin);
        let s_lh = cs.mul(Lin::var(sel_op[OP_LH]), lh_lin);
        let s_lhu = cs.mul(Lin::var(sel_op[OP_LHU]), lhu_lin);

        let mut rd_write_lin = Lin(Vec::with_capacity(14));
        for v in [
            s_add, s_xor, s_or, s_and, s_sh, s_slt, s_sltu, s_lui, s_jmp, s_lw, s_lb, s_lbu,
            s_lh, s_lhu,
        ] {
            rd_write_lin.0.push((v, F::one()));
        }

        let writes_rd_lin = op_sum(
            &sel_op,
            &[
                OP_ADD, OP_SUB, OP_XOR, OP_OR, OP_AND, OP_SLL, OP_SRL, OP_SRA, OP_SLT, OP_SLTU,
                OP_ADDI, OP_XORI, OP_ORI, OP_ANDI, OP_SLLI, OP_SRLI, OP_SRAI, OP_SLTI, OP_SLTIU,
                OP_LUI, OP_JAL, OP_JALR, OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU,
            ],
        );
        let writes_rd_active = cs.mul(Lin::var(exec_ok), writes_rd_lin);
        let do_write = cs.mul(Lin::var(writes_rd_active), rd_is_nonzero);
        let rd_new_val = cs.select(do_write, rd_write_lin, Lin::var(rd_old_val));

        cycles_io.push(CycleMemIo {
            cycle: t,
            rs1_idx: rs1_idx_var,
            rs1_val,
            rs1_prev_ts,
            rs2_idx: rs2_idx_var,
            rs2_val,
            rs2_prev_ts,
            rd_idx: rd_idx_var,
            rd_old_val,
            rd_new_val,
            rd_prev_ts,
            mem_active,
            mem_addr,
            mem_old_val,
            mem_new_val,
            mem_prev_ts,
        });
    }

    // 11. Final register timestamps (`< 3*T + 1`).
    let mut final_reg_ts = [0usize; 32];
    let reg_ts_bound = (3 * stmt.num_cycles + 1) as u32;
    for r in 0..32 {
        let ts_u32 = trace.map_or(0, |tr| tr.final_reg_ts[r]);
        let bits = alloc_bits_n(cs, ts_u32, ts_bits);
        final_reg_ts[r] = cs.alloc_packed_bits(&bits);
        enforce_lt_const(cs, &bits, ts_u32, reg_ts_bound);
    }

    // 12. Private advice RAM initial & final values + timestamps.
    let ram_ts_bound = (stmt.num_cycles + 1) as u32;
    let mut advice_init = Vec::with_capacity(stmt.advice_words);
    let mut advice_final_val = Vec::with_capacity(stmt.advice_words);
    let mut advice_final_ts = Vec::with_capacity(stmt.advice_words);
    for j in 0..stmt.advice_words {
        let init_u32 = trace.map_or(0, |tr| tr.initial_advice[j]);
        let init_bits = cs.alloc_u32_bits(init_u32);
        advice_init.push(cs.alloc_packed_bits(&init_bits));

        let addr = stmt.advice_base_addr + (j as u32) * 4;
        let (fv, ft) = trace
            .and_then(|tr| tr.final_ram.get(&addr).copied())
            .unwrap_or((0, 0));
        let fv_bits = cs.alloc_u32_bits(fv);
        advice_final_val.push(cs.alloc_packed_bits(&fv_bits));
        let ft_bits = alloc_bits_n(cs, ft, ts_bits);
        advice_final_ts.push(cs.alloc_packed_bits(&ft_bits));
        enforce_lt_const(cs, &ft_bits, ft, ram_ts_bound);
    }

    // 13. Public final RAM timestamps (`< T + 1`).
    let mut pub_final_ram_ts = Vec::with_capacity(stmt.expected_public_final_ram.len());
    for &(addr, _) in &stmt.expected_public_final_ram {
        let ft = trace
            .and_then(|tr| tr.final_ram.get(&addr).map(|&(_, ts)| ts))
            .unwrap_or(0);
        let ft_bits = alloc_bits_n(cs, ft, ts_bits);
        pub_final_ram_ts.push(cs.alloc_packed_bits(&ft_bits));
        enforce_lt_const(cs, &ft_bits, ft, ram_ts_bound);
    }

    Ok(Phase1Io {
        cycles: cycles_io,
        final_reg_ts,
        advice_init,
        advice_final_val,
        advice_final_ts,
        pub_final_ram_ts,
    })
}

#[inline]
fn fingerprint_lin(
    addr: Lin,
    val: Lin,
    ts: Lin,
    alpha: F,
    beta: F,
    gamma: F,
) -> Lin {
    let mut out = Lin(Vec::with_capacity(addr.0.len() + val.0.len() + ts.0.len() + 1));
    out.0.extend_from_slice(&addr.0);
    if alpha != F::zero() {
        for &(v, c) in &val.0 {
            out.0.push((v, if c == F::one() { alpha } else { c.mul(&alpha) }));
        }
    }
    if beta != F::zero() {
        for &(v, c) in &ts.0 {
            out.0.push((v, if c == F::one() { beta } else { c.mul(&beta) }));
        }
    }
    if gamma != F::zero() {
        out.0.push((ONE, gamma));
    }
    out
}

fn grand_product(cs: &mut Cs, factors: Vec<Lin>) -> Var {
    let mut it = factors.into_iter();
    let Some(first) = it.next() else {
        return ONE;
    };
    let acc_val = if cs.witness_present {
        first.eval(&cs.values)
    } else {
        F::zero()
    };
    let mut acc = cs.alloc(acc_val);
    cs.enforce_eq(Lin::var(acc), first);
    for f in it {
        acc = cs.mul(Lin::var(acc), f);
    }
    acc
}

/// Synthesize Phase 2 multiplicative offline memory checking grand products over `GF(2^128)`.
///
/// Must be called strictly AFTER committing `w_1` (`cm_1`) and drawing `(alpha, beta, gamma)`
/// from the Fiat-Shamir transcript.
pub fn synthesize_phase2(
    cs: &mut Cs,
    io: &Phase1Io,
    stmt: &Statement,
    alpha: F,
    beta: F,
    gamma: F,
) {
    cs.enter_phase2();

    // 1. Register file offline memory checking: ∏ WS_reg == ∏ RS_reg.
    let mut reg_ws = Vec::with_capacity(32 + 3 * io.cycles.len());
    let mut reg_rs = Vec::with_capacity(32 + 3 * io.cycles.len());

    for r in 0..32 {
        reg_ws.push(fingerprint_lin(
            Lin::constant(fe(r as u128)),
            Lin::constant(fe(stmt.initial_regs[r] as u128)),
            Lin::zero(),
            alpha,
            beta,
            gamma,
        ));
    }
    for c in &io.cycles {
        let t = c.cycle;
        reg_rs.push(fingerprint_lin(
            Lin::var(c.rs1_idx),
            Lin::var(c.rs1_val),
            Lin::var(c.rs1_prev_ts),
            alpha,
            beta,
            gamma,
        ));
        reg_ws.push(fingerprint_lin(
            Lin::var(c.rs1_idx),
            Lin::var(c.rs1_val),
            Lin::constant(fe((3 * t + 1) as u128)),
            alpha,
            beta,
            gamma,
        ));

        reg_rs.push(fingerprint_lin(
            Lin::var(c.rs2_idx),
            Lin::var(c.rs2_val),
            Lin::var(c.rs2_prev_ts),
            alpha,
            beta,
            gamma,
        ));
        reg_ws.push(fingerprint_lin(
            Lin::var(c.rs2_idx),
            Lin::var(c.rs2_val),
            Lin::constant(fe((3 * t + 2) as u128)),
            alpha,
            beta,
            gamma,
        ));

        reg_rs.push(fingerprint_lin(
            Lin::var(c.rd_idx),
            Lin::var(c.rd_old_val),
            Lin::var(c.rd_prev_ts),
            alpha,
            beta,
            gamma,
        ));
        reg_ws.push(fingerprint_lin(
            Lin::var(c.rd_idx),
            Lin::var(c.rd_new_val),
            Lin::constant(fe((3 * t + 3) as u128)),
            alpha,
            beta,
            gamma,
        ));
    }
    for r in 0..32 {
        reg_rs.push(fingerprint_lin(
            Lin::constant(fe(r as u128)),
            Lin::constant(fe(stmt.expected_final_regs[r] as u128)),
            Lin::var(io.final_reg_ts[r]),
            alpha,
            beta,
            gamma,
        ));
    }

    let ws_reg_prod = grand_product(cs, reg_ws);
    let rs_reg_prod = grand_product(cs, reg_rs);
    cs.enforce_eq(Lin::var(ws_reg_prod), Lin::var(rs_reg_prod));

    // 2. RAM offline memory checking: ∏ WS_ram == ∏ RS_ram.
    let ram_init_len = stmt.public_initial_ram.len() + stmt.advice_words;
    let mut ram_ws = Vec::with_capacity(ram_init_len + io.cycles.len());
    let mut ram_rs = Vec::with_capacity(ram_init_len + io.cycles.len());

    for &(addr, val) in &stmt.public_initial_ram {
        ram_ws.push(fingerprint_lin(
            Lin::constant(fe(addr as u128)),
            Lin::constant(fe(val as u128)),
            Lin::zero(),
            alpha,
            beta,
            gamma,
        ));
    }
    for (j, &val_var) in io.advice_init.iter().enumerate() {
        let addr = stmt.advice_base_addr + (j as u32) * 4;
        ram_ws.push(fingerprint_lin(
            Lin::constant(fe(addr as u128)),
            Lin::var(val_var),
            Lin::zero(),
            alpha,
            beta,
            gamma,
        ));
    }
    for c in &io.cycles {
        let r_h = fingerprint_lin(
            Lin::var(c.mem_addr),
            Lin::var(c.mem_old_val),
            Lin::var(c.mem_prev_ts),
            alpha,
            beta,
            gamma,
        );
        let w_h = fingerprint_lin(
            Lin::var(c.mem_addr),
            Lin::var(c.mem_new_val),
            Lin::constant(fe((c.cycle + 1) as u128)),
            alpha,
            beta,
            gamma,
        );
        let rf = cs.select(c.mem_active, r_h, Lin::constant(F::one()));
        let wf = cs.select(c.mem_active, w_h, Lin::constant(F::one()));
        ram_rs.push(Lin::var(rf));
        ram_ws.push(Lin::var(wf));
    }
    for (i, &(addr, expected)) in stmt.expected_public_final_ram.iter().enumerate() {
        ram_rs.push(fingerprint_lin(
            Lin::constant(fe(addr as u128)),
            Lin::constant(fe(expected as u128)),
            Lin::var(io.pub_final_ram_ts[i]),
            alpha,
            beta,
            gamma,
        ));
    }
    for j in 0..stmt.advice_words {
        let addr = stmt.advice_base_addr + (j as u32) * 4;
        ram_rs.push(fingerprint_lin(
            Lin::constant(fe(addr as u128)),
            Lin::var(io.advice_final_val[j]),
            Lin::var(io.advice_final_ts[j]),
            alpha,
            beta,
            gamma,
        ));
    }

    let ws_ram_prod = grand_product(cs, ram_ws);
    let rs_ram_prod = grand_product(cs, ram_rs);
    cs.enforce_eq(Lin::var(ws_ram_prod), Lin::var(rs_ram_prod));
}
