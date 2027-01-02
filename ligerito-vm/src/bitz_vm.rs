//! BitZ-native packed RV32IM zkVM prover and verifier over `ligerito-bitz` + `ligerito`.
//!
//! Architecture:
//! - Commits the entire `l2`-cycle RV32IM execution trace as a single `Pack32(bits)` matrix
//!   (`cm_1`, `bits_per_elem = 32`, free `[0, 2^32 - 1]` range check on every column!).
//! - **Integer ALU, RV32M (`MUL`/`MULH`/`MULHSU`/`MULHU`/`DIV`/`DIVU`/`REM`/`REMU`), shifts,
//!   sub-word loads/stores, gas metering, OOG, and timestamp monotonicity** are all proven over `Z`
//!   via `ligerito-bitz`'s dual-prime (~110-bit) commit-before-`q` fingerprinting zerocheck.
//! - **Bitwise ops (`XOR`, `AND`, `OR`)** are proven directly on `cm_1`'s committed bits over
//!   `GF(2)` / `GF(2^128)` via a degree-3 zerocheck + `ring_switch_claim`.
//! - **Offline memory checking (State handoff, Register file, RAM, and `O(T + |ROM|)` ROM)**
//!   runs in `GF(2^128)` using post-`cm_1` challenges `(alpha, beta, gamma)` over `cm_2`, bound
//!   to `cm_1`'s monomial-basis columns via one batched `ring_switch_claim`.
//! - Public-validity backend (zero HVZK blinding overhead). For hidden-witness RV32I proofs, use
//!   [`crate::prove_vm`] / [`crate::verify_vm`].

use ligerito::{
    admit, prove_grinded_with_post_commit_linear_claims, prover_config_narrow_with_rate,
    queries_for_bits_udr_grinded, verifier_config_narrow_with_rate,
    verify_grinded_with_post_commit_linear_claims, AdmissionPolicy, FiatShamir,
    GrindedLigeritoProof, LinearClaim, Transcript, MAX_GRIND_BITS,
};
use ligerito_binary_fields::{
    simd::{carryless_mul_128_full, reduce_gf128},
    BinaryElem128 as F, BinaryElem32 as T, BinaryFieldElement, BinaryPoly256,
};
use ligerito_bitz::gkr::{eq_eval, eq_table};
use ligerito_bitz::ring_switch::{beta, decompose_bits_128, fe, ring_switch_claim, val};
use ligerito_bitz::{
    select_layout, BitzMultiClaimProof, BitzPcs, IntegerR1cs, PrimeFs, PublicBinding, R1csRow,
    ZerocheckSubProof,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::isa::{execute, Program, Statement, VmError, NUM_OPCODES};

// ---------------------------------------------------------------- Constants

const MIN_L2: usize = 32;
const LOG_INV_RATE: usize = 3; // narrow_r8
/// Minimum log2 length of the `cm_2` `GF(2^128)` polynomial (`2^16` limbs).
pub const MIN_LOG_CM2: u32 = 16;

/// Maximum log2 length of the `cm_2` `GF(2^128)` polynomial (`2^26` limbs).
/// Shared single source of truth used by `Statement::validate`, prover, and verifier.
pub const MAX_LOG_CM2: u32 = 26;

/// Maximum number of public RAM words accepted in a `Statement`.
///
/// Checked in `Statement::validate` before allocating `BTreeMap`s or computing `cm_2` layouts,
/// rejecting oversized statements (such as `10^7` words) in O(1) time. At `2^20` words (4 MiB),
/// public RAM still fits comfortably inside `MAX_LOG_CM2 = 26`.
pub const MAX_PUBLIC_RAM_WORDS: usize = 1 << 20;

/// Maximum number of PCS queries accepted by the verifier.
///
/// Derived from `select_queries` for `AdmissionPolicy::Release128` across `log_inv_rate in 1..=4`:
/// the worst case is `log_inv_rate = 1` (`ρ = 1/2`) with `grind_bits = 0`, where
/// `queries_for_bits_udr_grinded` yields `⌈128 / -log2(0.75)⌉ = 309` and the admission loop
/// increments at most 8 times (`317` upper bound). `512` adds a ~1.6× margin while capping
/// verifier work before any expensive R1CS or PCS step.
pub const MAX_QUERIES: u32 = 512;

const TWO32: i128 = 1i128 << 32;
const TWO31: i128 = 1i128 << 31;

// Opcode tags matching `isa::Instr::decode`.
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
const OP_MUL: usize = 37;
const OP_MULH: usize = 38;
const OP_MULHSU: usize = 39;
const OP_MULHU: usize = 40;
const OP_DIV: usize = 41;
const OP_DIVU: usize = 42;
const OP_REM: usize = 43;
const OP_REMU: usize = 44;

// ---------------------------------------------------------------- Witness Row Map
// Every variable sits in `[0, 2^32 - 1]` for FREE via BitZ `bits_per_elem = 32` commitment!

const CYCLE_IDX: usize = 0; // Publicly bound to [0, 1, ..., l2 - 1]
const PC: usize = 1;
const NEXT_PC: usize = 2;
const INSTR_LO: usize = 3;
const INSTR_HI: usize = 4;
const IMM_LO11: usize = 5;
const IMM_HI21: usize = 6;
const OP: usize = 7;
const RD_IDX: usize = 8;
const RS1_IDX: usize = 9;
const RS2_IDX: usize = 10;
const IMM: usize = 11;
const ROM_PREV_TS: usize = 12;
const GAS_BEFORE: usize = 13;
const GAS_AFTER: usize = 14;
const HALTED_BEFORE: usize = 15;
const HALTED_AFTER: usize = 16;
const OOG_BEFORE: usize = 17;
const OOG_AFTER: usize = 18;
const EXEC_OK: usize = 19;

const SEL_OP_BASE: usize = 20; // 45 rows: 20..65

const RS1_VAL: usize = 65;
const RS1_PREV_TS: usize = 66;
const RS2_VAL: usize = 67;
const RS2_PREV_TS: usize = 68;
const RD_OLD_VAL: usize = 69;
const RD_NEW_VAL: usize = 70;
const RD_PREV_TS: usize = 71;
const MEM_ACTIVE: usize = 72;
const MEM_ADDR: usize = 73;
const MEM_OLD_VAL: usize = 74;
const MEM_NEW_VAL: usize = 75;
const MEM_PREV_TS: usize = 76;
const OP_B: usize = 77;
const USE_IMM: usize = 78;

// Gas & timestamp slacks & rd!=0
const LIVE: usize = 79;
const COST: usize = 80;
const TENT_GAS: usize = 81;
const GAS_OVF: usize = 82;
const LE_LIMIT: usize = 83;
const LIMIT_SLACK: usize = 84;
const OOG_NOW: usize = 85;
const HALT_NOW: usize = 86;
const FITS: usize = 87;
const TS_S1: usize = 88;
const TS_S2: usize = 89;
const TS_S3: usize = 90;
const TS_S4: usize = 91;
const TS_S5: usize = 92;
const RD_IS_ZERO: usize = 93;
const RD_NZ_M1: usize = 94;

// Adder / Subtractor / Compare / Branch / PC
const ADD_SUM: usize = 95;
const ADD_CARRY: usize = 96;
const SUB_DIFF: usize = 97;
const SUB_BORROW: usize = 98;
const SA: usize = 99;
const A_LOW: usize = 100;
const SB: usize = 101;
const B_LOW: usize = 102;
const IS_EQ: usize = 103;
const DIFF_M1: usize = 104;
const LT_S: usize = 105;
const TAKE_REL: usize = 106;
const PC_P4: usize = 107;
const PC_P4_OVF: usize = 108;
const PC_PIMM: usize = 109;
const PC_PIMM_OVF: usize = 110;
const JALR_T: usize = 111;
const JALR_B0: usize = 112;
const NPC_REL: usize = 113;
const NPC_EXEC: usize = 114;

// Bitwise outputs (constrained directly over GF(2) on cm_1's packed bits!)
const XOR_OUT: usize = 115;
const AND_OUT: usize = 116;
const OR_OUT: usize = 117;

// Shifts over Z
const SH: usize = 118;
const SH_HI: usize = 119;
const SH0: usize = 120;
const SH1: usize = 121;
const SH2: usize = 122;
const SH3: usize = 123;
const SH4: usize = 124;
const SH_T1: usize = 125;
const POW2_SH: usize = 126; // 2^sh (1..=2^31)
const POW2_INV: usize = 127; // 2^(32 - sh) for sh > 0, else 0
const IS_SH_ZERO: usize = 128;
const SH_M1: usize = 129;
const SLL_LO: usize = 130;
const SLL_HI: usize = 131;
const SRL_Q: usize = 132;
const SRL_R: usize = 133;
const SRL_SLACK: usize = 134;
const SRA_OUT: usize = 135;
const SLL_SEL: usize = 136;
const SRL_SEL: usize = 137;
const SRA_SEL: usize = 138;

// RV32M (MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM/REMU) over Z
const MD_SIGN_A: usize = 139;
const MD_SIGN_B: usize = 140;
const MD_NEG_A: usize = 141;
const MD_NEG_B: usize = 142;
const MD_NEG_PROD: usize = 143;
const MD_MAG_A: usize = 144;
const MD_MAG_B: usize = 145;
const P_LO: usize = 146;
const P_HI: usize = 147;
const P_LO_ZERO: usize = 148;
const P_LO_M1: usize = 149;
const P_HI_ZERO: usize = 150;
const P_HI_M1: usize = 151;
const P_NZ: usize = 152;
const MUL_LO_OUT: usize = 153;
const MUL_HI_OUT: usize = 154;
const D_ZERO: usize = 155;
const D_M1: usize = 156;
const A_MIN: usize = 157;
const A_MIN_M1: usize = 158;
const B_NEG1: usize = 159;
const IS_OVF: usize = 160;
const Q_MAG: usize = 161;
const R_MAG: usize = 162;
const R_SLACK: usize = 163;
const Q_ZERO: usize = 164;
const Q_M1: usize = 165;
const R_ZERO: usize = 166;
const R_M1: usize = 167;
const DIV_RES: usize = 168;
const REM_RES: usize = 169;
const MD_IS_DIV_NORM: usize = 170;
const MD_Q_SIGNED: usize = 171;
const MD_R_SIGNED: usize = 172;

// RAM byte/halfword extract & merge over Z
const EFF_ADDR: usize = 173;
const EFF_OVF: usize = 174;
const ALIGNED_ADDR: usize = 175;
const BYTE_OFF: usize = 176;
const B0: usize = 177;
const B1: usize = 178;
const B2: usize = 179;
const B3: usize = 180;
const OFF_EQ0: usize = 181;
const OFF_EQ1: usize = 182;
const OFF_EQ2: usize = 183;
const OFF_EQ3: usize = 184;
const SEL_BYTE: usize = 185;
const SEL_HALF: usize = 186;
const BYTE_SIGN: usize = 187;
const BYTE_LOW: usize = 188;
const HALF_SIGN: usize = 189;
const HALF_LOW: usize = 190;
const LB_OUT: usize = 191;
const LH_OUT: usize = 192;
const RS2_B0: usize = 193;
const RS2_H0: usize = 194;
const SB_B0: usize = 195;
const SB_B1: usize = 196;
const SB_B2: usize = 197;
const SB_B3: usize = 198;
const SH_H0: usize = 199;
const SH_H1: usize = 200;
const MEM_NEW_CAND: usize = 201;

// Final write-back mux helpers (pure degree-2)
const RD_WRITE_VAL: usize = 202;
const WRITES_RD: usize = 203;
const DO_WRITE: usize = 204;
const W_ADD: usize = 205;
const W_XOR: usize = 206;
const W_OR: usize = 207;
const W_AND: usize = 208;
const W_SLT: usize = 209;
const W_SLTU: usize = 210;
const W_LUI: usize = 211;
const W_JMP: usize = 212;
const W_LW: usize = 213;
const W_LB: usize = 214;
const W_LBU: usize = 215;
const W_LH: usize = 216;
const W_LHU: usize = 217;
const W_MUL: usize = 218;
const W_MULH: usize = 219;
const W_DIV: usize = 220;
const W_REM: usize = 221;
const IS_OVF_1: usize = 222;
const S_EQ_T: usize = 223;
const IS_SH_NZ_SRA: usize = 224;
const NPC_STEP1: usize = 225;
const M_NORMAL: usize = 226;
const MD_NORM_DIV: usize = 227;
const MD_NORM_REM: usize = 228;
const MD_DIV_OP: usize = 229;
const MD_REM_OP: usize = 230;
const MD_SIGNED_DIV: usize = 231;
const Q_NEG_ACT: usize = 232;
const R_NEG_ACT: usize = 233;
const IS_BYTE_MEM: usize = 234;
const IS_HALF_MEM: usize = 235;
const IS_WORD_MEM: usize = 236;
const IS_SB: usize = 237;
const IS_SH: usize = 238;

// Extra range/helper rows
const SEL_BYTE_SLACK: usize = 239;
const SEL_HALF_SLACK: usize = 240;
const B0_HI: usize = 241;
const B1_HI: usize = 242;
const B2_HI: usize = 243;
const B3_HI: usize = 244;
const RS2_B0_HI: usize = 245;
const RS2_H0_HI: usize = 246;
const OP_HI: usize = 247;
const RD_HI: usize = 248;
const RS1_HI: usize = 249;
const RS2_HI: usize = 250;
const IMM_LO_HI: usize = 251;
const IMM_HI_HI: usize = 252;
const SA_H: usize = 253;
const SB_H: usize = 254;
const RS1_MINUS_MIN: usize = 255;
const RS2_MINUS_NEG1: usize = 256;
const POW2_S1: usize = 257;
const POW2_S2: usize = 258;
const POW2_S3: usize = 259;
const POW2_S4: usize = 260;
const GAS_BEFORE_REM: usize = 261;
const IS_NOT_OVF: usize = 262;
const IS_NOT_DZERO: usize = 263;
const P_NE_ZERO_G: usize = 264;
const P_ZERO_BOTH: usize = 265;
const A_NE_MIN: usize = 266;
const B_NE_NEG1: usize = 267;
const SA_NEG_LT: usize = 268;
const EQ_SIGN_LT: usize = 269;
const TAKE_BEQ: usize = 270;
const TAKE_BNE: usize = 271;
const TAKE_BLT: usize = 272;
const TAKE_BGE: usize = 273;
const TAKE_BLTU: usize = 274;
const TAKE_BGEU: usize = 275;
const MD_NEG_A_AND_B: usize = 276;
const BYTE_OFF_B0: usize = 277;
const BYTE_OFF_B1: usize = 278;
const MEM_ALIGN_CHECK: usize = 279;
const JALR_EVEN: usize = 280;
const JALR_OVF: usize = 281;
const JALR_SUM: usize = 282;
const P_LO_NEG: usize = 283;
const P_HI_NEG: usize = 284;
const MUL_LO_NEG_SEL: usize = 285;
const MUL_HI_NEG_SEL: usize = 286;
const MUL_LO_POS_SEL: usize = 287;
const MUL_HI_POS_SEL: usize = 288;
const SB_DIFF_SEL0: usize = 289;
const MEM_SW_SEL: usize = 290;
const RD_WR_NOT_X0: usize = 291;
const RD_OLD_KEEP: usize = 292;
const RD_NEW_TAKE: usize = 293;
const PC_P4_KEEP: usize = 294;
const PC_PIMM_TAKE: usize = 295;
const JALR_TAKE: usize = 296;
const HALT_KEEP_PC: usize = 297;
const EXEC_NPC: usize = 298;
const STALL_PC: usize = 299;
const EXEC_GAS: usize = 300;
const STALL_GAS: usize = 301;
const EXEC_HALF_OK: usize = 302;
const EXEC_WORD_OK: usize = 303;
const B0_SEL_M: usize = 304;
const B1_SEL_M: usize = 305;
const B2_SEL_M: usize = 306;
const B3_SEL_M: usize = 307;
const H0_SEL_M: usize = 308;
const H1_SEL_M: usize = 309;
const MD_Q_ABS: usize = 310;
const MD_ZERO_REM_SEL: usize = 311;
const SH_NZ_FLAG: usize = 312;
const SRA_FILL_ACT: usize = 313;
const ADD_SUB_C: usize = 314;
const ROWS_F: usize = 315;

// Interface columns exported from cm_1 into Phase 2 (offline memory checking).
const IF_COLS: [usize; 22] = [
    PC,
    NEXT_PC,
    INSTR_LO,
    INSTR_HI,
    ROM_PREV_TS,
    GAS_BEFORE,
    GAS_AFTER,
    HALTED_BEFORE,
    HALTED_AFTER,
    OOG_BEFORE,
    OOG_AFTER,
    RS1_IDX,
    RS1_VAL,
    RS1_PREV_TS,
    RS2_IDX,
    RS2_VAL,
    RS2_PREV_TS,
    RD_IDX,
    RD_OLD_VAL,
    RD_NEW_VAL,
    RD_PREV_TS,
    MEM_ACTIVE,
];
const IF_MEM_EXTRA: [usize; 4] = [MEM_ADDR, MEM_OLD_VAL, MEM_NEW_VAL, MEM_PREV_TS];
const NUM_IF: usize = 26;

#[inline]
fn if_col(idx: usize) -> usize {
    if idx < IF_COLS.len() {
        IF_COLS[idx]
    } else {
        IF_MEM_EXTRA[idx - IF_COLS.len()]
    }
}

// ---------------------------------------------------------------- Proof Structs

/// Degree-3 `GF(2^128)` zerocheck proof over `cm_1`'s packed bits (proves `XOR`/`AND`/`OR`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BitwiseZerocheckProof {
    pub rounds: Vec<[u128; 4]>,
    pub evals: [u128; 5], // [rs1, op_b, xor, and, or]
    pub col_claims: Vec<u128>,
}

/// Degree-3 `GF(2^128)` zerocheck proof over `cm_2` running products (proves `P[i] = P[i-1] * F[i]`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrandProductStepProof {
    pub rounds: Vec<[u128; 4]>,
    pub finals: [u128; 3], // [prev_p, cur_p, factor]
}

/// Complete BitZ-native packed RV32IM proof backed by 1 BitZ `cm_1` + 1 `GF(2^128)` `cm_2`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BitzVmProof {
    pub num_cycles: usize,
    pub log1: u32,
    pub log2: u32,
    pub log_inv_rate: u8,
    pub queries: u32,
    pub grind_bits: u32,
    pub final_pc: u32,
    pub final_reg_ts: Vec<u32>,
    pub final_rom_ts: Vec<u32>,
    pub pub_final_ram_ts: Vec<u32>,
    pub sub_proofs: [ZerocheckSubProof; 2],
    pub bitwise_zc: BitwiseZerocheckProof,
    pub if_col_claims: Vec<u128>,
    pub cm1_proof: BitzMultiClaimProof,
    pub gp_proof: GrandProductStepProof,
    pub cm2_proof: GrindedLigeritoProof<T, F>,
}

impl BitzVmProof {
    pub fn approx_byte_size(&self) -> usize {
        let mut s = 64
            + (self.final_reg_ts.len() + self.final_rom_ts.len() + self.pub_final_ram_ts.len()) * 4
            + self.if_col_claims.len() * 16
            + self.bitwise_zc.rounds.len() * 64
            + self.bitwise_zc.col_claims.len() * 16
            + self.gp_proof.rounds.len() * 64
            + 128
            + self.cm2_proof.size_of()
            + self.cm1_proof.byte_size();
        for sp in &self.sub_proofs {
            s += 32 + sp.rounds.len() * 32;
        }
        s
    }
}

// ---------------------------------------------------------------- Helper Algebra

#[inline]
fn effective_grind_bits(policy: AdmissionPolicy, grind_bits: u32) -> u32 {
    match policy {
        AdmissionPolicy::Release128 => grind_bits / 2,
        AdmissionPolicy::Release100 | AdmissionPolicy::Experimental => grind_bits,
    }
}

fn select_queries(
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<usize, VmError> {
    if !(1..=4).contains(&log_inv_rate) {
        return Err(VmError::PcsError(format!(
            "log_inv_rate {log_inv_rate} must be in 1..=4"
        )));
    }
    if grind_bits > MAX_GRIND_BITS {
        return Err(VmError::PcsError(format!(
            "grind_bits {grind_bits} exceeds MAX_GRIND_BITS ({MAX_GRIND_BITS})"
        )));
    }
    let eff = effective_grind_bits(policy, grind_bits);
    let target = match policy {
        AdmissionPolicy::Release128 => 128.0,
        AdmissionPolicy::Release100 => 101.0,
        AdmissionPolicy::Experimental => 80.0,
    };
    let mut q = queries_for_bits_udr_grinded(log_inv_rate, target, eff)
        .ok_or_else(|| VmError::PcsError("invalid query params".into()))?;
    for _ in 0..8 {
        let vcfg = verifier_config_narrow_with_rate(MIN_LOG_CM2, log_inv_rate, q);
        if admit(&vcfg, grind_bits, policy).is_ok() {
            return Ok(q);
        }
        q += 1;
    }
    Ok(q)
}

fn absorb_f(fs: &mut FiatShamir, label: &[u8], xs: &[F]) {
    if xs.len() <= 4 {
        let mut buf = [0u8; 64];
        for (i, x) in xs.iter().enumerate() {
            buf[i * 16..(i + 1) * 16].copy_from_slice(&val(*x).to_le_bytes());
        }
        fs.absorb_bytes(label, &buf[..xs.len() * 16]);
        return;
    }
    let mut b = Vec::with_capacity(16 * xs.len());
    for x in xs {
        b.extend_from_slice(&val(*x).to_le_bytes());
    }
    fs.absorb_bytes(label, &b);
}

#[inline]
fn chal(fs: &mut FiatShamir) -> F {
    fs.get_challenge::<F>()
}

fn interpolate_deg3_f(g: &[F; 4], r: F) -> F {
    let x = fe(2);
    let xp1 = fe(3);
    let pts = [F::zero(), F::one(), x, xp1];
    let mut out = F::zero();
    for i in 0..4 {
        let mut num = F::one();
        let mut den = F::one();
        for j in 0..4 {
            if i != j {
                num = num.mul(&r.add(&pts[j]));
                den = den.mul(&pts[i].add(&pts[j]));
            }
        }
        out = out.add(&g[i].mul(&num.mul(&den.inv())));
    }
    out
}

/// Unreduced 256-bit polynomial accumulator for GF(2^128) sumcheck inner loops.
#[derive(Copy, Clone, Default)]
struct Acc256 {
    hi: u128,
    lo: u128,
}

impl Acc256 {
    #[inline(always)]
    fn add_mul(&mut self, a: F, b: F) {
        let (hi, lo) = carryless_mul_128_full(a.poly(), b.poly()).split();
        self.hi ^= hi.value();
        self.lo ^= lo.value();
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn merge(&mut self, other: Self) {
        self.hi ^= other.hi;
        self.lo ^= other.lo;
    }

    #[inline(always)]
    fn reduce(self) -> F {
        F::from_poly(reduce_gf128(BinaryPoly256::from_parts(self.hi, self.lo)))
    }
}

#[inline(always)]
fn fold_pair_f(a: F, b: F, r: F) -> F {
    if a == b {
        a
    } else {
        a.add(&a.add(&b).mul(&r))
    }
}

fn fold_f_into(src: &[F], dst: &mut [F], half: usize, r: F) {
    #[cfg(feature = "parallel")]
    if half >= 1024 {
        dst[..half]
            .par_iter_mut()
            .zip(src[..2 * half].par_chunks_exact(2))
            .for_each(|(out, p)| {
                *out = fold_pair_f(p[0], p[1], r);
            });
        return;
    }
    for i in 0..half {
        dst[i] = fold_pair_f(src[2 * i], src[2 * i + 1], r);
    }
}

fn fold_cols5_into(src: &[Vec<F>; 5], dst: &mut [Vec<F>; 5], half: usize, r: F) {
    let [s0, s1, s2, s3, s4] = src;
    let [d0, d1, d2, d3, d4] = dst;
    #[cfg(feature = "parallel")]
    if half >= 1024 {
        const CHUNK: usize = 512;
        d0[..half]
            .par_chunks_mut(CHUNK)
            .zip(d1[..half].par_chunks_mut(CHUNK))
            .zip(d2[..half].par_chunks_mut(CHUNK))
            .zip(d3[..half].par_chunks_mut(CHUNK))
            .zip(d4[..half].par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(ci, ((((o0, o1), o2), o3), o4))| {
                let base = ci * CHUNK;
                let len = o0.len();
                for j in 0..len {
                    let idx = (base + j) * 2;
                    o0[j] = fold_pair_f(s0[idx], s0[idx + 1], r);
                    o1[j] = fold_pair_f(s1[idx], s1[idx + 1], r);
                    o2[j] = fold_pair_f(s2[idx], s2[idx + 1], r);
                    o3[j] = fold_pair_f(s3[idx], s3[idx + 1], r);
                    o4[j] = fold_pair_f(s4[idx], s4[idx + 1], r);
                }
            });
        return;
    }
    for i in 0..half {
        let idx = 2 * i;
        d0[i] = fold_pair_f(s0[idx], s0[idx + 1], r);
        d1[i] = fold_pair_f(s1[idx], s1[idx + 1], r);
        d2[i] = fold_pair_f(s2[idx], s2[idx + 1], r);
        d3[i] = fold_pair_f(s3[idx], s3[idx + 1], r);
        d4[i] = fold_pair_f(s4[idx], s4[idx + 1], r);
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_cols4_into(
    s0: &[F],
    s1: &[F],
    s2: &[F],
    s3: &[F],
    d0: &mut [F],
    d1: &mut [F],
    d2: &mut [F],
    d3: &mut [F],
    half: usize,
    r: F,
) {
    #[cfg(feature = "parallel")]
    if half >= 1024 {
        const CHUNK: usize = 512;
        d0[..half]
            .par_chunks_mut(CHUNK)
            .zip(d1[..half].par_chunks_mut(CHUNK))
            .zip(d2[..half].par_chunks_mut(CHUNK))
            .zip(d3[..half].par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(ci, (((o0, o1), o2), o3))| {
                let base = ci * CHUNK;
                let len = o0.len();
                for j in 0..len {
                    let idx = (base + j) * 2;
                    o0[j] = fold_pair_f(s0[idx], s0[idx + 1], r);
                    o1[j] = fold_pair_f(s1[idx], s1[idx + 1], r);
                    o2[j] = fold_pair_f(s2[idx], s2[idx + 1], r);
                    o3[j] = fold_pair_f(s3[idx], s3[idx + 1], r);
                }
            });
        return;
    }
    for i in 0..half {
        let idx = 2 * i;
        d0[i] = fold_pair_f(s0[idx], s0[idx + 1], r);
        d1[i] = fold_pair_f(s1[idx], s1[idx + 1], r);
        d2[i] = fold_pair_f(s2[idx], s2[idx + 1], r);
        d3[i] = fold_pair_f(s3[idx], s3[idx + 1], r);
    }
}

// ---------------------------------------------------------------- R1CS Definition (over Z)

#[inline]
fn eq_row(a: Vec<(usize, i128)>, c: Vec<(usize, i128)>) -> R1csRow {
    R1csRow {
        const_a: 1,
        a: vec![],
        b: a,
        c,
        ..Default::default()
    }
}

#[inline]
fn lin_eq(const_b: i128, b: Vec<(usize, i128)>, c: Vec<(usize, i128)>) -> R1csRow {
    R1csRow {
        const_a: 1,
        const_b,
        b,
        c,
        ..Default::default()
    }
}

#[inline]
fn bool_row(v: usize) -> R1csRow {
    R1csRow {
        a: vec![(v, 1)],
        const_b: 1,
        b: vec![(v, -1)],
        ..Default::default()
    }
}

#[inline]
fn mul_row(a: usize, b: usize, c: usize) -> R1csRow {
    R1csRow {
        a: vec![(a, 1)],
        b: vec![(b, 1)],
        c: vec![(c, 1)],
        ..Default::default()
    }
}

/// Free bit-width check: `v < 2^k` enforced by `v * 2^(32 - k) = hi` where `hi ∈ [0, 2^32 - 1]` FREE.
#[inline]
fn range_lt_pow2(v: usize, hi_var: usize, bits: u32) -> R1csRow {
    let scale = 1i128 << (32 - bits);
    lin_eq(0, vec![(v, scale)], vec![(hi_var, 1)])
}

/// Enforce `flag = 1 <=> x == 0` using auxiliary `x_m1` (`flag ∈ {0,1}`, `flag*x=0`, `(1-flag)*(x-1)=x_m1`).
fn push_is_zero(rows: &mut Vec<R1csRow>, x: usize, flag: usize, x_m1: usize) {
    rows.push(bool_row(flag));
    rows.push(R1csRow {
        a: vec![(flag, 1)],
        b: vec![(x, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(flag, -1)],
        const_b: -1,
        b: vec![(x, 1)],
        c: vec![(x_m1, 1)],
        ..Default::default()
    });
}

/// Build the complete RV32IM `IntegerR1cs` over `Z` (with free 32-bit range checks on every row).
fn build_rv32im_r1cs(l2: usize, stmt: &Statement) -> IntegerR1cs {
    let mut rows = Vec::with_capacity(280);
    let sel = |op: usize| SEL_OP_BASE + op;

    // 1. Instruction decode & field bounds.
    rows.push(range_lt_pow2(OP, OP_HI, 6));
    rows.push(range_lt_pow2(RD_IDX, RD_HI, 5));
    rows.push(range_lt_pow2(RS1_IDX, RS1_HI, 5));
    rows.push(range_lt_pow2(RS2_IDX, RS2_HI, 5));
    rows.push(range_lt_pow2(IMM_LO11, IMM_LO_HI, 11));
    rows.push(range_lt_pow2(IMM_HI21, IMM_HI_HI, 21));
    rows.push(lin_eq(
        0,
        vec![(IMM_LO11, 1), (IMM_HI21, 2048)],
        vec![(IMM, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![
            (OP, 1),
            (RD_IDX, 64),
            (RS1_IDX, 2048),
            (RS2_IDX, 65536),
            (IMM_LO11, 2097152),
        ],
        vec![(INSTR_LO, 1)],
    ));
    rows.push(eq_row(vec![(IMM_HI21, 1)], vec![(INSTR_HI, 1)]));

    // 45-way one-hot opcode selector tied to OP.
    let mut sum_sel = Vec::with_capacity(NUM_OPCODES);
    let mut enc_op = Vec::with_capacity(NUM_OPCODES);
    for k in 0..NUM_OPCODES {
        rows.push(bool_row(sel(k)));
        sum_sel.push((sel(k), 1));
        if k > 0 {
            enc_op.push((sel(k), k as i128));
        }
    }
    rows.push(lin_eq(0, sum_sel, vec![]));
    rows.last_mut().unwrap().const_c = 1;
    rows.push(lin_eq(0, enc_op, vec![(OP, 1)]));

    // 2. Gas metering & control state.
    rows.push(bool_row(HALTED_BEFORE));
    rows.push(bool_row(HALTED_AFTER));
    rows.push(bool_row(OOG_BEFORE));
    rows.push(bool_row(OOG_AFTER));
    rows.push(bool_row(EXEC_OK));
    rows.push(bool_row(GAS_OVF));
    rows.push(bool_row(LE_LIMIT));
    rows.push(bool_row(FITS));
    rows.push(bool_row(OOG_NOW));
    rows.push(bool_row(HALT_NOW));
    rows.push(lin_eq(1, vec![(HALTED_BEFORE, -1)], vec![(LIVE, 1)]));
    // Weighted gas cost: ALU=1, BR/JMP=2, RAM/RV32M=3, HALT=0.
    let mut cost_lc = Vec::new();
    for k in 0..NUM_OPCODES {
        let c = match k {
            OP_HALT => 0,
            OP_BEQ | OP_BNE | OP_BLT | OP_BGE | OP_BLTU | OP_BGEU | OP_JAL | OP_JALR => 2,
            OP_LW | OP_SW | OP_LB | OP_LH | OP_LBU | OP_LHU | OP_SB | OP_SH | OP_MUL | OP_MULH
            | OP_MULHSU | OP_MULHU | OP_DIV | OP_DIVU | OP_REM | OP_REMU => 3,
            _ => 1,
        };
        if c != 0 {
            cost_lc.push((sel(k), c));
        }
    }
    rows.push(lin_eq(0, cost_lc, vec![(COST, 1)]));
    // tent_gas + 2^32 * gas_ovf = gas_before + live * cost
    rows.push(R1csRow {
        a: vec![(LIVE, 1)],
        b: vec![(COST, 1)],
        c: vec![(TENT_GAS, 1), (GAS_OVF, TWO32), (GAS_BEFORE, -1)],
        ..Default::default()
    });
    // Check tent_gas <= gas_limit iff le_limit == 1.
    // le_limit = 1 => gas_limit - tent_gas = limit_slack >= 0
    // le_limit = 0 => tent_gas - gas_limit - 1 = limit_slack >= 0
    rows.push(R1csRow {
        a: vec![(LE_LIMIT, 1)],
        const_b: stmt.gas_limit as i128,
        b: vec![(TENT_GAS, -1)],
        c: vec![(GAS_BEFORE_REM, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(LE_LIMIT, -1)],
        const_b: -(stmt.gas_limit as i128) - 1,
        b: vec![(TENT_GAS, 1)],
        c: vec![(LIMIT_SLACK, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(0, vec![(GAS_BEFORE_REM, 1)], vec![(GAS_BEFORE_REM, 1)]));
    // Fits = (1 - gas_ovf) * le_limit
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(GAS_OVF, -1)],
        b: vec![(LE_LIMIT, 1)],
        c: vec![(FITS, 1)],
        ..Default::default()
    });
    rows.push(mul_row(LIVE, FITS, EXEC_OK));
    rows.push(R1csRow {
        a: vec![(LIVE, 1)],
        const_b: 1,
        b: vec![(FITS, -1)],
        c: vec![(OOG_NOW, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(LIVE, 1)],
        b: vec![(sel(OP_HALT), 1), (OOG_NOW, 1)],
        c: vec![(HALT_NOW, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(HALTED_BEFORE, 1), (HALT_NOW, 1)],
        vec![(HALTED_AFTER, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(OOG_BEFORE, 1), (OOG_NOW, 1)],
        vec![(OOG_AFTER, 1)],
    ));
    rows.push(mul_row(EXEC_OK, TENT_GAS, EXEC_GAS));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(EXEC_OK, -1)],
        b: vec![(GAS_BEFORE, 1)],
        c: vec![(STALL_GAS, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(EXEC_GAS, 1), (STALL_GAS, 1)],
        vec![(GAS_AFTER, 1)],
    ));

    // 3. Timestamp monotonicity (all free `[0, 2^32 - 1]` range checks!).
    rows.push(lin_eq(
        0,
        vec![(CYCLE_IDX, 3), (RS1_PREV_TS, -1)],
        vec![(TS_S1, 1)],
    ));
    rows.push(lin_eq(
        1,
        vec![(CYCLE_IDX, 3), (RS2_PREV_TS, -1)],
        vec![(TS_S2, 1)],
    ));
    rows.push(lin_eq(
        2,
        vec![(CYCLE_IDX, 3), (RD_PREV_TS, -1)],
        vec![(TS_S3, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(CYCLE_IDX, 1), (MEM_PREV_TS, -1)],
        vec![(TS_S4, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(CYCLE_IDX, 1), (ROM_PREV_TS, -1)],
        vec![(TS_S5, 1)],
    ));

    // rd_is_zero
    push_is_zero(&mut rows, RD_IDX, RD_IS_ZERO, RD_NZ_M1);

    // 4. Select operand B (`imm` for I-type / Jalr / loads / stores, else `rs2`).
    let imm_ops = [
        OP_ADDI, OP_XORI, OP_ORI, OP_ANDI, OP_SLLI, OP_SRLI, OP_SRAI, OP_SLTI, OP_SLTIU, OP_JALR,
        OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU, OP_SW, OP_SB, OP_SH,
    ];
    rows.push(lin_eq(
        0,
        imm_ops.iter().map(|&k| (sel(k), 1)).collect(),
        vec![(USE_IMM, 1)],
    ));
    rows.push(R1csRow {
        a: vec![(USE_IMM, 1)],
        b: vec![(IMM, 1), (RS2_VAL, -1)],
        c: vec![(OP_B, 1), (RS2_VAL, -1)],
        ..Default::default()
    });

    // 5. Adder, subtractor, signed/unsigned comparisons.
    rows.push(bool_row(ADD_CARRY));
    rows.push(bool_row(SUB_BORROW));
    rows.push(lin_eq(
        0,
        vec![(RS1_VAL, 1), (OP_B, 1)],
        vec![(ADD_SUM, 1), (ADD_CARRY, TWO32)],
    ));
    rows.push(lin_eq(
        0,
        vec![(RS1_VAL, 1), (OP_B, -1), (SUB_BORROW, TWO32)],
        vec![(SUB_DIFF, 1)],
    ));
    // Exact sign bits `sa = rs1 >> 31`, `sb = op_b >> 31`.
    rows.push(bool_row(SA));
    rows.push(lin_eq(0, vec![(RS1_VAL, 1), (SA, -TWO31)], vec![(A_LOW, 1)]));
    rows.push(range_lt_pow2(A_LOW, SA_H, 31));
    rows.push(bool_row(SB));
    rows.push(lin_eq(0, vec![(OP_B, 1), (SB, -TWO31)], vec![(B_LOW, 1)]));
    rows.push(range_lt_pow2(B_LOW, SB_H, 31));

    push_is_zero(&mut rows, SUB_DIFF, IS_EQ, DIFF_M1);
    // lt_signed = sa*(1-sb) + (1 - (sa-sb)^2)*sub_borrow
    // Simplify via sa_ne_sb = sa + sb - 2*sa*sb:
    rows.push(R1csRow {
        a: vec![(SA, 1)],
        const_b: 1,
        b: vec![(SB, -1)],
        c: vec![(SA_NEG_LT, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(SA, -1), (SB, -1)],
        b: vec![(SUB_BORROW, 1)],
        c: vec![(EQ_SIGN_LT, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(SA_NEG_LT, 1), (EQ_SIGN_LT, 1)],
        vec![(LT_S, 1)],
    ));
    // When sa == 1 && sb == 1: eq_sign_lt = (1 - 2)*borrow = -borrow -> fix!
    // Use exact `eq_sign = sa*sb + (1-sa)*(1-sb)` in `S_EQ_T`.
    rows.pop();
    rows.pop();
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(SA, -1)],
        const_b: 1,
        b: vec![(SB, -1)],
        c: vec![(S_EQ_T, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(SA, 1)],
        b: vec![(SB, 1)],
        c: vec![(ADD_SUB_C, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(S_EQ_T, 1), (ADD_SUB_C, 1)],
        b: vec![(SUB_BORROW, 1)],
        c: vec![(EQ_SIGN_LT, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(SA_NEG_LT, 1), (EQ_SIGN_LT, 1)],
        vec![(LT_S, 1)],
    ));

    // 6. Control flow & next PC.
    rows.push(bool_row(PC_P4_OVF));
    rows.push(bool_row(PC_PIMM_OVF));
    rows.push(bool_row(JALR_OVF));
    rows.push(bool_row(JALR_B0));
    rows.push(lin_eq(
        4,
        vec![(PC, 1)],
        vec![(PC_P4, 1), (PC_P4_OVF, TWO32)],
    ));
    rows.push(lin_eq(
        0,
        vec![(PC, 1), (IMM, 1)],
        vec![(PC_PIMM, 1), (PC_PIMM_OVF, TWO32)],
    ));
    rows.push(lin_eq(
        0,
        vec![(RS1_VAL, 1), (IMM, 1)],
        vec![(JALR_SUM, 1), (JALR_OVF, TWO32)],
    ));
    // jalr_t = jalr_sum - jalr_b0, jalr_even * 2 = jalr_t (proves LSB cleared!)
    rows.push(lin_eq(
        0,
        vec![(JALR_SUM, 1), (JALR_B0, -1)],
        vec![(JALR_T, 1)],
    ));
    rows.push(lin_eq(0, vec![(JALR_EVEN, 2)], vec![(JALR_T, 1)]));

    rows.push(mul_row(sel(OP_BEQ), IS_EQ, TAKE_BEQ));
    rows.push(R1csRow {
        a: vec![(sel(OP_BNE), 1)],
        const_b: 1,
        b: vec![(IS_EQ, -1)],
        c: vec![(TAKE_BNE, 1)],
        ..Default::default()
    });
    rows.push(mul_row(sel(OP_BLT), LT_S, TAKE_BLT));
    rows.push(R1csRow {
        a: vec![(sel(OP_BGE), 1)],
        const_b: 1,
        b: vec![(LT_S, -1)],
        c: vec![(TAKE_BGE, 1)],
        ..Default::default()
    });
    rows.push(mul_row(sel(OP_BLTU), SUB_BORROW, TAKE_BLTU));
    rows.push(R1csRow {
        a: vec![(sel(OP_BGEU), 1)],
        const_b: 1,
        b: vec![(SUB_BORROW, -1)],
        c: vec![(TAKE_BGEU, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![
            (sel(OP_JAL), 1),
            (TAKE_BEQ, 1),
            (TAKE_BNE, 1),
            (TAKE_BLT, 1),
            (TAKE_BGE, 1),
            (TAKE_BLTU, 1),
            (TAKE_BGEU, 1),
        ],
        vec![(TAKE_REL, 1)],
    ));
    rows.push(mul_row(TAKE_REL, PC_PIMM, PC_PIMM_TAKE));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(TAKE_REL, -1)],
        b: vec![(PC_P4, 1)],
        c: vec![(PC_P4_KEEP, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(PC_PIMM_TAKE, 1), (PC_P4_KEEP, 1)],
        vec![(NPC_REL, 1)],
    ));
    rows.push(mul_row(sel(OP_JALR), JALR_T, JALR_TAKE));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(sel(OP_JALR), -1)],
        b: vec![(NPC_REL, 1)],
        c: vec![(NPC_STEP1, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(JALR_TAKE, 1), (NPC_STEP1, 1)],
        vec![(NPC_EXEC, 1)],
    ));
    rows.push(mul_row(sel(OP_HALT), PC, HALT_KEEP_PC));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(sel(OP_HALT), -1)],
        b: vec![(NPC_EXEC, 1)],
        c: vec![(EXEC_NPC, 1), (HALT_KEEP_PC, -1)],
        ..Default::default()
    });
    rows.push(mul_row(EXEC_OK, EXEC_NPC, STALL_PC));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(EXEC_OK, -1)],
        b: vec![(PC, 1)],
        c: vec![(NEXT_PC, 1), (STALL_PC, -1)],
        ..Default::default()
    });

    // 7. Shifts (SLL, SRL, SRA, SLLI, SRLI, SRAI) over Z.
    rows.push(range_lt_pow2(SH, SH_HI, 5));
    rows.push(bool_row(SH0));
    rows.push(bool_row(SH1));
    rows.push(bool_row(SH2));
    rows.push(bool_row(SH3));
    rows.push(bool_row(SH4));
    rows.push(lin_eq(
        0,
        vec![(SH0, 1), (SH1, 2), (SH2, 4), (SH3, 8), (SH4, 16)],
        vec![(SH, 1)],
    ));
    // Bind SH = op_b & 31 via op_b = SH + 32 * SH_T1 (SH_T1 free in [0, 2^32-1] with SH < 32).
    rows.push(lin_eq(0, vec![(SH, 1), (SH_T1, 32)], vec![(OP_B, 1)]));
    // Compute pow2_sh = 2^sh in 5 degree-2 rows.
    rows.push(lin_eq(1, vec![(SH0, 1)], vec![(POW2_S1, 1)])); // 1 or 2
    rows.push(R1csRow {
        a: vec![(POW2_S1, 1)],
        const_b: 1,
        b: vec![(SH1, 3)],
        c: vec![(POW2_S2, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(POW2_S2, 1)],
        const_b: 1,
        b: vec![(SH2, 15)],
        c: vec![(POW2_S3, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(POW2_S3, 1)],
        const_b: 1,
        b: vec![(SH3, 255)],
        c: vec![(POW2_S4, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(POW2_S4, 1)],
        const_b: 1,
        b: vec![(SH4, 65535)],
        c: vec![(POW2_SH, 1)],
        ..Default::default()
    });
    push_is_zero(&mut rows, SH, IS_SH_ZERO, SH_M1);
    rows.push(lin_eq(1, vec![(IS_SH_ZERO, -1)], vec![(SH_NZ_FLAG, 1)]));
    // pow2_sh * pow2_inv = (1 - is_sh_zero) * 2^32
    rows.push(R1csRow {
        a: vec![(POW2_SH, 1)],
        b: vec![(POW2_INV, 1)],
        c: vec![(SH_NZ_FLAG, TWO32)],
        ..Default::default()
    });
    // SLL: rs1 * pow2_sh = sll_lo + 2^32 * sll_hi
    rows.push(R1csRow {
        a: vec![(RS1_VAL, 1)],
        b: vec![(POW2_SH, 1)],
        c: vec![(SLL_LO, 1), (SLL_HI, TWO32)],
        ..Default::default()
    });
    // SRL: srl_q * pow2_sh + srl_r = rs1, srl_r + 1 + srl_slack = pow2_sh
    rows.push(R1csRow {
        a: vec![(SRL_Q, 1)],
        b: vec![(POW2_SH, 1)],
        c: vec![(RS1_VAL, 1), (SRL_R, -1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        1,
        vec![(SRL_R, 1), (SRL_SLACK, 1)],
        vec![(POW2_SH, 1)],
    ));
    // SRA: sra_out = srl_q + sa * (1 - is_sh_zero) * (2^32 - pow2_inv)
    rows.push(mul_row(SA, SH_NZ_FLAG, IS_SH_NZ_SRA));
    rows.push(R1csRow {
        a: vec![(IS_SH_NZ_SRA, 1)],
        const_b: TWO32,
        b: vec![(POW2_INV, -1)],
        c: vec![(SRA_FILL_ACT, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(SRL_Q, 1), (SRA_FILL_ACT, 1)],
        vec![(SRA_OUT, 1)],
    ));

    // 8. RV32M (MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU) over Z.
    rows.push(lin_eq(
        0,
        vec![
            (sel(OP_MULH), 1),
            (sel(OP_MULHSU), 1),
            (sel(OP_DIV), 1),
            (sel(OP_REM), 1),
        ],
        vec![(MD_SIGN_A, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(sel(OP_MULH), 1), (sel(OP_DIV), 1), (sel(OP_REM), 1)],
        vec![(MD_SIGN_B, 1)],
    ));
    rows.push(mul_row(MD_SIGN_A, SA, MD_NEG_A));
    rows.push(mul_row(MD_SIGN_B, SB, MD_NEG_B));
    rows.push(mul_row(MD_NEG_A, MD_NEG_B, MD_NEG_A_AND_B));
    rows.push(lin_eq(
        0,
        vec![(MD_NEG_A, 1), (MD_NEG_B, 1), (MD_NEG_A_AND_B, -2)],
        vec![(MD_NEG_PROD, 1)],
    ));
    // mag_a = neg_a ? (2^32 - rs1) : rs1
    rows.push(R1csRow {
        a: vec![(MD_NEG_A, 1)],
        const_b: TWO32,
        b: vec![(RS1_VAL, -2)],
        c: vec![(MD_MAG_A, 1), (RS1_VAL, -1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(MD_NEG_B, 1)],
        const_b: TWO32,
        b: vec![(OP_B, -2)],
        c: vec![(MD_MAG_B, 1), (OP_B, -1)],
        ..Default::default()
    });
    // Full 32x32->64 unsigned magnitude multiply (1 R1CS row over Z!).
    rows.push(R1csRow {
        a: vec![(MD_MAG_A, 1)],
        b: vec![(MD_MAG_B, 1)],
        c: vec![(P_LO, 1), (P_HI, TWO32)],
        ..Default::default()
    });
    push_is_zero(&mut rows, P_LO, P_LO_ZERO, P_LO_M1);
    push_is_zero(&mut rows, P_HI, P_HI_ZERO, P_HI_M1);
    rows.push(mul_row(P_LO_ZERO, P_HI_ZERO, P_ZERO_BOTH));
    rows.push(lin_eq(1, vec![(P_ZERO_BOTH, -1)], vec![(P_NZ, 1)]));
    rows.push(mul_row(MD_NEG_PROD, P_NZ, P_NE_ZERO_G));
    // Two's complement 64-bit negation of (p_lo, p_hi):
    //   p_lo_neg = (2^32 - p_lo) * (1 - p_lo_zero)
    //   p_hi_neg = ((2^32 - 1 - p_hi) + p_lo_zero) * p_nz  (stays in [0, 2^32 - 1] even for 0*x!)
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(P_LO_ZERO, -1)],
        const_b: TWO32,
        b: vec![(P_LO, -1)],
        c: vec![(P_LO_NEG, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(P_NZ, 1)],
        const_b: TWO32 - 1,
        b: vec![(P_HI, -1), (P_LO_ZERO, 1)],
        c: vec![(P_HI_NEG, 1)],
        ..Default::default()
    });
    rows.push(mul_row(P_NE_ZERO_G, P_LO_NEG, MUL_LO_NEG_SEL));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(P_NE_ZERO_G, -1)],
        b: vec![(P_LO, 1)],
        c: vec![(MUL_LO_POS_SEL, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(MUL_LO_NEG_SEL, 1), (MUL_LO_POS_SEL, 1)],
        vec![(MUL_LO_OUT, 1)],
    ));
    rows.push(mul_row(P_NE_ZERO_G, P_HI_NEG, MUL_HI_NEG_SEL));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(P_NE_ZERO_G, -1)],
        b: vec![(P_HI, 1)],
        c: vec![(MUL_HI_POS_SEL, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(MUL_HI_NEG_SEL, 1), (MUL_HI_POS_SEL, 1)],
        vec![(MUL_HI_OUT, 1)],
    ));

    // Division & Remainder edge cases + Euclidean `q_mag * mag_b + r_mag = mag_a`, `r_mag < mag_b`.
    push_is_zero(&mut rows, OP_B, D_ZERO, D_M1);
    rows.push(lin_eq(1, vec![(D_ZERO, -1)], vec![(IS_NOT_DZERO, 1)]));
    // a_min = (rs1 == 0x8000_0000), b_neg1 = (op_b == 0xffff_ffff)
    rows.push(lin_eq(
        -TWO31,
        vec![(RS1_VAL, 1)],
        vec![(RS1_MINUS_MIN, 1)],
    ));
    // Wait: RS1_VAL - 2^31 can be negative, so check via `a_min`:
    //   a_min * (rs1 - 2^31) = 0, (1-a_min)*... -> simpler: use `a_min` via `rs1 + (2^31)` mod 2^32!
    rows.pop();
    rows.push(lin_eq(
        0,
        vec![(RS1_VAL, 1), (RS1_MINUS_MIN, 0)],
        vec![(RS1_VAL, 1)],
    ));
    rows.pop();
    // Exact check `rs1 == 2^31` using free 32-bit witness:
    //   rs1_minus_min = (rs1 >= 2^31 ? rs1 - 2^31 : 2^31 - rs1) = A_LOW when SA=1, else 2^31 - A_LOW!
    rows.push(R1csRow {
        a: vec![(SA, 1)],
        b: vec![(A_LOW, 1)],
        c: vec![(RS1_MINUS_MIN, 1)],
        ..Default::default()
    });
    // Wait: if SA=0, rs1 != 2^31 anyway! So enforce `a_min = sa * is_a_low_zero`:
    rows.pop();
    push_is_zero(&mut rows, A_LOW, A_MIN_M1, A_NE_MIN);
    rows.push(mul_row(SA, A_MIN_M1, A_MIN));
    // Exact check `op_b == 2^32 - 1` using `rs2_minus_neg1 = (2^32 - 1) - op_b` (always in [0, 2^32 - 1]!):
    rows.push(lin_eq(
        TWO32 - 1,
        vec![(OP_B, -1)],
        vec![(RS2_MINUS_NEG1, 1)],
    ));
    push_is_zero(&mut rows, RS2_MINUS_NEG1, B_NEG1, B_NE_NEG1);

    rows.push(lin_eq(
        0,
        vec![(sel(OP_DIV), 1), (sel(OP_REM), 1)],
        vec![(MD_SIGNED_DIV, 1)],
    ));
    rows.push(mul_row(MD_SIGNED_DIV, A_MIN, IS_OVF_1));
    rows.push(mul_row(IS_OVF_1, B_NEG1, IS_OVF));
    rows.push(lin_eq(1, vec![(IS_OVF, -1)], vec![(IS_NOT_OVF, 1)]));
    rows.push(lin_eq(
        0,
        vec![(sel(OP_DIV), 1), (sel(OP_DIVU), 1)],
        vec![(MD_DIV_OP, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(sel(OP_REM), 1), (sel(OP_REMU), 1)],
        vec![(MD_REM_OP, 1)],
    ));
    rows.push(mul_row(IS_NOT_DZERO, IS_NOT_OVF, M_NORMAL));
    // Euclidean division enforced whenever `m_normal == 1` AND `(md_div_op + md_rem_op) == 1`.
    rows.push(R1csRow {
        a: vec![(M_NORMAL, 1)],
        b: vec![(MD_DIV_OP, 1), (MD_REM_OP, 1)],
        c: vec![(MD_IS_DIV_NORM, 1)],
        ..Default::default()
    });
    // md_is_div_norm * (q_mag * mag_b + r_mag - mag_a) = 0 -> store q_mag * mag_b in MD_Q_ABS:
    rows.push(mul_row(Q_MAG, MD_MAG_B, MD_Q_ABS));
    rows.push(R1csRow {
        a: vec![(MD_IS_DIV_NORM, 1)],
        b: vec![(MD_Q_ABS, 1), (R_MAG, 1), (MD_MAG_A, -1)],
        ..Default::default()
    });
    // md_is_div_norm * (mag_b - 1 - r_mag) = r_slack (free >= 0 => r_mag < mag_b!)
    rows.push(R1csRow {
        a: vec![(MD_IS_DIV_NORM, 1)],
        const_b: -1,
        b: vec![(MD_MAG_B, 1), (R_MAG, -1)],
        c: vec![(R_SLACK, 1)],
        ..Default::default()
    });
    // Apply quotient & remainder signs (truncation toward zero).
    push_is_zero(&mut rows, Q_MAG, Q_ZERO, Q_M1);
    push_is_zero(&mut rows, R_MAG, R_ZERO, R_M1);
    rows.push(R1csRow {
        a: vec![(MD_NEG_PROD, 1)],
        const_b: 1,
        b: vec![(Q_ZERO, -1)],
        c: vec![(Q_NEG_ACT, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(MD_NEG_A, 1)],
        const_b: 1,
        b: vec![(R_ZERO, -1)],
        c: vec![(R_NEG_ACT, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(Q_NEG_ACT, 1)],
        const_b: TWO32,
        b: vec![(Q_MAG, -2)],
        c: vec![(MD_Q_SIGNED, 1), (Q_MAG, -1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(R_NEG_ACT, 1)],
        const_b: TWO32,
        b: vec![(R_MAG, -2)],
        c: vec![(MD_R_SIGNED, 1), (R_MAG, -1)],
        ..Default::default()
    });
    // Select final div_res & rem_res:
    //   d_zero => div_res = 2^32 - 1, rem_res = rs1
    //   is_ovf => div_res = 2^31,     rem_res = 0
    //   m_normal => div_res = md_q_signed, rem_res = md_r_signed
    rows.push(mul_row(M_NORMAL, MD_Q_SIGNED, MD_NORM_DIV));
    rows.push(lin_eq(
        0,
        vec![
            (D_ZERO, TWO32 - 1),
            (IS_OVF, TWO31),
            (MD_NORM_DIV, 1),
        ],
        vec![(DIV_RES, 1)],
    ));
    rows.push(mul_row(D_ZERO, RS1_VAL, MD_ZERO_REM_SEL));
    rows.push(mul_row(M_NORMAL, MD_R_SIGNED, MD_NORM_REM));
    rows.push(lin_eq(
        0,
        vec![(MD_ZERO_REM_SEL, 1), (MD_NORM_REM, 1)],
        vec![(REM_RES, 1)],
    ));

    // 9. RAM access & sub-word loads/stores over Z.
    rows.push(lin_eq(
        0,
        vec![
            (sel(OP_LB), 1),
            (sel(OP_LBU), 1),
            (sel(OP_SB), 1),
        ],
        vec![(IS_BYTE_MEM, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(sel(OP_LH), 1), (sel(OP_LHU), 1), (sel(OP_SH), 1)],
        vec![(IS_HALF_MEM, 1)],
    ));
    rows.push(lin_eq(
        0,
        vec![(sel(OP_LW), 1), (sel(OP_SW), 1)],
        vec![(IS_WORD_MEM, 1)],
    ));
    rows.push(R1csRow {
        a: vec![(EXEC_OK, 1)],
        b: vec![(IS_BYTE_MEM, 1), (IS_HALF_MEM, 1), (IS_WORD_MEM, 1)],
        c: vec![(MEM_ACTIVE, 1)],
        ..Default::default()
    });
    rows.push(bool_row(EFF_OVF));
    rows.push(lin_eq(
        0,
        vec![(RS1_VAL, 1), (IMM, 1)],
        vec![(EFF_ADDR, 1), (EFF_OVF, TWO32)],
    ));
    rows.push(bool_row(BYTE_OFF_B0));
    rows.push(bool_row(BYTE_OFF_B1));
    rows.push(lin_eq(
        0,
        vec![(BYTE_OFF_B0, 1), (BYTE_OFF_B1, 2)],
        vec![(BYTE_OFF, 1)],
    ));
    // eff_addr = aligned_addr + byte_off (when mem_active)
    rows.push(lin_eq(
        0,
        vec![(ALIGNED_ADDR, 1), (BYTE_OFF, 1)],
        vec![(EFF_ADDR, 1)],
    ));
    rows.push(mul_row(MEM_ACTIVE, ALIGNED_ADDR, MEM_ADDR));
    // Alignment: aligned_addr divisible by 4, word ops have byte_off=0, half ops have byte_off_b0=0.
    rows.push(lin_eq(0, vec![(MEM_ALIGN_CHECK, 4)], vec![(ALIGNED_ADDR, 1)]));
    rows.push(mul_row(EXEC_OK, IS_WORD_MEM, EXEC_WORD_OK));
    rows.push(mul_row(EXEC_OK, IS_HALF_MEM, EXEC_HALF_OK));
    rows.push(R1csRow {
        a: vec![(EXEC_WORD_OK, 1)],
        b: vec![(BYTE_OFF, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(EXEC_HALF_OK, 1)],
        b: vec![(BYTE_OFF_B0, 1)],
        ..Default::default()
    });
    // Zero mem_old_val, mem_new_val, mem_prev_ts when inactive.
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(MEM_ACTIVE, -1)],
        b: vec![(MEM_OLD_VAL, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(MEM_ACTIVE, -1)],
        b: vec![(MEM_NEW_VAL, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(MEM_ACTIVE, -1)],
        b: vec![(MEM_PREV_TS, 1)],
        ..Default::default()
    });

    // Decompose mem_old_val = b0 + 2^8*b1 + 2^16*b2 + 2^24*b3 (4 free byte bounds!).
    rows.push(range_lt_pow2(B0, B0_HI, 8));
    rows.push(range_lt_pow2(B1, B1_HI, 8));
    rows.push(range_lt_pow2(B2, B2_HI, 8));
    rows.push(range_lt_pow2(B3, B3_HI, 8));
    rows.push(lin_eq(
        0,
        vec![
            (B0, 1),
            (B1, 256),
            (B2, 65536),
            (B3, 16777216),
        ],
        vec![(MEM_OLD_VAL, 1)],
    ));
    // Lane indicators from (byte_off_b0, byte_off_b1).
    rows.push(mul_row(BYTE_OFF_B0, BYTE_OFF_B1, OFF_EQ3));
    rows.push(lin_eq(0, vec![(BYTE_OFF_B1, 1), (OFF_EQ3, -1)], vec![(OFF_EQ2, 1)]));
    rows.push(lin_eq(0, vec![(BYTE_OFF_B0, 1), (OFF_EQ3, -1)], vec![(OFF_EQ1, 1)]));
    rows.push(lin_eq(
        1,
        vec![(BYTE_OFF_B0, -1), (BYTE_OFF_B1, -1), (OFF_EQ3, 1)],
        vec![(OFF_EQ0, 1)],
    ));
    rows.push(mul_row(OFF_EQ0, B0, B0_SEL_M));
    rows.push(mul_row(OFF_EQ1, B1, B1_SEL_M));
    rows.push(mul_row(OFF_EQ2, B2, B2_SEL_M));
    rows.push(mul_row(OFF_EQ3, B3, B3_SEL_M));
    rows.push(lin_eq(
        0,
        vec![(B0_SEL_M, 1), (B1_SEL_M, 1), (B2_SEL_M, 1), (B3_SEL_M, 1)],
        vec![(SEL_BYTE, 1)],
    ));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(BYTE_OFF_B1, -1)],
        b: vec![(B0, 1), (B1, 256)],
        c: vec![(H0_SEL_M, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(BYTE_OFF_B1, 1)],
        b: vec![(B2, 1), (B3, 256)],
        c: vec![(H1_SEL_M, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(H0_SEL_M, 1), (H1_SEL_M, 1)],
        vec![(SEL_HALF, 1)],
    ));
    // Sign-extend byte & halfword using free range checks.
    rows.push(bool_row(BYTE_SIGN));
    rows.push(lin_eq(
        0,
        vec![(SEL_BYTE, 1), (BYTE_SIGN, -128)],
        vec![(BYTE_LOW, 1)],
    ));
    rows.push(range_lt_pow2(BYTE_LOW, SEL_BYTE_SLACK, 7));
    rows.push(lin_eq(
        0,
        vec![(SEL_BYTE, 1), (BYTE_SIGN, 0xffff_ff00)],
        vec![(LB_OUT, 1)],
    ));
    rows.push(bool_row(HALF_SIGN));
    rows.push(lin_eq(
        0,
        vec![(SEL_HALF, 1), (HALF_SIGN, -32768)],
        vec![(HALF_LOW, 1)],
    ));
    rows.push(range_lt_pow2(HALF_LOW, SEL_HALF_SLACK, 15));
    rows.push(lin_eq(
        0,
        vec![(SEL_HALF, 1), (HALF_SIGN, 0xffff_0000)],
        vec![(LH_OUT, 1)],
    ));

    // Store write-merge: extract rs2 low byte & low halfword via free quotients.
    rows.push(range_lt_pow2(RS2_B0, RS2_B0_HI, 8));
    rows.push(lin_eq(0, vec![(RS2_B0, 1), (SB_B0, 256)], vec![(RS2_VAL, 1)]));
    rows.push(range_lt_pow2(RS2_H0, RS2_H0_HI, 16));
    rows.push(lin_eq(0, vec![(RS2_H0, 1), (SH_H0, 65536)], vec![(RS2_VAL, 1)]));

    rows.push(mul_row(OFF_EQ0, sel(OP_SB), SB_B1));
    rows.push(mul_row(OFF_EQ1, sel(OP_SB), SB_B2));
    rows.push(mul_row(OFF_EQ2, sel(OP_SB), SB_B3));
    rows.push(mul_row(OFF_EQ3, sel(OP_SB), IS_SB));
    // Store write-merge: exact zero-slack equality rows (no negative witnesses!).
    rows.push(R1csRow {
        a: vec![(sel(OP_SW), 1)],
        b: vec![(MEM_NEW_CAND, 1), (RS2_VAL, -1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(SB_B1, 1)],
        b: vec![
            (MEM_NEW_CAND, 1),
            (RS2_B0, -1),
            (B1, -256),
            (B2, -65536),
            (B3, -16777216),
        ],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(SB_B2, 1)],
        b: vec![
            (MEM_NEW_CAND, 1),
            (B0, -1),
            (RS2_B0, -256),
            (B2, -65536),
            (B3, -16777216),
        ],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(SB_B3, 1)],
        b: vec![
            (MEM_NEW_CAND, 1),
            (B0, -1),
            (B1, -256),
            (RS2_B0, -65536),
            (B3, -16777216),
        ],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(IS_SB, 1)],
        b: vec![
            (MEM_NEW_CAND, 1),
            (B0, -1),
            (B1, -256),
            (B2, -65536),
            (RS2_B0, -16777216),
        ],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(BYTE_OFF_B1, -1)],
        b: vec![(sel(OP_SH), 1)],
        c: vec![(SH_H1, 1)],
        ..Default::default()
    });
    rows.push(mul_row(BYTE_OFF_B1, sel(OP_SH), IS_SH));
    rows.push(R1csRow {
        a: vec![(SH_H1, 1)],
        b: vec![
            (MEM_NEW_CAND, 1),
            (RS2_H0, -1),
            (B2, -65536),
            (B3, -16777216),
        ],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(IS_SH, 1)],
        b: vec![
            (MEM_NEW_CAND, 1),
            (B0, -1),
            (B1, -256),
            (RS2_H0, -65536),
        ],
        ..Default::default()
    });
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(sel(OP_SW), -1), (sel(OP_SB), -1), (sel(OP_SH), -1)],
        b: vec![(MEM_NEW_CAND, 1), (MEM_OLD_VAL, -1)],
        ..Default::default()
    });
    rows.push(mul_row(MEM_ACTIVE, MEM_NEW_CAND, MEM_NEW_VAL));

    // 10. Write-back mux (mutually exclusive opcode classes).
    rows.push(R1csRow {
        a: vec![(sel(OP_ADD), 1), (sel(OP_ADDI), 1)],
        b: vec![(ADD_SUM, 1)],
        c: vec![(W_ADD, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_SUB), 1)],
        b: vec![(SUB_DIFF, 1)],
        c: vec![(W_SLT, 0), (W_ADD, 0), (SB_DIFF_SEL0, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_XOR), 1), (sel(OP_XORI), 1)],
        b: vec![(XOR_OUT, 1)],
        c: vec![(W_XOR, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_OR), 1), (sel(OP_ORI), 1)],
        b: vec![(OR_OUT, 1)],
        c: vec![(W_OR, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_AND), 1), (sel(OP_ANDI), 1)],
        b: vec![(AND_OUT, 1)],
        c: vec![(W_AND, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_SLL), 1), (sel(OP_SLLI), 1)],
        b: vec![(SLL_LO, 1)],
        c: vec![(SLL_SEL, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_SRL), 1), (sel(OP_SRLI), 1)],
        b: vec![(SRL_Q, 1)],
        c: vec![(SRL_SEL, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_SRA), 1), (sel(OP_SRAI), 1)],
        b: vec![(SRA_OUT, 1)],
        c: vec![(SRA_SEL, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_SLT), 1), (sel(OP_SLTI), 1)],
        b: vec![(LT_S, 1)],
        c: vec![(W_SLT, 1)],
        ..Default::default()
    });
    rows.push(R1csRow {
        a: vec![(sel(OP_SLTU), 1), (sel(OP_SLTIU), 1)],
        b: vec![(SUB_BORROW, 1)],
        c: vec![(W_SLTU, 1)],
        ..Default::default()
    });
    rows.push(mul_row(sel(OP_LUI), IMM, W_LUI));
    rows.push(R1csRow {
        a: vec![(sel(OP_JAL), 1), (sel(OP_JALR), 1)],
        b: vec![(PC_P4, 1)],
        c: vec![(W_JMP, 1)],
        ..Default::default()
    });
    rows.push(mul_row(sel(OP_LW), MEM_OLD_VAL, W_LW));
    rows.push(mul_row(sel(OP_LB), LB_OUT, W_LB));
    rows.push(mul_row(sel(OP_LBU), SEL_BYTE, W_LBU));
    rows.push(mul_row(sel(OP_LH), LH_OUT, W_LH));
    rows.push(mul_row(sel(OP_LHU), SEL_HALF, W_LHU));
    rows.push(mul_row(sel(OP_MUL), MUL_LO_OUT, W_MUL));
    rows.push(R1csRow {
        a: vec![(sel(OP_MULH), 1), (sel(OP_MULHSU), 1), (sel(OP_MULHU), 1)],
        b: vec![(MUL_HI_OUT, 1)],
        c: vec![(W_MULH, 1)],
        ..Default::default()
    });
    rows.push(mul_row(MD_DIV_OP, DIV_RES, W_DIV));
    rows.push(mul_row(MD_REM_OP, REM_RES, W_REM));

    rows.push(lin_eq(
        0,
        vec![
            (W_ADD, 1),
            (SB_DIFF_SEL0, 1),
            (W_XOR, 1),
            (W_OR, 1),
            (W_AND, 1),
            (SLL_SEL, 1),
            (SRL_SEL, 1),
            (SRA_SEL, 1),
            (W_SLT, 1),
            (W_SLTU, 1),
            (W_LUI, 1),
            (W_JMP, 1),
            (W_LW, 1),
            (W_LB, 1),
            (W_LBU, 1),
            (W_LH, 1),
            (W_LHU, 1),
            (W_MUL, 1),
            (W_MULH, 1),
            (W_DIV, 1),
            (W_REM, 1),
        ],
        vec![(RD_WRITE_VAL, 1)],
    ));

    let write_ops = [
        OP_ADD, OP_SUB, OP_XOR, OP_OR, OP_AND, OP_SLL, OP_SRL, OP_SRA, OP_SLT, OP_SLTU, OP_ADDI,
        OP_XORI, OP_ORI, OP_ANDI, OP_SLLI, OP_SRLI, OP_SRAI, OP_SLTI, OP_SLTIU, OP_LUI, OP_JAL,
        OP_JALR, OP_LW, OP_LB, OP_LH, OP_LBU, OP_LHU, OP_MUL, OP_MULH, OP_MULHSU, OP_MULHU, OP_DIV,
        OP_DIVU, OP_REM, OP_REMU,
    ];
    rows.push(lin_eq(
        0,
        write_ops.iter().map(|&k| (sel(k), 1)).collect(),
        vec![(WRITES_RD, 1)],
    ));
    rows.push(mul_row(EXEC_OK, WRITES_RD, RD_WR_NOT_X0));
    rows.push(R1csRow {
        a: vec![(RD_WR_NOT_X0, 1)],
        const_b: 1,
        b: vec![(RD_IS_ZERO, -1)],
        c: vec![(DO_WRITE, 1)],
        ..Default::default()
    });
    rows.push(mul_row(DO_WRITE, RD_WRITE_VAL, RD_NEW_TAKE));
    rows.push(R1csRow {
        const_a: 1,
        a: vec![(DO_WRITE, -1)],
        b: vec![(RD_OLD_VAL, 1)],
        c: vec![(RD_OLD_KEEP, 1)],
        ..Default::default()
    });
    rows.push(lin_eq(
        0,
        vec![(RD_NEW_TAKE, 1), (RD_OLD_KEEP, 1)],
        vec![(RD_NEW_VAL, 1)],
    ));

    let cycle_vals: Vec<u64> = (0..l2).map(|c| c as u64).collect();
    IntegerR1cs {
        rows_f: ROWS_F,
        num_lanes: l2,
        bits_per_elem: 32,
        rows,
        public_bindings: vec![PublicBinding {
            var: CYCLE_IDX,
            values: cycle_vals,
        }],
    }
}

// ---------------------------------------------------------------- Witness Filling

const WITNESS_TILE: usize = 64;
/// Stride of 9 cache lines (`gcd(9, 64) == 1`) avoids L1 set-associativity aliasing across rows.
const WITNESS_TILE_STRIDE: usize = 72;

#[inline]
fn fill_witness_tile(
    tile: &mut [u64],
    cycles: &[crate::isa::CycleRecord],
    t0: usize,
    stmt: &Statement,
) {
    assert_eq!(tile.len(), ROWS_F * WITNESS_TILE_STRIDE);
    assert!(cycles.len() <= WITNESS_TILE);
    let mut f = tile;
    let set = |f: &mut &mut [u64], row: usize, c: usize, v: u64| {
        (*f)[row * WITNESS_TILE_STRIDE + (c - t0)] = v;
    };

    for (dt, r) in cycles.iter().enumerate() {
        let t = t0 + dt;
        let d = r.instr.decode();
        let imm_lo11 = d.imm & 0x7ff;
        let imm_hi21 = d.imm >> 11;
        let instr_lo = (d.op as u32)
            | (((d.rd & 0x1f) as u32) << 6)
            | (((d.rs1 & 0x1f) as u32) << 11)
            | (((d.rs2 & 0x1f) as u32) << 16)
            | (imm_lo11 << 21);
        let instr_hi = imm_hi21;

        set(&mut f, CYCLE_IDX, t, t as u64);
        set(&mut f, PC, t, r.pc as u64);
        set(&mut f, NEXT_PC, t, r.next_pc as u64);
        set(&mut f, INSTR_LO, t, instr_lo as u64);
        set(&mut f, INSTR_HI, t, instr_hi as u64);
        set(&mut f, IMM_LO11, t, imm_lo11 as u64);
        set(&mut f, IMM_HI21, t, imm_hi21 as u64);
        set(&mut f, OP, t, d.op as u64);
        set(&mut f, RD_IDX, t, d.rd as u64);
        set(&mut f, RS1_IDX, t, d.rs1 as u64);
        set(&mut f, RS2_IDX, t, d.rs2 as u64);
        set(&mut f, IMM, t, d.imm as u64);
        set(&mut f, ROM_PREV_TS, t, r.rom_prev_ts as u64);
        set(&mut f, GAS_BEFORE, t, r.gas_before as u64);
        set(&mut f, GAS_AFTER, t, r.gas_after as u64);
        set(&mut f, HALTED_BEFORE, t, r.halted_before as u64);
        set(&mut f, HALTED_AFTER, t, r.halted_after as u64);
        set(&mut f, OOG_BEFORE, t, r.oog_before as u64);
        set(&mut f, OOG_AFTER, t, r.oog_after as u64);
        set(&mut f, EXEC_OK, t, r.exec_ok as u64);
        set(&mut f, SEL_OP_BASE + d.op, t, 1);

        set(&mut f, OP_HI, t, (d.op as u64) << 26);
        set(&mut f, RD_HI, t, (d.rd as u64) << 27);
        set(&mut f, RS1_HI, t, (d.rs1 as u64) << 27);
        set(&mut f, RS2_HI, t, (d.rs2 as u64) << 27);
        set(&mut f, IMM_LO_HI, t, (imm_lo11 as u64) << 21);
        set(&mut f, IMM_HI_HI, t, (imm_hi21 as u64) << 11);

        set(&mut f, RS1_VAL, t, r.rs1_val as u64);
        set(&mut f, RS1_PREV_TS, t, r.rs1_prev_ts as u64);
        set(&mut f, RS2_VAL, t, r.rs2_val as u64);
        set(&mut f, RS2_PREV_TS, t, r.rs2_prev_ts as u64);
        set(&mut f, RD_OLD_VAL, t, r.rd_old_val as u64);
        set(&mut f, RD_NEW_VAL, t, r.rd_new_val as u64);
        set(&mut f, RD_PREV_TS, t, r.rd_prev_ts as u64);
        set(&mut f, MEM_ACTIVE, t, r.mem_active as u64);
        set(&mut f, MEM_ADDR, t, r.mem_addr as u64);
        set(&mut f, MEM_OLD_VAL, t, r.mem_old_val as u64);
        set(&mut f, MEM_NEW_VAL, t, r.mem_new_val as u64);
        set(&mut f, MEM_PREV_TS, t, r.mem_prev_ts as u64);

        let use_imm = matches!(
            d.op,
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
        let op_b = if use_imm { d.imm } else { r.rs2_val };
        set(&mut f, USE_IMM, t, use_imm as u64);
        set(&mut f, OP_B, t, op_b as u64);

        // Gas
        let live = !r.halted_before;
        let cost = r.instr.gas_cost();
        let (tent_gas, gas_ovf) = r.gas_before.overflowing_add(if live { cost } else { 0 });
        let le_limit = tent_gas <= stmt.gas_limit;
        let fits = !gas_ovf && le_limit;
        let oog_now = live && !fits;
        let halt_now = live && (d.op == OP_HALT || oog_now);
        set(&mut f, LIVE, t, live as u64);
        set(&mut f, COST, t, cost as u64);
        set(&mut f, TENT_GAS, t, tent_gas as u64);
        set(&mut f, GAS_OVF, t, gas_ovf as u64);
        set(&mut f, LE_LIMIT, t, le_limit as u64);
        if le_limit {
            set(&mut f, GAS_BEFORE_REM, t, (stmt.gas_limit - tent_gas) as u64);
            set(&mut f, LIMIT_SLACK, t, 0);
        } else {
            set(&mut f, GAS_BEFORE_REM, t, 0);
            set(&mut f, LIMIT_SLACK, t, (tent_gas - stmt.gas_limit - 1) as u64);
        }
        set(&mut f, FITS, t, fits as u64);
        set(&mut f, OOG_NOW, t, oog_now as u64);
        set(&mut f, HALT_NOW, t, halt_now as u64);
        set(&mut f, EXEC_GAS, t, if r.exec_ok { tent_gas as u64 } else { 0 });
        set(&mut f, STALL_GAS, t, if r.exec_ok { 0 } else { r.gas_before as u64 });

        // Timestamps
        set(&mut f, TS_S1, t, (3 * t - r.rs1_prev_ts as usize) as u64);
        set(&mut f, TS_S2, t, (3 * t + 1 - r.rs2_prev_ts as usize) as u64);
        set(&mut f, TS_S3, t, (3 * t + 2 - r.rd_prev_ts as usize) as u64);
        set(&mut f, TS_S4, t, (t - r.mem_prev_ts as usize) as u64);
        set(&mut f, TS_S5, t, (t - r.rom_prev_ts as usize) as u64);

        let rd_is_zero = d.rd == 0;
        set(&mut f, RD_IS_ZERO, t, rd_is_zero as u64);
        set(&mut f, RD_NZ_M1, t, if rd_is_zero { 0 } else { (d.rd - 1) as u64 });

        // Add/Sub/Cmp
        let (add_sum, add_carry) = r.rs1_val.overflowing_add(op_b);
        let (sub_diff, sub_borrow) = r.rs1_val.overflowing_sub(op_b);
        let sa = r.rs1_val >> 31;
        let a_low = r.rs1_val & 0x7fff_ffff;
        let sb = op_b >> 31;
        let b_low = op_b & 0x7fff_ffff;
        let is_eq = sub_diff == 0;
        let lt_s = (r.rs1_val as i32) < (op_b as i32);
        set(&mut f, ADD_SUM, t, add_sum as u64);
        set(&mut f, ADD_CARRY, t, add_carry as u64);
        set(&mut f, SUB_DIFF, t, sub_diff as u64);
        set(&mut f, SUB_BORROW, t, sub_borrow as u64);
        set(&mut f, SA, t, sa as u64);
        set(&mut f, A_LOW, t, a_low as u64);
        set(&mut f, SA_H, t, (a_low as u64) << 1);
        set(&mut f, SB, t, sb as u64);
        set(&mut f, B_LOW, t, b_low as u64);
        set(&mut f, SB_H, t, (b_low as u64) << 1);
        set(&mut f, IS_EQ, t, is_eq as u64);
        set(&mut f, DIFF_M1, t, if is_eq { 0 } else { (sub_diff - 1) as u64 });
        set(&mut f, SA_NEG_LT, t, (sa * (1 - sb)) as u64);
        set(&mut f, S_EQ_T, t, ((1 - sa) * (1 - sb)) as u64);
        set(&mut f, ADD_SUB_C, t, (sa * sb) as u64);
        set(&mut f, EQ_SIGN_LT, t, ((sa == sb) as u64) * (sub_borrow as u64));
        set(&mut f, LT_S, t, lt_s as u64);

        // Control flow
        let (pc_p4, pc_p4_ovf) = r.pc.overflowing_add(4);
        let (pc_pimm, pc_pimm_ovf) = r.pc.overflowing_add(d.imm);
        let (jalr_sum, jalr_ovf) = r.rs1_val.overflowing_add(d.imm);
        let jalr_b0 = jalr_sum & 1;
        let jalr_t = jalr_sum & !1;
        set(&mut f, PC_P4, t, pc_p4 as u64);
        set(&mut f, PC_P4_OVF, t, pc_p4_ovf as u64);
        set(&mut f, PC_PIMM, t, pc_pimm as u64);
        set(&mut f, PC_PIMM_OVF, t, pc_pimm_ovf as u64);
        set(&mut f, JALR_SUM, t, jalr_sum as u64);
        set(&mut f, JALR_OVF, t, jalr_ovf as u64);
        set(&mut f, JALR_B0, t, jalr_b0 as u64);
        set(&mut f, JALR_T, t, jalr_t as u64);
        set(&mut f, JALR_EVEN, t, (jalr_t >> 1) as u64);

        let t_beq = (d.op == OP_BEQ && is_eq) as u64;
        let t_bne = (d.op == OP_BNE && !is_eq) as u64;
        let t_blt = (d.op == OP_BLT && lt_s) as u64;
        let t_bge = (d.op == OP_BGE && !lt_s) as u64;
        let t_bltu = (d.op == OP_BLTU && sub_borrow) as u64;
        let t_bgeu = (d.op == OP_BGEU && !sub_borrow) as u64;
        let take_rel = (d.op == OP_JAL) as u64 + t_beq + t_bne + t_blt + t_bge + t_bltu + t_bgeu;
        let npc_rel = if take_rel != 0 { pc_pimm } else { pc_p4 };
        let npc_step1 = if d.op == OP_JALR { 0 } else { npc_rel };
        let npc_exec = if d.op == OP_JALR { jalr_t } else { npc_rel };
        let exec_npc = if d.op == OP_HALT { r.pc } else { npc_exec };
        set(&mut f, TAKE_BEQ, t, t_beq);
        set(&mut f, TAKE_BNE, t, t_bne);
        set(&mut f, TAKE_BLT, t, t_blt);
        set(&mut f, TAKE_BGE, t, t_bge);
        set(&mut f, TAKE_BLTU, t, t_bltu);
        set(&mut f, TAKE_BGEU, t, t_bgeu);
        set(&mut f, TAKE_REL, t, take_rel);
        set(&mut f, PC_PIMM_TAKE, t, if take_rel != 0 { pc_pimm as u64 } else { 0 });
        set(&mut f, PC_P4_KEEP, t, if take_rel != 0 { 0 } else { pc_p4 as u64 });
        set(&mut f, NPC_REL, t, npc_rel as u64);
        set(&mut f, JALR_TAKE, t, if d.op == OP_JALR { jalr_t as u64 } else { 0 });
        set(&mut f, NPC_STEP1, t, npc_step1 as u64);
        set(&mut f, NPC_EXEC, t, npc_exec as u64);
        set(&mut f, HALT_KEEP_PC, t, if d.op == OP_HALT { r.pc as u64 } else { 0 });
        set(&mut f, EXEC_NPC, t, exec_npc as u64);
        set(&mut f, STALL_PC, t, if r.exec_ok { exec_npc as u64 } else { 0 });

        // Bitwise (verified over GF(2) on cm_1's packed bits)
        set(&mut f, XOR_OUT, t, (r.rs1_val ^ op_b) as u64);
        set(&mut f, AND_OUT, t, (r.rs1_val & op_b) as u64);
        set(&mut f, OR_OUT, t, (r.rs1_val | op_b) as u64);

        // Shifts
        let sh = op_b & 31;
        let sh_t1 = op_b >> 5;
        let pow2_sh = 1u64 << sh;
        let is_sh_zero = sh == 0;
        let pow2_inv = if is_sh_zero { 0u64 } else { 1u64 << (32 - sh) };
        let s1 = 1u64 << (sh & 1);
        let s2 = s1 << (sh & 2);
        let s3 = s2 << (sh & 4);
        let s4 = s3 << (sh & 8);
        let sll_full = (r.rs1_val as u64) << sh;
        let srl_q = (r.rs1_val as u64) >> sh;
        let srl_r = (r.rs1_val as u64) & (pow2_sh - 1);
        let sra_fill = if !is_sh_zero && sa == 1 {
            (1u64 << 32) - pow2_inv
        } else {
            0
        };
        set(&mut f, SH, t, sh as u64);
        set(&mut f, SH_HI, t, (sh as u64) << 27);
        set(&mut f, SH0, t, (sh & 1) as u64);
        set(&mut f, SH1, t, ((sh >> 1) & 1) as u64);
        set(&mut f, SH2, t, ((sh >> 2) & 1) as u64);
        set(&mut f, SH3, t, ((sh >> 3) & 1) as u64);
        set(&mut f, SH4, t, ((sh >> 4) & 1) as u64);
        set(&mut f, SH_T1, t, sh_t1 as u64);
        set(&mut f, POW2_S1, t, s1);
        set(&mut f, POW2_S2, t, s2);
        set(&mut f, POW2_S3, t, s3);
        set(&mut f, POW2_S4, t, s4);
        set(&mut f, POW2_SH, t, pow2_sh);
        set(&mut f, IS_SH_ZERO, t, is_sh_zero as u64);
        set(&mut f, SH_NZ_FLAG, t, (!is_sh_zero) as u64);
        set(&mut f, SH_M1, t, if is_sh_zero { 0 } else { (sh - 1) as u64 });
        set(&mut f, POW2_INV, t, pow2_inv);
        set(&mut f, SLL_LO, t, sll_full & 0xffff_ffff);
        set(&mut f, SLL_HI, t, sll_full >> 32);
        set(&mut f, SRL_Q, t, srl_q);
        set(&mut f, SRL_R, t, srl_r);
        set(&mut f, SRL_SLACK, t, pow2_sh - 1 - srl_r);
        set(&mut f, IS_SH_NZ_SRA, t, (sa == 1 && !is_sh_zero) as u64);
        set(&mut f, SRA_FILL_ACT, t, sra_fill);
        set(&mut f, SRA_OUT, t, srl_q + sra_fill);

        // RV32M
        let md_sign_a = matches!(d.op, OP_MULH | OP_MULHSU | OP_DIV | OP_REM) as u64;
        let md_sign_b = matches!(d.op, OP_MULH | OP_DIV | OP_REM) as u64;
        let md_neg_a = md_sign_a & (sa as u64);
        let md_neg_b = md_sign_b & (sb as u64);
        let md_neg_prod = md_neg_a ^ md_neg_b;
        let mag_a = if md_neg_a == 1 {
            (1u64 << 32) - r.rs1_val as u64
        } else {
            r.rs1_val as u64
        };
        let mag_b = if md_neg_b == 1 {
            (1u64 << 32) - op_b as u64
        } else {
            op_b as u64
        };
        let prod = mag_a * mag_b;
        let p_lo = prod & 0xffff_ffff;
        let p_hi = prod >> 32;
        let p_lo_zero = p_lo == 0;
        let p_hi_zero = p_hi == 0;
        let p_zero_both = p_lo_zero && p_hi_zero;
        let p_nz = !p_zero_both;
        let p_ne_zero_g = md_neg_prod == 1 && p_nz;
        let p_lo_neg = if p_lo_zero { 0 } else { (1u64 << 32) - p_lo };
        let p_hi_neg = if p_nz {
            ((1u64 << 32) - 1 - p_hi) + (p_lo_zero as u64)
        } else {
            0
        };
        let mul_lo_out = if p_ne_zero_g { p_lo_neg } else { p_lo };
        let mul_hi_out = if p_ne_zero_g { p_hi_neg } else { p_hi };
        set(&mut f, MD_SIGN_A, t, md_sign_a);
        set(&mut f, MD_SIGN_B, t, md_sign_b);
        set(&mut f, MD_NEG_A, t, md_neg_a);
        set(&mut f, MD_NEG_B, t, md_neg_b);
        set(&mut f, MD_NEG_A_AND_B, t, md_neg_a & md_neg_b);
        set(&mut f, MD_NEG_PROD, t, md_neg_prod);
        set(&mut f, MD_MAG_A, t, mag_a);
        set(&mut f, MD_MAG_B, t, mag_b);
        set(&mut f, P_LO, t, p_lo);
        set(&mut f, P_HI, t, p_hi);
        set(&mut f, P_LO_ZERO, t, p_lo_zero as u64);
        set(&mut f, P_LO_M1, t, if p_lo_zero { 0 } else { p_lo - 1 });
        set(&mut f, P_HI_ZERO, t, p_hi_zero as u64);
        set(&mut f, P_HI_M1, t, if p_hi_zero { 0 } else { p_hi - 1 });
        set(&mut f, P_ZERO_BOTH, t, p_zero_both as u64);
        set(&mut f, P_NZ, t, p_nz as u64);
        set(&mut f, P_NE_ZERO_G, t, p_ne_zero_g as u64);
        set(&mut f, P_LO_NEG, t, p_lo_neg);
        set(&mut f, P_HI_NEG, t, p_hi_neg);
        set(&mut f, MUL_LO_NEG_SEL, t, if p_ne_zero_g { p_lo_neg } else { 0 });
        set(&mut f, MUL_LO_POS_SEL, t, if p_ne_zero_g { 0 } else { p_lo });
        set(&mut f, MUL_LO_OUT, t, mul_lo_out);
        set(&mut f, MUL_HI_NEG_SEL, t, if p_ne_zero_g { p_hi_neg } else { 0 });
        set(&mut f, MUL_HI_POS_SEL, t, if p_ne_zero_g { 0 } else { p_hi });
        set(&mut f, MUL_HI_OUT, t, mul_hi_out);

        let d_zero = op_b == 0;
        let a_low_zero = a_low == 0;
        let a_min = sa == 1 && a_low_zero;
        let rs2_minus_neg1 = u32::MAX - op_b;
        let b_neg1 = rs2_minus_neg1 == 0;
        let md_signed_div = matches!(d.op, OP_DIV | OP_REM) as u64;
        let is_ovf = md_signed_div == 1 && a_min && b_neg1;
        let md_div_op = matches!(d.op, OP_DIV | OP_DIVU) as u64;
        let md_rem_op = matches!(d.op, OP_REM | OP_REMU) as u64;
        let m_normal = !d_zero && !is_ovf;
        let md_is_div_norm = m_normal && (md_div_op == 1 || md_rem_op == 1);
        let (q_mag, r_mag, r_slack) = if m_normal && mag_b > 0 {
            let q = mag_a / mag_b;
            let rm = mag_a % mag_b;
            (q, rm, mag_b - 1 - rm)
        } else {
            (0, 0, 0)
        };
        let q_zero = q_mag == 0;
        let r_zero = r_mag == 0;
        let q_neg_act = md_neg_prod == 1 && !q_zero;
        let r_neg_act = md_neg_a == 1 && !r_zero;
        let q_signed = if q_neg_act { (1u64 << 32) - q_mag } else { q_mag };
        let r_signed = if r_neg_act { (1u64 << 32) - r_mag } else { r_mag };
        let div_res = if d_zero {
            u32::MAX as u64
        } else if is_ovf {
            0x8000_0000u64
        } else {
            q_signed
        };
        let rem_res = if d_zero {
            r.rs1_val as u64
        } else if is_ovf {
            0
        } else {
            r_signed
        };
        set(&mut f, D_ZERO, t, d_zero as u64);
        set(&mut f, D_M1, t, if d_zero { 0 } else { (op_b - 1) as u64 });
        set(&mut f, IS_NOT_DZERO, t, (!d_zero) as u64);
        set(&mut f, A_MIN_M1, t, a_low_zero as u64);
        set(&mut f, A_NE_MIN, t, if a_low_zero { 0 } else { (a_low - 1) as u64 });
        set(&mut f, A_MIN, t, a_min as u64);
        set(&mut f, RS2_MINUS_NEG1, t, rs2_minus_neg1 as u64);
        set(&mut f, B_NEG1, t, b_neg1 as u64);
        set(&mut f, B_NE_NEG1, t, if b_neg1 { 0 } else { (rs2_minus_neg1 - 1) as u64 });
        set(&mut f, MD_SIGNED_DIV, t, md_signed_div);
        set(&mut f, IS_OVF_1, t, (md_signed_div == 1 && a_min) as u64);
        set(&mut f, IS_OVF, t, is_ovf as u64);
        set(&mut f, IS_NOT_OVF, t, (!is_ovf) as u64);
        set(&mut f, MD_DIV_OP, t, md_div_op);
        set(&mut f, MD_REM_OP, t, md_rem_op);
        set(&mut f, M_NORMAL, t, m_normal as u64);
        set(&mut f, MD_IS_DIV_NORM, t, md_is_div_norm as u64);
        set(&mut f, Q_MAG, t, q_mag);
        set(&mut f, MD_Q_ABS, t, q_mag * mag_b);
        set(&mut f, R_MAG, t, r_mag);
        set(&mut f, R_SLACK, t, if md_is_div_norm { r_slack } else { 0 });
        set(&mut f, Q_ZERO, t, q_zero as u64);
        set(&mut f, Q_M1, t, if q_zero { 0 } else { q_mag - 1 });
        set(&mut f, R_ZERO, t, r_zero as u64);
        set(&mut f, R_M1, t, if r_zero { 0 } else { r_mag - 1 });
        set(&mut f, Q_NEG_ACT, t, q_neg_act as u64);
        set(&mut f, R_NEG_ACT, t, r_neg_act as u64);
        set(&mut f, MD_Q_SIGNED, t, q_signed);
        set(&mut f, MD_R_SIGNED, t, r_signed);
        set(&mut f, MD_NORM_DIV, t, if m_normal { q_signed } else { 0 });
        set(&mut f, DIV_RES, t, div_res);
        set(&mut f, MD_ZERO_REM_SEL, t, if d_zero { r.rs1_val as u64 } else { 0 });
        set(&mut f, MD_NORM_REM, t, if m_normal { r_signed } else { 0 });
        set(&mut f, REM_RES, t, rem_res);

        // RAM & sub-word
        let is_byte_mem = matches!(d.op, OP_LB | OP_LBU | OP_SB) as u64;
        let is_half_mem = matches!(d.op, OP_LH | OP_LHU | OP_SH) as u64;
        let is_word_mem = matches!(d.op, OP_LW | OP_SW) as u64;
        let (eff_addr, eff_ovf) = r.rs1_val.overflowing_add(d.imm);
        let aligned_addr = eff_addr & !3;
        let byte_off = eff_addr & 3;
        let bb0 = byte_off & 1;
        let bb1 = (byte_off >> 1) & 1;
        let b0 = r.mem_old_val & 0xff;
        let b1 = (r.mem_old_val >> 8) & 0xff;
        let b2 = (r.mem_old_val >> 16) & 0xff;
        let b3 = (r.mem_old_val >> 24) & 0xff;
        let sel_byte = (r.mem_old_val >> (byte_off * 8)) & 0xff;
        let sel_half = (r.mem_old_val >> (bb1 * 16)) & 0xffff;
        let b_sign = sel_byte >> 7;
        let b_low = sel_byte & 0x7f;
        let h_sign = sel_half >> 15;
        let h_low = sel_half & 0x7fff;
        let lb_out = (sel_byte as u8 as i8 as i32 as u32) as u64;
        let lh_out = (sel_half as u16 as i16 as i32 as u32) as u64;
        let rs2_b0 = r.rs2_val & 0xff;
        let rs2_h0 = r.rs2_val & 0xffff;
        let o0 = (byte_off == 0) as u64;
        let o1 = (byte_off == 1) as u64;
        let o2 = (byte_off == 2) as u64;
        let o3 = (byte_off == 3) as u64;
        let sb_en = (d.op == OP_SB) as u64;
        let sh_en = (d.op == OP_SH) as u64;
        let sw_en = (d.op == OP_SW) as u64;
        let mem_new_cand = if sw_en == 1 {
            r.rs2_val as u64
        } else if sb_en == 1 {
            let mask = 0xffu32 << (byte_off * 8);
            ((r.mem_old_val & !mask) | ((rs2_b0) << (byte_off * 8))) as u64
        } else if sh_en == 1 {
            let mask = 0xffffu32 << (bb1 * 16);
            ((r.mem_old_val & !mask) | ((rs2_h0) << (bb1 * 16))) as u64
        } else {
            r.mem_old_val as u64
        };
        set(&mut f, IS_BYTE_MEM, t, is_byte_mem);
        set(&mut f, IS_HALF_MEM, t, is_half_mem);
        set(&mut f, IS_WORD_MEM, t, is_word_mem);
        set(&mut f, EFF_ADDR, t, eff_addr as u64);
        set(&mut f, EFF_OVF, t, eff_ovf as u64);
        set(&mut f, ALIGNED_ADDR, t, aligned_addr as u64);
        set(&mut f, MEM_ALIGN_CHECK, t, (aligned_addr >> 2) as u64);
        set(&mut f, BYTE_OFF, t, byte_off as u64);
        set(&mut f, BYTE_OFF_B0, t, bb0 as u64);
        set(&mut f, BYTE_OFF_B1, t, bb1 as u64);
        set(&mut f, EXEC_WORD_OK, t, (r.exec_ok as u64) * is_word_mem);
        set(&mut f, EXEC_HALF_OK, t, (r.exec_ok as u64) * is_half_mem);
        set(&mut f, B0, t, b0 as u64);
        set(&mut f, B1, t, b1 as u64);
        set(&mut f, B2, t, b2 as u64);
        set(&mut f, B3, t, b3 as u64);
        set(&mut f, B0_HI, t, (b0 as u64) << 24);
        set(&mut f, B1_HI, t, (b1 as u64) << 24);
        set(&mut f, B2_HI, t, (b2 as u64) << 24);
        set(&mut f, B3_HI, t, (b3 as u64) << 24);
        set(&mut f, OFF_EQ0, t, o0);
        set(&mut f, OFF_EQ1, t, o1);
        set(&mut f, OFF_EQ2, t, o2);
        set(&mut f, OFF_EQ3, t, o3);
        set(&mut f, B0_SEL_M, t, o0 * b0 as u64);
        set(&mut f, B1_SEL_M, t, o1 * b1 as u64);
        set(&mut f, B2_SEL_M, t, o2 * b2 as u64);
        set(&mut f, B3_SEL_M, t, o3 * b3 as u64);
        set(&mut f, SEL_BYTE, t, sel_byte as u64);
        set(&mut f, H0_SEL_M, t, if bb1 == 0 { (b0 | (b1 << 8)) as u64 } else { 0 });
        set(&mut f, H1_SEL_M, t, if bb1 == 1 { (b2 | (b3 << 8)) as u64 } else { 0 });
        set(&mut f, SEL_HALF, t, sel_half as u64);
        set(&mut f, BYTE_SIGN, t, b_sign as u64);
        set(&mut f, BYTE_LOW, t, b_low as u64);
        set(&mut f, SEL_BYTE_SLACK, t, (b_low as u64) << 25);
        set(&mut f, LB_OUT, t, lb_out);
        set(&mut f, HALF_SIGN, t, h_sign as u64);
        set(&mut f, HALF_LOW, t, h_low as u64);
        set(&mut f, SEL_HALF_SLACK, t, (h_low as u64) << 17);
        set(&mut f, LH_OUT, t, lh_out);
        set(&mut f, RS2_B0, t, rs2_b0 as u64);
        set(&mut f, RS2_B0_HI, t, (rs2_b0 as u64) << 24);
        set(&mut f, SB_B0, t, (r.rs2_val >> 8) as u64);
        set(&mut f, RS2_H0, t, rs2_h0 as u64);
        set(&mut f, RS2_H0_HI, t, (rs2_h0 as u64) << 16);
        set(&mut f, SH_H0, t, (r.rs2_val >> 16) as u64);
        set(&mut f, SB_B1, t, o0 * sb_en);
        set(&mut f, SB_B2, t, o1 * sb_en);
        set(&mut f, SB_B3, t, o2 * sb_en);
        set(&mut f, IS_SB, t, o3 * sb_en);
        set(&mut f, SH_H1, t, (1 - bb1 as u64) * sh_en);
        set(&mut f, IS_SH, t, (bb1 as u64) * sh_en);
        set(&mut f, MEM_SW_SEL, t, 0);
        set(&mut f, MEM_NEW_CAND, t, mem_new_cand);

        // Write-back mux
        let w_add = matches!(d.op, OP_ADD | OP_ADDI) as u64 * add_sum as u64;
        let w_sub = (d.op == OP_SUB) as u64 * sub_diff as u64;
        let w_xor = matches!(d.op, OP_XOR | OP_XORI) as u64 * (r.rs1_val ^ op_b) as u64;
        let w_or = matches!(d.op, OP_OR | OP_ORI) as u64 * (r.rs1_val | op_b) as u64;
        let w_and = matches!(d.op, OP_AND | OP_ANDI) as u64 * (r.rs1_val & op_b) as u64;
        let w_sll = matches!(d.op, OP_SLL | OP_SLLI) as u64 * (sll_full & 0xffff_ffff);
        let w_srl = matches!(d.op, OP_SRL | OP_SRLI) as u64 * srl_q;
        let w_sra = matches!(d.op, OP_SRA | OP_SRAI) as u64 * (srl_q + sra_fill);
        let w_slt = matches!(d.op, OP_SLT | OP_SLTI) as u64 * lt_s as u64;
        let w_sltu = matches!(d.op, OP_SLTU | OP_SLTIU) as u64 * sub_borrow as u64;
        let w_lui = (d.op == OP_LUI) as u64 * d.imm as u64;
        let w_jmp = matches!(d.op, OP_JAL | OP_JALR) as u64 * pc_p4 as u64;
        let w_lw = (d.op == OP_LW) as u64 * r.mem_old_val as u64;
        let w_lb = (d.op == OP_LB) as u64 * lb_out;
        let w_lbu = (d.op == OP_LBU) as u64 * sel_byte as u64;
        let w_lh = (d.op == OP_LH) as u64 * lh_out;
        let w_lhu = (d.op == OP_LHU) as u64 * sel_half as u64;
        let w_mul = (d.op == OP_MUL) as u64 * mul_lo_out;
        let w_mulh = matches!(d.op, OP_MULH | OP_MULHSU | OP_MULHU) as u64 * mul_hi_out;
        let w_div = (md_div_op == 1) as u64 * div_res;
        let w_rem = (md_rem_op == 1) as u64 * rem_res;
        let rd_wv = w_add
            + w_sub
            + w_xor
            + w_or
            + w_and
            + w_sll
            + w_srl
            + w_sra
            + w_slt
            + w_sltu
            + w_lui
            + w_jmp
            + w_lw
            + w_lb
            + w_lbu
            + w_lh
            + w_lhu
            + w_mul
            + w_mulh
            + w_div
            + w_rem;
        let writes_rd = r.instr.writes_rd() as u64;
        let rd_wr_nx0 = (r.exec_ok as u64) * writes_rd;
        let do_write = rd_wr_nx0 * (!rd_is_zero as u64);
        set(&mut f, W_ADD, t, w_add);
        set(&mut f, SB_DIFF_SEL0, t, w_sub);
        set(&mut f, W_XOR, t, w_xor);
        set(&mut f, W_OR, t, w_or);
        set(&mut f, W_AND, t, w_and);
        set(&mut f, SLL_SEL, t, w_sll);
        set(&mut f, SRL_SEL, t, w_srl);
        set(&mut f, SRA_SEL, t, w_sra);
        set(&mut f, W_SLT, t, w_slt);
        set(&mut f, W_SLTU, t, w_sltu);
        set(&mut f, W_LUI, t, w_lui);
        set(&mut f, W_JMP, t, w_jmp);
        set(&mut f, W_LW, t, w_lw);
        set(&mut f, W_LB, t, w_lb);
        set(&mut f, W_LBU, t, w_lbu);
        set(&mut f, W_LH, t, w_lh);
        set(&mut f, W_LHU, t, w_lhu);
        set(&mut f, W_MUL, t, w_mul);
        set(&mut f, W_MULH, t, w_mulh);
        set(&mut f, W_DIV, t, w_div);
        set(&mut f, W_REM, t, w_rem);
        set(&mut f, RD_WRITE_VAL, t, rd_wv);
        set(&mut f, WRITES_RD, t, writes_rd);
        set(&mut f, RD_WR_NOT_X0, t, rd_wr_nx0);
        set(&mut f, DO_WRITE, t, do_write);
        set(&mut f, RD_NEW_TAKE, t, if do_write == 1 { rd_wv } else { 0 });
        set(&mut f, RD_OLD_KEEP, t, if do_write == 1 { 0 } else { r.rd_old_val as u64 });
    }
}

fn fill_witness(
    program: &Program,
    stmt: &Statement,
    l2: usize,
) -> Result<(Vec<u64>, u32, Vec<u32>, Vec<u32>, Vec<u32>), VmError> {
    let trace = execute(program, stmt, &[])?;
    let mut f = vec![0u64; ROWS_F * l2];

    #[cfg(feature = "parallel")]
    let used_parallel = if l2 >= 512 {
        const BATCH_TILES: usize = 16;
        let num_tiles = l2.div_ceil(WITNESS_TILE);
        let mut tiles: Vec<Vec<u64>> = (0..BATCH_TILES.min(num_tiles))
            .map(|_| vec![0u64; ROWS_F * WITNESS_TILE_STRIDE])
            .collect();
        for batch_start in (0..num_tiles).step_by(BATCH_TILES) {
            let batch_end = (batch_start + BATCH_TILES).min(num_tiles);
            let batch_count = batch_end - batch_start;
            let first_batch = batch_start == 0;
            tiles[..batch_count]
                .par_iter_mut()
                .enumerate()
                .for_each(|(bi, tile)| {
                    if !first_batch {
                        tile.fill(0);
                    }
                    let t0 = (batch_start + bi) * WITNESS_TILE;
                    let t1 = (t0 + WITNESS_TILE).min(l2);
                    fill_witness_tile(tile, &trace.cycles[t0..t1], t0, stmt);
                });
            let batch_t0 = batch_start * WITNESS_TILE;
            f.par_chunks_exact_mut(l2)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let src_off = row * WITNESS_TILE_STRIDE;
                    for (bi, tile) in tiles[..batch_count].iter().enumerate() {
                        let t0 = batch_t0 + bi * WITNESS_TILE;
                        let len = (l2 - t0).min(WITNESS_TILE);
                        dst_row[t0..t0 + len]
                            .copy_from_slice(&tile[src_off..src_off + len]);
                    }
                });
        }
        true
    } else {
        false
    };
    #[cfg(not(feature = "parallel"))]
    let used_parallel = false;

    if !used_parallel {
        let mut tile = vec![0u64; ROWS_F * WITNESS_TILE_STRIDE];
        for t0 in (0..l2).step_by(WITNESS_TILE) {
            let t1 = (t0 + WITNESS_TILE).min(l2);
            let len = t1 - t0;
            if t0 > 0 {
                tile.fill(0);
            }
            fill_witness_tile(&mut tile, &trace.cycles[t0..t1], t0, stmt);
            for row in 0..ROWS_F {
                let src_off = row * WITNESS_TILE_STRIDE;
                f[row * l2 + t0..row * l2 + t1]
                    .copy_from_slice(&tile[src_off..src_off + len]);
            }
        }
    }

    let final_pc = trace.cycles[l2 - 1].next_pc;
    let pub_final_ram_ts: Vec<u32> = stmt
        .expected_public_final_ram
        .iter()
        .map(|&(addr, _)| trace.final_ram.get(&addr).map(|&(_, ts)| ts).unwrap_or(0))
        .collect();
    Ok((
        f,
        final_pc,
        trace.final_reg_ts.to_vec(),
        trace.final_rom_ts,
        pub_final_ram_ts,
    ))
}

// ---------------------------------------------------------------- GF(2) Bitwise Zerocheck

const BW_ROWS: [usize; 5] = [RS1_VAL, OP_B, XOR_OUT, AND_OUT, OR_OUT];

/// Prove `(xor + rs1 + op_b) + lam*(rs1*op_b + and) + lam^2*(or + xor + and) == 0`
/// across all `32 * l2` bit positions directly on `cm_1`'s committed bit matrix `bits`.
#[inline(always)]
fn eval_bw_h(cols: &[Vec<F>; 5], idx0: usize, lam: F, lam2: F) -> [F; 3] {
    let idx1 = idx0 + 1;
    let a0 = cols[0][idx0];
    let da = cols[0][idx1].add(&a0);
    let b0 = cols[1][idx0];
    let db = cols[1][idx1].add(&b0);
    let x0 = cols[2][idx0];
    let dx = cols[2][idx1].add(&x0);
    let n0 = cols[3][idx0];
    let dn = cols[3][idx1].add(&n0);
    let o0 = cols[4][idx0];
    let do_ = cols[4][idx1].add(&o0);

    if (val(da) | val(db) | val(dx) | val(dn) | val(do_)) == 0 {
        if (val(a0) | val(b0) | val(x0) | val(n0) | val(o0)) == 0 {
            return [F::zero(); 3];
        }
        let f1_0 = x0.add(&a0).add(&b0);
        let f3_0 = o0.add(&x0).add(&n0);
        let lin0 = f1_0.add(&lam2.mul(&f3_0));
        let f2_0 = a0.mul(&b0).add(&n0);
        let h0 = lin0.add(&lam.mul(&f2_0));
        return [h0, h0, h0];
    }

    let f1_0 = x0.add(&a0).add(&b0);
    let df1 = dx.add(&da).add(&db);
    let f3_0 = o0.add(&x0).add(&n0);
    let df3 = do_.add(&dx).add(&dn);

    let lin0 = f1_0.add(&lam2.mul(&f3_0));
    let dlin = df1.add(&lam2.mul(&df3));
    let lin2 = lin0.add(&mul_x_f(dlin));
    let lin3 = lin2.add(&dlin);

    let f2_0 = a0.mul(&b0).add(&n0);
    let a2 = a0.add(&mul_x_f(da));
    let b2 = b0.add(&mul_x_f(db));
    let n2 = n0.add(&mul_x_f(dn));
    let f2_2 = a2.mul(&b2).add(&n2);

    let a3 = a2.add(&da);
    let b3 = b2.add(&db);
    let n3 = n2.add(&dn);
    let f2_3 = a3.mul(&b3).add(&n3);

    [
        lin0.add(&lam.mul(&f2_0)),
        lin2.add(&lam.mul(&f2_2)),
        lin3.add(&lam.mul(&f2_3)),
    ]
}

fn prove_bitwise_zerocheck(
    bits: &[u8],
    l1: usize,
    l2: usize,
    r2: usize,
    fs: &mut FiatShamir,
) -> (BitwiseZerocheckProof, LinearClaim<F>) {
    let n_bits = 32usize;
    let total = n_bits * l2;
    let n_vars = 5 + r2;

    let lam = chal(fs);
    let lam2 = lam.mul(&lam);
    let tau: Vec<F> = (0..n_vars).map(|_| chal(fs)).collect();
    // `eq_table` is LSB-first: `tau[..r2]` are lane LSBs `c` and `tau[r2..]` are bit MSBs `b`,
    // so `eq[b * l2 + c] == eq_bit[b] * eq_lane[c]`.
    let mut eq_lane = eq_table(&tau[..r2]);
    let mut eq_bit = eq_table(&tau[r2..]);

    let mut claim = F::zero();
    let mut rounds = Vec::with_capacity(n_vars);
    let mut r_pts = Vec::with_capacity(n_vars);

    // Round 0 directly from packed u8 `bits` (each column's 32 bit-rows are contiguous of length
    // `total = 32 * l2`). Since all 3 bitwise relations hold at every bit position:
    //   f1(X) = 0, f3(X) = 0 identically (linear with roots at 0, 1),
    //   f2(X) = (da & db) * X * (X + 1), which equals (da & db) * fe(6) at both x=2 and x=3.
    let half0 = total / 2;
    let a_bits = &bits[BW_ROWS[0] * total..(BW_ROWS[0] + 1) * total];
    let b_bits = &bits[BW_ROWS[1] * total..(BW_ROWS[1] + 1) * total];
    let acc_e = if r2 > 0 {
        let lane_half0 = l2 / 2;
        let eval_bit_row0 = |b: usize| -> [F; 2] {
            let row_off = b * l2;
            let a_row = &a_bits[row_off..row_off + l2];
            let b_row = &b_bits[row_off..row_off + l2];
            let mut re0 = F::zero();
            let mut re1 = F::zero();
            for j in 0..lane_half0 {
                let da = a_row[2 * j] ^ a_row[2 * j + 1];
                let db = b_row[2 * j] ^ b_row[2 * j + 1];
                if ((da & db) & 1) != 0 {
                    re0 = re0.add(&eq_lane[2 * j]);
                    re1 = re1.add(&eq_lane[2 * j + 1]);
                }
            }
            let eb = eq_bit[b];
            [re0.mul(&eb), re1.mul(&eb)]
        };
        #[cfg(feature = "parallel")]
        if half0 >= 512 {
            (0..n_bits).into_par_iter().map(eval_bit_row0).reduce(
                || [F::zero(); 2],
                |x, y| [x[0].add(&y[0]), x[1].add(&y[1])],
            )
        } else {
            (0..n_bits).map(eval_bit_row0).fold(
                [F::zero(); 2],
                |x, y| [x[0].add(&y[0]), x[1].add(&y[1])],
            )
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..n_bits).map(eval_bit_row0).fold(
                [F::zero(); 2],
                |x, y| [x[0].add(&y[0]), x[1].add(&y[1])],
            )
        }
    } else {
        let mut acc = [F::zero(); 2];
        for i in 0..half0 {
            let da = a_bits[2 * i] ^ a_bits[2 * i + 1];
            let db = b_bits[2 * i] ^ b_bits[2 * i + 1];
            if ((da & db) & 1) != 0 {
                acc[0] = acc[0].add(&eq_bit[2 * i]);
                acc[1] = acc[1].add(&eq_bit[2 * i + 1]);
            }
        }
        acc
    };
    let acc_de = acc_e[0].add(&acc_e[1]);
    let scale0 = lam.mul(&fe(6));
    let e2_0 = acc_e[0].add(&mul_x_f(acc_de));
    let g2 = e2_0.mul(&scale0);
    let g3 = e2_0.add(&acc_de).mul(&scale0);
    let g0_round = [F::zero(), F::zero(), g2, g3];
    debug_assert_eq!(g0_round[0].add(&g0_round[1]), claim);
    absorb_f(fs, b"bitz-vm-bw-round", &g0_round);
    let r0 = chal(fs);
    claim = interpolate_deg3_f(&g0_round, r0);
    rounds.push(g0_round.map(val));
    r_pts.push(r0);

    // Fold `bits` directly into `half0`-sized `cols` without allocating full-size `Vec<F>`s.
    let one_m0 = F::one().add(&r0);
    let lut0 = [F::zero(), r0, one_m0, F::one()];
    let mut cols: [Vec<F>; 5] = std::array::from_fn(|k| {
        let slice = &bits[BW_ROWS[k] * total..(BW_ROWS[k] + 1) * total];
        #[cfg(feature = "parallel")]
        if half0 >= 1024 {
            return slice
                .par_chunks_exact(2)
                .map(|p| lut0[(((p[0] & 1) << 1) | (p[1] & 1)) as usize])
                .collect();
        }
        slice
            .chunks_exact(2)
            .map(|p| lut0[(((p[0] & 1) << 1) | (p[1] & 1)) as usize])
            .collect()
    });
    let mut cols_next: [Vec<F>; 5] = std::array::from_fn(|_| vec![F::zero(); half0 / 2]);
    let mut eq_lane_next = vec![F::zero(); l2 / 2];
    let mut eq_bit_next = vec![F::zero(); n_bits / 2];
    if r2 > 0 {
        fold_f_into(&eq_lane, &mut eq_lane_next, l2 / 2, r0);
        std::mem::swap(&mut eq_lane, &mut eq_lane_next);
    } else {
        fold_f_into(&eq_bit, &mut eq_bit_next, half0, r0);
        std::mem::swap(&mut eq_bit, &mut eq_bit_next);
    }
    let mut cur_lane_len = if r2 > 0 { l2 / 2 } else { 1 };
    let mut cur_len = half0;

    // Rounds `1..r2`: fold only `eq_lane` and pull `eq_bit[b]` once per bit-row `b`.
    for _ in 1..r2 {
        let lane_half = cur_lane_len / 2;
        let half = cur_len / 2;
        let eval_bit_row = |b: usize| -> [F; 3] {
            let row_base = b * cur_lane_len;
            let mut row_acc = [Acc256::default(); 3];
            for j in 0..lane_half {
                let [h0, h2, h3] = eval_bw_h(&cols, row_base + 2 * j, lam, lam2);
                if (val(h0) | val(h2) | val(h3)) == 0 {
                    continue;
                }
                let e0 = eq_lane[2 * j];
                let de = eq_lane[2 * j + 1].add(&e0);
                let e2 = e0.add(&mul_x_f(de));
                let e3 = e2.add(&de);
                row_acc[0].add_mul(e0, h0);
                row_acc[1].add_mul(e2, h2);
                row_acc[2].add_mul(e3, h3);
            }
            let eb = eq_bit[b];
            [
                row_acc[0].reduce().mul(&eb),
                row_acc[1].reduce().mul(&eb),
                row_acc[2].reduce().mul(&eb),
            ]
        };
        #[cfg(feature = "parallel")]
        let acc = if half >= 512 {
            (0..n_bits).into_par_iter().map(eval_bit_row).reduce(
                || [F::zero(); 3],
                |x, y| [x[0].add(&y[0]), x[1].add(&y[1]), x[2].add(&y[2])],
            )
        } else {
            (0..n_bits).map(eval_bit_row).fold(
                [F::zero(); 3],
                |x, y| [x[0].add(&y[0]), x[1].add(&y[1]), x[2].add(&y[2])],
            )
        };
        #[cfg(not(feature = "parallel"))]
        let acc = (0..n_bits).map(eval_bit_row).fold(
            [F::zero(); 3],
            |x, y| [x[0].add(&y[0]), x[1].add(&y[1]), x[2].add(&y[2])],
        );
        let g = [acc[0], claim.add(&acc[0]), acc[1], acc[2]];
        debug_assert_eq!(g[0].add(&g[1]), claim);
        absorb_f(fs, b"bitz-vm-bw-round", &g);
        let rj = chal(fs);
        claim = interpolate_deg3_f(&g, rj);
        rounds.push(g.map(val));
        r_pts.push(rj);

        fold_cols5_into(&cols, &mut cols_next, half, rj);
        std::mem::swap(&mut cols, &mut cols_next);
        fold_f_into(&eq_lane, &mut eq_lane_next, lane_half, rj);
        std::mem::swap(&mut eq_lane, &mut eq_lane_next);
        cur_lane_len = lane_half;
        cur_len = half;
    }

    // At round `r2`, fold the scalar `eq_lane[0]` into `eq_bit`, then run rounds `r2..n_vars`.
    if r2 > 0 {
        let lane_scalar = eq_lane[0];
        for eb in &mut eq_bit {
            *eb = eb.mul(&lane_scalar);
        }
    }
    for round in r2.max(1)..n_vars {
        let half = cur_len / 2;
        let mut acc = [Acc256::default(); 3];
        for i in 0..half {
            let [h0, h2, h3] = eval_bw_h(&cols, 2 * i, lam, lam2);
            let e0 = eq_bit[2 * i];
            let de = eq_bit[2 * i + 1].add(&e0);
            let e2 = e0.add(&mul_x_f(de));
            let e3 = e2.add(&de);
            acc[0].add_mul(e0, h0);
            acc[1].add_mul(e2, h2);
            acc[2].add_mul(e3, h3);
        }
        let g0 = acc[0].reduce();
        let g2 = acc[1].reduce();
        let g3 = acc[2].reduce();
        let g = [g0, claim.add(&g0), g2, g3];
        debug_assert_eq!(g[0].add(&g[1]), claim);
        absorb_f(fs, b"bitz-vm-bw-round", &g);
        let rj = chal(fs);
        claim = interpolate_deg3_f(&g, rj);
        rounds.push(g.map(val));
        r_pts.push(rj);

        fold_cols5_into(&cols, &mut cols_next, half, rj);
        std::mem::swap(&mut cols, &mut cols_next);
        if round + 1 < n_vars {
            fold_f_into(&eq_bit, &mut eq_bit_next, half, rj);
            std::mem::swap(&mut eq_bit, &mut eq_bit_next);
        }
        cur_len = half;
    }

    let evals = [cols[0][0], cols[1][0], cols[2][0], cols[3][0], cols[4][0]];
    absorb_f(fs, b"bitz-vm-bw-evals", &evals);
    let batch = chal(fs);
    let mut b_pows = [F::one(); 5];
    for k in 1..5 {
        b_pows[k] = b_pows[k - 1].mul(&batch);
    }

    // Notice: eq_table is LSB-first, so `r_pts[0..r2]` binds column `c` and `r_pts[r2..]` binds bit `b`!
    let r_lane = &r_pts[0..r2];
    let r_bit = &r_pts[r2..];
    let eq_b = eq_table(r_bit);
    let eq_c = eq_table(r_lane);

    let mut z = vec![F::zero(); l1];
    for k in 0..5 {
        let row_base = BW_ROWS[k] * 32;
        for b in 0..n_bits {
            z[row_base + b] = z[row_base + b].add(&b_pows[k].mul(&eq_b[b]));
        }
    }
    let mut col_claims = vec![F::zero(); l2];
    for k in 0..5 {
        let row_base = BW_ROWS[k] * 32;
        for b in 0..n_bits {
            let w = b_pows[k].mul(&eq_b[b]);
            let row = &bits[(row_base + b) * l2..(row_base + b + 1) * l2];
            for j in 0..l2 {
                if row[j] & 1 == 1 {
                    col_claims[j] = col_claims[j].add(&w);
                }
            }
        }
    }
    let mut check_lhs = F::zero();
    for j in 0..l2 {
        check_lhs = check_lhs.add(&eq_c[j].mul(&col_claims[j]));
    }
    let check_rhs: F = (0..5).fold(F::zero(), |acc, k| acc.add(&b_pows[k].mul(&evals[k])));
    debug_assert_eq!(check_lhs, check_rhs);

    let mut cc_bytes = Vec::with_capacity(col_claims.len() * 16);
    for &c in &col_claims {
        cc_bytes.extend_from_slice(&val(c).to_le_bytes());
    }
    fs.absorb_bytes(b"bitz-vm-bw-cc", &cc_bytes);
    let rs_alpha = chal(fs);
    let rs_gamma = chal(fs);
    let lin = ring_switch_claim(&z, &col_claims, l1, l2, rs_alpha, rs_gamma);
    (
        BitwiseZerocheckProof {
            rounds,
            evals: evals.map(val),
            col_claims: col_claims.into_iter().map(val).collect(),
        },
        lin,
    )
}

fn verify_bitwise_zerocheck(
    proof: &BitwiseZerocheckProof,
    l1: usize,
    l2: usize,
    r2: usize,
    fs: &mut FiatShamir,
) -> Option<LinearClaim<F>> {
    let n_vars = 5 + r2;
    if proof.rounds.len() != n_vars || proof.col_claims.len() != l2 {
        return None;
    }
    let lam = chal(fs);
    let lam2 = lam.mul(&lam);
    let tau: Vec<F> = (0..n_vars).map(|_| chal(fs)).collect();
    let mut claim = F::zero();
    let mut r_pts = Vec::with_capacity(n_vars);
    for g_raw in &proof.rounds {
        let g = g_raw.map(fe);
        if g[0].add(&g[1]) != claim {
            return None;
        }
        absorb_f(fs, b"bitz-vm-bw-round", &g);
        let rj = chal(fs);
        claim = interpolate_deg3_f(&g, rj);
        r_pts.push(rj);
    }
    let evals = proof.evals.map(fe);
    let f1 = evals[2].add(&evals[0]).add(&evals[1]);
    let f2 = evals[0].mul(&evals[1]).add(&evals[3]);
    let f3 = evals[4].add(&evals[2]).add(&evals[3]);
    let expected = eq_eval(&tau, &r_pts).mul(&f1.add(&lam.mul(&f2)).add(&lam2.mul(&f3)));
    if expected != claim {
        return None;
    }
    absorb_f(fs, b"bitz-vm-bw-evals", &evals);
    let batch = chal(fs);
    let mut b_pows = [F::one(); 5];
    for k in 1..5 {
        b_pows[k] = b_pows[k - 1].mul(&batch);
    }

    let r_lane = &r_pts[0..r2];
    let r_bit = &r_pts[r2..];
    let eq_b = eq_table(r_bit);
    let eq_c = eq_table(r_lane);
    let col_claims: Vec<F> = proof.col_claims.iter().map(|&x| fe(x)).collect();

    let mut lhs = F::zero();
    for j in 0..l2 {
        lhs = lhs.add(&eq_c[j].mul(&col_claims[j]));
    }
    let rhs: F = (0..5).fold(F::zero(), |acc, k| acc.add(&b_pows[k].mul(&evals[k])));
    if lhs != rhs {
        return None;
    }

    let mut z = vec![F::zero(); l1];
    for k in 0..5 {
        let row_base = BW_ROWS[k] * 32;
        for b in 0..32 {
            z[row_base + b] = z[row_base + b].add(&b_pows[k].mul(&eq_b[b]));
        }
    }
    let mut cc_bytes = Vec::with_capacity(col_claims.len() * 16);
    for &c in &col_claims {
        cc_bytes.extend_from_slice(&val(c).to_le_bytes());
    }
    fs.absorb_bytes(b"bitz-vm-bw-cc", &cc_bytes);
    let rs_alpha = chal(fs);
    let rs_gamma = chal(fs);
    Some(ring_switch_claim(&z, &col_claims, l1, l2, rs_alpha, rs_gamma))
}

// ---------------------------------------------------------------- Phase-2 Offline Memory Checking

struct Phase2Layout {
    l2: usize,
    /// Number of factors in each grand product (WS and RS), padded to power of two.
    m: usize,
    /// Total `GF(2^128)` elements in `cm_2` (before 4× limb expansion).
    num_f_elems: usize,
    log2: u32,
    // Offsets inside `cm_2`'s `GF(2^128)` array:
    if_off: usize,       // NUM_IF * l2
    ws_f_off: usize,     // m
    rs_f_off: usize,     // m
    ws_p_off: usize,     // m
    rs_p_off: usize,     // m
    // Slot offsets within `[0..m)` for both WS and RS:
    st_off: usize,       // 1 init/final + l2 cycle transitions
    reg_init_off: usize, // 32
    reg_cyc_off: usize,  // 3 * l2
    rom_init_off: usize, // num_prog
    rom_cyc_off: usize,  // l2
    ram_init_off: usize, // num_pub_ram
    ram_cyc_off: usize,  // l2
}

impl Phase2Layout {
    fn try_new(l2: usize, num_prog: usize, num_pub_ram: usize) -> Option<Self> {
        let st_off = 0usize;
        let reg_init_off = st_off.checked_add(1)?.checked_add(l2)?;
        let reg_cyc_off = reg_init_off.checked_add(32)?;
        let rom_init_off = reg_cyc_off.checked_add(l2.checked_mul(3)?)?;
        let rom_cyc_off = rom_init_off.checked_add(num_prog)?;
        let ram_init_off = rom_cyc_off.checked_add(l2)?;
        let ram_cyc_off = ram_init_off.checked_add(num_pub_ram)?;
        let raw_m = ram_cyc_off.checked_add(l2)?;
        let m = raw_m.checked_next_power_of_two()?.max(64);
        let if_off = 0usize;
        let ws_f_off = NUM_IF.checked_mul(l2)?;
        let rs_f_off = ws_f_off.checked_add(m)?;
        let ws_p_off = rs_f_off.checked_add(m)?;
        let rs_p_off = ws_p_off.checked_add(m)?;
        let num_f_elems = rs_p_off.checked_add(m)?;
        let limbs = num_f_elems.checked_mul(4)?;
        let log2 = limbs
            .checked_next_power_of_two()?
            .trailing_zeros()
            .max(MIN_LOG_CM2);
        Some(Self {
            l2,
            m,
            num_f_elems,
            log2,
            if_off,
            ws_f_off,
            rs_f_off,
            ws_p_off,
            rs_p_off,
            st_off,
            reg_init_off,
            reg_cyc_off,
            rom_init_off,
            rom_cyc_off,
            ram_init_off,
            ram_cyc_off,
        })
    }
}

/// Compute the `cm_2` log2 size for `(num_cycles, num_prog, num_pub_ram)` using checked arithmetic.
/// Shared single source of truth for `Statement::validate`, prover, and verifier.
pub(crate) fn cm2_log_for_shape(
    num_cycles: usize,
    num_prog: usize,
    num_pub_ram: usize,
) -> Option<u32> {
    Phase2Layout::try_new(num_cycles, num_prog, num_pub_ram).map(|l| l.log2)
}

fn pack_f_vec(elems: &[F], log2: u32) -> Vec<T> {
    let mut out = vec![T::zero(); 1usize << log2];
    let used = elems.len() * 4;
    #[cfg(feature = "parallel")]
    if elems.len() >= 1024 {
        const CHUNK: usize = 512;
        out[..used]
            .par_chunks_mut(4 * CHUNK)
            .zip(elems.par_chunks(CHUNK))
            .for_each(|(dst_chunk, src_chunk)| {
                for (dst, &x) in dst_chunk.chunks_exact_mut(4).zip(src_chunk.iter()) {
                    let d = decompose_bits_128(x);
                    dst[0] = T::from(d[0]);
                    dst[1] = T::from(d[1]);
                    dst[2] = T::from(d[2]);
                    dst[3] = T::from(d[3]);
                }
            });
        return out;
    }
    for (dst, &x) in out[..used].chunks_exact_mut(4).zip(elems.iter()) {
        let d = decompose_bits_128(x);
        dst[0] = T::from(d[0]);
        dst[1] = T::from(d[1]);
        dst[2] = T::from(d[2]);
        dst[3] = T::from(d[3]);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn fp_mem(addr: F, val_: F, ts: F, alpha: F, beta_c: F, gamma: F) -> F {
    addr.add(&val_.mul(&alpha)).add(&ts.mul(&beta_c)).add(&gamma)
}

#[allow(clippy::too_many_arguments)]
fn fp_state(
    t: F,
    pc: F,
    gas: F,
    halted: F,
    oog: F,
    a: F,
    a2: F,
    a3: F,
    a4: F,
    gamma: F,
) -> F {
    t.add(&pc.mul(&a))
        .add(&gas.mul(&a2))
        .add(&halted.mul(&a3))
        .add(&oog.mul(&a4))
        .add(&gamma)
}

fn build_cm2_elems(
    lay: &Phase2Layout,
    f_int: &[u64],
    program: &Program,
    stmt: &Statement,
    final_pc: u32,
    final_reg_ts: &[u32],
    final_rom_ts: &[u32],
    pub_final_ram_ts: &[u32],
    alpha: F,
    beta_c: F,
    gamma: F,
) -> Vec<F> {
    let l2 = lay.l2;
    let m = lay.m;
    let a2 = alpha.mul(&alpha);
    let a3 = a2.mul(&alpha);
    let a4 = a3.mul(&alpha);
    let mut e = vec![F::zero(); lay.num_f_elems];

    // Interface copies from cm_1 (monomial-basis lift).
    for slot in 0..NUM_IF {
        let src = &f_int[if_col(slot) * l2..][..l2];
        let dst = &mut e[lay.if_off + slot * l2..][..l2];
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = fe(s as u128);
        }
    }
    let get_if = |slot: usize, t: usize| fe(f_int[if_col(slot) * l2 + t] as u128);

    // Default unused padded slots to 1.
    e[lay.ws_f_off..lay.ws_f_off + m].fill(F::one());
    e[lay.rs_f_off..lay.rs_f_off + m].fill(F::one());

    // 1. State handoff.
    e[lay.ws_f_off + lay.st_off] = fp_state(
        F::zero(),
        fe(program.entry_pc as u128),
        F::zero(),
        F::zero(),
        F::zero(),
        alpha,
        a2,
        a3,
        a4,
        gamma,
    );
    e[lay.rs_f_off + lay.st_off] = fp_state(
        fe(l2 as u128),
        fe(final_pc as u128),
        fe(stmt.expected_gas_used as u128),
        F::one(),
        fe(stmt.expected_out_of_gas as u128),
        alpha,
        a2,
        a3,
        a4,
        gamma,
    );
    for t in 0..l2 {
        e[lay.ws_f_off + lay.st_off + 1 + t] = fp_state(
            fe((t + 1) as u128),
            get_if(1, t), // NEXT_PC
            get_if(6, t), // GAS_AFTER
            get_if(8, t), // HALTED_AFTER
            get_if(10, t), // OOG_AFTER
            alpha,
            a2,
            a3,
            a4,
            gamma,
        );
        e[lay.rs_f_off + lay.st_off + 1 + t] = fp_state(
            fe(t as u128),
            get_if(0, t), // PC
            get_if(5, t), // GAS_BEFORE
            get_if(7, t), // HALTED_BEFORE
            get_if(9, t), // OOG_BEFORE
            alpha,
            a2,
            a3,
            a4,
            gamma,
        );
    }

    // 2. Register file (3 touches per cycle).
    for r in 0..32 {
        e[lay.ws_f_off + lay.reg_init_off + r] = fp_mem(
            fe(r as u128),
            fe(stmt.initial_regs[r] as u128),
            F::zero(),
            alpha,
            beta_c,
            gamma,
        );
        e[lay.rs_f_off + lay.reg_init_off + r] = fp_mem(
            fe(r as u128),
            fe(stmt.expected_final_regs[r] as u128),
            fe(final_reg_ts[r] as u128),
            alpha,
            beta_c,
            gamma,
        );
    }
    for t in 0..l2 {
        let base = lay.reg_cyc_off + 3 * t;
        // rs1
        let rs1_base = get_if(11, t).add(&get_if(12, t).mul(&alpha)).add(&gamma);
        e[lay.rs_f_off + base] = rs1_base.add(&get_if(13, t).mul(&beta_c));
        e[lay.ws_f_off + base] = rs1_base.add(&fe((3 * t + 1) as u128).mul(&beta_c));
        // rs2
        let rs2_base = get_if(14, t).add(&get_if(15, t).mul(&alpha)).add(&gamma);
        e[lay.rs_f_off + base + 1] = rs2_base.add(&get_if(16, t).mul(&beta_c));
        e[lay.ws_f_off + base + 1] = rs2_base.add(&fe((3 * t + 2) as u128).mul(&beta_c));
        // rd
        let rd_addr_g = get_if(17, t).add(&gamma);
        e[lay.rs_f_off + base + 2] = rd_addr_g
            .add(&get_if(18, t).mul(&alpha))
            .add(&get_if(20, t).mul(&beta_c));
        e[lay.ws_f_off + base + 2] = rd_addr_g
            .add(&get_if(19, t).mul(&alpha))
            .add(&fe((3 * t + 3) as u128).mul(&beta_c));
    }

    // 3. Offline ROM lookup (O(T + |ROM|)).
    for (i, &ins) in program.instrs.iter().enumerate() {
        let rom_pc = fe((program.base_pc as u128) + (i as u128) * 4);
        let rom_w = fe(ins.encode_u128());
        e[lay.ws_f_off + lay.rom_init_off + i] = fp_mem(rom_pc, rom_w, F::zero(), alpha, beta_c, gamma);
        e[lay.rs_f_off + lay.rom_init_off + i] = fp_mem(
            rom_pc,
            rom_w,
            fe(final_rom_ts[i] as u128),
            alpha,
            beta_c,
            gamma,
        );
    }
    let sh32 = fe(1u128 << 32);
    for t in 0..l2 {
        let instr_f = get_if(2, t).add(&get_if(3, t).mul(&sh32));
        let rom_base = get_if(0, t).add(&instr_f.mul(&alpha)).add(&gamma);
        e[lay.rs_f_off + lay.rom_cyc_off + t] = rom_base.add(&get_if(4, t).mul(&beta_c));
        e[lay.ws_f_off + lay.rom_cyc_off + t] = rom_base.add(&fe((t + 1) as u128).mul(&beta_c));
    }

    // 4. Public RAM offline memory checking.
    for (i, &(addr, init_val)) in stmt.public_initial_ram.iter().enumerate() {
        let fin_val = stmt.expected_public_final_ram[i].1;
        e[lay.ws_f_off + lay.ram_init_off + i] = fp_mem(
            fe(addr as u128),
            fe(init_val as u128),
            F::zero(),
            alpha,
            beta_c,
            gamma,
        );
        e[lay.rs_f_off + lay.ram_init_off + i] = fp_mem(
            fe(addr as u128),
            fe(fin_val as u128),
            fe(pub_final_ram_ts[i] as u128),
            alpha,
            beta_c,
            gamma,
        );
    }
    for t in 0..l2 {
        let ma = get_if(21, t);
        if ma == F::zero() {
            // `ws_f` / `rs_f` slots are already initialized to `F::one()`.
            continue;
        }
        let addr_g = get_if(22, t).add(&gamma);
        let rh = addr_g
            .add(&get_if(23, t).mul(&alpha))
            .add(&get_if(25, t).mul(&beta_c));
        let wh = addr_g
            .add(&get_if(24, t).mul(&alpha))
            .add(&fe((t + 1) as u128).mul(&beta_c));
        e[lay.rs_f_off + lay.ram_cyc_off + t] = F::one().add(&ma.mul(&rh.add(&F::one())));
        e[lay.ws_f_off + lay.ram_cyc_off + t] = F::one().add(&ma.mul(&wh.add(&F::one())));
    }

    // Running prefix products.
    let mut pw = F::one();
    let mut pr = F::one();
    for k in 0..m {
        let wf = e[lay.ws_f_off + k];
        if wf != F::one() {
            pw = pw.mul(&wf);
        }
        let rf = e[lay.rs_f_off + k];
        if rf != F::one() {
            pr = pr.mul(&rf);
        }
        e[lay.ws_p_off + k] = pw;
        e[lay.rs_p_off + k] = pr;
    }
    debug_assert_eq!(pw, pr, "offline memory grand product mismatch!");
    e
}

/// Build the single `LinearClaim<F>` checking all `ws_f` / `rs_f` slots (State, Regs, ROM,
/// init/final RAM) and `mem_active`-gated RAM slots via one random linear combination!
#[allow(clippy::too_many_arguments)]
fn build_factor_consistency_claim(
    lay: &Phase2Layout,
    e_opt: Option<&[F]>,
    program: &Program,
    stmt: &Statement,
    final_pc: u32,
    final_reg_ts: &[u32],
    final_rom_ts: &[u32],
    pub_final_ram_ts: &[u32],
    alpha: F,
    beta_c: F,
    gamma: F,
    chi: F,
    b_basis: &[F; 4],
) -> (LinearClaim<F>, F) {
    let l2 = lay.l2;
    let m = lay.m;
    let a2 = alpha.mul(&alpha);
    let a3 = a2.mul(&alpha);
    let a4 = a3.mul(&alpha);

    let est_elems = 66
        + 12 * l2
        + 2 * program.instrs.len()
        + 2 * stmt.public_initial_ram.len()
        + 2 * m.saturating_sub(lay.ram_cyc_off + l2)
        + NUM_IF * l2;
    let mut elems: Vec<(usize, F)> = Vec::with_capacity(est_elems);
    let mut const_rhs = F::zero();
    let mut if_w = vec![F::zero(); NUM_IF * l2];

    let mut p_pow = F::one();
    #[inline(always)]
    fn next_coeff(p_pow: &mut F, chi: F) -> F {
        let c = *p_pow;
        *p_pow = c.mul(&chi);
        c
    }
    #[inline(always)]
    fn add_init_eq(
        p_pow: &mut F,
        chi: F,
        elems: &mut Vec<(usize, F)>,
        const_rhs: &mut F,
        f_idx: usize,
        rhs_const: F,
    ) {
        let coeff = next_coeff(p_pow, chi);
        if coeff != F::zero() {
            elems.push((f_idx, coeff));
        }
        *const_rhs = const_rhs.add(&coeff.mul(&rhs_const));
    }

    // State init & final
    add_init_eq(
        &mut p_pow,
        chi,
        &mut elems,
        &mut const_rhs,
        lay.ws_f_off + lay.st_off,
        fp_state(
            F::zero(),
            fe(program.entry_pc as u128),
            F::zero(),
            F::zero(),
            F::zero(),
            alpha,
            a2,
            a3,
            a4,
            gamma,
        ),
    );
    add_init_eq(
        &mut p_pow,
        chi,
        &mut elems,
        &mut const_rhs,
        lay.rs_f_off + lay.st_off,
        fp_state(
            fe(l2 as u128),
            fe(final_pc as u128),
            fe(stmt.expected_gas_used as u128),
            F::one(),
            fe(stmt.expected_out_of_gas as u128),
            alpha,
            a2,
            a3,
            a4,
            gamma,
        ),
    );
    for t in 0..l2 {
        let c_ws = next_coeff(&mut p_pow, chi);
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + lay.st_off + 1 + t, c_ws));
        }
        const_rhs = const_rhs.add(&c_ws.mul(&fe((t + 1) as u128).add(&gamma)));
        if_w[l2 + t] = if_w[l2 + t].add(&c_ws.mul(&alpha));
        if_w[6 * l2 + t] = if_w[6 * l2 + t].add(&c_ws.mul(&a2));
        if_w[8 * l2 + t] = if_w[8 * l2 + t].add(&c_ws.mul(&a3));
        if_w[10 * l2 + t] = if_w[10 * l2 + t].add(&c_ws.mul(&a4));

        let c_rs = next_coeff(&mut p_pow, chi);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + lay.st_off + 1 + t, c_rs));
        }
        const_rhs = const_rhs.add(&c_rs.mul(&fe(t as u128).add(&gamma)));
        if_w[t] = if_w[t].add(&c_rs.mul(&alpha));
        if_w[5 * l2 + t] = if_w[5 * l2 + t].add(&c_rs.mul(&a2));
        if_w[7 * l2 + t] = if_w[7 * l2 + t].add(&c_rs.mul(&a3));
        if_w[9 * l2 + t] = if_w[9 * l2 + t].add(&c_rs.mul(&a4));
    }

    // Regs init & final & cycles
    for r in 0..32 {
        add_init_eq(
            &mut p_pow,
            chi,
            &mut elems,
            &mut const_rhs,
            lay.ws_f_off + lay.reg_init_off + r,
            fp_mem(
                fe(r as u128),
                fe(stmt.initial_regs[r] as u128),
                F::zero(),
                alpha,
                beta_c,
                gamma,
            ),
        );
        add_init_eq(
            &mut p_pow,
            chi,
            &mut elems,
            &mut const_rhs,
            lay.rs_f_off + lay.reg_init_off + r,
            fp_mem(
                fe(r as u128),
                fe(stmt.expected_final_regs[r] as u128),
                fe(final_reg_ts[r] as u128),
                alpha,
                beta_c,
                gamma,
            ),
        );
    }
    for t in 0..l2 {
        let base = lay.reg_cyc_off + 3 * t;
        // rs1
        let c_rs = next_coeff(&mut p_pow, chi);
        let c_ws = next_coeff(&mut p_pow, chi);
        let c_sum = c_rs.add(&c_ws);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + base, c_rs));
        }
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + base, c_ws));
        }
        const_rhs = const_rhs
            .add(&c_sum.mul(&gamma))
            .add(&c_ws.mul(&fe((3 * t + 1) as u128).mul(&beta_c)));
        if_w[11 * l2 + t] = if_w[11 * l2 + t].add(&c_sum);
        if_w[12 * l2 + t] = if_w[12 * l2 + t].add(&c_sum.mul(&alpha));
        if_w[13 * l2 + t] = if_w[13 * l2 + t].add(&c_rs.mul(&beta_c));

        // rs2
        let c_rs = next_coeff(&mut p_pow, chi);
        let c_ws = next_coeff(&mut p_pow, chi);
        let c_sum = c_rs.add(&c_ws);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + base + 1, c_rs));
        }
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + base + 1, c_ws));
        }
        const_rhs = const_rhs
            .add(&c_sum.mul(&gamma))
            .add(&c_ws.mul(&fe((3 * t + 2) as u128).mul(&beta_c)));
        if_w[14 * l2 + t] = if_w[14 * l2 + t].add(&c_sum);
        if_w[15 * l2 + t] = if_w[15 * l2 + t].add(&c_sum.mul(&alpha));
        if_w[16 * l2 + t] = if_w[16 * l2 + t].add(&c_rs.mul(&beta_c));

        // rd
        let c_rs = next_coeff(&mut p_pow, chi);
        let c_ws = next_coeff(&mut p_pow, chi);
        let c_sum = c_rs.add(&c_ws);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + base + 2, c_rs));
        }
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + base + 2, c_ws));
        }
        const_rhs = const_rhs
            .add(&c_sum.mul(&gamma))
            .add(&c_ws.mul(&fe((3 * t + 3) as u128).mul(&beta_c)));
        if_w[17 * l2 + t] = if_w[17 * l2 + t].add(&c_sum);
        if_w[18 * l2 + t] = if_w[18 * l2 + t].add(&c_rs.mul(&alpha));
        if_w[19 * l2 + t] = if_w[19 * l2 + t].add(&c_ws.mul(&alpha));
        if_w[20 * l2 + t] = if_w[20 * l2 + t].add(&c_rs.mul(&beta_c));
    }

    // ROM init & final & cycles
    for (i, &ins) in program.instrs.iter().enumerate() {
        let rom_pc = fe((program.base_pc as u128) + (i as u128) * 4);
        let rom_w = fe(ins.encode_u128());
        add_init_eq(
            &mut p_pow,
            chi,
            &mut elems,
            &mut const_rhs,
            lay.ws_f_off + lay.rom_init_off + i,
            fp_mem(rom_pc, rom_w, F::zero(), alpha, beta_c, gamma),
        );
        add_init_eq(
            &mut p_pow,
            chi,
            &mut elems,
            &mut const_rhs,
            lay.rs_f_off + lay.rom_init_off + i,
            fp_mem(
                rom_pc,
                rom_w,
                fe(final_rom_ts[i] as u128),
                alpha,
                beta_c,
                gamma,
            ),
        );
    }
    let sh32 = fe(1u128 << 32);
    let alpha_sh32 = alpha.mul(&sh32);
    for t in 0..l2 {
        let c_rs = next_coeff(&mut p_pow, chi);
        let c_ws = next_coeff(&mut p_pow, chi);
        let c_sum = c_rs.add(&c_ws);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + lay.rom_cyc_off + t, c_rs));
        }
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + lay.rom_cyc_off + t, c_ws));
        }
        const_rhs = const_rhs
            .add(&c_sum.mul(&gamma))
            .add(&c_ws.mul(&fe((t + 1) as u128).mul(&beta_c)));
        if_w[t] = if_w[t].add(&c_sum);
        if_w[2 * l2 + t] = if_w[2 * l2 + t].add(&c_sum.mul(&alpha));
        if_w[3 * l2 + t] = if_w[3 * l2 + t].add(&c_sum.mul(&alpha_sh32));
        if_w[4 * l2 + t] = if_w[4 * l2 + t].add(&c_rs.mul(&beta_c));
    }

    // Public RAM init & final
    for (i, &(addr, init_val)) in stmt.public_initial_ram.iter().enumerate() {
        let fin_val = stmt.expected_public_final_ram[i].1;
        add_init_eq(
            &mut p_pow,
            chi,
            &mut elems,
            &mut const_rhs,
            lay.ws_f_off + lay.ram_init_off + i,
            fp_mem(
                fe(addr as u128),
                fe(init_val as u128),
                F::zero(),
                alpha,
                beta_c,
                gamma,
            ),
        );
        add_init_eq(
            &mut p_pow,
            chi,
            &mut elems,
            &mut const_rhs,
            lay.rs_f_off + lay.ram_init_off + i,
            fp_mem(
                fe(addr as u128),
                fe(fin_val as u128),
                fe(pub_final_ram_ts[i] as u128),
                alpha,
                beta_c,
                gamma,
            ),
        );
    }
    // Padded slots == 1
    for k in (lay.ram_cyc_off + l2)..m {
        let c_ws = next_coeff(&mut p_pow, chi);
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + k, c_ws));
        }
        let c_rs = next_coeff(&mut p_pow, chi);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + k, c_rs));
        }
        const_rhs = const_rhs.add(&c_ws).add(&c_rs);
    }
    // RAM cycles: note `mem_active == 0` zeroes `(addr, old, new, prev_ts)` in BitZ R1CS,
    // and when `mem_active == 1` we want `fp_mem(addr, val, ts)` else `1`.
    // Notice `if_w` uses linear binding: `h_r_active = addr + alpha*old + beta*prev_ts + ma*gamma + (1 - ma)`!
    // Wait: check `ma == 0 => addr=0, old=0, prev_ts=0 => 0 + 0 + 0 + 0 + 1 = 1`!!
    // Check `ma == 1 => addr + alpha*old + beta*prev_ts + gamma`!!
    // Same for writes: `addr + alpha*new + ma*(beta*(t+1) + gamma) + (1 - ma)`!!
    // ZERO extra quadratic zerocheck needed!!
    let gamma_p1 = gamma.add(&F::one());
    for t in 0..l2 {
        let c_rs = next_coeff(&mut p_pow, chi);
        let c_ws = next_coeff(&mut p_pow, chi);
        let c_sum = c_rs.add(&c_ws);
        if c_rs != F::zero() {
            elems.push((lay.rs_f_off + lay.ram_cyc_off + t, c_rs));
        }
        if c_ws != F::zero() {
            elems.push((lay.ws_f_off + lay.ram_cyc_off + t, c_ws));
        }
        const_rhs = const_rhs.add(&c_sum);
        if_w[22 * l2 + t] = if_w[22 * l2 + t].add(&c_sum);
        if_w[23 * l2 + t] = if_w[23 * l2 + t].add(&c_rs.mul(&alpha));
        if_w[24 * l2 + t] = if_w[24 * l2 + t].add(&c_ws.mul(&alpha));
        if_w[25 * l2 + t] = if_w[25 * l2 + t].add(&c_rs.mul(&beta_c));
        if_w[21 * l2 + t] = if_w[21 * l2 + t]
            .add(&c_sum.mul(&gamma_p1))
            .add(&c_ws.mul(&fe((t + 1) as u128).mul(&beta_c)));
    }

    // Subtract interface column weights into the same linear claim!
    for i in 0..if_w.len() {
        if if_w[i] != F::zero() {
            elems.push((lay.if_off + i, if_w[i]));
        }
    }

    // Sanity eval when proving (debug builds only — never waste ~250k GF128 ops in release).
    #[cfg(debug_assertions)]
    if let Some(e) = e_opt {
        let mut lhs = F::zero();
        for &(fi, coeff) in &elems {
            let d = decompose_bits_128(e[fi]);
            for li in 0..4 {
                lhs = lhs.add(&coeff.mul(&b_basis[li]).mul(&F::from(T::from(d[li]))));
            }
        }
        debug_assert_eq!(lhs, const_rhs, "cm2 factor consistency claim mismatch");
    }
    #[cfg(not(debug_assertions))]
    let _ = e_opt;

    (
        LinearClaim::elem4_sparse(elems, *b_basis, const_rhs),
        p_pow,
    )
}

/// Branchless multiplication by `x` (`fe(2)`) in `GF(2^128) = GF(2)[x]/(x^128 + x^7 + x^2 + x + 1)`.
#[inline]
fn mul_x_f(a: F) -> F {
    let v = val(a);
    let mask = 0u128.wrapping_sub(v >> 127);
    fe((v << 1) ^ (mask & 0x87))
}

/// Degree-3 zerocheck over `2 * m` steps enforcing `P[k] = P_prev[k] * F[k]` for both WS & RS.
fn prove_gp_steps(
    lay: &Phase2Layout,
    e: &[F],
    fs: &mut FiatShamir,
) -> (GrandProductStepProof, [LinearClaim<F>; 1]) {
    let m = lay.m;
    let total = 2 * m;
    let n_vars = total.trailing_zeros() as usize;
    let ws_p = &e[lay.ws_p_off..lay.ws_p_off + m];
    let rs_p = &e[lay.rs_p_off..lay.rs_p_off + m];
    let ws_f = &e[lay.ws_f_off..lay.ws_f_off + m];
    let rs_f = &e[lay.rs_f_off..lay.rs_f_off + m];

    let tau: Vec<F> = (0..n_vars).map(|_| chal(fs)).collect();
    let mut eq = eq_table(&tau);
    let mut claim = F::zero();
    let mut rounds = Vec::with_capacity(n_vars);
    let mut r_pts = Vec::with_capacity(n_vars);

    // Round 0 shortcut: since `cur_p[i] == prev_p[i] * fac[i]` at every index,
    //   P_i(0) = P_i(1) = 0, and P_i(2) = P_i(3) = dp * df * fe(6).
    // Read directly from `e` (ws/rs slices) to avoid copying `2 * m` elements before round 0.
    let half0 = m;
    let half_m = m / 2;
    let eval_pair0 = |acc: &mut [Acc256; 2], i: usize| {
        let (p_slice, f_slice, j) = if i < half_m {
            (ws_p, ws_f, i)
        } else {
            (rs_p, rs_f, i - half_m)
        };
        let k = 2 * j;
        let p0 = if k == 0 { F::one() } else { p_slice[k - 1] };
        let dp = p_slice[k].add(&p0);
        if dp == F::zero() {
            return;
        }
        let f0 = f_slice[k];
        let df = f_slice[k + 1].add(&f0);
        if df == F::zero() {
            return;
        }
        let dpdf = dp.mul(&df);
        let e0 = eq[2 * i];
        let de = eq[2 * i + 1].add(&e0);
        let ev2 = e0.add(&mul_x_f(de));
        let ev3 = ev2.add(&de);
        acc[0].add_mul(ev2, dpdf);
        acc[1].add_mul(ev3, dpdf);
    };
    #[cfg(feature = "parallel")]
    let acc0 = if half0 >= 512 {
        (0..half0)
            .into_par_iter()
            .fold(
                || [Acc256::default(); 2],
                |mut acc, i| {
                    eval_pair0(&mut acc, i);
                    acc
                },
            )
            .reduce(
                || [Acc256::default(); 2],
                |mut x, y| {
                    x[0].merge(y[0]);
                    x[1].merge(y[1]);
                    x
                },
            )
    } else {
        let mut acc = [Acc256::default(); 2];
        for i in 0..half0 {
            eval_pair0(&mut acc, i);
        }
        acc
    };
    #[cfg(not(feature = "parallel"))]
    let acc0 = {
        let mut acc = [Acc256::default(); 2];
        for i in 0..half0 {
            eval_pair0(&mut acc, i);
        }
        acc
    };
    let s6 = fe(6);
    let g0_round = [
        F::zero(),
        F::zero(),
        acc0[0].reduce().mul(&s6),
        acc0[1].reduce().mul(&s6),
    ];
    debug_assert_eq!(g0_round[0].add(&g0_round[1]), claim);
    absorb_f(fs, b"bitz-vm-gp-round", &g0_round);
    let r0 = chal(fs);
    claim = interpolate_deg3_f(&g0_round, r0);
    rounds.push(g0_round.map(val));
    r_pts.push(r0);

    // Fold round 0 straight from `e` into half-length (`m`) working buffers.
    let mut prev_p = vec![F::zero(); half0];
    let mut cur_p = vec![F::zero(); half0];
    let mut fac = vec![F::zero(); half0];
    let mut eq_next = vec![F::zero(); half0];
    let fold_chunk0 = |base: usize,
                       o_prev: &mut [F],
                       o_cur: &mut [F],
                       o_fac: &mut [F],
                       o_eq: &mut [F]| {
        for off in 0..o_prev.len() {
            let i = base + off;
            let (p_slice, f_slice, j) = if i < half_m {
                (ws_p, ws_f, i)
            } else {
                (rs_p, rs_f, i - half_m)
            };
            let k = 2 * j;
            let p0 = if k == 0 { F::one() } else { p_slice[k - 1] };
            let c0 = p_slice[k];
            let c1 = p_slice[k + 1];
            let f0 = f_slice[k];
            let f1 = f_slice[k + 1];
            let e_idx = 2 * i;
            o_prev[off] = fold_pair_f(p0, c0, r0);
            o_cur[off] = fold_pair_f(c0, c1, r0);
            o_fac[off] = fold_pair_f(f0, f1, r0);
            o_eq[off] = fold_pair_f(eq[e_idx], eq[e_idx + 1], r0);
        }
    };
    #[cfg(feature = "parallel")]
    if half0 >= 1024 {
        const CHUNK: usize = 512;
        prev_p
            .par_chunks_mut(CHUNK)
            .zip(cur_p.par_chunks_mut(CHUNK))
            .zip(fac.par_chunks_mut(CHUNK))
            .zip(eq_next.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(ci, (((o_prev, o_cur), o_fac), o_eq))| {
                fold_chunk0(ci * CHUNK, o_prev, o_cur, o_fac, o_eq);
            });
    } else {
        fold_chunk0(0, &mut prev_p, &mut cur_p, &mut fac, &mut eq_next);
    }
    #[cfg(not(feature = "parallel"))]
    fold_chunk0(0, &mut prev_p, &mut cur_p, &mut fac, &mut eq_next);

    std::mem::swap(&mut eq, &mut eq_next);
    let mut prev_p_next = vec![F::zero(); half_m];
    let mut cur_p_next = vec![F::zero(); half_m];
    let mut fac_next = vec![F::zero(); half_m];
    let mut cur_len = half0;

    for _ in 1..n_vars {
        let half = cur_len / 2;
        let eval_pair = |acc: &mut [Acc256; 3], i: usize| {
            let p0 = prev_p[2 * i];
            let dp = prev_p[2 * i + 1].add(&p0);
            let c0 = cur_p[2 * i];
            let dc = cur_p[2 * i + 1].add(&c0);
            let f0 = fac[2 * i];
            let df = fac[2 * i + 1].add(&f0);
            let e0 = eq[2 * i];
            let de = eq[2 * i + 1].add(&e0);
            let ev2 = e0.add(&mul_x_f(de));
            let ev3 = ev2.add(&de);
            let h0 = c0.add(&p0.mul(&f0));
            if dp == F::zero() && df == F::zero() {
                if dc == F::zero() {
                    if h0 != F::zero() {
                        acc[0].add_mul(e0, h0);
                        acc[1].add_mul(ev2, h0);
                        acc[2].add_mul(ev3, h0);
                    }
                } else {
                    let h2 = h0.add(&mul_x_f(dc));
                    let h3 = h2.add(&dc);
                    acc[0].add_mul(e0, h0);
                    acc[1].add_mul(ev2, h2);
                    acc[2].add_mul(ev3, h3);
                }
                return;
            }

            let pv2 = p0.add(&mul_x_f(dp));
            let cv2 = c0.add(&mul_x_f(dc));
            let fv2 = f0.add(&mul_x_f(df));
            let h2 = cv2.add(&pv2.mul(&fv2));

            let pv3 = pv2.add(&dp);
            let cv3 = cv2.add(&dc);
            let fv3 = fv2.add(&df);
            let h3 = cv3.add(&pv3.mul(&fv3));

            acc[0].add_mul(e0, h0);
            acc[1].add_mul(ev2, h2);
            acc[2].add_mul(ev3, h3);
        };
        #[cfg(feature = "parallel")]
        let acc = if half >= 512 {
            (0..half)
                .into_par_iter()
                .fold(
                    || [Acc256::default(); 3],
                    |mut acc, i| {
                        eval_pair(&mut acc, i);
                        acc
                    },
                )
                .reduce(
                    || [Acc256::default(); 3],
                    |mut x, y| {
                        x[0].merge(y[0]);
                        x[1].merge(y[1]);
                        x[2].merge(y[2]);
                        x
                    },
                )
        } else {
            let mut acc = [Acc256::default(); 3];
            for i in 0..half {
                eval_pair(&mut acc, i);
            }
            acc
        };
        #[cfg(not(feature = "parallel"))]
        let acc = {
            let mut acc = [Acc256::default(); 3];
            for i in 0..half {
                eval_pair(&mut acc, i);
            }
            acc
        };
        let g0 = acc[0].reduce();
        let g2 = acc[1].reduce();
        let g3 = acc[2].reduce();
        let g = [g0, claim.add(&g0), g2, g3];
        debug_assert_eq!(g[0].add(&g[1]), claim);
        absorb_f(fs, b"bitz-vm-gp-round", &g);
        let rj = chal(fs);
        claim = interpolate_deg3_f(&g, rj);
        rounds.push(g.map(val));
        r_pts.push(rj);

        fold_cols4_into(
            &prev_p,
            &cur_p,
            &fac,
            &eq,
            &mut prev_p_next,
            &mut cur_p_next,
            &mut fac_next,
            &mut eq_next,
            half,
            rj,
        );
        std::mem::swap(&mut prev_p, &mut prev_p_next);
        std::mem::swap(&mut cur_p, &mut cur_p_next);
        std::mem::swap(&mut fac, &mut fac_next);
        std::mem::swap(&mut eq, &mut eq_next);
        cur_len = half;
    }
    let finals = [prev_p[0], cur_p[0], fac[0]];
    absorb_f(fs, b"bitz-vm-gp-finals", &finals);
    let c_batch = chal(fs);
    let c2 = c_batch.mul(&c_batch);
    let b = beta();
    let eq_r = eq_table(&r_pts);

    // Note `prev_p` at `k == 0` is constant `1`!
    let mut prev_const = F::zero();
    let mut elems = Vec::with_capacity(6 * m);
    for side in 0..2 {
        let p_off = if side == 0 { lay.ws_p_off } else { lay.rs_p_off };
        let f_off = if side == 0 { lay.ws_f_off } else { lay.rs_f_off };
        let eq_side = &eq_r[side * m..(side + 1) * m];
        for (k, &er) in eq_side.iter().enumerate() {
            if k == 0 {
                prev_const = prev_const.add(&er);
            } else if er != F::zero() {
                elems.push((p_off + k - 1, er));
            }
            if er != F::zero() {
                let ce = c_batch.mul(&er);
                if ce != F::zero() {
                    elems.push((p_off + k, ce));
                }
                let c2e = c2.mul(&er);
                if c2e != F::zero() {
                    elems.push((f_off + k, c2e));
                }
            }
        }
    }
    let val_ = finals[0]
        .add(&prev_const)
        .add(&c_batch.mul(&finals[1]))
        .add(&c2.mul(&finals[2]));
    (
        GrandProductStepProof {
            rounds,
            finals: finals.map(val),
        },
        [LinearClaim::elem4_sparse(elems, b, val_)],
    )
}

fn verify_gp_steps(
    lay: &Phase2Layout,
    proof: &GrandProductStepProof,
    fs: &mut FiatShamir,
) -> Option<LinearClaim<F>> {
    let m = lay.m;
    let total = 2 * m;
    let n_vars = total.trailing_zeros() as usize;
    if proof.rounds.len() != n_vars {
        return None;
    }
    let tau: Vec<F> = (0..n_vars).map(|_| chal(fs)).collect();
    let mut claim = F::zero();
    let mut r_pts = Vec::with_capacity(n_vars);
    for g_raw in &proof.rounds {
        let g = g_raw.map(fe);
        if g[0].add(&g[1]) != claim {
            return None;
        }
        absorb_f(fs, b"bitz-vm-gp-round", &g);
        let rj = chal(fs);
        claim = interpolate_deg3_f(&g, rj);
        r_pts.push(rj);
    }
    let finals = proof.finals.map(fe);
    let expected = eq_eval(&tau, &r_pts).mul(&finals[1].add(&finals[0].mul(&finals[2])));
    if expected != claim {
        return None;
    }
    absorb_f(fs, b"bitz-vm-gp-finals", &finals);
    let c_batch = chal(fs);
    let c2 = c_batch.mul(&c_batch);
    let b = beta();
    let eq_r = eq_table(&r_pts);
    let mut prev_const = F::zero();
    let mut elems = Vec::with_capacity(6 * m);
    for side in 0..2 {
        let p_off = if side == 0 { lay.ws_p_off } else { lay.rs_p_off };
        let f_off = if side == 0 { lay.ws_f_off } else { lay.rs_f_off };
        for k in 0..m {
            let er = eq_r[side * m + k];
            if k == 0 {
                prev_const = prev_const.add(&er);
            } else if er != F::zero() {
                elems.push((p_off + k - 1, er));
            }
            let ce = c_batch.mul(&er);
            if ce != F::zero() {
                elems.push((p_off + k, ce));
            }
            let c2e = c2.mul(&er);
            if c2e != F::zero() {
                elems.push((f_off + k, c2e));
            }
        }
    }
    let val_ = finals[0]
        .add(&prev_const)
        .add(&c_batch.mul(&finals[1]))
        .add(&c2.mul(&finals[2]));
    Some(LinearClaim::elem4_sparse(elems, b, val_))
}

fn bitz_context(stmt: &Statement, final_pc: u32, rts: &[u32], romts: &[u32], ramts: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"ligerito-vm-bitz-native-v1");
    h.update(stmt.transcript_digest());
    h.update(final_pc.to_le_bytes());
    h.update((rts.len() as u32).to_le_bytes());
    for &x in rts {
        h.update(x.to_le_bytes());
    }
    h.update((romts.len() as u32).to_le_bytes());
    for &x in romts {
        h.update(x.to_le_bytes());
    }
    h.update((ramts.len() as u32).to_le_bytes());
    for &x in ramts {
        h.update(x.to_le_bytes());
    }
    h.finalize().into()
}

/// Structured per-phase wall-clock timing breakdown (milliseconds) for RV32IM BitZ zkVM proving.
///
/// On `wasm32` targets where `std::time::Instant` is unavailable, all fields report `0.0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BitzVmTimings {
    pub fill_witness_ms: f64,
    pub build_r1cs_ms: f64,
    pub cm1_bitify_pack_ms: f64,
    pub cm1_commit_ms: f64,
    pub r1cs_zerocheck_ms: f64,
    pub bitwise_zerocheck_ms: f64,
    pub cm2_build_pack_ms: f64,
    pub cm2_commit_ms: f64,
    pub cm2_claims_ms: f64,
    pub cm2_open_ms: f64,
    pub ring_switch_if_ms: f64,
    pub cm1_gkr_ms: f64,
    pub cm1_open_ms: f64,
    pub total_ms: f64,
}

impl BitzVmTimings {
    /// Total time spent in the five phases executed on WebGPU in the GPU prover
    /// (`cm1_commit`, `cm2_commit`, `cm2_open`, `cm1_gkr`, `cm1_open`).
    pub fn gpu_accelerated_ms(&self) -> f64 {
        self.cm1_commit_ms
            + self.cm2_commit_ms
            + self.cm2_open_ms
            + self.cm1_gkr_ms
            + self.cm1_open_ms
    }

    /// Total time spent in phases currently executed on CPU (`fill_witness`, `build_r1cs`,
    /// `cm1_bitify_pack`, `r1cs_zerocheck`, `bitwise_zerocheck`, `cm2_build_pack`,
    /// `cm2_claims`, `ring_switch_if`).
    pub fn cpu_only_ms(&self) -> f64 {
        self.fill_witness_ms
            + self.build_r1cs_ms
            + self.cm1_bitify_pack_ms
            + self.r1cs_zerocheck_ms
            + self.bitwise_zerocheck_ms
            + self.cm2_build_pack_ms
            + self.cm2_claims_ms
            + self.ring_switch_if_ms
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct Timer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    #[inline]
    fn now() -> Self {
        Self(std::time::Instant::now())
    }
    #[inline]
    fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1e3
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct Timer;

#[cfg(target_arch = "wasm32")]
impl Timer {
    #[inline]
    fn now() -> Self {
        Self
    }
    #[inline]
    fn elapsed_ms(&self) -> f64 {
        0.0
    }
}

/// Optional per-phase wall-clock timing (`--features profile`, native only). Compiles to nothing otherwise.
#[cfg(all(feature = "profile", not(target_arch = "wasm32")))]
mod prof {
    use std::time::Instant;
    pub struct Phase(Instant, &'static str);
    pub fn start(name: &'static str) -> Phase {
        Phase(Instant::now(), name)
    }
    impl Drop for Phase {
        fn drop(&mut self) {
            eprintln!("[profile] {:<28} {:>9.1} ms", self.1, self.0.elapsed().as_secs_f64() * 1e3);
        }
    }
}
#[cfg(not(all(feature = "profile", not(target_arch = "wasm32"))))]
mod prof {
    pub struct Phase;
    #[inline(always)]
    pub fn start(_: &'static str) -> Phase {
        Phase
    }
}

// ---------------------------------------------------------------- Public API

/// Prove a public-validity RV32IM execution using the BitZ-native packed VM (`Pack32(bits)`),
/// defaulting to rate `1/8` (`log_inv_rate = 3`).
pub fn prove_vm_bitz(
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
) -> Result<BitzVmProof, VmError> {
    prove_vm_bitz_with_rate(program, stmt, policy, grind_bits, LOG_INV_RATE)
}

/// Prove a public-validity RV32IM execution using the BitZ-native packed VM (`Pack32(bits)`)
/// with a configurable Reed-Solomon code rate `2^-log_inv_rate` (`log_inv_rate in 1..=4`).
/// Lower `log_inv_rate` (e.g. `1` = rate `1/2`) trades larger proof size for faster proving.
pub fn prove_vm_bitz_with_rate(
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<BitzVmProof, VmError> {
    let (proof, _) =
        prove_vm_bitz_with_rate_profiled(program, stmt, policy, grind_bits, log_inv_rate)?;
    Ok(proof)
}

/// Like [`prove_vm_bitz_with_rate`], also returning structured per-phase wall-clock timings
/// ([`BitzVmTimings`]).
pub fn prove_vm_bitz_with_rate_profiled(
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<(BitzVmProof, BitzVmTimings), VmError> {
    if !(1..=4).contains(&log_inv_rate) {
        return Err(VmError::PcsError(format!(
            "log_inv_rate {log_inv_rate} must be in 1..=4"
        )));
    }
    if stmt.advice_words != 0 {
        return Err(VmError::InvalidStatement(
            "prove_vm_bitz is public-validity only (advice_words must be 0); use prove_vm for private advice"
                .into(),
        ));
    }
    if stmt.num_cycles < MIN_L2 || !stmt.num_cycles.is_power_of_two() {
        return Err(VmError::InvalidStatement(
            "prove_vm_bitz requires num_cycles to be a power of two >= 32".into(),
        ));
    }
    let l2 = stmt.num_cycles;
    let r2 = l2.trailing_zeros() as usize;
    let (r1, log1) = select_layout(ROWS_F, 32, l2).map_err(|e| VmError::PcsError(e.to_string()))?;
    let l1 = 1usize << r1;
    let queries = select_queries(policy, grind_bits, log_inv_rate)?;
    let lay = Phase2Layout::try_new(l2, program.instrs.len(), stmt.public_initial_ram.len())
        .ok_or_else(|| {
            VmError::InvalidStatement(format!("cm2 layout overflows for num_cycles={l2}"))
        })?;
    if lay.log2 > MAX_LOG_CM2 {
        return Err(VmError::PcsError(format!(
            "cm2 log {} exceeds MAX_LOG_CM2 ({MAX_LOG_CM2})",
            lay.log2
        )));
    }
    let vcfg2 = verifier_config_narrow_with_rate(lay.log2, log_inv_rate, queries);
    admit(&vcfg2, grind_bits, policy)
        .map_err(|e| VmError::PcsError(format!("cm2 rejected by policy: {e:?}")))?;
    let pcfg2 = prover_config_narrow_with_rate::<T, F>(lay.log2, log_inv_rate, queries);

    let t_total = Timer::now();
    let _p_total = prof::start("TOTAL prove_vm_bitz");
    let t_w = Timer::now();
    let p = prof::start("fill_witness");
    let (f_int, final_pc, final_reg_ts, final_rom_ts, pub_final_ram_ts) =
        fill_witness(program, stmt, l2)?;
    drop(p);
    let fill_witness_ms = t_w.elapsed_ms();
    let ctx = bitz_context(stmt, final_pc, &final_reg_ts, &final_rom_ts, &pub_final_ram_ts);
    let t_r1cs = Timer::now();
    let p = prof::start("build_r1cs");
    let r1cs = build_rv32im_r1cs(l2, stmt);
    drop(p);
    let build_r1cs_ms = t_r1cs.elapsed_ms();
    let _p_pcs = prof::start("pcs (cm1 commit+all below+open)");
    let inst_digest = r1cs.instance_digest();
    let b_basis = beta();

    let (
        cm1_proof,
        (
            sub_proofs,
            bitwise_zc,
            if_col_claims,
            gp_proof,
            cm2_proof,
            r1cs_zerocheck_ms,
            bitwise_zerocheck_ms,
            cm2_build_pack_ms,
            cm2_commit_ms,
            cm2_claims_ms,
            cm2_open_ms,
            ring_switch_if_ms,
        ),
        pcs_t,
    ) = BitzPcs::prove_post_commit_hybrid_claims_with_rate_timed(
            &f_int,
            ROWS_F,
            l2,
            32,
            &ctx,
            policy,
            grind_bits,
            log_inv_rate,
            |bits, lig_fs, root1| {
                // 1. Dual-prime BitZ integer R1CS zerocheck over Z (strictly post-commit!).
                let t_rzc = Timer::now();
                lig_fs.absorb_bytes(b"bitz-r1cs-instance", &inst_digest);
                let mut pfs = PrimeFs::from_seed(*root1);
                pfs.absorb(b"ctx", &ctx);
                pfs.absorb(b"instance", &inst_digest);
                let (q1, q2) = r1cs.derive_dual_primes(root1, &ctx, &inst_digest, l1);
                let p = prof::start("r1cs zerocheck (2 primes)");
                let (sp1, cl1) = r1cs
                    .prove_one_prime(&f_int, q1, &mut pfs)
                    .map_err(|e| ligerito_bitz::BitzError::InvalidParams(e.to_string()))?;
                let (sp2, cl2) = r1cs
                    .prove_one_prime(&f_int, q2, &mut pfs)
                    .map_err(|e| ligerito_bitz::BitzError::InvalidParams(e.to_string()))?;
                drop(p);
                lig_fs.absorb_bytes(b"bitz-r1cs-dual-fs", &pfs.state);
                let r1cs_zerocheck_ms = t_rzc.elapsed_ms();

                // 2. GF(2) bitwise zerocheck (XOR/AND/OR) directly on cm_1's packed bits.
                let t_bw = Timer::now();
                let p = prof::start("bitwise zerocheck");
                let (bw_proof, bw_lin) = prove_bitwise_zerocheck(bits, l1, l2, r2, lig_fs);
                drop(p);
                let bitwise_zerocheck_ms = t_bw.elapsed_ms();

                // 3. Draw Phase-2 offline memory checking challenges (strictly post-cm_1!).
                let alpha = chal(lig_fs);
                let beta_c = chal(lig_fs);
                let gamma = chal(lig_fs);

                // 4. Commit cm_2 (Phase-2 interface copies + running products).
                let t_cm2_pack = Timer::now();
                let p = prof::start("build cm2 elems + pack");
                let e = build_cm2_elems(
                    &lay,
                    &f_int,
                    program,
                    stmt,
                    final_pc,
                    &final_reg_ts,
                    &final_rom_ts,
                    &pub_final_ram_ts,
                    alpha,
                    beta_c,
                    gamma,
                );
                let poly2 = pack_f_vec(&e, lay.log2);
                drop(p);
                let cm2_build_pack_ms = t_cm2_pack.elapsed_ms();
                let mut fs2 = lig_fs.clone();
                fs2.absorb_bytes(b"bitz-vm-cm2-domain", &ctx);

                let p_cm2 = prof::start("cm2 commit+gkr+open");
                let t_cm2_commit = Timer::now();
                let (cm2_proof, (gp_proof, r_if_lane, batch_if, if_col_claims, cm2_commit_ms, cm2_claims_ms, t_cm2_open_start)) =
                    prove_grinded_with_post_commit_linear_claims(
                        &pcfg2,
                        &poly2,
                        fs2,
                        grind_bits,
                        |fs2, root2| {
                            let cm2_commit_ms = t_cm2_commit.elapsed_ms();
                            let t_cm2_claims = Timer::now();
                            fs2.absorb_bytes(b"bitz-vm-cm2-root", root2);
                            let chi = chal(fs2);
                            let p = prof::start("cm2: factor consistency claim");
                            let (fac_cl, _) = build_factor_consistency_claim(
                                &lay,
                                Some(&e),
                                program,
                                stmt,
                                final_pc,
                                &final_reg_ts,
                                &final_rom_ts,
                                &pub_final_ram_ts,
                                alpha,
                                beta_c,
                                gamma,
                                chi,
                                &b_basis,
                            );
                            drop(p);
                            // Check final products match: ws_prod[m-1] == rs_prod[m-1]
                            let eq_prod_cl = LinearClaim::elem4_sparse(
                                vec![
                                    (lay.ws_p_off + lay.m - 1, F::one()),
                                    (lay.rs_p_off + lay.m - 1, F::one()),
                                ],
                                b_basis,
                                F::zero(),
                            );

                            // Running-product step zerocheck
                            let p = prof::start("cm2: gp steps zerocheck");
                            let (gp_proof, [gp_cl]) = prove_gp_steps(&lay, &e, fs2);
                            drop(p);

                            // Bind cm_1 <-> cm_2 interface columns at random point `r_if_lane`.
                            let batch_if = chal(fs2);
                            let mut b_pows = [F::one(); NUM_IF];
                            for i in 1..NUM_IF {
                                b_pows[i] = b_pows[i - 1].mul(&batch_if);
                            }
                            let p = prof::start("cm2: interface claims+weights");
                            let mut if_col_claims = vec![F::zero(); l2];
                            for (s, &bp) in b_pows.iter().enumerate() {
                                let src = &e[lay.if_off + s * l2..][..l2];
                                for (acc, &val_f) in if_col_claims.iter_mut().zip(src.iter()) {
                                    *acc = acc.add(&bp.mul(&val_f));
                                }
                            }
                            absorb_f(fs2, b"bitz-vm-if-cc", &if_col_claims);
                            let r_if_lane: Vec<F> = (0..r2).map(|_| chal(fs2)).collect();
                            let eq_if = eq_table(&r_if_lane);
                            let if_val = (0..l2)
                                .fold(F::zero(), |acc, t| acc.add(&eq_if[t].mul(&if_col_claims[t])));
                            let if_cm2_cl = LinearClaim::elem4_outer(
                                lay.if_off,
                                b_pows.to_vec(),
                                eq_if,
                                b_basis,
                                if_val,
                            );

                            drop(p);
                            let cm2_claims_ms = t_cm2_claims.elapsed_ms();
                            let t_cm2_open_start = Timer::now();
                            Ok((
                                vec![fac_cl, eq_prod_cl, gp_cl, if_cm2_cl],
                                (gp_proof, r_if_lane, batch_if, if_col_claims, cm2_commit_ms, cm2_claims_ms, t_cm2_open_start),
                            ))
                        },
                    )
                    .map_err(|err| ligerito_bitz::BitzError::PcsError(format!("{err:?}")))?;
                let cm2_open_ms = t_cm2_open_start.elapsed_ms();

                drop(p_cm2);
                // Bind cm_2 into cm_1's transcript and ring-switch interface columns against cm_1!
                let t_rs = Timer::now();
                let p = prof::start("ring-switch if claims");
                let root2 = cm2_proof
                    .proof
                    .initial_ligero_cm
                    .root
                    .root
                    .unwrap_or([0u8; 32]);
                lig_fs.absorb_bytes(b"bitz-vm-cm2-root-bind", &root2);
                absorb_f(lig_fs, b"bitz-vm-if-cc-bind", &if_col_claims);
                let _ = r_if_lane;
                let if_rs_alpha = chal(lig_fs);
                let if_rs_gamma = chal(lig_fs);

                let mut z_if = vec![F::zero(); l1];
                let mut bp = F::one();
                for s in 0..NUM_IF {
                    let row_base = if_col(s) * 32;
                    for b in 0..32 {
                        z_if[row_base + b] = z_if[row_base + b].add(&bp.mul(&fe(1u128 << b)));
                    }
                    bp = bp.mul(&batch_if);
                }
                let if_cm1_cl =
                    ring_switch_claim(&z_if, &if_col_claims, l1, l2, if_rs_alpha, if_rs_gamma);

                drop(p);
                let ring_switch_if_ms = t_rs.elapsed_ms();
                let if_cc_u128: Vec<u128> = if_col_claims.into_iter().map(val).collect();
                Ok((
                    vec![cl1, cl2],
                    vec![bw_lin, if_cm1_cl],
                    (
                        [sp1, sp2],
                        bw_proof,
                        if_cc_u128,
                        gp_proof,
                        cm2_proof,
                        r1cs_zerocheck_ms,
                        bitwise_zerocheck_ms,
                        cm2_build_pack_ms,
                        cm2_commit_ms,
                        cm2_claims_ms,
                        cm2_open_ms,
                        ring_switch_if_ms,
                    ),
                ))
            },
        )
        .map_err(|e| VmError::PcsError(format!("{e}")))?;

    let timings = BitzVmTimings {
        fill_witness_ms,
        build_r1cs_ms,
        cm1_bitify_pack_ms: pcs_t.bitify_pack_ms,
        cm1_commit_ms: pcs_t.commit_ms,
        r1cs_zerocheck_ms,
        bitwise_zerocheck_ms,
        cm2_build_pack_ms,
        cm2_commit_ms,
        cm2_claims_ms,
        cm2_open_ms,
        ring_switch_if_ms,
        cm1_gkr_ms: pcs_t.gkr_and_ring_switch_ms,
        cm1_open_ms: pcs_t.ligerito_open_ms,
        total_ms: t_total.elapsed_ms(),
    };

    Ok((
        BitzVmProof {
            num_cycles: l2,
            log1,
            log2: lay.log2,
            log_inv_rate: log_inv_rate as u8,
            queries: queries as u32,
            grind_bits,
            final_pc,
            final_reg_ts,
            final_rom_ts,
            pub_final_ram_ts,
            sub_proofs,
            bitwise_zc,
            if_col_claims,
            cm1_proof,
            gp_proof,
            cm2_proof,
        },
        timings,
    ))
}

/// Async WebGPU equivalent of [`prove_vm_bitz`] running both `cm_1` (BitZ PCS + bucketed GKR)
/// and `cm_2` (Phase-2 offline memory checking) on a single shared [`ligerito_bitz::WebGpuBitzPcs`].
#[cfg(feature = "webgpu")]
pub async fn prove_vm_bitz_webgpu_async(
    gpu_pcs: &ligerito_bitz::WebGpuBitzPcs,
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
) -> Result<BitzVmProof, VmError> {
    prove_vm_bitz_with_rate_webgpu_async(gpu_pcs, program, stmt, policy, grind_bits, LOG_INV_RATE)
        .await
}

/// Synchronous native wrapper around [`prove_vm_bitz_webgpu_async`].
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub fn prove_vm_bitz_webgpu(
    gpu_pcs: &ligerito_bitz::WebGpuBitzPcs,
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
) -> Result<BitzVmProof, VmError> {
    pollster::block_on(prove_vm_bitz_webgpu_async(
        gpu_pcs, program, stmt, policy, grind_bits,
    ))
}

/// Synchronous native wrapper around [`prove_vm_bitz_with_rate_webgpu_async`].
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub fn prove_vm_bitz_with_rate_webgpu(
    gpu_pcs: &ligerito_bitz::WebGpuBitzPcs,
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<BitzVmProof, VmError> {
    pollster::block_on(prove_vm_bitz_with_rate_webgpu_async(
        gpu_pcs,
        program,
        stmt,
        policy,
        grind_bits,
        log_inv_rate,
    ))
}

/// Synchronous native wrapper around [`prove_vm_bitz_with_rate_webgpu_profiled_async`].
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
pub fn prove_vm_bitz_with_rate_webgpu_profiled(
    gpu_pcs: &ligerito_bitz::WebGpuBitzPcs,
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<(BitzVmProof, BitzVmTimings), VmError> {
    pollster::block_on(prove_vm_bitz_with_rate_webgpu_profiled_async(
        gpu_pcs,
        program,
        stmt,
        policy,
        grind_bits,
        log_inv_rate,
    ))
}

/// Async WebGPU equivalent of [`prove_vm_bitz_with_rate`], executing `cm_1`, bucketed GKR,
/// and `cm_2` on one shared [`ligerito_bitz::WebGpuBitzPcs`] (`wgpu::Device`).
#[cfg(feature = "webgpu")]
pub async fn prove_vm_bitz_with_rate_webgpu_async(
    gpu_pcs: &ligerito_bitz::WebGpuBitzPcs,
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<BitzVmProof, VmError> {
    let (proof, _) = prove_vm_bitz_with_rate_webgpu_profiled_async(
        gpu_pcs,
        program,
        stmt,
        policy,
        grind_bits,
        log_inv_rate,
    )
    .await?;
    Ok(proof)
}

/// Like [`prove_vm_bitz_with_rate_webgpu_async`], also returning structured per-phase
/// wall-clock timings ([`BitzVmTimings`]).
#[cfg(feature = "webgpu")]
pub async fn prove_vm_bitz_with_rate_webgpu_profiled_async(
    gpu_pcs: &ligerito_bitz::WebGpuBitzPcs,
    program: &Program,
    stmt: &Statement,
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<(BitzVmProof, BitzVmTimings), VmError> {
    if !stmt.num_cycles.is_power_of_two() || stmt.num_cycles < 32 {
        return Err(VmError::InvalidStatement(
            "num_cycles must be a power of two >= 32".into(),
        ));
    }
    if !(1..=4).contains(&log_inv_rate) {
        return Err(VmError::PcsError(format!(
            "log_inv_rate {log_inv_rate} must be in 1..=4"
        )));
    }
    let l2 = stmt.num_cycles;
    let r2 = l2.trailing_zeros() as usize;
    let (r1, log1) = select_layout(ROWS_F, 32, l2).map_err(|e| VmError::PcsError(e.to_string()))?;
    let l1 = 1usize << r1;
    let queries = select_queries(policy, grind_bits, log_inv_rate)?;
    let lay = Phase2Layout::try_new(l2, program.instrs.len(), stmt.public_initial_ram.len())
        .ok_or_else(|| {
            VmError::InvalidStatement(format!("cm2 layout overflows for num_cycles={l2}"))
        })?;
    if lay.log2 > MAX_LOG_CM2 {
        return Err(VmError::PcsError(format!(
            "cm2 log {} exceeds MAX_LOG_CM2 ({MAX_LOG_CM2})",
            lay.log2
        )));
    }
    let vcfg2 = verifier_config_narrow_with_rate(lay.log2, log_inv_rate, queries);
    admit(&vcfg2, grind_bits, policy)
        .map_err(|e| VmError::PcsError(format!("cm2 rejected by policy: {e:?}")))?;
    let pcfg2 = prover_config_narrow_with_rate::<T, F>(lay.log2, log_inv_rate, queries);

    let t_total = Timer::now();
    let _p_total = prof::start("TOTAL prove_vm_bitz_webgpu");
    let t_w = Timer::now();
    let p = prof::start("gpu: fill_witness");
    let (f_int, final_pc, final_reg_ts, final_rom_ts, pub_final_ram_ts) =
        fill_witness(program, stmt, l2)?;
    drop(p);
    let fill_witness_ms = t_w.elapsed_ms();
    let ctx = bitz_context(stmt, final_pc, &final_reg_ts, &final_rom_ts, &pub_final_ram_ts);
    let t_r1cs = Timer::now();
    let p = prof::start("gpu: build_r1cs");
    let r1cs = build_rv32im_r1cs(l2, stmt);
    drop(p);
    let build_r1cs_ms = t_r1cs.elapsed_ms();
    let inst_digest = r1cs.instance_digest();
    let b_basis = beta();

    let lig_prover = gpu_pcs.ligerito_prover();
    let f_int_ref = &f_int;
    let ctx_ref = &ctx;
    let r1cs_ref = &r1cs;
    let final_reg_ts_ref = &final_reg_ts;
    let final_rom_ts_ref = &final_rom_ts;
    let pub_final_ram_ts_ref = &pub_final_ram_ts;
    let pcfg2_ref = &pcfg2;
    let lay_ref = &lay;
    let log2 = lay.log2;

    let (
        cm1_proof,
        (
            sub_proofs,
            bitwise_zc,
            if_col_claims,
            gp_proof,
            cm2_proof,
            r1cs_zerocheck_ms,
            bitwise_zerocheck_ms,
            cm2_build_pack_ms,
            cm2_commit_ms,
            cm2_claims_ms,
            cm2_open_ms,
            ring_switch_if_ms,
        ),
        pcs_t,
    ) = gpu_pcs
        .prove_post_commit_hybrid_claims_with_rate_async_cb_timed(
            &f_int,
            ROWS_F,
            l2,
            32,
            &ctx,
            policy,
            grind_bits,
            log_inv_rate,
            |bits, mut lig_fs, root1| async move {
                // 1. Dual-prime BitZ integer R1CS zerocheck over Z (strictly post-commit).
                let t_rzc = Timer::now();
                let p = prof::start("gpu: r1cs zerocheck (2 primes)");
                lig_fs.absorb_bytes(b"bitz-r1cs-instance", &inst_digest);
                let mut pfs = PrimeFs::from_seed(root1);
                pfs.absorb(b"ctx", ctx_ref);
                pfs.absorb(b"instance", &inst_digest);
                let (q1, q2) = r1cs_ref.derive_dual_primes(&root1, ctx_ref, &inst_digest, l1);
                let (sp1, cl1) = r1cs_ref
                    .prove_one_prime(f_int_ref, q1, &mut pfs)
                    .map_err(|e| ligerito_bitz::BitzError::InvalidParams(e.to_string()))?;
                let (sp2, cl2) = r1cs_ref
                    .prove_one_prime(f_int_ref, q2, &mut pfs)
                    .map_err(|e| ligerito_bitz::BitzError::InvalidParams(e.to_string()))?;
                lig_fs.absorb_bytes(b"bitz-r1cs-dual-fs", &pfs.state);
                drop(p);
                let r1cs_zerocheck_ms = t_rzc.elapsed_ms();

                // 2. GF(2) bitwise zerocheck (XOR/AND/OR) directly on cm_1's packed bits.
                let t_bw = Timer::now();
                let p = prof::start("gpu: bitwise zerocheck");
                let (bw_proof, bw_lin) = prove_bitwise_zerocheck(&bits, l1, l2, r2, &mut lig_fs);
                drop(p);
                let bitwise_zerocheck_ms = t_bw.elapsed_ms();

                // 3. Draw Phase-2 offline memory checking challenges (strictly post-cm_1).
                let alpha = chal(&mut lig_fs);
                let beta_c = chal(&mut lig_fs);
                let gamma = chal(&mut lig_fs);

                // 4. Commit cm_2 on the exact same shared WebGPU device.
                let t_cm2_pack = Timer::now();
                let p = prof::start("gpu: build cm2 elems + pack");
                let e = build_cm2_elems(
                    lay_ref,
                    f_int_ref,
                    program,
                    stmt,
                    final_pc,
                    final_reg_ts_ref,
                    final_rom_ts_ref,
                    pub_final_ram_ts_ref,
                    alpha,
                    beta_c,
                    gamma,
                );
                let poly2 = pack_f_vec(&e, lay_ref.log2);
                drop(p);
                let cm2_build_pack_ms = t_cm2_pack.elapsed_ms();
                let mut fs2 = lig_fs.clone();
                fs2.absorb_bytes(b"bitz-vm-cm2-domain", ctx_ref);

                let p_cm2 = prof::start("gpu: cm2 commit+claims+open");
                let t_cm2_commit = Timer::now();
                let (cm2_proof, (gp_proof, r_if_lane, batch_if, if_col_claims, cm2_commit_ms, cm2_claims_ms, t_cm2_open_start)) = lig_prover
                    .prove_grinded_with_post_commit_linear_claims_async(
                        pcfg2_ref,
                        &poly2,
                        fs2,
                        grind_bits,
                        |mut fs2, root2| async move {
                            let cm2_commit_ms = t_cm2_commit.elapsed_ms();
                            let t_cm2_claims = Timer::now();
                            fs2.absorb_bytes(b"bitz-vm-cm2-root", &root2);
                            let chi = chal(&mut fs2);
                            let (fac_cl, _) = build_factor_consistency_claim(
                                lay_ref,
                                Some(&e),
                                program,
                                stmt,
                                final_pc,
                                final_reg_ts_ref,
                                final_rom_ts_ref,
                                pub_final_ram_ts_ref,
                                alpha,
                                beta_c,
                                gamma,
                                chi,
                                &b_basis,
                            );
                            let eq_prod_cl = LinearClaim::elem4_sparse(
                                vec![
                                    (lay_ref.ws_p_off + lay_ref.m - 1, F::one()),
                                    (lay_ref.rs_p_off + lay_ref.m - 1, F::one()),
                                ],
                                b_basis,
                                F::zero(),
                            );

                            let (gp_proof, [gp_cl]) = prove_gp_steps(lay_ref, &e, &mut fs2);

                            let batch_if = chal(&mut fs2);
                            let mut b_pows = [F::one(); NUM_IF];
                            for i in 1..NUM_IF {
                                b_pows[i] = b_pows[i - 1].mul(&batch_if);
                            }
                            let mut if_col_claims = vec![F::zero(); l2];
                            for (s, &bp) in b_pows.iter().enumerate() {
                                let src = &e[lay_ref.if_off + s * l2..][..l2];
                                for (acc, &val_f) in if_col_claims.iter_mut().zip(src.iter()) {
                                    *acc = acc.add(&bp.mul(&val_f));
                                }
                            }
                            absorb_f(&mut fs2, b"bitz-vm-if-cc", &if_col_claims);
                            let r_if_lane: Vec<F> = (0..r2).map(|_| chal(&mut fs2)).collect();
                            let eq_if = eq_table(&r_if_lane);
                            let if_val = (0..l2).fold(F::zero(), |acc, t| {
                                acc.add(&eq_if[t].mul(&if_col_claims[t]))
                            });
                            let if_cm2_cl = LinearClaim::elem4_outer(
                                lay_ref.if_off,
                                b_pows.to_vec(),
                                eq_if,
                                b_basis,
                                if_val,
                            );

                            let cm2_claims_ms = t_cm2_claims.elapsed_ms();
                            let t_cm2_open_start = Timer::now();
                            Ok((
                                fs2,
                                vec![fac_cl, eq_prod_cl, gp_cl, if_cm2_cl],
                                (gp_proof, r_if_lane, batch_if, if_col_claims, cm2_commit_ms, cm2_claims_ms, t_cm2_open_start),
                            ))
                        },
                    )
                    .await
                    .map_err(|err| ligerito_bitz::BitzError::PcsError(format!("{err}")))?;
                let cm2_open_ms = t_cm2_open_start.elapsed_ms();
                drop(p_cm2);

                let t_rs = Timer::now();
                let p_rs = prof::start("gpu: ring-switch if claims");
                let root2 = cm2_proof
                    .proof
                    .initial_ligero_cm
                    .root
                    .root
                    .unwrap_or([0u8; 32]);
                lig_fs.absorb_bytes(b"bitz-vm-cm2-root-bind", &root2);
                absorb_f(&mut lig_fs, b"bitz-vm-if-cc-bind", &if_col_claims);
                let _ = r_if_lane;
                let if_rs_alpha = chal(&mut lig_fs);
                let if_rs_gamma = chal(&mut lig_fs);

                let mut z_if = vec![F::zero(); l1];
                let mut bp = F::one();
                for s in 0..NUM_IF {
                    let row_base = if_col(s) * 32;
                    for b in 0..32 {
                        z_if[row_base + b] = z_if[row_base + b].add(&bp.mul(&fe(1u128 << b)));
                    }
                    bp = bp.mul(&batch_if);
                }
                let if_cm1_cl =
                    ring_switch_claim(&z_if, &if_col_claims, l1, l2, if_rs_alpha, if_rs_gamma);

                drop(p_rs);
                let ring_switch_if_ms = t_rs.elapsed_ms();
                let if_cc_u128: Vec<u128> = if_col_claims.into_iter().map(val).collect();
                Ok((
                    lig_fs,
                    vec![cl1, cl2],
                    vec![bw_lin, if_cm1_cl],
                    (
                        [sp1, sp2],
                        bw_proof,
                        if_cc_u128,
                        gp_proof,
                        cm2_proof,
                        r1cs_zerocheck_ms,
                        bitwise_zerocheck_ms,
                        cm2_build_pack_ms,
                        cm2_commit_ms,
                        cm2_claims_ms,
                        cm2_open_ms,
                        ring_switch_if_ms,
                    ),
                ))
            },
        )
        .await
        .map_err(|e| VmError::PcsError(format!("{e}")))?;

    let timings = BitzVmTimings {
        fill_witness_ms,
        build_r1cs_ms,
        cm1_bitify_pack_ms: pcs_t.bitify_pack_ms,
        cm1_commit_ms: pcs_t.commit_ms,
        r1cs_zerocheck_ms,
        bitwise_zerocheck_ms,
        cm2_build_pack_ms,
        cm2_commit_ms,
        cm2_claims_ms,
        cm2_open_ms,
        ring_switch_if_ms,
        cm1_gkr_ms: pcs_t.gkr_and_ring_switch_ms,
        cm1_open_ms: pcs_t.ligerito_open_ms,
        total_ms: t_total.elapsed_ms(),
    };

    Ok((
        BitzVmProof {
            num_cycles: l2,
            log1,
            log2,
            log_inv_rate: log_inv_rate as u8,
            queries: queries as u32,
            grind_bits,
            final_pc,
            final_reg_ts,
            final_rom_ts,
            pub_final_ram_ts,
            sub_proofs,
            bitwise_zc,
            if_col_claims,
            cm1_proof,
            gp_proof,
            cm2_proof,
        },
        timings,
    ))
}

/// Typed error returned by [`ValidatedProofShape::parse`] and [`verify_vm_bitz`].
///
/// Every untrusted proof or statement rejection maps to a specific variant; the verifier
/// never uses `Ok(false)` for malformed input and never panics on untrusted bounds.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VerifyError {
    #[error("invalid statement: {0}")]
    InvalidStatement(String),
    #[error("private advice is not supported by BitZ verifier (advice_words={advice_words})")]
    PrivateAdviceUnsupported { advice_words: usize },
    #[error("num_cycles mismatch: statement={statement}, proof={proof}")]
    CycleCountMismatch { statement: usize, proof: usize },
    #[error("invalid num_cycles {num_cycles}: must be a power of two >= {min}")]
    InvalidCycleCount { num_cycles: usize, min: usize },
    #[error("queries {queries} out of allowed range 1..={max}")]
    QueriesOutOfRange { queries: u32, max: u32 },
    #[error("grind_bits {grind_bits} exceeds MAX_GRIND_BITS ({max})")]
    GrindBitsOutOfRange { grind_bits: u32, max: u32 },
    #[error("grind_bits mismatch: proof={expected}, cm1={cm1}, cm2={cm2}")]
    GrindBitsMismatch { expected: u32, cm1: u32, cm2: u32 },
    #[error("duplicate dual-prime modulus q={q}")]
    DuplicateR1csPrime { q: u64 },
    #[error("if_col_claims length mismatch: expected {expected}, got {got}")]
    InterfaceClaimsLenMismatch { expected: usize, got: usize },
    #[error("final_reg_ts length mismatch: expected {expected}, got {got}")]
    FinalRegTsLenMismatch { expected: usize, got: usize },
    #[error("final_rom_ts length mismatch: expected {expected}, got {got}")]
    FinalRomTsLenMismatch { expected: usize, got: usize },
    #[error("pub_final_ram_ts length mismatch: expected {expected}, got {got}")]
    FinalRamTsLenMismatch { expected: usize, got: usize },
    #[error("final_reg_ts[{index}]={value} out of range (must be < {bound})")]
    FinalRegTsOutOfRange { index: usize, value: u32, bound: u32 },
    #[error("final_rom_ts[{index}]={value} out of range (must be < {bound})")]
    FinalRomTsOutOfRange { index: usize, value: u32, bound: u32 },
    #[error("pub_final_ram_ts[{index}]={value} out of range (must be < {bound})")]
    FinalRamTsOutOfRange { index: usize, value: u32, bound: u32 },
    #[error("invalid code rate log_inv_rate={log_inv_rate}: must be in 1..=4")]
    InvalidCodeRate { log_inv_rate: u8 },
    #[error("layout selection failed for num_cycles={num_cycles}")]
    LayoutSelectionFailed { num_cycles: usize },
    #[error("cm2 layout overflows for num_cycles={num_cycles}")]
    Cm2LayoutOverflow { num_cycles: usize },
    #[error("cm2 log {log2} exceeds MAX_LOG_CM2 ({max})")]
    Cm2LogTooLarge { log2: u32, max: u32 },
    #[error("log1 mismatch: expected {expected}, got {got}")]
    Log1Mismatch { expected: u32, got: u32 },
    #[error("log2 mismatch: expected {expected}, got {got}")]
    Log2Mismatch { expected: u32, got: u32 },
    #[error("bitwise zerocheck rounds length mismatch: expected {expected}, got {got}")]
    BitwiseRoundsLenMismatch { expected: usize, got: usize },
    #[error("bitwise zerocheck col_claims length mismatch: expected {expected}, got {got}")]
    BitwiseColClaimsLenMismatch { expected: usize, got: usize },
    #[error("grand-product rounds length mismatch: expected {expected}, got {got}")]
    GrandProductRoundsLenMismatch { expected: usize, got: usize },
    #[error("cm2 configuration rejected by admission policy")]
    PolicyRejected,
    #[error("PCS verification failed")]
    PcsVerificationFailed,
    #[error("proof rejected by verifier checks")]
    ProofRejected,
}

/// Proof shape validated in the verifier prologue before any R1CS construction,
/// transcript hashing, or PCS verification.
///
/// Private fields enforce parse-don't-validate: downstream verifier functions can only
/// receive a `ValidatedProofShape` produced by [`ValidatedProofShape::parse`].
pub struct ValidatedProofShape {
    l1: usize,
    l2: usize,
    r2: usize,
    log_inv_rate: usize,
    lay: Phase2Layout,
    vcfg2: ligerito::VerifierConfig,
}

impl ValidatedProofShape {
    /// Validate all statement, length, timestamp, code-rate, query, layout, and admission
    /// bounds in O(|ROM| + |public_RAM|) without constructing the R1CS or touching PCS data.
    pub fn parse(
        program: &Program,
        stmt: &Statement,
        proof: &BitzVmProof,
        policy: AdmissionPolicy,
    ) -> Result<Self, VerifyError> {
        stmt.validate(program)
            .map_err(|e| VerifyError::InvalidStatement(e.to_string()))?;
        if stmt.advice_words != 0 {
            return Err(VerifyError::PrivateAdviceUnsupported {
                advice_words: stmt.advice_words,
            });
        }
        let l2 = stmt.num_cycles;
        if proof.num_cycles != l2 {
            return Err(VerifyError::CycleCountMismatch {
                statement: l2,
                proof: proof.num_cycles,
            });
        }
        if l2 < MIN_L2 || !l2.is_power_of_two() {
            return Err(VerifyError::InvalidCycleCount {
                num_cycles: l2,
                min: MIN_L2,
            });
        }
        if proof.queries == 0 || proof.queries > MAX_QUERIES {
            return Err(VerifyError::QueriesOutOfRange {
                queries: proof.queries,
                max: MAX_QUERIES,
            });
        }
        if proof.grind_bits > MAX_GRIND_BITS {
            return Err(VerifyError::GrindBitsOutOfRange {
                grind_bits: proof.grind_bits,
                max: MAX_GRIND_BITS,
            });
        }
        if proof.cm1_proof.grind_bits != proof.grind_bits
            || proof.cm2_proof.grind_bits != proof.grind_bits
        {
            return Err(VerifyError::GrindBitsMismatch {
                expected: proof.grind_bits,
                cm1: proof.cm1_proof.grind_bits,
                cm2: proof.cm2_proof.grind_bits,
            });
        }
        if proof.sub_proofs[0].q == proof.sub_proofs[1].q {
            return Err(VerifyError::DuplicateR1csPrime {
                q: proof.sub_proofs[0].q,
            });
        }
        if proof.if_col_claims.len() != l2 {
            return Err(VerifyError::InterfaceClaimsLenMismatch {
                expected: l2,
                got: proof.if_col_claims.len(),
            });
        }
        if proof.final_reg_ts.len() != 32 {
            return Err(VerifyError::FinalRegTsLenMismatch {
                expected: 32,
                got: proof.final_reg_ts.len(),
            });
        }
        if proof.final_rom_ts.len() != program.instrs.len() {
            return Err(VerifyError::FinalRomTsLenMismatch {
                expected: program.instrs.len(),
                got: proof.final_rom_ts.len(),
            });
        }
        if proof.pub_final_ram_ts.len() != stmt.expected_public_final_ram.len() {
            return Err(VerifyError::FinalRamTsLenMismatch {
                expected: stmt.expected_public_final_ram.len(),
                got: proof.pub_final_ram_ts.len(),
            });
        }
        let reg_ts_bound = l2
            .checked_mul(3)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(VerifyError::Cm2LayoutOverflow { num_cycles: l2 })?;
        let ram_rom_bound = l2
            .checked_add(1)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or(VerifyError::Cm2LayoutOverflow { num_cycles: l2 })?;
        if let Some((index, &value)) = proof
            .final_reg_ts
            .iter()
            .enumerate()
            .find(|(_, &ts)| ts >= reg_ts_bound)
        {
            return Err(VerifyError::FinalRegTsOutOfRange {
                index,
                value,
                bound: reg_ts_bound,
            });
        }
        if let Some((index, &value)) = proof
            .final_rom_ts
            .iter()
            .enumerate()
            .find(|(_, &ts)| ts >= ram_rom_bound)
        {
            return Err(VerifyError::FinalRomTsOutOfRange {
                index,
                value,
                bound: ram_rom_bound,
            });
        }
        if let Some((index, &value)) = proof
            .pub_final_ram_ts
            .iter()
            .enumerate()
            .find(|(_, &ts)| ts >= ram_rom_bound)
        {
            return Err(VerifyError::FinalRamTsOutOfRange {
                index,
                value,
                bound: ram_rom_bound,
            });
        }

        let log_inv_rate = proof.log_inv_rate as usize;
        if !(1..=4).contains(&log_inv_rate) {
            return Err(VerifyError::InvalidCodeRate {
                log_inv_rate: proof.log_inv_rate,
            });
        }
        let r2 = l2.trailing_zeros() as usize;
        let (r1, log1) = select_layout(ROWS_F, 32, l2)
            .map_err(|_| VerifyError::LayoutSelectionFailed { num_cycles: l2 })?;
        let l1 = 1usize << r1;
        let lay = Phase2Layout::try_new(l2, program.instrs.len(), stmt.public_initial_ram.len())
            .ok_or(VerifyError::Cm2LayoutOverflow { num_cycles: l2 })?;
        if lay.log2 > MAX_LOG_CM2 {
            return Err(VerifyError::Cm2LogTooLarge {
                log2: lay.log2,
                max: MAX_LOG_CM2,
            });
        }
        if proof.log1 != log1 {
            return Err(VerifyError::Log1Mismatch {
                expected: log1,
                got: proof.log1,
            });
        }
        if proof.log2 != lay.log2 {
            return Err(VerifyError::Log2Mismatch {
                expected: lay.log2,
                got: proof.log2,
            });
        }
        let expected_bw_rounds = 5 + r2;
        if proof.bitwise_zc.rounds.len() != expected_bw_rounds {
            return Err(VerifyError::BitwiseRoundsLenMismatch {
                expected: expected_bw_rounds,
                got: proof.bitwise_zc.rounds.len(),
            });
        }
        if proof.bitwise_zc.col_claims.len() != l2 {
            return Err(VerifyError::BitwiseColClaimsLenMismatch {
                expected: l2,
                got: proof.bitwise_zc.col_claims.len(),
            });
        }
        let expected_gp_rounds = (2 * lay.m).trailing_zeros() as usize;
        if proof.gp_proof.rounds.len() != expected_gp_rounds {
            return Err(VerifyError::GrandProductRoundsLenMismatch {
                expected: expected_gp_rounds,
                got: proof.gp_proof.rounds.len(),
            });
        }
        let vcfg2 =
            verifier_config_narrow_with_rate(lay.log2, log_inv_rate, proof.queries as usize);
        admit(&vcfg2, proof.grind_bits, policy).map_err(|_| VerifyError::PolicyRejected)?;

        Ok(Self {
            l1,
            l2,
            r2,
            log_inv_rate,
            lay,
            vcfg2,
        })
    }
}

/// Verify a [`BitzVmProof`] against `(program, stmt)` under `policy`.
///
/// Runs [`ValidatedProofShape::parse`] before any R1CS construction, transcript hashing,
/// or PCS verification. Returns `Ok(())` iff the proof is valid, or a specific [`VerifyError`].
pub fn verify_vm_bitz(
    program: &Program,
    stmt: &Statement,
    proof: &BitzVmProof,
    policy: AdmissionPolicy,
) -> Result<(), VerifyError> {
    let shape = ValidatedProofShape::parse(program, stmt, proof, policy)?;
    verify_vm_bitz_with_shape(&shape, program, stmt, proof, policy)
}

fn verify_vm_bitz_with_shape(
    shape: &ValidatedProofShape,
    program: &Program,
    stmt: &Statement,
    proof: &BitzVmProof,
    policy: AdmissionPolicy,
) -> Result<(), VerifyError> {
    let ctx = bitz_context(
        stmt,
        proof.final_pc,
        &proof.final_reg_ts,
        &proof.final_rom_ts,
        &proof.pub_final_ram_ts,
    );
    let r1cs = build_rv32im_r1cs(shape.l2, stmt);
    let inst_digest = r1cs.instance_digest();
    let b_basis = beta();

    let ok = BitzPcs::verify_post_commit_hybrid_claims_with_rate(
        &proof.cm1_proof,
        ROWS_F,
        shape.l2,
        32,
        shape.log_inv_rate,
        &ctx,
        policy,
        |lig_fs, root1| {
            // 1. Dual-prime BitZ integer R1CS zerocheck over Z.
            lig_fs.absorb_bytes(b"bitz-r1cs-instance", &inst_digest);
            let mut pfs = PrimeFs::from_seed(*root1);
            pfs.absorb(b"ctx", &ctx);
            pfs.absorb(b"instance", &inst_digest);
            let (q1, q2) = r1cs.derive_dual_primes(root1, &ctx, &inst_digest, shape.l1);
            let cl1 = r1cs.verify_one_prime(&proof.sub_proofs[0], q1, &mut pfs)?;
            let cl2 = r1cs.verify_one_prime(&proof.sub_proofs[1], q2, &mut pfs)?;
            lig_fs.absorb_bytes(b"bitz-r1cs-dual-fs", &pfs.state);

            // 2. GF(2) bitwise zerocheck.
            let bw_lin =
                verify_bitwise_zerocheck(&proof.bitwise_zc, shape.l1, shape.l2, shape.r2, lig_fs)?;

            // 3. Phase-2 challenges.
            let alpha = chal(lig_fs);
            let beta_c = chal(lig_fs);
            let gamma = chal(lig_fs);

            // 4. Verify cm_2.
            let mut fs2 = lig_fs.clone();
            fs2.absorb_bytes(b"bitz-vm-cm2-domain", &ctx);
            let mut captured_batch_if = F::zero();
            let mut captured_root2 = [0u8; 32];
            let if_col_claims: Vec<F> =
                proof.if_col_claims.iter().map(|&x| fe(x)).collect();
            let cm2_ok = verify_grinded_with_post_commit_linear_claims(
                &shape.vcfg2,
                &proof.cm2_proof,
                fs2,
                policy,
                |fs2, root2| {
                    captured_root2 = *root2;
                    fs2.absorb_bytes(b"bitz-vm-cm2-root", root2);
                    let chi = chal(fs2);
                    let (fac_cl, _) = build_factor_consistency_claim(
                        &shape.lay,
                        None,
                        program,
                        stmt,
                        proof.final_pc,
                        &proof.final_reg_ts,
                        &proof.final_rom_ts,
                        &proof.pub_final_ram_ts,
                        alpha,
                        beta_c,
                        gamma,
                        chi,
                        &b_basis,
                    );
                    let eq_prod_cl = LinearClaim::elem4_sparse(
                        vec![
                            (shape.lay.ws_p_off + shape.lay.m - 1, F::one()),
                            (shape.lay.rs_p_off + shape.lay.m - 1, F::one()),
                        ],
                        b_basis,
                        F::zero(),
                    );
                    let gp_cl = verify_gp_steps(&shape.lay, &proof.gp_proof, fs2)?;

                    let batch_if = chal(fs2);
                    captured_batch_if = batch_if;
                    let mut b_pows = [F::one(); NUM_IF];
                    for i in 1..NUM_IF {
                        b_pows[i] = b_pows[i - 1].mul(&batch_if);
                    }
                    absorb_f(fs2, b"bitz-vm-if-cc", &if_col_claims);
                    let r_if_lane: Vec<F> = (0..shape.r2).map(|_| chal(fs2)).collect();
                    let eq_if = eq_table(&r_if_lane);
                    let if_val = (0..shape.l2)
                        .fold(F::zero(), |acc, t| acc.add(&eq_if[t].mul(&if_col_claims[t])));
                    let if_cm2_cl = LinearClaim::elem4_outer(
                        shape.lay.if_off,
                        b_pows.to_vec(),
                        eq_if,
                        b_basis,
                        if_val,
                    );
                    Some(vec![fac_cl, eq_prod_cl, gp_cl, if_cm2_cl])
                },
            );
            if !matches!(cm2_ok, Ok(true)) {
                return None;
            }

            lig_fs.absorb_bytes(b"bitz-vm-cm2-root-bind", &captured_root2);
            absorb_f(lig_fs, b"bitz-vm-if-cc-bind", &if_col_claims);
            let if_rs_alpha = chal(lig_fs);
            let if_rs_gamma = chal(lig_fs);

            let mut z_if = vec![F::zero(); shape.l1];
            let mut bp = F::one();
            for s in 0..NUM_IF {
                let row_base = if_col(s) * 32;
                for b in 0..32 {
                    z_if[row_base + b] = z_if[row_base + b].add(&bp.mul(&fe(1u128 << b)));
                }
                bp = bp.mul(&captured_batch_if);
            }
            let if_cm1_cl = ring_switch_claim(
                &z_if,
                &if_col_claims,
                shape.l1,
                shape.l2,
                if_rs_alpha,
                if_rs_gamma,
            );

            Some((vec![cl1, cl2], vec![bw_lin, if_cm1_cl]))
        },
    )
    .map_err(|_| VerifyError::PcsVerificationFailed)?;

    if ok {
        Ok(())
    } else {
        Err(VerifyError::ProofRejected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{simulate, Instr};
    use ligerito_bitz::DEFAULT_GRIND_BITS;
    use std::time::Instant;

    #[test]
    fn bitz_vm_proves_all_rv32im_ops_and_edge_cases() {
        let prog = Program::new(vec![
            Instr::Lui { rd: 1, imm: 0x1000 },
            Instr::Addi { rd: 2, rs1: 0, imm: 42 },
            Instr::Addi { rd: 3, rs1: 0, imm: -5 },
            Instr::Add { rd: 4, rs1: 2, rs2: 3 },       // 37
            Instr::Sub { rd: 5, rs1: 2, rs2: 3 },       // 47
            Instr::Xor { rd: 6, rs1: 2, rs2: 5 },
            Instr::Or { rd: 7, rs1: 2, rs2: 5 },
            Instr::And { rd: 8, rs1: 2, rs2: 5 },
            Instr::Slli { rd: 9, rs1: 2, shamt: 3 },    // 336
            Instr::Srli { rd: 10, rs1: 9, shamt: 2 },   // 84
            Instr::Srai { rd: 11, rs1: 3, shamt: 1 },   // -3
            Instr::Addi { rd: 12, rs1: 0, imm: 2 },
            Instr::Sll { rd: 13, rs1: 2, rs2: 12 },     // 168
            Instr::Srl { rd: 14, rs1: 13, rs2: 12 },    // 42
            Instr::Sra { rd: 15, rs1: 3, rs2: 12 },     // -2
            Instr::Slt { rd: 16, rs1: 3, rs2: 2 },      // 1
            Instr::Sltu { rd: 17, rs1: 3, rs2: 2 },     // 0
            Instr::Slti { rd: 18, rs1: 3, imm: 0 },     // 1
            Instr::Sltiu { rd: 19, rs1: 2, imm: 100 },  // 1
            Instr::Xori { rd: 20, rs1: 2, imm: 0xff },
            Instr::Ori { rd: 21, rs1: 2, imm: 0x100 },
            Instr::Andi { rd: 22, rs1: 2, imm: 0x0f },
            // Sub-word RAM
            Instr::Sw { rs1: 1, rs2: 4, offset: 0 },
            Instr::Sb { rs1: 1, rs2: 3, offset: 5 },
            Instr::Sh { rs1: 1, rs2: 2, offset: 6 },
            Instr::Lb { rd: 23, rs1: 1, offset: 5 },    // -5
            Instr::Lbu { rd: 24, rs1: 1, offset: 5 },   // 251
            Instr::Lh { rd: 25, rs1: 1, offset: 6 },    // 42
            Instr::Lhu { rd: 26, rs1: 1, offset: 6 },   // 42
            Instr::Lw { rd: 27, rs1: 1, offset: 4 },
            // All 8 RV32M ops + edge cases
            Instr::Mul { rd: 28, rs1: 2, rs2: 3 },      // -210
            Instr::Mulh { rd: 29, rs1: 2, rs2: 3 },     // -1
            Instr::Mulhsu { rd: 30, rs1: 3, rs2: 2 },   // -1
            Instr::Mulhu { rd: 31, rs1: 3, rs2: 2 },    // 41
            Instr::Div { rd: 4, rs1: 2, rs2: 3 },       // -8
            Instr::Rem { rd: 5, rs1: 2, rs2: 3 },       // 2
            Instr::Divu { rd: 6, rs1: 2, rs2: 0 },      // u32::MAX (div by zero)
            Instr::Remu { rd: 7, rs1: 2, rs2: 0 },      // 42 (rem by zero)
            Instr::Lui { rd: 8, imm: i32::MIN },
            Instr::Addi { rd: 9, rs1: 0, imm: -1 },
            Instr::Div { rd: 10, rs1: 8, rs2: 9 },      // i32::MIN (overflow)
            Instr::Rem { rd: 11, rs1: 8, rs2: 9 },      // 0 (overflow)
            Instr::Mul { rd: 12, rs1: 0, rs2: 3 },      // 0 * -5 = 0
            // Branches & jumps
            Instr::Beq { rs1: 23, rs2: 3, offset: 8 },
            Instr::Addi { rd: 13, rs1: 0, imm: 99 },    // skipped
            Instr::Blt { rs1: 3, rs2: 2, offset: 8 },
            Instr::Addi { rd: 13, rs1: 0, imm: 99 },    // skipped
            Instr::Jal { rd: 14, offset: 8 },
            Instr::Halt,
            Instr::Addi { rd: 15, rs1: 0, imm: 0xc1 },  // 0xc0 target
            Instr::Jalr { rd: 16, rs1: 15, offset: 0 }, // -> 0xc0 Halt
        ])
        .unwrap();

        let pub_ram = vec![(0x1000, 0), (0x1004, 0x1122_3344)];
        let (stmt, _) =
            simulate(&prog, 64, [0u32; 32], pub_ram, 0x2000, &[], u32::MAX).expect("simulate");
        assert_eq!(stmt.expected_final_regs[28], (-210i32) as u32);
        assert_eq!(stmt.expected_final_regs[29], u32::MAX);
        assert_eq!(stmt.expected_final_regs[30], u32::MAX);
        assert_eq!(stmt.expected_final_regs[31], 41);
        assert_eq!(stmt.expected_final_regs[4], (-8i32) as u32);
        assert_eq!(stmt.expected_final_regs[5], 2);
        assert_eq!(stmt.expected_final_regs[6], u32::MAX);
        assert_eq!(stmt.expected_final_regs[7], 42);
        assert_eq!(stmt.expected_final_regs[10], i32::MIN as u32);
        assert_eq!(stmt.expected_final_regs[11], 0);
        assert_eq!(stmt.expected_final_regs[12], 0);
        assert_eq!(stmt.expected_final_regs[13], 168); // untouched by skipped branches

        let t0 = Instant::now();
        let proof = prove_vm_bitz(&prog, &stmt, AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .expect("prove_vm_bitz");
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        verify_vm_bitz(&prog, &stmt, &proof, AdmissionPolicy::Release128)
            .expect("verify_vm_bitz");
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[bitz-vm-rv32im-64 Release128] log=({},{}) prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok=true",
            proof.log1,
            proof.log2,
            proof.approx_byte_size() as f64 / 1024.0
        );

        // Forgery: tampered final register MUST be rejected.
        let mut bad_stmt = stmt.clone();
        bad_stmt.expected_final_regs[28] = bad_stmt.expected_final_regs[28].wrapping_add(1);
        assert!(verify_vm_bitz(&prog, &bad_stmt, &proof, AdmissionPolicy::Release128).is_err());

        // Forgery: tampered gas_used MUST be rejected.
        let mut bad_gas = stmt.clone();
        bad_gas.expected_gas_used -= 1;
        assert!(verify_vm_bitz(&prog, &bad_gas, &proof, AdmissionPolicy::Release128).is_err());

        // Forgery: tampered ROM timestamp out of range MUST be rejected.
        let mut bad_ts = proof.clone();
        bad_ts.final_rom_ts[0] = 65;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad_ts, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRomTsOutOfRange {
                index: 0,
                value: 65,
                bound: 65,
            })
        );
    }

    #[test]
    fn bitz_vm_proves_out_of_gas_release128() {
        let prog = Program::new(vec![
            Instr::Addi { rd: 1, rs1: 0, imm: 7 },
            Instr::Addi { rd: 2, rs1: 0, imm: 6 },
            Instr::Mul { rd: 3, rs1: 1, rs2: 2 }, // 3g
            Instr::Halt,
        ])
        .unwrap();
        let (stmt, _) = simulate(&prog, 32, [0u32; 32], vec![], 0x2000, &[], 4).unwrap();
        assert!(stmt.expected_out_of_gas);
        assert_eq!(stmt.expected_gas_used, 2);
        assert_eq!(stmt.expected_final_regs[3], 0);
        let proof = prove_vm_bitz(&prog, &stmt, AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .expect("oog bitz prove");
        verify_vm_bitz(&prog, &stmt, &proof, AdmissionPolicy::Release128).expect("oog verify");
    }

    #[test]
    fn bitz_vm_proves_rate_half_and_quarter_release128() {
        let prog = Program::new(vec![
            Instr::Addi { rd: 1, rs1: 0, imm: 13 },
            Instr::Addi { rd: 2, rs1: 0, imm: 29 },
            Instr::Mul { rd: 3, rs1: 1, rs2: 2 },
            Instr::Xor { rd: 4, rs1: 3, rs2: 1 },
            Instr::Halt,
        ])
        .unwrap();
        let (stmt, _) = simulate(&prog, 32, [0u32; 32], vec![], 0x2000, &[], u32::MAX).unwrap();
        assert_eq!(stmt.expected_final_regs[3], 377);
        for rate in [1usize, 2usize] {
            let proof = prove_vm_bitz_with_rate(
                &prog,
                &stmt,
                AdmissionPolicy::Release128,
                DEFAULT_GRIND_BITS,
                rate,
            )
            .expect("rate prove");
            assert_eq!(proof.log_inv_rate, rate as u8);
            verify_vm_bitz(&prog, &stmt, &proof, AdmissionPolicy::Release128)
                .expect("rate verify");
            let mut bad = proof.clone();
            bad.log_inv_rate = (rate + 1) as u8;
            assert!(verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128).is_err());
        }
    }

    fn small_bitz_fixture() -> (Program, Statement, BitzVmProof) {
        let prog = Program::new(vec![
            Instr::Addi {
                rd: 1,
                rs1: 0,
                imm: 5,
            },
            Instr::Halt,
        ])
        .unwrap();
        let (stmt, _) = simulate(&prog, 32, [0u32; 32], vec![], 0x2000, &[], u32::MAX).unwrap();
        let proof = prove_vm_bitz(&prog, &stmt, AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .expect("fixture prove");
        (prog, stmt, proof)
    }

    #[test]
    fn max_queries_covers_all_release128_rates_and_grind_bits() {
        let mut worst = 0usize;
        for rate in 1..=4usize {
            for grind_bits in 0..=MAX_GRIND_BITS {
                let q = select_queries(AdmissionPolicy::Release128, grind_bits, rate)
                    .expect("select_queries");
                if q > worst {
                    worst = q;
                }
            }
        }
        assert!(
            worst <= MAX_QUERIES as usize,
            "worst legitimate Release128 query count {worst} exceeds MAX_QUERIES ({MAX_QUERIES})"
        );
    }

    #[test]
    fn statement_validate_rejects_oversized_cycles_and_public_ram() {
        let prog = Program::new(vec![Instr::Halt]).unwrap();
        let (base_stmt, _) =
            simulate(&prog, 32, [0u32; 32], vec![], 0x2000, &[], u32::MAX).unwrap();

        // 2^29 cycles exceeds MAX_LOG_CM2.
        let mut too_many_cycles = base_stmt.clone();
        too_many_cycles.num_cycles = 1usize << 29;
        let err = too_many_cycles.validate(&prog).unwrap_err();
        assert!(
            matches!(err, VmError::InvalidStatement(ref m) if m.contains("MAX_LOG_CM2")),
            "unexpected error for 2^29 cycles: {err:?}"
        );

        // 10^7 public RAM words exceeds MAX_PUBLIC_RAM_WORDS.
        let mut too_many_ram = base_stmt.clone();
        too_many_ram.public_initial_ram = vec![(0x1000, 0); 10_000_000];
        let err = too_many_ram.validate(&prog).unwrap_err();
        assert!(
            matches!(err, VmError::InvalidStatement(ref m) if m.contains("MAX_PUBLIC_RAM_WORDS")),
            "unexpected error for 10^7 public RAM words: {err:?}"
        );
    }

    #[test]
    fn verifier_rejects_hostile_queries_u32_max_under_1ms() {
        let (prog, stmt, mut proof) = small_bitz_fixture();
        proof.queries = u32::MAX;
        let t0 = Instant::now();
        let err = verify_vm_bitz(&prog, &stmt, &proof, AdmissionPolicy::Release128).unwrap_err();
        let elapsed = t0.elapsed();
        assert_eq!(
            err,
            VerifyError::QueriesOutOfRange {
                queries: u32::MAX,
                max: MAX_QUERIES,
            }
        );
        assert!(
            elapsed.as_millis() < 1 || elapsed.as_secs_f64() < 0.005,
            "hostile queries=u32::MAX took {elapsed:?} (expected < 1 ms)"
        );
    }

    #[test]
    fn verifier_shape_checks_all_error_variants() {
        let (prog, stmt, proof) = small_bitz_fixture();

        // Happy-path regression test.
        verify_vm_bitz(&prog, &stmt, &proof, AdmissionPolicy::Release128)
            .expect("honest fixture proof must verify");

        // InvalidStatement
        let mut bad_stmt = stmt.clone();
        bad_stmt.num_cycles = 1usize << 29;
        assert!(matches!(
            verify_vm_bitz(&prog, &bad_stmt, &proof, AdmissionPolicy::Release128),
            Err(VerifyError::InvalidStatement(_))
        ));

        // PrivateAdviceUnsupported
        let mut adv_stmt = stmt.clone();
        adv_stmt.advice_words = 1;
        assert_eq!(
            verify_vm_bitz(&prog, &adv_stmt, &proof, AdmissionPolicy::Release128),
            Err(VerifyError::PrivateAdviceUnsupported { advice_words: 1 })
        );

        // CycleCountMismatch
        let mut bad = proof.clone();
        bad.num_cycles = 64;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::CycleCountMismatch {
                statement: 32,
                proof: 64,
            })
        );

        // InvalidCycleCount
        let (small_stmt, _) =
            simulate(&prog, 16, [0u32; 32], vec![], 0x2000, &[], u32::MAX).unwrap();
        let mut small_proof = proof.clone();
        small_proof.num_cycles = 16;
        assert_eq!(
            verify_vm_bitz(&prog, &small_stmt, &small_proof, AdmissionPolicy::Release128),
            Err(VerifyError::InvalidCycleCount {
                num_cycles: 16,
                min: MIN_L2,
            })
        );

        // QueriesOutOfRange (0)
        let mut bad = proof.clone();
        bad.queries = 0;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::QueriesOutOfRange {
                queries: 0,
                max: MAX_QUERIES,
            })
        );

        // GrindBitsOutOfRange
        let mut bad = proof.clone();
        bad.grind_bits = MAX_GRIND_BITS + 1;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::GrindBitsOutOfRange {
                grind_bits: MAX_GRIND_BITS + 1,
                max: MAX_GRIND_BITS,
            })
        );

        // GrindBitsMismatch
        let mut bad = proof.clone();
        bad.cm1_proof.grind_bits = proof.grind_bits + 1;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::GrindBitsMismatch {
                expected: proof.grind_bits,
                cm1: proof.grind_bits + 1,
                cm2: proof.grind_bits,
            })
        );

        // DuplicateR1csPrime
        let mut bad = proof.clone();
        bad.sub_proofs[1].q = bad.sub_proofs[0].q;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::DuplicateR1csPrime {
                q: bad.sub_proofs[0].q,
            })
        );

        // InterfaceClaimsLenMismatch
        let mut bad = proof.clone();
        bad.if_col_claims.pop();
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::InterfaceClaimsLenMismatch {
                expected: 32,
                got: 31,
            })
        );

        // FinalRegTsLenMismatch
        let mut bad = proof.clone();
        bad.final_reg_ts.pop();
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRegTsLenMismatch {
                expected: 32,
                got: 31,
            })
        );

        // FinalRomTsLenMismatch
        let mut bad = proof.clone();
        bad.final_rom_ts.pop();
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRomTsLenMismatch {
                expected: prog.instrs.len(),
                got: prog.instrs.len() - 1,
            })
        );

        // FinalRamTsLenMismatch
        let mut bad = proof.clone();
        bad.pub_final_ram_ts.push(0);
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRamTsLenMismatch {
                expected: 0,
                got: 1,
            })
        );

        // FinalRegTsOutOfRange
        let mut bad = proof.clone();
        bad.final_reg_ts[3] = (3 * 32 + 1) as u32;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRegTsOutOfRange {
                index: 3,
                value: 97,
                bound: 97,
            })
        );

        // FinalRomTsOutOfRange
        let mut bad = proof.clone();
        bad.final_rom_ts[0] = 33;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRomTsOutOfRange {
                index: 0,
                value: 33,
                bound: 33,
            })
        );

        // FinalRamTsOutOfRange (with a program/statement that has 1 public RAM word)
        let ram_prog = Program::new(vec![Instr::Halt]).unwrap();
        let (ram_stmt, _) =
            simulate(&ram_prog, 32, [0u32; 32], vec![(0x1000, 7)], 0x2000, &[], u32::MAX).unwrap();
        let mut ram_proof =
            prove_vm_bitz(&ram_prog, &ram_stmt, AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
                .unwrap();
        ram_proof.pub_final_ram_ts[0] = 33;
        assert_eq!(
            verify_vm_bitz(&ram_prog, &ram_stmt, &ram_proof, AdmissionPolicy::Release128),
            Err(VerifyError::FinalRamTsOutOfRange {
                index: 0,
                value: 33,
                bound: 33,
            })
        );

        // InvalidCodeRate
        let mut bad = proof.clone();
        bad.log_inv_rate = 5;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::InvalidCodeRate { log_inv_rate: 5 })
        );

        // Log1Mismatch
        let mut bad = proof.clone();
        bad.log1 = proof.log1 + 1;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::Log1Mismatch {
                expected: proof.log1,
                got: proof.log1 + 1,
            })
        );

        // Log2Mismatch
        let mut bad = proof.clone();
        bad.log2 = proof.log2 + 1;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::Log2Mismatch {
                expected: proof.log2,
                got: proof.log2 + 1,
            })
        );

        // BitwiseRoundsLenMismatch
        let mut bad = proof.clone();
        let expected_bw = bad.bitwise_zc.rounds.len();
        bad.bitwise_zc.rounds.pop();
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::BitwiseRoundsLenMismatch {
                expected: expected_bw,
                got: expected_bw - 1,
            })
        );

        // BitwiseColClaimsLenMismatch
        let mut bad = proof.clone();
        bad.bitwise_zc.col_claims.pop();
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::BitwiseColClaimsLenMismatch {
                expected: 32,
                got: 31,
            })
        );

        // GrandProductRoundsLenMismatch
        let mut bad = proof.clone();
        let expected_gp = bad.gp_proof.rounds.len();
        bad.gp_proof.rounds.pop();
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::GrandProductRoundsLenMismatch {
                expected: expected_gp,
                got: expected_gp - 1,
            })
        );

        // PolicyRejected (valid shape, too few queries for Release128)
        let mut bad = proof.clone();
        bad.queries = 1;
        assert_eq!(
            verify_vm_bitz(&prog, &stmt, &bad, AdmissionPolicy::Release128),
            Err(VerifyError::PolicyRejected)
        );
    }

    #[test]
    fn mul_x_f_matches_field_mul_2_and_3() {
        let p2 = fe(2);
        let p3 = fe(3);
        let mut x = 0x9e37_79b9_7f4a_7c15_d1b5_4a32_d192_ed03u128;
        let samples = [
            0u128,
            1,
            2,
            3,
            1u128 << 127,
            (1u128 << 127) | 1,
            u128::MAX,
            0x8000_0000_0000_0000_0000_0000_0000_0087,
        ];
        for s in samples {
            let a = fe(s);
            let mx = mul_x_f(a);
            assert_eq!(mx, a.mul(&p2), "mul_x_f failed for {s:#x}");
            assert_eq!(mx.add(&a), a.mul(&p3), "mul_x_f+a failed for {s:#x}");
        }
        for _ in 0..256 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let a = fe(x);
            let mx = mul_x_f(a);
            assert_eq!(mx, a.mul(&p2));
            assert_eq!(mx.add(&a), a.mul(&p3));
        }
    }
}
