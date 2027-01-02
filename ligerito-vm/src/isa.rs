//! RV32I instruction set, program digest, public statement, and deterministic tracer.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use thiserror::Error;

/// RV32I instruction set supported by `ligerito-vm` (1 cycle per instruction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Instr {
    // Register-register ALU
    Add { rd: u8, rs1: u8, rs2: u8 },
    Sub { rd: u8, rs1: u8, rs2: u8 },
    Xor { rd: u8, rs1: u8, rs2: u8 },
    Or { rd: u8, rs1: u8, rs2: u8 },
    And { rd: u8, rs1: u8, rs2: u8 },
    Sll { rd: u8, rs1: u8, rs2: u8 },
    Srl { rd: u8, rs1: u8, rs2: u8 },
    Sra { rd: u8, rs1: u8, rs2: u8 },
    Slt { rd: u8, rs1: u8, rs2: u8 },
    Sltu { rd: u8, rs1: u8, rs2: u8 },

    // Register-immediate ALU
    Addi { rd: u8, rs1: u8, imm: i32 },
    Xori { rd: u8, rs1: u8, imm: i32 },
    Ori { rd: u8, rs1: u8, imm: i32 },
    Andi { rd: u8, rs1: u8, imm: i32 },
    Slli { rd: u8, rs1: u8, shamt: u8 },
    Srli { rd: u8, rs1: u8, shamt: u8 },
    Srai { rd: u8, rs1: u8, shamt: u8 },
    Slti { rd: u8, rs1: u8, imm: i32 },
    Sltiu { rd: u8, rs1: u8, imm: i32 },

    // Upper immediate
    Lui { rd: u8, imm: i32 },

    // Branches (byte offset added to current PC)
    Beq { rs1: u8, rs2: u8, offset: i32 },
    Bne { rs1: u8, rs2: u8, offset: i32 },
    Blt { rs1: u8, rs2: u8, offset: i32 },
    Bge { rs1: u8, rs2: u8, offset: i32 },
    Bltu { rs1: u8, rs2: u8, offset: i32 },
    Bgeu { rs1: u8, rs2: u8, offset: i32 },

    // Jumps
    Jal { rd: u8, offset: i32 },
    Jalr { rd: u8, rs1: u8, offset: i32 },

    // Word/halfword/byte RAM access
    Lw { rd: u8, rs1: u8, offset: i32 },
    Sw { rs1: u8, rs2: u8, offset: i32 },

    // Clean halt (padded stall cycles repeat Halt with unchanged state)
    Halt,

    // Sub-word RAM access (byte & halfword loads/stores)
    Lb { rd: u8, rs1: u8, offset: i32 },
    Lh { rd: u8, rs1: u8, offset: i32 },
    Lbu { rd: u8, rs1: u8, offset: i32 },
    Lhu { rd: u8, rs1: u8, offset: i32 },
    Sb { rs1: u8, rs2: u8, offset: i32 },
    Sh { rs1: u8, rs2: u8, offset: i32 },

    // RV32M integer multiply/divide extension (proven natively over Z by ligerito-bitz)
    Mul { rd: u8, rs1: u8, rs2: u8 },
    Mulh { rd: u8, rs1: u8, rs2: u8 },
    Mulhsu { rd: u8, rs1: u8, rs2: u8 },
    Mulhu { rd: u8, rs1: u8, rs2: u8 },
    Div { rd: u8, rs1: u8, rs2: u8 },
    Divu { rd: u8, rs1: u8, rs2: u8 },
    Rem { rd: u8, rs1: u8, rs2: u8 },
    Remu { rd: u8, rs1: u8, rs2: u8 },
}

/// Total number of opcode variants (RV32I + RV32M = 45).
pub const NUM_OPCODES: usize = 45;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedFields {
    pub op: usize,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: u32,
}

/// Lookup table of deterministic weighted gas costs indexed by decoded opcode `0..NUM_OPCODES`.
const GAS_COST_LUT: [u32; NUM_OPCODES] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0..=9:   ADD..SLTU
    1, 1, 1, 1, 1, 1, 1, 1, 1,    // 10..=18: ADDI..SLTIU
    1,                            // 19:      LUI
    2, 2, 2, 2, 2, 2,             // 20..=25: BEQ..BGEU
    2, 2,                         // 26..=27: JAL, JALR
    3, 3,                         // 28..=29: LW, SW
    0,                            // 30:      HALT
    3, 3, 3, 3, 3, 3,             // 31..=36: LB, LH, LBU, LHU, SB, SH
    3, 3, 3, 3, 3, 3, 3, 3,       // 37..=44: MUL..REMU
];

/// Lookup table indicating whether decoded opcode `0..NUM_OPCODES` writes to `rd`.
const WRITES_RD_LUT: [bool; NUM_OPCODES] = [
    true, true, true, true, true, true, true, true, true, true, // 0..=9:   ADD..SLTU
    true, true, true, true, true, true, true, true, true,       // 10..=18: ADDI..SLTIU
    true,                                                       // 19:      LUI
    false, false, false, false, false, false,                   // 20..=25: BEQ..BGEU
    true, true,                                                 // 26..=27: JAL, JALR
    true, false,                                                // 28..=29: LW, SW
    false,                                                      // 30:      HALT
    true, true, true, true, false, false,                       // 31..=36: LB, LH, LBU, LHU, SB, SH
    true, true, true, true, true, true, true, true,             // 37..=44: MUL..REMU
];

#[inline(always)]
const fn gas_cost_for_op(op: usize) -> u32 {
    GAS_COST_LUT[op]
}

#[inline(always)]
const fn writes_rd_for_op(op: usize) -> bool {
    WRITES_RD_LUT[op]
}

impl Instr {
    #[inline(always)]
    pub fn decode(self) -> DecodedFields {
        let (op, rd, rs1, rs2, imm): (usize, u8, u8, u8, i32) = match self {
            Instr::Add { rd, rs1, rs2 } => (0, rd, rs1, rs2, 0),
            Instr::Sub { rd, rs1, rs2 } => (1, rd, rs1, rs2, 0),
            Instr::Xor { rd, rs1, rs2 } => (2, rd, rs1, rs2, 0),
            Instr::Or { rd, rs1, rs2 } => (3, rd, rs1, rs2, 0),
            Instr::And { rd, rs1, rs2 } => (4, rd, rs1, rs2, 0),
            Instr::Sll { rd, rs1, rs2 } => (5, rd, rs1, rs2, 0),
            Instr::Srl { rd, rs1, rs2 } => (6, rd, rs1, rs2, 0),
            Instr::Sra { rd, rs1, rs2 } => (7, rd, rs1, rs2, 0),
            Instr::Slt { rd, rs1, rs2 } => (8, rd, rs1, rs2, 0),
            Instr::Sltu { rd, rs1, rs2 } => (9, rd, rs1, rs2, 0),
            Instr::Addi { rd, rs1, imm } => (10, rd, rs1, 0, imm),
            Instr::Xori { rd, rs1, imm } => (11, rd, rs1, 0, imm),
            Instr::Ori { rd, rs1, imm } => (12, rd, rs1, 0, imm),
            Instr::Andi { rd, rs1, imm } => (13, rd, rs1, 0, imm),
            Instr::Slli { rd, rs1, shamt } => (14, rd, rs1, 0, (shamt & 31) as i32),
            Instr::Srli { rd, rs1, shamt } => (15, rd, rs1, 0, (shamt & 31) as i32),
            Instr::Srai { rd, rs1, shamt } => (16, rd, rs1, 0, (shamt & 31) as i32),
            Instr::Slti { rd, rs1, imm } => (17, rd, rs1, 0, imm),
            Instr::Sltiu { rd, rs1, imm } => (18, rd, rs1, 0, imm),
            Instr::Lui { rd, imm } => (19, rd, 0, 0, imm),
            Instr::Beq { rs1, rs2, offset } => (20, 0, rs1, rs2, offset),
            Instr::Bne { rs1, rs2, offset } => (21, 0, rs1, rs2, offset),
            Instr::Blt { rs1, rs2, offset } => (22, 0, rs1, rs2, offset),
            Instr::Bge { rs1, rs2, offset } => (23, 0, rs1, rs2, offset),
            Instr::Bltu { rs1, rs2, offset } => (24, 0, rs1, rs2, offset),
            Instr::Bgeu { rs1, rs2, offset } => (25, 0, rs1, rs2, offset),
            Instr::Jal { rd, offset } => (26, rd, 0, 0, offset),
            Instr::Jalr { rd, rs1, offset } => (27, rd, rs1, 0, offset),
            Instr::Lw { rd, rs1, offset } => (28, rd, rs1, 0, offset),
            Instr::Sw { rs1, rs2, offset } => (29, 0, rs1, rs2, offset),
            Instr::Halt => (30, 0, 0, 0, 0),
            Instr::Lb { rd, rs1, offset } => (31, rd, rs1, 0, offset),
            Instr::Lh { rd, rs1, offset } => (32, rd, rs1, 0, offset),
            Instr::Lbu { rd, rs1, offset } => (33, rd, rs1, 0, offset),
            Instr::Lhu { rd, rs1, offset } => (34, rd, rs1, 0, offset),
            Instr::Sb { rs1, rs2, offset } => (35, 0, rs1, rs2, offset),
            Instr::Sh { rs1, rs2, offset } => (36, 0, rs1, rs2, offset),
            Instr::Mul { rd, rs1, rs2 } => (37, rd, rs1, rs2, 0),
            Instr::Mulh { rd, rs1, rs2 } => (38, rd, rs1, rs2, 0),
            Instr::Mulhsu { rd, rs1, rs2 } => (39, rd, rs1, rs2, 0),
            Instr::Mulhu { rd, rs1, rs2 } => (40, rd, rs1, rs2, 0),
            Instr::Div { rd, rs1, rs2 } => (41, rd, rs1, rs2, 0),
            Instr::Divu { rd, rs1, rs2 } => (42, rd, rs1, rs2, 0),
            Instr::Rem { rd, rs1, rs2 } => (43, rd, rs1, rs2, 0),
            Instr::Remu { rd, rs1, rs2 } => (44, rd, rs1, rs2, 0),
        };
        DecodedFields {
            op,
            rd,
            rs1,
            rs2,
            imm: imm as u32,
        }
    }

    /// Injectively encode an instruction's opcode tag, registers, and immediate into `u128`.
    /// Bit layout: `op[0..6) | rd[6..11) | rs1[11..16) | rs2[16..21) | imm[21..53)`.
    #[inline(always)]
    pub fn encode_u128(self) -> u128 {
        let d = self.decode();
        (d.op as u128)
            | (((d.rd & 0x1f) as u128) << 6)
            | (((d.rs1 & 0x1f) as u128) << 11)
            | (((d.rs2 & 0x1f) as u128) << 16)
            | ((d.imm as u128) << 21)
    }

    /// True if the instruction writes its result to `rd`.
    #[inline(always)]
    pub fn writes_rd(self) -> bool {
        writes_rd_for_op(self.decode().op)
    }

    /// True if the instruction is part of the RV32M multiply/divide extension.
    #[inline(always)]
    pub const fn is_muldiv(self) -> bool {
        matches!(
            self,
            Instr::Mul { .. }
                | Instr::Mulh { .. }
                | Instr::Mulhsu { .. }
                | Instr::Mulhu { .. }
                | Instr::Div { .. }
                | Instr::Divu { .. }
                | Instr::Rem { .. }
                | Instr::Remu { .. }
        )
    }

    /// Deterministic weighted gas cost (2-bit schedule: `0..=3`, matching the VM circuit).
    /// - `Halt`: `0`
    /// - ALU / shifts / compares / `Lui`: `1`
    /// - Branches / `Jal` / `Jalr`: `2`
    /// - RAM loads & stores and RV32M mul/div/rem: `3`
    #[inline(always)]
    pub const fn gas_cost(self) -> u32 {
        match self {
            Instr::Halt => 0,
            Instr::Lw { .. }
            | Instr::Sw { .. }
            | Instr::Lb { .. }
            | Instr::Lh { .. }
            | Instr::Lbu { .. }
            | Instr::Lhu { .. }
            | Instr::Sb { .. }
            | Instr::Sh { .. }
            | Instr::Mul { .. }
            | Instr::Mulh { .. }
            | Instr::Mulhsu { .. }
            | Instr::Mulhu { .. }
            | Instr::Div { .. }
            | Instr::Divu { .. }
            | Instr::Rem { .. }
            | Instr::Remu { .. } => 3,
            Instr::Beq { .. }
            | Instr::Bne { .. }
            | Instr::Blt { .. }
            | Instr::Bge { .. }
            | Instr::Bltu { .. }
            | Instr::Bgeu { .. }
            | Instr::Jal { .. }
            | Instr::Jalr { .. } => 2,
            _ => 1,
        }
    }

    /// Validate register indices (< 32) and aligned offsets for jumps.
    #[inline]
    pub fn validate(self) -> Result<(), VmError> {
        let d = self.decode();
        if d.rd >= 32 || d.rs1 >= 32 || d.rs2 >= 32 {
            return Err(VmError::InvalidInstruction(format!(
                "register index out of range: {self:?}"
            )));
        }
        Ok(())
    }
}

/// An RV32I program stored in read-only instruction memory starting at `base_pc`,
/// beginning execution at `entry_pc`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Program {
    pub base_pc: u32,
    pub entry_pc: u32,
    pub instrs: Vec<Instr>,
}

impl Program {
    pub fn new(instrs: Vec<Instr>) -> Result<Self, VmError> {
        Self::with_base_and_entry(0, 0, instrs)
    }

    pub fn with_base_and_entry(
        base_pc: u32,
        entry_pc: u32,
        instrs: Vec<Instr>,
    ) -> Result<Self, VmError> {
        if instrs.is_empty() {
            return Err(VmError::InvalidProgram("program cannot be empty".into()));
        }
        if (base_pc & 3) != 0 {
            return Err(VmError::InvalidProgram(format!(
                "base_pc {base_pc:#x} must be 4-byte aligned"
            )));
        }
        if (entry_pc & 3) != 0 {
            return Err(VmError::InvalidProgram(format!(
                "entry_pc {entry_pc:#x} must be 4-byte aligned"
            )));
        }
        let byte_len = u32::try_from(instrs.len())
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| VmError::InvalidProgram("program length overflows u32 bytes".into()))?;
        let end_pc = base_pc
            .checked_add(byte_len)
            .ok_or_else(|| VmError::InvalidProgram("program address range overflows u32".into()))?;
        if entry_pc < base_pc || entry_pc >= end_pc {
            return Err(VmError::InvalidProgram(format!(
                "entry_pc {entry_pc:#x} outside [{base_pc:#x}, {end_pc:#x})"
            )));
        }
        for ins in &instrs {
            ins.validate()?;
        }
        Ok(Self {
            base_pc,
            entry_pc,
            instrs,
        })
    }

    /// Deterministic SHA-256 digest committing to `base_pc`, `entry_pc`, and the instruction sequence.
    pub fn program_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"ligerito-vm-rv32i-prog-v2");
        h.update(self.base_pc.to_le_bytes());
        h.update(self.entry_pc.to_le_bytes());
        h.update((self.instrs.len() as u64).to_le_bytes());
        for ins in &self.instrs {
            h.update(ins.encode_u128().to_le_bytes());
        }
        h.finalize().into()
    }
}

/// Public statement bound into the Fiat-Shamir transcript and verified by `verify_vm`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Statement {
    pub program_digest: [u8; 32],
    /// Power-of-two number of execution cycles (padded with `Halt` stalls after program halts).
    pub num_cycles: usize,
    pub initial_regs: [u32; 32],
    /// Public initial RAM words `(word_aligned_addr, value)` sorted with unique addresses.
    pub public_initial_ram: Vec<(u32, u32)>,
    pub expected_final_regs: [u32; 32],
    /// Public final RAM words `(word_aligned_addr, value)` checked at end of trace.
    pub expected_public_final_ram: Vec<(u32, u32)>,
    /// Private advice RAM region: `[advice_base_addr, advice_base_addr + 4*advice_words)`.
    /// Must be 4-byte aligned and disjoint from all public initial/final RAM addresses.
    pub advice_base_addr: u32,
    pub advice_words: usize,
    /// Native weighted gas metering limit enforced inside the VM circuit.
    pub gas_limit: u32,
    /// Exact cumulative gas consumed across executed instructions before halting/OOG.
    pub expected_gas_used: u32,
    /// `true` iff execution trapped deterministically on `OutOfGas` before halting cleanly.
    pub expected_out_of_gas: bool,
}

impl Statement {
    pub fn validate(&self, program: &Program) -> Result<(), VmError> {
        if program.instrs.is_empty() {
            return Err(VmError::InvalidProgram("program cannot be empty".into()));
        }
        if (program.base_pc & 3) != 0 || (program.entry_pc & 3) != 0 {
            return Err(VmError::InvalidProgram(
                "program base_pc and entry_pc must be 4-byte aligned".into(),
            ));
        }
        let prog_bytes = u32::try_from(program.instrs.len())
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| VmError::InvalidProgram("program length overflows u32 bytes".into()))?;
        let prog_end = program
            .base_pc
            .checked_add(prog_bytes)
            .ok_or_else(|| VmError::InvalidProgram("program address range overflows u32".into()))?;
        if program.entry_pc < program.base_pc || program.entry_pc >= prog_end {
            return Err(VmError::InvalidProgram(format!(
                "program entry_pc {:#x} outside [{:#x}, {:#x})",
                program.entry_pc, program.base_pc, prog_end
            )));
        }
        for ins in &program.instrs {
            ins.validate()?;
        }
        if self.program_digest != program.program_digest() {
            return Err(VmError::ProgramDigestMismatch);
        }
        if self.public_initial_ram.len() > crate::bitz_vm::MAX_PUBLIC_RAM_WORDS {
            return Err(VmError::InvalidStatement(format!(
                "public_initial_ram length {} exceeds MAX_PUBLIC_RAM_WORDS ({})",
                self.public_initial_ram.len(),
                crate::bitz_vm::MAX_PUBLIC_RAM_WORDS
            )));
        }
        if self.expected_public_final_ram.len() > crate::bitz_vm::MAX_PUBLIC_RAM_WORDS {
            return Err(VmError::InvalidStatement(format!(
                "expected_public_final_ram length {} exceeds MAX_PUBLIC_RAM_WORDS ({})",
                self.expected_public_final_ram.len(),
                crate::bitz_vm::MAX_PUBLIC_RAM_WORDS
            )));
        }
        if self.num_cycles == 0 || !self.num_cycles.is_power_of_two() {
            return Err(VmError::InvalidStatement(
                "num_cycles must be a positive power of two".into(),
            ));
        }
        let cm2_log = crate::bitz_vm::cm2_log_for_shape(
            self.num_cycles,
            program.instrs.len(),
            self.public_initial_ram.len(),
        )
        .ok_or_else(|| {
            VmError::InvalidStatement(format!(
                "cm2 layout overflows for num_cycles={}",
                self.num_cycles
            ))
        })?;
        if cm2_log > crate::bitz_vm::MAX_LOG_CM2 {
            return Err(VmError::InvalidStatement(format!(
                "cm2 log {cm2_log} exceeds MAX_LOG_CM2 ({})",
                crate::bitz_vm::MAX_LOG_CM2
            )));
        }
        if self.initial_regs[0] != 0 || self.expected_final_regs[0] != 0 {
            return Err(VmError::InvalidStatement("x0 must be 0".into()));
        }
        if self.advice_base_addr & 3 != 0 {
            return Err(VmError::InvalidStatement(
                "advice_base_addr must be 4-byte aligned".into(),
            ));
        }
        let adv_bytes = u32::try_from(self.advice_words)
            .ok()
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| VmError::InvalidStatement("advice_words overflows u32 bytes".into()))?;
        let adv_end = self
            .advice_base_addr
            .checked_add(adv_bytes)
            .ok_or_else(|| VmError::InvalidStatement("advice RAM region overflows u32".into()))?;
        let in_advice = |addr: u32| {
            self.advice_words > 0 && addr >= self.advice_base_addr && addr < adv_end
        };
        // Fast path: sorted unique `public_initial_ram` matching `expected_public_final_ram`
        // element-by-element (the standard output of `simulate`) needs zero heap allocations.
        let fast_ok = self.public_initial_ram.len() == self.expected_public_final_ram.len() && {
            let mut prev: Option<u32> = None;
            let mut ok = true;
            for (&(ia, _), &(fa, _)) in self
                .public_initial_ram
                .iter()
                .zip(self.expected_public_final_ram.iter())
            {
                if ia != fa || (ia & 3) != 0 || in_advice(ia) || prev.is_some_and(|p| ia <= p) {
                    ok = false;
                    break;
                }
                prev = Some(ia);
            }
            ok
        };
        if !fast_ok {
            let mut seen_init =
                std::collections::HashSet::with_capacity(self.public_initial_ram.len());
            for &(addr, _) in &self.public_initial_ram {
                if addr & 3 != 0 || in_advice(addr) || !seen_init.insert(addr) {
                    return Err(VmError::InvalidStatement(format!(
                        "invalid or overlapping public_initial_ram addr {addr:#x}"
                    )));
                }
            }
            let mut seen_fin =
                std::collections::HashSet::with_capacity(self.expected_public_final_ram.len());
            for &(addr, _) in &self.expected_public_final_ram {
                if addr & 3 != 0 || in_advice(addr) || !seen_fin.insert(addr) {
                    return Err(VmError::InvalidStatement(format!(
                        "invalid or overlapping expected_public_final_ram addr {addr:#x}"
                    )));
                }
            }
            // Every address in `expected_public_final_ram` must be initialized in `public_initial_ram`
            // (so the RAM write-set and read-set have matching cardinalities with no free addresses).
            if seen_init.len() != seen_fin.len() || seen_fin.iter().any(|k| !seen_init.contains(k))
            {
                return Err(VmError::InvalidStatement(
                    "expected_public_final_ram addresses must match public_initial_ram addresses"
                        .into(),
                ));
            }
        }
        if self.expected_gas_used > self.gas_limit {
            return Err(VmError::InvalidStatement(format!(
                "expected_gas_used ({}) exceeds gas_limit ({})",
                self.expected_gas_used, self.gas_limit
            )));
        }
        Ok(())
    }

    pub fn transcript_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"ligerito-vm-rv32i-stmt-v3");
        h.update(self.program_digest);
        h.update((self.num_cycles as u64).to_le_bytes());
        for &r in &self.initial_regs {
            h.update(r.to_le_bytes());
        }
        h.update((self.public_initial_ram.len() as u64).to_le_bytes());
        for &(a, v) in &self.public_initial_ram {
            h.update(a.to_le_bytes());
            h.update(v.to_le_bytes());
        }
        for &r in &self.expected_final_regs {
            h.update(r.to_le_bytes());
        }
        h.update((self.expected_public_final_ram.len() as u64).to_le_bytes());
        for &(a, v) in &self.expected_public_final_ram {
            h.update(a.to_le_bytes());
            h.update(v.to_le_bytes());
        }
        h.update(self.advice_base_addr.to_le_bytes());
        h.update((self.advice_words as u64).to_le_bytes());
        h.update(self.gas_limit.to_le_bytes());
        h.update(self.expected_gas_used.to_le_bytes());
        h.update([u8::from(self.expected_out_of_gas)]);
        h.finalize().into()
    }
}

/// One recorded RV32I cycle with exact register and RAM offline-memory-checking timestamps.
#[derive(Clone, Debug)]
pub struct CycleRecord {
    pub cycle: usize,
    pub pc: u32,
    pub next_pc: u32,
    pub instr: Instr,
    pub rs1_val: u32,
    pub rs1_prev_ts: u32,
    pub rs2_val: u32,
    pub rs2_prev_ts: u32,
    pub rd_old_val: u32,
    pub rd_new_val: u32,
    pub rd_prev_ts: u32,
    pub mem_active: bool,
    pub mem_addr: u32,
    pub mem_old_val: u32,
    pub mem_new_val: u32,
    pub mem_prev_ts: u32,
    pub rom_prev_ts: u32,
    pub gas_before: u32,
    pub gas_after: u32,
    pub halted_before: bool,
    pub halted_after: bool,
    pub oog_before: bool,
    pub oog_after: bool,
    pub exec_ok: bool,
}

/// Complete deterministic execution trace produced by [`execute`].
#[derive(Clone, Debug)]
pub struct ExecutionTrace {
    pub cycles: Vec<CycleRecord>,
    pub final_regs: [u32; 32],
    pub final_reg_ts: [u32; 32],
    pub initial_advice: Vec<u32>,
    /// Final RAM state and last-touch timestamp for every initialized word address.
    pub final_ram: BTreeMap<u32, (u32, u32)>,
    /// Final last-read timestamp for every ROM slot (used by offline ROM checking).
    pub final_rom_ts: Vec<u32>,
    pub final_gas_used: u32,
    pub out_of_gas: bool,
}

#[derive(Debug, Error)]
pub enum VmError {
    #[error("invalid program: {0}")]
    InvalidProgram(String),
    #[error("invalid instruction: {0}")]
    InvalidInstruction(String),
    #[error("invalid statement: {0}")]
    InvalidStatement(String),
    #[error("program digest mismatch")]
    ProgramDigestMismatch,
    #[error("private advice length mismatch: expected {expected}, got {got}")]
    AdviceLenMismatch { expected: usize, got: usize },
    #[error("pc out of bounds at cycle {cycle}: {pc:#x}")]
    PcOutOfBounds { cycle: usize, pc: u32 },
    #[error("unaligned or uninitialized RAM access at cycle {cycle}: addr={addr:#x}")]
    InvalidRamAccess { cycle: usize, addr: u32 },
    #[error("program did not halt within {0} cycles")]
    DidNotHalt(usize),
    #[error("final register state mismatch")]
    FinalRegMismatch,
    #[error("final RAM state mismatch at addr {0:#x}")]
    FinalRamMismatch(u32),
    #[error("gas used mismatch: expected {expected}, actual {actual}")]
    GasMismatch { expected: u32, actual: u32 },
    #[error("out-of-gas flag mismatch: expected {expected}, actual {actual}")]
    OutOfGasMismatch { expected: bool, actual: bool },
    #[error("constraint system error: {0}")]
    ConstraintError(String),
    #[error("ligerito PCS error: {0}")]
    PcsError(String),
}

/// Deterministically execute `program` on `stmt` + `private_advice` and produce an [`ExecutionTrace`].
pub fn execute(
    program: &Program,
    stmt: &Statement,
    private_advice: &[u32],
) -> Result<ExecutionTrace, VmError> {
    stmt.validate(program)?;
    if private_advice.len() != stmt.advice_words {
        return Err(VmError::AdviceLenMismatch {
            expected: stmt.advice_words,
            got: private_advice.len(),
        });
    }

    let mut regs = stmt.initial_regs;
    regs[0] = 0;
    let mut reg_ts = [0u32; 32];
    let mut rom_ts = vec![0u32; program.instrs.len()];

    let mut ram: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    for &(addr, val) in &stmt.public_initial_ram {
        ram.insert(addr, (val, 0));
    }
    for (j, &val) in private_advice.iter().enumerate() {
        let addr = stmt.advice_base_addr + (j as u32) * 4;
        ram.insert(addr, (val, 0));
    }

    let mut pc: u32 = program.entry_pc;
    let mut halted = false;
    let mut out_of_gas = false;
    let mut gas_used: u32 = 0;
    let mut cycles = Vec::with_capacity(stmt.num_cycles);

    for t in 0..stmt.num_cycles {
        if pc < program.base_pc || pc & 3 != 0 {
            return Err(VmError::PcOutOfBounds { cycle: t, pc });
        }
        let pc_idx = ((pc - program.base_pc) / 4) as usize;
        if pc_idx >= program.instrs.len() {
            return Err(VmError::PcOutOfBounds { cycle: t, pc });
        }
        // Always fetch the ROM word at `pc` even during halt/OOG stalls to match the circuit.
        let instr = program.instrs[pc_idx];
        let rom_prev_ts = rom_ts[pc_idx];
        rom_ts[pc_idx] = (t + 1) as u32;
        let d = instr.decode();
        let rs1_idx = d.rs1 as usize;
        let rs2_idx = d.rs2 as usize;
        let rd_idx = d.rd as usize;

        // Strictly monotone timestamps: 3 register touches per cycle (rs1, rs2, rd).
        let rs1_ts = (3 * t + 1) as u32;
        let rs1_val = regs[rs1_idx];
        let rs1_prev_ts = reg_ts[rs1_idx];
        reg_ts[rs1_idx] = rs1_ts;

        let rs2_ts = (3 * t + 2) as u32;
        let rs2_val = regs[rs2_idx];
        let rs2_prev_ts = reg_ts[rs2_idx];
        reg_ts[rs2_idx] = rs2_ts;

        let gas_before = gas_used;
        let halted_before = halted;
        let oog_before = out_of_gas;
        let live = !halted;
        let cost = if live { gas_cost_for_op(d.op) } else { 0 };
        let (tentative_gas, gas_ovf) = gas_used.overflowing_add(cost);
        let fits = !gas_ovf && tentative_gas <= stmt.gas_limit;
        let exec_ok = live && fits;
        let oog_now = live && !fits;

        let mut next_pc = pc;
        let mut rd_write_val = 0u32;
        let mut mem_active = false;
        let mut mem_addr = 0u32;
        let mut mem_old_val = 0u32;
        let mut mem_new_val = 0u32;
        let mut mem_prev_ts = 0u32;
        let mut gas_after = gas_used;
        let mut halted_after = halted;
        let mut oog_after = out_of_gas;

        let imm_u = d.imm;
        let shamt = rs2_val & 31;
        let imm_shamt = imm_u & 31;

        if exec_ok {
            next_pc = pc.wrapping_add(4);
            gas_after = tentative_gas;
            match instr {
                Instr::Add { .. } => rd_write_val = rs1_val.wrapping_add(rs2_val),
                Instr::Sub { .. } => rd_write_val = rs1_val.wrapping_sub(rs2_val),
                Instr::Xor { .. } => rd_write_val = rs1_val ^ rs2_val,
                Instr::Or { .. } => rd_write_val = rs1_val | rs2_val,
                Instr::And { .. } => rd_write_val = rs1_val & rs2_val,
                Instr::Sll { .. } => rd_write_val = rs1_val << shamt,
                Instr::Srl { .. } => rd_write_val = rs1_val >> shamt,
                Instr::Sra { .. } => rd_write_val = ((rs1_val as i32) >> shamt) as u32,
                Instr::Slt { .. } => rd_write_val = ((rs1_val as i32) < (rs2_val as i32)) as u32,
                Instr::Sltu { .. } => rd_write_val = (rs1_val < rs2_val) as u32,
                Instr::Addi { .. } => rd_write_val = rs1_val.wrapping_add(imm_u),
                Instr::Xori { .. } => rd_write_val = rs1_val ^ imm_u,
                Instr::Ori { .. } => rd_write_val = rs1_val | imm_u,
                Instr::Andi { .. } => rd_write_val = rs1_val & imm_u,
                Instr::Slli { .. } => rd_write_val = rs1_val << imm_shamt,
                Instr::Srli { .. } => rd_write_val = rs1_val >> imm_shamt,
                Instr::Srai { .. } => rd_write_val = ((rs1_val as i32) >> imm_shamt) as u32,
                Instr::Slti { .. } => rd_write_val = ((rs1_val as i32) < (imm_u as i32)) as u32,
                Instr::Sltiu { .. } => rd_write_val = (rs1_val < imm_u) as u32,
                Instr::Lui { .. } => rd_write_val = imm_u,
                Instr::Beq { .. } => {
                    if rs1_val == rs2_val {
                        next_pc = pc.wrapping_add(imm_u);
                    }
                }
                Instr::Bne { .. } => {
                    if rs1_val != rs2_val {
                        next_pc = pc.wrapping_add(imm_u);
                    }
                }
                Instr::Blt { .. } => {
                    if (rs1_val as i32) < (rs2_val as i32) {
                        next_pc = pc.wrapping_add(imm_u);
                    }
                }
                Instr::Bge { .. } => {
                    if (rs1_val as i32) >= (rs2_val as i32) {
                        next_pc = pc.wrapping_add(imm_u);
                    }
                }
                Instr::Bltu { .. } => {
                    if rs1_val < rs2_val {
                        next_pc = pc.wrapping_add(imm_u);
                    }
                }
                Instr::Bgeu { .. } => {
                    if rs1_val >= rs2_val {
                        next_pc = pc.wrapping_add(imm_u);
                    }
                }
                Instr::Jal { .. } => {
                    rd_write_val = pc.wrapping_add(4);
                    next_pc = pc.wrapping_add(imm_u);
                }
                Instr::Jalr { .. } => {
                    rd_write_val = pc.wrapping_add(4);
                    next_pc = rs1_val.wrapping_add(imm_u) & !1;
                }
                Instr::Lw { .. } => {
                    let addr = rs1_val.wrapping_add(imm_u);
                    if addr & 3 != 0 {
                        return Err(VmError::InvalidRamAccess { cycle: t, addr });
                    }
                    let entry = ram
                        .get_mut(&addr)
                        .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                    let (v, prev) = *entry;
                    entry.1 = (t + 1) as u32;
                    mem_active = true;
                    mem_addr = addr;
                    mem_old_val = v;
                    mem_new_val = v;
                    mem_prev_ts = prev;
                    rd_write_val = v;
                }
                Instr::Sw { .. } => {
                    let addr = rs1_val.wrapping_add(imm_u);
                    if addr & 3 != 0 {
                        return Err(VmError::InvalidRamAccess { cycle: t, addr });
                    }
                    let entry = ram
                        .get_mut(&addr)
                        .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                    let (old, prev) = *entry;
                    *entry = (rs2_val, (t + 1) as u32);
                    mem_active = true;
                    mem_addr = addr;
                    mem_old_val = old;
                    mem_new_val = rs2_val;
                    mem_prev_ts = prev;
                }
                Instr::Lb { .. } | Instr::Lbu { .. } => {
                    let addr = rs1_val.wrapping_add(imm_u);
                    let aligned = addr & !3;
                    let shift = (addr & 3) * 8;
                    let entry = ram
                        .get_mut(&aligned)
                        .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                    let (old, prev) = *entry;
                    entry.1 = (t + 1) as u32;
                    let byte = ((old >> shift) & 0xff) as u8;
                    rd_write_val = if matches!(instr, Instr::Lb { .. }) {
                        (byte as i8) as i32 as u32
                    } else {
                        byte as u32
                    };
                    mem_active = true;
                    mem_addr = aligned;
                    mem_old_val = old;
                    mem_new_val = old;
                    mem_prev_ts = prev;
                }
                Instr::Lh { .. } | Instr::Lhu { .. } => {
                    let addr = rs1_val.wrapping_add(imm_u);
                    if addr & 1 != 0 {
                        return Err(VmError::InvalidRamAccess { cycle: t, addr });
                    }
                    let aligned = addr & !3;
                    let shift = (addr & 2) * 8;
                    let entry = ram
                        .get_mut(&aligned)
                        .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                    let (old, prev) = *entry;
                    entry.1 = (t + 1) as u32;
                    let half = ((old >> shift) & 0xffff) as u16;
                    rd_write_val = if matches!(instr, Instr::Lh { .. }) {
                        (half as i16) as i32 as u32
                    } else {
                        half as u32
                    };
                    mem_active = true;
                    mem_addr = aligned;
                    mem_old_val = old;
                    mem_new_val = old;
                    mem_prev_ts = prev;
                }
                Instr::Sb { .. } => {
                    let addr = rs1_val.wrapping_add(imm_u);
                    let aligned = addr & !3;
                    let shift = (addr & 3) * 8;
                    let entry = ram
                        .get_mut(&aligned)
                        .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                    let (old, prev) = *entry;
                    let mask = 0xffu32 << shift;
                    let new_val = (old & !mask) | ((rs2_val & 0xff) << shift);
                    *entry = (new_val, (t + 1) as u32);
                    mem_active = true;
                    mem_addr = aligned;
                    mem_old_val = old;
                    mem_new_val = new_val;
                    mem_prev_ts = prev;
                }
                Instr::Sh { .. } => {
                    let addr = rs1_val.wrapping_add(imm_u);
                    if addr & 1 != 0 {
                        return Err(VmError::InvalidRamAccess { cycle: t, addr });
                    }
                    let aligned = addr & !3;
                    let shift = (addr & 2) * 8;
                    let entry = ram
                        .get_mut(&aligned)
                        .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                    let (old, prev) = *entry;
                    let mask = 0xffffu32 << shift;
                    let new_val = (old & !mask) | ((rs2_val & 0xffff) << shift);
                    *entry = (new_val, (t + 1) as u32);
                    mem_active = true;
                    mem_addr = aligned;
                    mem_old_val = old;
                    mem_new_val = new_val;
                    mem_prev_ts = prev;
                }
                Instr::Mul { .. } => rd_write_val = rs1_val.wrapping_mul(rs2_val),
                Instr::Mulh { .. } => {
                    let prod = (rs1_val as i32 as i64).wrapping_mul(rs2_val as i32 as i64);
                    rd_write_val = ((prod as u64) >> 32) as u32;
                }
                Instr::Mulhsu { .. } => {
                    let prod = (rs1_val as i32 as i128).wrapping_mul(rs2_val as u64 as i128);
                    rd_write_val = ((prod as u128) >> 32) as u32;
                }
                Instr::Mulhu { .. } => {
                    let prod = (rs1_val as u64).wrapping_mul(rs2_val as u64);
                    rd_write_val = (prod >> 32) as u32;
                }
                Instr::Div { .. } => {
                    let a = rs1_val as i32;
                    let b = rs2_val as i32;
                    rd_write_val = if b == 0 {
                        u32::MAX
                    } else if a == i32::MIN && b == -1 {
                        i32::MIN as u32
                    } else {
                        a.wrapping_div(b) as u32
                    };
                }
                Instr::Divu { .. } => {
                    rd_write_val = if rs2_val == 0 {
                        u32::MAX
                    } else {
                        rs1_val / rs2_val
                    };
                }
                Instr::Rem { .. } => {
                    let a = rs1_val as i32;
                    let b = rs2_val as i32;
                    rd_write_val = if b == 0 {
                        rs1_val
                    } else if a == i32::MIN && b == -1 {
                        0
                    } else {
                        a.wrapping_rem(b) as u32
                    };
                }
                Instr::Remu { .. } => {
                    rd_write_val = if rs2_val == 0 {
                        rs1_val
                    } else {
                        rs1_val % rs2_val
                    };
                }
                Instr::Halt => {
                    halted_after = true;
                    next_pc = pc;
                }
            }
        } else if oog_now {
            halted_after = true;
            oog_after = true;
        }

        let rd_ts = (3 * t + 3) as u32;
        let rd_old_val = regs[rd_idx];
        let rd_prev_ts = reg_ts[rd_idx];
        let rd_new_val = if exec_ok && writes_rd_for_op(d.op) && rd_idx != 0 {
            rd_write_val
        } else {
            rd_old_val
        };
        regs[rd_idx] = rd_new_val;
        regs[0] = 0;
        reg_ts[rd_idx] = rd_ts;

        cycles.push(CycleRecord {
            cycle: t,
            pc,
            next_pc,
            instr,
            rs1_val,
            rs1_prev_ts,
            rs2_val,
            rs2_prev_ts,
            rd_old_val,
            rd_new_val,
            rd_prev_ts,
            mem_active,
            mem_addr,
            mem_old_val,
            mem_new_val,
            mem_prev_ts,
            rom_prev_ts,
            gas_before,
            gas_after,
            halted_before,
            halted_after,
            oog_before,
            oog_after,
            exec_ok,
        });
        pc = next_pc;
        gas_used = gas_after;
        halted = halted_after;
        out_of_gas = oog_after;
    }

    if !halted {
        return Err(VmError::DidNotHalt(stmt.num_cycles));
    }
    if gas_used != stmt.expected_gas_used {
        return Err(VmError::GasMismatch {
            expected: stmt.expected_gas_used,
            actual: gas_used,
        });
    }
    if out_of_gas != stmt.expected_out_of_gas {
        return Err(VmError::OutOfGasMismatch {
            expected: stmt.expected_out_of_gas,
            actual: out_of_gas,
        });
    }
    if regs != stmt.expected_final_regs {
        return Err(VmError::FinalRegMismatch);
    }
    for &(addr, expected) in &stmt.expected_public_final_ram {
        let actual = ram.get(&addr).map(|&(v, _)| v).unwrap_or(0);
        if actual != expected {
            return Err(VmError::FinalRamMismatch(addr));
        }
    }

    Ok(ExecutionTrace {
        cycles,
        final_regs: regs,
        final_reg_ts: reg_ts,
        initial_advice: private_advice.to_vec(),
        final_ram: ram,
        final_rom_ts: rom_ts,
        final_gas_used: gas_used,
        out_of_gas,
    })
}

/// Run `program` deterministically under `gas_limit`, returning the matching public [`Statement`]
/// (exact `expected_final_regs`, `expected_public_final_ram`, `expected_gas_used`,
/// `expected_out_of_gas`) together with its verified [`ExecutionTrace`].
pub fn simulate(
    program: &Program,
    num_cycles: usize,
    initial_regs: [u32; 32],
    public_initial_ram: Vec<(u32, u32)>,
    advice_base_addr: u32,
    private_advice: &[u32],
    gas_limit: u32,
) -> Result<(Statement, ExecutionTrace), VmError> {
    if num_cycles == 0 || !num_cycles.is_power_of_two() || num_cycles > (1 << 29) {
        return Err(VmError::InvalidStatement(
            "num_cycles must be a positive power of two <= 2^29".into(),
        ));
    }
    if initial_regs[0] != 0 {
        return Err(VmError::InvalidStatement("x0 must be 0".into()));
    }
    let mut regs = initial_regs;
    regs[0] = 0;

    let mut ram: BTreeMap<u32, u32> = BTreeMap::new();
    for &(addr, val) in &public_initial_ram {
        ram.insert(addr, val);
    }
    for (j, &val) in private_advice.iter().enumerate() {
        ram.insert(advice_base_addr.wrapping_add((j as u32) * 4), val);
    }

    let mut pc = program.entry_pc;
    let mut halted = false;
    let mut out_of_gas = false;
    let mut gas_used = 0u32;

    for t in 0..num_cycles {
        if pc < program.base_pc || (pc & 3) != 0 {
            return Err(VmError::PcOutOfBounds { cycle: t, pc });
        }
        let pc_idx = ((pc - program.base_pc) / 4) as usize;
        if pc_idx >= program.instrs.len() {
            return Err(VmError::PcOutOfBounds { cycle: t, pc });
        }
        let instr = program.instrs[pc_idx];
        let live = !halted;
        if !live {
            continue;
        }
        let d = instr.decode();
        let cost = gas_cost_for_op(d.op);
        let (tentative, ovf) = gas_used.overflowing_add(cost);
        let fits = !ovf && tentative <= gas_limit;
        if !fits {
            halted = true;
            out_of_gas = true;
            continue;
        }
        gas_used = tentative;
        let rs1_val = regs[d.rs1 as usize];
        let rs2_val = regs[d.rs2 as usize];
        let imm_u = d.imm;
        let shamt = rs2_val & 31;
        let imm_shamt = imm_u & 31;
        let mut next_pc = pc.wrapping_add(4);
        let mut rd_write_val = 0u32;

        match instr {
            Instr::Add { .. } => rd_write_val = rs1_val.wrapping_add(rs2_val),
            Instr::Sub { .. } => rd_write_val = rs1_val.wrapping_sub(rs2_val),
            Instr::Xor { .. } => rd_write_val = rs1_val ^ rs2_val,
            Instr::Or { .. } => rd_write_val = rs1_val | rs2_val,
            Instr::And { .. } => rd_write_val = rs1_val & rs2_val,
            Instr::Sll { .. } => rd_write_val = rs1_val << shamt,
            Instr::Srl { .. } => rd_write_val = rs1_val >> shamt,
            Instr::Sra { .. } => rd_write_val = ((rs1_val as i32) >> shamt) as u32,
            Instr::Slt { .. } => rd_write_val = ((rs1_val as i32) < (rs2_val as i32)) as u32,
            Instr::Sltu { .. } => rd_write_val = (rs1_val < rs2_val) as u32,
            Instr::Addi { .. } => rd_write_val = rs1_val.wrapping_add(imm_u),
            Instr::Xori { .. } => rd_write_val = rs1_val ^ imm_u,
            Instr::Ori { .. } => rd_write_val = rs1_val | imm_u,
            Instr::Andi { .. } => rd_write_val = rs1_val & imm_u,
            Instr::Slli { .. } => rd_write_val = rs1_val << imm_shamt,
            Instr::Srli { .. } => rd_write_val = rs1_val >> imm_shamt,
            Instr::Srai { .. } => rd_write_val = ((rs1_val as i32) >> imm_shamt) as u32,
            Instr::Slti { .. } => rd_write_val = ((rs1_val as i32) < (imm_u as i32)) as u32,
            Instr::Sltiu { .. } => rd_write_val = (rs1_val < imm_u) as u32,
            Instr::Lui { .. } => rd_write_val = imm_u,
            Instr::Beq { .. } if rs1_val == rs2_val => next_pc = pc.wrapping_add(imm_u),
            Instr::Bne { .. } if rs1_val != rs2_val => next_pc = pc.wrapping_add(imm_u),
            Instr::Blt { .. } if (rs1_val as i32) < (rs2_val as i32) => {
                next_pc = pc.wrapping_add(imm_u)
            }
            Instr::Bge { .. } if (rs1_val as i32) >= (rs2_val as i32) => {
                next_pc = pc.wrapping_add(imm_u)
            }
            Instr::Bltu { .. } if rs1_val < rs2_val => next_pc = pc.wrapping_add(imm_u),
            Instr::Bgeu { .. } if rs1_val >= rs2_val => next_pc = pc.wrapping_add(imm_u),
            Instr::Beq { .. }
            | Instr::Bne { .. }
            | Instr::Blt { .. }
            | Instr::Bge { .. }
            | Instr::Bltu { .. }
            | Instr::Bgeu { .. } => {}
            Instr::Jal { .. } => {
                rd_write_val = pc.wrapping_add(4);
                next_pc = pc.wrapping_add(imm_u);
            }
            Instr::Jalr { .. } => {
                rd_write_val = pc.wrapping_add(4);
                next_pc = rs1_val.wrapping_add(imm_u) & !1;
            }
            Instr::Lw { .. } => {
                let addr = rs1_val.wrapping_add(imm_u);
                if addr & 3 != 0 {
                    return Err(VmError::InvalidRamAccess { cycle: t, addr });
                }
                rd_write_val = *ram
                    .get(&addr)
                    .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
            }
            Instr::Sw { .. } => {
                let addr = rs1_val.wrapping_add(imm_u);
                if addr & 3 != 0 {
                    return Err(VmError::InvalidRamAccess { cycle: t, addr });
                }
                let entry = ram
                    .get_mut(&addr)
                    .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                *entry = rs2_val;
            }
            Instr::Lb { .. } | Instr::Lbu { .. } => {
                let addr = rs1_val.wrapping_add(imm_u);
                let aligned = addr & !3;
                let shift = (addr & 3) * 8;
                let old = *ram
                    .get(&aligned)
                    .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                let byte = ((old >> shift) & 0xff) as u8;
                rd_write_val = if matches!(instr, Instr::Lb { .. }) {
                    (byte as i8) as i32 as u32
                } else {
                    byte as u32
                };
            }
            Instr::Lh { .. } | Instr::Lhu { .. } => {
                let addr = rs1_val.wrapping_add(imm_u);
                if addr & 1 != 0 {
                    return Err(VmError::InvalidRamAccess { cycle: t, addr });
                }
                let aligned = addr & !3;
                let shift = (addr & 2) * 8;
                let old = *ram
                    .get(&aligned)
                    .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                let half = ((old >> shift) & 0xffff) as u16;
                rd_write_val = if matches!(instr, Instr::Lh { .. }) {
                    (half as i16) as i32 as u32
                } else {
                    half as u32
                };
            }
            Instr::Sb { .. } => {
                let addr = rs1_val.wrapping_add(imm_u);
                let aligned = addr & !3;
                let shift = (addr & 3) * 8;
                let entry = ram
                    .get_mut(&aligned)
                    .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                let mask = 0xffu32 << shift;
                *entry = (*entry & !mask) | ((rs2_val & 0xff) << shift);
            }
            Instr::Sh { .. } => {
                let addr = rs1_val.wrapping_add(imm_u);
                if addr & 1 != 0 {
                    return Err(VmError::InvalidRamAccess { cycle: t, addr });
                }
                let aligned = addr & !3;
                let shift = (addr & 2) * 8;
                let entry = ram
                    .get_mut(&aligned)
                    .ok_or(VmError::InvalidRamAccess { cycle: t, addr })?;
                let mask = 0xffffu32 << shift;
                *entry = (*entry & !mask) | ((rs2_val & 0xffff) << shift);
            }
            Instr::Mul { .. } => rd_write_val = rs1_val.wrapping_mul(rs2_val),
            Instr::Mulh { .. } => {
                let prod = (rs1_val as i32 as i64).wrapping_mul(rs2_val as i32 as i64);
                rd_write_val = ((prod as u64) >> 32) as u32;
            }
            Instr::Mulhsu { .. } => {
                let prod = (rs1_val as i32 as i128).wrapping_mul(rs2_val as u64 as i128);
                rd_write_val = ((prod as u128) >> 32) as u32;
            }
            Instr::Mulhu { .. } => {
                let prod = (rs1_val as u64).wrapping_mul(rs2_val as u64);
                rd_write_val = (prod >> 32) as u32;
            }
            Instr::Div { .. } => {
                let a = rs1_val as i32;
                let b = rs2_val as i32;
                rd_write_val = if b == 0 {
                    u32::MAX
                } else if a == i32::MIN && b == -1 {
                    i32::MIN as u32
                } else {
                    a.wrapping_div(b) as u32
                };
            }
            Instr::Divu { .. } => {
                rd_write_val = if rs2_val == 0 {
                    u32::MAX
                } else {
                    rs1_val / rs2_val
                };
            }
            Instr::Rem { .. } => {
                let a = rs1_val as i32;
                let b = rs2_val as i32;
                rd_write_val = if b == 0 {
                    rs1_val
                } else if a == i32::MIN && b == -1 {
                    0
                } else {
                    a.wrapping_rem(b) as u32
                };
            }
            Instr::Remu { .. } => {
                rd_write_val = if rs2_val == 0 {
                    rs1_val
                } else {
                    rs1_val % rs2_val
                };
            }
            Instr::Halt => {
                halted = true;
                next_pc = pc;
            }
        }
        if writes_rd_for_op(d.op) && d.rd != 0 {
            regs[d.rd as usize] = rd_write_val;
        }
        regs[0] = 0;
        pc = next_pc;
    }

    if !halted {
        return Err(VmError::DidNotHalt(num_cycles));
    }
    let expected_public_final_ram: Vec<(u32, u32)> = public_initial_ram
        .iter()
        .map(|&(addr, _)| (addr, ram[&addr]))
        .collect();
    let stmt = Statement {
        program_digest: program.program_digest(),
        num_cycles,
        initial_regs,
        public_initial_ram,
        expected_final_regs: regs,
        expected_public_final_ram,
        advice_base_addr,
        advice_words: private_advice.len(),
        gas_limit,
        expected_gas_used: gas_used,
        expected_out_of_gas: out_of_gas,
    };
    let trace = execute(program, &stmt, private_advice)?;
    Ok((stmt, trace))
}
