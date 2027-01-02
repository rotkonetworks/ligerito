//! Fast flat-RAM RV32I interpreter matching [`crate::isa::execute`] semantics bit-for-bit.
//!
//! Intended for interactive execution (native or browser WASM) of large RV32I binaries
//! (e.g. full games) using the exact decoded [`Program::instrs`] and `Instr::gas_cost()` schedule,
//! without allocating a `BTreeMap` or witness trace per cycle.

use crate::elf::ElfDataSegment;
use crate::isa::{Instr, Program, VmError};

/// Summary returned by [`FastMachine::run_until_halt`] and [`FastMachine::run_until_halt_with_gas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastRunResult {
    pub cycles: u64,
    pub gas_used: u64,
    pub alu_gas: u64,
    pub branch_gas: u64,
    pub ram_gas: u64,
    pub muldiv_gas: u64,
    pub halted: bool,
    pub out_of_gas: bool,
}

/// Flat little-endian word-addressed RV32I machine for fast non-trace execution.
pub struct FastMachine {
    pub ram_base: u32,
    pub ram: Vec<u32>,
    pub regs: [u32; 32],
    pub pc: u32,
}

impl FastMachine {
    /// Allocate a zero-initialized flat RAM window `[ram_base, ram_base + ram_bytes)`.
    pub fn new(ram_base: u32, ram_bytes: usize) -> Self {
        assert_eq!(ram_base & 3, 0, "ram_base must be 4-byte aligned");
        let words = ram_bytes.div_ceil(4);
        Self {
            ram_base,
            ram: vec![0u32; words],
            regs: [0u32; 32],
            pc: 0,
        }
    }

    #[inline]
    pub fn ram_end(&self) -> u64 {
        self.ram_base as u64 + (self.ram.len() as u64) * 4
    }

    #[inline]
    fn word_index(&self, aligned_addr: u32) -> Option<usize> {
        if aligned_addr & 3 != 0 || aligned_addr < self.ram_base {
            return None;
        }
        let idx = ((aligned_addr - self.ram_base) >> 2) as usize;
        if idx < self.ram.len() {
            Some(idx)
        } else {
            None
        }
    }

    /// Copy initialized bytes of each [`ElfDataSegment`] into RAM (`.bss` tail remains zeroed).
    pub fn load_segments(&mut self, segs: &[ElfDataSegment]) -> Result<(), VmError> {
        for seg in segs {
            let end = (seg.vaddr as u64)
                .checked_add(seg.memsz as u64)
                .ok_or_else(|| VmError::InvalidProgram("segment end overflow".into()))?;
            if (seg.vaddr as u64) < self.ram_base as u64 || end > self.ram_end() {
                return Err(VmError::InvalidProgram(format!(
                    "segment [{:#x}, {end:#x}) outside FastMachine RAM [{:#x}, {:#x})",
                    seg.vaddr,
                    self.ram_base,
                    self.ram_end()
                )));
            }
            self.write_bytes(seg.vaddr, &seg.data)?;
        }
        Ok(())
    }

    /// Write an arbitrary byte slice into RAM at `vaddr`.
    pub fn write_bytes(&mut self, vaddr: u32, bytes: &[u8]) -> Result<(), VmError> {
        let end = (vaddr as u64)
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| VmError::InvalidRamAccess {
                cycle: 0,
                addr: vaddr,
            })?;
        if (vaddr as u64) < self.ram_base as u64 || end > self.ram_end() {
            return Err(VmError::InvalidRamAccess {
                cycle: 0,
                addr: vaddr,
            });
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let start_off = (vaddr - self.ram_base) as usize;
        let mut i = 0usize;
        // Handle unaligned prefix
        while i < bytes.len() && ((start_off + i) & 3) != 0 {
            let pos = start_off + i;
            let wi = pos >> 2;
            let shift = (pos & 3) * 8;
            self.ram[wi] = (self.ram[wi] & !(0xffu32 << shift)) | ((bytes[i] as u32) << shift);
            i += 1;
        }
        // Bulk 4-byte aligned words
        let aligned_words = (bytes.len() - i) / 4;
        if aligned_words > 0 {
            let wi_start = (start_off + i) >> 2;
            let dst = &mut self.ram[wi_start..wi_start + aligned_words];
            let src = &bytes[i..i + aligned_words * 4];
            for (word, chunk) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            i += aligned_words * 4;
        }
        // Handle trailing bytes
        while i < bytes.len() {
            let pos = start_off + i;
            let wi = pos >> 2;
            let shift = (pos & 3) * 8;
            self.ram[wi] = (self.ram[wi] & !(0xffu32 << shift)) | ((bytes[i] as u32) << shift);
            i += 1;
        }
        Ok(())
    }

    /// Read `len` bytes from RAM starting at `vaddr`.
    pub fn read_bytes(&self, vaddr: u32, len: usize) -> Result<Vec<u8>, VmError> {
        let end = (vaddr as u64)
            .checked_add(len as u64)
            .ok_or_else(|| VmError::InvalidRamAccess {
                cycle: 0,
                addr: vaddr,
            })?;
        if (vaddr as u64) < self.ram_base as u64 || end > self.ram_end() {
            return Err(VmError::InvalidRamAccess {
                cycle: 0,
                addr: vaddr,
            });
        }
        let mut out = Vec::with_capacity(len);
        let start_off = (vaddr - self.ram_base) as usize;
        let mut i = 0usize;
        while i < len && ((start_off + i) & 3) != 0 {
            let pos = start_off + i;
            out.push(((self.ram[pos >> 2] >> ((pos & 3) * 8)) & 0xff) as u8);
            i += 1;
        }
        let aligned_words = (len - i) / 4;
        if aligned_words > 0 {
            let wi_start = (start_off + i) >> 2;
            for &word in &self.ram[wi_start..wi_start + aligned_words] {
                out.extend_from_slice(&word.to_le_bytes());
            }
            i += aligned_words * 4;
        }
        while i < len {
            let pos = start_off + i;
            out.push(((self.ram[pos >> 2] >> ((pos & 3) * 8)) & 0xff) as u8);
            i += 1;
        }
        Ok(out)
    }

    /// Read a 4-byte aligned little-endian word from RAM at `vaddr`.
    #[inline]
    pub fn read_u32(&self, vaddr: u32) -> Result<u32, VmError> {
        let wi = self.word_index(vaddr).ok_or(VmError::InvalidRamAccess {
            cycle: 0,
            addr: vaddr,
        })?;
        Ok(self.ram[wi])
    }

    /// Write a 4-byte aligned little-endian word to RAM at `vaddr`.
    #[inline]
    pub fn write_u32(&mut self, vaddr: u32, val: u32) -> Result<(), VmError> {
        let wi = self.word_index(vaddr).ok_or(VmError::InvalidRamAccess {
            cycle: 0,
            addr: vaddr,
        })?;
        self.ram[wi] = val;
        Ok(())
    }

    /// Execute `program` starting from `self.pc` and `self.regs` until `Instr::Halt` or `max_cycles`.
    /// Matches `crate::isa::execute` semantics across all 37 RV32I opcodes and strict alignment checks.
    pub fn run_until_halt(
        &mut self,
        program: &Program,
        max_cycles: u64,
    ) -> Result<FastRunResult, VmError> {
        self.run_until_halt_with_gas(program, max_cycles, u64::MAX)
    }

    /// Execute `program` with a strict pre-execution `gas_limit` and per-category gas accounting.
    ///
    /// If executing the next instruction would exceed `gas_limit`, no state is mutated and the
    /// machine returns `Ok(FastRunResult { halted: true, out_of_gas: true, .. })`.
    pub fn run_until_halt_with_gas(
        &mut self,
        program: &Program,
        max_cycles: u64,
        gas_limit: u64,
    ) -> Result<FastRunResult, VmError> {
        let base_pc = program.base_pc;
        let instrs = program.instrs.as_slice();
        let ram_base = self.ram_base;
        let ram = self.ram.as_mut_slice();
        let regs = &mut self.regs;
        regs[0] = 0;
        let mut pc = self.pc;
        let mut gas_used: u64 = 0;
        let mut alu_ops: u64 = 0;
        let mut branch_ops: u64 = 0;
        let mut ram_ops: u64 = 0;
        let mut muldiv_ops: u64 = 0;
        let mut cycles: u64 = 0;

        macro_rules! charge_gas {
            ($cost:expr, $cat:ident) => {{
                let next_gas = gas_used.saturating_add($cost);
                if next_gas > gas_limit {
                    self.pc = pc;
                    return Ok(FastRunResult {
                        cycles,
                        gas_used,
                        alu_gas: alu_ops,
                        branch_gas: branch_ops * 2,
                        ram_gas: ram_ops * 3,
                        muldiv_gas: muldiv_ops * 3,
                        halted: true,
                        out_of_gas: true,
                    });
                }
                cycles += 1;
                gas_used = next_gas;
                $cat += 1;
            }};
        }

        while cycles < max_cycles {
            if pc < base_pc || (pc & 3) != 0 {
                self.pc = pc;
                return Err(VmError::PcOutOfBounds {
                    cycle: cycles as usize,
                    pc,
                });
            }
            let pc_idx = ((pc - base_pc) >> 2) as usize;
            let Some(&instr) = instrs.get(pc_idx) else {
                self.pc = pc;
                return Err(VmError::PcOutOfBounds {
                    cycle: cycles as usize,
                    pc,
                });
            };

            match instr {
                Instr::Add { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize].wrapping_add(regs[rs2 as usize]);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sub { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize].wrapping_sub(regs[rs2 as usize]);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Xor { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] ^ regs[rs2 as usize];
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Or { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] | regs[rs2 as usize];
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::And { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] & regs[rs2 as usize];
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sll { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] << (regs[rs2 as usize] & 31);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Srl { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] >> (regs[rs2 as usize] & 31);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sra { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] =
                            ((regs[rs1 as usize] as i32) >> (regs[rs2 as usize] & 31)) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Slt { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] =
                            ((regs[rs1 as usize] as i32) < (regs[rs2 as usize] as i32)) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sltu { rd, rs1, rs2 } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = (regs[rs1 as usize] < regs[rs2 as usize]) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Addi { rd, rs1, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize].wrapping_add(imm as u32);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Xori { rd, rs1, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] ^ (imm as u32);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Ori { rd, rs1, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] | (imm as u32);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Andi { rd, rs1, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] & (imm as u32);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Slli { rd, rs1, shamt } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] << (shamt & 31);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Srli { rd, rs1, shamt } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize] >> (shamt & 31);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Srai { rd, rs1, shamt } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = ((regs[rs1 as usize] as i32) >> (shamt & 31)) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Slti { rd, rs1, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = ((regs[rs1 as usize] as i32) < imm) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sltiu { rd, rs1, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = (regs[rs1 as usize] < (imm as u32)) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Lui { rd, imm } => {
                    charge_gas!(1, alu_ops);
                    if rd != 0 {
                        regs[rd as usize] = imm as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Beq { rs1, rs2, offset } => {
                    charge_gas!(2, branch_ops);
                    if regs[rs1 as usize] == regs[rs2 as usize] {
                        pc = pc.wrapping_add(offset as u32);
                    } else {
                        pc = pc.wrapping_add(4);
                    }
                }
                Instr::Bne { rs1, rs2, offset } => {
                    charge_gas!(2, branch_ops);
                    if regs[rs1 as usize] != regs[rs2 as usize] {
                        pc = pc.wrapping_add(offset as u32);
                    } else {
                        pc = pc.wrapping_add(4);
                    }
                }
                Instr::Blt { rs1, rs2, offset } => {
                    charge_gas!(2, branch_ops);
                    if (regs[rs1 as usize] as i32) < (regs[rs2 as usize] as i32) {
                        pc = pc.wrapping_add(offset as u32);
                    } else {
                        pc = pc.wrapping_add(4);
                    }
                }
                Instr::Bge { rs1, rs2, offset } => {
                    charge_gas!(2, branch_ops);
                    if (regs[rs1 as usize] as i32) >= (regs[rs2 as usize] as i32) {
                        pc = pc.wrapping_add(offset as u32);
                    } else {
                        pc = pc.wrapping_add(4);
                    }
                }
                Instr::Bltu { rs1, rs2, offset } => {
                    charge_gas!(2, branch_ops);
                    if regs[rs1 as usize] < regs[rs2 as usize] {
                        pc = pc.wrapping_add(offset as u32);
                    } else {
                        pc = pc.wrapping_add(4);
                    }
                }
                Instr::Bgeu { rs1, rs2, offset } => {
                    charge_gas!(2, branch_ops);
                    if regs[rs1 as usize] >= regs[rs2 as usize] {
                        pc = pc.wrapping_add(offset as u32);
                    } else {
                        pc = pc.wrapping_add(4);
                    }
                }
                Instr::Jal { rd, offset } => {
                    charge_gas!(2, branch_ops);
                    let link = pc.wrapping_add(4);
                    if rd != 0 {
                        regs[rd as usize] = link;
                    }
                    pc = pc.wrapping_add(offset as u32);
                }
                Instr::Jalr { rd, rs1, offset } => {
                    charge_gas!(2, branch_ops);
                    let target = regs[rs1 as usize].wrapping_add(offset as u32) & !1;
                    let link = pc.wrapping_add(4);
                    if rd != 0 {
                        regs[rd as usize] = link;
                    }
                    pc = target;
                }
                Instr::Lw { rd, rs1, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if (addr & 3) != 0 || addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(&word) = ram.get(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    if rd != 0 {
                        regs[rd as usize] = word;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sw { rs1, rs2, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if (addr & 3) != 0 || addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(slot) = ram.get_mut(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    *slot = regs[rs2 as usize];
                    pc = pc.wrapping_add(4);
                }
                Instr::Lb { rd, rs1, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(&word) = ram.get(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    let byte = ((word >> ((addr & 3) * 8)) & 0xff) as u8;
                    if rd != 0 {
                        regs[rd as usize] = (byte as i8) as i32 as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Lbu { rd, rs1, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(&word) = ram.get(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    let byte = ((word >> ((addr & 3) * 8)) & 0xff) as u8;
                    if rd != 0 {
                        regs[rd as usize] = byte as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Lh { rd, rs1, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if (addr & 1) != 0 || addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(&word) = ram.get(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    let half = ((word >> ((addr & 2) * 8)) & 0xffff) as u16;
                    if rd != 0 {
                        regs[rd as usize] = (half as i16) as i32 as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Lhu { rd, rs1, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if (addr & 1) != 0 || addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(&word) = ram.get(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    let half = ((word >> ((addr & 2) * 8)) & 0xffff) as u16;
                    if rd != 0 {
                        regs[rd as usize] = half as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Sb { rs1, rs2, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(slot) = ram.get_mut(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    let shift = (addr & 3) * 8;
                    let mask = 0xffu32 << shift;
                    *slot = (*slot & !mask) | ((regs[rs2 as usize] & 0xff) << shift);
                    pc = pc.wrapping_add(4);
                }
                Instr::Sh { rs1, rs2, offset } => {
                    charge_gas!(3, ram_ops);
                    let addr = regs[rs1 as usize].wrapping_add(offset as u32);
                    if (addr & 1) != 0 || addr < ram_base {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    }
                    let wi = ((addr - ram_base) >> 2) as usize;
                    let Some(slot) = ram.get_mut(wi) else {
                        self.pc = pc;
                        return Err(VmError::InvalidRamAccess {
                            cycle: (cycles - 1) as usize,
                            addr,
                        });
                    };
                    let shift = (addr & 2) * 8;
                    let mask = 0xffffu32 << shift;
                    *slot = (*slot & !mask) | ((regs[rs2 as usize] & 0xffff) << shift);
                    pc = pc.wrapping_add(4);
                }
                Instr::Mul { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        regs[rd as usize] = regs[rs1 as usize].wrapping_mul(regs[rs2 as usize]);
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Mulh { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let p = (regs[rs1 as usize] as i32 as i64)
                            .wrapping_mul(regs[rs2 as usize] as i32 as i64);
                        regs[rd as usize] = ((p as u64) >> 32) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Mulhsu { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let p = (regs[rs1 as usize] as i32 as i128)
                            .wrapping_mul(regs[rs2 as usize] as u64 as i128);
                        regs[rd as usize] = ((p as u128) >> 32) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Mulhu { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let p = (regs[rs1 as usize] as u64).wrapping_mul(regs[rs2 as usize] as u64);
                        regs[rd as usize] = (p >> 32) as u32;
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Div { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let a = regs[rs1 as usize] as i32;
                        let b = regs[rs2 as usize] as i32;
                        regs[rd as usize] = if b == 0 {
                            u32::MAX
                        } else if a == i32::MIN && b == -1 {
                            i32::MIN as u32
                        } else {
                            a.wrapping_div(b) as u32
                        };
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Divu { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let a = regs[rs1 as usize];
                        let b = regs[rs2 as usize];
                        regs[rd as usize] = if b == 0 { u32::MAX } else { a / b };
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Rem { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let a = regs[rs1 as usize] as i32;
                        let b = regs[rs2 as usize] as i32;
                        regs[rd as usize] = if b == 0 {
                            regs[rs1 as usize]
                        } else if a == i32::MIN && b == -1 {
                            0
                        } else {
                            a.wrapping_rem(b) as u32
                        };
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Remu { rd, rs1, rs2 } => {
                    charge_gas!(3, muldiv_ops);
                    if rd != 0 {
                        let a = regs[rs1 as usize];
                        let b = regs[rs2 as usize];
                        regs[rd as usize] = if b == 0 { a } else { a % b };
                    }
                    pc = pc.wrapping_add(4);
                }
                Instr::Halt => {
                    cycles += 1;
                    self.pc = pc;
                    return Ok(FastRunResult {
                        cycles,
                        gas_used,
                        alu_gas: alu_ops,
                        branch_gas: branch_ops * 2,
                        ram_gas: ram_ops * 3,
                        muldiv_gas: muldiv_ops * 3,
                        halted: true,
                        out_of_gas: false,
                    });
                }
            }
        }

        self.pc = pc;
        Ok(FastRunResult {
            cycles,
            gas_used,
            alu_gas: alu_ops,
            branch_gas: branch_ops * 2,
            ram_gas: ram_ops * 3,
            muldiv_gas: muldiv_ops * 3,
            halted: false,
            out_of_gas: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::simulate;

    #[test]
    fn fast_machine_matches_simulate_all_opcodes() {
        let prog = Program::new(vec![
            Instr::Lui { rd: 1, imm: 0x1000 },
            Instr::Addi { rd: 2, rs1: 0, imm: 42 },
            Instr::Addi { rd: 3, rs1: 0, imm: -5 },
            Instr::Add { rd: 4, rs1: 2, rs2: 3 },
            Instr::Sub { rd: 5, rs1: 2, rs2: 3 },
            Instr::Xor { rd: 6, rs1: 2, rs2: 5 },
            Instr::Or { rd: 7, rs1: 2, rs2: 5 },
            Instr::And { rd: 8, rs1: 2, rs2: 5 },
            Instr::Slli { rd: 9, rs1: 2, shamt: 3 },
            Instr::Srli { rd: 10, rs1: 9, shamt: 2 },
            Instr::Srai { rd: 11, rs1: 3, shamt: 1 },
            Instr::Addi { rd: 12, rs1: 0, imm: 2 },
            Instr::Sll { rd: 13, rs1: 2, rs2: 12 },
            Instr::Srl { rd: 14, rs1: 13, rs2: 12 },
            Instr::Sra { rd: 15, rs1: 3, rs2: 12 },
            Instr::Slt { rd: 16, rs1: 3, rs2: 2 },
            Instr::Sltu { rd: 17, rs1: 3, rs2: 2 },
            Instr::Slti { rd: 18, rs1: 3, imm: 0 },
            Instr::Sltiu { rd: 19, rs1: 2, imm: 100 },
            Instr::Xori { rd: 20, rs1: 2, imm: 0xff },
            Instr::Ori { rd: 21, rs1: 2, imm: 0x100 },
            Instr::Andi { rd: 22, rs1: 2, imm: 0x0f },
            Instr::Sw { rs1: 1, rs2: 4, offset: 0 },
            Instr::Sb { rs1: 1, rs2: 3, offset: 5 },
            Instr::Sh { rs1: 1, rs2: 2, offset: 6 },
            Instr::Lb { rd: 23, rs1: 1, offset: 5 },
            Instr::Lbu { rd: 24, rs1: 1, offset: 5 },
            Instr::Lh { rd: 25, rs1: 1, offset: 6 },
            Instr::Lhu { rd: 26, rs1: 1, offset: 6 },
            Instr::Lw { rd: 27, rs1: 1, offset: 4 },
            Instr::Beq { rs1: 23, rs2: 3, offset: 8 },
            Instr::Addi { rd: 28, rs1: 0, imm: 99 },
            Instr::Bne { rs1: 24, rs2: 3, offset: 8 },
            Instr::Addi { rd: 28, rs1: 0, imm: 99 },
            Instr::Blt { rs1: 3, rs2: 2, offset: 8 },
            Instr::Addi { rd: 28, rs1: 0, imm: 99 },
            Instr::Bge { rs1: 2, rs2: 3, offset: 8 },
            Instr::Addi { rd: 28, rs1: 0, imm: 99 },
            Instr::Bltu { rs1: 2, rs2: 3, offset: 8 },
            Instr::Addi { rd: 28, rs1: 0, imm: 99 },
            Instr::Bgeu { rs1: 3, rs2: 2, offset: 8 },
            Instr::Addi { rd: 28, rs1: 0, imm: 99 },
            Instr::Jal { rd: 29, offset: 8 },
            Instr::Halt,
            Instr::Addi { rd: 30, rs1: 0, imm: 0xad }, // 0xb0 -> cleared low bit
            Instr::Jalr { rd: 31, rs1: 30, offset: 0 },
        ])
        .unwrap();

        let pub_ram = vec![(0x1000, 0), (0x1004, 0x1122_3344)];
        let (stmt, _) = simulate(&prog, 64, [0u32; 32], pub_ram.clone(), 0x2000, &[], u32::MAX)
            .expect("simulate");

        let mut vm = FastMachine::new(0x1000, 0x1000);
        vm.pc = prog.entry_pc;
        for &(addr, val) in &pub_ram {
            vm.write_u32(addr, val).unwrap();
        }
        let res = vm.run_until_halt(&prog, 64).unwrap();
        assert!(res.halted);
        assert!(!res.out_of_gas);
        assert_eq!(res.alu_gas + res.branch_gas + res.ram_gas, res.gas_used);
        assert_eq!(res.gas_used, stmt.expected_gas_used as u64);
        assert_eq!(vm.regs, stmt.expected_final_regs);
        for &(addr, expected) in &stmt.expected_public_final_ram {
            assert_eq!(vm.read_u32(addr).unwrap(), expected);
        }
    }

    #[test]
    fn fast_machine_gas_breakdown_and_oog_matches_simulate() {
        let prog = Program::new(vec![
            Instr::Lui { rd: 1, imm: 0x1000 },          // 1g ALU
            Instr::Addi { rd: 2, rs1: 0, imm: 7 },      // 1g ALU
            Instr::Sw { rs1: 1, rs2: 2, offset: 0 },    // 3g RAM
            Instr::Lw { rd: 3, rs1: 1, offset: 0 },     // 3g RAM
            Instr::Beq { rs1: 2, rs2: 3, offset: 8 },   // 2g branch (taken)
            Instr::Addi { rd: 4, rs1: 0, imm: 99 },     // skipped
            Instr::Halt,                                // 0g
        ])
        .unwrap();
        let init_ram = vec![(0x1000, 0)];

        // Full run: 1+1+3+3+2 = 10 gas (ALU=2, branch=2, RAM=6).
        let (full_stmt, _) =
            simulate(&prog, 16, [0u32; 32], init_ram.clone(), 0x2000, &[], 100).unwrap();
        let mut vm = FastMachine::new(0x1000, 0x1000);
        vm.pc = prog.entry_pc;
        vm.write_u32(0x1000, 0).unwrap();
        let full = vm.run_until_halt_with_gas(&prog, 16, 100).unwrap();
        assert!(full.halted && !full.out_of_gas);
        assert_eq!(full.gas_used, full_stmt.expected_gas_used as u64);
        assert_eq!(full.gas_used, 10);
        assert_eq!((full.alu_gas, full.branch_gas, full.ram_gas), (2, 2, 6));

        // Tight limit=6: executes LUI (1) + ADDI (1) + SW (3) = 5, stops before LW (3).
        let (oog_stmt, _) =
            simulate(&prog, 16, [0u32; 32], init_ram, 0x2000, &[], 6).unwrap();
        let mut vm2 = FastMachine::new(0x1000, 0x1000);
        vm2.pc = prog.entry_pc;
        vm2.write_u32(0x1000, 0).unwrap();
        let oog = vm2.run_until_halt_with_gas(&prog, 16, 6).unwrap();
        assert!(oog.halted && oog.out_of_gas);
        assert_eq!(oog.gas_used, oog_stmt.expected_gas_used as u64);
        assert_eq!(oog.gas_used, 5);
        assert_eq!((oog.alu_gas, oog.branch_gas, oog.ram_gas), (2, 0, 3));
        assert_eq!(oog.alu_gas + oog.branch_gas + oog.ram_gas, oog.gas_used);
        assert_eq!(vm2.regs, oog_stmt.expected_final_regs);
        assert_eq!(vm2.read_u32(0x1000).unwrap(), 7);
    }
}
