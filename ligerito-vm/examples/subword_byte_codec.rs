//! Example 3: **Relocated RV32I ELF32 Sub-Word Packet Codec** (`LB`/`LBU`/`LH`/`LHU`/`SB`/`SH`).
//!
//! Builds a relocated `ET_EXEC` ELF32 linked at `p_vaddr = 0x0001_0000` with entry at `0x0001_0008`,
//! exercising `AUIPC`, `JAL`/`JALR` function calls, and all 6 sub-word loads/stores to decode a
//! packed binary packet `[flags: u8, signed_adj: i8, value: u16]` from private advice RAM and
//! emit the updated packet to public RAM.
//!
//! Run:
//!   cargo run --offline --release -p ligerito-vm --example subword_byte_codec

use std::time::Instant;

use ligerito_vm::{
    encode_rv32i_word, prove_vm, simulate, verify_vm, AdmissionPolicy, Instr, Program, ZkMode,
};

fn build_relocated_elf(p_vaddr: u32, e_entry: u32, words: &[u32]) -> Vec<u8> {
    let ehdr_len = 52usize;
    let phdr_len = 32usize;
    let code_off = ehdr_len + phdr_len;
    let code_len = words.len() * 4;
    let mut out = vec![0u8; code_off + code_len];
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 1; // ELFCLASS32
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[24..28].copy_from_slice(&e_entry.to_le_bytes());
    out[28..32].copy_from_slice(&(ehdr_len as u32).to_le_bytes());
    out[40..42].copy_from_slice(&(ehdr_len as u16).to_le_bytes());
    out[42..44].copy_from_slice(&(phdr_len as u16).to_le_bytes());
    out[44..46].copy_from_slice(&1u16.to_le_bytes());

    let ph = &mut out[ehdr_len..ehdr_len + phdr_len];
    ph[0..4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    ph[4..8].copy_from_slice(&(code_off as u32).to_le_bytes());
    ph[8..12].copy_from_slice(&p_vaddr.to_le_bytes());
    ph[12..16].copy_from_slice(&p_vaddr.to_le_bytes());
    ph[16..20].copy_from_slice(&(code_len as u32).to_le_bytes());
    ph[20..24].copy_from_slice(&(code_len as u32).to_le_bytes());
    ph[24..28].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    ph[28..32].copy_from_slice(&4u32.to_le_bytes());

    for (i, &w) in words.iter().enumerate() {
        out[code_off + i * 4..code_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn main() {
    let words = vec![
        // 0x10000: apply_adj(a0=value, a1=signed_adj) -> a0
        encode_rv32i_word(Instr::Add { rd: 10, rs1: 10, rs2: 11 }).unwrap(),
        encode_rv32i_word(Instr::Jalr { rd: 0, rs1: 1, offset: 0 }).unwrap(),
        // 0x10008: _start
        0x0001_0000u32 | (5u32 << 7) | 0x17u32, // AUIPC x5, 0x10 -> 0x20008
        encode_rv32i_word(Instr::Lui { rd: 4, imm: 0x1000 }).unwrap(), // pub RAM base (preserve x1=ra!)
        encode_rv32i_word(Instr::Lui { rd: 2, imm: 0x2000 }).unwrap(),
        encode_rv32i_word(Instr::Lbu { rd: 3, rs1: 2, offset: 0 }).unwrap(), // flags=0x03
        encode_rv32i_word(Instr::Lb { rd: 11, rs1: 2, offset: 1 }).unwrap(), // adj=-5
        encode_rv32i_word(Instr::Lhu { rd: 10, rs1: 2, offset: 2 }).unwrap(), // value=0x8010
        encode_rv32i_word(Instr::Jal { rd: 1, offset: -32 }).unwrap(), // -> 0x10000
        encode_rv32i_word(Instr::Sb { rs1: 4, rs2: 3, offset: 0 }).unwrap(),
        encode_rv32i_word(Instr::Sb { rs1: 4, rs2: 11, offset: 1 }).unwrap(),
        encode_rv32i_word(Instr::Sh { rs1: 4, rs2: 10, offset: 2 }).unwrap(),
        encode_rv32i_word(Instr::Lh { rd: 12, rs1: 4, offset: 2 }).unwrap(), // -32757
        encode_rv32i_word(Instr::Halt).unwrap(),
    ];

    let elf = build_relocated_elf(0x0001_0000, 0x0001_0008, &words);
    let prog = Program::from_elf(&elf).expect("load relocated ELF32");

    // Packed private packet: flags=0x03, signed_adj=-5 (0xfb), value=0x8010.
    let packet = [0x8010_fb03u32];
    let (stmt, _) = simulate(&prog, 32, [0u32; 32], vec![(0x1000, 0)], 0x2000, &packet, 100)
        .expect("simulate packet codec");
    assert_eq!(stmt.expected_final_regs[5], 0x0002_0008); // AUIPC resolved at linked PC
    assert_eq!(stmt.expected_final_regs[10], 0x800b); // 0x8010 + (-5)
    assert_eq!(stmt.expected_final_regs[12], 0xffff_800b); // LH sign-extended
    assert_eq!(stmt.expected_public_final_ram, vec![(0x1000, 0x800b_fb03)]);

    let t0 = Instant::now();
    let proof = prove_vm(
        &prog,
        &stmt,
        &packet,
        ZkMode::Hvzk,
        AdmissionPolicy::Release128,
        12,
    )
    .expect("prove packet codec");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let ok = verify_vm(&prog, &stmt, &proof, AdmissionPolicy::Release128).unwrap();
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

    println!(
        "[subword-codec Hvzk] base={:#x} entry={:#x} out={:#010x} x12={:#010x} gas={} prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok={ok}",
        prog.base_pc,
        prog.entry_pc,
        stmt.expected_public_final_ram[0].1,
        stmt.expected_final_regs[12],
        stmt.expected_gas_used,
        proof.approx_byte_size() as f64 / 1024.0
    );
    assert!(ok);
}
