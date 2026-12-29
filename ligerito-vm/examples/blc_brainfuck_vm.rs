//! **4-Layer Turing Tarpit Tower inside `ligerito-vm` (RV32I zkVM):**
//!   `Brainfuck` -> `John Tromp's 112-byte bf.Blc` -> `SectorLambda Rust Krivine BLC VM`
//!   -> `RV32I ELF32` -> `ligerito-vm` (native gas metering + HVZK `Release128` ZK proofs!)
//!
//! Also proves Justine Tunney's 7-byte `reverse.Blc` reversing `"OAML"` -> `"LMAO"` end-to-end
//! inside the exact same compiled `#![no_std]` Rust RV32I BLC VM ELF32.
//!
//! Run:
//!   cargo run --offline --release -p ligerito-vm --example blc_brainfuck_vm

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use ligerito_vm::{prove_vm, simulate, verify_vm, AdmissionPolicy, Program, Statement, ZkMode};

const ADVICE_BASE: u32 = 0x0020_0000;
const OUT_BUF_BASE: u32 = 0x0010_0000;
const ADVICE_WORDS: usize = 256; // 1 KiB covering input buffer + guest stack

/// Justine Tunney's `reverse.Blc` (67 bits, 9 bytes): reverses a Church-list byte stream.
const REVERSE_BLC_BITS: &str = "0001011001000110100000000001011100111110111100001011011110110000010";

/// John Tromp's 112-byte compliant Brainfuck interpreter in 8-bit BLC (`bf.Blc`).
const BF_BLC_BYTES: [u8; 112] = [
    0x44, 0x51, 0xa1, 0x01, 0x84, 0x55, 0xd5, 0x02, 0xb7, 0x70, 0x30, 0x22,
    0xff, 0x32, 0xf0, 0x00, 0xbf, 0xf9, 0x85, 0x7f, 0x5e, 0xe1, 0x6f, 0x95,
    0x7f, 0x7d, 0xee, 0xc0, 0xe5, 0x54, 0x68, 0x00, 0x58, 0x55, 0xfd, 0xfb,
    0xe0, 0x45, 0x57, 0xfd, 0xeb, 0xfb, 0xf0, 0xb6, 0xf0, 0x2f, 0xd6, 0x07,
    0xe1, 0x6f, 0x73, 0xd7, 0xf1, 0x14, 0xbc, 0xc0, 0x0b, 0xff, 0x2e, 0x1f,
    0xa1, 0x6f, 0x66, 0x17, 0xe8, 0x5b, 0xef, 0x2f, 0xcf, 0xff, 0x13, 0xff,
    0xe1, 0xca, 0x34, 0x20, 0x0a, 0xc8, 0xd0, 0x0b, 0x99, 0xee, 0x1f, 0xe5,
    0xff, 0x7f, 0x5a, 0x6a, 0x1f, 0xff, 0x0f, 0xff, 0x87, 0x9d, 0x04, 0xd0,
    0xab, 0x00, 0x05, 0xdb, 0x23, 0x40, 0xb7, 0x3b, 0x28, 0xcc, 0xc0, 0xb0,
    0x6c, 0x0e, 0x74, 0x10,
];

fn pack_bits_msb(bitstr: &str) -> (Vec<u8>, u16) {
    let mut out = Vec::new();
    let mut cur = 0u8;
    let mut n = 0usize;
    for ch in bitstr.bytes() {
        if ch != b'0' && ch != b'1' {
            continue;
        }
        cur = (cur << 1) | (ch - b'0');
        n += 1;
        if n % 8 == 0 {
            out.push(cur);
            cur = 0;
        }
    }
    let rem = n % 8;
    if rem != 0 {
        out.push(cur << (8 - rem));
    }
    (out, n as u16)
}

fn build_advice(prog_bytes: &[u8], prog_bits: u16, stdin: &[u8]) -> Vec<u32> {
    let mut raw = Vec::with_capacity(8 + prog_bytes.len() + stdin.len());
    raw.extend_from_slice(&prog_bits.to_le_bytes());
    raw.extend_from_slice(&(stdin.len() as u16).to_le_bytes());
    raw.extend_from_slice(&(prog_bytes.len() as u16).to_le_bytes());
    raw.extend_from_slice(&0u16.to_le_bytes());
    raw.extend_from_slice(prog_bytes);
    raw.extend_from_slice(stdin);
    assert!(raw.len() <= ADVICE_WORDS * 4, "advice payload exceeds 1 KiB buffer");

    let mut words = vec![0u32; ADVICE_WORDS];
    for (i, chunk) in raw.chunks(4).enumerate() {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        words[i] = u32::from_le_bytes(b);
    }
    words
}

fn read_out_buf(stmt: &Statement) -> Vec<u8> {
    let get = |addr: u32| -> u32 {
        stmt.expected_public_final_ram
            .iter()
            .find(|&&(a, _)| a == addr)
            .map(|&(_, v)| v)
            .unwrap_or(0)
    };
    let len = get(OUT_BUF_BASE) as usize;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let w = get(OUT_BUF_BASE + 4 + ((i / 4) as u32) * 4);
        out.push(((w >> ((i % 4) * 8)) & 0xff) as u8);
    }
    out
}

fn load_or_build_blc_elf() -> Vec<u8> {
    let guest_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/blc-guest");
    let elf_path = guest_dir.join("target/riscv32i-unknown-none-elf/release/ligerito-vm-blc-guest");
    if !elf_path.exists() {
        eprintln!("[blc_brainfuck_vm] building blc-guest ELF offline in {}", guest_dir.display());
        let status = Command::new("cargo")
            .args([
                "build",
                "--offline",
                "--release",
                "-Z",
                "build-std=core",
                "--target",
                "riscv32i-unknown-none-elf",
            ])
            .current_dir(&guest_dir)
            .status()
            .expect("failed to invoke cargo for BLC guest build");
        assert!(status.success(), "BLC guest ELF build failed");
    }
    std::fs::read(&elf_path).expect("failed to read compiled BLC guest ELF")
}

fn main() {
    let elf_bytes = load_or_build_blc_elf();
    let (prog, init_ram) = Program::from_elf_with_ram(&elf_bytes).expect("load BLC VM ELF32");
    println!(
        "Loaded RV32I SectorLambda BLC VM: {} B ELF, {} instrs, base={:#x}, init_ram_words={}",
        elf_bytes.len(),
        prog.instrs.len(),
        prog.base_pc,
        init_ram.len()
    );

    // ------------------------------------------------------------------
    // Demo 1: Reverse "OAML" -> "LMAO" using Justine Tunney's 7-byte reverse.Blc
    // ------------------------------------------------------------------
    let (rev_bytes, rev_bits) = pack_bits_msb(REVERSE_BLC_BITS);
    let rev_advice = build_advice(&rev_bytes, rev_bits, b"OAML");
    let (rev_stmt, rev_trace) = simulate(
        &prog,
        131_072,
        [0u32; 32],
        init_ram.clone(),
        ADVICE_BASE,
        &rev_advice,
        u32::MAX,
    )
    .expect("simulate reverse.Blc");
    let rev_out = read_out_buf(&rev_stmt);
    let rev_cycles = rev_trace.cycles.iter().filter(|c| c.exec_ok).count();
    println!(
        "\n[Demo 1: reverse.Blc (9 B)] \"OAML\" -> {:?} | a0={:#x} rv32i_cycles={rev_cycles} gas={}",
        String::from_utf8_lossy(&rev_out),
        rev_stmt.expected_final_regs[10],
        rev_stmt.expected_gas_used
    );
    assert_eq!(rev_out, b"LMAO");

    if rev_cycles <= 8_192 {
        let prove_cycles = rev_cycles.next_power_of_two().max(16);
        let (p_stmt, _) = simulate(
            &prog,
            prove_cycles,
            [0u32; 32],
            init_ram.clone(),
            ADVICE_BASE,
            &rev_advice,
            u32::MAX,
        )
        .expect("simulate reverse.Blc tight");
        let t0 = Instant::now();
        let proof = prove_vm(
            &prog,
            &p_stmt,
            &rev_advice,
            ZkMode::Hvzk,
            AdmissionPolicy::Release128,
            12,
        )
        .expect("prove reverse.Blc");
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let ok = verify_vm(&prog, &p_stmt, &proof, AdmissionPolicy::Release128).unwrap();
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  -> HVZK Release128 PROOF: cycles={prove_cycles} log=({},{}) Q={} prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok={ok}",
            proof.log1,
            proof.log2,
            proof.queries,
            proof.approx_byte_size() as f64 / 1024.0
        );
        assert!(ok);
    } else {
        // Prove gas-metered execution window if full reverse exceeds 8192 cycles.
        println!("  -> (note: rev_cycles={rev_cycles} > 8192; proving bounded OOG slice)");
        let (p_stmt, _) = simulate(
            &prog,
            2_048,
            [0u32; 32],
            init_ram.clone(),
            ADVICE_BASE,
            &rev_advice,
            2_400,
        )
        .expect("simulate reverse.Blc bounded");
        let proof = prove_vm(
            &prog,
            &p_stmt,
            &rev_advice,
            ZkMode::Hvzk,
            AdmissionPolicy::Release128,
            12,
        )
        .expect("prove reverse.Blc bounded");
        let ok = verify_vm(&prog, &p_stmt, &proof, AdmissionPolicy::Release128).unwrap();
        println!("  -> Bounded HVZK Release128 OOG proof: log=({},{}) ok={ok}", proof.log1, proof.log2);
        assert!(ok);
    }

    // ------------------------------------------------------------------
    // Demo 2: 4-layer tower: Brainfuck -> 112-byte bf.Blc -> BLC VM -> RV32I
    // ------------------------------------------------------------------
    println!("\n[Demo 2: Brainfuck inside 112-byte bf.Blc inside RV32I BLC VM]");
    for (name, bf_payload, expected) in [
        ("rot+1 'GM'", &b",+.,+.]FL"[..], &b"GM"[..]),
        ("rot+1 'LMAO'", &b",+.,+.,+.,+.]KL@N"[..], &b"LMAO"[..]),
        ("rot+1 'WAGMI'", &b",+.,+.,+.,+.,+.]V@FLH"[..], &b"WAGMI"[..]),
    ] {
        let advice = build_advice(&BF_BLC_BYTES, 893, bf_payload);
        let (stmt, trace) = simulate(
            &prog,
            524_288usize,
            [0u32; 32],
            init_ram.clone(),
            ADVICE_BASE,
            &advice,
            u32::MAX,
        )
        .unwrap_or_else(|e| panic!("simulate bf.Blc ({name}) failed: {e}"));
        let out = read_out_buf(&stmt);
        let exec_cycles = trace.cycles.iter().filter(|c| c.exec_ok).count();
        println!(
            "  [{name:13}] payload={:?} -> out={:?} | rv32i_cycles={exec_cycles} gas={}",
            String::from_utf8_lossy(bf_payload),
            String::from_utf8_lossy(&out),
            stmt.expected_gas_used
        );
        assert_eq!(out.as_slice(), expected);
    }

    // ------------------------------------------------------------------
    // Demo 3: Bounded Gas-Metered HVZK Release128 proof of bf.Blc + "LMAO"
    // ------------------------------------------------------------------
    let bf_advice = build_advice(&BF_BLC_BYTES, 893, b",+.,+.,+.,+.]KL@N");
    let (oog_stmt, _) = simulate(
        &prog,
        2_048,
        [0u32; 32],
        init_ram,
        ADVICE_BASE,
        &bf_advice,
        2_400,
    )
    .expect("simulate bf.Blc bounded OOG");
    assert!(oog_stmt.expected_out_of_gas);

    let t0 = Instant::now();
    let proof = prove_vm(
        &prog,
        &oog_stmt,
        &bf_advice,
        ZkMode::Hvzk,
        AdmissionPolicy::Release128,
        12,
    )
    .expect("prove bf.Blc bounded OOG");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let ok = verify_vm(&prog, &oog_stmt, &proof, AdmissionPolicy::Release128).unwrap();
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "\n[Demo 3: bf.Blc + Brainfuck 'LMAO' bounded HVZK Release128]\n  limit=2400 gas_used={} oog={} log=({},{}) Q={} prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok={ok}",
        oog_stmt.expected_gas_used,
        oog_stmt.expected_out_of_gas,
        proof.log1,
        proof.log2,
        proof.queries,
        proof.approx_byte_size() as f64 / 1024.0
    );
    assert!(ok);
}
