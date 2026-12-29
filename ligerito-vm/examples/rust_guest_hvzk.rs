//! Example 1: **Compiled `#![no_std]` Rust RV32I Guest ELF32** proved in HVZK under `Release128`.
//!
//! Loads `ligerito-vm/guest` (building it offline via `-Z build-std=core` if missing), then proves:
//! 1. **Normal execution** (`gas_limit = 200`): verifies checksum `a0 = 33426`, `gas_used = 101`.
//! 2. **Deterministic `OutOfGas` trap** (`gas_limit = 50`): proves the guest ran out of gas cleanly
//!    with `gas_used = 50` and `out_of_gas = true` — zero modifications to the Rust guest binary!
//!
//! Run:
//!   cargo run --offline --release -p ligerito-vm --example rust_guest_hvzk

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use ligerito_vm::{prove_vm, simulate, verify_vm, AdmissionPolicy, Program, ZkMode};

fn load_or_build_guest_elf() -> Vec<u8> {
    let guest_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/guest");
    let elf_path = guest_dir.join("target/riscv32i-unknown-none-elf/release/ligerito-vm-guest");
    if !elf_path.exists() {
        eprintln!("[rust_guest_hvzk] building guest ELF offline in {}", guest_dir.display());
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
            .expect("failed to invoke cargo for RV32I guest build");
        assert!(status.success(), "RV32I guest ELF build failed");
    }
    std::fs::read(&elf_path).expect("failed to read compiled RV32I guest ELF")
}

fn main() {
    let elf_bytes = load_or_build_guest_elf();
    let (prog, init_ram) = Program::from_elf_with_ram(&elf_bytes).expect("parse guest ELF32");
    println!(
        "Loaded RV32I ELF32: {} bytes, {} instructions, base={:#x}, entry={:#x}, init_ram_words={}",
        elf_bytes.len(),
        prog.instrs.len(),
        prog.base_pc,
        prog.entry_pc,
        init_ram.len()
    );

    // Private advice + stack region: 64 words at [0x0020_0000, 0x0020_0100).
    // Advice bytes: byte 0 = 0xfb (-5 signed), byte 1 = 0x7a (122 unsigned).
    let mut advice = vec![0u32; 64];
    advice[0] = 0x0000_7afb;

    for (label, gas_limit) in [("full-run", 200u32), ("out-of-gas", 50u32)] {
        let (stmt, _trace) = simulate(
            &prog,
            128,
            [0u32; 32],
            init_ram.clone(),
            0x0020_0000,
            &advice,
            gas_limit,
        )
        .expect("simulate guest");

        let t0 = Instant::now();
        let proof = prove_vm(
            &prog,
            &stmt,
            &advice,
            ZkMode::Hvzk,
            AdmissionPolicy::Release128,
            12,
        )
        .expect("prove guest");
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let ok = verify_vm(&prog, &stmt, &proof, AdmissionPolicy::Release128).expect("verify guest");
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "[{label}] limit={gas_limit} gas_used={} oog={} a0={} log=({},{}) Q={} prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok={ok}",
            stmt.expected_gas_used,
            stmt.expected_out_of_gas,
            stmt.expected_final_regs[10],
            proof.log1,
            proof.log2,
            proof.queries,
            proof.approx_byte_size() as f64 / 1024.0
        );
        assert!(ok);
    }
}
