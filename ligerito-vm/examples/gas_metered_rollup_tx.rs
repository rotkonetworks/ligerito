//! Example 2: **Gas-Metered Rollup Transfer & Provable `OutOfGas` Revert** over `ligerito-vm`.
//!
//! Public RAM at `0x1000`: `[sender_bal, recipient_bal, treasury_bal, nonce]`.
//! Private advice at `0x2000`: `[amount]` (scrubbed from registers before halting).
//!
//! Demonstrates:
//! - Valid transfer + 12.5% (`>> 3`) treasury fee proved in `Fast` and `Hvzk` (`Release128`).
//! - Tight `gas_limit = 16` producing a provable `OutOfGas` trap where every `Sw` write is
//!   suppressed (atomic revert of ledger RAM).
//! - Negative forgery checks: tampering `expected_gas_used` or `expected_out_of_gas` fails verify.
//!
//! Run:
//!   cargo run --offline --release -p ligerito-vm --example gas_metered_rollup_tx

use std::time::Instant;

use ligerito_vm::{prove_vm, simulate, verify_vm, AdmissionPolicy, Instr, Program, ZkMode};

fn transfer_program() -> Program {
    Program::new(vec![
        Instr::Lui { rd: 1, imm: 0x1000 },            // 0x00: public ledger base
        Instr::Lui { rd: 2, imm: 0x2000 },            // 0x04: private advice base
        Instr::Lw { rd: 3, rs1: 1, offset: 0 },       // 0x08: sender_bal
        Instr::Lw { rd: 4, rs1: 2, offset: 0 },       // 0x0c: private amount
        Instr::Bltu { rs1: 3, rs2: 4, offset: 56 },   // 0x10: insufficient funds -> 0x48
        Instr::Lw { rd: 5, rs1: 1, offset: 4 },       // 0x14: recipient_bal
        Instr::Lw { rd: 6, rs1: 1, offset: 8 },       // 0x18: treasury_bal
        Instr::Lw { rd: 7, rs1: 1, offset: 12 },      // 0x1c: nonce
        Instr::Srli { rd: 8, rs1: 4, shamt: 3 },      // 0x20: fee = amount / 8
        Instr::Sub { rd: 9, rs1: 4, rs2: 8 },         // 0x24: net = amount - fee
        Instr::Sub { rd: 3, rs1: 3, rs2: 4 },         // 0x28: sender -= amount
        Instr::Add { rd: 5, rs1: 5, rs2: 9 },         // 0x2c: recipient += net
        Instr::Add { rd: 6, rs1: 6, rs2: 8 },         // 0x30: treasury += fee
        Instr::Addi { rd: 7, rs1: 7, imm: 1 },        // 0x34: nonce += 1
        Instr::Sw { rs1: 1, rs2: 3, offset: 0 },      // 0x38
        Instr::Sw { rs1: 1, rs2: 5, offset: 4 },      // 0x3c
        Instr::Sw { rs1: 1, rs2: 6, offset: 8 },      // 0x40
        Instr::Sw { rs1: 1, rs2: 7, offset: 12 },     // 0x44
        // Scrub private transfer registers before halting so HVZK leaks nothing.
        Instr::Add { rd: 4, rs1: 0, rs2: 0 },         // 0x48
        Instr::Add { rd: 8, rs1: 0, rs2: 0 },         // 0x4c
        Instr::Add { rd: 9, rs1: 0, rs2: 0 },         // 0x50
        Instr::Halt,                                  // 0x54
    ])
    .unwrap()
}

fn main() {
    let prog = transfer_program();
    let pub_init = vec![
        (0x1000, 1000), // sender
        (0x1004, 250),  // recipient
        (0x1008, 50),   // treasury
        (0x100c, 7),    // nonce
    ];
    let private_amount = [200u32];

    // 1. Valid transfer under generous gas limit.
    let (stmt_ok, _) = simulate(
        &prog,
        32,
        [0u32; 32],
        pub_init.clone(),
        0x2000,
        &private_amount,
        100,
    )
    .expect("simulate valid tx");
    assert_eq!(stmt_ok.expected_gas_used, 40);
    assert!(!stmt_ok.expected_out_of_gas);
    assert_eq!(
        stmt_ok.expected_public_final_ram,
        vec![(0x1000, 800), (0x1004, 425), (0x1008, 75), (0x100c, 8)]
    );

    let mut hvzk_proof_ok = None;
    for mode in [ZkMode::Fast, ZkMode::Hvzk] {
        let t0 = Instant::now();
        let proof = prove_vm(
            &prog,
            &stmt_ok,
            &private_amount,
            mode,
            AdmissionPolicy::Release128,
            12,
        )
        .expect("prove valid tx");
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let ok = verify_vm(&prog, &stmt_ok, &proof, AdmissionPolicy::Release128).unwrap();
        let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[valid-tx {mode:?}] gas={}/100 oog=false ledger={:?} prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok={ok}",
            stmt_ok.expected_gas_used,
            stmt_ok.expected_public_final_ram,
            proof.approx_byte_size() as f64 / 1024.0
        );
        assert!(ok);
        if mode == ZkMode::Hvzk {
            hvzk_proof_ok = Some(proof);
        }
    }

    // 2. Provable OutOfGas revert (gas_limit = 16): ledger RAM stays completely unchanged.
    let (stmt_oog, _) = simulate(&prog, 32, [0u32; 32], pub_init.clone(), 0x2000, &private_amount, 16)
        .expect("simulate OOG tx");
    assert_eq!(stmt_oog.expected_gas_used, 16);
    assert!(stmt_oog.expected_out_of_gas);
    assert_eq!(stmt_oog.expected_public_final_ram, pub_init);

    let t0 = Instant::now();
    let proof_oog = prove_vm(
        &prog,
        &stmt_oog,
        &private_amount,
        ZkMode::Hvzk,
        AdmissionPolicy::Release128,
        12,
    )
    .expect("prove OOG tx");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let ok_oog = verify_vm(&prog, &stmt_oog, &proof_oog, AdmissionPolicy::Release128).unwrap();
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[oog-revert Hvzk] gas={}/16 oog=true ledger={:?} prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB ok={ok_oog}",
        stmt_oog.expected_gas_used,
        stmt_oog.expected_public_final_ram,
        proof_oog.approx_byte_size() as f64 / 1024.0
    );
    assert!(ok_oog);

    // 3. Negative forgery checks against the valid HVZK proof.
    let valid_proof = hvzk_proof_ok.unwrap();
    let mut forged_gas = stmt_ok.clone();
    forged_gas.expected_gas_used = 39;
    assert!(!verify_vm(&prog, &forged_gas, &valid_proof, AdmissionPolicy::Release128).unwrap());

    let mut forged_oog = stmt_ok.clone();
    forged_oog.expected_out_of_gas = true;
    assert!(!verify_vm(&prog, &forged_oog, &valid_proof, AdmissionPolicy::Release128).unwrap());
    println!("[forgery-checks] under-reported gas & fake OOG both rejected by verify_vm");
}
