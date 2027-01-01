//! Live end-to-end WebGPU bit-exactness test for RV32IM zkVM proofs (`ligerito-vm`).

#![cfg(feature = "webgpu")]

use ligerito_vm::{
    prove_vm_bitz, prove_vm_bitz_webgpu, simulate, verify_vm_bitz, AdmissionPolicy, Instr, Program,
    WebGpuBitzPcs,
};

fn fib_program() -> Program {
    // Computes fib(5) = 5 in x2 (29 cycles total -> num_cycles = 32).
    Program::new(vec![
        Instr::Addi { rd: 1, rs1: 0, imm: 0 },     // 0x00: a = 0
        Instr::Addi { rd: 2, rs1: 0, imm: 1 },     // 0x04: b = 1
        Instr::Addi { rd: 3, rs1: 0, imm: 4 },     // 0x08: n = 4
        Instr::Beq { rs1: 3, rs2: 0, offset: 24 }, // 0x0c: if n==0 -> 0x24
        Instr::Add { rd: 4, rs1: 1, rs2: 2 },      // 0x10: tmp = a + b
        Instr::Add { rd: 1, rs1: 2, rs2: 0 },      // 0x14: a = b
        Instr::Add { rd: 2, rs1: 4, rs2: 0 },      // 0x18: b = tmp
        Instr::Addi { rd: 3, rs1: 3, imm: -1 },    // 0x1c: n -= 1
        Instr::Jal { rd: 0, offset: -20 },         // 0x20: -> 0x0c
        Instr::Halt,                               // 0x24
    ])
    .expect("valid fib program")
}

#[test]
fn webgpu_rv32im_zkvm_proof_matches_cpu_and_verifies() {
    let program = fib_program();
    let num_cycles = 32usize;
    let init_regs = [0u32; 32];
    let (stmt, trace) = simulate(
        &program,
        num_cycles,
        init_regs,
        Vec::new(),
        0,
        &[],
        u32::MAX,
    )
    .expect("simulate fib");
    assert_eq!(trace.final_regs[2], 5);

    let gpu_pcs = WebGpuBitzPcs::new().expect("WebGPU adapter required for live zkVM GPU test");

    let cpu_proof = prove_vm_bitz(&program, &stmt, AdmissionPolicy::Release128, 4)
        .expect("CPU zkVM proof");
    let gpu_proof = prove_vm_bitz_webgpu(&gpu_pcs, &program, &stmt, AdmissionPolicy::Release128, 4)
        .expect("WebGPU zkVM proof");

    // Bit-for-bit identical across both cm_1 (BitZ PCS + bucketed GKR) and cm_2 (memory checking)!
    assert_eq!(
        gpu_proof.cm1_proof.pcs.proof.initial_ligero_cm.root.root,
        cpu_proof.cm1_proof.pcs.proof.initial_ligero_cm.root.root
    );
    assert_eq!(
        gpu_proof.cm1_proof.pcs.grind_nonces,
        cpu_proof.cm1_proof.pcs.grind_nonces
    );
    assert_eq!(
        gpu_proof.cm1_proof.pcs.proof.sumcheck_transcript.transcript,
        cpu_proof.cm1_proof.pcs.proof.sumcheck_transcript.transcript
    );
    assert_eq!(
        gpu_proof.cm2_proof.proof.initial_ligero_cm.root.root,
        cpu_proof.cm2_proof.proof.initial_ligero_cm.root.root
    );
    assert_eq!(
        gpu_proof.cm2_proof.grind_nonces,
        cpu_proof.cm2_proof.grind_nonces
    );
    assert_eq!(
        gpu_proof.cm2_proof.proof.sumcheck_transcript.transcript,
        cpu_proof.cm2_proof.proof.sumcheck_transcript.transcript
    );
    assert_eq!(gpu_proof.if_col_claims, cpu_proof.if_col_claims);

    // Verified by standard CPU/WASM verifier.
    verify_vm_bitz(&program, &stmt, &gpu_proof, AdmissionPolicy::Release128)
        .expect("standard verifier must accept WebGPU zkVM proof");

    // Tampered output register rejected.
    let mut bad_stmt = stmt.clone();
    bad_stmt.expected_final_regs[2] = 6;
    assert!(verify_vm_bitz(&program, &bad_stmt, &gpu_proof, AdmissionPolicy::Release128).is_err());
}
