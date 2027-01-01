//! End-to-end live verification of the resident WebGPU Ligerito prover.
//!
//! Compares `WebGpuProver` against the CPU reference prover (`prove_with_transcript`
//! and `prove_with_evaluations`) and verifies every generated proof with the
//! standard verifier. Skips cleanly if no WebGPU adapter is available.

#![cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]

use core::marker::PhantomData;

use ligerito::{
    hardcoded_config_12, hardcoded_config_12_verifier, hardcoded_config_16,
    hardcoded_config_16_verifier, prove_with_evaluations, prove_with_transcript,
    verify_with_evaluations, verify_with_transcript, Blake3Transcript, EvalClaim,
    FinalizedLigeritoProof, GpuError, WebGpuProver,
};
use ligerito_binary_fields::{BinaryElem128, BinaryElem32, BinaryFieldElement};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn assert_proofs_bit_identical<T, U>(
    gpu: &FinalizedLigeritoProof<T, U>,
    cpu: &FinalizedLigeritoProof<T, U>,
) where
    T: BinaryFieldElement + core::fmt::Debug + PartialEq,
    U: BinaryFieldElement + core::fmt::Debug + PartialEq,
{
    assert_eq!(
        gpu.initial_ligero_cm.root.root,
        cpu.initial_ligero_cm.root.root,
        "initial commitment root mismatch"
    );
    assert_eq!(
        gpu.initial_ligero_proof.opened_rows,
        cpu.initial_ligero_proof.opened_rows,
        "initial opened rows mismatch"
    );
    assert_eq!(
        gpu.initial_ligero_proof.merkle_proof.siblings,
        cpu.initial_ligero_proof.merkle_proof.siblings,
        "initial merkle proof mismatch"
    );
    assert_eq!(
        gpu.recursive_commitments.len(),
        cpu.recursive_commitments.len()
    );
    for (i, (g, c)) in gpu
        .recursive_commitments
        .iter()
        .zip(&cpu.recursive_commitments)
        .enumerate()
    {
        assert_eq!(g.root.root, c.root.root, "recursive commitment {i} mismatch");
    }
    assert_eq!(gpu.recursive_proofs.len(), cpu.recursive_proofs.len());
    for (i, (g, c)) in gpu
        .recursive_proofs
        .iter()
        .zip(&cpu.recursive_proofs)
        .enumerate()
    {
        assert_eq!(g.opened_rows, c.opened_rows, "recursive rows {i} mismatch");
        assert_eq!(
            g.merkle_proof.siblings, c.merkle_proof.siblings,
            "recursive merkle proof {i} mismatch"
        );
    }
    assert_eq!(
        gpu.final_ligero_proof.yr, cpu.final_ligero_proof.yr,
        "final yr mismatch"
    );
    assert_eq!(
        gpu.final_ligero_proof.opened_rows,
        cpu.final_ligero_proof.opened_rows,
        "final opened rows mismatch"
    );
    assert_eq!(
        gpu.final_ligero_proof.merkle_proof.siblings,
        cpu.final_ligero_proof.merkle_proof.siblings,
        "final merkle proof mismatch"
    );
    assert_eq!(
        gpu.sumcheck_transcript.transcript,
        cpu.sumcheck_transcript.transcript,
        "sumcheck transcript mismatch"
    );
    assert_eq!(
        gpu.eval_rounds.len(),
        cpu.eval_rounds.len(),
        "eval_rounds length mismatch"
    );
    for (i, (g, c)) in gpu.eval_rounds.iter().zip(&cpu.eval_rounds).enumerate() {
        assert_eq!(
            (g.s0, g.s1, g.s2),
            (c.s0, c.s1, c.s2),
            "eval round {i} mismatch"
        );
    }
}

#[test]
fn webgpu_prover_matches_cpu_bit_exact_config_12_and_16() {
    let prover = match WebGpuProver::new() {
        Ok(p) => p,
        Err(GpuError::NoAdapter) => {
            eprintln!("skipping WebGPU prover test: no WebGPU adapter available");
            return;
        }
        Err(e) => panic!("unexpected WebGPU prover init error: {e}"),
    };

    let mut rng = ChaCha20Rng::seed_from_u64(0x690_0006);

    // 1. Config 12 (T = BinaryElem32, U = BinaryElem128)
    let cfg12 = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
    let vcfg12 = hardcoded_config_12_verifier();
    let poly12: Vec<BinaryElem32> = (0..(1 << 12))
        .map(|_| BinaryElem32::from(rng.gen::<u32>()))
        .collect();

    let cpu_proof = prove_with_transcript(&cfg12, &poly12, Blake3Transcript::new(b"webgpu-prover-test")).unwrap();
    let gpu_proof = prover
        .prove_with_transcript(&cfg12, &poly12, Blake3Transcript::new(b"webgpu-prover-test"))
        .expect("gpu prove config 12");

    assert_proofs_bit_identical(&gpu_proof, &cpu_proof);
    assert!(verify_with_transcript(&vcfg12, &gpu_proof, Blake3Transcript::new(b"webgpu-prover-test")).unwrap());

    // 2. Config 12 with evaluation claims
    let claims = vec![
        EvalClaim {
            index: 0,
            value: poly12[0],
        },
        EvalClaim {
            index: 137,
            value: poly12[137],
        },
        EvalClaim {
            index: (1 << 12) - 1,
            value: poly12[(1 << 12) - 1],
        },
    ];
    let cpu_eval =
        prove_with_evaluations(&cfg12, &poly12, &claims, Blake3Transcript::new(b"webgpu-prover-test")).unwrap();
    let gpu_eval = prover
        .prove_with_evaluations(&cfg12, &poly12, &claims, Blake3Transcript::new(b"webgpu-prover-test"))
        .expect("gpu prove config 12 with eval claims");

    assert_proofs_bit_identical(&gpu_eval, &cpu_eval);
    assert!(verify_with_evaluations(&vcfg12, &gpu_eval, &claims, Blake3Transcript::new(b"webgpu-prover-test")).unwrap());

    // 3. Config 12 with T = BinaryElem128, U = BinaryElem128
    let cfg12_128 =
        hardcoded_config_12(PhantomData::<BinaryElem128>, PhantomData::<BinaryElem128>);
    let poly12_128: Vec<BinaryElem128> = (0..(1 << 12))
        .map(|_| BinaryElem128::from(rng.gen::<u128>()))
        .collect();
    let cpu_128 = prove_with_transcript(&cfg12_128, &poly12_128, Blake3Transcript::new(b"webgpu-prover-test")).unwrap();
    let gpu_128 = prover
        .prove_with_transcript(&cfg12_128, &poly12_128, Blake3Transcript::new(b"webgpu-prover-test"))
        .expect("gpu prove config 12 gf128");
    assert_proofs_bit_identical(&gpu_128, &cpu_128);
    assert!(verify_with_transcript(&vcfg12, &gpu_128, Blake3Transcript::new(b"webgpu-prover-test")).unwrap());

    // 4. Config 16 (T = BinaryElem32, U = BinaryElem128)
    let cfg16 = hardcoded_config_16(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
    let vcfg16 = hardcoded_config_16_verifier();
    let poly16: Vec<BinaryElem32> = (0..(1 << 16))
        .map(|_| BinaryElem32::from(rng.gen::<u32>()))
        .collect();

    let cpu16 = prove_with_transcript(&cfg16, &poly16, Blake3Transcript::new(b"webgpu-prover-test")).unwrap();
    let gpu16 = prover
        .prove_with_transcript(&cfg16, &poly16, Blake3Transcript::new(b"webgpu-prover-test"))
        .expect("gpu prove config 16");
    assert_proofs_bit_identical(&gpu16, &cpu16);
    assert!(verify_with_transcript(&vcfg16, &gpu16, Blake3Transcript::new(b"webgpu-prover-test")).unwrap());
}
