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
        Ok(p) => p.with_cpu_cutoff(0),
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

#[test]
fn webgpu_post_commit_claims_and_hvzk_match_cpu_and_verify() {
    use ligerito::{
        prove_with_post_commit_claims, prove_zk_with_evaluations, verify_with_post_commit_claims,
        verify_zk_with_evaluations, FiatShamir, Transcript, ZkLayout,
    };

    let prover = match WebGpuProver::new() {
        Ok(p) => p,
        Err(GpuError::NoAdapter) => {
            eprintln!("skipping WebGPU post-commit/HVZK test: no WebGPU adapter available");
            return;
        }
        Err(e) => panic!("unexpected WebGPU prover init error: {e}"),
    };

    let mut rng = ChaCha20Rng::seed_from_u64(0x690_0012);
    let cfg = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
    let vcfg = hardcoded_config_12_verifier();
    let poly: Vec<BinaryElem32> = (0..(1 << 12))
        .map(|_| BinaryElem32::from(rng.gen::<u32>()))
        .collect();

    // 1. Post-commit claims (zkDOOM Fast16/Fast20 pattern)
    let select = |tr: &mut FiatShamir| -> Vec<usize> {
        let mut idx = vec![0usize, 1, 7, 15];
        idx.extend(tr.get_distinct_queries(1 << 12, 8));
        idx
    };
    let mut fs_cpu = FiatShamir::new_blake3();
    fs_cpu.absorb_bytes(b"zkdoom-test-stmt", b"frame-batch-0");
    let (cpu_proof, cpu_claims) =
        prove_with_post_commit_claims(&cfg, &poly, fs_cpu, select).expect("CPU post-commit prove");

    let mut fs_gpu = FiatShamir::new_blake3();
    fs_gpu.absorb_bytes(b"zkdoom-test-stmt", b"frame-batch-0");
    let (gpu_proof, gpu_claims) = prover
        .prove_with_post_commit_claims(&cfg, &poly, fs_gpu, select)
        .expect("WebGPU post-commit prove");

    assert_eq!(gpu_claims.len(), cpu_claims.len());
    for (g, c) in gpu_claims.iter().zip(&cpu_claims) {
        assert_eq!((g.index, g.value), (c.index, c.value));
    }
    assert_proofs_bit_identical(&gpu_proof, &cpu_proof);

    let vals: Vec<BinaryElem32> = gpu_claims.iter().map(|c| c.value).collect();
    let mut vfs = FiatShamir::new_blake3();
    vfs.absorb_bytes(b"zkdoom-test-stmt", b"frame-batch-0");
    let verified = verify_with_post_commit_claims::<BinaryElem32, BinaryElem128, _, _>(
        &vcfg, &gpu_proof, &vals, vfs, select,
    )
    .expect("verify_with_post_commit_claims")
    .expect("post-commit proof must verify");
    assert_eq!(verified.len(), gpu_claims.len());

    // 2. HVZK with public evaluation claims (zkDOOM Hvzk20/Hvzk24 pattern)
    let layout = ZkLayout::for_config(&vcfg, 1).expect("ZkLayout");
    let pub_words: Vec<BinaryElem32> = (0..layout.public_capacity().min(12) as u32)
        .map(|i| BinaryElem32::from(0xDEAD_0000u32 + i))
        .collect();
    let priv_witness: Vec<BinaryElem32> = (0..layout.private_capacity().min(256))
        .map(|_| BinaryElem32::from(rng.gen::<u32>()))
        .collect();
    let zk_claims: Vec<EvalClaim<BinaryElem32>> = pub_words
        .iter()
        .enumerate()
        .map(|(slot, &value)| EvalClaim {
            index: layout.public_index(slot),
            value,
        })
        .collect();

    let mut fs_zk_cpu = FiatShamir::new_blake3();
    fs_zk_cpu.absorb_bytes(b"zkdoom-hvzk-stmt", b"hvzk-batch-0");
    let mut rng_cpu = ChaCha20Rng::seed_from_u64(0xCAFE_BABE);
    let cpu_zk = prove_zk_with_evaluations(
        &cfg,
        &layout,
        &pub_words,
        &priv_witness,
        &zk_claims,
        fs_zk_cpu,
        &mut rng_cpu,
    )
    .expect("CPU HVZK prove");

    let mut fs_zk_gpu = FiatShamir::new_blake3();
    fs_zk_gpu.absorb_bytes(b"zkdoom-hvzk-stmt", b"hvzk-batch-0");
    let mut rng_gpu = ChaCha20Rng::seed_from_u64(0xCAFE_BABE);
    let gpu_zk = prover
        .prove_zk_with_evaluations(
            &cfg,
            &layout,
            &pub_words,
            &priv_witness,
            &zk_claims,
            fs_zk_gpu,
            &mut rng_gpu,
        )
        .expect("WebGPU HVZK prove");

    assert_proofs_bit_identical(&gpu_zk, &cpu_zk);

    let mut vfs_zk = FiatShamir::new_blake3();
    vfs_zk.absorb_bytes(b"zkdoom-hvzk-stmt", b"hvzk-batch-0");
    assert!(
        verify_zk_with_evaluations(&vcfg, &layout, &gpu_zk, &zk_claims, vfs_zk)
            .expect("verify_zk_with_evaluations"),
        "WebGPU HVZK proof must verify"
    );
}


#[test]
fn webgpu_hybrid_cutoffs_match_cpu_bit_exact() {
    let prover_default = match WebGpuProver::new() {
        Ok(p) => p,
        Err(GpuError::NoAdapter) => {
            eprintln!("skipping WebGPU hybrid test: no WebGPU adapter available");
            return;
        }
        Err(e) => panic!("unexpected WebGPU prover init error: {e}"),
    };
    let prover_mid = WebGpuProver::from_device(prover_default.device_arc()).with_cpu_cutoff(32);

    let mut rng = ChaCha20Rng::seed_from_u64(0x690_0013);
    let cfg16 = hardcoded_config_16(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
    let vcfg16 = hardcoded_config_16_verifier();
    let poly16: Vec<BinaryElem32> = (0..(1 << 16))
        .map(|_| BinaryElem32::from(rng.gen::<u32>()))
        .collect();
    let claims = vec![
        EvalClaim { index: 13, value: poly16[13] },
        EvalClaim { index: 4097, value: poly16[4097] },
        EvalClaim { index: 65535, value: poly16[65535] },
    ];

    let cpu_proof = prove_with_evaluations(
        &cfg16,
        &poly16,
        &claims,
        Blake3Transcript::new(b"hybrid-cutoff-0013"),
    )
    .expect("CPU prove_with_evaluations");

    // 1. Default cutoff (m0 <= cpu_cutoff: GPU wtns_0 commit/open + CPU recursive sumcheck)
    let hybrid_fast = prover_default
        .prove_with_evaluations(&cfg16, &poly16, &claims, Blake3Transcript::new(b"hybrid-cutoff-0013"))
        .expect("GPU hybrid default prove");
    assert_proofs_bit_identical(&hybrid_fast, &cpu_proof);
    assert!(verify_with_evaluations(
        &vcfg16,
        &hybrid_fast,
        &claims,
        Blake3Transcript::new(b"hybrid-cutoff-0013"),
    )
    .expect("verify hybrid default"));

    // 2. Mid-recursion cutoff (m0 > 32: GPU partial_eval_lift + coalesced fold/sumcheck -> CPU tail)
    let hybrid_mid = prover_mid
        .prove_with_evaluations(&cfg16, &poly16, &claims, Blake3Transcript::new(b"hybrid-cutoff-0013"))
        .expect("GPU hybrid mid-recursion prove");
    assert_proofs_bit_identical(&hybrid_mid, &cpu_proof);
    assert!(verify_with_evaluations(
        &vcfg16,
        &hybrid_mid,
        &claims,
        Blake3Transcript::new(b"hybrid-cutoff-0013"),
    )
    .expect("verify hybrid mid-recursion"));
}
