//! Live WebGPU bit-exactness integration tests for resident GPU GKR bucketing.

#![cfg(feature = "webgpu")]

use ligerito::FiatShamir;
use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};
use ligerito_bitz::gkr::{
    generator, pow_u128, prove_batched_grand_product, verify_batched_grand_product,
    GkrGrandProductProof,
};
use ligerito_bitz::WebGpuGkrProver;

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn encode_proof_bytes(proof: &GkrGrandProductProof) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(proof.r1 as u64).to_le_bytes());
    out.extend_from_slice(&(proof.r2 as u64).to_le_bytes());
    out.extend_from_slice(&(proof.layers.len() as u64).to_le_bytes());
    for layer in &proof.layers {
        out.extend_from_slice(&(layer.rounds.len() as u64).to_le_bytes());
        for r in &layer.rounds {
            out.extend_from_slice(&r[0].to_le_bytes());
            out.extend_from_slice(&r[1].to_le_bytes());
        }
        out.extend_from_slice(&layer.v0.to_le_bytes());
        out.extend_from_slice(&layer.v1.to_le_bytes());
    }
    out.extend_from_slice(&(proof.col_claims.len() as u64).to_le_bytes());
    for &c in &proof.col_claims {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

#[test]
fn webgpu_resident_gkr_matches_cpu_byte_for_byte() {
    let prover = WebGpuGkrProver::new()
        .expect("WebGPU adapter required for live GPU GKR test")
        .with_gpu_cutoff(0)
        .with_b_round_gpu_cutoff(0);

    // Covers:
    // - below bucketing threshold (r1 < 4)
    // - exact bucketing threshold (r1 = 4)
    // - l2 = 1 (odd nib16 count) and l2 > 64 (multi-stride workgroup loop + atomicXor)
    // - b_rest_rows > 64 (multi-stage GPU XOR pair reduction)
    let shapes: [(usize, usize); 12] = [
        (2, 2),
        (3, 3),
        (4, 0),
        (4, 1),
        (4, 5),
        (5, 4),
        (6, 6),
        (7, 7),
        (8, 5),
        (9, 6),
        (10, 5),
        (10, 7),
    ];

    let mut rng: u64 = 0x517c_c1b7_2722_0a95;
    let g = generator();

    for (case_idx, &(r1, r2)) in shapes.iter().enumerate() {
        let l1 = 1usize << r1;
        let l2 = 1usize << r2;
        let bits: Vec<u8> = (0..l1 * l2).map(|_| (next_u64(&mut rng) & 1) as u8).collect();
        let y: Vec<F> = (0..l1)
            .map(|i| {
                let exp = (next_u64(&mut rng) as u128)
                    .wrapping_add((i as u128) * 19 + (case_idx as u128) * 37 + 5);
                pow_u128(g, exp)
            })
            .collect();
        let mut g_mu = vec![F::one(); l2];
        for i in 0..l1 {
            let yi = y[i];
            let row = &bits[i * l2..(i + 1) * l2];
            for j in 0..l2 {
                if row[j] & 1 == 1 {
                    g_mu[j] = g_mu[j].mul(&yi);
                }
            }
        }

        let mut fs_cpu = FiatShamir::new_blake3();
        let (proof_cpu, red_cpu) =
            prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_cpu);

        let mut fs_gpu = FiatShamir::new_blake3();
        let (proof_gpu, red_gpu) = prover
            .prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_gpu)
            .expect("GPU GKR proof generation failed");

        assert_eq!(
            encode_proof_bytes(&proof_gpu),
            encode_proof_bytes(&proof_cpu),
            "case {case_idx} (r1={r1}, r2={r2}): GPU GKR proof differs from CPU"
        );
        assert_eq!(
            red_gpu.z, red_cpu.z,
            "case {case_idx} (r1={r1}, r2={r2}): GPU GKR z differs from CPU"
        );
        assert_eq!(
            red_gpu.col_claims, red_cpu.col_claims,
            "case {case_idx} (r1={r1}, r2={r2}): GPU GKR col_claims differ from CPU"
        );

        let mut fs_v = FiatShamir::new_blake3();
        let verified = verify_batched_grand_product(&proof_gpu, &y, &g_mu, &mut fs_v)
            .expect("verifier must accept GPU GKR proof");
        assert_eq!(verified.z, red_gpu.z);
        assert_eq!(verified.col_claims, red_gpu.col_claims);
    }
}

#[test]
fn webgpu_resident_gkr_trailing_ones_matches_cpu_byte_for_byte() {
    // Exercise GPU-only `b`-rounds (cutoff = 0), mid-layer GPU->CPU handoff
    // (cutoff = 256), and CPU `b`-round fallback (cutoff = usize::MAX).
    let cutoffs: [usize; 3] = [0, 1 << 8, usize::MAX];

    // Covers odd `active_y` boundaries and `active_y == 0` (all-ones `y`)
    // both below and above the `r1 >= 4` bucketing threshold.
    let cases: [(usize, usize, usize); 10] = [
        (3, 3, 0),
        (3, 3, 3),
        (4, 4, 0),
        (4, 4, 1),
        (4, 5, 7),
        (6, 5, 17),
        (7, 5, 0),
        (7, 6, 37),
        (8, 5, 131),
        (8, 6, 0),
    ];

    let g = generator();

    for &b_cutoff in &cutoffs {
        let prover = WebGpuGkrProver::new()
            .expect("WebGPU adapter required for live GPU GKR test")
            .with_gpu_cutoff(0)
            .with_b_round_gpu_cutoff(b_cutoff);

        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15 ^ (b_cutoff as u64);

        for (case_idx, &(r1, r2, active_y)) in cases.iter().enumerate() {
            let l1 = 1usize << r1;
            let l2 = 1usize << r2;
            let bits: Vec<u8> = (0..l1 * l2)
                .map(|_| (next_u64(&mut rng) & 1) as u8)
                .collect();
            let mut y = vec![F::one(); l1];
            for (i, yi) in y.iter_mut().enumerate().take(active_y) {
                let exp = (next_u64(&mut rng) as u128)
                    .wrapping_add((i as u128) * 23 + (case_idx as u128) * 41 + 7);
                let cand = pow_u128(g, exp);
                *yi = if cand == F::one() { g } else { cand };
            }
            let mut g_mu = vec![F::one(); l2];
            for i in 0..l1 {
                let yi = y[i];
                let row = &bits[i * l2..(i + 1) * l2];
                for j in 0..l2 {
                    if row[j] & 1 == 1 {
                        g_mu[j] = g_mu[j].mul(&yi);
                    }
                }
            }

            let mut fs_cpu = FiatShamir::new_blake3();
            let (proof_cpu, red_cpu) =
                prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_cpu);

            let mut fs_gpu = FiatShamir::new_blake3();
            let (proof_gpu, red_gpu) = prover
                .prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_gpu)
                .expect("GPU GKR trailing-ones proof generation failed");

            assert_eq!(
                encode_proof_bytes(&proof_gpu),
                encode_proof_bytes(&proof_cpu),
                "b_cutoff={b_cutoff} case {case_idx} (r1={r1}, r2={r2}, active_y={active_y}): GPU GKR proof differs from CPU"
            );
            assert_eq!(
                red_gpu.z, red_cpu.z,
                "b_cutoff={b_cutoff} case {case_idx} (r1={r1}, r2={r2}, active_y={active_y}): GPU GKR z differs from CPU"
            );
            assert_eq!(
                red_gpu.col_claims, red_cpu.col_claims,
                "b_cutoff={b_cutoff} case {case_idx} (r1={r1}, r2={r2}, active_y={active_y}): GPU GKR col_claims differ from CPU"
            );

            let mut fs_v = FiatShamir::new_blake3();
            let verified = verify_batched_grand_product(&proof_gpu, &y, &g_mu, &mut fs_v)
                .expect("verifier must accept GPU GKR trailing-ones proof");
            assert_eq!(verified.z, red_gpu.z);
            assert_eq!(verified.col_claims, red_gpu.col_claims);
        }
    }
}
