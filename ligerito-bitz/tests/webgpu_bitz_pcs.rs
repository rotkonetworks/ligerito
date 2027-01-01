//! Live end-to-end WebGPU bit-exactness integration tests for `WebGpuBitzPcs`.

#![cfg(feature = "webgpu")]

use ligerito::{AdmissionPolicy, LinearClaim};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};
use ligerito_bitz::ring_switch::{fe, pack_bits_matrix};
use ligerito_bitz::{
    mod_add, mod_mul, sample_prime_below, BitzPcs, PostCommitClaim, WebGpuBitzPcs,
};

fn compute_tensor_ip(f: &[u64], rows_f: usize, l2: usize, v1: &[u64], v2: &[u64], q: u64) -> u64 {
    let mut mu = 0u64;
    for r in 0..rows_f {
        for c in 0..l2 {
            mu = mod_add(mu, mod_mul(f[r * l2 + c], mod_mul(v1[r], v2[c], q), q), q);
        }
    }
    mu
}

#[test]
fn webgpu_bitz_pcs_end_to_end_matches_cpu_and_verifies() {
    let gpu_pcs = WebGpuBitzPcs::new().expect("WebGPU adapter required for live BitZ-PCS test");

    // 1. Single tensor-IP proof with bucketed GKR (`rows_f * bits = 4 * 16 = 64 -> r1 = 6 >= 4`).
    {
        let rows_f = 4usize;
        let l2 = 64usize;
        let bits = 16usize;
        let q = sample_prime_below(&[0x42u8; 32], 1u64 << 61);
        let f: Vec<u64> = (0..(rows_f * l2))
            .map(|i| ((i * 251 + 19) % 60_000) as u64)
            .collect();
        let v1 = vec![3u64, 7, 11, 19];
        let v2: Vec<u64> = (0..l2).map(|j| (j as u64) * 5 + 1).collect();
        let mu = compute_tensor_ip(&f, rows_f, l2, &v1, &v2, q);

        // Composite modulus rejected identically.
        assert!(gpu_pcs
            .prove_tensor_ip(
                &f,
                rows_f,
                l2,
                bits,
                &v1,
                &v2,
                100,
                0,
                b"gpu-e2e-tensor-ip",
                AdmissionPolicy::Release128,
                4,
            )
            .is_err());

        let cpu_proof = BitzPcs::prove_tensor_ip(
            &f,
            rows_f,
            l2,
            bits,
            &v1,
            &v2,
            q,
            mu,
            b"gpu-e2e-tensor-ip",
            AdmissionPolicy::Release128,
            4,
        )
        .expect("CPU tensor-ip prove");

        let gpu_proof = gpu_pcs
            .prove_tensor_ip(
                &f,
                rows_f,
                l2,
                bits,
                &v1,
                &v2,
                q,
                mu,
                b"gpu-e2e-tensor-ip",
                AdmissionPolicy::Release128,
                4,
            )
            .expect("GPU tensor-ip prove");

        assert_eq!(gpu_proof.col_mu, cpu_proof.col_mu);
        assert_eq!(gpu_proof.gkr.col_claims, cpu_proof.gkr.col_claims);
        assert_eq!(gpu_proof.pcs.grind_nonces, cpu_proof.pcs.grind_nonces);
        assert_eq!(
            gpu_proof.pcs.proof.initial_ligero_cm.root.root,
            cpu_proof.pcs.proof.initial_ligero_cm.root.root
        );
        assert_eq!(
            gpu_proof.pcs.proof.sumcheck_transcript.transcript,
            cpu_proof.pcs.proof.sumcheck_transcript.transcript
        );
        assert_eq!(
            gpu_proof.pcs.proof.final_ligero_proof.yr,
            cpu_proof.pcs.proof.final_ligero_proof.yr
        );

        assert!(
            BitzPcs::verify_tensor_ip(
                &gpu_proof,
                bits,
                &v1,
                &v2,
                q,
                mu,
                b"gpu-e2e-tensor-ip",
                AdmissionPolicy::Release128,
            )
            .unwrap()
        );
        assert!(
            !BitzPcs::verify_tensor_ip(
                &gpu_proof,
                bits,
                &v1,
                &v2,
                q,
                mod_add(mu, 1, q),
                b"gpu-e2e-tensor-ip",
                AdmissionPolicy::Release128,
            )
            .unwrap()
        );
    }

    // 2. Post-commit hybrid multi-claim proof (2 post-commit prime GKR claims + 1 direct LinearClaim)
    //    with custom code rate `log_inv_rate = 2` and grinding `grind_bits = 4`.
    {
        let rows_f = 4usize;
        let l2 = 64usize;
        let bits = 8usize; // r1 = 5 >= 4 (exercises GPU bucketed GKR layers r1-1, r1-2, r1-3)
        let f: Vec<u64> = (0..(rows_f * l2))
            .map(|i| ((i * 73 + 11) % 256) as u64)
            .collect();
        let v1_a = vec![5u64, 9, 13, 21];
        let v2_a: Vec<u64> = (0..l2).map(|j| (j as u64) * 3 + 2).collect();
        let v1_b = vec![2u64, 4, 6, 8];
        let v2_b: Vec<u64> = (0..l2).map(|j| (j as u64) * 7 + 1).collect();

        let make_claims = |bits_mat: &[u8], _fs: &mut ligerito::FiatShamir, root: &[u8; 32]| {
            let mut seed_a = *root;
            seed_a[0] ^= 0x11;
            let mut seed_b = *root;
            seed_b[0] ^= 0x22;
            let q_a = sample_prime_below(&seed_a, 1u64 << 60);
            let q_b = sample_prime_below(&seed_b, 1u64 << 60);
            let mu_a = compute_tensor_ip(&f, rows_f, l2, &v1_a, &v2_a, q_a);
            let mu_b = compute_tensor_ip(&f, rows_f, l2, &v1_b, &v2_b, q_b);

            let (r1, log_poly) = ligerito_bitz::select_layout(rows_f, bits, l2)?;
            let packed = pack_bits_matrix(bits_mat, 1usize << r1, l2, 1usize << log_poly);
            let w0 = fe(0x1234_5678_9abc_def1);
            let w1 = fe(0xfedc_ba98_7654_3211);
            let val = w0.mul(&F::from(packed[0])).add(&w1.mul(&F::from(packed[5])));
            let extra = LinearClaim {
                weights: vec![(0, w0), (5, w1)],
                value: val,
            };

            Ok((
                vec![
                    PostCommitClaim {
                        q: q_a,
                        v1: v1_a.clone(),
                        v2: v2_a.clone(),
                        mu: mu_a,
                    },
                    PostCommitClaim {
                        q: q_b,
                        v1: v1_b.clone(),
                        v2: v2_b.clone(),
                        mu: mu_b,
                    },
                ],
                vec![extra.clone()],
                (q_a, mu_a, q_b, mu_b, extra),
            ))
        };

        let (cpu_multi, aux_cpu) = BitzPcs::prove_post_commit_hybrid_claims_with_rate(
            &f,
            rows_f,
            l2,
            bits,
            b"gpu-e2e-hybrid",
            AdmissionPolicy::Release128,
            4,
            2,
            make_claims,
        )
        .expect("CPU hybrid multi-claim prove");

        let (gpu_multi, aux_gpu) = gpu_pcs
            .prove_post_commit_hybrid_claims_with_rate(
                &f,
                rows_f,
                l2,
                bits,
                b"gpu-e2e-hybrid",
                AdmissionPolicy::Release128,
                4,
                2,
                make_claims,
            )
            .expect("GPU hybrid multi-claim prove");

        assert_eq!(aux_gpu.0, aux_cpu.0);
        assert_eq!(aux_gpu.1, aux_cpu.1);
        assert_eq!(aux_gpu.2, aux_cpu.2);
        assert_eq!(aux_gpu.3, aux_cpu.3);
        assert_eq!(gpu_multi.openings.len(), 2);
        assert_eq!(gpu_multi.openings[0].col_mu, cpu_multi.openings[0].col_mu);
        assert_eq!(gpu_multi.openings[1].col_mu, cpu_multi.openings[1].col_mu);
        assert_eq!(
            gpu_multi.pcs.grind_nonces,
            cpu_multi.pcs.grind_nonces
        );
        assert_eq!(
            gpu_multi.pcs.proof.initial_ligero_cm.root.root,
            cpu_multi.pcs.proof.initial_ligero_cm.root.root
        );
        assert_eq!(
            gpu_multi.pcs.proof.sumcheck_transcript.transcript,
            cpu_multi.pcs.proof.sumcheck_transcript.transcript
        );

        let (q_a, mu_a, q_b, mu_b, extra) = aux_gpu;
        assert!(
            BitzPcs::verify_post_commit_hybrid_claims_with_rate(
                &gpu_multi,
                rows_f,
                l2,
                bits,
                2,
                b"gpu-e2e-hybrid",
                AdmissionPolicy::Release128,
                |_fs, _root| {
                    Some((
                        vec![
                            PostCommitClaim {
                                q: q_a,
                                v1: v1_a.clone(),
                                v2: v2_a.clone(),
                                mu: mu_a,
                            },
                            PostCommitClaim {
                                q: q_b,
                                v1: v1_b.clone(),
                                v2: v2_b.clone(),
                                mu: mu_b,
                            },
                        ],
                        vec![extra.clone()],
                    ))
                },
            )
            .unwrap()
        );
    }
}


#[test]
fn webgpu_integer_r1cs_matches_cpu_and_verifies() {
    use ligerito_bitz::{IntegerR1cs, PublicBinding, R1csRow};

    let num_lanes = 32usize;
    let bits_per_elem = 16usize;
    let rows_f = 3usize;
    let mut f = vec![0u64; rows_f * num_lanes];
    let mut out_vals = vec![0u64; num_lanes];
    for c in 0..num_lanes {
        let a = (c as u64) + 3;
        let b = (c as u64) * 2 + 5;
        let prod = a * b + 7;
        f[c] = a;
        f[num_lanes + c] = b;
        f[2 * num_lanes + c] = prod;
        out_vals[c] = prod;
    }

    let r1cs = IntegerR1cs {
        rows_f,
        num_lanes,
        bits_per_elem,
        rows: vec![R1csRow {
            const_a: 0,
            a: vec![(0, 1)],
            const_b: 0,
            b: vec![(1, 1)],
            const_c: -7,
            c: vec![(2, 1)],
        }],
        public_bindings: vec![PublicBinding {
            var: 2,
            values: out_vals,
        }],
    };

    let gpu_pcs = WebGpuBitzPcs::new().expect("WebGPU adapter required");
    let cpu_proof = r1cs
        .prove(&f, b"gpu-r1cs-test", AdmissionPolicy::Release128, 4)
        .expect("CPU IntegerR1cs prove");
    let gpu_proof = r1cs
        .prove_webgpu(&gpu_pcs, &f, b"gpu-r1cs-test", AdmissionPolicy::Release128, 4)
        .expect("WebGPU IntegerR1cs prove");

    assert_eq!(
        gpu_proof.pcs_proof.pcs.proof.initial_ligero_cm.root.root,
        cpu_proof.pcs_proof.pcs.proof.initial_ligero_cm.root.root
    );
    assert_eq!(
        gpu_proof.pcs_proof.pcs.grind_nonces,
        cpu_proof.pcs_proof.pcs.grind_nonces
    );
    assert_eq!(
        gpu_proof.pcs_proof.pcs.proof.sumcheck_transcript.transcript,
        cpu_proof.pcs_proof.pcs.proof.sumcheck_transcript.transcript
    );
    assert!(r1cs
        .verify(&gpu_proof, b"gpu-r1cs-test", AdmissionPolicy::Release128)
        .unwrap());
}
