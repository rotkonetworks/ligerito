//! `ligerito-bitz`: BitZ arbitrary-ring PCS and dual-prime commit-before-`q` integer R1CS SNARK
//! over `ligerito` (`GF(2^128)` verifier, `AdmissionPolicy::Release128`).
//!
//! Architecture:
//! - Commits to bit-decomposed integer / cyclotomic-ring witnesses packed 32× into `BinaryElem32`
//!   over `ligerito` **FIRST**, absorbing the Merkle root before sampling fingerprinting primes.
//! - Dual-prime (~110-bit) fingerprinting & zerocheck soundness over `Release128` PCS.
//! - Free bit-width range checks + hardcoded R1CS constants + explicit public per-lane bindings.
//! - Low-entropy batched GKR grand products in `GF(2^128)*` with BitZ Section 6.2 4-bucket table.
//! - Diamond-Posen ring-switching closing directly into `ligerito::LinearClaim`.
//!
//! Note: Public-validity proof backend only (no HVZK blinding yet).

pub mod gkr;
#[cfg(feature = "webgpu")]
pub mod gpu_gkr;
#[cfg(feature = "webgpu")]
pub mod gpu_pcs;
pub mod pcs;
pub mod prime;
pub mod ring_switch;
pub mod snark;

#[cfg(feature = "webgpu")]
pub use gpu_gkr::{GkrGpuError, WebGpuGkrProver};
#[cfg(feature = "webgpu")]
pub use gpu_pcs::WebGpuBitzPcs;
pub use ligerito::AdmissionPolicy;
pub use pcs::{
    eval_poly_mod, negacyclic_mul_mod, select_layout, BitzClaimOpening, BitzError,
    BitzMultiClaimProof, BitzPcs, BitzPcsTimings, BitzTensorIpProof, PostCommitClaim,
    DEFAULT_GRIND_BITS,
};
pub use prime::{is_prime_u64, mod_add, mod_inv, mod_mul, mod_pow, mod_sub, sample_prime_below};
pub use snark::{
    IntegerR1cs, IntegerR1csProof, PrimeFs, PublicBinding, R1csRow, ZerocheckSubProof,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gkr::{
        generator, pow_u128, prove_batched_grand_product, verify_batched_grand_product,
        ORDER_PRIME_FACTORS,
    };
    use crate::ring_switch::{decompose_bits_128, fe, pack_bits_matrix, ring_switch_claim};
    use ligerito::FiatShamir;
    use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};

    #[test]
    fn generator_has_full_order_2_128_minus_1() {
        let g = generator();
        assert_eq!(pow_u128(g, u128::MAX), F::one());
        for &p in &ORDER_PRIME_FACTORS {
            assert_ne!(pow_u128(g, u128::MAX / p), F::one(), "failed factor {p}");
        }
    }

    #[test]
    fn ring_switch_identity_exact_and_tamper_fails() {
        let l1 = 16usize;
        let l2 = 64usize;
        let cols_packed = l2 / 32;
        let mut bits = vec![0u8; l1 * l2];
        for i in 0..l1 {
            for j in 0..l2 {
                bits[i * l2 + j] = (((i * 7 + j * 13 + 3) % 5) == 0) as u8;
            }
        }
        let z: Vec<F> = (0..l1)
            .map(|i| fe(0x1234_5678_9abc_def0u128.wrapping_mul(i as u128 + 1)))
            .collect();
        let mut c = vec![F::zero(); l2];
        for j in 0..l2 {
            for i in 0..l1 {
                if bits[i * l2 + j] == 1 {
                    c[j] = c[j].add(&z[i]);
                }
            }
        }
        let packed = pack_bits_matrix(&bits, l1, l2, l1 * cols_packed);
        let alpha = fe(0xdead_beef_cafe_babe);
        let gamma = fe(0x0123_4567_89ab_cdef);
        let claim = ring_switch_claim(&z, &c, l1, l2, alpha, gamma);

        let mut lhs = F::zero();
        claim.for_each_weight(|idx, w| {
            lhs = lhs.add(&w.mul(&F::from(packed[idx])));
        });
        assert_eq!(lhs, claim.value);

        let mut bad_c = c;
        bad_c[3] = bad_c[3].add(&fe(1));
        let bad_claim = ring_switch_claim(&z, &bad_c, l1, l2, alpha, gamma);
        assert_ne!(lhs, bad_claim.value);

        let sample = fe(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef);
        assert_ne!(decompose_bits_128(sample), [0; 4]);
    }

    #[test]
    fn gkr_batched_grand_product_roundtrip_and_tamper_fails() {
        let r1 = 4usize;
        let r2 = 5usize;
        let l1 = 1usize << r1;
        let l2 = 1usize << r2;
        let g = generator();
        let y: Vec<F> = (0..l1).map(|i| pow_u128(g, 1000 + (i as u128) * 17)).collect();
        let mut bits = vec![0u8; l1 * l2];
        for i in 0..l1 {
            for j in 0..l2 {
                bits[i * l2 + j] = ((i ^ (j * 3)) & 1) as u8;
            }
        }
        let mut g_mu = vec![F::one(); l2];
        for j in 0..l2 {
            for i in 0..l1 {
                if bits[i * l2 + j] == 1 {
                    g_mu[j] = g_mu[j].mul(&y[i]);
                }
            }
        }
        let mut fs_p = FiatShamir::new_sha256(0);
        let (proof, red_p) = prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_p);
        let mut fs_v = FiatShamir::new_sha256(0);
        let red_v = verify_batched_grand_product(&proof, &y, &g_mu, &mut fs_v)
            .expect("honest GKR verifies");
        assert_eq!(red_p.z, red_v.z);
        assert_eq!(red_p.col_claims, red_v.col_claims);

        let mut bad_mu = g_mu;
        bad_mu[0] = bad_mu[0].mul(&g);
        let mut fs_bad = FiatShamir::new_sha256(0);
        assert!(verify_batched_grand_product(&proof, &y, &bad_mu, &mut fs_bad).is_none());
    }

    #[test]
    fn bitz_pcs_enforces_primality_binds_vectors_and_range_checks() {
        let rows_f = 4usize;
        let l2 = 32usize;
        let bits = 16usize;
        let q = sample_prime_below(&[0x42u8; 32], 1u64 << 61);
        let f: Vec<u64> = (0..(rows_f * l2))
            .map(|i| ((i * 251 + 19) % 60_000) as u64)
            .collect();
        let v1 = vec![3u64, 7, 11, 19];
        let v2: Vec<u64> = (0..l2).map(|j| (j as u64) * 5 + 1).collect();
        let mut mu = 0u64;
        for r in 0..rows_f {
            for c in 0..l2 {
                mu = mod_add(mu, mod_mul(f[r * l2 + c], mod_mul(v1[r], v2[c], q), q), q);
            }
        }

        // Composite modulus MUST be rejected (C3).
        assert!(BitzPcs::prove_tensor_ip(
            &f,
            rows_f,
            l2,
            bits,
            &v1,
            &v2,
            100, // composite!
            0,
            b"unit-test",
            AdmissionPolicy::Release128,
            DEFAULT_GRIND_BITS,
        )
        .is_err());

        let proof = BitzPcs::prove_tensor_ip(
            &f,
            rows_f,
            l2,
            bits,
            &v1,
            &v2,
            q,
            mu,
            b"unit-test",
            AdmissionPolicy::Release128,
            DEFAULT_GRIND_BITS,
        )
        .unwrap();
        assert!(
            BitzPcs::verify_tensor_ip(
                &proof,
                bits,
                &v1,
                &v2,
                q,
                mu,
                b"unit-test",
                AdmissionPolicy::Release128
            )
            .unwrap()
        );
        // Wrong mu rejected.
        assert!(
            !BitzPcs::verify_tensor_ip(
                &proof,
                bits,
                &v1,
                &v2,
                q,
                mod_add(mu, 1, q),
                b"unit-test",
                AdmissionPolicy::Release128
            )
            .unwrap()
        );
        // Tampered v1 rejected (v1/v2 bound in Fiat-Shamir).
        let mut bad_v1 = v1.clone();
        bad_v1[0] += 1;
        assert!(
            !BitzPcs::verify_tensor_ip(
                &proof,
                bits,
                &bad_v1,
                &v2,
                q,
                mu,
                b"unit-test",
                AdmissionPolicy::Release128
            )
            .unwrap()
        );
        // Expected bit-width mismatch rejected.
        assert!(
            !BitzPcs::verify_tensor_ip(
                &proof,
                bits - 1,
                &v1,
                &v2,
                q,
                mu,
                b"unit-test",
                AdmissionPolicy::Release128
            )
            .unwrap()
        );
        // Untrusted GKR dimension shift overflow must fail cleanly, never panic.
        let mut bad_gkr = proof.clone();
        bad_gkr.gkr.r1 = 64;
        assert!(
            !BitzPcs::verify_tensor_ip(
                &bad_gkr,
                bits,
                &v1,
                &v2,
                q,
                mu,
                b"unit-test",
                AdmissionPolicy::Release128
            )
            .unwrap()
        );

        // Range violation rejected at commitment time.
        let mut bad_f = f;
        bad_f[0] = 1u64 << bits;
        assert!(matches!(
            BitzPcs::prove_tensor_ip(
                &bad_f,
                rows_f,
                l2,
                bits,
                &v1,
                &v2,
                q,
                mu,
                b"unit-test",
                AdmissionPolicy::Release128,
                DEFAULT_GRIND_BITS
            ),
            Err(BitzError::RangeViolation { .. })
        ));
    }

    #[test]
    fn integer_r1cs_dual_prime_post_commit_and_public_bindings() {
        let l2 = 32usize;
        let mut prices = Vec::with_capacity(l2);
        let mut f = vec![0u64; 3 * l2];
        for c in 0..l2 {
            let price = 1_000_000u64 + (c as u64) * 1000;
            let qty = 3u64 + (c as u64);
            prices.push(price);
            f[0 * l2 + c] = price;
            f[1 * l2 + c] = qty;
            f[2 * l2 + c] = price * qty;
        }
        // Hardcoded const_a/const_b (zero witness var for `1`!) + public binding on prices!
        let r1cs = IntegerR1cs {
            rows_f: 3,
            num_lanes: l2,
            bits_per_elem: 32,
            rows: vec![R1csRow {
                a: vec![(0, 1)],
                b: vec![(1, 1)],
                c: vec![(2, 1)],
                ..Default::default()
            }],
            public_bindings: vec![PublicBinding {
                var: 0,
                values: prices.clone(),
            }],
        };

        let p1 = r1cs
            .prove(&f, b"r1cs-v2", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .unwrap();
        // Dual distinct primes strictly enforced (C2).
        assert_ne!(p1.sub_proofs[0].q, p1.sub_proofs[1].q);
        assert!(is_prime_u64(p1.sub_proofs[0].q));
        assert!(is_prime_u64(p1.sub_proofs[1].q));
        assert!(r1cs.verify(&p1, b"r1cs-v2", AdmissionPolicy::Release128).unwrap());
        assert!(!r1cs.verify(&p1, b"other-ctx", AdmissionPolicy::Release128).unwrap());

        // C1 check: changing witness MUST change post-commit fingerprinting primes (q1, q2)!
        let mut f2 = f.clone();
        f2[1 * l2] += 1;
        f2[2 * l2] = f2[0 * l2] * f2[1 * l2];
        let p2 = r1cs
            .prove(&f2, b"r1cs-v2", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .unwrap();
        assert_ne!(p1.sub_proofs[0].q, p2.sub_proofs[0].q);
        assert_ne!(p1.sub_proofs[1].q, p2.sub_proofs[1].q);

        // Tampering public binding MUST fail verification.
        let mut bad_r1cs = r1cs.clone();
        bad_r1cs.public_bindings[0].values[0] += 1;
        assert!(!bad_r1cs.verify(&p1, b"r1cs-v2", AdmissionPolicy::Release128).unwrap());
        assert!(bad_r1cs
            .prove(&f, b"r1cs-v2", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .is_err());

        // Range-check bypass with wider bits_per_elem MUST fail verification.
        let mut wide_f = f.clone();
        wide_f[1 * l2] = 1u64 << 33;
        wide_f[2 * l2] = wide_f[0 * l2] * wide_f[1 * l2];
        let mut wide_r1cs = r1cs.clone();
        wide_r1cs.bits_per_elem = 63;
        let wide_proof = wide_r1cs
            .prove(&wide_f, b"r1cs-v2", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
            .unwrap();
        assert!(!r1cs.verify(&wide_proof, b"r1cs-v2", AdmissionPolicy::Release128).unwrap());

        // Non-canonical round eval >= q MUST fail verification.
        let mut bad_eval = p1.clone();
        let q0 = bad_eval.sub_proofs[0].q;
        bad_eval.sub_proofs[0].rounds[0][0] = bad_eval.sub_proofs[0].rounds[0][0].wrapping_add(q0);
        assert!(!r1cs.verify(&bad_eval, b"r1cs-v2", AdmissionPolicy::Release128).unwrap());

        // Non-canonical c_val >= q MUST fail verification.
        let mut bad_c = p1.clone();
        bad_c.sub_proofs[0].c_val = bad_c.sub_proofs[0].c_val.wrapping_add(q0);
        assert!(!r1cs.verify(&bad_c, b"r1cs-v2", AdmissionPolicy::Release128).unwrap());

        // Sampled primes must lie in [2^61, 2^62] when unrestricted.
        assert!(p1.sub_proofs[0].q >= (1u64 << 61));
        assert!(p1.sub_proofs[1].q >= (1u64 << 61));
    }
}
