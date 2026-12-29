//! `ligerito-bitz`: BitZ arbitrary-ring PCS and integer/cyclotomic-ring SNARK over `ligerito`.
//!
//! Architecture:
//! - Commits to bit-decomposed integer / cyclotomic-ring witnesses packed 32× into `BinaryElem32`
//!   over `ligerito` (`GF(2^128)` verifier, `AdmissionPolicy::Release128`).
//! - Provides **free bit-width range checks** (no range-check gadgets needed).
//! - Proves modular linear claims via low-entropy batched GKR grand products in `GF(2^128)*`
//!   with BitZ Section 6.2 4-bucket table optimization on the bottom layer.
//! - Closes via Diamond-Posen ring-switching into **1 single `ligerito::LinearClaim`**.
//!
//! Note: Unaudited research/engineering crate implementing IACR ePrint 2026/2141 (no HVZK blinding yet).

pub mod gkr;
pub mod pcs;
pub mod prime;
pub mod ring_switch;
pub mod snark;

pub use ligerito::AdmissionPolicy;
pub use pcs::{
    eval_poly_mod, negacyclic_mul_mod, BitzError, BitzPcs, BitzTensorIpProof, DEFAULT_GRIND_BITS,
};
pub use prime::{is_prime_u64, mod_add, mod_inv, mod_mul, mod_pow, mod_sub, sample_prime_below};
pub use snark::{IntegerR1cs, IntegerR1csProof, R1csRow};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gkr::{generator, pow_u128, prove_batched_grand_product, verify_batched_grand_product, ORDER_PRIME_FACTORS};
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
        let l2 = 64usize; // 2 packed u32 columns
        let cols_packed = l2 / 32;
        let mut bits = vec![0u8; l1 * l2];
        for i in 0..l1 {
            for j in 0..l2 {
                bits[i * l2 + j] = (((i * 7 + j * 13 + 3) % 5) == 0) as u8;
            }
        }
        let z: Vec<F> = (0..l1).map(|i| fe(0x1234_5678_9abc_def0u128.wrapping_mul(i as u128 + 1))).collect();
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
        for &(idx, w) in &claim.weights {
            lhs = lhs.add(&w.mul(&F::from(packed[idx])));
        }
        assert_eq!(lhs, claim.value);

        // Tamper 1 bit of c[3] -> claim MUST break!
        let mut bad_c = c;
        bad_c[3] = bad_c[3].add(&fe(1));
        let bad_claim = ring_switch_claim(&z, &bad_c, l1, l2, alpha, gamma);
        assert_ne!(lhs, bad_claim.value);

        // Spot-check basis decomposition roundtrip.
        let sample = fe(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef);
        let words = decompose_bits_128(sample);
        assert_ne!(words, [0; 4]);
    }

    #[test]
    fn gkr_batched_grand_product_roundtrip_and_tamper_fails() {
        let r1 = 4usize; // 16 rows
        let r2 = 5usize; // 32 cols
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
        let red_v = verify_batched_grand_product(&proof, &y, &g_mu, &mut fs_v).expect("honest GKR verifies");
        assert_eq!(red_p.z, red_v.z);
        assert_eq!(red_p.col_claims, red_v.col_claims);

        // Tamper one column product -> verification MUST fail!
        let mut bad_mu = g_mu;
        bad_mu[0] = bad_mu[0].mul(&g);
        let mut fs_bad = FiatShamir::new_sha256(0);
        assert!(verify_batched_grand_product(&proof, &y, &bad_mu, &mut fs_bad).is_none());
    }

    #[test]
    fn bitz_pcs_tensor_ip_verifies_and_rejects_range_and_value_forgeries() {
        let rows_f = 4usize;
        let l2 = 32usize;
        let bits = 16usize;
        let q = sample_prime_below(&[0x42u8; 32], 1u64 << 61);
        let f: Vec<u64> = (0..(rows_f * l2)).map(|i| ((i * 251 + 19) % 60_000) as u64).collect();
        let v1 = vec![3u64, 7, 11, 19];
        let v2: Vec<u64> = (0..l2).map(|j| (j as u64) * 5 + 1).collect();
        let mut mu = 0u64;
        for r in 0..rows_f {
            for c in 0..l2 {
                mu = mod_add(mu, mod_mul(f[r * l2 + c], mod_mul(v1[r], v2[c], q), q), q);
            }
        }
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
        assert!(BitzPcs::verify_tensor_ip(&proof, &v1, &v2, q, mu, b"unit-test", AdmissionPolicy::Release128).unwrap());
        assert!(!BitzPcs::verify_tensor_ip(&proof, &v1, &v2, q, mod_add(mu, 1, q), b"unit-test", AdmissionPolicy::Release128).unwrap());

        // Range violation rejected at commitment time!
        let mut bad_f = f;
        bad_f[0] = 1u64 << bits;
        assert!(matches!(
            BitzPcs::prove_tensor_ip(&bad_f, rows_f, l2, bits, &v1, &v2, q, mu, b"unit-test", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS),
            Err(BitzError::RangeViolation { .. })
        ));
    }

    #[test]
    fn integer_r1cs_honest_and_forged_witness_rejected() {
        let l2 = 32usize;
        // Per lane: f = [1, price, qty, total], constraint: price * qty = total
        let r1cs = IntegerR1cs {
            rows_f: 4,
            num_lanes: l2,
            bits_per_elem: 32,
            rows: vec![R1csRow {
                a: vec![(1, 1)],
                b: vec![(2, 1)],
                c: vec![(3, 1)],
            }],
        };
        let mut f = vec![0u64; 4 * l2];
        for c in 0..l2 {
            let price = 1_000_000u64 + (c as u64) * 1000;
            let qty = 3u64 + (c as u64);
            f[0 * l2 + c] = 1;
            f[1 * l2 + c] = price;
            f[2 * l2 + c] = qty;
            f[3 * l2 + c] = price * qty;
        }
        let proof = r1cs.prove(&f, b"r1cs-test", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS).unwrap();
        assert!(r1cs.verify(&proof, b"r1cs-test", AdmissionPolicy::Release128).unwrap());
        assert!(!r1cs.verify(&proof, b"other-ctx", AdmissionPolicy::Release128).unwrap());

        // Corrupt total by +1 -> prover rejects unsatisfied constraint!
        f[3 * l2] += 1;
        assert!(r1cs.prove(&f, b"r1cs-test", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS).is_err());
    }
}
