//! VEIL-ZK Ligerito Prefix-Reveal Signature Scheme & Full Executable ZK Simulator.
//!
//! Built directly on `ligerito-binary-fields` (`BinaryElem128` with AVX-512/AVX2/SSE VPCLMULQDQ),
//! 16-way AVX-512 / 8-way AVX2 / 8-way NEON BLAKE3, and formally verified in Lean 4 under `lean/`.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod blake3;
pub mod merkle;
pub mod ntt;
pub mod protocol;
pub mod v2;
pub mod simulator;
pub mod transcript;

pub use blake3::{Blake3Xof, Hash};
pub use ntt::{AdditiveNtt, F128, f128_from_le_bytes, f128_from_lo_hi, f128_to_le_bytes};
pub use protocol::{
    DOMAIN_LABEL, KeyPair, PREFIX_LEN, Params, Profile, ProverScratch, PublicKey, Signature,
    SizeBreakdown, VerifierScratch, verify, verify_with_scratch,
};
pub use simulator::{
    LchZkCodeEquiv, MultiProverRand, MultiSimRand, ProverRand, SimRand, SimulatedRomSignature,
    VerifierRand, VerifierView, build_multi_equiv, multi_real_to_sim, multi_real_view,
    multi_sim_to_real, multi_sim_view, real_to_sim, real_view, sample_disjoint_multi_verifiers,
    sim_to_real, sim_view, simulate_signature_rom, verify_view, verify_with_programmed_challenges,
};

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use ligerito_binary_fields::{BinaryElem128, BinaryFieldElement};

    use super::*;

    #[test]
    fn blake3_simd16_and_simd8_match_scalar() {
        let mut xof = Blake3Xof::from_seed(&[0x77u8; 32], 2);
        let mut cv = [0u32; 8];
        for w in cv.iter_mut() {
            *w = xof.next_u64() as u32;
        }
        let mut blocks16 = [[0u32; 16]; 16];
        let mut counters16 = [0u64; 16];
        for lane in 0..16 {
            counters16[lane] = xof.next_u64();
            for w in 0..16 {
                blocks16[lane][w] = xof.next_u64() as u32;
            }
        }
        let mut out16 = [[0u8; 32]; 16];
        blake3::compress16_cv(
            &cv,
            &blocks16,
            &counters16,
            32,
            blake3::FLAG_CHUNK_START | blake3::FLAG_CHUNK_END,
            &mut out16,
        );
        for lane in 0..16 {
            let st = blake3::compress(
                &cv,
                &blocks16[lane],
                counters16[lane],
                32,
                blake3::FLAG_CHUNK_START | blake3::FLAG_CHUNK_END,
            );
            let scalar = blake3::le_bytes_from_words_8(&[
                st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7],
            ]);
            assert_eq!(out16[lane], scalar, "compress16 mismatch at lane {lane}");
        }

        let b8: &[[u32; 16]; 8] = blocks16[0..8].try_into().unwrap();
        let c8: &[u64; 8] = counters16[0..8].try_into().unwrap();
        let mut out8 = [[0u8; 32]; 8];
        blake3::compress8_cv(
            &cv,
            b8,
            c8,
            32,
            blake3::FLAG_CHUNK_START | blake3::FLAG_CHUNK_END,
            &mut out8,
        );
        for lane in 0..8 {
            assert_eq!(out8[lane], out16[lane], "compress8 mismatch at lane {lane}");
        }

        // PoW 16-way & 8-way checks match scalar across multiple bit difficulties.
        for bits in [1u32, 7, 10, 12, 16] {
            let target = 1u64 << (64 - bits);
            let mut base = 0u64;
            for _ in 0..500 {
                let res16 = blake3::pow_check16(&cv, base, bits, target);
                let mut scalar16 = None;
                for j in 0..16u64 {
                    let n = base + j;
                    if blake3::pow_hash_u64_be(&cv, n) < target {
                        scalar16 = Some(n);
                        break;
                    }
                }
                assert_eq!(res16, scalar16, "pow_check16 mismatch bits={bits} base={base}");

                let res8 = blake3::pow_check8(&cv, base, bits, target);
                let mut scalar8 = None;
                for j in 0..8u64 {
                    let n = base + j;
                    if blake3::pow_hash_u64_be(&cv, n) < target {
                        scalar8 = Some(n);
                        break;
                    }
                }
                assert_eq!(res8, scalar8, "pow_check8 mismatch bits={bits} base={base}");
                base += 16;
            }
        }
    }

    #[test]
    fn ntt_linearity_and_lch_eval_matches_codeword() {
        let log_n = 10;
        let k = 64;
        let n = 1usize << log_n;
        let ntt = AdditiveNtt::standard(log_n);
        let mut xof = Blake3Xof::from_seed(&[0xABu8; 32], 3);

        let a: Vec<F128> = (0..k).map(|_| xof.next_f128()).collect();
        let b: Vec<F128> = (0..k).map(|_| xof.next_f128()).collect();
        let rho = xof.next_f128();
        let comb: Vec<F128> = (0..k).map(|i| rho.mul(&a[i]).add(&b[i])).collect();

        let mut ca = vec![F128::zero(); n];
        let mut cb = vec![F128::zero(); n];
        let mut cc = vec![F128::zero(); n];
        ntt.rs_encode(&a, &mut ca);
        ntt.rs_encode(&b, &mut cb);
        ntt.rs_encode(&comb, &mut cc);

        for i in 0..n {
            assert_eq!(cc[i], rho.mul(&ca[i]).add(&cb[i]));
        }

        for x in 0..n {
            let z = BinaryElem128::from_value(x as u128);
            assert_eq!(ntt.eval_lch_poly(&a, z), ca[x], "mismatch at domain point {x}");
        }

        let alpha = f128_from_lo_hi(0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210);
        assert_eq!(
            ntt.eval_lch_poly(&comb, alpha),
            rho.mul(&ntt.eval_lch_poly(&a, alpha))
                .add(&ntt.eval_lch_poly(&b, alpha))
        );
    }

    #[test]
    fn all_profiles_roundtrip_wire_and_tamper_resistance() {
        let msg = b"hello veil-ligerito post-quantum signature";
        for profile in Profile::ALL {
            let ntt = profile.build_ntt();
            let kp = KeyPair::generate(profile, &ntt, [0x11u8; 32]);
            let mut ps = ProverScratch::new(profile);
            let mut vs = VerifierScratch::new(profile);

            let sig = kp.sign_with_scratch(&ntt, msg, [0x22u8; 32], &mut ps);
            assert!(verify_with_scratch(&kp.pk, &ntt, msg, &sig, &mut vs));

            let wire = sig.to_bytes();
            let decoded = Signature::from_bytes(&wire).expect("wire decode failed");
            assert_eq!(sig, decoded);
            assert!(verify_with_scratch(&kp.pk, &ntt, msg, &decoded, &mut vs));

            let pk_bytes = kp.pk.to_bytes();
            assert_eq!(PublicKey::from_bytes(&pk_bytes), Some(kp.pk));

            assert!(!verify_with_scratch(&kp.pk, &ntt, b"tampered", &sig, &mut vs));

            let kp2 = KeyPair::generate(profile, &ntt, [0x99u8; 32]);
            assert!(!verify_with_scratch(&kp2.pk, &ntt, msg, &sig, &mut vs));

            let mut bad = sig.clone();
            bad.delta_tail[0] = bad.delta_tail[0].add(&F128::one());
            assert!(!verify_with_scratch(&kp.pk, &ntt, msg, &bad, &mut vs));

            let mut bad = sig.clone();
            bad.x_comb[0] = bad.x_comb[0].add(&F128::one());
            assert!(!verify_with_scratch(&kp.pk, &ntt, msg, &bad, &mut vs));

            let mut bad = sig.clone();
            bad.pk_leaves[0] = bad.pk_leaves[0].add(&F128::one());
            assert!(!verify_with_scratch(&kp.pk, &ntt, msg, &bad, &mut vs));

            let mut bad = sig.clone();
            bad.pk_siblings[0][0] ^= 1;
            assert!(!verify_with_scratch(&kp.pk, &ntt, msg, &bad, &mut vs));

            let mut bad = sig.clone();
            bad.sig_siblings[0][0] ^= 1;
            assert!(!verify_with_scratch(&kp.pk, &ntt, msg, &bad, &mut vs));
        }
    }

    #[test]
    fn cross_check_lean_vectors() {
        let a = f128_from_lo_hi(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
        let b = f128_from_lo_hi(0xdead_beef_cafe_babe, 0x1337_c0de_4242_9999);
        let prod = a.mul(&b);
        let inv_a = a.inv();
        assert_eq!(a.mul(&inv_a), F128::one());
        assert_eq!(prod, f128_from_lo_hi(0x0278463cb20b1014, 0xbdb3e4a142477e49));
        assert_eq!(inv_a, f128_from_lo_hi(0x378dae2c9158051f, 0xa1e686646988f5d3));

        let ntt = AdditiveNtt::standard(3);
        let msg = [
            f128_from_lo_hi(0x1111_2222_3333_4444, 0x5555_6666_7777_8888),
            f128_from_lo_hi(0x9999_aaaa_bbbb_cccc, 0xdddd_eeee_ffff_0001),
            f128_from_lo_hi(0x0102_0304_0506_0708, 0x090a_0b0c_0d0e_0f10),
            f128_from_lo_hi(0xface_b00c_1234_5678, 0x8765_4321_c001_d00d),
        ];
        let mut cw = [F128::zero(); 8];
        ntt.rs_encode(&msg, &mut cw);
        let expected_cw = [
            f128_from_lo_hi(0x1111222233334444, 0x5555666677778888),
            f128_from_lo_hi(0x8888888888888888, 0x8888888888888889),
            f128_from_lo_hi(0xd6bd146b652a7624, 0xe92e36f405842780),
            f128_from_lo_hi(0xb5ea0ecdcca5ec90, 0xb3969b3b3a7af78c),
            f128_from_lo_hi(0x0be50231712fb6a9, 0x5960cce7a6bc2a5e),
            f128_from_lo_hi(0x8cdb08b3a62d8efc, 0x97e2a8cdd947ca73),
            f128_from_lo_hi(0x1a3cb418b6943515, 0xde31857bd4410539),
            f128_from_lo_hi(0x67cc0e9673a25b38, 0x97d6a2706bbb3519),
        ];
        assert_eq!(cw, expected_cw);
    }

    #[test]
    fn veil_simulator_single_use_exact_bijection_all_profiles() {
        let s1 = [
            f128_from_lo_hi(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
            f128_from_lo_hi(0xdead_beef_cafe_babe, 0x1337_c0de_4242_9999),
        ];
        let s2 = [
            f128_from_lo_hi(0xaaaa_bbbb_cccc_dddd, 0x1111_2222_3333_4444),
            f128_from_lo_hi(0x5555_6666_7777_8888, 0x9999_0000_ffff_eeee),
        ];

        for profile in Profile::ALL {
            let p = profile.params();
            let ntt = profile.build_ntt();
            let v_r = VerifierRand::sample_distinct(&p, &[0x31u8; 32]);
            let equiv = LchZkCodeEquiv::from_queries_and_ood(&ntt, &p, &v_r.queries, &v_r.ood_points)
                .expect("LCH evaluation submatrix must be invertible for distinct points");

            let p_r = ProverRand::sample(&p, &[0x42u8; 32]);
            let sim_img = real_to_sim(&equiv, &ntt, &p, &s1, &v_r, &p_r);
            let recovered = sim_to_real(&equiv, &ntt, &p, &s1, &v_r, &sim_img);
            assert_eq!(recovered, p_r, "simToReal(realToSim(pR)) != pR for {}", profile.name());

            // Exact Theorem 3A identity: realView(s, pR, vR) == simView(vR, realToSim(pR))
            let rv = real_view(&ntt, &p, &s1, &p_r, &v_r);
            let sv = sim_view(&ntt, &p, &v_r, &sim_img);
            assert_eq!(rv, sv, "realView != simView(realToSim) for {}", profile.name());
            assert!(verify_view(&ntt, &p, &rv));

            // Right-inverse + witness independence:
            // Any uniform SimRand maps to valid honest prover randomness for BOTH s1 and s2,
            // producing the EXACT SAME verifier view without ever inspecting the secret!
            let sim_r = SimRand::sample(&p, v_r.queries.len(), &[0x55u8; 32]);
            let p_r1 = sim_to_real(&equiv, &ntt, &p, &s1, &v_r, &sim_r);
            let p_r2 = sim_to_real(&equiv, &ntt, &p, &s2, &v_r, &sim_r);
            assert_ne!(p_r1.p_pk, p_r2.p_pk);
            assert_eq!(real_to_sim(&equiv, &ntt, &p, &s1, &v_r, &p_r1), sim_r);
            assert_eq!(real_to_sim(&equiv, &ntt, &p, &s2, &v_r, &p_r2), sim_r);

            let sv_ind = sim_view(&ntt, &p, &v_r, &sim_r);
            assert!(verify_view(&ntt, &p, &sv_ind));
            assert_eq!(real_view(&ntt, &p, &s1, &p_r1, &v_r), sv_ind);
            assert_eq!(real_view(&ntt, &p, &s2, &p_r2, &v_r), sv_ind);

            // Full Merkle-authenticated ROM signature simulation passes concrete verifier!
            let rom_sim = simulate_signature_rom(profile, &ntt, &v_r, [0x66u8; 32]);
            assert!(verify_with_programmed_challenges(
                &rom_sim.pk,
                &ntt,
                &rom_sim.sig,
                &rom_sim.challenges
            ));
        }
    }

    #[test]
    fn veil_simulator_multi4_exact_bijection() {
        let profile = Profile::Multi4Udr128;
        let p = profile.params();
        let ntt = profile.build_ntt();
        let t_uses = p.max_uses; // 4 uses: 4 * 123 = 492 <= 510 = k

        let s1 = [
            f128_from_lo_hi(0x1111_2222_3333_4444, 0x5555_6666_7777_8888),
            f128_from_lo_hi(0x9999_aaaa_bbbb_cccc, 0xdddd_eeee_ffff_0001),
        ];
        let s2 = [
            f128_from_lo_hi(0x0f0e_0d0c_0b0a_0908, 0x0706_0504_0302_0100),
            f128_from_lo_hi(0xf0e0_d0c0_b0a0_9080, 0x7060_5040_3020_1000),
        ];

        let v_rs = sample_disjoint_multi_verifiers(&p, t_uses, &[0x71u8; 32]);
        let equiv = build_multi_equiv(&ntt, &p, &v_rs)
            .expect("492x492 LCH evaluation matrix must be invertible");
        assert_eq!(equiv.num_points(), 4 * 123);
        assert_eq!(equiv.resid_len(), 510 - 492);

        // Theorem 3B forward/inverse bijection check.
        let p_r = MultiProverRand::sample(&p, t_uses, &[0x82u8; 32]);
        let sim_img = multi_real_to_sim(&equiv, &ntt, &p, &s1, &v_rs, &p_r);
        let recovered = multi_sim_to_real(&equiv, &ntt, &p, &s1, &v_rs, &sim_img);
        assert_eq!(recovered, p_r);

        let rvs = multi_real_view(&ntt, &p, &s1, &p_r, &v_rs);
        let svs = multi_sim_view(&ntt, &p, &v_rs, &sim_img);
        assert_eq!(rvs, svs);
        for v in &rvs {
            assert!(verify_view(&ntt, &p, v));
        }

        // Right-inverse + joint 4-signature witness independence!
        let counts: Vec<usize> = v_rs.iter().map(|v| v.queries.len()).collect();
        let sim_r = MultiSimRand::sample(&p, &counts, &[0x93u8; 32]);
        let p_r1 = multi_sim_to_real(&equiv, &ntt, &p, &s1, &v_rs, &sim_r);
        let p_r2 = multi_sim_to_real(&equiv, &ntt, &p, &s2, &v_rs, &sim_r);
        assert_eq!(multi_real_to_sim(&equiv, &ntt, &p, &s1, &v_rs, &p_r1), sim_r);
        assert_eq!(multi_real_to_sim(&equiv, &ntt, &p, &s2, &v_rs, &p_r2), sim_r);

        let svs_ind = multi_sim_view(&ntt, &p, &v_rs, &sim_r);
        assert_eq!(multi_real_view(&ntt, &p, &s1, &p_r1, &v_rs), svs_ind);
        assert_eq!(multi_real_view(&ntt, &p, &s2, &p_r2, &v_rs), svs_ind);
        for v in &svs_ind {
            assert!(verify_view(&ntt, &p, v));
        }
    }
}
