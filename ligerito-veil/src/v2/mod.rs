//! VEIL-Ligerito v2: stateless, circuit-based BLAKE3-preimage signatures.
//!
//! Ported from `angeris/silly-ligerito-veil-signature` (`crates/veil-ligerito`, MIT OR Apache-2.0).
//! The prover shows knowledge of a 64-byte `sk` with `pk = BLAKE3(sk)` inside a fresh per-signature
//! VEIL commitment: a 14,592-constraint carry-free BLAKE3 R1CS, a zerocheck + lincheck PIOP whose
//! messages are masked by a pre-committed hiding vector, and a 24-lane BLAKE3 Merkle commitment.
//!
//! Signatures are byte-compatible with upstream (`tests` pin this). The security argument
//! (UDR parameters, VEIL Lemmas 3.4 / 3.6 / 3.9 / 4.3 / 4.7) is upstream's; see the crate README for
//! what this repository checks independently.

pub mod blake3;
pub mod blake3_r1cs;
pub mod field;
pub mod merkle;
pub mod ntt;
pub mod protocol;
pub mod simulator;
pub mod sumcheck;
pub mod transcript;
pub mod veil_zk;

pub use blake3::{Blake3Xof, Hash};
pub use blake3_r1cs::{LOG_VARS, N_ACTIVE_VARS, N_CONSTRAINTS, N_VARS, blake3_hash_64};
pub use field::F128;
pub use ntt::AdditiveNtt;
pub use protocol::{
    DOMAIN_LABEL, KeyPair, Params, Profile, ProverScratch, PublicKey, S_EXPOSED, Signature,
    SizeBreakdown, VerifierScratch, verify, verify_with_scratch,
};

#[cfg(test)]
/// Transcript digest of the pinned signature (its standard BLAKE3 is
/// `f5e365bbbb1609b9851265b217e90fffb81e35c6985d0fb0d45ca196a87aad28`, 97,317 bytes).
const PINNED_SIG_DIGEST: F128 = F128::new(4406018499689429328, 6985441030552475431);

#[cfg(test)]
/// Length and transcript digest of the pinned `CompactUdr128` signature.
const PINNED_COMPACT: (usize, F128) = (96_261, F128::new(4945404501707978627, 16705462340516366618));

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::*;

    #[test]
    fn field_laws_and_simd_matches_portable() {
        let mut xof = Blake3Xof::from_seed(&[0x42u8; 32], 1);
        for _ in 0..500 {
            let a = xof.next_f128();
            let b = xof.next_f128();
            let c = xof.next_f128();

            assert_eq!(a * b, a.mul_portable(b));
            assert_eq!(a * b, b * a);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!(a + a, F128::ZERO);
            assert_eq!(a * F128::ONE, a);
            assert_eq!(a * F128::ZERO, F128::ZERO);
        }

        for _ in 0..20 {
            let a = xof.next_f128();
            if !a.is_zero() {
                assert_eq!(a * a.inv(), F128::ONE);
            }
        }
    }

    #[test]
    fn blake3_neon8_matches_scalar_including_24lane_leaves() {
        let mut xof = Blake3Xof::from_seed(&[0x77u8; 32], 2);
        let mut cv = [0u32; 8];
        for w in cv.iter_mut() {
            *w = xof.next_u64() as u32;
        }
        let mut blocks = [[0u32; 16]; 8];
        let mut counters = [0u64; 8];
        for lane in 0..8 {
            counters[lane] = xof.next_u64();
            for w in 0..16 {
                blocks[lane][w] = xof.next_u64() as u32;
            }
        }
        let mut batch_out = [[0u8; 32]; 8];
        blake3::compress8_cv(
            &cv,
            &blocks,
            &counters,
            32,
            blake3::FLAG_CHUNK_START | blake3::FLAG_CHUNK_END,
            &mut batch_out,
        );
        for lane in 0..8 {
            let st = blake3::compress(
                &cv,
                &blocks[lane],
                counters[lane],
                32,
                blake3::FLAG_CHUNK_START | blake3::FLAG_CHUNK_END,
            );
            let scalar = blake3::le_bytes_from_words_8(&[
                st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7],
            ]);
            assert_eq!(batch_out[lane], scalar);
        }

        // Verify 8-way NEON 24-lane leaf hashing matches scalar bit-for-bit.
        let mut blocks6 = [[[0u32; 16]; 8]; 6];
        for b in 0..6 {
            for j in 0..8 {
                for w in 0..16 {
                    blocks6[b][j][w] = xof.next_u64() as u32;
                }
            }
        }
        let mut leaves_out = [[0u8; 32]; 8];
        blake3::hash_24lane_leaves8(&blocks6, &counters, &mut leaves_out);
        for j in 0..8 {
            let mut single = [[0u32; 16]; 6];
            for b in 0..6 {
                single[b] = blocks6[b][j];
            }
            assert_eq!(leaves_out[j], blake3::hash_24lane_leaf(counters[j], &single));
        }

        // PoW 8-way check matches scalar.
        let target = 1u64 << (64 - 10);
        let mut base = 0u64;
        for _ in 0..2000 {
            let neon_res = blake3::pow_check8(&cv, base, target);
            let mut scalar_res = None;
            for j in 0..8u64 {
                let n = base + j;
                if blake3::pow_hash_u64_be(&cv, n) < target {
                    scalar_res = Some(n);
                    break;
                }
            }
            assert_eq!(neon_res, scalar_res);
            base += 8;
        }
    }

    #[test]
    fn simd_ntt_matches_scalar_reference() {
        let mut xof = Blake3Xof::from_seed(&[0x5Du8; 32], 9);
        for log_n in [1usize, 2, 3, 5, 13] {
            let ntt = AdditiveNtt::standard(log_n);
            let n = 1usize << log_n;
            for start in 0..=log_n {
                let data: Vec<F128> = (0..n).map(|_| xof.next_f128()).collect();
                let mut a = data.clone();
                let mut b = data;
                ntt.forward_from_layer(&mut a, start);
                ntt.forward_from_layer_scalar(&mut b, start);
                assert_eq!(a, b, "log_n {log_n} start {start}");
            }
        }
        for _ in 0..200 {
            let (x, y) = (xof.next_f128(), xof.next_f128());
            assert_eq!(x * y, x.mul_portable(y));
        }
    }

    #[test]
    fn domain_encoding_matches_pointwise_eval() {
        // The verifier reads query columns from full-domain encodings; this is the identity it
        // relies on, for every coefficient length the protocol uses (and a few odd ones).
        let ntt = AdditiveNtt::standard(13);
        let had = veil_zk::HadamardCode::new(13);
        let mut xof = Blake3Xof::from_seed(&[0xE1u8; 32], 4);
        for k in [1usize, 2, 7, 136, 144, 271, 287, 1160, 1168, 1124, 1132, 2048] {
            let coeffs: Vec<F128> = (0..k).map(|_| xof.next_f128()).collect();
            let mut enc = vec![F128::ZERO; 1 << 13];
            ntt.rs_encode_arbitrary(&coeffs, &mut enc);
            for t in 0..64 {
                let j = if t < 4 { [0, 1, 8190, 8191][t] } else { (xof.next_u64() as usize) & 8191 };
                assert_eq!(enc[j], ntt.eval_lch_poly(&coeffs, F128::new(j as u64, 0)), "k {k} j {j}");
            }
            if k <= 287 {
                let v = [xof.next_f128(), xof.next_f128(), xof.next_f128(), xof.next_f128()];
                for j in [0usize, 3, 777, 8191] {
                    assert_eq!(had.eval_had_at_encoded(&v, enc[j], j), had.eval_had_at(&ntt, &v, &coeffs, j));
                }
            }
        }
    }

    #[test]
    fn ntt_inverse_and_hadamard_code_identities() {
        let log_n = 13;
        let n = 1usize << log_n;
        let ntt = AdditiveNtt::standard(log_n);
        let had = veil_zk::HadamardCode::new(log_n);
        let mut xof = Blake3Xof::from_seed(&[0xABu8; 32], 3);

        // Verify forward/inverse roundtrip on 512-point NTT.
        let mut orig = [F128::ZERO; 512];
        for slot in orig.iter_mut() {
            *slot = xof.next_f128();
        }
        let mut work = orig;
        had.ntt_512.forward_from_layer(&mut work, 0);
        had.ntt_512.inverse(&mut work);
        assert_eq!(work, orig);

        // Verify arbitrary-length RS encode matches eval_lch_poly everywhere.
        let msg: Vec<F128> = (0..1168).map(|_| xof.next_f128()).collect();
        let mut cw = vec![F128::ZERO; n];
        ntt.rs_encode_arbitrary(&msg, &mut cw);
        for j in [0, 1, 7, 511, 4095, 8191] {
            assert_eq!(ntt.eval_lch_poly(&msg, F128::new(j as u64, 0)), cw[j]);
        }

        // Verify multiplicative k-ZK code C_had and product code C★ reduction D.
        let k_pad = 144;
        let k_star = 2 * (4 + k_pad) - 1;
        let a = [xof.next_f128(), xof.next_f128(), xof.next_f128(), xof.next_f128()];
        let b = [xof.next_f128(), xof.next_f128(), xof.next_f128(), xof.next_f128()];
        let c = [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]];
        let pa: Vec<F128> = (0..k_pad).map(|_| xof.next_f128()).collect();
        let pb: Vec<F128> = (0..k_pad).map(|_| xof.next_f128()).collect();
        let pc: Vec<F128> = (0..k_pad).map(|_| xof.next_f128()).collect();

        let mut ca = vec![F128::ZERO; n];
        let mut cb = vec![F128::ZERO; n];
        let mut cc = vec![F128::ZERO; n];
        had.encode_had(&ntt, &a, &pa, &mut ca);
        had.encode_had(&ntt, &b, &pb, &mut cb);
        had.encode_had(&ntt, &c, &pc, &mut cc);

        for j in [0, 13, 512, 7777] {
            assert_eq!(had.eval_had_at(&ntt, &a, &pa, j), ca[j]);
        }

        let mut h_coeffs = vec![F128::ZERO; k_star];
        had.hadamard_residual_coeffs(&ca, &cb, &cc, k_star, &mut h_coeffs);
        // Because a ∘ b == c, D(h_coeffs) MUST be [0, 0, 0, 0]!
        assert_eq!(had.reduce_star(&ntt, &h_coeffs), [F128::ZERO; 4]);
        // And C★(h_coeffs) MUST match ca ∘ cb + cc on ALL 8,192 points!
        let mut c_star = vec![F128::ZERO; n];
        ntt.rs_encode_arbitrary(&h_coeffs, &mut c_star);
        for j in 0..n {
            assert_eq!(c_star[j], ca[j] * cb[j] + cc[j]);
        }

        // Flip c[2] by 1 -> D(h_coeffs) MUST equal [0, 0, 1, 0]!
        let mut c_bad = c;
        c_bad[2] += F128::ONE;
        had.encode_had(&ntt, &c_bad, &pc, &mut cc);
        had.hadamard_residual_coeffs(&ca, &cb, &cc, k_star, &mut h_coeffs);
        assert_eq!(
            had.reduce_star(&ntt, &h_coeffs),
            [F128::ZERO, F128::ZERO, F128::ONE, F128::ZERO]
        );
    }

    #[test]
    fn blake3_r1cs_completeness_and_soundness_sanity() {
        let mut xof = Blake3Xof::from_seed(&[0x33u8; 32], 4);
        let mut z_bits = vec![0u8; N_VARS];

        for trial in 0..5 {
            let mut sk = [0u8; 64];
            xof.fill_bytes(&mut sk);
            let pk_direct = blake3_hash_64(&sk);
            let pk_witness = blake3_r1cs::generate_witness_bits(&sk, &mut z_bits);
            assert_eq!(pk_direct, pk_witness, "trial {trial} digest mismatch");
            assert!(blake3_r1cs::check_witness_satisfies_r1cs(&z_bits, &pk_direct));

            // Flipping any bit in sk, pk, or internal G witness MUST break R1CS!
            for flip_idx in [
                0,
                1,
                100,
                blake3_r1cs::SK_BASE,
                blake3_r1cs::SK_BASE + 255,
                blake3_r1cs::G_WITNESS_BASE + 17,
                blake3_r1cs::G_WITNESS_BASE + 5000,
                blake3_r1cs::N_ACTIVE_VARS - 1,
            ] {
                z_bits[flip_idx] ^= 1;
                assert!(
                    !blake3_r1cs::check_witness_satisfies_r1cs(&z_bits, &pk_direct),
                    "flip at wire {flip_idx} was not caught by R1CS!"
                );
                z_bits[flip_idx] ^= 1;
            }
        }
    }

    #[test]
    fn stateless_unbounded_sign_verify_and_tamper_resistance() {
        for profile in [Profile::SecureUdr128, Profile::CompactUdr128] {
            let kp = KeyPair::generate(profile, &[0x11u8; 32]);
            let mut p_scratch = ProverScratch::new(profile);
            let mut v_scratch = VerifierScratch::new(profile);

            // Sign 5 distinct messages with the SAME 32-byte pk (unbounded stateless!).
            for i in 0u8..5 {
                let msg = [b'm', b's', b'g', b'-', b'0' + i];
                let seed = [i.wrapping_add(0xA0); 32];
                let sig = kp.sign_with_scratch(&msg, &seed, &mut p_scratch);

                assert!(verify_with_scratch(&kp.pk, &msg, &sig, &mut v_scratch));

                // Wire serialization roundtrip.
                let bytes = sig.to_bytes();
                let decoded = Signature::from_bytes(&bytes).expect("decode failed");
                assert_eq!(decoded, sig);
                assert!(verify_with_scratch(&kp.pk, &msg, &decoded, &mut v_scratch));

                // Wrong message MUST fail.
                assert!(!verify_with_scratch(&kp.pk, b"wrong msg", &sig, &mut v_scratch));
            }

            // Exhaustive tamper checks on a single signature.
            let msg = b"stateless veil blake3 circuit signature";
            let sig = kp.sign_with_scratch(msg, &[0x55u8; 32], &mut p_scratch);
            assert!(verify_with_scratch(&kp.pk, msg, &sig, &mut v_scratch));

            // 1. Wrong public key (flip 1 bit of BLAKE3 digest).
            let mut bad_pk = kp.pk;
            bad_pk.digest[0] ^= 1;
            assert!(!verify_with_scratch(&bad_pk, msg, &sig, &mut v_scratch));

            // 2. Tamper masked PIOP vector v_masked.
            let mut bad = sig.clone();
            bad.v_masked[protocol::VA_IDX] += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            // 3. Tamper witness PCS folded row g_data.
            let mut bad = sig.clone();
            bad.g_data[0] += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            // 4. Tamper VEIL ZkR1CSEval alpha_a / beta_dot / gamma_had / phi / x_dot / x_had.
            let mut bad = sig.clone();
            bad.alpha_a += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.beta_dot += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.gamma_had += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.phi[0] += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.x_dot_data[0] += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.x_had_data[0] += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            // 5. Tamper opened leaf lane & Merkle sibling & PoW nonces.
            let mut bad = sig.clone();
            bad.opened_cols[0][0] += F128::ONE;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.siblings[0][0] ^= 1;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.fold_pow_nonce ^= 1;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));

            let mut bad = sig.clone();
            bad.query_pow_nonce ^= 1;
            assert!(!verify_with_scratch(&kp.pk, msg, &bad, &mut v_scratch));
        }
    }

    // ---- Checks added in this repository (not from upstream) -------------------------------

    fn digest_bytes(bytes: &[u8]) -> F128 {
        let mut ch = transcript::FsChallenger::new(b"v2-test-vector");
        ch.observe_bytes(bytes);
        ch.sample_f128()
    }

    #[test]
    fn pinned_vector_matches_upstream_output() {
        // Generated by upstream `veil-ligerito` (commit 6314bf5) and by this port: identical bytes.
        let kp = KeyPair::generate(Profile::SecureUdr128, &[0x5au8; 32]);
        assert_eq!(
            kp.pk.to_bytes()[..8],
            [0x00, 0x34, 0x32, 0xe3, 0x59, 0x59, 0xf4, 0x0d]
        );
        let msg: Vec<u8> = (0..3u8).collect();
        let sig = kp.sign(&msg, &[0xc3u8; 32]).to_bytes();
        assert_eq!(sig.len(), 97_317);
        assert_eq!(digest_bytes(&sig), PINNED_SIG_DIGEST);
    }

    #[test]
    fn wrong_key_witness_and_profile_swap_are_rejected() {
        let mut z_bits = vec![0u8; N_VARS];
        let sk = [0x21u8; 64];
        let mut other = sk;
        other[63] ^= 0x80;
        blake3_r1cs::generate_witness_bits(&sk, &mut z_bits);
        assert!(blake3_r1cs::check_witness_satisfies_r1cs(&z_bits, &blake3_hash_64(&sk)));
        assert!(!blake3_r1cs::check_witness_satisfies_r1cs(&z_bits, &blake3_hash_64(&other)));

        let kp = KeyPair::from_secret(Profile::SecureUdr128, sk);
        let sig = kp.sign(b"m", &[1u8; 32]);
        let mut swapped = kp.pk;
        swapped.profile = Profile::CompactUdr128;
        assert!(verify(&kp.pk, b"m", &sig));
        assert!(!verify(&swapped, b"m", &sig));
        let mut relabeled = sig.clone();
        relabeled.profile = Profile::CompactUdr128;
        assert!(!verify(&swapped, b"m", &relabeled));
    }

    #[test]
    fn every_field_and_random_byte_flips_are_rejected() {
        let p = Profile::SecureUdr128;
        let kp = KeyPair::generate(p, &[0x77u8; 32]);
        let mut vs = VerifierScratch::new(p);
        let msg = b"field-by-field tamper";
        let sig = kp.sign(msg, &[9u8; 32]);
        assert!(verify_with_scratch(&kp.pk, msg, &sig, &mut vs));
        let rejects = |bad: &Signature, vs: &mut VerifierScratch| !verify_with_scratch(&kp.pk, msg, bad, vs);

        for i in 0..protocol::S_EXPOSED {
            let mut bad = sig.clone();
            bad.v_masked[i] += F128::ONE;
            assert!(rejects(&bad, &mut vs), "v_masked[{i}]");
        }
        let last_col = sig.opened_cols.len() - 1;
        for col in [0, last_col] {
            for lane in 0..protocol::OPENED_LANES {
                let mut bad = sig.clone();
                bad.opened_cols[col][lane] += F128::ONE;
                assert!(rejects(&bad, &mut vs), "opened_cols[{col}][{lane}]");
            }
        }
        let mut bad = sig.clone();
        bad.root[31] ^= 1;
        assert!(rejects(&bad, &mut vs), "root");
        let mut bad = sig.clone();
        *bad.siblings.last_mut().unwrap() = [0u8; 32];
        assert!(rejects(&bad, &mut vs), "last sibling");
        for (name, f) in [
            ("g_pad", (|s: &mut Signature| s.g_pad[0] += F128::ONE) as fn(&mut Signature)),
            ("g_data last", |s| *s.g_data.last_mut().unwrap() += F128::ONE),
            ("alpha_b", |s| s.alpha_b += F128::ONE),
            ("alpha_c", |s| s.alpha_c += F128::ONE),
            ("beta_had", |s| s.beta_had += F128::ONE),
            ("x_dot_pad", |s| s.x_dot_pad[0] += F128::ONE),
            ("x_dot_data last", |s| *s.x_dot_data.last_mut().unwrap() += F128::ONE),
            ("x_had_pad", |s| s.x_had_pad[0] += F128::ONE),
            ("x_had_data[3]", |s| s.x_had_data[3] += F128::ONE),
            ("phi last", |s| *s.phi.last_mut().unwrap() += F128::ONE),
        ] {
            let mut bad = sig.clone();
            f(&mut bad);
            assert!(rejects(&bad, &mut vs), "{name}");
        }

        // Random single-bit flips anywhere in the encoding: either undecodable or rejected.
        let bytes = sig.to_bytes();
        let mut xof = Blake3Xof::from_seed(&[0x99u8; 32], 7);
        for _ in 0..300 {
            let pos = (xof.next_u64() as usize) % bytes.len();
            let mut b = bytes.clone();
            b[pos] ^= 1 << (xof.next_u64() % 8);
            if let Some(bad) = Signature::from_bytes(&b) {
                assert!(rejects(&bad, &mut vs), "byte {pos}");
            }
        }
        assert!(Signature::from_bytes(&bytes[..bytes.len() - 1]).is_none());
    }

    #[test]
    fn programmed_transcript_replays_fiat_shamir_exactly() {
        use transcript::{FIELD_CHALLENGES, ProgrammedTranscript, RecordingTranscript, FsChallenger};
        let p = Profile::SecureUdr128;
        let kp = KeyPair::generate(p, &[0x13u8; 32]);
        let mut ps = ProverScratch::new(p);
        let mut vs = VerifierScratch::new(p);
        let msg = b"replay";

        let mut rec = RecordingTranscript::new(FsChallenger::new(protocol::DOMAIN_LABEL));
        let fs_sig = kp.sign_with_transcript(msg, &[2u8; 32], &mut ps, &mut rec);
        assert_eq!(fs_sig, kp.sign(msg, &[2u8; 32]));
        assert_eq!(rec.recorded.field.len(), FIELD_CHALLENGES);
        assert_eq!(rec.recorded.queries.len(), p.params().num_queries);

        // The verifier draws exactly the challenges the prover drew.
        let mut vrec = RecordingTranscript::new(FsChallenger::new(protocol::DOMAIN_LABEL));
        assert!(protocol::verify_with_transcript(&kp.pk, msg, &fs_sig, &mut vs, &mut vrec));
        assert_eq!(vrec.recorded, rec.recorded);

        // Replaying them reproduces the signature (PoW nonces are 0 in the interactive model).
        let mut prog = ProgrammedTranscript::new(rec.recorded.clone());
        let mut view = kp.sign_with_transcript(msg, &[2u8; 32], &mut ps, &mut prog);
        assert_eq!((view.fold_pow_nonce, view.query_pow_nonce), (0, 0));
        view.fold_pow_nonce = fs_sig.fold_pow_nonce;
        view.query_pow_nonce = fs_sig.query_pow_nonce;
        assert_eq!(view, fs_sig);
        prog.rewind();
        assert!(simulator::verify_view(&kp.pk, msg, &fs_sig, &mut prog, &mut vs));
    }

    #[test]
    fn simulator_produces_accepting_views_without_the_secret_key() {
        use transcript::ProgrammedTranscript;
        for p in [Profile::SecureUdr128, Profile::CompactUdr128] {
            let params = p.params();
            let kp = KeyPair::generate(p, &[0x31u8; 32]);
            let pk = kp.pk; // the simulator only ever sees this
            let mut ps = ProverScratch::new(p);
            let mut vs = VerifierScratch::new(p);
            for t in 0..3u8 {
                let mut ch = ProgrammedTranscript::random(params.log_domain, params.num_queries, &[t; 32]);
                let sim = simulator::simulate_signature(&pk, b"sim", &[t ^ 0x80; 32], &mut ch, &mut ps);
                ch.rewind();
                assert!(simulator::verify_view(&pk, b"sim", &sim, &mut ch.clone(), &mut vs), "{} t={t}", p.name());

                // Honest view on the same challenges also accepts; the two differ.
                let mut ch2 = ch.clone();
                let honest = kp.sign_with_transcript(b"sim", &[t; 32], &mut ps, &mut ch2);
                assert!(simulator::verify_view(&pk, b"sim", &honest, &mut ch.clone(), &mut vs));
                assert_ne!(honest.v_masked, sim.v_masked);

                // Programmed challenges are not Fiat-Shamir: the simulated view is not a signature.
                assert!(!verify_with_scratch(&pk, b"sim", &sim, &mut vs));
                // And the programmed verifier still checks everything else.
                let mut bad = sim.clone();
                bad.v_masked[5] += F128::ONE;
                assert!(!simulator::verify_view(&pk, b"sim", &bad, &mut ch.clone(), &mut vs));
                let mut bad = sim.clone();
                bad.opened_cols[0][3] += F128::ONE;
                assert!(!simulator::verify_view(&pk, b"sim", &bad, &mut ch.clone(), &mut vs));
                // A view simulated under one challenge list fails under another.
                let mut other = ProgrammedTranscript::random(params.log_domain, params.num_queries, &[t ^ 0x55; 32]);
                assert!(!simulator::verify_view(&pk, b"sim", &sim, &mut other, &mut vs));
            }
        }
    }

    #[test]
    fn tree_leaves_match_verifier_column_hash() {
        // The prover hashes leaves with the SIMD chunk kernel, the verifier with scalar
        // `hash_column_24`; every leaf and every parent must agree.
        let n = 64usize;
        let mut xof = Blake3Xof::from_seed(&[0x3Cu8; 32], 11);
        let data: Vec<Vec<F128>> = (0..24).map(|_| (0..n).map(|_| xof.next_f128()).collect()).collect();
        let rows: [&[F128]; 24] = core::array::from_fn(|r| data[r].as_slice());
        let mut tree = vec![[0u8; 32]; 2 * n - 1];
        let root = merkle::build_24lane_tree(&rows, &mut tree);
        let mut level: Vec<Hash> = (0..n)
            .map(|j| merkle::hash_column_24(j as u64, &core::array::from_fn(|r| data[r][j])))
            .collect();
        assert_eq!(&tree[..n], &level[..]);
        while level.len() > 1 {
            level = level.chunks(2).map(|p| blake3::hash_parent(&p[0], &p[1])).collect();
        }
        assert_eq!(root, level[0]);
    }

    #[test]
    fn simulator_accepts_any_public_key() {
        use transcript::ProgrammedTranscript;
        let p = Profile::SecureUdr128;
        let params = p.params();
        // A digest nobody knows a preimage for.
        let pk = PublicKey { profile: p, digest: [0xEEu8; 32] };
        let mut ps = ProverScratch::new(p);
        let mut vs = VerifierScratch::new(p);
        let mut ch = ProgrammedTranscript::random(params.log_domain, params.num_queries, &[0xA1; 32]);
        let view = simulator::simulate_signature(&pk, b"no preimage", &[7u8; 32], &mut ch, &mut ps);
        ch.rewind();
        assert!(simulator::verify_view(&pk, b"no preimage", &view, &mut ch, &mut vs));
        assert!(!verify(&pk, b"no preimage", &view));
    }

    #[test]
    fn pinned_compact_vector() {
        // Byte-identical to upstream (cross-checked with the upstream crate for both profiles).
        let kp = KeyPair::generate(Profile::CompactUdr128, &[0x5au8; 32]);
        let msg: Vec<u8> = (0..3u8).collect();
        let sig = kp.sign(&msg, &[0xc3u8; 32]).to_bytes();
        assert_eq!((sig.len(), digest_bytes(&sig)), PINNED_COMPACT);
    }
}
