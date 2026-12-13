//! 128-bit BLAKE3 WOTS+C, Chained Accounts, and 2-Level Per-View Merkle Consensus Votes
//! with runtime-dispatched 16-way AVX-512F / 8-way AVX2 / 4-way NEON SIMD.
//!
//! Implements the hash-only post-quantum primitives sketched in `commonwarexyz/monorepo#6022`
//! powered by in-register ZMM/YMM/NEON BLAKE3 kernels (zero transposes between chain steps,
//! zero `RUSTFLAGS` required under `std`, `#![no_std]` + `alloc` compatible).

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod account;
pub mod archive;
pub mod bonsai;
pub mod consensus;
pub mod simd_blake3;
pub mod wots;

pub use account::{ACCOUNT_AUTH_BYTES, AccountAuth, AccountState, verify_accounts_batch};
pub use archive::{PathArchive, VotePath};
pub use bonsai::{
    BONSAI_FORS_HEIGHT, BONSAI_FORS_TREES, BONSAI_HT_LAYERS, BONSAI_HT_SUBTREE_HEIGHT,
    BONSAI_NODE_BYTES, BONSAI_PK_BYTES, BONSAI_SIG_BYTES, BONSAI_WOTS_CHAINS,
    BONSAI_WOTS_MAX_STEP, BONSAI_WOTS_SIG_BYTES, BONSAI_WOTS_TARGET_SUM, BonsaiForsTreeSig,
    BonsaiHtLayerSig, BonsaiKeyPair, BonsaiPublicKey, BonsaiSignature, BonsaiWotsSig,
    verify_bonsai,
};
pub use consensus::{
    EpochRegistration, EpochSigner, EpochTree, FAULT_BODY_BYTES, FINALIZE_FAST_BODY_BYTES,
    FINALIZE_FULL_BODY_BYTES, FinalizeFastVote, FinalizeFullVote, LOWER_PATH_BYTES,
    NOTARIZE_BODY_BYTES, NULLIFY_BODY_BYTES, NotarizeVote, NullifyFinalizeFault, NullifyVote,
    SUBTREE_DEPTH, VIEWS_PER_SUBTREE, ValidatorSubtree, ViewSigningKeys, fold_path,
    verify_finalize_fast, verify_finalize_full, verify_finalize_full_batch, verify_notarize,
    verify_notarize_batch, verify_nullify, verify_nullify_finalize_fault, verify_path,
};
pub use simd_blake3::{Hash16, Hash32, active_backend_name};
pub use wots::{
    CHAINS, Domain, HASH_BYTES, MAX_STEP, SIGNATURE_BYTES, TARGET_SUM, VERIFY_HASHES, WotsKeyPair,
    WotsPrecomputed, WotsPublicKey, WotsSignature, recover_pk, recover_pks_batch, verify_batch,
    verify_one,
};

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::simd_blake3::{
        ChainJob, grind_salt_scalar, walk_chains_16_scalar,
        walk_chains_pool_scalar,
    };

    #[test]
    fn simd_backends_match_scalar_bit_exact() {
        let entity = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
        let slot_lo = 42u32;
        let slot_hi = 7u32;
        let start_steps = [0, 12, 33, 5, 200, 255, 1, 99, 17, 128, 64, 190, 254, 0, 88, 120];
        let counts = [255, 243, 222, 250, 55, 0, 254, 156, 238, 127, 191, 65, 1, 10, 167, 135];
        let mut init_vals = [[0u32; 4]; 16];
        for i in 0..16 {
            init_vals[i] = [i as u32 + 1, i as u32 * 3, 0xdead_beef ^ i as u32, 0xcafe_0000 + i as u32];
        }

        let mut expected = init_vals;
        walk_chains_16_scalar(&entity, slot_lo, slot_hi, &start_steps, &counts, &mut expected);

        let mut got = init_vals;
        simd_blake3::walk_chains_16(&entity, slot_lo, slot_hi, &start_steps, &counts, &mut got);
        assert_eq!(got, expected);

        // Build 37 heterogeneous pool jobs (non-multiple of 16, includes 0-step jobs)
        let mut jobs = Vec::new();
        for j in 0..37usize {
            jobs.push(ChainJob {
                entity: [j as u32, j as u32 + 1, j as u32 + 2, j as u32 + 3],
                slot_lo: (j * 7) as u32,
                slot_hi: 1,
                chain: (j % 16) as u32,
                start_step: (j * 13 % 256) as u32,
                steps: if j % 9 == 0 { 0 } else { (j * 19 % 200) as u32 },
                val: [j as u32 ^ 0x1234, j as u32 * 5, 0xabcd, 0xef01],
            });
        }
        let mut jobs_expected = jobs.clone();
        walk_chains_pool_scalar(&mut jobs_expected);

        let mut jobs_got = jobs.clone();
        simd_blake3::walk_chains_pool(&mut jobs_got);
        for (a, b) in jobs_got.iter().zip(jobs_expected.iter()) {
            assert_eq!(a.val, b.val);
        }

        // Salt grinding consistency
        let msg_cv = wots::prehash_message(&Domain::new([0x42u8; 16], 99), b"test message");
        let salt_base = [0x0102_0304, 0x0506_0708, 0x090a_0b0c, 0x0d0e_0f10];
        let exp_salt = grind_salt_scalar(&msg_cv, &salt_base, TARGET_SUM);
        let got_salt = simd_blake3::grind_salt(&msg_cv, &salt_base, TARGET_SUM);
        assert_eq!(got_salt, exp_salt);

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        {
            if let Some(tok) = simd_blake3::WotsX86Avx512::new() {
                let mut v = init_vals;
                tok.walk_chains_16(&entity, slot_lo, slot_hi, &start_steps, &counts, &mut v);
                assert_eq!(v, expected);
                let mut jv = jobs.clone();
                tok.walk_chains_pool(&mut jv);
                for (a, b) in jv.iter().zip(jobs_expected.iter()) {
                    assert_eq!(a.val, b.val);
                }
                assert_eq!(tok.grind_salt(&msg_cv, &salt_base, TARGET_SUM), exp_salt);
            }
            if let Some(tok) = simd_blake3::WotsX86Avx2::new() {
                let mut v = init_vals;
                tok.walk_chains_16(&entity, slot_lo, slot_hi, &start_steps, &counts, &mut v);
                assert_eq!(v, expected);
                let mut jv = jobs.clone();
                tok.walk_chains_pool(&mut jv);
                for (a, b) in jv.iter().zip(jobs_expected.iter()) {
                    assert_eq!(a.val, b.val);
                }
                assert_eq!(tok.grind_salt(&msg_cv, &salt_base, TARGET_SUM), exp_salt);
            }
        }
    }

    #[test]
    fn wots_sign_verify_tamper_and_batch() {
        let seed = [0x11u8; 32];
        let dom = Domain::new([0x22u8; 16], 1234);
        let kp = WotsKeyPair::derive(&seed, dom);
        let msg = b"block digest 0xdeadbeef";
        let sig = kp.sign(msg);

        // Deterministic retries emit identical bytes
        assert_eq!(sig.to_bytes(), kp.sign(msg).to_bytes());
        assert_eq!(sig.to_bytes().len(), 272);
        assert!(verify_one(&kp.pk, &dom, msg, &sig));

        // Tampering with msg, salt, chain, or domain fails
        assert!(!verify_one(&kp.pk, &dom, b"wrong msg", &sig));
        let mut bad_sig = sig;
        bad_sig.chains[7][3] ^= 1;
        assert!(!verify_one(&kp.pk, &dom, msg, &bad_sig));
        assert!(!verify_one(&kp.pk, &Domain::new([0x22u8; 16], 1235), msg, &sig));

        // Batch verify 25 independent signatures
        let kps: Vec<WotsKeyPair> = (0..25u64)
            .map(|i| WotsKeyPair::derive(&[i as u8; 32], Domain::new([i as u8; 16], i * 10)))
            .collect();
        let sigs: Vec<WotsSignature> = kps.iter().map(|k| k.sign(msg)).collect();
        let items: Vec<_> = kps
            .iter()
            .zip(sigs.iter())
            .map(|(k, s)| (&k.pk, k.domain, msg.as_slice(), s))
            .collect();
        assert!(verify_batch(&items));
    }

    #[test]
    fn chained_account_rotate_and_cpfp() {
        let seed = [0x99u8; 32];
        let label = [0xABu8; 16];
        let mut acct = AccountState::genesis(&seed, label);

        let auth0 = AccountState::sign_tx(&seed, label, 0, b"pay bob 10");
        assert_eq!(auth0.to_bytes().len(), 288);
        assert!(acct.verify_and_rotate(b"pay bob 10", &auth0));
        assert_eq!(acct.counter, 1);

        // Replay rejected after rotation
        assert!(!acct.verify_and_rotate(b"pay bob 10", &auth0));

        // CPFP pair (tx 1 + tx 2) validated atomically
        let auth1 = AccountState::sign_tx(&seed, label, 1, b"low fee tx");
        let auth2 = AccountState::sign_tx(&seed, label, 2, b"high fee cpfp bump");
        assert!(acct.verify_cpfp_pair(b"low fee tx", &auth1, b"high fee cpfp bump", &auth2));
        assert_eq!(acct.counter, 3);
    }

    #[test]
    fn simplex_consensus_votes_and_equivocation_fault() {
        let seed = [0x77u8; 32];
        let vid = [0x33u8; 16];
        let tree = EpochTree::build_sequential(seed, vid, 0, 2); // 128 views, path = 8 siblings
        let mut signer = EpochSigner::new(seed, tree);
        let reg = signer.registration();
        assert_eq!(reg.path_len(), SUBTREE_DEPTH + 2);

        let view = 75u64;
        let block = b"block_hash_view_75";

        let notarize = signer.sign_notarize(view, block);
        assert_eq!(notarize.path.len(), reg.path_len());
        assert!(verify_notarize(&reg, view, block, &notarize));
        assert!(!verify_notarize(&reg, view, b"other_block", &notarize));
        assert!(!verify_notarize(&reg, view + 1, block, &notarize));

        let nullify = signer.sign_nullify(view);
        assert!(verify_nullify(&reg, view, &nullify));

        let finalize_full = signer.sign_finalize(view, block);
        assert!(verify_finalize_full(&reg, view, block, &finalize_full));
        let finalize_fast = finalize_full.to_fast(nullify.k_fin);
        assert!(verify_finalize_fast(&reg, view, &finalize_fast));

        // Revealing both N and F forms an equivocation fault
        let fault = NullifyFinalizeFault {
            secret_n: nullify.secret_n,
            secret_f: finalize_full.secret_f,
            k_fin: nullify.k_fin,
            path: nullify.path.clone(),
        };
        assert!(verify_nullify_finalize_fault(&reg, view, &fault));

        // Wire round-trips (path length comes from the registration)
        let d = reg.path_len();
        assert_eq!(NotarizeVote::from_bytes(&notarize.to_bytes(), d), Some(notarize.clone()));
        assert_eq!(NullifyVote::from_bytes(&nullify.to_bytes(), d), Some(nullify.clone()));
        assert_eq!(FinalizeFastVote::from_bytes(&finalize_fast.to_bytes(), d), Some(finalize_fast));
        assert_eq!(FinalizeFullVote::from_bytes(&finalize_full.to_bytes(), d), Some(finalize_full.clone()));
        assert_eq!(NullifyFinalizeFault::from_bytes(&fault.to_bytes(), d), Some(fault));
        assert_eq!(notarize.to_bytes().len(), NOTARIZE_BODY_BYTES + 16 * d);
        // wrong path length is rejected at decode and at verify
        assert_eq!(NotarizeVote::from_bytes(&notarize.to_bytes(), d + 1), None);
        let mut short = notarize.clone();
        short.path.pop();
        assert!(!verify_notarize(&reg, view, block, &short));

        assert!(verify_notarize_batch(view, block, &[(&reg, &notarize)]));
        assert!(verify_finalize_full_batch(view, block, &[(&reg, &finalize_full)]));
    }

    #[test]
    fn batch_accounts_rotate_atomically() {
        // Batch account verification (rotates all on success, none on failure)
        let mut accts: Vec<AccountState> = (0..12u8)
            .map(|i| AccountState::genesis(&[i; 32], [i ^ 0xA5; 16]))
            .collect();
        let auths: Vec<AccountAuth> = (0..12u8)
            .map(|i| AccountState::sign_tx(&[i; 32], [i ^ 0xA5; 16], 0, b"tx body"))
            .collect();
        {
            let mut batch: Vec<(&mut AccountState, &[u8], &AccountAuth)> = accts
                .iter_mut()
                .zip(auths.iter())
                .map(|(a, auth)| (a, b"tx body".as_slice(), auth))
                .collect();
            assert!(verify_accounts_batch(&mut batch));
        }
        assert!(accts.iter().all(|a| a.counter == 1));
    }

    #[test]
    fn two_level_epoch_tree_end_to_end() {
        let seed = [0x88u8; 32];
        let vid = [0x66u8; 16];
        let upper_depth = 3; // 8 subtrees = 256 views
        let epoch_base = 256u64; // aligned to 32 << 3 = 256

        let seq = EpochTree::build_sequential(seed, vid, epoch_base, upper_depth);
        assert_eq!(seq.total_views(), 256);
        #[cfg(feature = "std")]
        {
            let par = EpochTree::build_parallel(seed, vid, epoch_base, upper_depth, 4);
            assert_eq!(par.root, seq.root);
        }

        // The unified full path from a leaf equals subtree construction + upper tree construction.
        let view = epoch_base + 5 * 32 + 13;
        let sub = seq.derive_subtree_for_view(seed, view);
        assert_eq!(sub.root, seq.subtree_root(5));

        let mut signer = EpochSigner::new(seed, seq);
        let reg = signer.registration();
        let block = b"epoch_view_429_block";
        let vote = signer.sign_notarize(view, block);
        assert!(verify_notarize(&reg, view, block, &vote));
        // Stateless: a vote for a view in another subtree also verifies against the same root
        let vote2 = signer.sign_notarize(epoch_base + 1, block);
        assert!(verify_notarize(&reg, epoch_base + 1, block, &vote2));
        // Wrong root, wrong epoch window, or a view outside the epoch are rejected
        let mut bad = reg;
        bad.root[0] ^= 1;
        assert!(!verify_notarize(&bad, view, block, &vote));
        let mut shifted = reg;
        shifted.base_view += 256;
        assert!(!verify_notarize(&shifted, view, block, &vote));
        assert!(!verify_notarize(&reg, epoch_base + 256, block, &vote));
    }

    #[test]
    fn archive_dedups_upper_paths_and_round_trips() {
        let seed = [0x31u8; 32];
        let vid = [0x47u8; 16];
        let base = 256u64;
        let mut signer = EpochSigner::new(seed, EpochTree::build_sequential(seed, vid, base, 3));
        let reg = signer.registration();
        let block = b"archived block";

        let mut archive = PathArchive::new();
        let mut stored_n = Vec::new();
        let mut stored_x = Vec::new();
        // 40 views: window 0 (32 views) + 8 views of window 1 -> 2 archive entries
        for view in base..base + 40 {
            let mut n = signer.sign_notarize(view, block);
            let mut x = signer.sign_nullify(view);
            assert!(verify_notarize(&reg, view, block, &n) && verify_nullify(&reg, view, &x));
            assert!(archive.compress_vote(&reg, view, &mut n));
            assert!(archive.compress_vote(&reg, view, &mut x));
            assert_eq!(n.to_bytes().len(), NOTARIZE_BODY_BYTES + LOWER_PATH_BYTES);
            stored_n.push(n.to_bytes());
            stored_x.push(x.to_bytes());
        }
        assert_eq!(archive.len(), 2);

        // Serialize, reload, expand and re-verify every stored vote
        let reloaded = PathArchive::from_bytes(&archive.to_bytes()).unwrap();
        assert_eq!(reloaded, archive);
        assert_eq!(archive.to_bytes().len(), archive.encoded_len());
        for (i, view) in (base..base + 40).enumerate() {
            let mut n = NotarizeVote::from_bytes(&stored_n[i], SUBTREE_DEPTH).unwrap();
            let mut x = NullifyVote::from_bytes(&stored_x[i], SUBTREE_DEPTH).unwrap();
            assert!(reloaded.expand_vote(&reg, view, &mut n));
            assert!(reloaded.expand_vote(&reg, view, &mut x));
            assert!(verify_notarize(&reg, view, block, &n));
            assert!(verify_nullify(&reg, view, &x));
        }

        // A conflicting upper path for a stored window is rejected and leaves the vote intact
        let mut forged = signer.sign_notarize(base + 3, block);
        forged.path[SUBTREE_DEPTH][0] ^= 1;
        let before = forged.clone();
        assert!(!archive.compress_vote(&reg, base + 3, &mut forged));
        assert_eq!(forged, before);
        // Views outside the epoch, missing windows and malformed encodings are rejected
        assert!(archive.expand(&reg, base + 256, &[[0u8; 16]; SUBTREE_DEPTH]).is_none());
        assert!(archive.expand(&reg, base + 100, &[[0u8; 16]; SUBTREE_DEPTH]).is_none());
        let mut enc = archive.to_bytes();
        enc.push(0);
        assert!(PathArchive::from_bytes(&enc).is_none());
        assert!(PathArchive::from_bytes(&archive.to_bytes()[..30]).is_none());
    }

    #[test]
    fn recording_walk_matches_generic_and_single_steps() {
        use crate::simd_blake3::{
            walk_chains_16_record, walk_chains_16_record_generic, ChainTable,
        };
        let ent = [0xdead_beef, 1, 2, 3];
        let mut seeds = [[0u32; 4]; 16];
        for (c, s) in seeds.iter_mut().enumerate() {
            *s = [
                c as u32 * 0x0101_0101,
                7,
                c as u32 ^ 0x55,
                0xffff_0000 | c as u32,
            ];
        }
        let mut a: alloc::boxed::Box<ChainTable> = alloc::boxed::Box::new([[[0; 16]; 4]; 256]);
        let mut b: alloc::boxed::Box<ChainTable> = alloc::boxed::Box::new([[[1; 16]; 4]; 256]);
        walk_chains_16_record(&ent, 9, 0, &seeds, &mut a);
        walk_chains_16_record_generic(&ent, 9, 0, &seeds, &mut b);
        assert!(a == b, "dispatched recording walk differs from generic");
        // spot-check positions against the scalar walker
        for &pos in &[0u32, 1, 2, 127, 254, 255] {
            let mut vals = seeds;
            walk_chains_16_scalar(&ent, 9, 0, &[0; 16], &[pos; 16], &mut vals);
            for c in 0..16 {
                for w in 0..4 {
                    assert_eq!(a[pos as usize][w][c], vals[c][w], "pos {pos} chain {c}");
                }
            }
        }
    }

    #[test]
    fn precomputed_signing_is_bit_identical() {
        let seed = [0x42u8; 32];
        for slot in [0u64, 1, 77, u64::MAX - 3] {
            let domain = Domain::new([slot as u8; 16], slot);
            let kp = WotsKeyPair::derive(&seed, domain);
            let pre = kp.precompute();
            let pre2 = WotsKeyPair::derive_precomputed(&seed, domain);
            assert_eq!(pre.pk(), kp.pk);
            assert_eq!(pre2.pk(), kp.pk);
            assert_eq!(pre.table_pk(), kp.pk);
            for i in 0..16u32 {
                let msg = [i as u8, (slot >> 3) as u8, 0xa5, i.wrapping_mul(31) as u8];
                let sig = kp.sign(&msg);
                assert_eq!(pre.sign(&msg), sig);
                assert_eq!(pre2.sign(&msg), sig);
                assert!(verify_one(&kp.pk, &domain, &msg, &sig));
            }
        }
    }

    #[test]
    fn consensus_precomputed_votes_match_on_demand() {
        let seed = [0x19u8; 32];
        let vid = [0x2au8; 16];
        let tree = EpochTree::build_sequential(seed, vid, 0, 2);
        let mut signer = EpochSigner::new(seed, tree);
        let reg = signer.registration();
        for view in [0u64, 31, 32, 100, 127] {
            let keys = signer.precompute_view(view);
            let block = [view as u8; 32];
            let n1 = signer.sign_notarize(view, &block);
            let n2 = signer.sign_notarize_precomputed(&keys, &block);
            assert_eq!(n1, n2);
            assert!(verify_notarize(&reg, view, &block, &n2));
            let f1 = signer.sign_finalize(view, &block);
            let f2 = signer.sign_finalize_precomputed(&keys, &block);
            assert_eq!(f1, f2);
            assert!(verify_finalize_full(&reg, view, &block, &f2));
            // nullify uses the cached K_fin; it must equal the derived key
            let nul = signer.sign_nullify(view);
            let kp_fin = WotsKeyPair::derive(&seed, Domain::new(vid, consensus::finalize_slot(view)));
            assert_eq!(nul.k_fin, kp_fin.pk);
            assert!(verify_nullify(&reg, view, &nul));
        }
    }

    /// Wire-format v2 known-answer vectors, generated independently with the reference
    /// Python `blake3` package: `blake3(block, key=key).digest()[:16]`.
    #[test]
    fn wire_format_v2_matches_reference_blake3_keyed_hash() {
        use crate::simd_blake3::{chain_step_scalar, msg_salt_hash_scalar};
        // key = bytes 0x10..0x20 || 0x0123456789abcdef_le || "WOTS+Cv2"
        let ent = [0x1312_1110, 0x1716_1514, 0x1b1a_1918, 0x1f1e_1d1c];
        let (slo, shi) = (0x89ab_cdef, 0x0123_4567);
        let cases: [(u32, u32, [u32; 4], [u32; 4]); 3] = [
            (0, 0, [0; 4], [0x51fa_beb8, 0xeab7_97ed, 0xe94a_321f, 0xfa21_1377]),
            (
                7,
                200,
                [0xa3a2_a1a0, 0xa7a6_a5a4, 0xabaa_a9a8, 0xafae_adac],
                [0x08ec_d1d9, 0x0bc1_4b44, 0x5b76_bd28, 0x1e39_9d58],
            ),
            (15, 254, [u32::MAX; 4], [0x3254_6b33, 0x73d1_98cf, 0xb60b_e676, 0x735a_c066]),
        ];
        for (chain, step, val, want) in cases {
            assert_eq!(chain_step_scalar(&ent, slo, shi, chain, step, &val), want);
            // every SIMD backend must agree on the same step
            let mut vals = [[0u32; 4]; 16];
            vals[chain as usize] = val;
            let mut starts = [0u32; 16];
            starts[chain as usize] = step;
            let mut counts = [0u32; 16];
            counts[chain as usize] = 1;
            crate::simd_blake3::walk_chains_16(&ent, slo, shi, &starts, &counts, &mut vals);
            assert_eq!(vals[chain as usize], want);
        }
        // msg_cv = bytes 0x40..0x60; block = "WOTSmsg2" || 0^40 || salt
        let mcv = [
            0x4342_4140, 0x4746_4544, 0x4b4a_4948, 0x4f4e_4d4c, 0x5352_5150, 0x5756_5554,
            0x5b5a_5958, 0x5f5e_5d5c,
        ];
        assert_eq!(
            msg_salt_hash_scalar(&mcv, &[0; 4]),
            [0xf28d_4740, 0x7e72_f19a, 0xb991_a37d, 0x39fc_c0b0]
        );
        assert_eq!(
            msg_salt_hash_scalar(&mcv, &[0x0403_0201, 0x0807_0605, 0x0c0b_0a09, 0x100f_0e0d]),
            [0x919f_d920, 0x6057_d378, 0x4d46_894f, 0x10b1_ceb1]
        );
    }

    /// End-to-end regression anchor for wire format v2 (`TARGET_SUM = 2,585`): a fixed key's
    /// public key and deterministic signature. Any change to key derivation, chain stepping,
    /// message pre-hashing, salt grinding or encoding breaks this test.
    #[test]
    fn wire_format_v2_end_to_end_vector() {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
        };
        let domain = Domain::new(*b"e2e-vector-v2!!!", 42);
        let msg = b"ligerito-wots wire format v2";
        let kp = WotsKeyPair::derive(&[0x5eu8; 32], domain);
        assert_eq!(kp.pk.0.to_vec(), hex("0a067cb1840e75fd24c991eb2d6195bb"));
        let want: alloc::string::String = [
            "27891cdd54745cfe504fa866235a09a41eeed3e4021dacef93008c0fc0249971",
            "f6f57acc0ea38c1c63c5561f17457279889e78776d3b67f18d2a0c67154d8e1e",
            "9aeab80cab1902c56700a443d52115de1d7ee36614c319cedd3edb6624e603c4",
            "95499d30b25ee1a3e75fbcb7b061529b5756246737f92252a07728697c316b91",
            "fef8a65d80eb4149d643577ded8a7e8bf965368a8f10bddf8bd4f8ef280e642f",
            "2820fd592d05d8dcc47175552bf29c064ed4895121b6b60f0a419515a93f30e7",
            "3988d13d6da593d9b3d67c9d8ed122a66c4017cfd93309f210c49ba7d23bc15a",
            "7424ce16999dea4f08717603bb5185f7f7ca7927b26fdd06c6b74077737cdc3e",
            "affbcb84e062d6d7be58c0fb854bff78",
        ]
        .concat();
        let sig = kp.sign(msg);
        assert_eq!(sig.to_bytes().to_vec(), hex(&want));
        assert_eq!(kp.precompute().sign(msg), sig);
        assert!(verify_one(&kp.pk, &domain, msg, &sig));
    }
}
