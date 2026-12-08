//! 128-bit BLAKE3 WOTS+C, Chained Accounts, and 2-Level Per-View Merkle Consensus Votes
//! with runtime-dispatched 16-way AVX-512F / 8-way AVX2 / 4-way NEON SIMD.
//!
//! Implements the hash-only post-quantum primitives sketched in `commonwarexyz/monorepo#6022`
//! powered by in-register ZMM/YMM/NEON BLAKE3 kernels (zero transposes between chain steps,
//! zero `RUSTFLAGS` required under `std`, `#![no_std]` + `alloc` compatible).

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod account;
pub mod consensus;
pub mod simd_blake3;
pub mod wots;

pub use account::{ACCOUNT_AUTH_BYTES, AccountAuth, AccountState, verify_accounts_batch};
pub use consensus::{
    EpochTree, FAULT_BYTES, FINALIZE_FAST_BYTES, FINALIZE_FULL_BYTES, FinalizeFastVote,
    FinalizeFullVote, LOWER_PATH_BYTES, NOTARIZE_VOTE_BYTES, NULLIFY_VOTE_BYTES, NotarizeVote,
    NullifyFinalizeFault, NullifyVote, SUBTREE_DEPTH, VIEWS_PER_SUBTREE, ValidatorSubtree,
    verify_finalize_fast, verify_finalize_full, verify_finalize_full_batch, verify_notarize,
    verify_notarize_batch, verify_nullify, verify_nullify_finalize_fault, verify_upper_path,
};
pub use simd_blake3::{Hash16, Hash32, active_backend_name};
pub use wots::{
    CHAINS, COMPACT_CHAINS, COMPACT_SIGNATURE_BYTES, COMPACT_TARGET_SUM, Domain, HASH_BYTES,
    MAX_STEP, SIGNATURE_BYTES, TARGET_SUM, WotsCompactKeyPair, WotsCompactSignature, WotsKeyPair,
    WotsPublicKey, WotsSignature, recover_pk, recover_pk_compact, recover_pks_batch, verify_batch,
    verify_batch_compact, verify_one, verify_one_compact,
};

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;
    use crate::simd_blake3::{
        ChainJob, grind_salt_compact_scalar, grind_salt_scalar, walk_chains_16_scalar,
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

        // Salt grinding consistency (standard 272B and compact 256B)
        let msg_cv = wots::prehash_message(&Domain::new([0x42u8; 16], 99), b"test message");
        let salt_base = [0x0102_0304, 0x0506_0708, 0x090a_0b0c, 0x0d0e_0f10];
        let exp_salt = grind_salt_scalar(&msg_cv, &salt_base, TARGET_SUM);
        let got_salt = simd_blake3::grind_salt(&msg_cv, &salt_base, TARGET_SUM);
        assert_eq!(got_salt, exp_salt);

        let exp_compact = grind_salt_compact_scalar(&msg_cv, &salt_base, COMPACT_TARGET_SUM);
        let got_compact = simd_blake3::grind_salt_compact(&msg_cv, &salt_base, COMPACT_TARGET_SUM);
        assert_eq!(got_compact, exp_compact);
        assert_eq!(got_compact.1[3] >> 24, 0);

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
                assert_eq!(
                    tok.grind_salt_compact(&msg_cv, &salt_base, COMPACT_TARGET_SUM),
                    exp_compact
                );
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
                assert_eq!(
                    tok.grind_salt_compact(&msg_cv, &salt_base, COMPACT_TARGET_SUM),
                    exp_compact
                );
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
        let base_view = 64u64;
        let subtree = ValidatorSubtree::build(seed, vid, base_view);

        let view = 75u64;
        let block = b"block_hash_view_75";

        let notarize = subtree.sign_notarize(view, block);
        assert!(verify_notarize(&vid, base_view, view, block, &notarize, &subtree.root));
        assert!(!verify_notarize(&vid, base_view, view, b"other_block", &notarize, &subtree.root));

        let nullify = subtree.sign_nullify(view);
        assert!(verify_nullify(&vid, base_view, view, &nullify, &subtree.root));

        let finalize_full = subtree.sign_finalize(view, block);
        assert!(verify_finalize_full(&vid, base_view, view, block, &finalize_full, &subtree.root));
        let finalize_fast = finalize_full.to_fast(nullify.k_fin);
        assert!(verify_finalize_fast(&vid, base_view, view, &finalize_fast, &subtree.root));

        // Revealing both N and F forms a 32-byte-secret equivocation fault
        let fault = NullifyFinalizeFault {
            secret_n: nullify.secret_n,
            secret_f: finalize_full.secret_f,
            k_fin: nullify.k_fin,
            path: nullify.path,
        };
        assert!(verify_nullify_finalize_fault(&vid, base_view, view, &fault, &subtree.root));

        // Batch notarization & finalization verification + wire round-trips
        assert_eq!(NotarizeVote::from_bytes(&notarize.to_bytes()), notarize);
        assert_eq!(NullifyVote::from_bytes(&nullify.to_bytes()), nullify);
        assert_eq!(FinalizeFastVote::from_bytes(&finalize_fast.to_bytes()), finalize_fast);
        assert_eq!(FinalizeFullVote::from_bytes(&finalize_full.to_bytes()), finalize_full);
        assert_eq!(NullifyFinalizeFault::from_bytes(&fault.to_bytes()), fault);

        let votes = [(&vid, &notarize, &subtree.root)];
        assert!(verify_notarize_batch(base_view, view, block, &votes));
        let fin_votes = [(&vid, &finalize_full, &subtree.root)];
        assert!(verify_finalize_full_batch(base_view, view, block, &fin_votes));
    }

    #[test]
    fn compact_256b_wots_and_batch_accounts() {
        let seed = [0x44u8; 32];
        let dom = Domain::new([0x55u8; 16], 777);
        let kp = WotsCompactKeyPair::derive(&seed, dom);
        let msg = b"compact 256-byte wots+c message";
        let sig = kp.sign(msg);
        assert_eq!(sig.to_bytes().len(), 256);
        assert_eq!(WotsCompactSignature::from_bytes(&sig.to_bytes()), sig);
        assert!(verify_one_compact(&kp.pk, &dom, msg, &sig));
        assert!(!verify_one_compact(&kp.pk, &dom, b"tampered", &sig));

        let kps: Vec<WotsCompactKeyPair> = (0..19u64)
            .map(|i| WotsCompactKeyPair::derive(&[i as u8; 32], Domain::new([i as u8; 16], i)))
            .collect();
        let sigs: Vec<WotsCompactSignature> = kps.iter().map(|k| k.sign(msg)).collect();
        let items: Vec<_> = kps
            .iter()
            .zip(sigs.iter())
            .map(|(k, s)| (&k.pk, k.domain, msg.as_slice(), s))
            .collect();
        assert!(verify_batch_compact(&items));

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

        // Verify a vote in subtree 5 (view = 256 + 5*32 + 13 = 429) all the way to epoch_root!
        let view = epoch_base + 5 * 32 + 13;
        let sub = seq.derive_subtree_for_view(seed, view);
        assert_eq!(sub.root, seq.subtree_root(5));
        let upper = seq.upper_path(5);
        assert!(verify_upper_path(&vid, sub.subtree_idx(), &sub.root, &upper, &seq.root));

        let block = b"epoch_view_429_block";
        let vote = sub.sign_notarize(view, block);
        assert!(verify_notarize(&vid, sub.base_view, view, block, &vote, &sub.root));
        // Wrong subtree index / base_view rejected
        assert!(!verify_upper_path(&vid, sub.subtree_idx() + 1, &sub.root, &upper, &seq.root));
        assert!(!verify_notarize(&vid, sub.base_view + 32, view, block, &vote, &sub.root));
    }
}
