//! Single-core benchmark for `ligerito-wots` (128-bit BLAKE3 WOTS+C, chained accounts,
//! and Simplex / Polkadot quorum certificates) vs `commonwarexyz/monorepo#6022`.

use std::time::Instant;

use ligerito_wots::simd_blake3::{self, ChainJob};
use ligerito_wots::{
    AccountState, Domain, EpochTree, ValidatorSubtree, WotsCompactKeyPair, WotsKeyPair,
    active_backend_name, verify_batch, verify_batch_compact, verify_finalize_full_batch,
    verify_notarize_batch, verify_nullify, verify_one, verify_one_compact,
};

fn main() {
    println!("=== Ligerito-WOTS+C Single-Core SIMD Benchmark ===");
    println!(
        "arch = {}, backend = {}",
        std::env::consts::ARCH,
        active_backend_name()
    );
    println!();

    let msg = b"block digest 0x0123456789abcdef0123456789abcdef";

    // 1. Single-signature WOTS+C keygen / sign / verify (best & avg of 200)
    let kp = WotsKeyPair::derive(&[0x11u8; 32], Domain::new([0x22u8; 16], 100));
    let sig = kp.sign(msg);
    assert!(verify_one(&kp.pk, &kp.domain, msg, &sig));

    let iters = 200usize;
    let mut best_kg = u128::MAX;
    let mut sum_kg = 0u128;
    for i in 0..iters {
        let t0 = Instant::now();
        let k = WotsKeyPair::derive(&[i as u8; 32], Domain::new([0x22u8; 16], i as u64));
        let dt = t0.elapsed().as_nanos();
        std::hint::black_box(&k.pk);
        best_kg = best_kg.min(dt);
        sum_kg += dt;
    }

    let mut best_sign = u128::MAX;
    let mut sum_sign = 0u128;
    for i in 0..iters {
        let m = [i as u8; 32];
        let t0 = Instant::now();
        let s = kp.sign(&m);
        let dt = t0.elapsed().as_nanos();
        std::hint::black_box(&s);
        best_sign = best_sign.min(dt);
        sum_sign += dt;
    }

    let mut best_ver = u128::MAX;
    let mut sum_ver = 0u128;
    for _ in 0..iters {
        let t0 = Instant::now();
        let ok = verify_one(&kp.pk, &kp.domain, msg, &sig);
        let dt = t0.elapsed().as_nanos();
        assert!(ok);
        best_ver = best_ver.min(dt);
        sum_ver += dt;
    }

    println!("=== Single WOTS+C (272 B sig, 16 chains, 2,040 verify hashes, 1 core) ===");
    println!(
        "  KeyGen (4,080 hashes): min = {:>6.2} us, avg = {:>6.2} us",
        best_kg as f64 / 1e3,
        sum_kg as f64 / (iters as f64 * 1e3)
    );
    println!(
        "  Sign   (grind+walk)  : min = {:>6.2} us, avg = {:>6.2} us",
        best_sign as f64 / 1e3,
        sum_sign as f64 / (iters as f64 * 1e3)
    );
    println!(
        "  Verify (single sig)  : min = {:>6.2} us, avg = {:>6.2} us  (cf. Commonware #6022: SHA-256 70us single / 44us x16, BLAKE3 136us)",
        best_ver as f64 / 1e3,
        sum_ver as f64 / (iters as f64 * 1e3)
    );
    println!();

    // 1b. Compact 256-byte WOTS+C (`L = 15`, 8 zero-bit + fixed-sum 1,912 grinding)
    let ckp = WotsCompactKeyPair::derive(&[0x11u8; 32], Domain::new([0x22u8; 16], 100));
    let csig = ckp.sign(msg);
    assert!(verify_one_compact(&ckp.pk, &ckp.domain, msg, &csig));

    let c_iters = 50usize;
    let mut best_csign = u128::MAX;
    let mut sum_csign = 0u128;
    for i in 0..c_iters {
        let m = [i as u8; 32];
        let t0 = Instant::now();
        let s = ckp.sign(&m);
        let dt = t0.elapsed().as_nanos();
        std::hint::black_box(&s);
        best_csign = best_csign.min(dt);
        sum_csign += dt;
    }
    let mut best_cver = u128::MAX;
    let mut sum_cver = 0u128;
    for _ in 0..iters {
        let t0 = Instant::now();
        assert!(verify_one_compact(&ckp.pk, &ckp.domain, msg, &csig));
        let dt = t0.elapsed().as_nanos();
        best_cver = best_cver.min(dt);
        sum_cver += dt;
    }
    let ckps: Vec<_> = (0..67usize)
        .map(|i| {
            let mut s = [0u8; 32];
            s[..8].copy_from_slice(&(i as u64).to_le_bytes());
            let mut e = [0u8; 16];
            e[..8].copy_from_slice(&(i as u64).to_le_bytes());
            WotsCompactKeyPair::derive(&s, Domain::new(e, 1000))
        })
        .collect();
    let csigs: Vec<_> = ckps.iter().map(|k| k.sign(msg)).collect();
    let citems: Vec<_> = ckps
        .iter()
        .zip(csigs.iter())
        .map(|(k, s)| (&k.pk, k.domain, msg.as_slice(), s))
        .collect();
    let mut best_cbatch = u128::MAX;
    for _ in 0..50 {
        let t0 = Instant::now();
        assert!(verify_batch_compact(&citems));
        best_cbatch = best_cbatch.min(t0.elapsed().as_nanos());
    }
    println!("=== Compact WOTS+C (256 B sig, 15 chains + 8 zero bits, 1,912 verify hashes, 1 core) ===");
    println!(
        "  Sign   (grind+walk)  : min = {:>6.2} us, avg = {:>6.2} us",
        best_csign as f64 / 1e3,
        sum_csign as f64 / (c_iters as f64 * 1e3),
    );
    println!(
        "  Verify (single sig)  : min = {:>6.2} us, avg = {:>6.2} us",
        best_cver as f64 / 1e3,
        sum_cver as f64 / (iters as f64 * 1e3),
    );
    println!(
        "  Batch  (67 signers)  : total = {:>6.3} ms ({:>5.2} us/sig, {:>5.2} ns/hash)",
        best_cbatch as f64 / 1e6,
        best_cbatch as f64 / (67.0 * 1e3),
        best_cbatch as f64 / (67.0 * 1912.0),
    );
    println!();

    // 2. Batch WOTS+C verify (67 signers = Simplex cert, 667 signers = Polkadot cert)
    println!("=== Batch WOTS+C Verify (Dynamic 16-Lane Pool Refill, 1 core) ===");
    for &n_sigs in &[16usize, 67, 667] {
        let kps: Vec<_> = (0..n_sigs)
            .map(|i| {
                let mut s = [0u8; 32];
                s[..8].copy_from_slice(&(i as u64).to_le_bytes());
                let mut e = [0u8; 16];
                e[..8].copy_from_slice(&(i as u64).to_le_bytes());
                WotsKeyPair::derive(&s, Domain::new(e, 1000))
            })
            .collect();
        let sigs: Vec<_> = kps.iter().map(|k| k.sign(msg)).collect();
        let items: Vec<_> = kps
            .iter()
            .zip(sigs.iter())
            .map(|(k, s)| (&k.pk, k.domain, msg.as_slice(), s))
            .collect();

        let reps = if n_sigs >= 500 { 10 } else { 50 };
        let mut best = u128::MAX;
        for _ in 0..reps {
            let t0 = Instant::now();
            let ok = verify_batch(&items);
            let dt = t0.elapsed().as_nanos();
            assert!(ok);
            best = best.min(dt);
        }
        println!(
            "  {:>3} signers: total = {:>6.3} ms  ({:>5.2} us/sig, {:>5.2} ns/hash)",
            n_sigs,
            best as f64 / 1e6,
            best as f64 / (n_sigs as f64 * 1e3),
            best as f64 / (n_sigs as f64 * 2040.0),
        );
    }
    println!();

    // 3. SIMD Tier Comparison on 67-signer pool (1,072 chains = 136,680 hashes)
    println!("=== SIMD Tier Comparison (67-signer pool = 136,680 hashes of 48 B, 1 core) ===");
    {
        let mut jobs = Vec::with_capacity(67 * 16);
        for i in 0..67usize {
            for c in 0..16u32 {
                jobs.push(ChainJob {
                    entity: [i as u32, 1, 2, 3],
                    slot_lo: 1000,
                    slot_hi: 0,
                    chain: c,
                    start_step: (c * 15) % 255,
                    steps: 127 + (c % 2), // avg 127.5 -> 2,040 per sig!
                    val: [i as u32, c, 0xdead_beef, 0xcafe_babe],
                });
            }
        }
        let total_hashes = jobs.iter().map(|j| j.steps as u64).sum::<u64>();

        let mut j_sc = jobs.clone();
        let t0 = Instant::now();
        simd_blake3::walk_chains_pool_scalar(&mut j_sc);
        let dt_sc = t0.elapsed().as_nanos();
        std::hint::black_box(&j_sc);
        println!(
            "  scalar (1-way)       : {:>7.3} ms ({:>5.2} us/sig, {:>5.2} ns/hash)",
            dt_sc as f64 / 1e6,
            dt_sc as f64 / (67.0 * 1e3),
            dt_sc as f64 / total_hashes as f64,
        );

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        {
            if let Some(tok) = simd_blake3::WotsX86Avx2::new() {
                let mut best = u128::MAX;
                for _ in 0..15 {
                    let mut j = jobs.clone();
                    let t0 = Instant::now();
                    tok.walk_chains_pool(&mut j);
                    best = best.min(t0.elapsed().as_nanos());
                    std::hint::black_box(&j);
                }
                println!(
                    "  AVX2   (8-way pool)  : {:>7.3} ms ({:>5.2} us/sig, {:>5.2} ns/hash, {:.2}x vs scalar)",
                    best as f64 / 1e6,
                    best as f64 / (67.0 * 1e3),
                    best as f64 / total_hashes as f64,
                    dt_sc as f64 / best as f64,
                );
            }
            if let Some(tok) = simd_blake3::WotsX86Avx512::new() {
                let mut best = u128::MAX;
                for _ in 0..25 {
                    let mut j = jobs.clone();
                    let t0 = Instant::now();
                    tok.walk_chains_pool(&mut j);
                    best = best.min(t0.elapsed().as_nanos());
                    std::hint::black_box(&j);
                }
                println!(
                    "  AVX-512 (16-way pool): {:>7.3} ms ({:>5.2} us/sig, {:>5.2} ns/hash, {:.2}x vs scalar)",
                    best as f64 / 1e6,
                    best as f64 / (67.0 * 1e3),
                    best as f64 / total_hashes as f64,
                    dt_sc as f64 / best as f64,
                );
            }
        }
    }
    println!();

    // 4. Simplex 2-level EpochTree (1 core vs multi-core) & 67-signer certs
    println!("=== Simplex 2-Level EpochTree & 67-Signer Certs ===");
    let t0 = Instant::now();
    let _sub0 = ValidatorSubtree::build([0x55u8; 32], [0x01u8; 16], 0);
    let dt_sub = t0.elapsed();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let upper_depth = 9; // 512 subtrees = 16,384 views (real 2-level EpochTree build)
    let t1 = Instant::now();
    let epoch_seq = EpochTree::build_sequential([0x55u8; 32], [0x01u8; 16], 0, upper_depth);
    let dt_epoch_1c = t1.elapsed();
    let t2 = Instant::now();
    let epoch_par = EpochTree::build_parallel([0x55u8; 32], [0x01u8; 16], 0, upper_depth, threads);
    let dt_epoch_mc = t2.elapsed();
    assert_eq!(epoch_seq.root, epoch_par.root);

    let week_scale = (1u64 << 22) as f64 / epoch_seq.total_views() as f64;
    println!(
        "  32-view subtree (1 core)               : {:.3} ms",
        dt_sub.as_secs_f64() * 1e3,
    );
    println!(
        "  16,384-view EpochTree (1 core)         : {:.3} s  -> 2^22-view week tree: {:.1} s (~{:.1} min)",
        dt_epoch_1c.as_secs_f64(),
        dt_epoch_1c.as_secs_f64() * week_scale,
        dt_epoch_1c.as_secs_f64() * week_scale / 60.0,
    );
    println!(
        "  16,384-view EpochTree ({:>2} threads)     : {:.3} s  -> 2^22-view week tree: {:.1} s ({:.1}x speedup)",
        threads,
        dt_epoch_mc.as_secs_f64(),
        dt_epoch_mc.as_secs_f64() * week_scale,
        dt_epoch_1c.as_secs_f64() / dt_epoch_mc.as_secs_f64(),
    );

    let subtrees: Vec<_> = (0..67usize)
        .map(|i| {
            let mut s = [0u8; 32];
            s[0] = i as u8;
            let mut v = [0u8; 16];
            v[0] = i as u8;
            ValidatorSubtree::build(s, v, 0)
        })
        .collect();
    let not_votes: Vec<_> = subtrees.iter().map(|s| s.sign_notarize(5, msg)).collect();
    let nul_votes: Vec<_> = subtrees.iter().map(|s| s.sign_nullify(5)).collect();
    let fin_votes: Vec<_> = subtrees.iter().map(|s| s.sign_finalize(5, msg)).collect();
    let not_refs: Vec<_> = subtrees
        .iter()
        .zip(not_votes.iter())
        .map(|(s, v)| (&s.validator_id, v, &s.root))
        .collect();
    let fin_refs: Vec<_> = subtrees
        .iter()
        .zip(fin_votes.iter())
        .map(|(s, v)| (&s.validator_id, v, &s.root))
        .collect();

    let mut best_not_cert = u128::MAX;
    for _ in 0..30 {
        let t0 = Instant::now();
        assert!(verify_notarize_batch(0, 5, msg, &not_refs));
        best_not_cert = best_not_cert.min(t0.elapsed().as_nanos());
    }
    let mut best_fin_cert = u128::MAX;
    for _ in 0..30 {
        let t0 = Instant::now();
        assert!(verify_finalize_full_batch(0, 5, msg, &fin_refs));
        best_fin_cert = best_fin_cert.min(t0.elapsed().as_nanos());
    }
    let mut best_nul_cert = u128::MAX;
    for _ in 0..200 {
        let t0 = Instant::now();
        for (s, v) in subtrees.iter().zip(nul_votes.iter()) {
            assert!(verify_nullify(&s.validator_id, 0, 5, v, &s.root));
        }
        best_nul_cert = best_nul_cert.min(t0.elapsed().as_nanos());
    }
    println!(
        "  67-signer Notarize     cert (24.7 KB)  : verify = {:.3} ms ({:.2} us/signer)",
        best_not_cert as f64 / 1e6,
        best_not_cert as f64 / (67.0 * 1e3),
    );
    println!(
        "  67-signer FinalizeFull cert (26.8 KB)  : verify = {:.3} ms ({:.2} us/signer)",
        best_fin_cert as f64 / 1e6,
        best_fin_cert as f64 / (67.0 * 1e3),
    );
    println!(
        "  67-signer Nullify      cert ( 9.6 KB)  : verify = {:.3} ms ({:.2} us/signer)",
        best_nul_cert as f64 / 1e6,
        best_nul_cert as f64 / (67.0 * 1e3),
    );

    // 5. Chained account tx sign + verify (288 B auth)
    let seed = [0x99u8; 32];
    let label = [0xABu8; 16];
    let mut acct = AccountState::genesis(&seed, label);
    let auth = AccountState::sign_tx(&seed, label, 0, b"transfer 100 DOT to alice");
    assert!(acct.verify_and_rotate(b"transfer 100 DOT to alice", &auth));
    println!(
        "  Chained Account auth size: {} B (16 B next_key + 272 B WOTS+C)",
        auth.to_bytes().len()
    );
}
