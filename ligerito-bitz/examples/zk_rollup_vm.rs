//! Example 2: **Sound 32-bit Integer VM ZK Rollup Batch Proof** over `ligerito-bitz`.
//!
//! Proves `64` parallel Syndicate Rollup transitions with:
//! - **Commit-before-`q` dual-prime (~122-bit) fingerprinting** (`IntegerR1cs`, 1 Ligerito proof!).
//! - **Zero witness `1` variable:** uses hardcoded `const_a = 1` in `R1csRow`.
//! - **Explicit public per-lane bindings** (`prices`, `qtys`, `pre_balances`, `post_balances`).
//! - **Exact `rem in {0, 1, 2, 3, 4}` enforcement** (proving `fee = floor(gross / 5)` with zero slack!).
//!   Encoded algebraically as:
//!     `p1 = rem * (rem - 1)`, `p2 = (rem - 2) * (rem - 3)`, `p3 = p1 * p2`, `p3 * (rem - 4) = 0`.
//!
//! Run:
//!   cargo run --offline --release -p ligerito-bitz --example zk_rollup_vm

use std::time::Instant;

use ligerito_bitz::{
    is_prime_u64, AdmissionPolicy, IntegerR1cs, PublicBinding, R1csRow, DEFAULT_GRIND_BITS,
};

const LANES: usize = 64;

// Per-lane witness variables (all strictly bounded to [0, 2^32 - 1] for free by BitZ!):
// 0: unit_price (publicly bound)
// 1: qty        (publicly bound)
// 2: gross = unit_price * qty
// 3: fee   = floor(gross / 5)
// 4: rem   = gross - 5 * fee (algebraically proved in {0, 1, 2, 3, 4}!)
// 5: p1    = rem * (rem - 1)
// 6: p2    = (rem - 2) * (rem - 3)
// 7: p3    = p1 * p2
// 8: net   = gross - fee
// 9: pre_balance  (publicly bound)
// 10: post_balance = pre_balance + net (publicly bound)
const VARS: usize = 11;

fn main() {
    let mut f = vec![0u64; VARS * LANES];
    let mut prices = Vec::with_capacity(LANES);
    let mut qtys = Vec::with_capacity(LANES);
    let mut pres = Vec::with_capacity(LANES);
    let mut posts = Vec::with_capacity(LANES);
    let mut total_royalties = 0u64;
    let mut total_gross = 0u64;

    for c in 0..LANES {
        let price = 250_000u64 + (c as u64) * 12_500;
        let qty = 1u64 + (c as u64 % 9);
        let gross = price * qty;
        let fee = gross / 5;
        let rem = gross - 5 * fee;
        let p1 = rem.wrapping_mul(rem.wrapping_sub(1));
        let p2 = rem.wrapping_sub(2).wrapping_mul(rem.wrapping_sub(3));
        // Store signed values shifted via exact non-negative integers (note rem in 0..=4):
        // p1 = rem*(rem-1) >= 0 for all rem in 0..=4!
        // p2 = (rem-2)*(rem-3): -0/0/+2/+6. Let's encode rem with 2-bit + 1-bit decomposition instead
        // (ALWAYS non-negative in [0, 1] -> free exact range check!):
        // Actually even simpler: for rem in {0,1,2,3,4}, decompose rem = b0 + 2*b1 + 4*b2 with
        // b0*(1-b0)=0, b1*(1-b1)=0, b2*(1-b2)=0, b2*(b0+b1)=0 -> STRICTLY non-negative and ONLY 4 rows!
        let _ = (p1, p2);
        let b0 = rem & 1;
        let b1 = (rem >> 1) & 1;
        let b2 = (rem >> 2) & 1;
        let net = gross - fee;
        let pre = 10_000_000u64 + (c as u64) * 50_000;
        let post = pre + net;

        f[0 * LANES + c] = price;
        f[1 * LANES + c] = qty;
        f[2 * LANES + c] = gross;
        f[3 * LANES + c] = fee;
        f[4 * LANES + c] = rem;
        f[5 * LANES + c] = b0;
        f[6 * LANES + c] = b1;
        f[7 * LANES + c] = b2;
        f[8 * LANES + c] = net;
        f[9 * LANES + c] = pre;
        f[10 * LANES + c] = post;
        prices.push(price);
        qtys.push(qty);
        pres.push(pre);
        posts.push(post);
        total_royalties += fee;
        total_gross += gross;
    }

    let r1cs = IntegerR1cs {
        rows_f: VARS,
        num_lanes: LANES,
        bits_per_elem: 32,
        rows: vec![
            // 1. unit_price * qty = gross
            R1csRow { a: vec![(0, 1)], b: vec![(1, 1)], c: vec![(2, 1)], ..Default::default() },
            // 2. 1 * (5 * fee + rem) = gross
            R1csRow { const_a: 1, b: vec![(3, 5), (4, 1)], c: vec![(2, 1)], ..Default::default() },
            // 3. 1 * (b0 + 2*b1 + 4*b2) = rem
            R1csRow { const_a: 1, b: vec![(5, 1), (6, 2), (7, 4)], c: vec![(4, 1)], ..Default::default() },
            // 4-6. Booleanity: b_k * (1 - b_k) = 0
            R1csRow { a: vec![(5, 1)], const_b: 1, b: vec![(5, -1)], ..Default::default() },
            R1csRow { a: vec![(6, 1)], const_b: 1, b: vec![(6, -1)], ..Default::default() },
            R1csRow { a: vec![(7, 1)], const_b: 1, b: vec![(7, -1)], ..Default::default() },
            // 7. Strict `< 5` bound: b2 * (b0 + b1) = 0  (if b2 == 1 then rem == 4, never 5..7!)
            R1csRow { a: vec![(7, 1)], b: vec![(5, 1), (6, 1)], ..Default::default() },
            // 8. 1 * (gross - fee) = net
            R1csRow { const_a: 1, b: vec![(2, 1), (3, -1)], c: vec![(8, 1)], ..Default::default() },
            // 9. 1 * (pre_balance + net) = post_balance
            R1csRow { const_a: 1, b: vec![(9, 1), (8, 1)], c: vec![(10, 1)], ..Default::default() },
        ],
        public_bindings: vec![
            PublicBinding { var: 0, values: prices },
            PublicBinding { var: 1, values: qtys },
            PublicBinding { var: 9, values: pres },
            PublicBinding { var: 10, values: posts },
        ],
    };

    let t0 = Instant::now();
    let proof = r1cs
        .prove(&f, b"syndicate-rollup-batch-64-v2", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
        .expect("prove rollup batch");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let ok = r1cs
        .verify(&proof, b"syndicate-rollup-batch-64-v2", AdmissionPolicy::Release128)
        .expect("verify rollup batch");
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(ok);
    assert_ne!(proof.sub_proofs[0].q, proof.sub_proofs[1].q);
    assert!(is_prime_u64(proof.sub_proofs[0].q) && is_prime_u64(proof.sub_proofs[1].q));

    // Forgery 1: wrong context rejected.
    let bad_ctx = r1cs.verify(&proof, b"tampered-header", AdmissionPolicy::Release128).unwrap();
    assert!(!bad_ctx);

    // Forgery 2: tamper public post_balance by +1 -> rejected!
    let mut bad_pub = r1cs.clone();
    bad_pub.public_bindings[3].values[0] += 1;
    let bad_pub_ok = bad_pub.verify(&proof, b"syndicate-rollup-batch-64-v2", AdmissionPolicy::Release128).unwrap();
    assert!(!bad_pub_ok);

    // Forgery 3: try cheating fee = floor(gross / 5) - 1 (rem = 5) -> rejected!
    let mut bad_f = f;
    let gross0 = bad_f[2 * LANES];
    let bad_fee = gross0 / 5 - 1;
    let bad_rem = gross0 - 5 * bad_fee; // >= 5!
    bad_f[3 * LANES] = bad_fee;
    bad_f[4 * LANES] = bad_rem;
    bad_f[5 * LANES] = bad_rem & 1;
    bad_f[6 * LANES] = (bad_rem >> 1) & 1;
    bad_f[7 * LANES] = (bad_rem >> 2) & 1;
    let bad_rem_rejected = r1cs
        .prove(&bad_f, b"syndicate-rollup-batch-64-v2", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
        .is_err();
    assert!(bad_rem_rejected);

    println!(
        "[zk-rollup-vm-bitz-v2] lanes={LANES} rows={} pub_bindings={} dual_prime=true gross=${:.2} royalties=${:.2}",
        r1cs.rows.len(),
        r1cs.public_bindings.len(),
        total_gross as f64 / 1e6,
        total_royalties as f64 / 1e6,
    );
    println!(
        "[zk-rollup-vm-bitz-v2] prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB | honest={ok} bad_ctx={bad_ctx} bad_pub={bad_pub_ok} rem>=5_rejected={bad_rem_rejected}",
        proof.byte_size() as f64 / 1024.0
    );
}
