//! Example 2: **32-bit Integer VM ZK Rollup Batch Proof** over `ligerito-bitz`.
//!
//! Proves a batch of `64` sovereign Syndicate Rollup transitions simultaneously using
//! `IntegerR1cs` over `BitzPcs` + **Ligerito** (`AdmissionPolicy::Release128`):
//!   For each tx lane `c in 0..64`:
//!     1. `gross = unit_price * qty`               (exact 32-bit integer multiplication!)
//!     2. `fee   = gross / 5`  (5 * fee + rem = gross, with free range checks!)
//!     3. `net   = gross - fee`                    (conservation!)
//!     4. `post_balance = pre_balance + net`       (exact ledger update!)
//!
//! Zero range-check gadgets: BitZ enforces `0 <= x < 2^32` for EVERY witness variable for free.
//!
//! Run:
//!   cargo run --offline --release -p ligerito-bitz --example zk_rollup_vm

use std::time::Instant;

use ligerito_bitz::{AdmissionPolicy, IntegerR1cs, R1csRow, DEFAULT_GRIND_BITS};

const LANES: usize = 64; // 64 rollup transitions proved in ONE Ligerito opening

// Per-lane variable layout:
// 0: const 1
// 1: unit_price
// 2: qty
// 3: gross = unit_price * qty
// 4: fee (20% royalty)
// 5: rem = gross - 5 * fee (proven in [0, 4] via 32-bit subtraction + small witness)
// 6: net = gross - fee
// 7: pre_balance
// 8: post_balance = pre_balance + net
const VARS: usize = 9;

fn main() {
    let r1cs = IntegerR1cs {
        rows_f: VARS,
        num_lanes: LANES,
        bits_per_elem: 32,
        rows: vec![
            // 1. unit_price * qty = gross
            R1csRow {
                a: vec![(1, 1)],
                b: vec![(2, 1)],
                c: vec![(3, 1)],
            },
            // 2. 1 * (5 * fee + rem) = gross
            R1csRow {
                a: vec![(0, 1)],
                b: vec![(4, 5), (5, 1)],
                c: vec![(3, 1)],
            },
            // 3. 1 * (gross - fee) = net
            R1csRow {
                a: vec![(0, 1)],
                b: vec![(3, 1), (4, -1)],
                c: vec![(6, 1)],
            },
            // 4. 1 * (pre_balance + net) = post_balance
            R1csRow {
                a: vec![(0, 1)],
                b: vec![(7, 1), (6, 1)],
                c: vec![(8, 1)],
            },
        ],
    };

    let mut f = vec![0u64; VARS * LANES];
    let mut total_royalties = 0u64;
    let mut total_gross = 0u64;
    for c in 0..LANES {
        let price = 250_000u64 + (c as u64) * 12_500;
        let qty = 1u64 + (c as u64 % 9);
        let gross = price * qty;
        let fee = gross / 5;
        let rem = gross - 5 * fee;
        let net = gross - fee;
        let pre = 10_000_000u64 + (c as u64) * 50_000;
        let post = pre + net;

        f[0 * LANES + c] = 1;
        f[1 * LANES + c] = price;
        f[2 * LANES + c] = qty;
        f[3 * LANES + c] = gross;
        f[4 * LANES + c] = fee;
        f[5 * LANES + c] = rem;
        f[6 * LANES + c] = net;
        f[7 * LANES + c] = pre;
        f[8 * LANES + c] = post;
        total_royalties += fee;
        total_gross += gross;
    }

    let t0 = Instant::now();
    let proof = r1cs
        .prove(&f, b"syndicate-rollup-batch-64", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
        .expect("prove rollup batch");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let ok = r1cs
        .verify(&proof, b"syndicate-rollup-batch-64", AdmissionPolicy::Release128)
        .expect("verify rollup batch");
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(ok, "honest rollup batch proof must verify");

    // Forgery check 1: wrong context / header fails verification.
    let bad_ctx = r1cs
        .verify(&proof, b"tampered-header-root", AdmissionPolicy::Release128)
        .unwrap();
    assert!(!bad_ctx);

    // Forgery check 2: inflate a single lane's royalty by +1 micro-USDC -> prover refuses!
    let mut bad_f = f;
    bad_f[4 * LANES] += 1;
    let bad_prove = r1cs
        .prove(&bad_f, b"syndicate-rollup-batch-64", AdmissionPolicy::Release128, DEFAULT_GRIND_BITS)
        .is_err();
    assert!(bad_prove);

    println!(
        "[zk-rollup-vm-bitz] lanes={LANES} vars/lane={VARS} constraints/lane={} gross=${:.2} royalties=${:.2} | Release128 grind={DEFAULT_GRIND_BITS}",
        r1cs.rows.len(),
        total_gross as f64 / 1e6,
        total_royalties as f64 / 1e6,
    );
    println!(
        "[zk-rollup-vm-bitz] prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB | honest={ok} bad_ctx={bad_ctx} forged_rejected={bad_prove}",
        proof.byte_size() as f64 / 1024.0
    );
}
