use std::time::Instant;

use ligerito::FiatShamir;
use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};
use ligerito_bitz::gkr::{
    generator, pow_u128, prove_batched_grand_product, verify_batched_grand_product,
};

fn bench_size(r1: usize, r2: usize) {
    let l1 = 1usize << r1;
    let l2 = 1usize << r2;
    let total_bits = l1 * l2;

    let mut bits = vec![0u8; total_bits];
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    for b in &mut bits {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x & 1) as u8;
    }

    let g = generator();
    let y: Vec<F> = (0..l1).map(|i| pow_u128(g, (i as u128) * 17 + 3)).collect();
    let mut g_mu = vec![F::one(); l2];
    for i in 0..l1 {
        let yi = y[i];
        let row = &bits[i * l2..(i + 1) * l2];
        for j in 0..l2 {
            if row[j] & 1 == 1 {
                g_mu[j] = g_mu[j].mul(&yi);
            }
        }
    }

    // Warmup
    let mut fs_p = FiatShamir::new_blake3();
    let (proof, _) = prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_p);
    let mut fs_v = FiatShamir::new_blake3();
    assert!(verify_batched_grand_product(&proof, &y, &g_mu, &mut fs_v).is_some());

    let t0 = Instant::now();
    let mut fs_p = FiatShamir::new_blake3();
    let (proof, _) = prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, &mut fs_p);
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut fs_v = FiatShamir::new_blake3();
    assert!(verify_batched_grand_product(&proof, &y, &g_mu, &mut fs_v).is_some());
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let round_bytes: usize = proof
        .layers
        .iter()
        .map(|l| l.rounds.len() * std::mem::size_of_val(&l.rounds[0]) + 32)
        .sum();
    let proof_bytes = round_bytes + proof.col_claims.len() * 16;

    println!(
        "2^{} bits (l1=2^{}, l2=2^{}): prove={:.2}ms verify={:.3}ms size={} B",
        r1 + r2,
        r1,
        r2,
        prove_ms,
        verify_ms,
        proof_bytes
    );
}

fn main() {
    for (r1, r2) in [(8, 8), (10, 8), (10, 10), (11, 9)] {
        bench_size(r1, r2);
    }
}
