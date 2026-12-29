//! Example 1: **Post-Quantum Module-LWE Lattice Proof** over `ligerito-bitz`.
//!
//! Proves knowledge of short secret & error vectors `(s, e)` in the cyclotomic ring
//! `R_q = Z_q[X] / (X^N + 1)` satisfying:
//!   `A · s + e ≡ t  (mod q, X^N + 1)`   (ML-KEM / ML-DSA style relation)
//! with **free** coefficient infinity-norm bounds `s_j, e_i in [-2^{B-1}, 2^{B-1} - 1]`
//! enforced directly by BitZ's bit-width commitment over **Ligerito** (`Release128`).
//!
//! Run:
//!   cargo run --offline --release -p ligerito-bitz --example pq_lattice_proof

use std::time::Instant;

use ligerito_bitz::{
    eval_poly_mod, mod_add, mod_mul, mod_pow, negacyclic_mul_mod, AdmissionPolicy, BitzPcs,
    DEFAULT_GRIND_BITS,
};
use sha2::{Digest, Sha256};

const N: usize = 64; // ring degree X^N + 1 (power of two >= 32 for 32x packing)
const K: usize = 2; // rows of A (module rank)
const L: usize = 2; // cols of A (secret polynomials)
const B: usize = 4; // free 4-bit norm bound: shifted coeff in [0, 15] -> centered in [-8, 7]

fn main() {
    let q: u64 = 12_289; // classic lattice NTT-friendly prime
    let bias: u64 = 1 << (B - 1); // shift signed [-8, 7] -> unsigned [0, 15]

    // Deterministic public matrix A in R_q^{K x L}
    let mut a_mat = vec![vec![vec![0u64; N]; L]; K];
    for i in 0..K {
        for j in 0..L {
            for d in 0..N {
                let mut h = Sha256::new();
                h.update(b"pq-lattice-A");
                h.update([i as u8, j as u8, d as u8]);
                let raw = u64::from_le_bytes(h.finalize()[0..8].try_into().unwrap());
                a_mat[i][j][d] = raw % q;
            }
        }
    }

    // Short secret vector s in R_q^L and error vector e in R_q^K (all coeffs in [-3, 3]).
    let mut s_unsigned = vec![vec![0u64; N]; L];
    let mut e_unsigned = vec![vec![0u64; N]; K];
    let mut s_mod = vec![vec![0u64; N]; L];
    let mut e_mod = vec![vec![0u64; N]; K];
    for j in 0..L {
        for d in 0..N {
            let signed = ((j * 17 + d * 5) % 7) as i64 - 3;
            s_unsigned[j][d] = (signed + bias as i64) as u64;
            s_mod[j][d] = ((signed + q as i64) as u64) % q;
        }
    }
    for i in 0..K {
        for d in 0..N {
            let signed = ((i * 11 + d * 3 + 1) % 7) as i64 - 3;
            e_unsigned[i][d] = (signed + bias as i64) as u64;
            e_mod[i][d] = ((signed + q as i64) as u64) % q;
        }
    }

    // Public target t = A * s + e (mod q, X^N + 1).
    let mut t = vec![vec![0u64; N]; K];
    for i in 0..K {
        for j in 0..L {
            let prod = negacyclic_mul_mod(&a_mat[i][j], &s_mod[j], q);
            for d in 0..N {
                t[i][d] = mod_add(t[i][d], prod[d], q);
            }
        }
        for d in 0..N {
            t[i][d] = mod_add(t[i][d], e_mod[i][d], q);
        }
    }

    // Witness matrix f has (L + K) rows x N columns of unsigned B-bit shifted coefficients.
    let rows_f = L + K;
    let mut f = Vec::with_capacity(rows_f * N);
    for j in 0..L {
        f.extend_from_slice(&s_unsigned[j]);
    }
    for i in 0..K {
        f.extend_from_slice(&e_unsigned[i]);
    }

    // Verifier samples Fiat-Shamir evaluation point alpha in F_q and batching weights beta in F_q^K.
    let mut seed_h = Sha256::new();
    seed_h.update(b"pq-lattice-mlwe-v1");
    for row in &t {
        for &c in row {
            seed_h.update(c.to_le_bytes());
        }
    }
    let fs_seed: [u8; 32] = seed_h.finalize().into();
    // Because 11 is a primitive root of F_12289^* and 12288 = 96 * 128, `omega = 11^96 mod 12289`
    // is a primitive 128-th root of unity; every odd power satisfies `alpha^N ≡ -1 (mod q)`.
    let omega = mod_pow(11, (q - 1) / ((2 * N) as u64), q);
    debug_assert_eq!(mod_pow(omega, N as u64, q), q - 1);
    let root_idx = (u64::from_le_bytes(fs_seed[0..8].try_into().unwrap()) % (N as u64)) * 2 + 1;
    let alpha = mod_pow(omega, root_idx, q);
    debug_assert_eq!(mod_pow(alpha, N as u64, q), q - 1);
    let beta: Vec<u64> = (0..K)
        .map(|i| (u64::from_le_bytes(fs_seed[i * 8..(i + 1) * 8].try_into().unwrap()) % (q - 1)) + 1)
        .collect();

    // Tensor factorization: v1 (rows L+K) ⊗ v2 = (1, alpha, ..., alpha^{N-1}).
    let mut v2 = Vec::with_capacity(N);
    let mut p = 1u64;
    for _ in 0..N {
        v2.push(p);
        p = mod_mul(p, alpha, q);
    }
    let mut v1 = vec![0u64; rows_f];
    for j in 0..L {
        let mut acc = 0u64;
        for i in 0..K {
            acc = mod_add(acc, mod_mul(beta[i], eval_poly_mod(&a_mat[i][j], alpha, q), q), q);
        }
        v1[j] = acc;
    }
    for i in 0..K {
        v1[L + i] = beta[i];
    }

    // Account for the constant bias shift: sum_r v1[r] * bias * sum_d alpha^d.
    let sum_v2 = v2.iter().fold(0u64, |acc, &x| mod_add(acc, x, q));
    let sum_v1 = v1.iter().fold(0u64, |acc, &x| mod_add(acc, x, q));
    let bias_shift = mod_mul(mod_mul(sum_v1, sum_v2, q), bias, q);
    let mut target_eval = 0u64;
    for i in 0..K {
        target_eval = mod_add(target_eval, mod_mul(beta[i], eval_poly_mod(&t[i], alpha, q), q), q);
    }
    let mu_shifted = mod_add(target_eval, bias_shift, q);

    let t0 = Instant::now();
    let proof = BitzPcs::prove_tensor_ip(
        &f,
        rows_f,
        N,
        B,
        &v1,
        &v2,
        q,
        mu_shifted,
        b"pq-lattice-mlwe-v1",
        AdmissionPolicy::Release128,
        DEFAULT_GRIND_BITS,
    )
    .expect("prove lattice MLWE relation");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let ok = BitzPcs::verify_tensor_ip(
        &proof,
        &v1,
        &v2,
        q,
        mu_shifted,
        b"pq-lattice-mlwe-v1",
        AdmissionPolicy::Release128,
    )
    .expect("verify lattice MLWE proof");
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(ok, "honest lattice proof must verify");

    // Forgery check: perturb target evaluation by +1 -> MUST be rejected!
    let forged_ok = BitzPcs::verify_tensor_ip(
        &proof,
        &v1,
        &v2,
        q,
        mod_add(mu_shifted, 1, q),
        b"pq-lattice-mlwe-v1",
        AdmissionPolicy::Release128,
    )
    .unwrap();
    assert!(!forged_ok, "forged target t must fail verification");

    println!(
        "[pq-lattice-bitz] N={N} K={K} L={L} q={q} norm_bound=[-{bias}, {}] | Release128 grind={DEFAULT_GRIND_BITS}",
        bias - 1
    );
    println!(
        "[pq-lattice-bitz] prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB | honest={ok} forged={forged_ok}",
        proof.byte_size() as f64 / 1024.0
    );
}
