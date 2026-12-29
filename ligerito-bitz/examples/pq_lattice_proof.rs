//! Example 1: **Post-Quantum Module-LWE Lattice Proof** over `ligerito-bitz`.
//!
//! Commits to short secret & error vectors `(s, e)` in `R_q = Z_q[X] / (X^N + 1)` **FIRST**
//! over Ligerito (`Release128`), absorbs the Merkle `root`, and **strictly post-commit** samples
//! 4 independent NTT evaluation roots `alpha_1..alpha_4` of `X^N + 1 ≡ 0 (mod q)` + random row
//! batching vectors `beta_m`, opening all 4 evaluations in **1 single `GrindedLigeritoProof`**.
//!
//! Free coefficient infinity-norm bounds `s_j, e_i in [-8, 7]` are guaranteed directly by BitZ's
//! 4-bit witness commitment.
//!
//! Run:
//!   cargo run --offline --release -p ligerito-bitz --example pq_lattice_proof

use std::time::Instant;

use ligerito::Transcript;
use ligerito_bitz::{
    eval_poly_mod, mod_add, mod_mul, mod_pow, negacyclic_mul_mod, AdmissionPolicy, BitzPcs,
    PostCommitClaim, DEFAULT_GRIND_BITS,
};
use sha2::{Digest, Sha256};

const N: usize = 64; // ring degree X^N + 1
const K: usize = 2; // rows of A
const L: usize = 2; // cols of A
const B: usize = 4; // free 4-bit norm bound: shifted coeff in [0, 15] -> centered [-8, 7]
const NUM_CHECKS: usize = 4; // 4 post-commit NTT roots opened in 1 Ligerito proof

fn derive_root_and_beta(root: &[u8; 32], idx: usize, q: u64) -> (u64, Vec<u64>) {
    let mut h = Sha256::new();
    h.update(b"pq-lattice-post-commit-v2");
    h.update(root);
    h.update((idx as u64).to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    let omega = mod_pow(11, (q - 1) / ((2 * N) as u64), q);
    let r_idx = (u64::from_le_bytes(d[0..8].try_into().unwrap()) % (N as u64)) * 2 + 1;
    let alpha = mod_pow(omega, r_idx, q);
    let beta: Vec<u64> = (0..K)
        .map(|i| (u64::from_le_bytes(d[8 + i * 8..16 + i * 8].try_into().unwrap()) % (q - 1)) + 1)
        .collect();
    (alpha, beta)
}

fn build_mlwe_claim(
    a_mat: &[Vec<Vec<u64>>],
    t: &[Vec<u64>],
    alpha: u64,
    beta: &[u64],
    q: u64,
    bias: u64,
) -> PostCommitClaim {
    let mut v2 = Vec::with_capacity(N);
    let mut p = 1u64;
    for _ in 0..N {
        v2.push(p);
        p = mod_mul(p, alpha, q);
    }
    let mut v1 = vec![0u64; L + K];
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
    let sum_v2 = v2.iter().fold(0u64, |acc, &x| mod_add(acc, x, q));
    let sum_v1 = v1.iter().fold(0u64, |acc, &x| mod_add(acc, x, q));
    let bias_shift = mod_mul(mod_mul(sum_v1, sum_v2, q), bias, q);
    let mut target_eval = 0u64;
    for i in 0..K {
        target_eval = mod_add(target_eval, mod_mul(beta[i], eval_poly_mod(&t[i], alpha, q), q), q);
    }
    PostCommitClaim {
        q,
        v1,
        v2,
        mu: mod_add(target_eval, bias_shift, q),
    }
}

fn main() {
    let q: u64 = 12_289;
    let bias: u64 = 1 << (B - 1);

    let mut a_mat = vec![vec![vec![0u64; N]; L]; K];
    for i in 0..K {
        for j in 0..L {
            for d in 0..N {
                let mut h = Sha256::new();
                h.update(b"pq-lattice-A");
                h.update([i as u8, j as u8, d as u8]);
                a_mat[i][j][d] = u64::from_le_bytes(h.finalize()[0..8].try_into().unwrap()) % q;
            }
        }
    }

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

    let mut f = Vec::with_capacity((L + K) * N);
    for j in 0..L {
        f.extend_from_slice(&s_unsigned[j]);
    }
    for i in 0..K {
        f.extend_from_slice(&e_unsigned[i]);
    }

    let ctx = b"pq-lattice-mlwe-post-commit-v2";
    let t0 = Instant::now();
    let (proof, ()) = BitzPcs::prove_post_commit_claims(
        &f,
        L + K,
        N,
        B,
        ctx,
        AdmissionPolicy::Release128,
        DEFAULT_GRIND_BITS,
        |fs, root| {
            // Bind public target `t` into transcript before sampling roots!
            let mut tb = Vec::with_capacity(K * N * 8);
            for row in &t {
                for &c in row {
                    tb.extend_from_slice(&c.to_le_bytes());
                }
            }
            fs.absorb_bytes(b"mlwe-target-t", &tb);
            let claims = (0..NUM_CHECKS)
                .map(|idx| {
                    let (alpha, beta) = derive_root_and_beta(root, idx, q);
                    build_mlwe_claim(&a_mat, &t, alpha, &beta, q, bias)
                })
                .collect();
            Ok((claims, ()))
        },
    )
    .expect("prove post-commit lattice MLWE relation");
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let verify_with = |target: &[Vec<u64>]| {
        BitzPcs::verify_post_commit_claims(
            &proof,
            L + K,
            N,
            B,
            ctx,
            AdmissionPolicy::Release128,
            |fs, root| {
            let mut tb = Vec::with_capacity(K * N * 8);
            for row in target {
                for &c in row {
                    tb.extend_from_slice(&c.to_le_bytes());
                }
            }
            fs.absorb_bytes(b"mlwe-target-t", &tb);
            Some(
                (0..NUM_CHECKS)
                    .map(|idx| {
                        let (alpha, beta) = derive_root_and_beta(root, idx, q);
                        build_mlwe_claim(&a_mat, target, alpha, &beta, q, bias)
                    })
                    .collect(),
            )
        })
        .unwrap()
    };

    let t1 = Instant::now();
    let ok = verify_with(&t);
    let verify_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert!(ok, "honest post-commit lattice proof must verify");

    let mut bad_t = t.clone();
    bad_t[0][0] = mod_add(bad_t[0][0], 1, q);
    let forged_ok = verify_with(&bad_t);
    assert!(!forged_ok, "forged target t must fail verification");

    println!(
        "[pq-lattice-bitz-v2] N={N} K={K} L={L} q={q} checks={NUM_CHECKS} (post-commit) norm=[-{bias}, {}] | Release128 grind={DEFAULT_GRIND_BITS}",
        bias - 1
    );
    println!(
        "[pq-lattice-bitz-v2] prove={prove_ms:.1}ms verify={verify_ms:.1}ms size={:.1} KiB | honest={ok} forged={forged_ok}",
        proof.byte_size() as f64 / 1024.0
    );
}
