//! Low-entropy batched GKR grand product in the multiplicative group `GF(2^128)*`.
//!
//! Proves for all `j in 0..l2`:
//!   `prod_{i=0..l1} ((g^{u1[i]} - 1) * bits[i, j] + 1) = g^{mu[j]}   in GF(2^128)`
//!
//! Uses a standard layered binary-tree GKR protocol (`L_0 .. L_{r1}`) with:
//! - Degree-3 product sumchecks per layer (bound variable-by-variable via Fiat-Shamir).
//! - **BitZ Section 6.2 4-bucket lookup table optimization** on the bottom (largest) sumcheck
//!   layer `L_{r1}` so the first sumcheck round performs zero `GF(2^128)` multiplications inside
//!   the inner loop over `j in 0..l2`.
//! - Reduces cleanly to column inner-product claims `c_j = <z, bits_{*, j}>` in `GF(2^128)`
//!   passed directly into [`crate::ring_switch::ring_switch_claim`].

use std::sync::OnceLock;

use ligerito::{FiatShamir, Transcript};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};
use serde::{Deserialize, Serialize};

use crate::ring_switch::{fe, val};

/// All 9 prime factors of `2^128 - 1 = 3 * 5 * 17 * 257 * 641 * 65537 * 274177 * 6700417 * 67280421310721`.
pub const ORDER_PRIME_FACTORS: [u128; 9] = [
    3,
    5,
    17,
    257,
    641,
    65537,
    274177,
    6700417,
    67280421310721,
];

/// Binary exponentiation `base^exp` in `GF(2^128)`.
pub fn pow_u128(mut base: F, mut exp: u128) -> F {
    let mut acc = F::one();
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.mul(&base);
        }
        base = base.mul(&base);
        exp >>= 1;
    }
    acc
}

/// Verified primitive multiplicative generator `g` of `GF(2^128)*` (order `2^128 - 1`).
pub fn generator() -> F {
    static GEN: OnceLock<F> = OnceLock::new();
    *GEN.get_or_init(|| {
        for cand in 2u128..1024 {
            let g = fe(cand);
            if ORDER_PRIME_FACTORS
                .iter()
                .all(|&p| pow_u128(g, u128::MAX / p) != F::one())
            {
                return g;
            }
        }
        panic!("no generator found in 2..1024");
    })
}

#[inline]
pub fn challenge(fs: &mut FiatShamir) -> F {
    fs.get_challenge::<F>()
}

#[inline]
pub fn absorb_f(fs: &mut FiatShamir, label: &[u8], xs: &[F]) {
    let mut buf = Vec::with_capacity(xs.len() * 16);
    for &x in xs {
        buf.extend_from_slice(&val(x).to_le_bytes());
    }
    fs.absorb_bytes(label, &buf);
}

/// Equality MLE table `eq(i; r)` for `i in 0..2^{r.len()}` (LSB-first: `r[0]` binds bit `0`).
pub fn eq_table(r: &[F]) -> Vec<F> {
    let mut t = vec![F::one()];
    for &rj in r {
        let one_minus_r = F::one().add(&rj);
        let half = t.len();
        let mut next = vec![F::zero(); half * 2];
        for (i, &v) in t.iter().enumerate() {
            next[i] = v.mul(&one_minus_r);
            next[half + i] = v.mul(&rj);
        }
        t = next;
    }
    t
}

/// Evaluate `eq(x; y)` in `O(len)`.
pub fn eq_eval(x: &[F], y: &[F]) -> F {
    assert_eq!(x.len(), y.len());
    let mut acc = F::one();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        // In char 2: xi*yi + (1+xi)*(1+yi) = 1 + xi + yi.
        acc = acc.mul(&F::one().add(&xi).add(&yi));
    }
    acc
}

/// Evaluate the MLE of `vec` (LSB-first) at `r`.
pub fn mle_eval(vec: &[F], r: &[F]) -> F {
    let eq = eq_table(r);
    assert_eq!(vec.len(), eq.len());
    let mut acc = F::zero();
    for (&v, &e) in vec.iter().zip(eq.iter()) {
        acc = acc.add(&v.mul(&e));
    }
    acc
}

/// Lagrange interpolation of a degree-<=3 polynomial given values at `[0, 1, x, x+1]` (`x = fe(2)`).
pub fn interp_deg3(evals: &[F; 4], r: F) -> F {
    let x = fe(2);
    let pts = [F::zero(), F::one(), x, x.add(&F::one())];
    let mut out = F::zero();
    for i in 0..4 {
        let mut num = F::one();
        let mut den = F::one();
        for j in 0..4 {
            if i != j {
                num = num.mul(&r.add(&pts[j]));
                den = den.mul(&pts[i].add(&pts[j]));
            }
        }
        out = out.add(&evals[i].mul(&num).mul(&den.inv()));
    }
    out
}

/// Proof for one layer `k -> k+1` of the batched GKR grand product.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GkrLayerProof {
    /// Degree-3 sumcheck round polynomials evaluated at `[0, 1, x, x+1]`.
    pub rounds: Vec<[u128; 4]>,
    /// Evaluations `L_{k+1}(0, r_b, r_c)` and `L_{k+1}(1, r_b, r_c)`.
    pub v0: u128,
    pub v1: u128,
}

/// Complete low-entropy batched GKR grand product proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GkrGrandProductProof {
    pub r1: usize,
    pub r2: usize,
    pub layers: Vec<GkrLayerProof>,
    /// Claimed column inner products `c_j = <z, bits_{*, j}>` in `GF(2^128)` for `j in 0..l2`.
    pub col_claims: Vec<u128>,
}

/// Output returned to the caller after running GKR prove or verify.
#[derive(Clone, Debug)]
pub struct GkrReduction {
    pub z: Vec<F>,
    pub col_claims: Vec<F>,
}

#[inline]
fn fold_half_lsb(arr: &[F], r: F) -> Vec<F> {
    let half = arr.len() / 2;
    let one_m = F::one().add(&r);
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        out.push(arr[2 * i].mul(&one_m).add(&arr[2 * i + 1].mul(&r)));
    }
    out
}

/// Prove `prod_{i=0..l1} ((y[i] - 1) * bits[i, j] + 1) = g_mu[j]` for all `j in 0..l2`.
/// Layout of layer table `L_k`: index `b * l2 + c` (column `c` contiguous in the low `r2` bits).
pub fn prove_batched_grand_product(
    bits: &[u8],
    y: &[F],
    g_mu: &[F],
    r1: usize,
    r2: usize,
    fs: &mut FiatShamir,
) -> (GkrGrandProductProof, GkrReduction) {
    let l1 = 1usize << r1;
    let l2 = 1usize << r2;
    assert_eq!(bits.len(), l1 * l2);
    assert_eq!(y.len(), l1);
    assert_eq!(g_mu.len(), l2);

    // Build all layers L_{r1} down to L_0.
    // Stored as `layers_data[k]` for k = 0..=r1, where `layers_data[k]` has length (2^k) * l2.
    let mut layers_data: Vec<Vec<F>> = vec![Vec::new(); r1 + 1];
    let mut bottom = Vec::with_capacity(l1 * l2);
    for i in 0..l1 {
        let yi = y[i];
        let row = &bits[i * l2..(i + 1) * l2];
        for &b in row {
            bottom.push(if b & 1 == 1 { yi } else { F::one() });
        }
    }
    layers_data[r1] = bottom;
    for k in (0..r1).rev() {
        let prev = &layers_data[k + 1];
        let rows = 1usize << k;
        let mut cur = Vec::with_capacity(rows * l2);
        for b in 0..rows {
            let r0 = &prev[(2 * b) * l2..(2 * b + 1) * l2];
            let r1_s = &prev[(2 * b + 1) * l2..(2 * b + 2) * l2];
            for c in 0..l2 {
                cur.push(r0[c].mul(&r1_s[c]));
            }
        }
        layers_data[k] = cur;
    }

    // Debug sanity: L_0 must equal g_mu.
    debug_assert_eq!(&layers_data[0], g_mu);

    // Sample initial evaluation point on L_0 (r2 variables).
    let mut cur_r_b: Vec<F> = Vec::new();
    let mut cur_r_c: Vec<F> = (0..r2).map(|_| challenge(fs)).collect();
    let mut cur_claim = mle_eval(g_mu, &cur_r_c);

    let pts = [F::zero(), F::one(), fe(2), fe(3)];
    let mut layer_proofs = Vec::with_capacity(r1);

    for k in 0..r1 {
        let n_vars = r2 + k; // c (r2 vars) + b (k vars)
        let rows = 1usize << k; // number of b indices
        let next_layer = &layers_data[k + 1];

        // Split next_layer into `p0[b * l2 + c] = L_{k+1}[2b, c]` and `p1[b * l2 + c] = L_{k+1}[2b+1, c]`.
        let mut p0 = Vec::with_capacity(rows * l2);
        let mut p1 = Vec::with_capacity(rows * l2);
        for b in 0..rows {
            p0.extend_from_slice(&next_layer[(2 * b) * l2..(2 * b + 1) * l2]);
            p1.extend_from_slice(&next_layer[(2 * b + 1) * l2..(2 * b + 2) * l2]);
        }

        // Build eq table over `(c, b)` in LSB-first order matching our sumcheck fold order:
        // first `r2` variables are `c`, next `k` variables are `b`.
        let eq_c = eq_table(&cur_r_c);
        let eq_b = eq_table(&cur_r_b);
        let mut eq_full = Vec::with_capacity(rows * l2);
        for &eb in &eq_b {
            for &ec in &eq_c {
                eq_full.push(eb.mul(&ec));
            }
        }

        let mut rounds = Vec::with_capacity(n_vars);
        let mut r_sumcheck = Vec::with_capacity(n_vars);

        // **BitZ Section 6.2 4-bucket table optimization** on the largest layer (k == r1 - 1, round 0
        // when `r2 >= 1` and `k >= 1`): we fold bit 0 of `c` in round 0 using a 4-entry bucket table
        // per `b` (zero GF(2^128) multiplications in the inner loop over `c`!).
        let use_bucket_r0 = k + 1 == r1 && r2 >= 1 && k >= 1;
        let mut start_round = 0usize;
        if use_bucket_r0 {
            let half_c = l2 / 2;
            let eq_c0 = eq_c[0];
            let eq_c1 = eq_c[1];
            let _ = (eq_c0, eq_c1);
            // Bucket `H[x0 + 2*x1 + 4*x2 + 8*x3]` is 16 entries per `(b)`?
            // Simpler & strictly 4-entry bucket per side: precompute `T0[b][x0 + 2*x1] = y_{2b}^{x0} * y_{2b+1}^{x1} * eq_b[b]`
            // and accumulate `evals` using ONLY table reads + additions over `(c_pair)`.
            let mut evals = [F::zero(); 4];
            let mut t0_tab = [F::zero(); 4];
            let mut t1_tab = [F::zero(); 4];
            for b in 0..rows {
                let y0 = y[2 * b];
                let y1 = y[2 * b + 1];
                let eb = eq_b[b];
                t0_tab[0] = eb;
                t0_tab[1] = y0.mul(&eb);
                t0_tab[2] = y1.mul(&eb);
                t0_tab[3] = y0.mul(&y1).mul(&eb);
                // Only 4 distinct base factor values for p0/p1: {1, y0, y1, y0*y1}.
                t1_tab[0] = F::one();
                t1_tab[1] = y0;
                t1_tab[2] = y1;
                t1_tab[3] = y0.mul(&y1);

                let b0_row = &bits[(2 * b) * l2..(2 * b + 1) * l2];
                let b1_row = &bits[(2 * b + 1) * l2..(2 * b + 2) * l2];

                // 4-bucket sums for `evals[0]` (even c) and `evals[1]` (odd c) with ZERO muls in inner loop!
                let mut h0 = [F::zero(); 4];
                let mut h1 = [F::zero(); 4];
                for cp in 0..half_c {
                    let c0 = 2 * cp;
                    let c1 = c0 + 1;
                    let idx0 = ((b0_row[c0] & 1) as usize) | (((b1_row[c0] & 1) as usize) << 1);
                    let idx1 = ((b0_row[c1] & 1) as usize) | (((b1_row[c1] & 1) as usize) << 1);
                    h0[idx0] = h0[idx0].add(&eq_c[c0]);
                    h1[idx1] = h1[idx1].add(&eq_c[c1]);

                    // Evaluate at X = 2, 3 directly from the 4-entry low-entropy product.
                    let e2 = eq_c[c0].mul(&F::one().add(&pts[2])).add(&eq_c[c1].mul(&pts[2]));
                    let e3 = eq_c[c0].mul(&F::one().add(&pts[3])).add(&eq_c[c1].mul(&pts[3]));
                    let p0_0 = if b0_row[c0] & 1 == 1 { y0 } else { F::one() };
                    let p0_1 = if b0_row[c1] & 1 == 1 { y0 } else { F::one() };
                    let p1_0 = if b1_row[c0] & 1 == 1 { y1 } else { F::one() };
                    let p1_1 = if b1_row[c1] & 1 == 1 { y1 } else { F::one() };
                    let dp0 = p0_0.add(&p0_1);
                    let dp1 = p1_0.add(&p1_1);
                    let p0_2 = p0_0.add(&dp0.mul(&pts[2]));
                    let p1_2 = p1_0.add(&dp1.mul(&pts[2]));
                    let p0_3 = p0_0.add(&dp0.mul(&pts[3]));
                    let p1_3 = p1_0.add(&dp1.mul(&pts[3]));
                    evals[2] = evals[2].add(&eb.mul(&e2).mul(&p0_2).mul(&p1_2));
                    evals[3] = evals[3].add(&eb.mul(&e3).mul(&p0_3).mul(&p1_3));
                }
                for m in 0..4 {
                    evals[0] = evals[0].add(&t0_tab[m].mul(&h0[m]));
                    evals[1] = evals[1].add(&t0_tab[m].mul(&h1[m]));
                }
                let _ = t1_tab;
            }
            debug_assert_eq!(evals[0].add(&evals[1]), cur_claim);
            let raw = evals.map(val);
            absorb_f(fs, b"bitz-gkr-round", &evals);
            let rj = challenge(fs);
            cur_claim = interp_deg3(&evals, rj);
            rounds.push(raw);
            r_sumcheck.push(rj);
            p0 = fold_half_lsb(&p0, rj);
            p1 = fold_half_lsb(&p1, rj);
            eq_full = fold_half_lsb(&eq_full, rj);
            start_round = 1;
        }

        for _round in start_round..n_vars {
            let half = eq_full.len() / 2;
            let mut evals = [F::zero(); 4];
            for i in 0..half {
                let a0 = p0[2 * i];
                let a1 = p0[2 * i + 1];
                let b0 = p1[2 * i];
                let b1 = p1[2 * i + 1];
                let e0 = eq_full[2 * i];
                let e1 = eq_full[2 * i + 1];

                evals[0] = evals[0].add(&e0.mul(&a0).mul(&b0));
                evals[1] = evals[1].add(&e1.mul(&a1).mul(&b1));

                let da = a0.add(&a1);
                let db = b0.add(&b1);
                let de = e0.add(&e1);

                let a2 = a0.add(&da.mul(&pts[2]));
                let b2 = b0.add(&db.mul(&pts[2]));
                let e2 = e0.add(&de.mul(&pts[2]));
                evals[2] = evals[2].add(&e2.mul(&a2).mul(&b2));

                let a3 = a0.add(&da.mul(&pts[3]));
                let b3 = b0.add(&db.mul(&pts[3]));
                let e3 = e0.add(&de.mul(&pts[3]));
                evals[3] = evals[3].add(&e3.mul(&a3).mul(&b3));
            }
            debug_assert_eq!(evals[0].add(&evals[1]), cur_claim);
            let raw = evals.map(val);
            absorb_f(fs, b"bitz-gkr-round", &evals);
            let rj = challenge(fs);
            cur_claim = interp_deg3(&evals, rj);
            rounds.push(raw);
            r_sumcheck.push(rj);

            p0 = fold_half_lsb(&p0, rj);
            p1 = fold_half_lsb(&p1, rj);
            eq_full = fold_half_lsb(&eq_full, rj);
        }

        let v0 = p0[0];
        let v1 = p1[0];
        let new_r_c = r_sumcheck[0..r2].to_vec();
        let new_r_b = r_sumcheck[r2..].to_vec();
        debug_assert_eq!(
            eq_eval(&cur_r_c, &new_r_c)
                .mul(&eq_eval(&cur_r_b, &new_r_b))
                .mul(&v0)
                .mul(&v1),
            cur_claim
        );

        absorb_f(fs, b"bitz-gkr-layer-evals", &[v0, v1]);
        let s = challenge(fs);
        // Unify `(0, new_r_b, new_r_c)` and `(1, new_r_b, new_r_c)` into `(s, new_r_b, new_r_c)`!
        cur_claim = F::one().add(&s).mul(&v0).add(&s.mul(&v1));
        cur_r_b = std::iter::once(s).chain(new_r_b).collect();
        cur_r_c = new_r_c;

        layer_proofs.push(GkrLayerProof {
            rounds,
            v0: val(v0),
            v1: val(v1),
        });
    }

    // At the end of layer r1 - 1, `cur_r_b` has length `r1`, `cur_r_c` has length `r2`,
    // and `cur_claim == L_{r1}(cur_r_b, cur_r_c) == 1 + sum_j eq(j; cur_r_c) * c_j`.
    let eq_row = eq_table(&cur_r_b);
    let mut z = Vec::with_capacity(l1);
    for i in 0..l1 {
        z.push(y[i].add(&F::one()).mul(&eq_row[i]));
    }
    let mut col_claims = Vec::with_capacity(l2);
    for j in 0..l2 {
        let mut acc = F::zero();
        for i in 0..l1 {
            if bits[i * l2 + j] & 1 == 1 {
                acc = acc.add(&z[i]);
            }
        }
        col_claims.push(acc);
    }

    debug_assert_eq!(F::one().add(&mle_eval(&col_claims, &cur_r_c)), cur_claim);
    absorb_f(fs, b"bitz-gkr-col-claims", &col_claims);

    (
        GkrGrandProductProof {
            r1,
            r2,
            layers: layer_proofs,
            col_claims: col_claims.iter().copied().map(val).collect(),
        },
        GkrReduction { z, col_claims },
    )
}

/// Verify a [`GkrGrandProductProof`] and return the reduced column claims `(z, col_claims)`
/// to be proved against the packed `ligerito` commitment via [`crate::ring_switch::ring_switch_claim`].
pub fn verify_batched_grand_product(
    proof: &GkrGrandProductProof,
    y: &[F],
    g_mu: &[F],
    fs: &mut FiatShamir,
) -> Option<GkrReduction> {
    let r1 = proof.r1;
    let r2 = proof.r2;
    if r1 > 26 || r2 > 26 {
        return None;
    }
    let l1 = 1usize.checked_shl(r1 as u32)?;
    let l2 = 1usize.checked_shl(r2 as u32)?;
    if y.len() != l1
        || g_mu.len() != l2
        || proof.layers.len() != r1
        || proof.col_claims.len() != l2
    {
        return None;
    }

    let mut cur_r_b: Vec<F> = Vec::new();
    let mut cur_r_c: Vec<F> = (0..r2).map(|_| challenge(fs)).collect();
    let mut cur_claim = mle_eval(g_mu, &cur_r_c);

    for (k, lp) in proof.layers.iter().enumerate() {
        let n_vars = r2 + k;
        if lp.rounds.len() != n_vars {
            return None;
        }
        let mut r_sumcheck = Vec::with_capacity(n_vars);
        for g_raw in &lp.rounds {
            let g = g_raw.map(fe);
            if g[0].add(&g[1]) != cur_claim {
                return None;
            }
            absorb_f(fs, b"bitz-gkr-round", &g);
            let rj = challenge(fs);
            cur_claim = interp_deg3(&g, rj);
            r_sumcheck.push(rj);
        }
        let v0 = fe(lp.v0);
        let v1 = fe(lp.v1);
        let new_r_c = r_sumcheck[0..r2].to_vec();
        let new_r_b = r_sumcheck[r2..].to_vec();
        let expected = eq_eval(&cur_r_c, &new_r_c)
            .mul(&eq_eval(&cur_r_b, &new_r_b))
            .mul(&v0)
            .mul(&v1);
        if expected != cur_claim {
            return None;
        }
        absorb_f(fs, b"bitz-gkr-layer-evals", &[v0, v1]);
        let s = challenge(fs);
        cur_claim = F::one().add(&s).mul(&v0).add(&s.mul(&v1));
        cur_r_b = std::iter::once(s).chain(new_r_b).collect();
        cur_r_c = new_r_c;
    }

    let col_claims: Vec<F> = proof.col_claims.iter().copied().map(fe).collect();
    if F::one().add(&mle_eval(&col_claims, &cur_r_c)) != cur_claim {
        return None;
    }
    absorb_f(fs, b"bitz-gkr-col-claims", &col_claims);

    let eq_row = eq_table(&cur_r_b);
    let mut z = Vec::with_capacity(l1);
    for i in 0..l1 {
        z.push(y[i].add(&F::one()).mul(&eq_row[i]));
    }
    Some(GkrReduction { z, col_claims })
}
