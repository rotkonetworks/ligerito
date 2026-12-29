//! Low-entropy batched GKR grand product in the multiplicative group `GF(2^128)*`.
//!
//! Proves for all `j in 0..l2`:
//!   `prod_{i=0..l1} ((g^{u1[i]} - 1) * bits[i, j] + 1) = g^{mu[j]}   in GF(2^128)`
//!
//! Implements BitZ Section 6 optimizations:
//! - **Gruen `eq`-factorization** (Section 6.1): writes each sumcheck round polynomial as
//!   `h_j(X) = eq(X; α) * t_j(X)`, sending only `[t_j(0), t_j(∞)]` (`32 B` per round vs `64 B`)
//!   and cutting non-bucketed inner-loop multiplications by ~3×.
//! - **Row-first (`b` before `c`) folding order**: keeps `eq_c` unallocated/unfolded across
//!   all `b` rounds so low-entropy lookup tables stay valid across multiple rounds.
//! - **16-bit pre-transposed vertical column nibbles `N[b_hi, c]`** (Section 6.3).
//! - **Multi-round Pippenger bucketing** on the largest layer `L_{r1}` (Section 6.2):
//!   Rounds 0, 1, and 2 (using Eq. 62's 4-way `(ε, ε')` split on Round 2) perform **zero**
//!   `GF(2^128)` multiplications in the `O(l1 * l2)` inner loop!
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

/// Gruen eq-factorized step in `GF(2^128)`: given `cur_claim = (1 + α) * t(0) + α * t(1)`,
/// prover's `[t(0), t(∞)]`, and challenge `r`, return the updated claim `h(r) = eq(r; α) * t(r)`.
#[inline]
fn eval_gruen_round(cur_claim: F, alpha: F, t0: F, t_inf: F, r: F) -> Option<F> {
    if alpha == F::zero() {
        return None;
    }
    let one = F::one();
    let t1 = cur_claim.add(&one.add(&alpha).mul(&t0)).mul(&alpha.inv());
    let t_lin = t0.add(&t1).add(&t_inf);
    let t_r = t0.add(&t_lin.mul(&r)).add(&t_inf.mul(&r.mul(&r)));
    let eq_r = one.add(&alpha).add(&r);
    Some(eq_r.mul(&t_r))
}

/// Proof for one layer `k -> k+1` of the batched GKR grand product.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GkrLayerProof {
    /// Gruen eq-factorized quadratic round claims `[t_j(0), t_j(∞)]` (`32 B` per round).
    pub rounds: Vec<[u128; 2]>,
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

/// Fold LSB `c` variable of a flat array of length `l2`.
#[inline]
fn fold_half_c_lsb(arr: &[F], r: F) -> Vec<F> {
    let half = arr.len() / 2;
    let one_m = F::one().add(&r);
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        out.push(arr[2 * i].mul(&one_m).add(&arr[2 * i + 1].mul(&r)));
    }
    out
}

/// Fold LSB `b` row variable of a row-major `rows × cols` matrix into `(rows / 2) × cols`.
#[inline]
fn fold_b_rows_lsb(mat: &[F], rows: usize, cols: usize, r: F) -> Vec<F> {
    let next_rows = rows / 2;
    let one_m = F::one().add(&r);
    let mut out = Vec::with_capacity(next_rows * cols);
    for b in 0..next_rows {
        let r0 = &mat[(2 * b) * cols..(2 * b + 1) * cols];
        let r1 = &mat[(2 * b + 1) * cols..(2 * b + 2) * cols];
        for c in 0..cols {
            out.push(r0[c].mul(&one_m).add(&r1[c].mul(&r)));
        }
    }
    out
}

/// BitZ Section 6.3: precompute 16-bit vertical column nibbles `N[b_hi * l2 + c]`
/// packing rows `[b_hi * 16 .. b_hi * 16 + 16]` for column `c`.
fn build_nibbles_16(bits: &[u8], l1: usize, l2: usize) -> Vec<u16> {
    let groups = l1 / 16;
    let mut nib = vec![0u16; groups * l2];
    for g in 0..groups {
        let out = &mut nib[g * l2..(g + 1) * l2];
        for w in 0..16 {
            let row = &bits[(g * 16 + w) * l2..(g * 16 + w + 1) * l2];
            let bit = 1u16 << w;
            for c in 0..l2 {
                if row[c] & 1 == 1 {
                    out[c] |= bit;
                }
            }
        }
    }
    nib
}

/// Extract 4 scattered bits `(bit 0, 2, 4, 6)` from an 8-bit lane for Eq. 62 split indexing.
#[inline(always)]
fn extract_even_nibble(byte: u8) -> usize {
    ((byte & 0x01) as usize)
        | (((byte & 0x04) >> 1) as usize)
        | (((byte & 0x10) >> 2) as usize)
        | (((byte & 0x40) >> 3) as usize)
}

/// Fold one level of a 2-entry -> 4-entry -> 16-entry low-entropy lookup table.
#[inline]
fn fold_entry_table(t_lo: &[F], t_hi: &[F], r: F) -> Vec<F> {
    let one_m = F::one().add(&r);
    let mut out = Vec::with_capacity(t_lo.len() * t_hi.len());
    for &b in t_hi {
        let rb = r.mul(&b);
        for &a in t_lo {
            out.push(one_m.mul(&a).add(&rb));
        }
    }
    out
}

/// Prove `prod_{i=0..l1} ((y[i] - 1) * bits[i, j] + 1) = g_mu[j]` for all `j in 0..l2`.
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
    debug_assert_eq!(&layers_data[0], g_mu);

    // Precompute 16-bit column nibble matrix once for BitZ Section 6.2/6.3 bucketing.
    let nib16 = if l1 >= 16 && r1 >= 4 {
        build_nibbles_16(bits, l1, l2)
    } else {
        Vec::new()
    };

    let mut cur_r_b: Vec<F> = Vec::new();
    let mut cur_r_c: Vec<F> = (0..r2).map(|_| challenge(fs)).collect();
    let mut cur_claim = mle_eval(g_mu, &cur_r_c);
    let mut layer_proofs = Vec::with_capacity(r1);

    for k in 0..r1 {
        let n_vars = k + r2; // b (0..k) FIRST, then c (k..k+r2)
        let mut cur_rows = 1usize << k;
        let next_layer = &layers_data[k + 1];

        let eq_c_init = eq_table(&cur_r_c);
        let eq_b_init = eq_table(&cur_r_b);

        let mut rounds = Vec::with_capacity(n_vars);
        let mut r_b_new = Vec::with_capacity(k);
        let mut r_c_new = Vec::with_capacity(r2);

        // **BitZ Section 6.2 + 6.3 Multi-Round Zero-Mul Bucketing** on largest layer (k == r1 - 1).
        let max_bucket_rounds = if k + 1 == r1 && !nib16.is_empty() && k >= 3 {
            3usize
        } else {
            0usize
        };

        // Track accumulated `eq(r_taken; alpha_taken)` scalar for Gruen eq-factorization.
        let mut eq_prefix = F::one();

        let (mut p0, mut p1, mut eq_b) = if max_bucket_rounds == 3 {
            let one = F::one();
            let mut r_taken = Vec::with_capacity(3);

            // --- Round 0 (b_0): 4-bucket H0 + 16-bucket H2 -> ZERO inner-loop muls! ---
            {
                let b_rest_rows = cur_rows / 2;
                let alpha = cur_r_b[0];
                let eq_b_rest = eq_table(&cur_r_b[1..]);
                let mut t0_acc = F::zero();
                let mut t_inf_acc = F::zero();
                let mut h0 = [F::zero(); 4];
                let mut h2 = [F::zero(); 16];
                for br in 0..b_rest_rows {
                    h0.fill(F::zero());
                    h2.fill(F::zero());
                    let nib_g = br / 4;
                    let nib_shift = (br % 4) * 4;
                    let nib_row = &nib16[nib_g * l2..(nib_g + 1) * l2];
                    for c in 0..l2 {
                        let n4 = ((nib_row[c] >> nib_shift) & 0xF) as usize;
                        let ec = eq_c_init[c];
                        h0[n4 & 3] = h0[n4 & 3].add(&ec);
                        h2[n4] = h2[n4].add(&ec);
                    }
                    let y00 = y[4 * br];
                    let y10 = y[4 * br + 1];
                    let y01 = y[4 * br + 2];
                    let y11 = y[4 * br + 3];
                    let p00 = [one, y00];
                    let p10 = [one, y10];
                    let p01 = [one, y01];
                    let p11 = [one, y11];
                    let eb = eq_b_rest[br];
                    let mut s0 = F::zero();
                    for b0 in 0..2 {
                        for b1 in 0..2 {
                            s0 = s0.add(&p00[b0].mul(&p10[b1]).mul(&h0[b0 | (b1 << 1)]));
                        }
                    }
                    let mut s2 = F::zero();
                    for b0 in 0..2 {
                        for b1 in 0..2 {
                            for b2 in 0..2 {
                                for b3 in 0..2 {
                                    let da = p00[b0].add(&p01[b2]);
                                    let db = p10[b1].add(&p11[b3]);
                                    s2 = s2.add(
                                        &da.mul(&db)
                                            .mul(&h2[b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)]),
                                    );
                                }
                            }
                        }
                    }
                    t0_acc = t0_acc.add(&eb.mul(&s0));
                    t_inf_acc = t_inf_acc.add(&eb.mul(&s2));
                }
                let t0_s = eq_prefix.mul(&t0_acc);
                let t_inf_s = eq_prefix.mul(&t_inf_acc);
                let raw = [val(t0_s), val(t_inf_s)];
                absorb_f(fs, b"bitz-gkr-round", &[t0_s, t_inf_s]);
                let rj = challenge(fs);
                cur_claim = eval_gruen_round(cur_claim, alpha, t0_s, t_inf_s, rj)
                    .expect("nonzero alpha");
                eq_prefix = eq_prefix.mul(&one.add(&alpha).add(&rj));
                rounds.push(raw);
                r_b_new.push(rj);
                r_taken.push(rj);
            }

            // Build T^{(2)} tables: per (b_pos in 0..l1/4, side in 0..2), 4 entries indexed by (bit0, bit1).
            let r0 = r_taken[0];
            let groups_r1 = cur_rows / 2;
            let mut t2_p0 = Vec::with_capacity(groups_r1);
            let mut t2_p1 = Vec::with_capacity(groups_r1);
            for g in 0..groups_r1 {
                t2_p0.push(fold_entry_table(&[one, y[4 * g]], &[one, y[4 * g + 2]], r0));
                t2_p1.push(fold_entry_table(
                    &[one, y[4 * g + 1]],
                    &[one, y[4 * g + 3]],
                    r0,
                ));
            }

            // --- Round 1 (b_1): 16-bucket H0 + 256-bucket H2 -> ZERO inner-loop muls! ---
            {
                let b_rest_rows = groups_r1 / 2;
                let alpha = cur_r_b[1];
                let eq_b_rest = eq_table(&cur_r_b[2..]);
                let mut t0_acc = F::zero();
                let mut t_inf_acc = F::zero();
                let mut h0 = [F::zero(); 16];
                let mut h2 = vec![F::zero(); 256];
                for br in 0..b_rest_rows {
                    h0.fill(F::zero());
                    h2.fill(F::zero());
                    let nib_g = br / 2;
                    let nib_shift = (br % 2) * 8;
                    let nib_row = &nib16[nib_g * l2..(nib_g + 1) * l2];
                    for c in 0..l2 {
                        let n8 = ((nib_row[c] >> nib_shift) & 0xFF) as usize;
                        let ec = eq_c_init[c];
                        h0[n8 & 0x0F] = h0[n8 & 0x0F].add(&ec);
                        h2[n8] = h2[n8].add(&ec);
                    }
                    let a0 = &t2_p0[2 * br];
                    let b0 = &t2_p1[2 * br];
                    let a1 = &t2_p0[2 * br + 1];
                    let b1 = &t2_p1[2 * br + 1];
                    let eb = eq_b_rest[br];
                    let mut s0 = F::zero();
                    for ia in 0..4 {
                        let ia_bit = (ia & 1) | ((ia & 2) << 1);
                        for ib in 0..4 {
                            let ib_bit = ((ib & 1) << 1) | ((ib & 2) << 2);
                            s0 = s0.add(&a0[ia].mul(&b0[ib]).mul(&h0[ia_bit | ib_bit]));
                        }
                    }
                    let mut s2 = F::zero();
                    for ia0 in 0..4 {
                        let ba0 = (ia0 & 1) | ((ia0 & 2) << 1);
                        for ib0 in 0..4 {
                            let bb0 = ((ib0 & 1) << 1) | ((ib0 & 2) << 2);
                            let low = ba0 | bb0;
                            for ia1 in 0..4 {
                                let da = a0[ia0].add(&a1[ia1]);
                                let ba1 = ((ia1 & 1) | ((ia1 & 2) << 1)) << 4;
                                for ib1 in 0..4 {
                                    let idx = low | ba1 | (((ib1 & 1) << 1) | ((ib1 & 2) << 2)) << 4;
                                    let hv = h2[idx];
                                    if hv != F::zero() {
                                        s2 = s2.add(&da.mul(&b0[ib0].add(&b1[ib1])).mul(&hv));
                                    }
                                }
                            }
                        }
                    }
                    t0_acc = t0_acc.add(&eb.mul(&s0));
                    t_inf_acc = t_inf_acc.add(&eb.mul(&s2));
                }
                let t0_s = eq_prefix.mul(&t0_acc);
                let t_inf_s = eq_prefix.mul(&t_inf_acc);
                let raw = [val(t0_s), val(t_inf_s)];
                absorb_f(fs, b"bitz-gkr-round", &[t0_s, t_inf_s]);
                let rj = challenge(fs);
                cur_claim = eval_gruen_round(cur_claim, alpha, t0_s, t_inf_s, rj)
                    .expect("nonzero alpha");
                eq_prefix = eq_prefix.mul(&one.add(&alpha).add(&rj));
                rounds.push(raw);
                r_b_new.push(rj);
                r_taken.push(rj);
            }

            // Build T^{(3)} tables: per (b_pos in 0..l1/8, side in 0..2), 16 entries indexed by 4 bits.
            let r1_ch = r_taken[1];
            let groups_r2 = groups_r1 / 2;
            let mut t3_p0 = Vec::with_capacity(groups_r2);
            let mut t3_p1 = Vec::with_capacity(groups_r2);
            for g in 0..groups_r2 {
                t3_p0.push(fold_entry_table(&t2_p0[2 * g], &t2_p0[2 * g + 1], r1_ch));
                t3_p1.push(fold_entry_table(&t2_p1[2 * g], &t2_p1[2 * g + 1], r1_ch));
            }

            // --- Round 2 (b_2): BitZ Eq. 62 4-way 256-bucket split -> ZERO inner-loop muls! ---
            {
                let b_rest_rows = groups_r2 / 2;
                let alpha = cur_r_b[2];
                let eq_b_rest = eq_table(&cur_r_b[3..]);
                let mut t0_acc = F::zero();
                let mut t_inf_acc = F::zero();
                let mut h00 = vec![F::zero(); 256];
                let mut h01 = vec![F::zero(); 256];
                let mut h10 = vec![F::zero(); 256];
                let mut h11 = vec![F::zero(); 256];
                for br in 0..b_rest_rows {
                    h00.fill(F::zero());
                    h01.fill(F::zero());
                    h10.fill(F::zero());
                    h11.fill(F::zero());
                    let nib_row = &nib16[br * l2..(br + 1) * l2];
                    for c in 0..l2 {
                        let w = nib_row[c];
                        let lo = w as u8;
                        let hi = (w >> 8) as u8;
                        let x00 = extract_even_nibble(lo);
                        let x10 = extract_even_nibble(lo >> 1);
                        let x01 = extract_even_nibble(hi);
                        let x11 = extract_even_nibble(hi >> 1);
                        let ec = eq_c_init[c];
                        h00[x00 | (x10 << 4)] = h00[x00 | (x10 << 4)].add(&ec);
                        h01[x00 | (x11 << 4)] = h01[x00 | (x11 << 4)].add(&ec);
                        h10[x01 | (x10 << 4)] = h10[x01 | (x10 << 4)].add(&ec);
                        h11[x01 | (x11 << 4)] = h11[x01 | (x11 << 4)].add(&ec);
                    }
                    let a0 = &t3_p0[2 * br];
                    let b0 = &t3_p1[2 * br];
                    let a1 = &t3_p0[2 * br + 1];
                    let b1 = &t3_p1[2 * br + 1];
                    let eb = eq_b_rest[br];
                    let mut s0 = F::zero();
                    let mut s2 = F::zero();
                    for ia in 0..16 {
                        let va0 = a0[ia];
                        let va1 = a1[ia];
                        for ib in 0..16 {
                            let idx = ia | (ib << 4);
                            let vb0 = b0[ib];
                            let vb1 = b1[ib];
                            let term0 = va0.mul(&vb0).mul(&h00[idx]);
                            s0 = s0.add(&term0);
                            s2 = s2
                                .add(&term0)
                                .add(&va0.mul(&vb1).mul(&h01[idx]))
                                .add(&va1.mul(&vb0).mul(&h10[idx]))
                                .add(&va1.mul(&vb1).mul(&h11[idx]));
                        }
                    }
                    t0_acc = t0_acc.add(&eb.mul(&s0));
                    t_inf_acc = t_inf_acc.add(&eb.mul(&s2));
                }
                let t0_s = eq_prefix.mul(&t0_acc);
                let t_inf_s = eq_prefix.mul(&t_inf_acc);
                let raw = [val(t0_s), val(t_inf_s)];
                absorb_f(fs, b"bitz-gkr-round", &[t0_s, t_inf_s]);
                let rj = challenge(fs);
                cur_claim = eval_gruen_round(cur_claim, alpha, t0_s, t_inf_s, rj)
                    .expect("nonzero alpha");
                eq_prefix = eq_prefix.mul(&one.add(&alpha).add(&rj));
                rounds.push(raw);
                r_b_new.push(rj);
                r_taken.push(rj);
            }

            // Materialize 8× smaller folded `(p0, p1)` directly from `T^{(3)}`!
            let r2_ch = r_taken[2];
            let rem_rows = groups_r2 / 2;
            let mut p0_mat = Vec::with_capacity(rem_rows * l2);
            let mut p1_mat = Vec::with_capacity(rem_rows * l2);
            let one_m = one.add(&r2_ch);
            for br in 0..rem_rows {
                let a0 = &t3_p0[2 * br];
                let a1 = &t3_p0[2 * br + 1];
                let nib_row = &nib16[br * l2..(br + 1) * l2];
                for c in 0..l2 {
                    let w = nib_row[c];
                    let x00 = extract_even_nibble(w as u8);
                    let x01 = extract_even_nibble((w >> 8) as u8);
                    p0_mat.push(one_m.mul(&a0[x00]).add(&r2_ch.mul(&a1[x01])));
                }
            }
            for br in 0..rem_rows {
                let b0 = &t3_p1[2 * br];
                let b1 = &t3_p1[2 * br + 1];
                let nib_row = &nib16[br * l2..(br + 1) * l2];
                for c in 0..l2 {
                    let w = nib_row[c];
                    let x10 = extract_even_nibble((w as u8) >> 1);
                    let x11 = extract_even_nibble(((w >> 8) as u8) >> 1);
                    p1_mat.push(one_m.mul(&b0[x10]).add(&r2_ch.mul(&b1[x11])));
                }
            }
            cur_rows = rem_rows;
            (p0_mat, p1_mat, eq_table(&cur_r_b[3..]))
        } else {
            let mut p0 = Vec::with_capacity(cur_rows * l2);
            let mut p1 = Vec::with_capacity(cur_rows * l2);
            for b in 0..cur_rows {
                p0.extend_from_slice(&next_layer[(2 * b) * l2..(2 * b + 1) * l2]);
                p1.extend_from_slice(&next_layer[(2 * b + 1) * l2..(2 * b + 2) * l2]);
            }
            (p0, p1, eq_b_init)
        };

        // Finish remaining `b` rounds using Gruen eq-factorized loop (4 muls/pair vs 12!).
        for b_round in max_bucket_rounds..k {
            let alpha = cur_r_b[b_round];
            let next_rows = cur_rows / 2;
            let eq_b_rest = eq_table(&cur_r_b[b_round + 1..]);
            let mut t0_acc = F::zero();
            let mut t_inf_acc = F::zero();
            for br in 0..next_rows {
                let a0_row = &p0[(2 * br) * l2..(2 * br + 1) * l2];
                let a1_row = &p0[(2 * br + 1) * l2..(2 * br + 2) * l2];
                let b0_row = &p1[(2 * br) * l2..(2 * br + 1) * l2];
                let b1_row = &p1[(2 * br + 1) * l2..(2 * br + 2) * l2];
                let mut s0 = F::zero();
                let mut s2 = F::zero();
                for c in 0..l2 {
                    let ec = eq_c_init[c];
                    let a0 = a0_row[c];
                    let b0 = b0_row[c];
                    s0 = s0.add(&ec.mul(&a0).mul(&b0));
                    s2 = s2.add(&ec.mul(&a0.add(&a1_row[c])).mul(&b0.add(&b1_row[c])));
                }
                let eb = eq_b_rest[br];
                t0_acc = t0_acc.add(&eb.mul(&s0));
                t_inf_acc = t_inf_acc.add(&eb.mul(&s2));
            }
            let t0_s = eq_prefix.mul(&t0_acc);
            let t_inf_s = eq_prefix.mul(&t_inf_acc);
            let raw = [val(t0_s), val(t_inf_s)];
            absorb_f(fs, b"bitz-gkr-round", &[t0_s, t_inf_s]);
            let rj = challenge(fs);
            cur_claim = eval_gruen_round(cur_claim, alpha, t0_s, t_inf_s, rj)
                .expect("nonzero alpha");
            eq_prefix = eq_prefix.mul(&F::one().add(&alpha).add(&rj));
            rounds.push(raw);
            r_b_new.push(rj);
            p0 = fold_b_rows_lsb(&p0, cur_rows, l2, rj);
            p1 = fold_b_rows_lsb(&p1, cur_rows, l2, rj);
            cur_rows = next_rows;
            let _ = &eq_b;
            eq_b = eq_b_rest;
        }

        // Now `cur_rows == 1`: fold `c` variables (0..r2) with Gruen eq-factorization!
        debug_assert_eq!(eq_prefix, eq_eval(&cur_r_b, &r_b_new));
        let mut eq_c_cur = eq_c_init;
        for c_round in 0..r2 {
            let alpha = cur_r_c[c_round];
            let eq_c_rest = eq_table(&cur_r_c[c_round + 1..]);
            let half = eq_c_rest.len();
            let mut t0_acc = F::zero();
            let mut t_inf_acc = F::zero();
            for i in 0..half {
                let ec = eq_c_rest[i];
                let a0 = p0[2 * i];
                let a1 = p0[2 * i + 1];
                let b0 = p1[2 * i];
                let b1 = p1[2 * i + 1];
                t0_acc = t0_acc.add(&ec.mul(&a0).mul(&b0));
                t_inf_acc = t_inf_acc.add(&ec.mul(&a0.add(&a1)).mul(&b0.add(&b1)));
            }
            let t0_scaled = eq_prefix.mul(&t0_acc);
            let t_inf_scaled = eq_prefix.mul(&t_inf_acc);
            let raw = [val(t0_scaled), val(t_inf_scaled)];
            absorb_f(fs, b"bitz-gkr-round", &[t0_scaled, t_inf_scaled]);
            let rj = challenge(fs);
            cur_claim = eval_gruen_round(cur_claim, alpha, t0_scaled, t_inf_scaled, rj)
                .expect("nonzero alpha");
            eq_prefix = eq_prefix.mul(&F::one().add(&alpha).add(&rj));
            rounds.push(raw);
            r_c_new.push(rj);
            p0 = fold_half_c_lsb(&p0, rj);
            p1 = fold_half_c_lsb(&p1, rj);
            eq_c_cur = eq_c_rest;
        }
        let _ = eq_c_cur;

        let v0 = p0[0];
        let v1 = p1[0];
        debug_assert_eq!(
            eq_eval(&cur_r_c, &r_c_new)
                .mul(&eq_eval(&cur_r_b, &r_b_new))
                .mul(&v0)
                .mul(&v1),
            cur_claim
        );

        absorb_f(fs, b"bitz-gkr-layer-evals", &[v0, v1]);
        let s = challenge(fs);
        cur_claim = F::one().add(&s).mul(&v0).add(&s.mul(&v1));
        cur_r_b = std::iter::once(s).chain(r_b_new).collect();
        cur_r_c = r_c_new;

        layer_proofs.push(GkrLayerProof {
            rounds,
            v0: val(v0),
            v1: val(v1),
        });
    }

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
        let n_vars = k + r2;
        if lp.rounds.len() != n_vars {
            return None;
        }
        let mut r_b_new = Vec::with_capacity(k);
        let mut r_c_new = Vec::with_capacity(r2);
        for (j, g_raw) in lp.rounds.iter().enumerate() {
            let t0 = fe(g_raw[0]);
            let t_inf = fe(g_raw[1]);
            let alpha = if j < k { cur_r_b[j] } else { cur_r_c[j - k] };
            absorb_f(fs, b"bitz-gkr-round", &[t0, t_inf]);
            let rj = challenge(fs);
            cur_claim = eval_gruen_round(cur_claim, alpha, t0, t_inf, rj)?;
            if j < k {
                r_b_new.push(rj);
            } else {
                r_c_new.push(rj);
            }
        }
        let v0 = fe(lp.v0);
        let v1 = fe(lp.v1);
        let expected = eq_eval(&cur_r_c, &r_c_new)
            .mul(&eq_eval(&cur_r_b, &r_b_new))
            .mul(&v0)
            .mul(&v1);
        if expected != cur_claim {
            return None;
        }
        absorb_f(fs, b"bitz-gkr-layer-evals", &[v0, v1]);
        let s = challenge(fs);
        cur_claim = F::one().add(&s).mul(&v0).add(&s.mul(&v1));
        cur_r_b = std::iter::once(s).chain(r_b_new).collect();
        cur_r_c = r_c_new;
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
