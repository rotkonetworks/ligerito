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
//! - **Multi-round Pippenger bucketing** on the top three layers `L_{r1}`, `L_{r1-1}`, and `L_{r1-2}`
//!   (Section 6.2):
//!   - Layer `r1 - 1`: 3 bucketed rounds (4/16 -> 16/256 -> Eq. 62 4-way 256-bucket split)
//!   - Layer `r1 - 2`: 2 bucketed rounds (16/256 -> Eq. 62 4-way 256-bucket split)
//!   - Layer `r1 - 3`: 1 bucketed round (Eq. 62 4-way 256-bucket split)
//!   All bucketed rounds perform **zero** `GF(2^128)` multiplications in the `O(l1 * l2)` inner loop!
//! - Reduces cleanly to column inner-product claims `c_j = <z, bits_{*, j}>` in `GF(2^128)`
//!   passed directly into [`crate::ring_switch::ring_switch_claim`].

use std::sync::OnceLock;

use ligerito::{FiatShamir, Transcript};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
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

/// Fast byte-windowed `g^exp` in `GF(2^128)*` using a precomputed `16 x 256` table.
pub fn pow_g(exp: u128) -> F {
    static TBL: OnceLock<[[F; 256]; 16]> = OnceLock::new();
    let tbl = TBL.get_or_init(|| {
        let mut base = generator();
        let mut t = [[F::one(); 256]; 16];
        for i in 0..16 {
            let mut cur = F::one();
            for v in 1..256 {
                cur = cur.mul(&base);
                t[i][v] = cur;
            }
            // Advance base by 2^8 = 256 via 8 squarings.
            for _ in 0..8 {
                base = base.mul(&base);
            }
        }
        t
    });
    let mut e = exp;
    let mut i = 0usize;
    let mut acc = F::one();
    while e != 0 {
        let b = (e & 0xff) as usize;
        if b != 0 {
            acc = acc.mul(&tbl[i][b]);
        }
        e >>= 8;
        i += 1;
    }
    acc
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
    let mut out = Vec::with_capacity(1usize << r.len());
    let mut scratch = Vec::new();
    eq_table_into(r, &mut out, &mut scratch);
    out
}

/// Fill `out` with the equality MLE table `eq(i; r)` (LSB-first), reusing `out` and `scratch`
/// to avoid per-round heap allocations.
#[inline]
fn eq_table_into(r: &[F], out: &mut Vec<F>, scratch: &mut Vec<F>) {
    out.clear();
    out.push(F::one());
    for &rj in r {
        let one_minus_r = F::one().add(&rj);
        let half = out.len();
        scratch.resize(half * 2, F::zero());
        for (i, &v) in out.iter().enumerate() {
            scratch[i] = v.mul(&one_minus_r);
            scratch[half + i] = v.mul(&rj);
        }
        std::mem::swap(out, scratch);
    }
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
pub(crate) fn eval_gruen_round(cur_claim: F, alpha: F, t0: F, t_inf: F, r: F) -> Option<F> {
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

/// Column tile width in `BinaryElem128` elements (256 × 16 B = 4 KiB per row) so inner
/// folding and sumcheck loops stay resident in L1d cache across working slices.
const COL_TILE: usize = 256;

/// Fold LSB `c` variable of a flat array of length `l2`.
#[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
#[inline]
pub(crate) fn fold_half_c_lsb(arr: &[F], r: F) -> Vec<F> {
    let half = arr.len() / 2;
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        let a = arr[2 * i];
        let b = arr[2 * i + 1];
        out.push(a.add(&a.add(&b).mul(&r)));
    }
    out
}

/// Fold LSB `c` variable of `arr` strictly in place (since `i < 2 * i` for `i >= 1`),
/// reusing the existing allocation across `c` rounds.
#[inline]
fn fold_half_c_lsb_in_place(arr: &mut Vec<F>, r: F) {
    let half = arr.len() / 2;
    for i in 0..half {
        let a = arr[2 * i];
        let b = arr[2 * i + 1];
        arr[i] = a.add(&a.add(&b).mul(&r));
    }
    arr.truncate(half);
}

/// Reduce an unreduced 256-bit carryless polynomial product `(lo, hi)` modulo the
/// `GF(2^128)` irreducible `x^128 + x^7 + x^2 + x + 1`.
#[inline(always)]
fn reduce_gf128_u256(lo: u128, hi: u128) -> F {
    let t = hi ^ (hi >> 127) ^ (hi >> 126) ^ (hi >> 121);
    let res = lo ^ t ^ (t << 1) ^ (t << 2) ^ (t << 7);
    F::from_value(res)
}

/// Fold LSB `b` row variable of `mat` (`rows × cols`, `rows` even) into `(rows / 2) × cols`,
/// reusing `mat` (sequential strict in-place overwrite) or double-buffering with `scratch`
/// (parallel) to avoid per-round heap allocations and page faults.
/// If `out_rows > rows / 2`, trailing rows in `(rows / 2)..out_rows` are filled with `F::one()`.
#[inline]
fn fold_b_rows_lsb_in_place(
    mat: &mut Vec<F>,
    scratch: &mut Vec<F>,
    rows: usize,
    out_rows: usize,
    cols: usize,
    r: F,
) {
    let next_rows = rows / 2;
    debug_assert_eq!(rows % 2, 0);
    debug_assert!(out_rows >= next_rows);
    debug_assert!(mat.len() >= rows * cols);
    let out_len = out_rows * cols;
    #[cfg(feature = "parallel")]
    if next_rows * cols >= 2048 {
        scratch.resize(out_len, F::zero());
        let src = mat.as_slice();
        scratch[..next_rows * cols]
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(b, dst)| {
                let r0 = &src[(2 * b) * cols..(2 * b + 1) * cols];
                let r1 = &src[(2 * b + 1) * cols..(2 * b + 2) * cols];
                let mut c0 = 0;
                while c0 < cols {
                    let c1 = (c0 + COL_TILE).min(cols);
                    for c in c0..c1 {
                        let a = r0[c];
                        dst[c] = a.add(&a.add(&r1[c]).mul(&r));
                    }
                    c0 = c1;
                }
            });
        if out_rows > next_rows {
            scratch[next_rows * cols..out_len].fill(F::one());
        }
        std::mem::swap(mat, scratch);
        return;
    }
    let _ = scratch;
    if next_rows > 0 {
        let (dst, rest) = mat.split_at_mut(cols);
        let r1 = &rest[..cols];
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + COL_TILE).min(cols);
            for c in c0..c1 {
                let a = dst[c];
                dst[c] = a.add(&a.add(&r1[c]).mul(&r));
            }
            c0 = c1;
        }
    }
    for b in 1..next_rows {
        let (head, tail) = mat.split_at_mut((2 * b) * cols);
        let dst = &mut head[b * cols..(b + 1) * cols];
        let r0 = &tail[..cols];
        let r1 = &tail[cols..2 * cols];
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + COL_TILE).min(cols);
            for c in c0..c1 {
                let a = r0[c];
                dst[c] = a.add(&a.add(&r1[c]).mul(&r));
            }
            c0 = c1;
        }
    }
    if out_rows > next_rows {
        if mat.len() < out_len {
            mat.resize(out_len, F::one());
        } else {
            mat[next_rows * cols..out_len].fill(F::one());
            mat.truncate(out_len);
        }
    } else {
        mat.truncate(out_len);
    }
}

/// Fold LSB `b` row variable of a row-major `rows × cols` matrix into `(rows / 2) × cols`.
#[cfg_attr(not(any(feature = "webgpu", test)), allow(dead_code))]
#[inline]
pub(crate) fn fold_b_rows_lsb(mat: &[F], rows: usize, cols: usize, r: F) -> Vec<F> {
    let next_rows = rows / 2;
    let mut out = vec![F::zero(); next_rows * cols];
    #[cfg(feature = "parallel")]
    if next_rows * cols >= 2048 {
        out.par_chunks_mut(cols)
            .enumerate()
            .for_each(|(b, dst)| {
                let r0 = &mat[(2 * b) * cols..(2 * b + 1) * cols];
                let r1 = &mat[(2 * b + 1) * cols..(2 * b + 2) * cols];
                let mut c0 = 0;
                while c0 < cols {
                    let c1 = (c0 + COL_TILE).min(cols);
                    for c in c0..c1 {
                        let a = r0[c];
                        dst[c] = a.add(&a.add(&r1[c]).mul(&r));
                    }
                    c0 = c1;
                }
            });
        return out;
    }
    for (b, dst) in out.chunks_mut(cols).enumerate() {
        let r0 = &mat[(2 * b) * cols..(2 * b + 1) * cols];
        let r1 = &mat[(2 * b + 1) * cols..(2 * b + 2) * cols];
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + COL_TILE).min(cols);
            for c in c0..c1 {
                let a = r0[c];
                dst[c] = a.add(&a.add(&r1[c]).mul(&r));
            }
            c0 = c1;
        }
    }
    out
}

/// Like [`fold_b_rows_lsb`], but virtual row `i` of the input is `mat` row `i * stride + off`.
#[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
#[inline]
pub(crate) fn fold_b_rows_strided(
    mat: &[F],
    rows: usize,
    cols: usize,
    r: F,
    stride: usize,
    off: usize,
) -> Vec<F> {
    let mut out = Vec::new();
    fold_b_rows_strided_into(mat, rows, rows / 2, cols, r, stride, off, &mut out);
    out
}

/// Buffer-reusing variant of [`fold_b_rows_strided`] with L1 cache tiling.
/// If `out_rows > rows / 2`, trailing rows in `(rows / 2)..out_rows` are filled with `F::one()`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fold_b_rows_strided_into(
    mat: &[F],
    rows: usize,
    out_rows: usize,
    cols: usize,
    r: F,
    stride: usize,
    off: usize,
    out: &mut Vec<F>,
) {
    let next_rows = rows / 2;
    let out_len = out_rows * cols;
    out.resize(out_len, F::zero());
    let fill = |b: usize, dst: &mut [F]| {
        let i0 = ((2 * b) * stride + off) * cols;
        let i1 = ((2 * b + 1) * stride + off) * cols;
        let r0 = &mat[i0..i0 + cols];
        let r1 = &mat[i1..i1 + cols];
        let mut c0 = 0;
        while c0 < cols {
            let c1 = (c0 + COL_TILE).min(cols);
            for c in c0..c1 {
                let a = r0[c];
                dst[c] = a.add(&a.add(&r1[c]).mul(&r));
            }
            c0 = c1;
        }
    };
    #[cfg(feature = "parallel")]
    if next_rows * cols >= 2048 {
        out[..next_rows * cols]
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(b, dst)| fill(b, dst));
        if out_rows > next_rows {
            out[next_rows * cols..out_len].fill(F::one());
        }
        return;
    }
    for (b, dst) in out[..next_rows * cols].chunks_mut(cols).enumerate() {
        fill(b, dst);
    }
    if out_rows > next_rows {
        out[next_rows * cols..out_len].fill(F::one());
    }
}

/// BitZ Section 6.3: precompute 16-bit vertical column nibbles `N[b_hi * l2 + c]`
/// packing rows `[b_hi * 16 .. b_hi * 16 + 16]` for column `c`.
pub(crate) fn build_nibbles_16(bits: &[u8], l1: usize, l2: usize) -> Vec<u16> {
    let groups = l1 / 16;
    let mut nib = vec![0u16; groups * l2];
    let fill_group = |g: usize, out: &mut [u16]| {
        for w in 0..16 {
            let row = &bits[(g * 16 + w) * l2..(g * 16 + w + 1) * l2];
            let bit = 1u16 << w;
            for c in 0..l2 {
                if row[c] & 1 == 1 {
                    out[c] |= bit;
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    if groups >= 4 && l2 >= 64 {
        nib.par_chunks_mut(l2)
            .enumerate()
            .for_each(|(g, out)| fill_group(g, out));
        return nib;
    }
    for (g, out) in nib.chunks_mut(l2).enumerate() {
        fill_group(g, out);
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
#[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
#[inline]
pub(crate) fn fold_entry_table(t_lo: &[F], t_hi: &[F], r: F) -> Vec<F> {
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

/// Build a 16-entry product table over 4 consecutive `y` values (LSB-first indexing).
#[inline]
pub(crate) fn quad_entry_table(ys: &[F]) -> [F; 16] {
    let mut t = [F::one(); 16];
    for i in 0..4 {
        let step = 1usize << i;
        let yi = ys[i];
        for j in 0..step {
            t[step + j] = t[j].mul(&yi);
        }
    }
    t
}

/// Fold two 2-entry lookup tables into a 4-entry lookup table at challenge `r`.
#[inline]
fn fold_2_to_4(lo: [F; 2], hi: [F; 2], r: F) -> [F; 4] {
    let one_m = F::one().add(&r);
    let r_hi0 = r.mul(&hi[0]);
    let r_hi1 = r.mul(&hi[1]);
    let m_lo0 = one_m.mul(&lo[0]);
    let m_lo1 = one_m.mul(&lo[1]);
    [
        m_lo0.add(&r_hi0),
        m_lo1.add(&r_hi0),
        m_lo0.add(&r_hi1),
        m_lo1.add(&r_hi1),
    ]
}

/// Fold two 4-entry lookup tables into a 16-entry lookup table at challenge `r`.
#[inline]
pub(crate) fn fold_4_to_16(lo: &[F; 4], hi: &[F; 4], r: F) -> [F; 16] {
    let one_m = F::one().add(&r);
    let mut out = [F::zero(); 16];
    for j in 0..4 {
        let rb = r.mul(&hi[j]);
        for i in 0..4 {
            out[j * 4 + i] = one_m.mul(&lo[i]).add(&rb);
        }
    }
    out
}

/// Eq. 62 split for layer `r1 - 1` Round 2: interleaved even/odd bits in each byte.
#[inline(always)]
pub(crate) fn split_interleaved_16(w: u16) -> (usize, usize, usize, usize) {
    let lo = w as u8;
    let hi = (w >> 8) as u8;
    (
        extract_even_nibble(lo),
        extract_even_nibble(lo >> 1),
        extract_even_nibble(hi),
        extract_even_nibble(hi >> 1),
    )
}

/// Eq. 62 split for layer `r1 - 2` Round 1: `(bits 0,1,4,5)` and `(bits 2,3,6,7)` per byte.
#[inline(always)]
pub(crate) fn split_paired_16(w: u16) -> (usize, usize, usize, usize) {
    let lo = w as usize;
    let hi = (w >> 8) as usize;
    (
        (lo & 0x03) | ((lo >> 2) & 0x0C),
        ((lo >> 2) & 0x03) | ((lo >> 4) & 0x0C),
        (hi & 0x03) | ((hi >> 2) & 0x0C),
        ((hi >> 2) & 0x03) | ((hi >> 4) & 0x0C),
    )
}

/// Eq. 62 split for layer `r1 - 3` Round 0: contiguous 4-bit nibbles of `w`.
#[inline(always)]
pub(crate) fn split_quad_16(w: u16) -> (usize, usize, usize, usize) {
    let w = w as usize;
    (w & 0x0F, (w >> 4) & 0x0F, (w >> 8) & 0x0F, (w >> 12) & 0x0F)
}

/// BitZ Eq. 62 4-way 256-bucket sumcheck round evaluation over `nib16` with zero inner-loop muls.
fn eval_eq62_round<T, S>(
    nib16: &[u16],
    l2: usize,
    eq_c_init: &[F],
    eq_b_rest: &[F],
    t_p0: &[T],
    t_p1: &[T],
    active_b_rest: usize,
    split: S,
) -> (F, F)
where
    T: AsRef<[F]> + Sync,
    S: Fn(u16) -> (usize, usize, usize, usize) + Sync + Copy,
{
    let tail_t0 = eq_b_rest[active_b_rest..]
        .iter()
        .fold(F::zero(), |a, b| a.add(b));
    if active_b_rest == 0 {
        return (tail_t0, F::zero());
    }
    let one = F::one();
    let eval_br = |mut state: (F, F, Vec<F>), br: usize| {
        state.2.fill(F::zero());
        let (b00, rest) = state.2.split_at_mut(256);
        let (b01, rest) = rest.split_at_mut(256);
        let (b10, b11) = rest.split_at_mut(256);
        let nib_row = &nib16[br * l2..(br + 1) * l2];
        for c in 0..l2 {
            let w = nib_row[c];
            if w == 0 {
                continue;
            }
            let (x00, x10, x01, x11) = split(w);
            let ec = eq_c_init[c];
            let i00 = x00 | (x10 << 4);
            if i00 != 0 {
                b00[i00] = b00[i00].add(&ec);
            }
            let i01 = x00 | (x11 << 4);
            if i01 != 0 {
                b01[i01] = b01[i01].add(&ec);
            }
            let i10 = x01 | (x10 << 4);
            if i10 != 0 {
                b10[i10] = b10[i10].add(&ec);
            }
            let i11 = x01 | (x11 << 4);
            if i11 != 0 {
                b11[i11] = b11[i11].add(&ec);
            }
        }
        let mut s00 = F::zero();
        let mut s01 = F::zero();
        let mut s10 = F::zero();
        let mut s11 = F::zero();
        for i in 1..256 {
            s00 = s00.add(&b00[i]);
            s01 = s01.add(&b01[i]);
            s10 = s10.add(&b10[i]);
            s11 = s11.add(&b11[i]);
        }
        b00[0] = one.add(&s00);
        b01[0] = one.add(&s01);
        b10[0] = one.add(&s10);
        b11[0] = one.add(&s11);
        let a0 = t_p0[2 * br].as_ref();
        let b0 = t_p1[2 * br].as_ref();
        let a1 = t_p0[2 * br + 1].as_ref();
        let b1 = t_p1[2 * br + 1].as_ref();
        let eb = eq_b_rest[br];
        let mut s0 = F::zero();
        let mut s2 = F::zero();
        for ia in 0..16 {
            let mut p00 = F::zero();
            let mut p01 = F::zero();
            let mut p10 = F::zero();
            let mut p11 = F::zero();
            for ib in 0..16 {
                let idx = ia | (ib << 4);
                let vb0 = b0[ib];
                let vb1 = b1[ib];
                p00 = p00.add(&vb0.mul(&b00[idx]));
                p01 = p01.add(&vb1.mul(&b01[idx]));
                p10 = p10.add(&vb0.mul(&b10[idx]));
                p11 = p11.add(&vb1.mul(&b11[idx]));
            }
            let va0 = a0[ia];
            let va1 = a1[ia];
            s0 = s0.add(&va0.mul(&p00));
            s2 = s2
                .add(&va0.mul(&p00.add(&p01)))
                .add(&va1.mul(&p10.add(&p11)));
        }
        state.0 = state.0.add(&eb.mul(&s0));
        state.1 = state.1.add(&eb.mul(&s2));
        state
    };
    let init = || (F::zero(), F::zero(), vec![F::zero(); 1024]);
    #[cfg(feature = "parallel")]
    if active_b_rest >= 4 {
        let (a, b, _) = (0..active_b_rest)
            .into_par_iter()
            .fold(init, eval_br)
            .reduce(
                || (F::zero(), F::zero(), Vec::new()),
                |x, y| (x.0.add(&y.0), x.1.add(&y.1), Vec::new()),
            );
        return (a.add(&tail_t0), b);
    }
    let (a, b, _) = (0..active_b_rest).fold(init(), eval_br);
    (a.add(&tail_t0), b)
}

/// Build only the layers needed when BitZ Section 6.2/6.3 bucketing is active (`r1 >= 4`).
///
/// Layers `r1`, `r1 - 1`, and `r1 - 2` are never read because the top three GKR layers
/// materialize straight from `(nib16, y)`. `layers_data[r1 - 3]` is built directly from
/// `nib16` using a 256-entry L1-resident LUT per active 8-row group (zero muls per column
/// when `l2 >= 256`) and skips all-one padding rows entirely.
pub(crate) fn build_bucketed_layers(
    nib16: &[u16],
    y: &[F],
    r1: usize,
    l2: usize,
) -> Vec<Vec<F>> {
    debug_assert!(r1 >= 4);
    let mut layers_data: Vec<Vec<F>> = vec![Vec::new(); r1 + 1];
    let start_k = r1 - 3;
    let rows = 1usize << start_k;
    let one = F::one();

    let active_y = y.iter().rposition(|&yi| yi != one).map_or(0, |i| i + 1);
    let mut active_rows = active_y.div_ceil(8);
    let mut cur_all_one: Vec<bool> = (0..active_rows)
        .map(|b| y[8 * b..8 * b + 8].iter().all(|&v| v == one))
        .collect();
    let mut cur = vec![F::zero(); rows * l2];
    let fill_start = |b: usize, dst: &mut [F]| {
        if b >= active_rows || cur_all_one[b] {
            dst.fill(one);
            return;
        }
        let ys = &y[8 * b..8 * b + 8];
        let lo_all_one = ys[0..4].iter().all(|&v| v == one);
        let hi_all_one = ys[4..8].iter().all(|&v| v == one);
        let nib_g = b / 2;
        let nib_shift = (b % 2) * 8;
        let nib_row = &nib16[nib_g * l2..(nib_g + 1) * l2];
        if hi_all_one {
            let lo = quad_entry_table(&ys[0..4]);
            for c in 0..l2 {
                dst[c] = lo[((nib_row[c] >> nib_shift) & 0x0F) as usize];
            }
            return;
        }
        if lo_all_one {
            let hi = quad_entry_table(&ys[4..8]);
            for c in 0..l2 {
                dst[c] = hi[(((nib_row[c] >> nib_shift) >> 4) & 0x0F) as usize];
            }
            return;
        }
        let lo = quad_entry_table(&ys[0..4]);
        let hi = quad_entry_table(&ys[4..8]);
        if l2 >= 256 {
            let mut oct = [F::zero(); 256];
            for h in 0..16 {
                let vh = hi[h];
                let base = h << 4;
                for l in 0..16 {
                    oct[base | l] = lo[l].mul(&vh);
                }
            }
            for c in 0..l2 {
                dst[c] = oct[((nib_row[c] >> nib_shift) & 0xFF) as usize];
            }
        } else {
            for c in 0..l2 {
                let byte = ((nib_row[c] >> nib_shift) & 0xFF) as usize;
                dst[c] = lo[byte & 0x0F].mul(&hi[byte >> 4]);
            }
        }
    };
    #[cfg(feature = "parallel")]
    if rows * l2 >= 4096 {
        cur.par_chunks_mut(l2)
            .enumerate()
            .for_each(|(b, dst)| fill_start(b, dst));
    } else {
        for (b, dst) in cur.chunks_mut(l2).enumerate() {
            fill_start(b, dst);
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (b, dst) in cur.chunks_mut(l2).enumerate() {
        fill_start(b, dst);
    }
    layers_data[start_k] = cur;

    for k in (0..start_k).rev() {
        let prev = &layers_data[k + 1];
        let rows = 1usize << k;
        let prev_active_rows = active_rows;
        let next_active_rows = prev_active_rows.div_ceil(2);
        let prev_all_one = cur_all_one;
        let is_prev_all_one = |idx: usize| idx >= prev_active_rows || prev_all_one[idx];
        let next_all_one: Vec<bool> = (0..next_active_rows)
            .map(|b| is_prev_all_one(2 * b) && is_prev_all_one(2 * b + 1))
            .collect();
        let mut cur = vec![F::zero(); rows * l2];
        let fill_row = |b: usize, dst: &mut [F]| {
            if b >= next_active_rows {
                dst.fill(one);
                return;
            }
            let a0 = is_prev_all_one(2 * b);
            let a1 = is_prev_all_one(2 * b + 1);
            if a0 && a1 {
                dst.fill(one);
            } else if a0 {
                let r1_s = &prev[(2 * b + 1) * l2..(2 * b + 2) * l2];
                dst.copy_from_slice(r1_s);
            } else if a1 {
                let r0 = &prev[(2 * b) * l2..(2 * b + 1) * l2];
                dst.copy_from_slice(r0);
            } else {
                let r0 = &prev[(2 * b) * l2..(2 * b + 1) * l2];
                let r1_s = &prev[(2 * b + 1) * l2..(2 * b + 2) * l2];
                let mut c0 = 0;
                while c0 < l2 {
                    let c1 = (c0 + COL_TILE).min(l2);
                    for c in c0..c1 {
                        dst[c] = r0[c].mul(&r1_s[c]);
                    }
                    c0 = c1;
                }
            }
        };
        #[cfg(feature = "parallel")]
        if rows * l2 >= 4096 {
            cur.par_chunks_mut(l2)
                .enumerate()
                .for_each(|(b, dst)| fill_row(b, dst));
        } else {
            for (b, dst) in cur.chunks_mut(l2).enumerate() {
                fill_row(b, dst);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (b, dst) in cur.chunks_mut(l2).enumerate() {
            fill_row(b, dst);
        }
        layers_data[k] = cur;
        cur_all_one = next_all_one;
        active_rows = next_active_rows;
    }

    layers_data
}

/// Materialize folded `(p0, p1)` matrices directly from 16-entry lookup tables and `nib16`.
#[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
pub(crate) fn materialize_from_t16<T, S>(
    nib16: &[u16],
    l2: usize,
    t_p0: &[T],
    t_p1: &[T],
    rem_rows: usize,
    r_fold: F,
    split: S,
) -> (Vec<F>, Vec<F>)
where
    T: AsRef<[F]> + Sync,
    S: Fn(u16) -> (usize, usize, usize, usize) + Sync + Copy,
{
    let mut p0_mat = Vec::new();
    let mut p1_mat = Vec::new();
    materialize_from_t16_into(
        nib16,
        l2,
        t_p0,
        t_p1,
        rem_rows,
        r_fold,
        split,
        &mut p0_mat,
        &mut p1_mat,
    );
    (p0_mat, p1_mat)
}

/// Buffer-reusing variant of [`materialize_from_t16`] writing into caller-owned `(p0_mat, p1_mat)`.
#[allow(clippy::too_many_arguments)]
fn materialize_from_t16_into<T, S>(
    nib16: &[u16],
    l2: usize,
    t_p0: &[T],
    t_p1: &[T],
    rem_rows: usize,
    r_fold: F,
    split: S,
    p0_mat: &mut Vec<F>,
    p1_mat: &mut Vec<F>,
) where
    T: AsRef<[F]> + Sync,
    S: Fn(u16) -> (usize, usize, usize, usize) + Sync + Copy,
{
    let one_m = F::one().add(&r_fold);
    let len = rem_rows * l2;
    p0_mat.resize(len, F::zero());
    p1_mat.resize(len, F::zero());
    let fill_row = |br: usize, dst0: &mut [F], dst1: &mut [F]| {
        let a0 = t_p0[2 * br].as_ref();
        let a1 = t_p0[2 * br + 1].as_ref();
        let b0 = t_p1[2 * br].as_ref();
        let b1 = t_p1[2 * br + 1].as_ref();
        debug_assert_eq!(a0.len(), 16);
        debug_assert_eq!(a1.len(), 16);
        debug_assert_eq!(b0.len(), 16);
        debug_assert_eq!(b1.len(), 16);
        let mut a0_s = [F::zero(); 16];
        let mut a1_s = [F::zero(); 16];
        let mut b0_s = [F::zero(); 16];
        let mut b1_s = [F::zero(); 16];
        for i in 0..16 {
            a0_s[i] = one_m.mul(&a0[i]);
            a1_s[i] = r_fold.mul(&a1[i]);
            b0_s[i] = one_m.mul(&b0[i]);
            b1_s[i] = r_fold.mul(&b1[i]);
        }
        let nib_row = &nib16[br * l2..(br + 1) * l2];
        let mut c0 = 0;
        while c0 < l2 {
            let c1 = (c0 + COL_TILE).min(l2);
            for c in c0..c1 {
                let (x00, x10, x01, x11) = split(nib_row[c]);
                dst0[c] = a0_s[x00].add(&a1_s[x01]);
                dst1[c] = b0_s[x10].add(&b1_s[x11]);
            }
            c0 = c1;
        }
    };
    #[cfg(feature = "parallel")]
    if len >= 2048 {
        p0_mat
            .par_chunks_mut(l2)
            .zip(p1_mat.par_chunks_mut(l2))
            .enumerate()
            .for_each(|(br, (dst0, dst1))| fill_row(br, dst0, dst1));
        return;
    }
    for (br, (dst0, dst1)) in p0_mat
        .chunks_mut(l2)
        .zip(p1_mat.chunks_mut(l2))
        .enumerate()
    {
        fill_row(br, dst0, dst1);
    }
}

/// Emit one Gruen eq-factorized sumcheck round into the transcript and update claim state.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_gruen_round(
    fs: &mut FiatShamir,
    alpha: F,
    t0_acc: F,
    t_inf_acc: F,
    cur_claim: &mut F,
    eq_prefix: &mut F,
    rounds: &mut Vec<[u128; 2]>,
    r_b_new: &mut Vec<F>,
) -> F {
    let t0_s = eq_prefix.mul(&t0_acc);
    let t_inf_s = eq_prefix.mul(&t_inf_acc);
    let raw = [val(t0_s), val(t_inf_s)];
    absorb_f(fs, b"bitz-gkr-round", &[t0_s, t_inf_s]);
    let rj = challenge(fs);
    *cur_claim = eval_gruen_round(*cur_claim, alpha, t0_s, t_inf_s, rj).expect("nonzero alpha");
    *eq_prefix = eq_prefix.mul(&F::one().add(&alpha).add(&rj));
    rounds.push(raw);
    r_b_new.push(rj);
    rj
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
    prove_batched_grand_product_with_nibbles(bits, y, g_mu, r1, r2, None, fs)
}

/// Same as [`prove_batched_grand_product`], optionally reusing precomputed 16-bit column nibbles.
pub(crate) fn prove_batched_grand_product_with_nibbles(
    bits: &[u8],
    y: &[F],
    g_mu: &[F],
    r1: usize,
    r2: usize,
    nib16_opt: Option<&[u16]>,
    fs: &mut FiatShamir,
) -> (GkrGrandProductProof, GkrReduction) {
    prove_batched_grand_product_inner(bits, y, g_mu, r1, r2, nib16_opt, true, fs)
}

fn prove_batched_grand_product_inner(
    bits: &[u8],
    y: &[F],
    g_mu: &[F],
    r1: usize,
    r2: usize,
    nib16_opt: Option<&[u16]>,
    enable_bucketing: bool,
    fs: &mut FiatShamir,
) -> (GkrGrandProductProof, GkrReduction) {
    let l1 = 1usize << r1;
    let l2 = 1usize << r2;
    assert_eq!(bits.len(), l1 * l2);
    assert_eq!(y.len(), l1);
    assert_eq!(g_mu.len(), l2);

    let use_bucketing = enable_bucketing && l1 >= 16 && r1 >= 4;

    // Precompute or reuse 16-bit column nibble matrix once for BitZ Section 6.2/6.3 bucketing
    // before building layers so layers r1, r1 - 1, and r1 - 2 can be skipped completely.
    let owned_nib;
    let nib16: &[u16] = if use_bucketing {
        if let Some(n) = nib16_opt {
            n
        } else {
            owned_nib = build_nibbles_16(bits, l1, l2);
            &owned_nib
        }
    } else {
        &[]
    };

    let p_layers = crate::pcs::prof::start("gkr: build layers");
    let layers_data: Vec<Vec<F>> = if use_bucketing {
        build_bucketed_layers(nib16, y, r1, l2)
    } else {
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
        layers_data
    };
    debug_assert_eq!(&layers_data[0], g_mu);
    drop(p_layers);

    let active_y = y.iter().rposition(|&yi| yi != F::one()).map_or(0, |i| i + 1);

    let mut cur_r_b: Vec<F> = Vec::new();
    let mut cur_r_c: Vec<F> = (0..r2).map(|_| challenge(fs)).collect();
    let mut cur_claim = mle_eval(g_mu, &cur_r_c);
    let mut layer_proofs = Vec::with_capacity(r1);

    // Reusable per-layer / per-round buffers to eliminate heap churn across GKR layers.
    let mut p0: Vec<F> = Vec::new();
    let mut p1: Vec<F> = Vec::new();
    let mut scratch0: Vec<F> = Vec::new();
    let mut scratch1: Vec<F> = Vec::new();
    let mut eq_c_init: Vec<F> = Vec::new();
    let mut eq_b_rest: Vec<F> = Vec::new();
    let mut eq_c_rest: Vec<F> = Vec::new();
    let mut eq_scratch: Vec<F> = Vec::new();
    let mut r_b_new: Vec<F> = Vec::with_capacity(r1);
    let mut r_c_new: Vec<F> = Vec::with_capacity(r2);

    const KN: [&str; 24] = ["gkr: sumcheck layer 0","gkr: sumcheck layer 1","gkr: sumcheck layer 2","gkr: sumcheck layer 3","gkr: sumcheck layer 4","gkr: sumcheck layer 5","gkr: sumcheck layer 6","gkr: sumcheck layer 7","gkr: sumcheck layer 8","gkr: sumcheck layer 9","gkr: sumcheck layer 10","gkr: sumcheck layer 11","gkr: sumcheck layer 12","gkr: sumcheck layer 13","gkr: sumcheck layer 14","gkr: sumcheck layer 15","gkr: sumcheck layer 16","gkr: sumcheck layer 17","gkr: sumcheck layer 18","gkr: sumcheck layer 19","gkr: sumcheck layer 20","gkr: sumcheck layer 21","gkr: sumcheck layer 22","gkr: sumcheck layer 23"];
    for k in 0..r1 {
        let _p_layer = crate::pcs::prof::start(KN[k.min(23)]);
        let n_vars = k + r2; // b (0..k) FIRST, then c (k..k+r2)
        let mut cur_rows = 1usize << k;
        let mut active_cur = active_y.div_ceil(1usize << (r1 - k));
        let next_layer = &layers_data[k + 1];

        eq_table_into(&cur_r_c, &mut eq_c_init, &mut eq_scratch);

        let mut rounds = Vec::with_capacity(n_vars);
        r_b_new.clear();
        r_c_new.clear();

        // **BitZ Section 6.2 + 6.3 Multi-Round Zero-Mul Bucketing** on top three layers:
        // `r1 - 1` (3 rounds), `r1 - 2` (2 rounds), and `r1 - 3` (1 round).
        let max_bucket_rounds = if !nib16.is_empty() && r1 >= 4 {
            if k + 1 == r1 && k >= 3 {
                3usize
            } else if k + 2 == r1 && k >= 2 {
                2usize
            } else if k + 3 == r1 && k >= 1 {
                1usize
            } else {
                0usize
            }
        } else {
            0usize
        };

        // Track accumulated `eq(r_taken; alpha_taken)` scalar for Gruen eq-factorization.
        let mut eq_prefix = F::one();

        if max_bucket_rounds == 3 {
            let one = F::one();
            let mut r_taken = Vec::with_capacity(3);

            // --- Round 0 (b_0): 16-bucket H2 (zero-bucket eliminated) -> derive 4-bucket H0 -> ZERO inner-loop muls! ---
            {
                let active_b_rest = active_cur.div_ceil(2);
                let alpha = cur_r_b[0];
                eq_table_into(&cur_r_b[1..], &mut eq_b_rest, &mut eq_scratch);
                let tail_t0 = eq_b_rest[active_b_rest..]
                    .iter()
                    .fold(F::zero(), |a, b| a.add(b));
                let (t0_acc, t_inf_acc) = if active_b_rest == 0 {
                    (tail_t0, F::zero())
                } else {
                    let eval_r0 = |(mut t0_acc, mut t_inf_acc, ref mut h2): (F, F, [F; 16]), br: usize| {
                        h2.fill(F::zero());
                        let nib_g = br / 4;
                        let nib_shift = (br % 4) * 4;
                        let nib_row = &nib16[nib_g * l2..(nib_g + 1) * l2];
                        for c in 0..l2 {
                            let n4 = ((nib_row[c] >> nib_shift) & 0xF) as usize;
                            if n4 != 0 {
                                h2[n4] = h2[n4].add(&eq_c_init[c]);
                            }
                        }
                        let mut sum_nz = F::zero();
                        for i in 1..16 {
                            sum_nz = sum_nz.add(&h2[i]);
                        }
                        h2[0] = one.add(&sum_nz);
                        let mut h0 = [F::zero(); 4];
                        for low in 0..4 {
                            h0[low] = h2[low]
                                .add(&h2[low | 4])
                                .add(&h2[low | 8])
                                .add(&h2[low | 12]);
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
                        (t0_acc, t_inf_acc, *h2)
                    };
                    #[cfg(feature = "parallel")]
                    let (t0_active, t_inf_active) = if active_b_rest >= 8 {
                        let (a, b, _) = (0..active_b_rest)
                            .into_par_iter()
                            .fold(
                                || (F::zero(), F::zero(), [F::zero(); 16]),
                                eval_r0,
                            )
                            .reduce(
                                || (F::zero(), F::zero(), [F::zero(); 16]),
                                |x, y| (x.0.add(&y.0), x.1.add(&y.1), [F::zero(); 16]),
                            );
                        (a, b)
                    } else {
                        let (a, b, _) = (0..active_b_rest).fold(
                            (F::zero(), F::zero(), [F::zero(); 16]),
                            eval_r0,
                        );
                        (a, b)
                    };
                    #[cfg(not(feature = "parallel"))]
                    let (t0_active, t_inf_active) = {
                        let (a, b, _) = (0..active_b_rest).fold(
                            (F::zero(), F::zero(), [F::zero(); 16]),
                            eval_r0,
                        );
                        (a, b)
                    };
                    (t0_active.add(&tail_t0), t_inf_active)
                };
                active_cur = active_b_rest;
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
            let mut t2_p0: Vec<[F; 4]> = Vec::with_capacity(groups_r1);
            let mut t2_p1: Vec<[F; 4]> = Vec::with_capacity(groups_r1);
            for g in 0..groups_r1 {
                if 4 * g >= active_y {
                    t2_p0.push([one; 4]);
                    t2_p1.push([one; 4]);
                } else {
                    t2_p0.push(fold_2_to_4([one, y[4 * g]], [one, y[4 * g + 2]], r0));
                    t2_p1.push(fold_2_to_4([one, y[4 * g + 1]], [one, y[4 * g + 3]], r0));
                }
            }

            // --- Round 1 (b_1): 256-bucket H2 (zero-bucket eliminated) -> derive 16-bucket H0 -> ZERO inner-loop muls! ---
            {
                let active_b_rest = active_cur.div_ceil(2);
                let alpha = cur_r_b[1];
                eq_table_into(&cur_r_b[2..], &mut eq_b_rest, &mut eq_scratch);
                let tail_t0 = eq_b_rest[active_b_rest..]
                    .iter()
                    .fold(F::zero(), |a, b| a.add(b));
                let (t0_acc, t_inf_acc) = if active_b_rest == 0 {
                    (tail_t0, F::zero())
                } else {
                    let eval_r1 = |mut state: (F, F, Vec<F>), br: usize| {
                        state.2.fill(F::zero());
                        let nib_g = br / 2;
                        let nib_shift = (br % 2) * 8;
                        let nib_row = &nib16[nib_g * l2..(nib_g + 1) * l2];
                        for c in 0..l2 {
                            let n8 = ((nib_row[c] >> nib_shift) & 0xFF) as usize;
                            if n8 != 0 {
                                state.2[n8] = state.2[n8].add(&eq_c_init[c]);
                            }
                        }
                        let mut sum_nz = F::zero();
                        for i in 1..256 {
                            sum_nz = sum_nz.add(&state.2[i]);
                        }
                        state.2[0] = one.add(&sum_nz);
                        let mut h0 = [F::zero(); 16];
                        for low in 0..16 {
                            let mut acc = F::zero();
                            for hi in 0..16 {
                                acc = acc.add(&state.2[low | (hi << 4)]);
                            }
                            h0[low] = acc;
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
                                        let hv = state.2[idx];
                                        if hv != F::zero() {
                                            s2 = s2.add(&da.mul(&b0[ib0].add(&b1[ib1])).mul(&hv));
                                        }
                                    }
                                }
                            }
                        }
                        state.0 = state.0.add(&eb.mul(&s0));
                        state.1 = state.1.add(&eb.mul(&s2));
                        state
                    };
                    #[cfg(feature = "parallel")]
                    let (t0_active, t_inf_active) = if active_b_rest >= 8 {
                        let (a, b, _) = (0..active_b_rest)
                            .into_par_iter()
                            .fold(
                                || (F::zero(), F::zero(), vec![F::zero(); 256]),
                                eval_r1,
                            )
                            .reduce(
                                || (F::zero(), F::zero(), Vec::new()),
                                |x, y| (x.0.add(&y.0), x.1.add(&y.1), Vec::new()),
                            );
                        (a, b)
                    } else {
                        let (a, b, _) = (0..active_b_rest).fold(
                            (F::zero(), F::zero(), vec![F::zero(); 256]),
                            eval_r1,
                        );
                        (a, b)
                    };
                    #[cfg(not(feature = "parallel"))]
                    let (t0_active, t_inf_active) = {
                        let (a, b, _) = (0..active_b_rest).fold(
                            (F::zero(), F::zero(), vec![F::zero(); 256]),
                            eval_r1,
                        );
                        (a, b)
                    };
                    (t0_active.add(&tail_t0), t_inf_active)
                };
                active_cur = active_b_rest;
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
            let mut t3_p0: Vec<[F; 16]> = Vec::with_capacity(groups_r2);
            let mut t3_p1: Vec<[F; 16]> = Vec::with_capacity(groups_r2);
            for g in 0..groups_r2 {
                if 8 * g >= active_y {
                    t3_p0.push([one; 16]);
                    t3_p1.push([one; 16]);
                } else {
                    t3_p0.push(fold_4_to_16(&t2_p0[2 * g], &t2_p0[2 * g + 1], r1_ch));
                    t3_p1.push(fold_4_to_16(&t2_p1[2 * g], &t2_p1[2 * g + 1], r1_ch));
                }
            }

            // --- Round 2 (b_2): BitZ Eq. 62 4-way 256-bucket split -> ZERO inner-loop muls! ---
            let r2_ch = {
                let active_b_rest = active_cur.div_ceil(2);
                let alpha = cur_r_b[2];
                eq_table_into(&cur_r_b[3..], &mut eq_b_rest, &mut eq_scratch);
                let (t0_acc, t_inf_acc) = eval_eq62_round(
                    nib16,
                    l2,
                    &eq_c_init,
                    &eq_b_rest,
                    &t3_p0,
                    &t3_p1,
                    active_b_rest,
                    split_interleaved_16,
                );
                active_cur = active_b_rest;
                emit_gruen_round(
                    fs,
                    alpha,
                    t0_acc,
                    t_inf_acc,
                    &mut cur_claim,
                    &mut eq_prefix,
                    &mut rounds,
                    &mut r_b_new,
                )
            };

            // Materialize 8× smaller folded `(p0, p1)` directly from `T^{(3)}`!
            let rem_rows = groups_r2 / 2;
            cur_rows = rem_rows;
            if active_cur == 0 {
                p0.clear();
                p1.clear();
            } else {
                let active_even = ((active_cur + 1) & !1).min(rem_rows);
                materialize_from_t16_into(
                    nib16,
                    l2,
                    &t3_p0,
                    &t3_p1,
                    active_even,
                    r2_ch,
                    split_interleaved_16,
                    &mut p0,
                    &mut p1,
                );
            }
        } else if max_bucket_rounds == 2 {
            // Layer `k == r1 - 2`: each side of `L_{r1-1}` is a 2-bit product (4-entry LUT).
            let one = F::one();
            let mut t1_p0: Vec<[F; 4]> = Vec::with_capacity(cur_rows);
            let mut t1_p1: Vec<[F; 4]> = Vec::with_capacity(cur_rows);
            for b in 0..cur_rows {
                if 4 * b >= active_y {
                    t1_p0.push([one; 4]);
                    t1_p1.push([one; 4]);
                } else {
                    let y0 = y[4 * b];
                    let y1 = y[4 * b + 1];
                    let y2 = y[4 * b + 2];
                    let y3 = y[4 * b + 3];
                    t1_p0.push([one, y0, y1, y0.mul(&y1)]);
                    t1_p1.push([one, y2, y3, y2.mul(&y3)]);
                }
            }

            // --- Round 0 (b_0): 256-bucket H2 (zero-bucket eliminated) -> derive 16-bucket H0 -> ZERO inner-loop muls! ---
            let r0 = {
                let active_b_rest = active_cur.div_ceil(2);
                let alpha = cur_r_b[0];
                eq_table_into(&cur_r_b[1..], &mut eq_b_rest, &mut eq_scratch);
                let tail_t0 = eq_b_rest[active_b_rest..]
                    .iter()
                    .fold(F::zero(), |a, b| a.add(b));
                let (t0_acc, t_inf_acc) = if active_b_rest == 0 {
                    (tail_t0, F::zero())
                } else {
                    let eval_r0 = |mut state: (F, F, Vec<F>), br: usize| {
                        state.2.fill(F::zero());
                        let nib_g = br / 2;
                        let nib_shift = (br % 2) * 8;
                        let nib_row = &nib16[nib_g * l2..(nib_g + 1) * l2];
                        for c in 0..l2 {
                            let n8 = ((nib_row[c] >> nib_shift) & 0xFF) as usize;
                            if n8 != 0 {
                                state.2[n8] = state.2[n8].add(&eq_c_init[c]);
                            }
                        }
                        let mut sum_nz = F::zero();
                        for i in 1..256 {
                            sum_nz = sum_nz.add(&state.2[i]);
                        }
                        state.2[0] = one.add(&sum_nz);
                        let mut h0 = [F::zero(); 16];
                        for low in 0..16 {
                            let mut acc = F::zero();
                            for hi in 0..16 {
                                acc = acc.add(&state.2[low | (hi << 4)]);
                            }
                            h0[low] = acc;
                        }
                        let a0 = &t1_p0[2 * br];
                        let b0 = &t1_p1[2 * br];
                        let a1 = &t1_p0[2 * br + 1];
                        let b1 = &t1_p1[2 * br + 1];
                        let eb = eq_b_rest[br];
                        let mut s0 = F::zero();
                        for ia in 0..4 {
                            for ib in 0..4 {
                                s0 = s0.add(&a0[ia].mul(&b0[ib]).mul(&h0[ia | (ib << 2)]));
                            }
                        }
                        let mut s2 = F::zero();
                        for ia0 in 0..4 {
                            for ib0 in 0..4 {
                                let low = ia0 | (ib0 << 2);
                                for ia1 in 0..4 {
                                    let da = a0[ia0].add(&a1[ia1]);
                                    let mid = low | (ia1 << 4);
                                    for ib1 in 0..4 {
                                        let hv = state.2[mid | (ib1 << 6)];
                                        if hv != F::zero() {
                                            s2 = s2.add(&da.mul(&b0[ib0].add(&b1[ib1])).mul(&hv));
                                        }
                                    }
                                }
                            }
                        }
                        state.0 = state.0.add(&eb.mul(&s0));
                        state.1 = state.1.add(&eb.mul(&s2));
                        state
                    };
                    #[cfg(feature = "parallel")]
                    let (t0_active, t_inf_active) = if active_b_rest >= 8 {
                        let (a, b, _) = (0..active_b_rest)
                            .into_par_iter()
                            .fold(
                                || (F::zero(), F::zero(), vec![F::zero(); 256]),
                                eval_r0,
                            )
                            .reduce(
                                || (F::zero(), F::zero(), Vec::new()),
                                |x, y| (x.0.add(&y.0), x.1.add(&y.1), Vec::new()),
                            );
                        (a, b)
                    } else {
                        let (a, b, _) = (0..active_b_rest).fold(
                            (F::zero(), F::zero(), vec![F::zero(); 256]),
                            eval_r0,
                        );
                        (a, b)
                    };
                    #[cfg(not(feature = "parallel"))]
                    let (t0_active, t_inf_active) = {
                        let (a, b, _) = (0..active_b_rest).fold(
                            (F::zero(), F::zero(), vec![F::zero(); 256]),
                            eval_r0,
                        );
                        (a, b)
                    };
                    (t0_active.add(&tail_t0), t_inf_active)
                };
                active_cur = active_b_rest;
                emit_gruen_round(
                    fs,
                    alpha,
                    t0_acc,
                    t_inf_acc,
                    &mut cur_claim,
                    &mut eq_prefix,
                    &mut rounds,
                    &mut r_b_new,
                )
            };

            // Build T^{(2)} tables: 16 entries per `(group in 0..cur_rows/2, side in 0..2)`.
            let groups_r1 = cur_rows / 2;
            let mut t2_p0: Vec<[F; 16]> = Vec::with_capacity(groups_r1);
            let mut t2_p1: Vec<[F; 16]> = Vec::with_capacity(groups_r1);
            for g in 0..groups_r1 {
                if 8 * g >= active_y {
                    t2_p0.push([one; 16]);
                    t2_p1.push([one; 16]);
                } else {
                    t2_p0.push(fold_4_to_16(&t1_p0[2 * g], &t1_p0[2 * g + 1], r0));
                    t2_p1.push(fold_4_to_16(&t1_p1[2 * g], &t1_p1[2 * g + 1], r0));
                }
            }

            // --- Round 1 (b_1): BitZ Eq. 62 4-way 256-bucket split -> ZERO inner-loop muls! ---
            let r1_ch = {
                let active_b_rest = active_cur.div_ceil(2);
                let alpha = cur_r_b[1];
                eq_table_into(&cur_r_b[2..], &mut eq_b_rest, &mut eq_scratch);
                let (t0_acc, t_inf_acc) = eval_eq62_round(
                    nib16,
                    l2,
                    &eq_c_init,
                    &eq_b_rest,
                    &t2_p0,
                    &t2_p1,
                    active_b_rest,
                    split_paired_16,
                );
                active_cur = active_b_rest;
                emit_gruen_round(
                    fs,
                    alpha,
                    t0_acc,
                    t_inf_acc,
                    &mut cur_claim,
                    &mut eq_prefix,
                    &mut rounds,
                    &mut r_b_new,
                )
            };

            // Materialize 4× smaller folded `(p0, p1)` directly from `T^{(2)}`!
            let rem_rows = groups_r1 / 2;
            cur_rows = rem_rows;
            if active_cur == 0 {
                p0.clear();
                p1.clear();
            } else {
                let active_even = ((active_cur + 1) & !1).min(rem_rows);
                materialize_from_t16_into(
                    nib16,
                    l2,
                    &t2_p0,
                    &t2_p1,
                    active_even,
                    r1_ch,
                    split_paired_16,
                    &mut p0,
                    &mut p1,
                );
            }
        } else if max_bucket_rounds == 1 {
            // Layer `k == r1 - 3`: each side of `L_{r1-2}` is a 4-bit product (16-entry LUT).
            let one = F::one();
            let mut t1_p0: Vec<[F; 16]> = Vec::with_capacity(cur_rows);
            let mut t1_p1: Vec<[F; 16]> = Vec::with_capacity(cur_rows);
            for b in 0..cur_rows {
                if 8 * b >= active_y {
                    t1_p0.push([one; 16]);
                    t1_p1.push([one; 16]);
                } else {
                    t1_p0.push(quad_entry_table(&y[8 * b..8 * b + 4]));
                    t1_p1.push(quad_entry_table(&y[8 * b + 4..8 * b + 8]));
                }
            }

            // --- Round 0 (b_0): BitZ Eq. 62 4-way 256-bucket split -> ZERO inner-loop muls! ---
            let r0 = {
                let active_b_rest = active_cur.div_ceil(2);
                let alpha = cur_r_b[0];
                eq_table_into(&cur_r_b[1..], &mut eq_b_rest, &mut eq_scratch);
                let (t0_acc, t_inf_acc) = eval_eq62_round(
                    nib16,
                    l2,
                    &eq_c_init,
                    &eq_b_rest,
                    &t1_p0,
                    &t1_p1,
                    active_b_rest,
                    split_quad_16,
                );
                active_cur = active_b_rest;
                emit_gruen_round(
                    fs,
                    alpha,
                    t0_acc,
                    t_inf_acc,
                    &mut cur_claim,
                    &mut eq_prefix,
                    &mut rounds,
                    &mut r_b_new,
                )
            };

            // Materialize 2× smaller folded `(p0, p1)` directly from `T^{(1)}`!
            let rem_rows = cur_rows / 2;
            cur_rows = rem_rows;
            if active_cur == 0 {
                p0.clear();
                p1.clear();
            } else {
                let active_even = ((active_cur + 1) & !1).min(rem_rows);
                materialize_from_t16_into(
                    nib16,
                    l2,
                    &t1_p0,
                    &t1_p1,
                    active_even,
                    r0,
                    split_quad_16,
                    &mut p0,
                    &mut p1,
                );
            }
        } else if k == 0 {
            p0.clear();
            p0.extend_from_slice(&next_layer[..l2]);
            p1.clear();
            p1.extend_from_slice(&next_layer[l2..2 * l2]);
        } else {
            // First `b` round reads `next_layer` in place (strided views); no copy is made.
            p0.clear();
            p1.clear();
        }

        // Finish remaining `b` rounds using Gruen eq-factorized loop (4 muls/pair vs 12!).
        // `p0`/`p1` are empty exactly while the first generic round still reads `next_layer`
        // directly: virtual row `i` of `p0` is `next_layer` row `2 i`, of `p1` row `2 i + 1`.
        let mut in_place = p0.is_empty();
        for b_round in max_bucket_rounds..k {
            let alpha = cur_r_b[b_round];
            let next_rows = cur_rows / 2;
            let active_next = active_cur.div_ceil(2);
            eq_table_into(&cur_r_b[b_round + 1..], &mut eq_b_rest, &mut eq_scratch);
            let tail_t0 = eq_b_rest[active_next..]
                .iter()
                .fold(F::zero(), |a, b| a.add(b));
            let (t0_acc, t_inf_acc) = if active_next == 0 {
                (tail_t0, F::zero())
            } else {
                let (m0, m1, stride, off0, off1): (&[F], &[F], usize, usize, usize) = if in_place {
                    (next_layer, next_layer, 2, 0, 1)
                } else {
                    (&p0, &p1, 1, 0, 0)
                };
                let row_of = |m: &'_ [F], i: usize, off: usize| -> usize {
                    let _ = m;
                    (i * stride + off) * l2
                };
                let eval_br = |br: usize| {
                    let ra0 = row_of(m0, 2 * br, off0);
                    let ra1 = row_of(m0, 2 * br + 1, off0);
                    let rb0 = row_of(m1, 2 * br, off1);
                    let rb1 = row_of(m1, 2 * br + 1, off1);
                    let a0_row = &m0[ra0..ra0 + l2];
                    let a1_row = &m0[ra1..ra1 + l2];
                    let b0_row = &m1[rb0..rb0 + l2];
                    let b1_row = &m1[rb1..rb1 + l2];
                    let mut s0_lo = 0u128;
                    let mut s0_hi = 0u128;
                    let mut s2_lo = 0u128;
                    let mut s2_hi = 0u128;
                    let mut c0 = 0;
                    while c0 < l2 {
                        let c1 = (c0 + COL_TILE).min(l2);
                        for c in c0..c1 {
                            let ec = eq_c_init[c];
                            let a0 = a0_row[c];
                            let b0 = b0_row[c];
                            let (h0, l0) = ec.mul(&a0).poly().mul_full(&b0.poly()).split();
                            s0_lo ^= l0.value();
                            s0_hi ^= h0.value();
                            let da = a0.add(&a1_row[c]);
                            let db = b0.add(&b1_row[c]);
                            let (h2, l2_p) = ec.mul(&da).poly().mul_full(&db.poly()).split();
                            s2_lo ^= l2_p.value();
                            s2_hi ^= h2.value();
                        }
                        c0 = c1;
                    }
                    let s0 = reduce_gf128_u256(s0_lo, s0_hi);
                    let s2 = reduce_gf128_u256(s2_lo, s2_hi);
                    let eb = eq_b_rest[br];
                    (eb.mul(&s0), eb.mul(&s2))
                };
                #[cfg(feature = "parallel")]
                let (t0_active, t_inf_active) = if active_next * l2 >= 2048 {
                    (0..active_next)
                        .into_par_iter()
                        .map(eval_br)
                        .reduce(
                            || (F::zero(), F::zero()),
                            |a, b| (a.0.add(&b.0), a.1.add(&b.1)),
                        )
                } else {
                    (0..active_next).map(eval_br).fold(
                        (F::zero(), F::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1)),
                    )
                };
                #[cfg(not(feature = "parallel"))]
                let (t0_active, t_inf_active) = (0..active_next).map(eval_br).fold(
                    (F::zero(), F::zero()),
                    |a, b| (a.0.add(&b.0), a.1.add(&b.1)),
                );
                (t0_active.add(&tail_t0), t_inf_active)
            };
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
            if active_next > 0 {
                let active_even = ((active_cur + 1) & !1).min(cur_rows);
                let next_active_even = ((active_next + 1) & !1).min(next_rows);
                if in_place {
                    fold_b_rows_strided_into(
                        next_layer,
                        active_even,
                        next_active_even,
                        l2,
                        rj,
                        2,
                        0,
                        &mut p0,
                    );
                    fold_b_rows_strided_into(
                        next_layer,
                        active_even,
                        next_active_even,
                        l2,
                        rj,
                        2,
                        1,
                        &mut p1,
                    );
                    in_place = false;
                } else {
                    fold_b_rows_lsb_in_place(&mut p0, &mut scratch0, active_even, next_active_even, l2, rj);
                    fold_b_rows_lsb_in_place(&mut p1, &mut scratch1, active_even, next_active_even, l2, rj);
                }
            }
            cur_rows = next_rows;
            active_cur = active_next;
        }

        if active_cur == 0 {
            p0.clear();
            p0.resize(l2, F::one());
            p1.clear();
            p1.resize(l2, F::one());
        }

        // Now `cur_rows == 1`: fold `c` variables (0..r2) with Gruen eq-factorization!
        debug_assert_eq!(eq_prefix, eq_eval(&cur_r_b, &r_b_new));
        for c_round in 0..r2 {
            let alpha = cur_r_c[c_round];
            eq_table_into(&cur_r_c[c_round + 1..], &mut eq_c_rest, &mut eq_scratch);
            let half = eq_c_rest.len();
            let mut t0_lo = 0u128;
            let mut t0_hi = 0u128;
            let mut t_inf_lo = 0u128;
            let mut t_inf_hi = 0u128;
            for i in 0..half {
                let ec = eq_c_rest[i];
                let a0 = p0[2 * i];
                let a1 = p0[2 * i + 1];
                let b0 = p1[2 * i];
                let b1 = p1[2 * i + 1];
                let (h0, l0) = ec.mul(&a0).poly().mul_full(&b0.poly()).split();
                t0_lo ^= l0.value();
                t0_hi ^= h0.value();
                let (h2, l2_p) = ec
                    .mul(&a0.add(&a1))
                    .poly()
                    .mul_full(&b0.add(&b1).poly())
                    .split();
                t_inf_lo ^= l2_p.value();
                t_inf_hi ^= h2.value();
            }
            let t0_acc = reduce_gf128_u256(t0_lo, t0_hi);
            let t_inf_acc = reduce_gf128_u256(t_inf_lo, t_inf_hi);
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
            fold_half_c_lsb_in_place(&mut p0, rj);
            fold_half_c_lsb_in_place(&mut p1, rj);
        }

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
        cur_r_b.clear();
        cur_r_b.push(s);
        cur_r_b.extend_from_slice(&r_b_new);
        std::mem::swap(&mut cur_r_c, &mut r_c_new);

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
    let fold_row = |mut acc: Vec<F>, i: usize| {
        let zi = z[i];
        if zi != F::zero() {
            let row = &bits[i * l2..(i + 1) * l2];
            for j in 0..l2 {
                if row[j] & 1 == 1 {
                    acc[j] = acc[j].add(&zi);
                }
            }
        }
        acc
    };
    #[cfg(feature = "parallel")]
    let col_claims = if l1 * l2 >= 8192 {
        (0..l1)
            .into_par_iter()
            .fold(|| vec![F::zero(); l2], fold_row)
            .reduce(
                || vec![F::zero(); l2],
                |mut a, b| {
                    for j in 0..l2 {
                        a[j] = a[j].add(&b[j]);
                    }
                    a
                },
            )
    } else {
        (0..l1).fold(vec![F::zero(); l2], fold_row)
    };
    #[cfg(not(feature = "parallel"))]
    let col_claims = (0..l1).fold(vec![F::zero(); l2], fold_row);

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

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_proof_bytes(proof: &GkrGrandProductProof) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(proof.r1 as u64).to_le_bytes());
        out.extend_from_slice(&(proof.r2 as u64).to_le_bytes());
        out.extend_from_slice(&(proof.layers.len() as u64).to_le_bytes());
        for layer in &proof.layers {
            out.extend_from_slice(&(layer.rounds.len() as u64).to_le_bytes());
            for r in &layer.rounds {
                out.extend_from_slice(&r[0].to_le_bytes());
                out.extend_from_slice(&r[1].to_le_bytes());
            }
            out.extend_from_slice(&layer.v0.to_le_bytes());
            out.extend_from_slice(&layer.v1.to_le_bytes());
        }
        out.extend_from_slice(&(proof.col_claims.len() as u64).to_le_bytes());
        for &c in &proof.col_claims {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out
    }

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn differential_bucketed_vs_generic_byte_identical() {
        let shapes: [(usize, usize); 20] = [
            // Small r1 edge cases (bucketing disabled)
            (1, 0),
            (1, 2),
            (2, 1),
            (2, 3),
            (3, 0),
            (3, 4),
            // Exact bucketing threshold r1 = 4 (layers 3, 2, 1 all bucketed)
            (4, 0),
            (4, 1),
            (4, 3),
            (4, 5),
            // Larger shapes exercising parallel + sequential thresholds
            (5, 2),
            (5, 4),
            (6, 1),
            (6, 4),
            (6, 6),
            (7, 3),
            (7, 5),
            (8, 2),
            (8, 4),
            (9, 3),
        ];

        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let g = generator();

        for (case_idx, &(r1, r2)) in shapes.iter().enumerate() {
            let l1 = 1usize << r1;
            let l2 = 1usize << r2;
            let bits: Vec<u8> = (0..l1 * l2).map(|_| (next_u64(&mut rng) & 1) as u8).collect();
            let y: Vec<F> = (0..l1)
                .map(|i| {
                    let exp = (next_u64(&mut rng) as u128)
                        .wrapping_add((i as u128) * 17 + (case_idx as u128) * 31 + 3);
                    pow_u128(g, exp)
                })
                .collect();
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

            let mut fs_ref = FiatShamir::new_blake3();
            let (proof_ref, red_ref) =
                prove_batched_grand_product_inner(&bits, &y, &g_mu, r1, r2, None, false, &mut fs_ref);

            let mut fs_opt = FiatShamir::new_blake3();
            let (proof_opt, red_opt) =
                prove_batched_grand_product_inner(&bits, &y, &g_mu, r1, r2, None, true, &mut fs_opt);

            let bytes_ref = encode_proof_bytes(&proof_ref);
            let bytes_opt = encode_proof_bytes(&proof_opt);
            assert_eq!(
                bytes_opt, bytes_ref,
                "case {case_idx} (r1={r1}, r2={r2}): optimized proof bytes differ from generic prover"
            );
            assert_eq!(red_opt.z, red_ref.z, "case {case_idx} (r1={r1}, r2={r2}): z differs");
            assert_eq!(
                red_opt.col_claims, red_ref.col_claims,
                "case {case_idx} (r1={r1}, r2={r2}): col_claims differ"
            );

            let mut fs_v_ref = FiatShamir::new_blake3();
            let v_ref = verify_batched_grand_product(&proof_ref, &y, &g_mu, &mut fs_v_ref)
                .expect("verifier must accept generic proof");
            let mut fs_v_opt = FiatShamir::new_blake3();
            let v_opt = verify_batched_grand_product(&proof_opt, &y, &g_mu, &mut fs_v_opt)
                .expect("verifier must accept bucketed proof");
            assert_eq!(v_opt.z, v_ref.z);
            assert_eq!(v_opt.col_claims, v_ref.col_claims);
        }
    }

    #[test]
    fn reduce_gf128_u256_matches_field_mul() {
        let edges: [u128; 12] = [
            0,
            1,
            2,
            3,
            0x87,
            1u128 << 120,
            1u128 << 121,
            1u128 << 126,
            1u128 << 127,
            u128::MAX,
            u128::MAX ^ 1,
            0xfedc_ba98_7654_3210_0123_4567_89ab_cdef,
        ];
        for &a_raw in &edges {
            let a = fe(a_raw);
            for &b_raw in &edges {
                let b = fe(b_raw);
                let (hi, lo) = a.poly().mul_full(&b.poly()).split();
                assert_eq!(reduce_gf128_u256(lo.value(), hi.value()), a.mul(&b));
            }
        }

        let mut rng: u64 = 0xd1b5_4a32_d192_ed03;
        let mut next_f = || {
            let lo = next_u64(&mut rng) as u128;
            let hi = next_u64(&mut rng) as u128;
            fe(lo | (hi << 64))
        };
        for _ in 0..512 {
            let a = next_f();
            let b = next_f();
            let (hi, lo) = a.poly().mul_full(&b.poly()).split();
            assert_eq!(reduce_gf128_u256(lo.value(), hi.value()), a.mul(&b));
        }

        // Verify unreduced inner-product accumulation matches per-term reduced sum.
        let mut s_ref = F::zero();
        let mut acc_lo = 0u128;
        let mut acc_hi = 0u128;
        for _ in 0..128 {
            let ec = next_f();
            let a = next_f();
            let b = next_f();
            s_ref = s_ref.add(&ec.mul(&a).mul(&b));
            let (hi, lo) = ec.mul(&a).poly().mul_full(&b.poly()).split();
            acc_lo ^= lo.value();
            acc_hi ^= hi.value();
        }
        assert_eq!(reduce_gf128_u256(acc_lo, acc_hi), s_ref);
    }

    #[test]
    fn fold_b_rows_lsb_in_place_matches_allocating() {
        let mut rng: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || {
            let lo = next_u64(&mut rng) as u128;
            let hi = next_u64(&mut rng) as u128;
            fe(lo | (hi << 64))
        };
        for &(rows, cols, pad_odd) in &[
            (2usize, 1usize, false),
            (2, 4, true),
            (4, 8, false),
            (6, 16, true),
            (16, 256, false),
            (18, 256, true),
        ] {
            let mat: Vec<F> = (0..rows * cols).map(|_| next_f()).collect();
            let r = next_f();
            let mut expected = fold_b_rows_lsb(&mat, rows, cols, r);
            let out_rows = rows / 2 + usize::from(pad_odd);
            if pad_odd {
                expected.resize(out_rows * cols, F::one());
            }
            let mut buf = mat.clone();
            let mut scratch = Vec::new();
            fold_b_rows_lsb_in_place(&mut buf, &mut scratch, rows, out_rows, cols, r);
            assert_eq!(buf, expected);
        }
    }

    #[test]
    fn differential_bucketed_vs_generic_with_trailing_ones() {
        let mut rng: u64 = 0x517c_c1b7_2722_0a95;
        let g = generator();
        for &(r1, r2, active_y) in &[
            (4usize, 3usize, 0usize),
            (4, 3, 1),
            (4, 3, 3),
            (4, 3, 5),
            (4, 3, 8),
            (4, 3, 9),
            (5, 4, 13),
            (6, 4, 19),
            (6, 5, 33),
        ] {
            let l1 = 1usize << r1;
            let l2 = 1usize << r2;
            let bits: Vec<u8> = (0..l1 * l2).map(|_| (next_u64(&mut rng) & 1) as u8).collect();
            let mut y = vec![F::one(); l1];
            for (i, slot) in y.iter_mut().take(active_y).enumerate() {
                if i % 7 != 3 {
                    let exp = (next_u64(&mut rng) as u128).wrapping_add((i as u128) * 19 + 5);
                    *slot = pow_u128(g, exp);
                }
            }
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

            let mut fs_ref = FiatShamir::new_blake3();
            let (proof_ref, red_ref) =
                prove_batched_grand_product_inner(&bits, &y, &g_mu, r1, r2, None, false, &mut fs_ref);
            let mut fs_opt = FiatShamir::new_blake3();
            let (proof_opt, red_opt) =
                prove_batched_grand_product_inner(&bits, &y, &g_mu, r1, r2, None, true, &mut fs_opt);

            assert_eq!(
                encode_proof_bytes(&proof_opt),
                encode_proof_bytes(&proof_ref),
                "trailing-ones (r1={r1}, r2={r2}, active_y={active_y}): proof bytes differ"
            );
            assert_eq!(red_opt.z, red_ref.z);
            assert_eq!(red_opt.col_claims, red_ref.col_claims);
        }
    }
}

