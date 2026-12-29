//! Exact 32× bit-packing and Diamond-Posen / BitZ Step 6 ring-switching over `GF(2^32)` / `GF(2^128)`.
//!
//! Reduces `l2` binary-field inner-product claims
//!   `<z, bits_{*, j}> = c_j  in GF(2^128)`   for `j in 0..l2`
//! into **1 single `ligerito::LinearClaim<BinaryElem128>`** over the packed polynomial
//!   `P[i * (l2 / 32) + k] = sum_{b=0..32} bits[i, 32*k + b] * e_b  in GF(2^32)`.

use std::sync::OnceLock;

use ligerito::LinearClaim;
use ligerito_binary_fields::{BinaryElem128 as F, BinaryElem32 as T, BinaryFieldElement};

#[inline]
pub fn fe(v: u128) -> F {
    F::from(v)
}

#[inline]
pub fn val(x: F) -> u128 {
    x.poly().value()
}

/// `{1, x, x^2, x^3}` basis of `GF(2^128)` over embedded `GF(2^32)`.
pub fn beta() -> [F; 4] {
    let x = fe(2);
    [F::one(), x, x.mul(&x), x.mul(&x).mul(&x)]
}

/// Precomputed row-echelon table for exact constant-time decomposition of `GF(2^128)` into
/// `4 x 32 = 128` bits over the basis `{e_u * beta_d}`.
fn echelon() -> &'static Vec<(u128, u128, u32)> {
    static E: OnceLock<Vec<(u128, u128, u32)>> = OnceLock::new();
    E.get_or_init(|| {
        let b = beta();
        let mut rows: Vec<(u128, u128, u32)> = Vec::new();
        for d in 0..4 {
            for u in 0..32 {
                let k = 32 * d + u;
                let mut v = val(F::from(T::from(1u32 << u)).mul(&b[d]));
                let mut c = 1u128 << k;
                for &(rv, rc, pivot) in &rows {
                    if (v >> pivot) & 1 == 1 {
                        v ^= rv;
                        c ^= rc;
                    }
                }
                assert!(v != 0, "basis is not independent");
                let pivot = 127 - v.leading_zeros();
                rows.push((v, c, pivot));
                rows.sort_by(|a, b| b.0.cmp(&a.0));
            }
        }
        rows
    })
}

/// Decompose `x in GF(2^128)` into 4 `u32` words representing the 128 bits `c_{d, u}`
/// such that `x = sum_{d=0..4} sum_{u=0..32} c_{d, u} * lift(e_u) * beta_d`.
pub fn decompose_bits_128(x: F) -> [u32; 4] {
    let mut v = val(x);
    let mut c = 0u128;
    for &(rv, rc, pivot) in echelon() {
        let bit = (v >> pivot) & 1;
        let mask = 0u128.wrapping_sub(bit);
        v ^= rv & mask;
        c ^= rc & mask;
    }
    debug_assert_eq!(v, 0);
    [c as u32, (c >> 32) as u32, (c >> 64) as u32, (c >> 96) as u32]
}

/// Pack an `l1 x l2` row-major bit matrix (`bits[i * l2 + j] in {0, 1}`) into `l1 * (l2 / 32)`
/// `BinaryElem32` elements. `l2` must be a positive multiple of 32.
/// Pads up to `target_len` (power of two >= `l1 * (l2 / 32)`) with zeros.
pub fn pack_bits_matrix(bits: &[u8], l1: usize, l2: usize, target_len: usize) -> Vec<T> {
    assert_eq!(bits.len(), l1 * l2);
    assert!(l2 > 0 && l2 % 32 == 0, "l2 must be a positive multiple of 32");
    let cols_packed = l2 / 32;
    let used = l1 * cols_packed;
    assert!(target_len >= used && target_len.is_power_of_two());
    let mut out = vec![T::zero(); target_len];
    for i in 0..l1 {
        let row = &bits[i * l2..(i + 1) * l2];
        for k in 0..cols_packed {
            let mut word = 0u32;
            for b in 0..32 {
                word |= ((row[k * 32 + b] & 1) as u32) << b;
            }
            out[i * cols_packed + k] = T::from(word);
        }
    }
    out
}

/// Build the single ring-switched `ligerito::LinearClaim<BinaryElem128>` proving all `l2` column
/// claims `<z, bits_{*, j}> = c_j in GF(2^128)` simultaneously against the packed polynomial `P`.
///
/// Uses Fiat-Shamir challenges `(alpha, gamma) in GF(2^128)^2`:
/// - `row_w[i] = sum_{m=0..128} gamma^m * fe(z_{i, m})`
/// - `col_w[k] = alpha^k`
/// - `W[i * cols_packed + k] = row_w[i] * col_w[k]`
/// - `value = sum_{k=0..cols_packed} alpha^k * sum_{m=0..128} gamma^m * lift(S_{k, m})`
///   where bit `b` of `S_{k, m}` is bit `m` of `c_{32*k + b}`.
pub fn ring_switch_claim(
    z: &[F],
    c: &[F],
    l1: usize,
    l2: usize,
    alpha: F,
    gamma: F,
) -> LinearClaim<F> {
    assert_eq!(z.len(), l1);
    assert_eq!(c.len(), l2);
    assert!(l2 > 0 && l2 % 32 == 0);
    let cols_packed = l2 / 32;

    // Precompute powers of gamma (0..128) and alpha (0..cols_packed).
    let mut g_pows = [F::one(); 128];
    for m in 1..128 {
        g_pows[m] = g_pows[m - 1].mul(&gamma);
    }
    let mut a_pows = Vec::with_capacity(cols_packed);
    let mut cur_a = F::one();
    for _ in 0..cols_packed {
        a_pows.push(cur_a);
        cur_a = cur_a.mul(&alpha);
    }

    // Row weights from bit-decomposed `z`.
    let mut row_w = Vec::with_capacity(l1);
    for &zi in z {
        let words = decompose_bits_128(zi);
        let mut acc = F::zero();
        for d in 0..4 {
            let mut w = words[d];
            while w != 0 {
                let u = w.trailing_zeros() as usize;
                acc = acc.add(&g_pows[32 * d + u]);
                w &= w - 1;
            }
        }
        row_w.push(acc);
    }

    // Combined claim weights over packed `P[i * cols_packed + k]`.
    let mut weights = Vec::with_capacity(l1 * cols_packed);
    for (i, &rw) in row_w.iter().enumerate() {
        for (k, &ak) in a_pows.iter().enumerate() {
            let w = rw.mul(&ak);
            if w != F::zero() {
                weights.push((i * cols_packed + k, w));
            }
        }
    }

    // Claimed batched evaluation value from bit-decomposed `c`.
    let mut value = F::zero();
    for (k, &ak) in a_pows.iter().enumerate() {
        let mut s_words = [0u32; 128];
        for b in 0..32 {
            let cb_words = decompose_bits_128(c[k * 32 + b]);
            for d in 0..4 {
                let mut w = cb_words[d];
                while w != 0 {
                    let u = w.trailing_zeros() as usize;
                    s_words[32 * d + u] |= 1u32 << b;
                    w &= w - 1;
                }
            }
        }
        let mut inner = F::zero();
        for m in 0..128 {
            if s_words[m] != 0 {
                inner = inner.add(&g_pows[m].mul(&F::from(T::from(s_words[m]))));
            }
        }
        value = value.add(&ak.mul(&inner));
    }

    LinearClaim { weights, value }
}
