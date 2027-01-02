//! Exact 32× bit-packing and Diamond-Posen / BitZ Step 6 ring-switching over `GF(2^32)` / `GF(2^128)`.
//!
//! Reduces `l2` binary-field inner-product claims
//!   `<z, bits_{*, j}> = c_j  in GF(2^128)`   for `j in 0..l2`
//! into **1 single `ligerito::LinearClaim<BinaryElem128>`** over the packed polynomial
//!   `P[i * (l2 / 32) + k] = sum_{b=0..32} bits[i, 32*k + b] * e_b  in GF(2^32)`.

use std::sync::OnceLock;

use ligerito::LinearClaim;
use ligerito_binary_fields::{BinaryElem128 as F, BinaryElem32 as T, BinaryFieldElement};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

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

fn decomp_table() -> &'static [[u128; 256]; 16] {
    static TBL: OnceLock<[[u128; 256]; 16]> = OnceLock::new();
    TBL.get_or_init(|| {
        let ech = echelon();
        let mut tbl = [[0u128; 256]; 16];
        for byte_idx in 0..16 {
            for v in 0..256 {
                let mut cur = (v as u128) << (8 * byte_idx);
                let mut c = 0u128;
                for &(rv, rc, pivot) in ech {
                    let bit = (cur >> pivot) & 1;
                    let mask = 0u128.wrapping_sub(bit);
                    cur ^= rv & mask;
                    c ^= rc & mask;
                }
                debug_assert_eq!(cur, 0);
                tbl[byte_idx][v] = c;
            }
        }
        tbl
    })
}

/// Decompose `x in GF(2^128)` into 4 `u32` words representing the 128 bits `c_{d, u}`
/// such that `x = sum_{d=0..4} sum_{u=0..32} c_{d, u} * lift(e_u) * beta_d`.
pub fn decompose_bits_128(x: F) -> [u32; 4] {
    let tbl = decomp_table();
    let bytes = val(x).to_le_bytes();
    let mut c = 0u128;
    for i in 0..16 {
        c ^= tbl[i][bytes[i] as usize];
    }
    [c as u32, (c >> 32) as u32, (c >> 64) as u32, (c >> 96) as u32]
}

#[inline(always)]
fn pack_8_bits(b: [u8; 8]) -> u8 {
    let x = u64::from_le_bytes(b) & 0x0101_0101_0101_0101u64;
    (x.wrapping_mul(0x0102_0408_1020_4080u64) >> 56) as u8
}

#[inline(always)]
fn pack_32_bits(chunk: &[u8]) -> u32 {
    let c: &[u8; 32] = match chunk.try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!(),
    };
    let b0 = pack_8_bits([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
    let b1 = pack_8_bits([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
    let b2 = pack_8_bits([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
    let b3 = pack_8_bits([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
    u32::from_le_bytes([b0, b1, b2, b3])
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
    let pack_slice = |dst: &mut [T], src: &[u8]| {
        for (out_elem, chunk) in dst.iter_mut().zip(src.chunks_exact(32)) {
            *out_elem = T::from(pack_32_bits(chunk));
        }
    };
    #[cfg(feature = "parallel")]
    if used >= 4096 {
        const CHUNK_WORDS: usize = 1024;
        out[..used]
            .par_chunks_mut(CHUNK_WORDS)
            .zip(bits.par_chunks(CHUNK_WORDS * 32))
            .for_each(|(dst, src)| pack_slice(dst, src));
        return out;
    }
    pack_slice(&mut out[..used], bits);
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

    // Precompute 16x256 byte lookup table mapping `val(zi)` directly to `row_w[i]`
    // by composing `decomp_table()` with `g_pows`.
    let dtbl = decomp_table();
    let mut img = [F::zero(); 128];
    for k in 0..128 {
        let mut mask = dtbl[k / 8][1usize << (k % 8)];
        let mut acc = F::zero();
        while mask != 0 {
            let m = mask.trailing_zeros() as usize;
            acc = acc.add(&g_pows[m]);
            mask &= mask - 1;
        }
        img[k] = acc;
    }
    let mut row_w_tbl = [[F::zero(); 256]; 16];
    for byte_idx in 0..16 {
        let tbl = &mut row_w_tbl[byte_idx];
        for b in 0..8 {
            let step = 1usize << b;
            let basis = img[8 * byte_idx + b];
            for j in 0..step {
                tbl[step + j] = tbl[j].add(&basis);
            }
        }
    }

    // Row weights from bit-decomposed `z` via 16 byte lookups + 15 XORs.
    let compute_row_w = |&zi: &F| -> F {
        let bytes = val(zi).to_le_bytes();
        let mut acc = row_w_tbl[0][bytes[0] as usize];
        for i in 1..16 {
            acc = acc.add(&row_w_tbl[i][bytes[i] as usize]);
        }
        acc
    };
    #[cfg(feature = "parallel")]
    let row_w: Vec<F> = if l1 >= 1024 {
        z.par_iter().map(compute_row_w).collect()
    } else {
        z.iter().map(compute_row_w).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let row_w: Vec<F> = z.iter().map(compute_row_w).collect();

    // Claimed batched evaluation value from bit-decomposed `c` (parallel across packed columns).
    let compute_col_val = |(k, &ak): (usize, &F)| -> F {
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
        ak.mul(&inner)
    };
    #[cfg(feature = "parallel")]
    let value: F = if cols_packed >= 32 {
        a_pows
            .par_iter()
            .enumerate()
            .map(compute_col_val)
            .reduce(F::zero, |acc, x| acc.add(&x))
    } else {
        a_pows
            .iter()
            .enumerate()
            .fold(F::zero(), |acc, pair| acc.add(&compute_col_val(pair)))
    };
    #[cfg(not(feature = "parallel"))]
    let value: F = a_pows
        .iter()
        .enumerate()
        .fold(F::zero(), |acc, pair| acc.add(&compute_col_val(pair)));

    LinearClaim::outer_product(row_w, a_pows, value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decompose_table_roundtrips() {
        let b = beta();
        let mut s = 0x1234_5678_9abc_def0_fedc_ba98_7654_3210u128;
        let mut samples = vec![0u128, 1, 2, 3, u128::MAX, 1u128 << 64, 1u128 << 127];
        for _ in 0..500 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            samples.push(s);
        }
        for raw in samples {
            let x = fe(raw);
            let words = decompose_bits_128(x);
            let mut recon = F::zero();
            for d in 0..4 {
                recon = recon.add(&F::from(T::from(words[d])).mul(&b[d]));
            }
            assert_eq!(recon, x, "mismatch for {raw:#x}");
        }
    }

    #[test]
    fn ring_switch_row_w_table_matches_decompose_bits_128() {
        let l1 = 64usize;
        let l2 = 64usize;
        let cols_packed = l2 / 32;
        let mut s = 0xfeed_face_cafe_babe_0123_4567_89ab_cdefu128;
        let mut z = Vec::with_capacity(l1);
        for i in 0..l1 {
            let raw = match i {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 1u128 << 64,
                4 => 1u128 << 127,
                5 => u128::MAX,
                _ => {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s
                }
            };
            z.push(fe(raw));
        }
        let c = vec![F::zero(); l2];
        let alpha = fe(0xdead_beef_cafe_babe);
        let gamma = fe(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);

        let claim = ring_switch_claim(&z, &c, l1, l2, alpha, gamma);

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

        let mut expected_row_w = Vec::with_capacity(l1);
        for &zi in &z {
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
            expected_row_w.push(acc);
        }

        claim.for_each_weight(|idx, w| {
            let i = idx / cols_packed;
            let k = idx % cols_packed;
            assert_eq!(w, expected_row_w[i].mul(&a_pows[k]), "mismatch at ({i}, {k})");
        });
    }

    #[test]
    fn pack_bits_matrix_matches_scalar_reference() {
        let mut s = 0xdead_beef_cafe_babeu64;
        // Cover both sequential (< 4096 words) and parallel (>= 4096 words) paths,
        // non-1024-aligned word counts, upper-bit masking, and zero padding.
        for &(l1, l2, target_len) in &[
            (1usize, 32usize, 4usize),
            (17, 64, 64),
            (513, 256, 8192),
            (128, 1024, 8192),
        ] {
            let mut bits = Vec::with_capacity(l1 * l2);
            for _ in 0..l1 * l2 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Include non-zero upper bits to verify `& 1` masking parity.
                bits.push(s as u8);
            }
            let got = pack_bits_matrix(&bits, l1, l2, target_len);
            let cols_packed = l2 / 32;
            let mut expected = vec![T::zero(); target_len];
            for i in 0..l1 {
                for k in 0..cols_packed {
                    let mut word = 0u32;
                    for b in 0..32 {
                        word |= ((bits[i * l2 + k * 32 + b] & 1) as u32) << b;
                    }
                    expected[i * cols_packed + k] = T::from(word);
                }
            }
            assert_eq!(got, expected, "mismatch for ({l1}, {l2}, {target_len})");
        }
    }
}
