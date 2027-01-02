//! Constant-time fast inversion for GF(2^128) using branchless Itoh–Tsujii.
//!
//! Computes `x^(-1) = x^(2^128 - 2)` in fixed-time with:
//! - **Zero secret-indexed lookup tables** (eliminates cache-timing side channels
//!   that existed in the prior 57 KB `NIBBLE_POW_TABLE`),
//! - **Zero branches on `x == 0`** (in GF(2^128), `0^(2^128 - 2) = 0` naturally),
//! - **Branchless SWAR bit-interleaving** for `x -> x^2`, taking 127 squarings + 10 muls
//!   with constant memory access pattern across x86_64, aarch64, and `wasm32`.
//!
//! ## References
//!
//! - Itoh–Tsujii: "A fast algorithm for computing multiplicative inverses in GF(2^m)"

#[cfg(not(feature = "std"))]
extern crate alloc;

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::poly::BinaryPoly128;

/// Constant-time bit-interleaving (`x` -> `sum_i x_i * t^(2i)` in `GF(2)[t]`).
/// Pure register SWAR ops: zero branches, zero lookup tables.
#[inline(always)]
fn spread_bits_u64(x: u64) -> u128 {
    let mut v = x as u128;
    v = (v | (v << 32)) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    v = (v | (v << 16)) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    v = (v | (v << 8)) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
    v = (v | (v << 4)) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
    v = (v | (v << 2)) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
    v = (v | (v << 1)) & 0x5555_5555_5555_5555_5555_5555_5555_5555;
    v
}

/// Constant-time squaring in GF(2^128) modulo `x^128 + x^7 + x^2 + x + 1`.
#[inline(always)]
pub(crate) fn square_gf128(x: u128) -> u128 {
    let lo = spread_bits_u64(x as u64);
    let hi = spread_bits_u64((x >> 64) as u64);
    let tmp = hi ^ (hi >> 127) ^ (hi >> 126) ^ (hi >> 121);
    lo ^ tmp ^ (tmp << 1) ^ (tmp << 2) ^ (tmp << 7)
}

/// Compute `value^(2^n)` via `n` constant-time squarings (zero table lookups).
#[inline(always)]
fn square_n(mut value: u128, n: usize) -> u128 {
    for _ in 0..n {
        value = square_gf128(value);
    }
    value
}

/// Return `u128::MAX` if `v == 0`, else `0`, without branching.
#[inline(always)]
fn ct_zero_mask(v: u128) -> u128 {
    let nz = v | v.wrapping_neg();
    !((nz as i128 >> 127) as u128)
}

/// Invert a field element in GF(2^128) in constant time.
///
/// Computes `x^(-1) = x^(2^128 - 2)` using an optimal branchless Itoh–Tsujii
/// addition chain for `127 = 2^7 - 1`:
/// `1 -> 2 -> 3 -> 6 -> 12 -> 15 -> 30 -> 60 -> 63 -> 126 -> 127`
/// requiring **127 squarings + 10 multiplications** (down from 12 muls).
/// Naturally evaluates to `0` when `value == 0` without any early-return branch.
#[inline]
pub fn invert_gf128(value: u128) -> u128 {
    let x1 = value;
    let x2 = mul_gf128(square_gf128(x1), x1); // 2^2 - 1
    let x3 = mul_gf128(square_gf128(x2), x1); // 2^3 - 1
    let x6 = mul_gf128(square_n(x3, 3), x3); // 2^6 - 1
    let x12 = mul_gf128(square_n(x6, 6), x6); // 2^12 - 1
    let x15 = mul_gf128(square_n(x12, 3), x3); // 2^15 - 1
    let x30 = mul_gf128(square_n(x15, 15), x15); // 2^30 - 1
    let x60 = mul_gf128(square_n(x30, 30), x30); // 2^60 - 1
    let x63 = mul_gf128(square_n(x60, 3), x3); // 2^63 - 1
    let x126 = mul_gf128(square_n(x63, 63), x63); // 2^126 - 1
    let x127 = mul_gf128(square_gf128(x126), x1); // 2^127 - 1
    square_gf128(x127) // 2^128 - 2
}

/// Batch invert multiple field elements using constant-time Montgomery's trick.
///
/// Given `N` elements, computes `N` inversions using `3(N-1)` multiplications
/// plus a single constant-time inversion and a single `Vec<u128>` allocation
/// (reusing the output buffer for prefix products). Zero inputs are masked to
/// `1` during prefix/suffix products and masked back to `0` at the end,
/// avoiding any secret-dependent branching on zero positions.
pub fn batch_invert_gf128(values: &[u128]) -> Vec<u128> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![invert_gf128(values[0])];
    }

    // Store prefix products directly in `result`; backward pass reads
    // `result[i - 1]` before overwriting `result[i]`.
    let mut result = Vec::with_capacity(n);
    let mut running = 1u128;
    for &v in values {
        let zmask = ct_zero_mask(v);
        // Replace 0 with 1 branchlessly so cumulative product never collapses to 0.
        let safe = v | (zmask & 1);
        running = mul_gf128(running, safe);
        result.push(running);
    }

    // Single constant-time inversion of the cumulative product.
    let mut inv_suffix = invert_gf128(running);

    for i in (1..n).rev() {
        let v = values[i];
        let zmask = ct_zero_mask(v);
        let safe = v | (zmask & 1);
        let inv_i = mul_gf128(result[i - 1], inv_suffix);
        result[i] = inv_i & !zmask;
        inv_suffix = mul_gf128(inv_suffix, safe);
    }
    let zmask0 = ct_zero_mask(values[0]);
    result[0] = inv_suffix & !zmask0;

    result
}

/// Batch invert in-place (single scratch allocation of length `N - 1`, zero for `N <= 1`).
///
/// Modifies the input slice in-place, replacing each element with its inverse.
pub fn batch_invert_gf128_in_place(values: &mut [u128]) {
    let n = values.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        values[0] = invert_gf128(values[0]);
        return;
    }

    let mut prefix_products = Vec::with_capacity(n - 1);
    let mut running = 1u128;
    for &v in &values[..n - 1] {
        let zmask = ct_zero_mask(v);
        let safe = v | (zmask & 1);
        running = mul_gf128(running, safe);
        prefix_products.push(running);
    }
    let last_v = values[n - 1];
    let last_zmask = ct_zero_mask(last_v);
    let last_safe = last_v | (last_zmask & 1);
    running = mul_gf128(running, last_safe);

    let mut inv_suffix = invert_gf128(running);

    for i in (1..n).rev() {
        let v = values[i];
        let zmask = ct_zero_mask(v);
        let safe = v | (zmask & 1);
        let inv_i = mul_gf128(prefix_products[i - 1], inv_suffix);
        values[i] = inv_i & !zmask;
        inv_suffix = mul_gf128(inv_suffix, safe);
    }
    let zmask0 = ct_zero_mask(values[0]);
    values[0] = inv_suffix & !zmask0;
}

/// Multiply two elements in GF(2^128)
#[inline]
fn mul_gf128(a: u128, b: u128) -> u128 {
    use crate::simd::{carryless_mul_128_full, reduce_gf128};
    let a_poly = BinaryPoly128::new(a);
    let b_poly = BinaryPoly128::new(b);
    let product = carryless_mul_128_full(a_poly, b_poly);
    reduce_gf128(product).value()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BinaryElem128, BinaryFieldElement};

    #[test]
    fn test_invert_basic() {
        // Test that x * x^(-1) = 1
        let test_values: [u128; 8] = [
            1,
            2,
            0x12345678,
            0xdeadbeef,
            0xffffffffffffffff,
            0x123456789abcdef0123456789abcdef0,
            u128::MAX,
            u128::MAX - 1,
        ];

        for &x in &test_values {
            let x_inv = invert_gf128(x);
            let product = mul_gf128(x, x_inv);
            assert_eq!(product, 1, "x * x^(-1) should be 1 for x = 0x{:032x}", x);
        }
    }

    #[test]
    fn test_invert_zero() {
        assert_eq!(invert_gf128(0), 0);
    }

    #[test]
    fn test_invert_matches_slow() {
        // Compare with the slow fermat-based inverse for all test values
        let test_values: [u128; 8] = [
            1,
            2,
            0x12345678,
            0xdeadbeef,
            0xffffffffffffffff,
            0x123456789abcdef0123456789abcdef0,
            u128::MAX,
            u128::MAX - 1,
        ];

        for &x in &test_values {
            let fast_inv = invert_gf128(x);

            // Slow inverse using existing implementation
            let elem = BinaryElem128::from(x);
            let slow_inv = elem.inv();
            let slow_inv_val = slow_inv.poly().value();

            assert_eq!(
                fast_inv, slow_inv_val,
                "fast and slow inverse should match for x = 0x{:032x}",
                x
            );
        }
    }

    #[test]
    fn test_square_basic() {
        // x^2 in GF(2^128) should satisfy x^2 + x^2 = 0 (characteristic 2)
        let x = 0x123456789abcdef0u128;
        let x_sq = square_gf128(x);

        // Also verify using multiplication
        let x_sq_mul = mul_gf128(x, x);
        assert_eq!(x_sq, x_sq_mul, "square should match multiplication");
    }

    #[test]
    fn test_batch_invert() {
        let values: Vec<u128> = vec![
            1,
            2,
            0x12345678,
            0xdeadbeef,
            0xffffffffffffffff,
            0x123456789abcdef0123456789abcdef0,
            u128::MAX,
            u128::MAX - 1,
        ];

        let batch_inverted = batch_invert_gf128(&values);

        // Verify each batch result matches individual inversion
        for (i, &v) in values.iter().enumerate() {
            let individual_inv = invert_gf128(v);
            assert_eq!(
                batch_inverted[i], individual_inv,
                "batch inversion should match individual for index {} value 0x{:032x}",
                i, v
            );
        }
    }

    #[test]
    fn test_batch_invert_with_zeros() {
        let values: Vec<u128> = vec![1, 0, 2, 0, 3, 0];
        let batch_inverted = batch_invert_gf128(&values);

        // Zeros should remain zeros
        assert_eq!(batch_inverted[1], 0);
        assert_eq!(batch_inverted[3], 0);
        assert_eq!(batch_inverted[5], 0);

        // Non-zeros should be correctly inverted
        assert_eq!(batch_inverted[0], invert_gf128(1));
        assert_eq!(batch_inverted[2], invert_gf128(2));
        assert_eq!(batch_inverted[4], invert_gf128(3));
    }

    #[test]
    fn test_batch_invert_empty() {
        let values: Vec<u128> = vec![];
        let batch_inverted = batch_invert_gf128(&values);
        assert!(batch_inverted.is_empty());
    }

    #[test]
    fn test_batch_invert_single() {
        let values = vec![0x12345678u128];
        let batch_inverted = batch_invert_gf128(&values);
        assert_eq!(batch_inverted[0], invert_gf128(0x12345678));
    }
}
