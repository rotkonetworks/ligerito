//! Pluggable SIMD acceleration for binary extension fields GF(2^32) and GF(2^128).
//!
//! Architecture modeled after `commonware-simd`:
//! - Capability tokens ([`NativeX86V4`], [`NativeX86V3`], [`NativeX86Sse`], [`NativeNeon`],
//!   [`Portable`]) prove CPU feature availability via runtime detection (`std`) or
//!   compile-time `target_feature` (`no_std`).
//! - Callers with multi-step loops (e.g. an entire Additive NTT or Gaussian elimination)
//!   should implement [`Operation`] and call [`dispatch`] ONCE at the outer boundary so the
//!   entire kernel executes inside a single `#[target_feature]` scope.
//! - Convenience free functions (`fft_butterfly_gf128_fast`, `fft_butterfly_gf32_fast`,
//!   `mul_gf128_fast`, `axpy_gf128`, ...) delegate through [`dispatch`] automatically so
//!   plain `cargo build --release` (no `RUSTFLAGS`) gets full SIMD speed on both x86_64
//!   and Apple Silicon / AArch64.

mod consistency;
mod core;
mod dispatch;
pub mod portable;

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod x86_sse;
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod x86_v3;
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod x86_v4;

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
pub mod neon;

pub use self::consistency::check_consistent;
pub use self::core::{BinarySimd, Neon, Operation, X86Sse, X86V3, X86V4};
pub use self::dispatch::{active_backend_name, dispatch, test_dispatch};
pub use self::portable::{
    fft_butterfly_gf32_scalar, mul_gf128_portable, reduce_gf128, Portable,
};

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub use self::x86_sse::NativeX86Sse;
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub use self::x86_v3::NativeX86V3;
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub use self::x86_v4::NativeX86V4;

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
pub use self::neon::NativeNeon;

use crate::elem::{BinaryElem128, BinaryElem32};
use crate::poly::{BinaryPoly128, BinaryPoly256, BinaryPoly64};
use crate::BinaryFieldElement;

// ============================================================================
// Operation wrappers for single-call dispatch
// ============================================================================

struct BatchMulGf128Op<'a> {
    a: &'a [BinaryElem128],
    b: &'a [BinaryElem128],
    out: &'a mut [BinaryElem128],
}

impl<S: BinarySimd> Operation<S> for BatchMulGf128Op<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.batch_mul_gf128(self.a, self.b, self.out);
    }
}

struct AxpyGf128Op<'a> {
    dst: &'a mut [BinaryElem128],
    src: &'a [BinaryElem128],
    scalar: BinaryElem128,
}

impl<S: BinarySimd> Operation<S> for AxpyGf128Op<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.axpy_gf128(self.dst, self.src, self.scalar);
    }
}

struct ButterflyGf128ZeroOp<'a> {
    u: &'a [BinaryElem128],
    w: &'a mut [BinaryElem128],
}

impl<S: BinarySimd> Operation<S> for ButterflyGf128ZeroOp<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.fft_butterfly_gf128_zero(self.u, self.w);
    }
}

struct ButterflyGf128Op<'a> {
    u: &'a mut [BinaryElem128],
    w: &'a mut [BinaryElem128],
    lambda: BinaryElem128,
}

impl<S: BinarySimd> Operation<S> for ButterflyGf128Op<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.fft_butterfly_gf128(self.u, self.w, self.lambda);
    }
}

struct LayerGf128Half2Op<'a> {
    data: &'a mut [BinaryElem128],
    twiddles: &'a [BinaryElem128],
}

impl<S: BinarySimd> Operation<S> for LayerGf128Half2Op<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.fft_layer_gf128_half2(self.data, self.twiddles);
    }
}

struct LayerGf128Half1Op<'a> {
    data: &'a mut [BinaryElem128],
    twiddles: &'a [BinaryElem128],
}

impl<S: BinarySimd> Operation<S> for LayerGf128Half1Op<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.fft_layer_gf128_half1(self.data, self.twiddles);
    }
}

struct ButterflyGf32Op<'a> {
    u: &'a mut [BinaryElem32],
    w: &'a mut [BinaryElem32],
    lambda: BinaryElem32,
}

impl<S: BinarySimd> Operation<S> for ButterflyGf32Op<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.fft_butterfly_gf32(self.u, self.w, self.lambda);
    }
}

// ============================================================================
// Carry-less polynomial multiplication (runtime-dispatched PCLMULQDQ / PMULL)
// ============================================================================

/// 64×64 -> 128 carry-less polynomial multiplication.
#[inline(always)]
pub fn carryless_mul_64(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if NativeX86Sse::new().is_some() {
        return unsafe { x86_sse::carryless_mul_64_pclmul(a, b) };
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if NativeNeon::new().is_some() {
        return unsafe { neon::carryless_mul_64_pmull(a, b) };
    }
    #[cfg(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        portable::carryless_mul_64_wasm_simd(a, b)
    }
    #[cfg(not(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    )))]
    {
        portable::carryless_mul_64_soft(a, b)
    }
}

/// 128×128 -> 128 truncated carry-less polynomial multiplication.
#[inline(always)]
pub fn carryless_mul_128(a: BinaryPoly128, b: BinaryPoly128) -> BinaryPoly128 {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if NativeX86Sse::new().is_some() {
        return unsafe { x86_sse::carryless_mul_128_pclmul(a, b) };
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if NativeNeon::new().is_some() {
        return unsafe { neon::carryless_mul_128_full_pmull(a, b).low() };
    }
    portable::carryless_mul_128_soft(a, b)
}

/// 128×128 -> 256 full carry-less polynomial multiplication.
#[inline(always)]
pub fn carryless_mul_128_full(a: BinaryPoly128, b: BinaryPoly128) -> BinaryPoly256 {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if NativeX86Sse::new().is_some() {
        return unsafe { x86_sse::carryless_mul_128_full_pclmul(a, b) };
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if NativeNeon::new().is_some() {
        return unsafe { neon::carryless_mul_128_full_pmull(a, b) };
    }
    portable::carryless_mul_128_full_soft(a, b)
}

// ============================================================================
// GF(2^128) public API (dispatched through pluggable tokens)
// ============================================================================

/// Fast single-element GF(2^128) GHASH multiplication (`x^128 + x^7 + x^2 + x + 1`).
#[inline(always)]
pub fn mul_gf128_fast(a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if NativeX86Sse::new().is_some() {
        return unsafe { x86_sse::mul_gf128_sse_impl(a, b) };
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if NativeNeon::new().is_some() {
        return unsafe { neon::mul_gf128_neon_impl(a, b) };
    }
    mul_gf128_portable(a, b)
}

/// Elementwise GF(2^128) addition: `out[i] = a[i] ^ b[i]`.
#[inline]
pub fn batch_add_gf128(a: &[BinaryElem128], b: &[BinaryElem128], out: &mut [BinaryElem128]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    #[cfg(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        use ::core::arch::wasm32::{v128, v128_load, v128_store, v128_xor};
        let n = a.len();
        let a_ptr = a.as_ptr() as *const v128;
        let b_ptr = b.as_ptr() as *const v128;
        let out_ptr = out.as_mut_ptr() as *mut v128;
        unsafe {
            for i in 0..n {
                let va = v128_load(a_ptr.add(i));
                let vb = v128_load(b_ptr.add(i));
                v128_store(out_ptr.add(i), v128_xor(va, vb));
            }
        }
    }
    #[cfg(not(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    )))]
    {
        for i in 0..a.len() {
            out[i] = a[i].add(&b[i]);
        }
    }
}

/// Elementwise GF(2^128) multiplication: `out[i] = a[i] * b[i]`.
#[inline]
pub fn batch_mul_gf128(a: &[BinaryElem128], b: &[BinaryElem128], out: &mut [BinaryElem128]) {
    dispatch(BatchMulGf128Op { a, b, out });
}

/// Fused multiply-add (AXPY) over GF(2^128): `dst[i] ^= scalar * src[i]`.
#[inline]
pub fn axpy_gf128(dst: &mut [BinaryElem128], src: &[BinaryElem128], scalar: BinaryElem128) {
    dispatch(AxpyGf128Op { dst, src, scalar });
}

/// Zero-twiddle GF(2^128) butterfly: `w[i] ^= u[i]`.
#[inline]
pub fn fft_butterfly_gf128_zero(u: &[BinaryElem128], w: &mut [BinaryElem128]) {
    dispatch(ButterflyGf128ZeroOp { u, w });
}

/// Scalar GF(2^128) FFT butterfly (oracle / portable reference).
#[inline]
pub fn fft_butterfly_gf128_scalar(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    Portable.fft_butterfly_gf128(u, w, lambda);
}

/// Dispatched GF(2^128) Additive NTT butterfly: `u[i] ^= lambda * w[i]; w[i] ^= u[i]`.
#[inline]
pub fn fft_butterfly_gf128_fast(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    dispatch(ButterflyGf128Op { u, w, lambda });
}

/// Dispatched GF(2^128) Additive NTT layer for `half == 2` (`block_size == 4`).
#[inline]
pub fn fft_layer_gf128_half2(data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
    dispatch(LayerGf128Half2Op { data, twiddles });
}

/// Dispatched GF(2^128) Additive NTT layer for `half == 1` (`block_size == 2`).
#[inline]
pub fn fft_layer_gf128_half1(data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
    dispatch(LayerGf128Half1Op { data, twiddles });
}

// ============================================================================
// GF(2^32) public API (dispatched through pluggable tokens)
// ============================================================================

/// Dispatched GF(2^32) Additive NTT butterfly: `u[i] ^= lambda * w[i]; w[i] ^= u[i]`.
#[inline]
pub fn fft_butterfly_gf32(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    dispatch(ButterflyGf32Op { u, w, lambda });
}

/// Alias for [`fft_butterfly_gf32`].
#[inline]
pub fn fft_butterfly_gf32_fast(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    dispatch(ButterflyGf32Op { u, w, lambda });
}

// ============================================================================
// Explicit x86-64 tier entry points (for benchmarks & tier-comparison tests)
// ============================================================================

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[inline]
pub fn fft_butterfly_gf32_sse(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    if let Some(tok) = NativeX86Sse::new() {
        tok.execute(ButterflyGf32Op { u, w, lambda });
    } else {
        fft_butterfly_gf32_scalar(u, w, lambda);
    }
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[inline]
pub fn fft_butterfly_gf32_avx2_only(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    let tok = NativeX86V3::new().expect("CPU does not support AVX2 + VPCLMULQDQ");
    tok.execute(ButterflyGf32Op { u, w, lambda });
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[inline]
pub fn fft_butterfly_gf32_avx512_only(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    let tok = NativeX86V4::new().expect("CPU does not support AVX-512F + AVX-512BW + VPCLMULQDQ");
    tok.execute(ButterflyGf32Op { u, w, lambda });
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[inline]
pub unsafe fn fft_butterfly_gf128_sse(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    x86_sse::fft_butterfly_gf128_sse_impl(u, w, lambda);
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[inline]
pub unsafe fn fft_butterfly_gf128_avx2(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    x86_v3::fft_butterfly_gf128_avx2_impl(u, w, lambda);
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[inline]
pub unsafe fn fft_butterfly_gf128_avx512(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    x86_v4::fft_butterfly_gf128_avx512_impl(u, w, lambda);
}

// ============================================================================
// Tests: cross-backend check_consistent + Lean CrossCheck.lean vectors
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elem::{BinaryElem128, BinaryElem32};

    fn prng(mut seed: u64) -> impl FnMut() -> u128 {
        move || {
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            ((next() as u128) << 64) | (next() as u128)
        }
    }

    #[test]
    fn test_gf128_lean_crosscheck_vectors() {
        // Exact vectors from lean/VeilLigerito/CrossCheck.lean (`rustA`, `rustB`, `rustExpectedProd`)
        let a = BinaryElem128::from(0xfedc_ba98_7654_3210_0123_4567_89ab_cdefu128);
        let b = BinaryElem128::from(0x1337_c0de_4242_9999_dead_beef_cafe_babeu128);
        let expected = BinaryElem128::from(0xbdb3_e4a1_4247_7e49_0278_463c_b20b_1014u128);

        struct MulOp(BinaryElem128, BinaryElem128);
        impl<S: BinarySimd> Operation<S> for MulOp {
            type Output = BinaryElem128;
            fn portable(self, simd: S) -> BinaryElem128 {
                simd.mul_gf128(self.0, self.1)
            }
        }

        let tested = check_consistent(|| MulOp(a, b));
        assert!(tested >= 1);
        assert_eq!(dispatch(MulOp(a, b)), expected);
        assert_eq!(test_dispatch(MulOp(a, b)), expected);
    }

    #[test]
    fn test_check_consistent_all_gf128_ops() {
        let mut r = prng(0xA5A5_5A5A_1234_5678);

        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 64] {
            let a: Vec<BinaryElem128> = (0..n).map(|_| BinaryElem128::from(r())).collect();
            let b: Vec<BinaryElem128> = (0..n).map(|_| BinaryElem128::from(r())).collect();
            let lam = BinaryElem128::from(r());

            // batch_mul_gf128
            struct BatchMul(Vec<BinaryElem128>, Vec<BinaryElem128>);
            impl<S: BinarySimd> Operation<S> for BatchMul {
                type Output = Vec<BinaryElem128>;
                fn portable(self, simd: S) -> Vec<BinaryElem128> {
                    let mut out = vec![BinaryElem128::zero(); self.0.len()];
                    simd.batch_mul_gf128(&self.0, &self.1, &mut out);
                    out
                }
            }
            check_consistent(|| BatchMul(a.clone(), b.clone()));

            // axpy_gf128 (non-zero and zero scalar)
            struct Axpy(Vec<BinaryElem128>, Vec<BinaryElem128>, BinaryElem128);
            impl<S: BinarySimd> Operation<S> for Axpy {
                type Output = Vec<BinaryElem128>;
                fn portable(mut self, simd: S) -> Vec<BinaryElem128> {
                    simd.axpy_gf128(&mut self.0, &self.1, self.2);
                    self.0
                }
            }
            check_consistent(|| Axpy(a.clone(), b.clone(), lam));
            check_consistent(|| Axpy(a.clone(), b.clone(), BinaryElem128::zero()));

            // fft_butterfly_gf128 (non-zero and zero twiddle)
            struct Bfly(Vec<BinaryElem128>, Vec<BinaryElem128>, BinaryElem128);
            impl<S: BinarySimd> Operation<S> for Bfly {
                type Output = (Vec<BinaryElem128>, Vec<BinaryElem128>);
                fn portable(mut self, simd: S) -> (Vec<BinaryElem128>, Vec<BinaryElem128>) {
                    simd.fft_butterfly_gf128(&mut self.0, &mut self.1, self.2);
                    (self.0, self.1)
                }
            }
            check_consistent(|| Bfly(a.clone(), b.clone(), lam));
            check_consistent(|| Bfly(a.clone(), b.clone(), BinaryElem128::zero()));
        }

        // Specialized half2 & half1 layers
        for blocks in [1usize, 2, 3, 4, 5, 7, 8, 16] {
            let tw: Vec<BinaryElem128> = (0..blocks).map(|_| BinaryElem128::from(r())).collect();

            let data2: Vec<BinaryElem128> =
                (0..blocks * 4).map(|_| BinaryElem128::from(r())).collect();
            struct Half2(Vec<BinaryElem128>, Vec<BinaryElem128>);
            impl<S: BinarySimd> Operation<S> for Half2 {
                type Output = Vec<BinaryElem128>;
                fn portable(mut self, simd: S) -> Vec<BinaryElem128> {
                    simd.fft_layer_gf128_half2(&mut self.0, &self.1);
                    self.0
                }
            }
            check_consistent(|| Half2(data2.clone(), tw.clone()));

            let data1: Vec<BinaryElem128> =
                (0..blocks * 2).map(|_| BinaryElem128::from(r())).collect();
            struct Half1(Vec<BinaryElem128>, Vec<BinaryElem128>);
            impl<S: BinarySimd> Operation<S> for Half1 {
                type Output = Vec<BinaryElem128>;
                fn portable(mut self, simd: S) -> Vec<BinaryElem128> {
                    simd.fft_layer_gf128_half1(&mut self.0, &self.1);
                    self.0
                }
            }
            check_consistent(|| Half1(data1.clone(), tw.clone()));
        }
    }

    #[test]
    fn test_check_consistent_gf32_butterfly() {
        let mut r = prng(0xDEAD_BEEF_CAFE_BABE);
        for n in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 129] {
            let u: Vec<BinaryElem32> = (0..n).map(|_| BinaryElem32::from(r() as u32)).collect();
            let w: Vec<BinaryElem32> = (0..n).map(|_| BinaryElem32::from(r() as u32)).collect();
            let lam = BinaryElem32::from(r() as u32);

            struct Bfly32(Vec<BinaryElem32>, Vec<BinaryElem32>, BinaryElem32);
            impl<S: BinarySimd> Operation<S> for Bfly32 {
                type Output = (Vec<BinaryElem32>, Vec<BinaryElem32>);
                fn portable(mut self, simd: S) -> (Vec<BinaryElem32>, Vec<BinaryElem32>) {
                    simd.fft_butterfly_gf32(&mut self.0, &mut self.1, self.2);
                    (self.0, self.1)
                }
            }
            let tested = check_consistent(|| Bfly32(u.clone(), w.clone(), lam));
            #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
            if NativeX86V4::new().is_some() {
                assert_eq!(tested, 4, "expected Portable + SSE + AVX2 + AVX-512 on Zen4/IceLake");
            }
            #[cfg(not(all(feature = "hardware-accel", target_arch = "x86_64")))]
            assert!(tested >= 1);
        }
    }

    #[test]
    fn test_carryless_mul_consistency() {
        let mut r = prng(0x1357_9BDF_2468_ACE0);
        for _ in 0..256 {
            let a64 = BinaryPoly64::new(r() as u64);
            let b64 = BinaryPoly64::new(r() as u64);
            assert_eq!(
                carryless_mul_64(a64, b64),
                portable::carryless_mul_64_soft(a64, b64)
            );

            let a128 = BinaryPoly128::new(r());
            let b128 = BinaryPoly128::new(r());
            assert_eq!(
                carryless_mul_128(a128, b128),
                portable::carryless_mul_128_soft(a128, b128)
            );
            assert_eq!(
                carryless_mul_128_full(a128, b128),
                portable::carryless_mul_128_full_soft(a128, b128)
            );
        }
    }
}
