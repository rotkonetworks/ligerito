//! Native x86-64 AVX2 + VPCLMULQDQ backend (`NativeX86V3`).
//!
//! Runtime-detected under `std` via `is_x86_feature_detected!`; compile-time checked under `no_std`.
//! Processes 2 × GF(2^128) elements per 256-bit YMM register (2× unrolled = 4/iter) and
//! 4 × GF(2^32) elements per YMM iteration with full in-register reduction.

#![cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]

use core::arch::x86_64::*;

use crate::elem::{BinaryElem128, BinaryElem32};
use crate::BinaryFieldElement;

use super::core::{BinarySimd, Operation, X86V3};
use super::x86_sse::{
    fft_butterfly_gf128_sse_impl, fft_butterfly_gf32_sse_impl, fft_layer_gf128_half1_sse_impl,
    fft_layer_gf128_half2_sse_impl, mul_gf128_sse_impl,
};

/// Zero-sized execution token proving AVX2 + VPCLMULQDQ + PCLMULQDQ + SSE4.1 support.
#[derive(Clone, Copy, Debug)]
pub struct NativeX86V3(());

impl NativeX86V3 {
    /// Returns a token if AVX2 + VPCLMULQDQ are available on this CPU.
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("vpclmulqdq")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "avx2")
            && cfg!(target_feature = "vpclmulqdq")
            && cfg!(target_feature = "pclmulqdq")
            && cfg!(target_feature = "sse4.1");
        ok.then_some(Self(()))
    }

    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
    unsafe fn execute_inner<O: Operation<Self>>(self, op: O) -> O::Output {
        op.x86_v3(self)
    }
}

impl X86V3 for NativeX86V3 {}

impl BinarySimd for NativeX86V3 {
    const NAME: &'static str = "x86-v3 (AVX2+VPCLMULQDQ)";
    const GF128_LANES: usize = 2;
    const GF32_LANES: usize = 8;

    #[inline(always)]
    fn execute<O: Operation<Self>>(self, op: O) -> O::Output {
        unsafe { self.execute_inner(op) }
    }

    #[inline(always)]
    fn mul_gf128(self, a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
        unsafe { mul_gf128_sse_impl(a, b) }
    }

    #[inline(always)]
    fn batch_mul_gf128(
        self,
        a: &[BinaryElem128],
        b: &[BinaryElem128],
        out: &mut [BinaryElem128],
    ) {
        unsafe { batch_mul_gf128_avx2_impl(a, b, out) }
    }

    #[inline(always)]
    fn axpy_gf128(
        self,
        dst: &mut [BinaryElem128],
        src: &[BinaryElem128],
        scalar: BinaryElem128,
    ) {
        unsafe { axpy_gf128_avx2_impl(dst, src, scalar) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]) {
        unsafe { butterfly_gf128_zero_avx2_impl(u, w) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128(
        self,
        u: &mut [BinaryElem128],
        w: &mut [BinaryElem128],
        lambda: BinaryElem128,
    ) {
        unsafe { fft_butterfly_gf128_avx2_impl(u, w, lambda) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half2(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half2_avx2_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half1_avx2_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_butterfly_gf32(
        self,
        u: &mut [BinaryElem32],
        w: &mut [BinaryElem32],
        lambda: BinaryElem32,
    ) {
        unsafe { fft_butterfly_gf32_avx2_impl(u, w, lambda) }
    }
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn ghash_mul_ymm(a: __m256i, b: __m256i, poly: __m256i) -> __m256i {
    let d0 = _mm256_clmulepi64_epi128(a, b, 0x00);
    let d2 = _mm256_clmulepi64_epi128(a, b, 0x11);
    let t1a = _mm256_clmulepi64_epi128(a, b, 0x01);
    let t1b = _mm256_clmulepi64_epi128(a, b, 0x10);
    let t1 = _mm256_xor_si256(t1a, t1b);
    let t1 = _mm256_xor_si256(
        _mm256_xor_si256(t1, _mm256_bslli_epi128(d2, 8)),
        _mm256_clmulepi64_epi128(d2, poly, 0x01),
    );
    _mm256_xor_si256(
        _mm256_xor_si256(d0, _mm256_bslli_epi128(t1, 8)),
        _mm256_clmulepi64_epi128(t1, poly, 0x01),
    )
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq")]
pub(crate) unsafe fn ghash_mul_ymm_karatsuba(
    a: __m256i,
    b: __m256i,
    b_xor: __m256i,
    poly: __m256i,
) -> __m256i {
    let a_xor = _mm256_xor_si256(a, _mm256_shuffle_epi32(a, 0x4E));
    let d0 = _mm256_clmulepi64_epi128(a, b, 0x00);
    let d2 = _mm256_clmulepi64_epi128(a, b, 0x11);
    let dm = _mm256_clmulepi64_epi128(a_xor, b_xor, 0x00);
    let t1 = _mm256_xor_si256(dm, _mm256_xor_si256(d0, d2));
    let t1 = _mm256_xor_si256(
        _mm256_xor_si256(t1, _mm256_bslli_epi128(d2, 8)),
        _mm256_clmulepi64_epi128(d2, poly, 0x01),
    );
    _mm256_xor_si256(
        _mm256_xor_si256(d0, _mm256_bslli_epi128(t1, 8)),
        _mm256_clmulepi64_epi128(t1, poly, 0x01),
    )
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub(crate) unsafe fn batch_mul_gf128_avx2_impl(
    a: &[BinaryElem128],
    b: &[BinaryElem128],
    out: &mut [BinaryElem128],
) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let n = a.len();
    let ap = a.as_ptr() as *const u8;
    let bp = b.as_ptr() as *const u8;
    let op = out.as_mut_ptr() as *mut u8;
    let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
    let mut i = 0usize;
    while i + 8 <= n {
        if i + 24 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(ap.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(bp.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(ap.add(pf + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(bp.add(pf + 64) as *const i8);
        }
        let off = i * 16;
        let a0 = _mm256_loadu_si256(ap.add(off) as *const __m256i);
        let b0 = _mm256_loadu_si256(bp.add(off) as *const __m256i);
        let a1 = _mm256_loadu_si256(ap.add(off + 32) as *const __m256i);
        let b1 = _mm256_loadu_si256(bp.add(off + 32) as *const __m256i);
        let a2 = _mm256_loadu_si256(ap.add(off + 64) as *const __m256i);
        let b2 = _mm256_loadu_si256(bp.add(off + 64) as *const __m256i);
        let a3 = _mm256_loadu_si256(ap.add(off + 96) as *const __m256i);
        let b3 = _mm256_loadu_si256(bp.add(off + 96) as *const __m256i);
        let r0 = ghash_mul_ymm(a0, b0, poly);
        let r1 = ghash_mul_ymm(a1, b1, poly);
        let r2 = ghash_mul_ymm(a2, b2, poly);
        let r3 = ghash_mul_ymm(a3, b3, poly);
        _mm256_storeu_si256(op.add(off) as *mut __m256i, r0);
        _mm256_storeu_si256(op.add(off + 32) as *mut __m256i, r1);
        _mm256_storeu_si256(op.add(off + 64) as *mut __m256i, r2);
        _mm256_storeu_si256(op.add(off + 96) as *mut __m256i, r3);
        i += 8;
    }
    while i + 2 <= n {
        let off = i * 16;
        let va = _mm256_loadu_si256(ap.add(off) as *const __m256i);
        let vb = _mm256_loadu_si256(bp.add(off) as *const __m256i);
        let vr = ghash_mul_ymm(va, vb, poly);
        _mm256_storeu_si256(op.add(off) as *mut __m256i, vr);
        i += 2;
    }
    while i < n {
        out[i] = mul_gf128_sse_impl(a[i], b[i]);
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub(crate) unsafe fn axpy_gf128_avx2_impl(
    dst: &mut [BinaryElem128],
    src: &[BinaryElem128],
    scalar: BinaryElem128,
) {
    debug_assert_eq!(dst.len(), src.len());
    let lv = scalar.poly().value();
    if lv == 0 {
        return;
    }
    let n = dst.len();
    let dp = dst.as_mut_ptr() as *mut u8;
    let sp = src.as_ptr() as *const u8;
    let lam128 = _mm_loadu_si128(&lv as *const u128 as *const __m128i);
    let lam = _mm256_broadcastsi128_si256(lam128);
    let lam_xor = _mm256_xor_si256(lam, _mm256_shuffle_epi32(lam, 0x4E));
    let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
    let mut i = 0usize;
    while i + 8 <= n {
        if i + 24 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(sp.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(dp.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(sp.add(pf + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(dp.add(pf + 64) as *const i8);
        }
        let off = i * 16;
        let s0 = _mm256_loadu_si256(sp.add(off) as *const __m256i);
        let s1 = _mm256_loadu_si256(sp.add(off + 32) as *const __m256i);
        let s2 = _mm256_loadu_si256(sp.add(off + 64) as *const __m256i);
        let s3 = _mm256_loadu_si256(sp.add(off + 96) as *const __m256i);
        let p0 = ghash_mul_ymm_karatsuba(s0, lam, lam_xor, poly);
        let p1 = ghash_mul_ymm_karatsuba(s1, lam, lam_xor, poly);
        let p2 = ghash_mul_ymm_karatsuba(s2, lam, lam_xor, poly);
        let p3 = ghash_mul_ymm_karatsuba(s3, lam, lam_xor, poly);
        let d0 = _mm256_loadu_si256(dp.add(off) as *const __m256i);
        let d1 = _mm256_loadu_si256(dp.add(off + 32) as *const __m256i);
        let d2 = _mm256_loadu_si256(dp.add(off + 64) as *const __m256i);
        let d3 = _mm256_loadu_si256(dp.add(off + 96) as *const __m256i);
        _mm256_storeu_si256(dp.add(off) as *mut __m256i, _mm256_xor_si256(d0, p0));
        _mm256_storeu_si256(dp.add(off + 32) as *mut __m256i, _mm256_xor_si256(d1, p1));
        _mm256_storeu_si256(dp.add(off + 64) as *mut __m256i, _mm256_xor_si256(d2, p2));
        _mm256_storeu_si256(dp.add(off + 96) as *mut __m256i, _mm256_xor_si256(d3, p3));
        i += 8;
    }
    while i + 2 <= n {
        let off = i * 16;
        let vs = _mm256_loadu_si256(sp.add(off) as *const __m256i);
        let vd = _mm256_loadu_si256(dp.add(off) as *const __m256i);
        let prod = ghash_mul_ymm_karatsuba(vs, lam, lam_xor, poly);
        _mm256_storeu_si256(dp.add(off) as *mut __m256i, _mm256_xor_si256(vd, prod));
        i += 2;
    }
    while i < n {
        dst[i] = dst[i].add(&mul_gf128_sse_impl(src[i], scalar));
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn butterfly_gf128_zero_avx2_impl(
    u: &[BinaryElem128],
    w: &mut [BinaryElem128],
) {
    debug_assert_eq!(u.len(), w.len());
    let n = u.len();
    let up = u.as_ptr() as *const u8;
    let wp = w.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i + 8 <= n {
        let off = i * 16;
        let u0 = _mm256_loadu_si256(up.add(off) as *const __m256i);
        let w0 = _mm256_loadu_si256(wp.add(off) as *const __m256i);
        let u1 = _mm256_loadu_si256(up.add(off + 32) as *const __m256i);
        let w1 = _mm256_loadu_si256(wp.add(off + 32) as *const __m256i);
        let u2 = _mm256_loadu_si256(up.add(off + 64) as *const __m256i);
        let w2 = _mm256_loadu_si256(wp.add(off + 64) as *const __m256i);
        let u3 = _mm256_loadu_si256(up.add(off + 96) as *const __m256i);
        let w3 = _mm256_loadu_si256(wp.add(off + 96) as *const __m256i);
        _mm256_storeu_si256(wp.add(off) as *mut __m256i, _mm256_xor_si256(w0, u0));
        _mm256_storeu_si256(wp.add(off + 32) as *mut __m256i, _mm256_xor_si256(w1, u1));
        _mm256_storeu_si256(wp.add(off + 64) as *mut __m256i, _mm256_xor_si256(w2, u2));
        _mm256_storeu_si256(wp.add(off + 96) as *mut __m256i, _mm256_xor_si256(w3, u3));
        i += 8;
    }
    while i + 2 <= n {
        let off = i * 16;
        let vu = _mm256_loadu_si256(up.add(off) as *const __m256i);
        let vw = _mm256_loadu_si256(wp.add(off) as *const __m256i);
        _mm256_storeu_si256(wp.add(off) as *mut __m256i, _mm256_xor_si256(vw, vu));
        i += 2;
    }
    while i < n {
        w[i] = w[i].add(&u[i]);
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub unsafe fn fft_butterfly_gf128_avx2_impl(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    debug_assert_eq!(u.len(), w.len());
    let n = u.len();
    let lv = lambda.poly().value();
    if lv == 0 {
        butterfly_gf128_zero_avx2_impl(u, w);
        return;
    }
    if n < 2 {
        fft_butterfly_gf128_sse_impl(u, w, lambda);
        return;
    }
    let up = u.as_mut_ptr() as *mut u8;
    let wp = w.as_mut_ptr() as *mut u8;
    let lam128 = _mm_loadu_si128(&lv as *const u128 as *const __m128i);
    let lam = _mm256_broadcastsi128_si256(lam128);
    let lam_xor = _mm256_xor_si256(lam, _mm256_shuffle_epi32(lam, 0x4E));
    let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);

    let mut i = 0usize;
    while i + 8 <= n {
        if i + 24 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(up.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(wp.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(up.add(pf + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(wp.add(pf + 64) as *const i8);
        }
        let o0 = i * 16;
        let w0 = _mm256_loadu_si256(wp.add(o0) as *const __m256i);
        let w1 = _mm256_loadu_si256(wp.add(o0 + 32) as *const __m256i);
        let w2 = _mm256_loadu_si256(wp.add(o0 + 64) as *const __m256i);
        let w3 = _mm256_loadu_si256(wp.add(o0 + 96) as *const __m256i);
        let p0 = ghash_mul_ymm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_ymm_karatsuba(w1, lam, lam_xor, poly);
        let p2 = ghash_mul_ymm_karatsuba(w2, lam, lam_xor, poly);
        let p3 = ghash_mul_ymm_karatsuba(w3, lam, lam_xor, poly);
        let u0 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o0) as *const __m256i), p0);
        let u1 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o0 + 32) as *const __m256i), p1);
        let u2 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o0 + 64) as *const __m256i), p2);
        let u3 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o0 + 96) as *const __m256i), p3);
        _mm256_storeu_si256(up.add(o0) as *mut __m256i, u0);
        _mm256_storeu_si256(up.add(o0 + 32) as *mut __m256i, u1);
        _mm256_storeu_si256(up.add(o0 + 64) as *mut __m256i, u2);
        _mm256_storeu_si256(up.add(o0 + 96) as *mut __m256i, u3);
        _mm256_storeu_si256(wp.add(o0) as *mut __m256i, _mm256_xor_si256(w0, u0));
        _mm256_storeu_si256(wp.add(o0 + 32) as *mut __m256i, _mm256_xor_si256(w1, u1));
        _mm256_storeu_si256(wp.add(o0 + 64) as *mut __m256i, _mm256_xor_si256(w2, u2));
        _mm256_storeu_si256(wp.add(o0 + 96) as *mut __m256i, _mm256_xor_si256(w3, u3));
        i += 8;
    }
    while i + 4 <= n {
        let o0 = i * 16;
        let o1 = (i + 2) * 16;
        let w0 = _mm256_loadu_si256(wp.add(o0) as *const __m256i);
        let w1 = _mm256_loadu_si256(wp.add(o1) as *const __m256i);
        let p0 = ghash_mul_ymm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_ymm_karatsuba(w1, lam, lam_xor, poly);
        let u0 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o0) as *const __m256i), p0);
        let u1 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o1) as *const __m256i), p1);
        _mm256_storeu_si256(up.add(o0) as *mut __m256i, u0);
        _mm256_storeu_si256(up.add(o1) as *mut __m256i, u1);
        _mm256_storeu_si256(wp.add(o0) as *mut __m256i, _mm256_xor_si256(w0, u0));
        _mm256_storeu_si256(wp.add(o1) as *mut __m256i, _mm256_xor_si256(w1, u1));
        i += 4;
    }
    while i + 2 <= n {
        let o0 = i * 16;
        let w0 = _mm256_loadu_si256(wp.add(o0) as *const __m256i);
        let p0 = ghash_mul_ymm_karatsuba(w0, lam, lam_xor, poly);
        let u0 = _mm256_xor_si256(_mm256_loadu_si256(up.add(o0) as *const __m256i), p0);
        _mm256_storeu_si256(up.add(o0) as *mut __m256i, u0);
        _mm256_storeu_si256(wp.add(o0) as *mut __m256i, _mm256_xor_si256(w0, u0));
        i += 2;
    }
    if i < n {
        fft_butterfly_gf128_sse_impl(&mut u[i..], &mut w[i..], lambda);
    }
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub(crate) unsafe fn fft_layer_gf128_half2_avx2_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    let dp = data.as_mut_ptr() as *mut u8;
    let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
    for (b, &tw) in twiddles.iter().enumerate() {
        let off = b * 64;
        let tv = tw.poly().value();
        let lam128 = _mm_loadu_si128(&tv as *const u128 as *const __m128i);
        let lam = _mm256_broadcastsi128_si256(lam128);
        let lam_xor = _mm256_xor_si256(lam, _mm256_shuffle_epi32(lam, 0x4E));
        let top = _mm256_loadu_si256(dp.add(off) as *const __m256i);
        let bot = _mm256_loadu_si256(dp.add(off + 32) as *const __m256i);
        let prod = ghash_mul_ymm_karatsuba(bot, lam, lam_xor, poly);
        let ntop = _mm256_xor_si256(top, prod);
        let nbot = _mm256_xor_si256(bot, ntop);
        _mm256_storeu_si256(dp.add(off) as *mut __m256i, ntop);
        _mm256_storeu_si256(dp.add(off + 32) as *mut __m256i, nbot);
    }
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub(crate) unsafe fn fft_layer_gf128_half1_avx2_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    let num_blocks = twiddles.len();
    let dp = data.as_mut_ptr() as *mut u8;
    let tp = twiddles.as_ptr() as *const u8;
    let poly = _mm256_set_epi64x(0, 0x87, 0, 0x87);
    let mut b = 0usize;
    while b + 2 <= num_blocks {
        let o0 = b * 32;
        let o1 = (b + 1) * 32;
        let v0 = _mm256_loadu_si256(dp.add(o0) as *const __m256i); // [t0, b0]
        let v1 = _mm256_loadu_si256(dp.add(o1) as *const __m256i); // [t1, b1]
        let tops = _mm256_permute2x128_si256(v0, v1, 0x20); // [t0, t1]
        let bots = _mm256_permute2x128_si256(v0, v1, 0x31); // [b0, b1]
        let tw2 = _mm256_loadu_si256(tp.add(b * 16) as *const __m256i);
        let prod = ghash_mul_ymm(bots, tw2, poly);
        let ntops = _mm256_xor_si256(tops, prod);
        let nbots = _mm256_xor_si256(bots, ntops);
        let out0 = _mm256_permute2x128_si256(ntops, nbots, 0x20); // [nt0, nb0]
        let out1 = _mm256_permute2x128_si256(ntops, nbots, 0x31); // [nt1, nb1]
        _mm256_storeu_si256(dp.add(o0) as *mut __m256i, out0);
        _mm256_storeu_si256(dp.add(o1) as *mut __m256i, out1);
        b += 2;
    }
    if b < num_blocks {
        fft_layer_gf128_half1_sse_impl(&mut data[b * 2..], &twiddles[b..]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce_gf32_lanes_256(p: __m256i) -> __m256i {
    let hi = _mm256_srli_epi64(p, 32);
    let tmp = _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_xor_si256(hi, _mm256_srli_epi64(hi, 17)),
            _mm256_xor_si256(_mm256_srli_epi64(hi, 23), _mm256_srli_epi64(hi, 25)),
        ),
        _mm256_xor_si256(_mm256_srli_epi64(hi, 28), _mm256_srli_epi64(hi, 29)),
    );
    _mm256_xor_si256(
        _mm256_xor_si256(
            _mm256_xor_si256(p, tmp),
            _mm256_xor_si256(_mm256_slli_epi64(tmp, 3), _mm256_slli_epi64(tmp, 4)),
        ),
        _mm256_xor_si256(
            _mm256_xor_si256(_mm256_slli_epi64(tmp, 7), _mm256_slli_epi64(tmp, 9)),
            _mm256_slli_epi64(tmp, 15),
        ),
    )
}

#[inline]
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
pub unsafe fn fft_butterfly_gf32_avx2_impl(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    assert_eq!(u.len(), w.len());
    let n = u.len();
    if n < 8 {
        fft_butterfly_gf32_sse_impl(u, w, lambda);
        return;
    }
    let up = u.as_mut_ptr() as *mut u32;
    let wp = w.as_mut_ptr() as *mut u32;
    let lam = _mm256_set1_epi64x(lambda.poly().value() as i64);

    #[inline]
    #[target_feature(enable = "avx2,vpclmulqdq")]
    unsafe fn products4(lam: __m256i, w4: __m128i) -> __m128i {
        let wl = _mm256_cvtepu32_epi64(w4); // [w0, w1 | w2, w3]
        let even = _mm256_clmulepi64_epi128(lam, wl, 0x00); // [p0, _ | p2, _]
        let odd = _mm256_clmulepi64_epi128(lam, wl, 0x10); // [p1, _ | p3, _]
        let p = _mm256_or_si256(even, _mm256_bslli_epi128(odd, 8)); // [p0, p1 | p2, p3]
        let r = reduce_gf32_lanes_256(p);
        let lo = _mm256_castsi256_si128(r);
        let hi = _mm256_extracti128_si256(r, 1);
        _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
            _mm_castsi128_ps(lo),
            _mm_castsi128_ps(hi),
        ))
    }

    let mut i = 0usize;
    while i + 8 <= n {
        let wa = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let wb = _mm_loadu_si128(wp.add(i + 4) as *const __m128i);
        let pa = products4(lam, wa);
        let pb = products4(lam, wb);
        let ua = _mm_xor_si128(_mm_loadu_si128(up.add(i) as *const __m128i), pa);
        let ub = _mm_xor_si128(_mm_loadu_si128(up.add(i + 4) as *const __m128i), pb);
        _mm_storeu_si128(up.add(i) as *mut __m128i, ua);
        _mm_storeu_si128(up.add(i + 4) as *mut __m128i, ub);
        _mm_storeu_si128(wp.add(i) as *mut __m128i, _mm_xor_si128(wa, ua));
        _mm_storeu_si128(wp.add(i + 4) as *mut __m128i, _mm_xor_si128(wb, ub));
        i += 8;
    }
    if i < n {
        fft_butterfly_gf32_sse_impl(&mut u[i..], &mut w[i..], lambda);
    }
}
