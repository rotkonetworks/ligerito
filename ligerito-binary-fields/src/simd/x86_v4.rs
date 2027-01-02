//! Native x86-64 AVX-512F + AVX-512BW + VPCLMULQDQ backend (`NativeX86V4`).
//!
//! Targets Intel Ice Lake+ and AMD Zen 4+. Runtime-detected under `std` via
//! `is_x86_feature_detected!`; compile-time checked under `no_std`.
//! Processes 4 × GF(2^128) elements per ZMM (2× unrolled = 8/iter) using 5-VPCLMULQDQ
//! Karatsuba + `VPTERNLOGQ` GHASH reduction, specialized `half=1`/`half=2` layers, and
//! 16 × GF(2^32) elements per iteration.

#![cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]

use core::arch::x86_64::*;

use crate::elem::{BinaryElem128, BinaryElem32};
use crate::BinaryFieldElement;

use super::core::{BinarySimd, Operation, X86V4};
use super::x86_sse::{fft_butterfly_gf32_sse_impl, mul_gf128_sse_impl};
use super::x86_v3::fft_butterfly_gf128_avx2_impl;

/// Zero-sized execution token proving AVX-512F + AVX-512BW + VPCLMULQDQ + AVX2 + PCLMULQDQ + SSE4.1.
#[derive(Clone, Copy, Debug)]
pub struct NativeX86V4(());

impl NativeX86V4 {
    /// Returns a token if AVX-512F + AVX-512BW + VPCLMULQDQ are available on this CPU.
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("vpclmulqdq")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "avx512f")
            && cfg!(target_feature = "avx512bw")
            && cfg!(target_feature = "vpclmulqdq")
            && cfg!(target_feature = "avx2")
            && cfg!(target_feature = "pclmulqdq")
            && cfg!(target_feature = "sse4.1");
        ok.then_some(Self(()))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
    unsafe fn execute_inner<O: Operation<Self>>(self, op: O) -> O::Output {
        op.x86_v4(self)
    }
}

impl X86V4 for NativeX86V4 {}

impl BinarySimd for NativeX86V4 {
    const NAME: &'static str = "x86-v4 (AVX-512+VPCLMULQDQ)";
    const GF128_LANES: usize = 4;
    const GF32_LANES: usize = 16;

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
        unsafe { batch_mul_gf128_avx512_impl(a, b, out) }
    }

    #[inline(always)]
    fn axpy_gf128(
        self,
        dst: &mut [BinaryElem128],
        src: &[BinaryElem128],
        scalar: BinaryElem128,
    ) {
        unsafe { axpy_gf128_avx512_impl(dst, src, scalar) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]) {
        unsafe { butterfly_gf128_zero_avx512_impl(u, w) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128(
        self,
        u: &mut [BinaryElem128],
        w: &mut [BinaryElem128],
        lambda: BinaryElem128,
    ) {
        unsafe { fft_butterfly_gf128_avx512_impl(u, w, lambda) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half2(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half2_avx512_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half1_avx512_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_butterfly_gf32(
        self,
        u: &mut [BinaryElem32],
        w: &mut [BinaryElem32],
        lambda: BinaryElem32,
    ) {
        unsafe { fft_butterfly_gf32_avx512_impl(u, w, lambda) }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq")]
unsafe fn ghash_mul_zmm(a: __m512i, b: __m512i, poly: __m512i) -> __m512i {
    let d0 = _mm512_clmulepi64_epi128(a, b, 0x00);
    let d2 = _mm512_clmulepi64_epi128(a, b, 0x11);
    let t1a = _mm512_clmulepi64_epi128(a, b, 0x01);
    let t1b = _mm512_clmulepi64_epi128(a, b, 0x10);
    let t1 = _mm512_xor_si512(t1a, t1b);
    let t1 = _mm512_ternarylogic_epi64(
        t1,
        _mm512_bslli_epi128(d2, 8),
        _mm512_clmulepi64_epi128(d2, poly, 0x01),
        0x96,
    );
    _mm512_ternarylogic_epi64(
        d0,
        _mm512_bslli_epi128(t1, 8),
        _mm512_clmulepi64_epi128(t1, poly, 0x01),
        0x96,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq")]
unsafe fn ghash_mul_zmm_karatsuba(
    a: __m512i,
    b: __m512i,
    b_xor: __m512i,
    poly: __m512i,
) -> __m512i {
    let a_xor = _mm512_xor_si512(a, _mm512_shuffle_epi32(a, 0x4E));
    let d0 = _mm512_clmulepi64_epi128(a, b, 0x00);
    let d2 = _mm512_clmulepi64_epi128(a, b, 0x11);
    let dm = _mm512_clmulepi64_epi128(a_xor, b_xor, 0x00);
    let t1 = _mm512_ternarylogic_epi64(dm, d0, d2, 0x96);
    let t1 = _mm512_ternarylogic_epi64(
        t1,
        _mm512_bslli_epi128(d2, 8),
        _mm512_clmulepi64_epi128(d2, poly, 0x01),
        0x96,
    );
    _mm512_ternarylogic_epi64(
        d0,
        _mm512_bslli_epi128(t1, 8),
        _mm512_clmulepi64_epi128(t1, poly, 0x01),
        0x96,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
pub(crate) unsafe fn batch_mul_gf128_avx512_impl(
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
    let poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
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
        let a0 = _mm512_loadu_si512(ap.add(off) as *const _);
        let b0 = _mm512_loadu_si512(bp.add(off) as *const _);
        let a1 = _mm512_loadu_si512(ap.add(off + 64) as *const _);
        let b1 = _mm512_loadu_si512(bp.add(off + 64) as *const _);
        let r0 = ghash_mul_zmm(a0, b0, poly);
        let r1 = ghash_mul_zmm(a1, b1, poly);
        _mm512_storeu_si512(op.add(off) as *mut _, r0);
        _mm512_storeu_si512(op.add(off + 64) as *mut _, r1);
        i += 8;
    }
    while i + 4 <= n {
        let off = i * 16;
        let va = _mm512_loadu_si512(ap.add(off) as *const _);
        let vb = _mm512_loadu_si512(bp.add(off) as *const _);
        let vr = ghash_mul_zmm(va, vb, poly);
        _mm512_storeu_si512(op.add(off) as *mut _, vr);
        i += 4;
    }
    while i < n {
        out[i] = mul_gf128_sse_impl(a[i], b[i]);
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
pub(crate) unsafe fn axpy_gf128_avx512_impl(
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
    let lam = _mm512_broadcast_i32x4(lam128);
    let lam_xor = _mm512_xor_si512(lam, _mm512_shuffle_epi32(lam, 0x4E));
    let poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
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
        let s0 = _mm512_loadu_si512(sp.add(off) as *const _);
        let s1 = _mm512_loadu_si512(sp.add(off + 64) as *const _);
        let p0 = ghash_mul_zmm_karatsuba(s0, lam, lam_xor, poly);
        let p1 = ghash_mul_zmm_karatsuba(s1, lam, lam_xor, poly);
        let d0 = _mm512_loadu_si512(dp.add(off) as *const _);
        let d1 = _mm512_loadu_si512(dp.add(off + 64) as *const _);
        _mm512_storeu_si512(dp.add(off) as *mut _, _mm512_xor_si512(d0, p0));
        _mm512_storeu_si512(dp.add(off + 64) as *mut _, _mm512_xor_si512(d1, p1));
        i += 8;
    }
    while i + 4 <= n {
        let off = i * 16;
        let vs = _mm512_loadu_si512(sp.add(off) as *const _);
        let vd = _mm512_loadu_si512(dp.add(off) as *const _);
        let prod = ghash_mul_zmm_karatsuba(vs, lam, lam_xor, poly);
        _mm512_storeu_si512(dp.add(off) as *mut _, _mm512_xor_si512(vd, prod));
        i += 4;
    }
    while i < n {
        dst[i] = dst[i].add(&mul_gf128_sse_impl(src[i], scalar));
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn butterfly_gf128_zero_avx512_impl(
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
        let u0 = _mm512_loadu_si512(up.add(off) as *const _);
        let w0 = _mm512_loadu_si512(wp.add(off) as *const _);
        let u1 = _mm512_loadu_si512(up.add(off + 64) as *const _);
        let w1 = _mm512_loadu_si512(wp.add(off + 64) as *const _);
        _mm512_storeu_si512(wp.add(off) as *mut _, _mm512_xor_si512(w0, u0));
        _mm512_storeu_si512(wp.add(off + 64) as *mut _, _mm512_xor_si512(w1, u1));
        i += 8;
    }
    while i + 4 <= n {
        let off = i * 16;
        let vu = _mm512_loadu_si512(up.add(off) as *const _);
        let vw = _mm512_loadu_si512(wp.add(off) as *const _);
        _mm512_storeu_si512(wp.add(off) as *mut _, _mm512_xor_si512(vw, vu));
        i += 4;
    }
    while i < n {
        w[i] = w[i].add(&u[i]);
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
pub unsafe fn fft_butterfly_gf128_avx512_impl(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    debug_assert_eq!(u.len(), w.len());
    let n = u.len();
    let lv = lambda.poly().value();
    if lv == 0 {
        butterfly_gf128_zero_avx512_impl(u, w);
        return;
    }
    if n < 4 {
        fft_butterfly_gf128_avx2_impl(u, w, lambda);
        return;
    }
    let up = u.as_mut_ptr() as *mut u8;
    let wp = w.as_mut_ptr() as *mut u8;
    let lam128 = _mm_loadu_si128(&lv as *const u128 as *const __m128i);
    let lam = _mm512_broadcast_i32x4(lam128);
    let lam_xor = _mm512_xor_si512(lam, _mm512_shuffle_epi32(lam, 0x4E));
    let poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);

    let mut i = 0usize;
    while i + 16 <= n {
        if i + 24 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(up.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(wp.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(up.add(pf + 64) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(wp.add(pf + 64) as *const i8);
        }
        let o0 = i * 16;
        let w0 = _mm512_loadu_si512(wp.add(o0) as *const _);
        let w1 = _mm512_loadu_si512(wp.add(o0 + 64) as *const _);
        let w2 = _mm512_loadu_si512(wp.add(o0 + 128) as *const _);
        let w3 = _mm512_loadu_si512(wp.add(o0 + 192) as *const _);
        let p0 = ghash_mul_zmm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_zmm_karatsuba(w1, lam, lam_xor, poly);
        let p2 = ghash_mul_zmm_karatsuba(w2, lam, lam_xor, poly);
        let p3 = ghash_mul_zmm_karatsuba(w3, lam, lam_xor, poly);
        let u0 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o0) as *const _), p0);
        let u1 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o0 + 64) as *const _), p1);
        let u2 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o0 + 128) as *const _), p2);
        let u3 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o0 + 192) as *const _), p3);
        _mm512_storeu_si512(up.add(o0) as *mut _, u0);
        _mm512_storeu_si512(up.add(o0 + 64) as *mut _, u1);
        _mm512_storeu_si512(up.add(o0 + 128) as *mut _, u2);
        _mm512_storeu_si512(up.add(o0 + 192) as *mut _, u3);
        _mm512_storeu_si512(wp.add(o0) as *mut _, _mm512_xor_si512(w0, u0));
        _mm512_storeu_si512(wp.add(o0 + 64) as *mut _, _mm512_xor_si512(w1, u1));
        _mm512_storeu_si512(wp.add(o0 + 128) as *mut _, _mm512_xor_si512(w2, u2));
        _mm512_storeu_si512(wp.add(o0 + 192) as *mut _, _mm512_xor_si512(w3, u3));
        i += 16;
    }
    while i + 8 <= n {
        let o0 = i * 16;
        let o1 = (i + 4) * 16;
        let w0 = _mm512_loadu_si512(wp.add(o0) as *const _);
        let w1 = _mm512_loadu_si512(wp.add(o1) as *const _);
        let p0 = ghash_mul_zmm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_zmm_karatsuba(w1, lam, lam_xor, poly);
        let u0 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o0) as *const _), p0);
        let u1 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o1) as *const _), p1);
        _mm512_storeu_si512(up.add(o0) as *mut _, u0);
        _mm512_storeu_si512(up.add(o1) as *mut _, u1);
        _mm512_storeu_si512(wp.add(o0) as *mut _, _mm512_xor_si512(w0, u0));
        _mm512_storeu_si512(wp.add(o1) as *mut _, _mm512_xor_si512(w1, u1));
        i += 8;
    }
    while i + 4 <= n {
        let o0 = i * 16;
        let w0 = _mm512_loadu_si512(wp.add(o0) as *const _);
        let p0 = ghash_mul_zmm_karatsuba(w0, lam, lam_xor, poly);
        let u0 = _mm512_xor_si512(_mm512_loadu_si512(up.add(o0) as *const _), p0);
        _mm512_storeu_si512(up.add(o0) as *mut _, u0);
        _mm512_storeu_si512(wp.add(o0) as *mut _, _mm512_xor_si512(w0, u0));
        i += 4;
    }
    if i < n {
        fft_butterfly_gf128_avx2_impl(&mut u[i..], &mut w[i..], lambda);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
pub(crate) unsafe fn fft_layer_gf128_half2_avx512_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    let num_blocks = twiddles.len();
    debug_assert_eq!(data.len(), num_blocks * 4);
    let dp = data.as_mut_ptr() as *mut u8;
    let tp = twiddles.as_ptr() as *const u8;
    let poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
    let mut b = 0usize;
    while b + 2 <= num_blocks {
        let o0 = b * 64;
        let o1 = (b + 1) * 64;
        let v0 = _mm512_loadu_si512(dp.add(o0) as *const _);
        let v1 = _mm512_loadu_si512(dp.add(o1) as *const _);
        let tops = _mm512_shuffle_i64x2(v0, v1, 0x44);
        let bots = _mm512_shuffle_i64x2(v0, v1, 0xEE);
        let tw01 = _mm256_loadu_si256(tp.add(b * 16) as *const __m256i);
        let tw01_z = _mm512_castsi256_si512(tw01);
        let tw4 = _mm512_shuffle_i64x2(tw01_z, tw01_z, 0x50);
        let prod = ghash_mul_zmm(bots, tw4, poly);
        let ntops = _mm512_xor_si512(tops, prod);
        let nbots = _mm512_xor_si512(bots, ntops);
        let out0 = _mm512_shuffle_i64x2(ntops, nbots, 0x44);
        let out1 = _mm512_shuffle_i64x2(ntops, nbots, 0xEE);
        _mm512_storeu_si512(dp.add(o0) as *mut _, out0);
        _mm512_storeu_si512(dp.add(o1) as *mut _, out1);
        b += 2;
    }
    while b < num_blocks {
        let off = b * 4;
        let tw = twiddles[b];
        for i in 0..2 {
            let u = data[off + i].add(&mul_gf128_sse_impl(data[off + 2 + i], tw));
            data[off + i] = u;
            data[off + 2 + i] = data[off + 2 + i].add(&u);
        }
        b += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
pub(crate) unsafe fn fft_layer_gf128_half1_avx512_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    let num_blocks = twiddles.len();
    debug_assert_eq!(data.len(), num_blocks * 2);
    let dp = data.as_mut_ptr() as *mut u8;
    let tp = twiddles.as_ptr() as *const u8;
    let poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
    let idx0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
    let idx1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    let mut b = 0usize;
    while b + 4 <= num_blocks {
        let o0 = b * 32;
        let o1 = (b + 2) * 32;
        let v0 = _mm512_loadu_si512(dp.add(o0) as *const _);
        let v1 = _mm512_loadu_si512(dp.add(o1) as *const _);
        let tops = _mm512_shuffle_i64x2(v0, v1, 0x88);
        let bots = _mm512_shuffle_i64x2(v0, v1, 0xDD);
        let tw4 = _mm512_loadu_si512(tp.add(b * 16) as *const _);
        let prod = ghash_mul_zmm(bots, tw4, poly);
        let ntops = _mm512_xor_si512(tops, prod);
        let nbots = _mm512_xor_si512(bots, ntops);
        let out0 = _mm512_permutex2var_epi64(ntops, idx0, nbots);
        let out1 = _mm512_permutex2var_epi64(ntops, idx1, nbots);
        _mm512_storeu_si512(dp.add(o0) as *mut _, out0);
        _mm512_storeu_si512(dp.add(o1) as *mut _, out1);
        b += 4;
    }
    while b < num_blocks {
        let off = b * 2;
        let tw = twiddles[b];
        let u = data[off].add(&mul_gf128_sse_impl(data[off + 1], tw));
        data[off] = u;
        data[off + 1] = data[off + 1].add(&u);
        b += 1;
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,vpclmulqdq,avx2,pclmulqdq,sse4.1")]
pub unsafe fn fft_butterfly_gf32_avx512_impl(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    assert_eq!(u.len(), w.len());
    let n = u.len();
    if n < 16 {
        fft_butterfly_gf32_sse_impl(u, w, lambda);
        return;
    }
    let up = u.as_mut_ptr() as *mut u32;
    let wp = w.as_mut_ptr() as *mut u32;
    let lam = _mm512_set1_epi64(lambda.poly().value() as i64);

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn reduce(p: __m512i) -> __m512i {
        let hi = _mm512_srli_epi64(p, 32);
        let tmp = _mm512_xor_si512(
            _mm512_xor_si512(
                _mm512_xor_si512(hi, _mm512_srli_epi64(hi, 17)),
                _mm512_xor_si512(_mm512_srli_epi64(hi, 23), _mm512_srli_epi64(hi, 25)),
            ),
            _mm512_xor_si512(_mm512_srli_epi64(hi, 28), _mm512_srli_epi64(hi, 29)),
        );
        _mm512_xor_si512(
            _mm512_xor_si512(
                _mm512_xor_si512(p, tmp),
                _mm512_xor_si512(_mm512_slli_epi64(tmp, 3), _mm512_slli_epi64(tmp, 4)),
            ),
            _mm512_xor_si512(
                _mm512_xor_si512(_mm512_slli_epi64(tmp, 7), _mm512_slli_epi64(tmp, 9)),
                _mm512_slli_epi64(tmp, 15),
            ),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,vpclmulqdq")]
    unsafe fn products8(lam: __m512i, w8: __m256i) -> __m256i {
        let wl = _mm512_cvtepu32_epi64(w8);
        let even = _mm512_clmulepi64_epi128(lam, wl, 0x00);
        let odd = _mm512_clmulepi64_epi128(lam, wl, 0x10);
        let p = _mm512_or_si512(even, _mm512_bslli_epi128(odd, 8));
        _mm512_cvtepi64_epi32(reduce(p))
    }

    let mut i = 0usize;
    while i + 16 <= n {
        let wa = _mm256_loadu_si256(wp.add(i) as *const __m256i);
        let wb = _mm256_loadu_si256(wp.add(i + 8) as *const __m256i);
        let pa = products8(lam, wa);
        let pb = products8(lam, wb);
        let ua = _mm256_xor_si256(_mm256_loadu_si256(up.add(i) as *const __m256i), pa);
        let ub = _mm256_xor_si256(_mm256_loadu_si256(up.add(i + 8) as *const __m256i), pb);
        _mm256_storeu_si256(up.add(i) as *mut __m256i, ua);
        _mm256_storeu_si256(up.add(i + 8) as *mut __m256i, ub);
        _mm256_storeu_si256(wp.add(i) as *mut __m256i, _mm256_xor_si256(wa, ua));
        _mm256_storeu_si256(wp.add(i + 8) as *mut __m256i, _mm256_xor_si256(wb, ub));
        i += 16;
    }
    if i < n {
        fft_butterfly_gf32_sse_impl(&mut u[i..], &mut w[i..], lambda);
    }
}
