//! Native x86-64 SSE2 + SSE4.1 + PCLMULQDQ backend (`NativeX86Sse`).
//!
//! Runtime-detected under `std` via `is_x86_feature_detected!`; compile-time checked under `no_std`.
//! Uses pure-XMM 6-PCLMULQDQ / 5-PCLMULQDQ Karatsuba GHASH reduction (zero GPR roundtrips).

#![cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]

use core::arch::x86_64::*;

use crate::elem::{BinaryElem128, BinaryElem32};
use crate::poly::{BinaryPoly128, BinaryPoly256, BinaryPoly64};
use crate::BinaryFieldElement;

use super::core::{BinarySimd, Operation, X86Sse};
use super::portable::reduce_gf32_inline;

/// Zero-sized execution token proving SSE4.1 + PCLMULQDQ support.
#[derive(Clone, Copy, Debug)]
pub struct NativeX86Sse(());

impl NativeX86Sse {
    /// Returns a token if SSE4.1 + PCLMULQDQ are available on this CPU.
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "pclmulqdq") && cfg!(target_feature = "sse4.1");
        ok.then_some(Self(()))
    }

    #[inline]
    #[target_feature(enable = "pclmulqdq,sse4.1")]
    unsafe fn execute_inner<O: Operation<Self>>(self, op: O) -> O::Output {
        op.x86_sse(self)
    }
}

impl X86Sse for NativeX86Sse {}

impl BinarySimd for NativeX86Sse {
    const NAME: &'static str = "x86-sse (PCLMULQDQ)";
    const GF128_LANES: usize = 1;
    const GF32_LANES: usize = 4;

    #[inline(always)]
    fn execute<O: Operation<Self>>(self, op: O) -> O::Output {
        // SAFETY: Token construction proved SSE4.1 + PCLMULQDQ availability.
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
        unsafe { batch_mul_gf128_sse_impl(a, b, out) }
    }

    #[inline(always)]
    fn axpy_gf128(
        self,
        dst: &mut [BinaryElem128],
        src: &[BinaryElem128],
        scalar: BinaryElem128,
    ) {
        unsafe { axpy_gf128_sse_impl(dst, src, scalar) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]) {
        unsafe { butterfly_gf128_zero_sse_impl(u, w) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128(
        self,
        u: &mut [BinaryElem128],
        w: &mut [BinaryElem128],
        lambda: BinaryElem128,
    ) {
        unsafe { fft_butterfly_gf128_sse_impl(u, w, lambda) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half2(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half2_sse_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half1_sse_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_butterfly_gf32(
        self,
        u: &mut [BinaryElem32],
        w: &mut [BinaryElem32],
        lambda: BinaryElem32,
    ) {
        unsafe { fft_butterfly_gf32_sse_impl(u, w, lambda) }
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq")]
pub(crate) unsafe fn ghash_mul_xmm(a: __m128i, b: __m128i, poly: __m128i) -> __m128i {
    let d0 = _mm_clmulepi64_si128(a, b, 0x00);
    let d2 = _mm_clmulepi64_si128(a, b, 0x11);
    let t1a = _mm_clmulepi64_si128(a, b, 0x01);
    let t1b = _mm_clmulepi64_si128(a, b, 0x10);
    let t1 = _mm_xor_si128(t1a, t1b);
    let t1 = _mm_xor_si128(
        _mm_xor_si128(t1, _mm_slli_si128(d2, 8)),
        _mm_clmulepi64_si128(d2, poly, 0x01),
    );
    _mm_xor_si128(
        _mm_xor_si128(d0, _mm_slli_si128(t1, 8)),
        _mm_clmulepi64_si128(t1, poly, 0x01),
    )
}

#[inline]
#[target_feature(enable = "pclmulqdq")]
pub(crate) unsafe fn ghash_mul_xmm_karatsuba(
    a: __m128i,
    b: __m128i,
    b_xor: __m128i,
    poly: __m128i,
) -> __m128i {
    let a_xor = _mm_xor_si128(a, _mm_shuffle_epi32(a, 0x4E));
    let d0 = _mm_clmulepi64_si128(a, b, 0x00);
    let d2 = _mm_clmulepi64_si128(a, b, 0x11);
    let dm = _mm_clmulepi64_si128(a_xor, b_xor, 0x00);
    let t1 = _mm_xor_si128(dm, _mm_xor_si128(d0, d2));
    let t1 = _mm_xor_si128(
        _mm_xor_si128(t1, _mm_slli_si128(d2, 8)),
        _mm_clmulepi64_si128(d2, poly, 0x01),
    );
    _mm_xor_si128(
        _mm_xor_si128(d0, _mm_slli_si128(t1, 8)),
        _mm_clmulepi64_si128(t1, poly, 0x01),
    )
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn mul_gf128_sse_impl(a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
    let av = a.poly().value();
    let bv = b.poly().value();
    let va = _mm_loadu_si128(&av as *const u128 as *const __m128i);
    let vb = _mm_loadu_si128(&bv as *const u128 as *const __m128i);
    let poly = _mm_set_epi64x(0, 0x87);
    let vr = ghash_mul_xmm(va, vb, poly);
    let mut out = 0u128;
    _mm_storeu_si128(&mut out as *mut u128 as *mut __m128i, vr);
    BinaryElem128::from_value(out)
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn batch_mul_gf128_sse_impl(
    a: &[BinaryElem128],
    b: &[BinaryElem128],
    out: &mut [BinaryElem128],
) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let n = a.len();
    let poly = _mm_set_epi64x(0, 0x87);
    let ap = a.as_ptr() as *const u8;
    let bp = b.as_ptr() as *const u8;
    let op = out.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i + 4 <= n {
        if i + 20 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(ap.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(bp.add(pf) as *const i8);
        }
        let off = i * 16;
        let a0 = _mm_loadu_si128(ap.add(off) as *const __m128i);
        let b0 = _mm_loadu_si128(bp.add(off) as *const __m128i);
        let a1 = _mm_loadu_si128(ap.add(off + 16) as *const __m128i);
        let b1 = _mm_loadu_si128(bp.add(off + 16) as *const __m128i);
        let a2 = _mm_loadu_si128(ap.add(off + 32) as *const __m128i);
        let b2 = _mm_loadu_si128(bp.add(off + 32) as *const __m128i);
        let a3 = _mm_loadu_si128(ap.add(off + 48) as *const __m128i);
        let b3 = _mm_loadu_si128(bp.add(off + 48) as *const __m128i);
        let r0 = ghash_mul_xmm(a0, b0, poly);
        let r1 = ghash_mul_xmm(a1, b1, poly);
        let r2 = ghash_mul_xmm(a2, b2, poly);
        let r3 = ghash_mul_xmm(a3, b3, poly);
        _mm_storeu_si128(op.add(off) as *mut __m128i, r0);
        _mm_storeu_si128(op.add(off + 16) as *mut __m128i, r1);
        _mm_storeu_si128(op.add(off + 32) as *mut __m128i, r2);
        _mm_storeu_si128(op.add(off + 48) as *mut __m128i, r3);
        i += 4;
    }
    while i < n {
        let off = i * 16;
        let va = _mm_loadu_si128(ap.add(off) as *const __m128i);
        let vb = _mm_loadu_si128(bp.add(off) as *const __m128i);
        let vr = ghash_mul_xmm(va, vb, poly);
        _mm_storeu_si128(op.add(off) as *mut __m128i, vr);
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn axpy_gf128_sse_impl(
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
    let lam = _mm_loadu_si128(&lv as *const u128 as *const __m128i);
    let lam_xor = _mm_xor_si128(lam, _mm_shuffle_epi32(lam, 0x4E));
    let poly = _mm_set_epi64x(0, 0x87);
    let mut i = 0usize;
    while i + 4 <= n {
        if i + 20 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(sp.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(dp.add(pf) as *const i8);
        }
        let off = i * 16;
        let s0 = _mm_loadu_si128(sp.add(off) as *const __m128i);
        let s1 = _mm_loadu_si128(sp.add(off + 16) as *const __m128i);
        let s2 = _mm_loadu_si128(sp.add(off + 32) as *const __m128i);
        let s3 = _mm_loadu_si128(sp.add(off + 48) as *const __m128i);
        let p0 = ghash_mul_xmm_karatsuba(s0, lam, lam_xor, poly);
        let p1 = ghash_mul_xmm_karatsuba(s1, lam, lam_xor, poly);
        let p2 = ghash_mul_xmm_karatsuba(s2, lam, lam_xor, poly);
        let p3 = ghash_mul_xmm_karatsuba(s3, lam, lam_xor, poly);
        let d0 = _mm_loadu_si128(dp.add(off) as *const __m128i);
        let d1 = _mm_loadu_si128(dp.add(off + 16) as *const __m128i);
        let d2 = _mm_loadu_si128(dp.add(off + 32) as *const __m128i);
        let d3 = _mm_loadu_si128(dp.add(off + 48) as *const __m128i);
        _mm_storeu_si128(dp.add(off) as *mut __m128i, _mm_xor_si128(d0, p0));
        _mm_storeu_si128(dp.add(off + 16) as *mut __m128i, _mm_xor_si128(d1, p1));
        _mm_storeu_si128(dp.add(off + 32) as *mut __m128i, _mm_xor_si128(d2, p2));
        _mm_storeu_si128(dp.add(off + 48) as *mut __m128i, _mm_xor_si128(d3, p3));
        i += 4;
    }
    while i < n {
        let off = i * 16;
        let vs = _mm_loadu_si128(sp.add(off) as *const __m128i);
        let vd = _mm_loadu_si128(dp.add(off) as *const __m128i);
        let p = ghash_mul_xmm_karatsuba(vs, lam, lam_xor, poly);
        _mm_storeu_si128(dp.add(off) as *mut __m128i, _mm_xor_si128(vd, p));
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn butterfly_gf128_zero_sse_impl(u: &[BinaryElem128], w: &mut [BinaryElem128]) {
    debug_assert_eq!(u.len(), w.len());
    let n = u.len();
    let up = u.as_ptr() as *const u8;
    let wp = w.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i + 4 <= n {
        let off = i * 16;
        let u0 = _mm_loadu_si128(up.add(off) as *const __m128i);
        let w0 = _mm_loadu_si128(wp.add(off) as *const __m128i);
        let u1 = _mm_loadu_si128(up.add(off + 16) as *const __m128i);
        let w1 = _mm_loadu_si128(wp.add(off + 16) as *const __m128i);
        let u2 = _mm_loadu_si128(up.add(off + 32) as *const __m128i);
        let w2 = _mm_loadu_si128(wp.add(off + 32) as *const __m128i);
        let u3 = _mm_loadu_si128(up.add(off + 48) as *const __m128i);
        let w3 = _mm_loadu_si128(wp.add(off + 48) as *const __m128i);
        _mm_storeu_si128(wp.add(off) as *mut __m128i, _mm_xor_si128(w0, u0));
        _mm_storeu_si128(wp.add(off + 16) as *mut __m128i, _mm_xor_si128(w1, u1));
        _mm_storeu_si128(wp.add(off + 32) as *mut __m128i, _mm_xor_si128(w2, u2));
        _mm_storeu_si128(wp.add(off + 48) as *mut __m128i, _mm_xor_si128(w3, u3));
        i += 4;
    }
    while i < n {
        let off = i * 16;
        let vu = _mm_loadu_si128(up.add(off) as *const __m128i);
        let vw = _mm_loadu_si128(wp.add(off) as *const __m128i);
        _mm_storeu_si128(wp.add(off) as *mut __m128i, _mm_xor_si128(vw, vu));
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub unsafe fn fft_butterfly_gf128_sse_impl(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    debug_assert_eq!(u.len(), w.len());
    let n = u.len();
    let lv = lambda.poly().value();
    if lv == 0 {
        butterfly_gf128_zero_sse_impl(u, w);
        return;
    }
    let up = u.as_mut_ptr() as *mut u8;
    let wp = w.as_mut_ptr() as *mut u8;
    let lam = _mm_loadu_si128(&lv as *const u128 as *const __m128i);
    let lam_xor = _mm_xor_si128(lam, _mm_shuffle_epi32(lam, 0x4E));
    let poly = _mm_set_epi64x(0, 0x87);

    let mut i = 0usize;
    while i + 4 <= n {
        if i + 20 <= n {
            let pf = (i + 16) * 16;
            _mm_prefetch::<_MM_HINT_T0>(up.add(pf) as *const i8);
            _mm_prefetch::<_MM_HINT_T0>(wp.add(pf) as *const i8);
        }
        let o0 = i * 16;
        let w0 = _mm_loadu_si128(wp.add(o0) as *const __m128i);
        let w1 = _mm_loadu_si128(wp.add(o0 + 16) as *const __m128i);
        let w2 = _mm_loadu_si128(wp.add(o0 + 32) as *const __m128i);
        let w3 = _mm_loadu_si128(wp.add(o0 + 48) as *const __m128i);
        let p0 = ghash_mul_xmm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_xmm_karatsuba(w1, lam, lam_xor, poly);
        let p2 = ghash_mul_xmm_karatsuba(w2, lam, lam_xor, poly);
        let p3 = ghash_mul_xmm_karatsuba(w3, lam, lam_xor, poly);
        let u0 = _mm_xor_si128(_mm_loadu_si128(up.add(o0) as *const __m128i), p0);
        let u1 = _mm_xor_si128(_mm_loadu_si128(up.add(o0 + 16) as *const __m128i), p1);
        let u2 = _mm_xor_si128(_mm_loadu_si128(up.add(o0 + 32) as *const __m128i), p2);
        let u3 = _mm_xor_si128(_mm_loadu_si128(up.add(o0 + 48) as *const __m128i), p3);
        _mm_storeu_si128(up.add(o0) as *mut __m128i, u0);
        _mm_storeu_si128(up.add(o0 + 16) as *mut __m128i, u1);
        _mm_storeu_si128(up.add(o0 + 32) as *mut __m128i, u2);
        _mm_storeu_si128(up.add(o0 + 48) as *mut __m128i, u3);
        _mm_storeu_si128(wp.add(o0) as *mut __m128i, _mm_xor_si128(w0, u0));
        _mm_storeu_si128(wp.add(o0 + 16) as *mut __m128i, _mm_xor_si128(w1, u1));
        _mm_storeu_si128(wp.add(o0 + 32) as *mut __m128i, _mm_xor_si128(w2, u2));
        _mm_storeu_si128(wp.add(o0 + 48) as *mut __m128i, _mm_xor_si128(w3, u3));
        i += 4;
    }
    while i + 2 <= n {
        let o0 = i * 16;
        let o1 = (i + 1) * 16;
        let w0 = _mm_loadu_si128(wp.add(o0) as *const __m128i);
        let w1 = _mm_loadu_si128(wp.add(o1) as *const __m128i);
        let p0 = ghash_mul_xmm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_xmm_karatsuba(w1, lam, lam_xor, poly);
        let u0 = _mm_xor_si128(_mm_loadu_si128(up.add(o0) as *const __m128i), p0);
        let u1 = _mm_xor_si128(_mm_loadu_si128(up.add(o1) as *const __m128i), p1);
        _mm_storeu_si128(up.add(o0) as *mut __m128i, u0);
        _mm_storeu_si128(up.add(o1) as *mut __m128i, u1);
        _mm_storeu_si128(wp.add(o0) as *mut __m128i, _mm_xor_si128(w0, u0));
        _mm_storeu_si128(wp.add(o1) as *mut __m128i, _mm_xor_si128(w1, u1));
        i += 2;
    }
    if i < n {
        let o0 = i * 16;
        let w0 = _mm_loadu_si128(wp.add(o0) as *const __m128i);
        let p0 = ghash_mul_xmm_karatsuba(w0, lam, lam_xor, poly);
        let u0 = _mm_xor_si128(_mm_loadu_si128(up.add(o0) as *const __m128i), p0);
        _mm_storeu_si128(up.add(o0) as *mut __m128i, u0);
        _mm_storeu_si128(wp.add(o0) as *mut __m128i, _mm_xor_si128(w0, u0));
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn fft_layer_gf128_half2_sse_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    let dp = data.as_mut_ptr() as *mut u8;
    let poly = _mm_set_epi64x(0, 0x87);
    for (b, &tw) in twiddles.iter().enumerate() {
        let off = b * 64;
        let tv = tw.poly().value();
        let lam = _mm_loadu_si128(&tv as *const u128 as *const __m128i);
        let lam_xor = _mm_xor_si128(lam, _mm_shuffle_epi32(lam, 0x4E));
        let w0 = _mm_loadu_si128(dp.add(off + 32) as *const __m128i);
        let w1 = _mm_loadu_si128(dp.add(off + 48) as *const __m128i);
        let p0 = ghash_mul_xmm_karatsuba(w0, lam, lam_xor, poly);
        let p1 = ghash_mul_xmm_karatsuba(w1, lam, lam_xor, poly);
        let u0 = _mm_xor_si128(_mm_loadu_si128(dp.add(off) as *const __m128i), p0);
        let u1 = _mm_xor_si128(_mm_loadu_si128(dp.add(off + 16) as *const __m128i), p1);
        _mm_storeu_si128(dp.add(off) as *mut __m128i, u0);
        _mm_storeu_si128(dp.add(off + 16) as *mut __m128i, u1);
        _mm_storeu_si128(dp.add(off + 32) as *mut __m128i, _mm_xor_si128(w0, u0));
        _mm_storeu_si128(dp.add(off + 48) as *mut __m128i, _mm_xor_si128(w1, u1));
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn fft_layer_gf128_half1_sse_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    let dp = data.as_mut_ptr() as *mut u8;
    let poly = _mm_set_epi64x(0, 0x87);
    for (b, &tw) in twiddles.iter().enumerate() {
        let off = b * 32;
        let tv = tw.poly().value();
        let lam = _mm_loadu_si128(&tv as *const u128 as *const __m128i);
        let w0 = _mm_loadu_si128(dp.add(off + 16) as *const __m128i);
        let p0 = ghash_mul_xmm(w0, lam, poly);
        let u0 = _mm_xor_si128(_mm_loadu_si128(dp.add(off) as *const __m128i), p0);
        _mm_storeu_si128(dp.add(off) as *mut __m128i, u0);
        _mm_storeu_si128(dp.add(off + 16) as *mut __m128i, _mm_xor_si128(w0, u0));
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
unsafe fn reduce_gf32_lanes_128(p: __m128i) -> __m128i {
    let hi = _mm_srli_epi64(p, 32);
    let tmp = _mm_xor_si128(
        _mm_xor_si128(
            _mm_xor_si128(hi, _mm_srli_epi64(hi, 17)),
            _mm_xor_si128(_mm_srli_epi64(hi, 23), _mm_srli_epi64(hi, 25)),
        ),
        _mm_xor_si128(_mm_srli_epi64(hi, 28), _mm_srli_epi64(hi, 29)),
    );
    _mm_xor_si128(
        _mm_xor_si128(
            _mm_xor_si128(p, tmp),
            _mm_xor_si128(_mm_slli_epi64(tmp, 3), _mm_slli_epi64(tmp, 4)),
        ),
        _mm_xor_si128(
            _mm_xor_si128(_mm_slli_epi64(tmp, 7), _mm_slli_epi64(tmp, 9)),
            _mm_slli_epi64(tmp, 15),
        ),
    )
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub unsafe fn fft_butterfly_gf32_sse_impl(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    assert_eq!(u.len(), w.len());
    let n = u.len();
    let up = u.as_mut_ptr() as *mut u32;
    let wp = w.as_mut_ptr() as *mut u32;
    let lam = lambda.poly().value();
    let lam_vec = _mm_set_epi64x(0, lam as i64);
    let zero = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 4 <= n {
        let wv = _mm_loadu_si128(wp.add(i) as *const __m128i);
        let w01 = _mm_unpacklo_epi32(wv, zero);
        let w23 = _mm_unpackhi_epi32(wv, zero);
        let p0 = _mm_clmulepi64_si128(lam_vec, w01, 0x00);
        let p1 = _mm_clmulepi64_si128(lam_vec, w01, 0x10);
        let p2 = _mm_clmulepi64_si128(lam_vec, w23, 0x00);
        let p3 = _mm_clmulepi64_si128(lam_vec, w23, 0x10);
        let r01 = reduce_gf32_lanes_128(_mm_unpacklo_epi64(p0, p1));
        let r23 = reduce_gf32_lanes_128(_mm_unpacklo_epi64(p2, p3));
        let prod = _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(
            _mm_castsi128_ps(r01),
            _mm_castsi128_ps(r23),
        ));
        let un = _mm_xor_si128(_mm_loadu_si128(up.add(i) as *const __m128i), prod);
        _mm_storeu_si128(up.add(i) as *mut __m128i, un);
        _mm_storeu_si128(wp.add(i) as *mut __m128i, _mm_xor_si128(wv, un));
        i += 4;
    }
    while i < n {
        let p = _mm_clmulepi64_si128(
            _mm_cvtsi64_si128(lam as i64),
            _mm_cvtsi64_si128(*wp.add(i) as i64),
            0x00,
        );
        let lw = reduce_gf32_inline(_mm_cvtsi128_si64(p) as u64) as u32;
        let ui = *up.add(i) ^ lw;
        *up.add(i) = ui;
        *wp.add(i) ^= ui;
        i += 1;
    }
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn carryless_mul_64_pclmul(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    let va = _mm_set_epi64x(0, a.value() as i64);
    let vb = _mm_set_epi64x(0, b.value() as i64);
    let res = _mm_clmulepi64_si128(va, vb, 0x00);
    let mut out = 0u128;
    _mm_storeu_si128(&mut out as *mut u128 as *mut __m128i, res);
    BinaryPoly128::new(out)
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn carryless_mul_128_pclmul(a: BinaryPoly128, b: BinaryPoly128) -> BinaryPoly128 {
    let av = a.value();
    let bv = b.value();
    let va = _mm_loadu_si128(&av as *const u128 as *const __m128i);
    let vb = _mm_loadu_si128(&bv as *const u128 as *const __m128i);
    let d0 = _mm_clmulepi64_si128(va, vb, 0x00);
    let t1a = _mm_clmulepi64_si128(va, vb, 0x01);
    let t1b = _mm_clmulepi64_si128(va, vb, 0x10);
    let t1 = _mm_slli_si128(_mm_xor_si128(t1a, t1b), 8);
    let res = _mm_xor_si128(d0, t1);
    let mut out = 0u128;
    _mm_storeu_si128(&mut out as *mut u128 as *mut __m128i, res);
    BinaryPoly128::new(out)
}

#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
pub(crate) unsafe fn carryless_mul_128_full_pclmul(
    a: BinaryPoly128,
    b: BinaryPoly128,
) -> BinaryPoly256 {
    let av = a.value();
    let bv = b.value();
    let va = _mm_loadu_si128(&av as *const u128 as *const __m128i);
    let vb = _mm_loadu_si128(&bv as *const u128 as *const __m128i);
    let d0 = _mm_clmulepi64_si128(va, vb, 0x00);
    let d2 = _mm_clmulepi64_si128(va, vb, 0x11);
    let t1a = _mm_clmulepi64_si128(va, vb, 0x01);
    let t1b = _mm_clmulepi64_si128(va, vb, 0x10);
    let t1 = _mm_xor_si128(t1a, t1b);
    let lo_v = _mm_xor_si128(d0, _mm_slli_si128(t1, 8));
    let hi_v = _mm_xor_si128(d2, _mm_srli_si128(t1, 8));
    let mut lo = 0u128;
    let mut hi = 0u128;
    _mm_storeu_si128(&mut lo as *mut u128 as *mut __m128i, lo_v);
    _mm_storeu_si128(&mut hi as *mut u128 as *mut __m128i, hi_v);
    BinaryPoly256::from_parts(hi, lo)
}
