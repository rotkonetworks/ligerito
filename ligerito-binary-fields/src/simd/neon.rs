//! Native AArch64 NEON + AES/PMULL backend (`NativeNeon`).
//!
//! Targets Apple Silicon (M1–M4) and modern ARMv8-A servers (Graviton, Ampere, mobile).
//! Runtime-detected under `std` via `is_aarch64_feature_detected!`; compile-time checked under `no_std`.

#![cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]

use core::arch::aarch64::*;
use core::mem::transmute;

use crate::elem::{BinaryElem128, BinaryElem32};
use crate::poly::{BinaryPoly128, BinaryPoly256, BinaryPoly64};
use crate::BinaryFieldElement;

use super::core::{BinarySimd, Neon, Operation};
use super::portable::reduce_gf32_inline;

/// Zero-sized execution token proving AArch64 NEON + AES/PMULL (`pmull`) support.
#[derive(Clone, Copy, Debug)]
pub struct NativeNeon(());

impl NativeNeon {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_aarch64_feature_detected!("neon")
            && std::arch::is_aarch64_feature_detected!("aes");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "neon") && cfg!(target_feature = "aes");
        ok.then_some(Self(()))
    }

    #[inline]
    #[target_feature(enable = "neon,aes")]
    unsafe fn execute_inner<O: Operation<Self>>(self, op: O) -> O::Output {
        op.neon(self)
    }
}

impl Neon for NativeNeon {}

impl BinarySimd for NativeNeon {
    const NAME: &'static str = "aarch64-neon (NEON+PMULL)";
    const GF128_LANES: usize = 1;
    const GF32_LANES: usize = 2;

    #[inline(always)]
    fn execute<O: Operation<Self>>(self, op: O) -> O::Output {
        unsafe { self.execute_inner(op) }
    }

    #[inline(always)]
    fn mul_gf128(self, a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
        unsafe { mul_gf128_neon_impl(a, b) }
    }

    #[inline(always)]
    fn batch_mul_gf128(
        self,
        a: &[BinaryElem128],
        b: &[BinaryElem128],
        out: &mut [BinaryElem128],
    ) {
        unsafe { batch_mul_gf128_neon_impl(a, b, out) }
    }

    #[inline(always)]
    fn axpy_gf128(
        self,
        dst: &mut [BinaryElem128],
        src: &[BinaryElem128],
        scalar: BinaryElem128,
    ) {
        unsafe { axpy_gf128_neon_impl(dst, src, scalar) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]) {
        unsafe { butterfly_gf128_zero_neon_impl(u, w) }
    }

    #[inline(always)]
    fn fft_butterfly_gf128(
        self,
        u: &mut [BinaryElem128],
        w: &mut [BinaryElem128],
        lambda: BinaryElem128,
    ) {
        unsafe { fft_butterfly_gf128_neon_impl(u, w, lambda) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half2(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half2_neon_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        unsafe { fft_layer_gf128_half1_neon_impl(data, twiddles) }
    }

    #[inline(always)]
    fn fft_butterfly_gf32(
        self,
        u: &mut [BinaryElem32],
        w: &mut [BinaryElem32],
        lambda: BinaryElem32,
    ) {
        unsafe { fft_butterfly_gf32_neon_impl(u, w, lambda) }
    }
}

#[inline(always)]
#[target_feature(enable = "neon,aes")]
unsafe fn pmull(x: u64, y: u64) -> uint64x2_t {
    transmute::<u128, uint64x2_t>(vmull_p64(x, y))
}

/// 6-PMULL Binius/Flock-style GHASH GF(2^128) multiply.
#[inline]
#[target_feature(enable = "neon,aes")]
pub(crate) unsafe fn mul_gf128_neon_impl(a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
    let av = a.poly().value();
    let bv = b.poly().value();
    let a_lo = av as u64;
    let a_hi = (av >> 64) as u64;
    let b_lo = bv as u64;
    let b_hi = (bv >> 64) as u64;
    let zero = vdupq_n_u64(0);
    let t0 = pmull(a_lo, b_lo);
    let t1a = pmull(a_lo, b_hi);
    let t1b = pmull(a_hi, b_lo);
    let t2 = pmull(a_hi, b_hi);
    let mut t1 = veorq_u64(t1a, t1b);
    t1 = veorq_u64(t1, vextq_u64::<1>(zero, t2));
    t1 = veorq_u64(t1, pmull(vgetq_lane_u64::<1>(t2), 0x87));
    let mut t0 = veorq_u64(t0, vextq_u64::<1>(zero, t1));
    t0 = veorq_u64(t0, pmull(vgetq_lane_u64::<1>(t1), 0x87));
    let lo = vgetq_lane_u64::<0>(t0);
    let hi = vgetq_lane_u64::<1>(t0);
    BinaryElem128::from_value((lo as u128) | ((hi as u128) << 64))
}

#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn batch_mul_gf128_neon_impl(
    a: &[BinaryElem128],
    b: &[BinaryElem128],
    out: &mut [BinaryElem128],
) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    for i in 0..a.len() {
        out[i] = mul_gf128_neon_impl(a[i], b[i]);
    }
}

#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn axpy_gf128_neon_impl(
    dst: &mut [BinaryElem128],
    src: &[BinaryElem128],
    scalar: BinaryElem128,
) {
    debug_assert_eq!(dst.len(), src.len());
    if scalar.poly().value() == 0 {
        return;
    }
    for i in 0..dst.len() {
        dst[i] = dst[i].add(&mul_gf128_neon_impl(src[i], scalar));
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn butterfly_gf128_zero_neon_impl(u: &[BinaryElem128], w: &mut [BinaryElem128]) {
    debug_assert_eq!(u.len(), w.len());
    let up = u.as_ptr() as *const u64;
    let wp = w.as_mut_ptr() as *mut u64;
    for i in 0..u.len() {
        let vu = vld1q_u64(up.add(i * 2));
        let vw = vld1q_u64(wp.add(i * 2));
        vst1q_u64(wp.add(i * 2), veorq_u64(vw, vu));
    }
}

#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn fft_butterfly_gf128_neon_impl(
    u: &mut [BinaryElem128],
    w: &mut [BinaryElem128],
    lambda: BinaryElem128,
) {
    debug_assert_eq!(u.len(), w.len());
    if lambda.poly().value() == 0 {
        butterfly_gf128_zero_neon_impl(u, w);
        return;
    }
    for i in 0..u.len() {
        let nu = u[i].add(&mul_gf128_neon_impl(w[i], lambda));
        u[i] = nu;
        w[i] = w[i].add(&nu);
    }
}

#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn fft_layer_gf128_half2_neon_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    for (b, &tw) in twiddles.iter().enumerate() {
        let off = b * 4;
        for i in 0..2 {
            let nu = data[off + i].add(&mul_gf128_neon_impl(data[off + 2 + i], tw));
            data[off + i] = nu;
            data[off + 2 + i] = data[off + 2 + i].add(&nu);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn fft_layer_gf128_half1_neon_impl(
    data: &mut [BinaryElem128],
    twiddles: &[BinaryElem128],
) {
    for (b, &tw) in twiddles.iter().enumerate() {
        let off = b * 2;
        let nu = data[off].add(&mul_gf128_neon_impl(data[off + 1], tw));
        data[off] = nu;
        data[off + 1] = data[off + 1].add(&nu);
    }
}

#[inline]
#[target_feature(enable = "neon,aes")]
unsafe fn fft_butterfly_gf32_neon_impl(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    assert_eq!(u.len(), w.len());
    let lam = lambda.poly().value() as u64;
    for i in 0..u.len() {
        let prod = vmull_p64(lam, w[i].poly().value() as u64) as u64;
        let lw = reduce_gf32_inline(prod) as u32;
        let nu = u[i].poly().value() ^ lw;
        let nw = w[i].poly().value() ^ nu;
        u[i] = BinaryElem32::from(nu);
        w[i] = BinaryElem32::from(nw);
    }
}

#[inline]
#[target_feature(enable = "neon,aes")]
pub(crate) unsafe fn carryless_mul_64_pmull(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    BinaryPoly128::new(vmull_p64(a.value(), b.value()))
}

#[inline]
#[target_feature(enable = "neon,aes")]
pub(crate) unsafe fn carryless_mul_128_full_pmull(
    a: BinaryPoly128,
    b: BinaryPoly128,
) -> BinaryPoly256 {
    let av = a.value();
    let bv = b.value();
    let a_lo = av as u64;
    let a_hi = (av >> 64) as u64;
    let b_lo = bv as u64;
    let b_hi = (bv >> 64) as u64;
    let d0 = vmull_p64(a_lo, b_lo);
    let d2 = vmull_p64(a_hi, b_hi);
    let d1 = vmull_p64(a_lo, b_hi) ^ vmull_p64(a_hi, b_lo);
    let lo = d0 ^ (d1 << 64);
    let hi = d2 ^ (d1 >> 64);
    BinaryPoly256::from_parts(hi, lo)
}
