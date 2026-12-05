//! Portable scalar + WASM SIMD128 backend (`Portable`).
//!
//! Always available on every target (x86_64, aarch64, wasm32, riscv, `no_std`).
//! Serves both as the universal fallback and as the reference oracle for [`super::check_consistent`].

use crate::elem::{BinaryElem128, BinaryElem32};
use crate::poly::{BinaryPoly128, BinaryPoly256, BinaryPoly64};
use crate::BinaryFieldElement;

use super::core::{BinarySimd, Operation};

/// Portable execution token (scalar 4-bit windowed Karatsuba GF128, LUT/WASM-SIMD128 GF32).
#[derive(Clone, Copy, Debug, Default)]
pub struct Portable;

impl BinarySimd for Portable {
    const NAME: &'static str = "portable";
    const GF128_LANES: usize = 1;
    const GF32_LANES: usize = 1;

    #[inline(always)]
    fn execute<O: Operation<Self>>(self, op: O) -> O::Output {
        op.portable(self)
    }

    #[inline]
    fn mul_gf128(self, a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
        mul_gf128_portable(a, b)
    }

    #[inline]
    fn batch_mul_gf128(
        self,
        a: &[BinaryElem128],
        b: &[BinaryElem128],
        out: &mut [BinaryElem128],
    ) {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len(), out.len());
        for i in 0..a.len() {
            out[i] = mul_gf128_portable(a[i], b[i]);
        }
    }

    #[inline]
    fn axpy_gf128(
        self,
        dst: &mut [BinaryElem128],
        src: &[BinaryElem128],
        scalar: BinaryElem128,
    ) {
        debug_assert_eq!(dst.len(), src.len());
        if scalar.poly().value() == 0 {
            return;
        }
        for i in 0..dst.len() {
            dst[i] = dst[i].add(&mul_gf128_portable(src[i], scalar));
        }
    }

    #[inline]
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]) {
        debug_assert_eq!(u.len(), w.len());
        for i in 0..u.len() {
            w[i] = w[i].add(&u[i]);
        }
    }

    #[inline]
    fn fft_butterfly_gf128(
        self,
        u: &mut [BinaryElem128],
        w: &mut [BinaryElem128],
        lambda: BinaryElem128,
    ) {
        debug_assert_eq!(u.len(), w.len());
        if lambda.poly().value() == 0 {
            self.fft_butterfly_gf128_zero(u, w);
            return;
        }
        for i in 0..u.len() {
            let prod = mul_gf128_portable(w[i], lambda);
            let nu = u[i].add(&prod);
            u[i] = nu;
            w[i] = w[i].add(&nu);
        }
    }

    #[inline]
    fn fft_layer_gf128_half2(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        debug_assert_eq!(data.len(), twiddles.len() * 4);
        for (b, &tw) in twiddles.iter().enumerate() {
            let off = b * 4;
            for i in 0..2 {
                let nu = data[off + i].add(&mul_gf128_portable(data[off + 2 + i], tw));
                data[off + i] = nu;
                data[off + 2 + i] = data[off + 2 + i].add(&nu);
            }
        }
    }

    #[inline]
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        debug_assert_eq!(data.len(), twiddles.len() * 2);
        for (b, &tw) in twiddles.iter().enumerate() {
            let off = b * 2;
            let nu = data[off].add(&mul_gf128_portable(data[off + 1], tw));
            data[off] = nu;
            data[off + 1] = data[off + 1].add(&nu);
        }
    }

    #[inline]
    fn fft_butterfly_gf32(
        self,
        u: &mut [BinaryElem32],
        w: &mut [BinaryElem32],
        lambda: BinaryElem32,
    ) {
        #[cfg(all(
            feature = "hardware-accel",
            target_arch = "wasm32",
            target_feature = "simd128"
        ))]
        {
            fft_butterfly_gf32_wasm_simd(u, w, lambda);
            return;
        }
        #[allow(unreachable_code)]
        fft_butterfly_gf32_scalar(u, w, lambda);
    }
}

/// Inline branchless reduction for GF(2^32) mod `x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1`.
#[inline(always)]
pub(crate) fn reduce_gf32_inline(p: u64) -> u64 {
    let hi = p >> 32;
    let lo = p & 0xFFFF_FFFF;
    let tmp = hi ^ (hi >> 17) ^ (hi >> 23) ^ (hi >> 25) ^ (hi >> 28) ^ (hi >> 29);
    lo ^ tmp ^ (tmp << 3) ^ (tmp << 4) ^ (tmp << 7) ^ (tmp << 9) ^ (tmp << 15)
}

/// Reduce 256-bit product modulo GF(2^128) irreducible `x^128 + x^7 + x^2 + x + 1` (`0x87`).
#[inline(always)]
pub fn reduce_gf128(product: BinaryPoly256) -> BinaryPoly128 {
    let (hi, lo) = product.split();
    let high = hi.value();
    let low = lo.value();
    let tmp = high ^ (high >> 127) ^ (high >> 126) ^ (high >> 121);
    let res = low ^ tmp ^ (tmp << 1) ^ (tmp << 2) ^ (tmp << 7);
    BinaryPoly128::new(res)
}

/// Branchless 4-bit windowed 64×64 -> 128 carry-less multiply.
#[inline(always)]
pub(crate) fn clmul64_windowed(a: u64, b: u64) -> (u64, u64) {
    let a1 = a;
    let a2_lo = a << 1;
    let a2_hi = a >> 63;
    let a4_lo = a << 2;
    let a4_hi = a >> 62;
    let a8_lo = a << 3;
    let a8_hi = a >> 61;

    let t_lo: [u64; 16] = [
        0,
        a1,
        a2_lo,
        a2_lo ^ a1,
        a4_lo,
        a4_lo ^ a1,
        a4_lo ^ a2_lo,
        a4_lo ^ a2_lo ^ a1,
        a8_lo,
        a8_lo ^ a1,
        a8_lo ^ a2_lo,
        a8_lo ^ a2_lo ^ a1,
        a8_lo ^ a4_lo,
        a8_lo ^ a4_lo ^ a1,
        a8_lo ^ a4_lo ^ a2_lo,
        a8_lo ^ a4_lo ^ a2_lo ^ a1,
    ];
    let t_hi: [u64; 16] = [
        0,
        0,
        a2_hi,
        a2_hi,
        a4_hi,
        a4_hi,
        a4_hi ^ a2_hi,
        a4_hi ^ a2_hi,
        a8_hi,
        a8_hi,
        a8_hi ^ a2_hi,
        a8_hi ^ a2_hi,
        a8_hi ^ a4_hi,
        a8_hi ^ a4_hi,
        a8_hi ^ a4_hi ^ a2_hi,
        a8_hi ^ a4_hi ^ a2_hi,
    ];

    let mut lo = t_lo[(b & 0xf) as usize];
    let mut hi = t_hi[(b & 0xf) as usize];

    let mut i = 1u32;
    while i < 16 {
        let shift = i * 4;
        let nib = ((b >> shift) & 0xf) as usize;
        let tl = t_lo[nib];
        let th = t_hi[nib];
        lo ^= tl << shift;
        hi ^= (tl >> (64 - shift)) ^ (th << shift);
        i += 1;
    }
    (lo, hi)
}

/// Portable Karatsuba 3-clmul GHASH GF(2^128) multiplication.
#[inline]
pub fn mul_gf128_portable(a: BinaryElem128, b: BinaryElem128) -> BinaryElem128 {
    let av = a.poly().value();
    let bv = b.poly().value();
    let a_lo = av as u64;
    let a_hi = (av >> 64) as u64;
    let b_lo = bv as u64;
    let b_hi = (bv >> 64) as u64;

    let (d0_lo, d0_hi) = clmul64_windowed(a_lo, b_lo);
    let (d2_lo, d2_hi) = clmul64_windowed(a_hi, b_hi);
    let (dm_lo, dm_hi) = clmul64_windowed(a_lo ^ a_hi, b_lo ^ b_hi);
    let d1_lo = dm_lo ^ d0_lo ^ d2_lo;
    let d1_hi = dm_hi ^ d0_hi ^ d2_hi;

    let r0 = d0_lo;
    let r1 = d0_hi ^ d1_lo;
    let r2 = d2_lo ^ d1_hi;
    let r3 = d2_hi;

    let s1_lo = r2 << 1;
    let s1_hi = (r3 << 1) | (r2 >> 63);
    let s2_lo = r2 << 2;
    let s2_hi = (r3 << 2) | (r2 >> 62);
    let s7_lo = r2 << 7;
    let s7_hi = (r3 << 7) | (r2 >> 57);

    let t_lo = r2 ^ s1_lo ^ s2_lo ^ s7_lo;
    let t_hi = r3 ^ s1_hi ^ s2_hi ^ s7_hi;

    let ov = (r3 >> 63) ^ (r3 >> 62) ^ (r3 >> 57);
    let corr = ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);

    let lo = r0 ^ t_lo ^ corr;
    let hi = r1 ^ t_hi;
    BinaryElem128::from_value((lo as u128) | ((hi as u128) << 64))
}

/// Scalar GF(2^32) FFT butterfly.
pub fn fft_butterfly_gf32_scalar(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    assert_eq!(u.len(), w.len());
    for i in 0..u.len() {
        let lambda_w = lambda.mul(&w[i]);
        u[i] = u[i].add(&lambda_w);
        w[i] = w[i].add(&u[i]);
    }
}

/// Software 64×64 -> 128 carry-less multiply using windowed clmul.
#[inline]
pub(crate) fn carryless_mul_64_soft(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    let (lo, hi) = clmul64_windowed(a.value(), b.value());
    BinaryPoly128::new((lo as u128) | ((hi as u128) << 64))
}

/// Software 128×128 -> 128 truncated carry-less multiply.
#[inline]
pub(crate) fn carryless_mul_128_soft(a: BinaryPoly128, b: BinaryPoly128) -> BinaryPoly128 {
    let a_lo = a.value() as u64;
    let a_hi = (a.value() >> 64) as u64;
    let b_lo = b.value() as u64;
    let b_hi = (b.value() >> 64) as u64;

    let (z0_lo, z0_hi) = clmul64_windowed(a_lo, b_lo);
    let (z1_lo, _) = clmul64_windowed(a_lo, b_hi);
    let (z2_lo, _) = clmul64_windowed(a_hi, b_lo);
    let lo = z0_lo;
    let hi = z0_hi ^ z1_lo ^ z2_lo;
    BinaryPoly128::new((lo as u128) | ((hi as u128) << 64))
}

/// Software 128×128 -> 256 full carry-less multiply.
#[inline]
pub(crate) fn carryless_mul_128_full_soft(a: BinaryPoly128, b: BinaryPoly128) -> BinaryPoly256 {
    let a_lo = a.value() as u64;
    let a_hi = (a.value() >> 64) as u64;
    let b_lo = b.value() as u64;
    let b_hi = (b.value() >> 64) as u64;

    let (d0_lo, d0_hi) = clmul64_windowed(a_lo, b_lo);
    let (d2_lo, d2_hi) = clmul64_windowed(a_hi, b_hi);
    let (dm_lo, dm_hi) = clmul64_windowed(a_lo ^ a_hi, b_lo ^ b_hi);
    let d1_lo = dm_lo ^ d0_lo ^ d2_lo;
    let d1_hi = dm_hi ^ d0_hi ^ d2_hi;

    let lo = (d0_lo as u128) | (((d0_hi ^ d1_lo) as u128) << 64);
    let hi = ((d2_lo ^ d1_hi) as u128) | ((d2_hi as u128) << 64);
    BinaryPoly256::from_parts(hi, lo)
}

#[cfg(all(
    feature = "hardware-accel",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
static CLMUL_4X4: [[u8; 16]; 16] = {
    let mut table = [[0u8; 16]; 16];
    let mut a = 0usize;
    while a < 16 {
        let mut b = 0usize;
        while b < 16 {
            let mut result = 0u8;
            let mut i = 0;
            while i < 4 {
                let mask = ((b >> i) & 1) as u8;
                result ^= ((a as u8) << i) * mask;
                i += 1;
            }
            table[a][b] = result;
            b += 1;
        }
        a += 1;
    }
    table
};

#[cfg(all(
    feature = "hardware-accel",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[inline(always)]
unsafe fn mul_32x32_to_64_wasm_simd(a: u32, b: u32) -> u64 {
    use core::arch::wasm32::*;
    let a_nibbles: [usize; 8] = [
        (a & 0xF) as usize,
        ((a >> 4) & 0xF) as usize,
        ((a >> 8) & 0xF) as usize,
        ((a >> 12) & 0xF) as usize,
        ((a >> 16) & 0xF) as usize,
        ((a >> 20) & 0xF) as usize,
        ((a >> 24) & 0xF) as usize,
        ((a >> 28) & 0xF) as usize,
    ];
    let b_indices = u8x16(
        (b & 0xF) as u8,
        ((b >> 4) & 0xF) as u8,
        ((b >> 8) & 0xF) as u8,
        ((b >> 12) & 0xF) as u8,
        ((b >> 16) & 0xF) as u8,
        ((b >> 20) & 0xF) as u8,
        ((b >> 24) & 0xF) as u8,
        ((b >> 28) & 0xF) as u8,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    );
    let mut result = 0u64;
    for i in 0..8 {
        let table_row = v128_load(CLMUL_4X4[a_nibbles[i]].as_ptr() as *const v128);
        let products = i8x16_swizzle(table_row, b_indices);
        let base_shift = i * 4;
        result ^= (u8x16_extract_lane::<0>(products) as u64) << base_shift;
        result ^= (u8x16_extract_lane::<1>(products) as u64) << (base_shift + 4);
        result ^= (u8x16_extract_lane::<2>(products) as u64) << (base_shift + 8);
        result ^= (u8x16_extract_lane::<3>(products) as u64) << (base_shift + 12);
        result ^= (u8x16_extract_lane::<4>(products) as u64) << (base_shift + 16);
        result ^= (u8x16_extract_lane::<5>(products) as u64) << (base_shift + 20);
        result ^= (u8x16_extract_lane::<6>(products) as u64) << (base_shift + 24);
        result ^= (u8x16_extract_lane::<7>(products) as u64) << (base_shift + 28);
    }
    result
}

#[cfg(all(
    feature = "hardware-accel",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
pub(crate) fn carryless_mul_64_wasm_simd(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    unsafe {
        let a_val = a.value();
        let b_val = b.value();
        let a_lo = a_val as u32;
        let a_hi = (a_val >> 32) as u32;
        let b_lo = b_val as u32;
        let b_hi = (b_val >> 32) as u32;
        let z0 = mul_32x32_to_64_wasm_simd(a_lo, b_lo);
        let z2 = mul_32x32_to_64_wasm_simd(a_hi, b_hi);
        let z1 = mul_32x32_to_64_wasm_simd(a_lo ^ a_hi, b_lo ^ b_hi);
        let middle = z1 ^ z0 ^ z2;
        let result_lo = z0 ^ (middle << 32);
        let result_hi = (middle >> 32) ^ z2;
        BinaryPoly128::new(((result_hi as u128) << 64) | (result_lo as u128))
    }
}

#[cfg(all(
    feature = "hardware-accel",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
pub fn fft_butterfly_gf32_wasm_simd(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    use core::arch::wasm32::*;
    assert_eq!(u.len(), w.len());
    let len = u.len();
    let lambda_val = lambda.poly().value();
    let mut i = 0;
    while i + 4 <= len {
        unsafe {
            let u_vec = v128_load(u.as_ptr().add(i) as *const v128);
            let w_vec = v128_load(w.as_ptr().add(i) as *const v128);
            let r0 = reduce_gf32_inline(mul_32x32_to_64_wasm_simd(lambda_val, w[i].poly().value())) as u32;
            let r1 = reduce_gf32_inline(mul_32x32_to_64_wasm_simd(lambda_val, w[i + 1].poly().value())) as u32;
            let r2 = reduce_gf32_inline(mul_32x32_to_64_wasm_simd(lambda_val, w[i + 2].poly().value())) as u32;
            let r3 = reduce_gf32_inline(mul_32x32_to_64_wasm_simd(lambda_val, w[i + 3].poly().value())) as u32;
            let lambda_w = u32x4(r0, r1, r2, r3);
            let new_u = v128_xor(u_vec, lambda_w);
            let new_w = v128_xor(w_vec, new_u);
            v128_store(u.as_mut_ptr().add(i) as *mut v128, new_u);
            v128_store(w.as_mut_ptr().add(i) as *mut v128, new_w);
        }
        i += 4;
    }
    while i < len {
        let lambda_w = lambda.mul(&w[i]);
        u[i] = u[i].add(&lambda_w);
        w[i] = w[i].add(&u[i]);
        i += 1;
    }
}
