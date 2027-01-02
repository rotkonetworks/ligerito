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
        if dst.len() >= 32 {
            let lut = Gf128NibbleLut::new(scalar);
            for i in 0..dst.len() {
                dst[i] = dst[i].add(&lut.mul(src[i]));
            }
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
        if u.len() >= 32 {
            let lut = Gf128NibbleLut::new(lambda);
            for i in 0..u.len() {
                let prod = lut.mul(w[i]);
                let nu = u[i].add(&prod);
                u[i] = nu;
                w[i] = w[i].add(&nu);
            }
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

/// Branchless 32×32 -> 64 carry-less multiply via 16 native `u64` multiplies
/// (mod-4 bit-grouping: max column sum 8 < 16 = 2^4, max product `0x8888_8888^2 < 2^64`).
#[inline(always)]
pub(crate) fn clmul_32x32_u64(a: u32, b: u32) -> u64 {
    let a = a as u64;
    let b = b as u64;

    let a0 = a & 0x1111_1111u64;
    let a1 = a & 0x2222_2222u64;
    let a2 = a & 0x4444_4444u64;
    let a3 = a & 0x8888_8888u64;

    let b0 = b & 0x1111_1111u64;
    let b1 = b & 0x2222_2222u64;
    let b2 = b & 0x4444_4444u64;
    let b3 = b & 0x8888_8888u64;

    let s0 = (a0.wrapping_mul(b0)
        ^ a1.wrapping_mul(b3)
        ^ a2.wrapping_mul(b2)
        ^ a3.wrapping_mul(b1))
        & 0x1111_1111_1111_1111u64;
    let s1 = (a0.wrapping_mul(b1)
        ^ a1.wrapping_mul(b0)
        ^ a2.wrapping_mul(b3)
        ^ a3.wrapping_mul(b2))
        & 0x2222_2222_2222_2222u64;
    let s2 = (a0.wrapping_mul(b2)
        ^ a1.wrapping_mul(b1)
        ^ a2.wrapping_mul(b0)
        ^ a3.wrapping_mul(b3))
        & 0x4444_4444_4444_4444u64;
    let s3 = (a0.wrapping_mul(b3)
        ^ a1.wrapping_mul(b2)
        ^ a2.wrapping_mul(b1)
        ^ a3.wrapping_mul(b0))
        & 0x8888_8888_8888_8888u64;

    s0 | s1 | s2 | s3
}

/// Multiply a GF(2^128) polynomial by `x` modulo `x^128 + x^7 + x^2 + x + 1` (`0x87`).
#[inline(always)]
fn mul_x_gf128(v: u128) -> u128 {
    let mask = 0u128.wrapping_sub(v >> 127);
    (v << 1) ^ (mask & 0x87)
}

/// Constant-multiplier 4-bit nibble lookup table for GF(2^128) (`[[u128; 16]; 32]`, 8 KiB on stack).
pub(crate) struct Gf128NibbleLut {
    table: [[u128; 16]; 32],
}

impl Gf128NibbleLut {
    /// Precompute the 32×16 nibble lookup table for multiplying by `scalar` using only `mul_x` and XOR.
    #[inline]
    pub(crate) fn new(scalar: BinaryElem128) -> Self {
        let mut table = [[0u128; 16]; 32];
        let mut v = scalar.poly().value();
        let mut k = 0usize;
        while k < 32 {
            let x0 = v;
            let x1 = mul_x_gf128(x0);
            let x2 = mul_x_gf128(x1);
            let x3 = mul_x_gf128(x2);

            let t1 = x0;
            let t2 = x1;
            let t3 = t2 ^ t1;
            let t4 = x2;
            let t5 = t4 ^ t1;
            let t6 = t4 ^ t2;
            let t7 = t4 ^ t3;
            let t8 = x3;
            let t9 = t8 ^ t1;
            let t10 = t8 ^ t2;
            let t11 = t8 ^ t3;
            let t12 = t8 ^ t4;
            let t13 = t8 ^ t5;
            let t14 = t8 ^ t6;
            let t15 = t8 ^ t7;

            table[k] = [
                0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15,
            ];
            v = mul_x_gf128(x3);
            k += 1;
        }
        Self { table }
    }

    /// Multiply `a` by the precomputed scalar using 32 nibble table lookups + XORs.
    #[inline(always)]
    pub(crate) fn mul(&self, a: BinaryElem128) -> BinaryElem128 {
        let av = a.poly().value();
        let lo = av as u64;
        let hi = (av >> 64) as u64;
        let mut acc = 0u128;
        let mut k = 0usize;
        while k < 16 {
            let shift = k * 4;
            acc ^= self.table[k][((lo >> shift) & 0xF) as usize];
            acc ^= self.table[k + 16][((hi >> shift) & 0xF) as usize];
            k += 1;
        }
        BinaryElem128::from_value(acc)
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

/// Software 64×64 -> 128 carry-less multiply using 3-way Karatsuba over `clmul_32x32_u64`.
#[inline]
pub(crate) fn carryless_mul_64_soft(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    let a_val = a.value();
    let b_val = b.value();
    let a_lo = a_val as u32;
    let a_hi = (a_val >> 32) as u32;
    let b_lo = b_val as u32;
    let b_hi = (b_val >> 32) as u32;
    let z0 = clmul_32x32_u64(a_lo, b_lo);
    let z2 = clmul_32x32_u64(a_hi, b_hi);
    let z1 = clmul_32x32_u64(a_lo ^ a_hi, b_lo ^ b_hi) ^ z0 ^ z2;
    let lo = z0 ^ (z1 << 32);
    let hi = (z1 >> 32) ^ z2;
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
#[inline]
pub(crate) fn carryless_mul_64_wasm_simd(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    carryless_mul_64_soft(a, b)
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
        let r0 = reduce_gf32_inline(clmul_32x32_u64(lambda_val, w[i].poly().value())) as u32;
        let r1 = reduce_gf32_inline(clmul_32x32_u64(lambda_val, w[i + 1].poly().value())) as u32;
        let r2 = reduce_gf32_inline(clmul_32x32_u64(lambda_val, w[i + 2].poly().value())) as u32;
        let r3 = reduce_gf32_inline(clmul_32x32_u64(lambda_val, w[i + 3].poly().value())) as u32;
        unsafe {
            let u_vec = v128_load(u.as_ptr().add(i) as *const v128);
            let w_vec = v128_load(w.as_ptr().add(i) as *const v128);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn xorshift128(state: &mut u64) -> u128 {
        let hi = xorshift64(state) as u128;
        let lo = xorshift64(state) as u128;
        (hi << 64) | lo
    }

    fn clmul_32x32_ref(a: u32, b: u32) -> u64 {
        let mut res = 0u64;
        let a64 = a as u64;
        for i in 0..32 {
            if (b >> i) & 1 != 0 {
                res ^= a64 << i;
            }
        }
        res
    }

    fn clmul_64x64_ref(a: u64, b: u64) -> u128 {
        let mut res = 0u128;
        let a128 = a as u128;
        for i in 0..64 {
            if (b >> i) & 1 != 0 {
                res ^= a128 << i;
            }
        }
        res
    }

    #[test]
    fn test_clmul_32x32_u64() {
        let edges: [u32; 10] = [
            0,
            1,
            2,
            u32::MAX,
            0xAAAA_AAAA,
            0x5555_5555,
            0x9249_2492,
            0x8000_0000,
            0x8888_8888,
            0x1111_1111,
        ];
        for &a in &edges {
            for &b in &edges {
                assert_eq!(clmul_32x32_u64(a, b), clmul_32x32_ref(a, b));
            }
        }

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..1024 {
            let a = xorshift64(&mut seed) as u32;
            let b = xorshift64(&mut seed) as u32;
            assert_eq!(clmul_32x32_u64(a, b), clmul_32x32_ref(a, b));
        }
    }

    #[test]
    fn test_carryless_mul_64_soft() {
        let edges: [u64; 10] = [
            0,
            1,
            2,
            u32::MAX as u64,
            1u64 << 32,
            1u64 << 63,
            u64::MAX,
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
            0x9249_2492_4924_9249,
        ];
        for &a in &edges {
            for &b in &edges {
                assert_eq!(
                    carryless_mul_64_soft(BinaryPoly64::new(a), BinaryPoly64::new(b)).value(),
                    clmul_64x64_ref(a, b)
                );
            }
        }

        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        for _ in 0..512 {
            let a = xorshift64(&mut seed);
            let b = xorshift64(&mut seed);
            assert_eq!(
                carryless_mul_64_soft(BinaryPoly64::new(a), BinaryPoly64::new(b)).value(),
                clmul_64x64_ref(a, b)
            );
        }
    }

    #[test]
    fn test_gf128_nibble_lut() {
        let edges: [u128; 14] = [
            0,
            1,
            2,
            0x87,
            1u128 << 31,
            1u128 << 63,
            1u128 << 64,
            1u128 << 124,
            1u128 << 125,
            1u128 << 126,
            1u128 << 127,
            0xF000_0000_0000_0000_0000_0000_0000_0000,
            0xAAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA_AAAA,
            u128::MAX,
        ];
        for &s in &edges {
            let scalar = BinaryElem128::from_value(s);
            let lut = Gf128NibbleLut::new(scalar);
            for &a in &edges {
                let elem = BinaryElem128::from_value(a);
                assert_eq!(lut.mul(elem), mul_gf128_portable(elem, scalar));
            }
        }

        let mut seed = 0xA5A5_5A5A_1234_5678u64;
        for _ in 0..32 {
            let scalar = BinaryElem128::from_value(xorshift128(&mut seed));
            let lut = Gf128NibbleLut::new(scalar);
            for _ in 0..32 {
                let elem = BinaryElem128::from_value(xorshift128(&mut seed));
                assert_eq!(lut.mul(elem), mul_gf128_portable(elem, scalar));
            }
        }
    }

    #[test]
    fn test_portable_axpy_and_butterfly_gf128_lut_path() {
        const N: usize = 64;
        let mut seed = 0xCAFE_BABE_DEAD_BEEFu64;

        let mut dst = [BinaryElem128::zero(); N];
        let mut src = [BinaryElem128::zero(); N];
        let mut u = [BinaryElem128::zero(); N];
        let mut w = [BinaryElem128::zero(); N];
        for i in 0..N {
            dst[i] = BinaryElem128::from_value(xorshift128(&mut seed));
            src[i] = BinaryElem128::from_value(xorshift128(&mut seed));
            u[i] = BinaryElem128::from_value(xorshift128(&mut seed));
            w[i] = BinaryElem128::from_value(xorshift128(&mut seed));
        }
        let scalar = BinaryElem128::from_value(xorshift128(&mut seed));
        let lambda = BinaryElem128::from_value(xorshift128(&mut seed));

        // axpy_gf128 (len = 64 exercises Gf128NibbleLut)
        let mut dst_ref = dst;
        for i in 0..N {
            dst_ref[i] = dst_ref[i].add(&mul_gf128_portable(src[i], scalar));
        }
        Portable.axpy_gf128(&mut dst, &src, scalar);
        assert_eq!(dst, dst_ref);

        // fft_butterfly_gf128 (len = 64 exercises Gf128NibbleLut)
        let mut u_ref = u;
        let mut w_ref = w;
        for i in 0..N {
            let prod = mul_gf128_portable(w_ref[i], lambda);
            let nu = u_ref[i].add(&prod);
            u_ref[i] = nu;
            w_ref[i] = w_ref[i].add(&nu);
        }
        Portable.fft_butterfly_gf128(&mut u, &mut w, lambda);
        assert_eq!(u, u_ref);
        assert_eq!(w, w_ref);
    }
}
