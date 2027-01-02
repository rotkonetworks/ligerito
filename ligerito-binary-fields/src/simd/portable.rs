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
        if dst.len() >= 16 {
            let lut = Gf128NibbleLut::new(scalar);
            #[cfg(all(
                feature = "hardware-accel",
                target_arch = "wasm32",
                target_feature = "simd128"
            ))]
            {
                lut.axpy_wasm_simd(dst, src);
                return;
            }
            #[cfg(not(all(
                feature = "hardware-accel",
                target_arch = "wasm32",
                target_feature = "simd128"
            )))]
            {
                for i in 0..dst.len() {
                    dst[i] = dst[i].add(&lut.mul(src[i]));
                }
                return;
            }
        }
        for i in 0..dst.len() {
            dst[i] = dst[i].add(&mul_gf128_portable(src[i], scalar));
        }
    }

    #[inline]
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]) {
        debug_assert_eq!(u.len(), w.len());
        #[cfg(all(
            feature = "hardware-accel",
            target_arch = "wasm32",
            target_feature = "simd128"
        ))]
        {
            use core::arch::wasm32::{v128, v128_load, v128_store, v128_xor};
            let n = u.len();
            let u_ptr = u.as_ptr() as *const v128;
            let w_ptr = w.as_mut_ptr() as *mut v128;
            unsafe {
                for i in 0..n {
                    let vu = v128_load(u_ptr.add(i));
                    let vw = v128_load(w_ptr.add(i));
                    v128_store(w_ptr.add(i), v128_xor(vw, vu));
                }
            }
            return;
        }
        #[cfg(not(all(
            feature = "hardware-accel",
            target_arch = "wasm32",
            target_feature = "simd128"
        )))]
        {
            for i in 0..u.len() {
                w[i] = w[i].add(&u[i]);
            }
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
        if u.len() >= 16 {
            let lut = Gf128NibbleLut::new(lambda);
            #[cfg(all(
                feature = "hardware-accel",
                target_arch = "wasm32",
                target_feature = "simd128"
            ))]
            {
                lut.butterfly_wasm_simd(u, w);
                return;
            }
            #[cfg(not(all(
                feature = "hardware-accel",
                target_arch = "wasm32",
                target_feature = "simd128"
            )))]
            {
                for i in 0..u.len() {
                    let prod = lut.mul(w[i]);
                    let nu = u[i].add(&prod);
                    u[i] = nu;
                    w[i] = w[i].add(&nu);
                }
                return;
            }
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
            if tw.poly().value() == 0 {
                data[off + 2] = data[off + 2].add(&data[off]);
                data[off + 3] = data[off + 3].add(&data[off + 1]);
            } else {
                for i in 0..2 {
                    let nu = data[off + i].add(&mul_gf128_portable(data[off + 2 + i], tw));
                    data[off + i] = nu;
                    data[off + 2 + i] = data[off + 2 + i].add(&nu);
                }
            }
        }
    }

    #[inline]
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]) {
        debug_assert_eq!(data.len(), twiddles.len() * 2);
        for (b, &tw) in twiddles.iter().enumerate() {
            let off = b * 2;
            if tw.poly().value() == 0 {
                data[off + 1] = data[off + 1].add(&data[off]);
            } else {
                let nu = data[off].add(&mul_gf128_portable(data[off + 1], tw));
                data[off] = nu;
                data[off + 1] = data[off + 1].add(&nu);
            }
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
        }
        #[cfg(not(all(
            feature = "hardware-accel",
            target_arch = "wasm32",
            target_feature = "simd128"
        )))]
        {
            fft_butterfly_gf32_scalar(u, w, lambda);
        }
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

/// Multiply a GF(2^32) polynomial by `x` modulo `x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1` (`0x8299`).
#[inline(always)]
fn mul_x_gf32(v: u32) -> u32 {
    let mask = 0u32.wrapping_sub(v >> 31);
    (v << 1) ^ (mask & 0x8299u32)
}

/// Constant-multiplier 4-bit nibble lookup table for GF(2^32) (`[[u32; 16]; 8]`, 512 bytes on stack).
struct Gf32NibbleLut {
    table: [[u32; 16]; 8],
}

impl Gf32NibbleLut {
    #[inline]
    fn new(lambda: BinaryElem32) -> Self {
        let mut table = [[0u32; 16]; 8];
        let mut v = lambda.poly().value();
        let mut k = 0usize;
        while k < 8 {
            let x0 = v;
            let x1 = mul_x_gf32(x0);
            let x2 = mul_x_gf32(x1);
            let x3 = mul_x_gf32(x2);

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
            v = mul_x_gf32(x3);
            k += 1;
        }
        Self { table }
    }

    #[inline(always)]
    fn mul(&self, a: u32) -> u32 {
        self.table[0][(a & 0xF) as usize]
            ^ self.table[1][((a >> 4) & 0xF) as usize]
            ^ self.table[2][((a >> 8) & 0xF) as usize]
            ^ self.table[3][((a >> 12) & 0xF) as usize]
            ^ self.table[4][((a >> 16) & 0xF) as usize]
            ^ self.table[5][((a >> 20) & 0xF) as usize]
            ^ self.table[6][((a >> 24) & 0xF) as usize]
            ^ self.table[7][((a >> 28) & 0xF) as usize]
    }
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

    /// WASM SIMD128 nibble-LUT multiply accumulating directly in a 128-bit `v128` register.
    #[cfg(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    #[inline(always)]
    unsafe fn mul_v128(&self, a: BinaryElem128) -> core::arch::wasm32::v128 {
        use core::arch::wasm32::{v128, v128_load, v128_xor};
        let av = a.poly().value();
        let lo = av as u64;
        let hi = (av >> 64) as u64;
        let mut acc = v128_xor(
            v128_load(&self.table[0][(lo & 0xF) as usize] as *const u128 as *const v128),
            v128_load(&self.table[16][(hi & 0xF) as usize] as *const u128 as *const v128),
        );
        let mut k = 1usize;
        while k < 16 {
            let shift = k * 4;
            let t_lo = v128_load(
                &self.table[k][((lo >> shift) & 0xF) as usize] as *const u128 as *const v128,
            );
            let t_hi = v128_load(
                &self.table[k + 16][((hi >> shift) & 0xF) as usize] as *const u128 as *const v128,
            );
            acc = v128_xor(acc, v128_xor(t_lo, t_hi));
            k += 1;
        }
        acc
    }

    #[cfg(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    #[inline]
    fn axpy_wasm_simd(&self, dst: &mut [BinaryElem128], src: &[BinaryElem128]) {
        use core::arch::wasm32::{v128, v128_load, v128_store, v128_xor};
        let dst_ptr = dst.as_mut_ptr() as *mut v128;
        for i in 0..dst.len() {
            unsafe {
                let prod = self.mul_v128(src[i]);
                let cur = v128_load(dst_ptr.add(i));
                v128_store(dst_ptr.add(i), v128_xor(cur, prod));
            }
        }
    }

    #[cfg(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    #[inline]
    fn butterfly_wasm_simd(&self, u: &mut [BinaryElem128], w: &mut [BinaryElem128]) {
        use core::arch::wasm32::{v128, v128_load, v128_store, v128_xor};
        let u_ptr = u.as_mut_ptr() as *mut v128;
        let w_ptr = w.as_mut_ptr() as *mut v128;
        for i in 0..u.len() {
            unsafe {
                let prod = self.mul_v128(w[i]);
                let vu = v128_load(u_ptr.add(i));
                let vw = v128_load(w_ptr.add(i));
                let nu = v128_xor(vu, prod);
                v128_store(u_ptr.add(i), nu);
                v128_store(w_ptr.add(i), v128_xor(vw, nu));
            }
        }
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

#[inline(always)]
fn clmul64_fast(a: u64, b: u64) -> (u64, u64) {
    #[cfg(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    {
        let p = clmul64_wasm_simd_u128(a, b);
        (p as u64, (p >> 64) as u64)
    }
    #[cfg(not(all(
        feature = "hardware-accel",
        target_arch = "wasm32",
        target_feature = "simd128"
    )))]
    {
        clmul64_windowed(a, b)
    }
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

    let (d0_lo, d0_hi) = clmul64_fast(a_lo, b_lo);
    let (d2_lo, d2_hi) = clmul64_fast(a_hi, b_hi);
    let (dm_lo, dm_hi) = clmul64_fast(a_lo ^ a_hi, b_lo ^ b_hi);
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

/// Scalar GF(2^32) FFT butterfly (with zero-twiddle and 4-bit nibble LUT fast paths).
pub fn fft_butterfly_gf32_scalar(
    u: &mut [BinaryElem32],
    w: &mut [BinaryElem32],
    lambda: BinaryElem32,
) {
    assert_eq!(u.len(), w.len());
    if lambda.poly().value() == 0 {
        for i in 0..u.len() {
            w[i] = w[i].add(&u[i]);
        }
        return;
    }
    if u.len() >= 16 {
        let lut = Gf32NibbleLut::new(lambda);
        for i in 0..u.len() {
            let prod = lut.mul(w[i].poly().value());
            let nu = u[i].poly().value() ^ prod;
            u[i] = BinaryElem32::from_value(nu);
            w[i] = BinaryElem32::from_value(w[i].poly().value() ^ nu);
        }
        return;
    }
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

    let (z0_lo, z0_hi) = clmul64_fast(a_lo, b_lo);
    let (z1_lo, _) = clmul64_fast(a_lo, b_hi);
    let (z2_lo, _) = clmul64_fast(a_hi, b_lo);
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

    let (d0_lo, d0_hi) = clmul64_fast(a_lo, b_lo);
    let (d2_lo, d2_hi) = clmul64_fast(a_hi, b_hi);
    let (dm_lo, dm_hi) = clmul64_fast(a_lo ^ a_hi, b_lo ^ b_hi);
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
const MUL4_LUT: [[u8; 16]; 16] = {
    let mut lut = [[0u8; 16]; 16];
    let mut n = 0usize;
    while n < 16 {
        let mut m = 0usize;
        while m < 16 {
            let mut acc = 0u8;
            let mut bit = 0u32;
            while bit < 4 {
                if ((m >> bit) & 1) != 0 {
                    acc ^= (n as u8) << bit;
                }
                bit += 1;
            }
            lut[n][m] = acc;
            m += 1;
        }
        n += 1;
    }
    lut
};

/// WASM SIMD128 64×64 -> 128 carry-less multiply using `i8x16_swizzle` 4-bit nibble LUTs.
#[cfg(all(
    feature = "hardware-accel",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[inline]
fn clmul64_wasm_simd_u128(a: u64, b: u64) -> u128 {
    use core::arch::wasm32::*;
    unsafe {
        let a_raw = u64x2(a, a);
        let a_lo = v128_and(a_raw, u8x16_splat(0x0F));
        let a_hi = u8x16_shr(a_raw, 4);
        let a_vec = i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(
            a_lo, a_hi,
        );

        let mut acc_even = 0u128;
        let mut acc_odd = 0u128;
        let mut k = 0u32;
        while k < 8 {
            let bk = ((b >> (8 * k)) & 0xFF) as usize;
            let blo = bk & 0xF;
            let bhi = bk >> 4;
            let lut_lo = v128_load(MUL4_LUT[blo].as_ptr() as *const v128);
            let lut_hi = v128_load(MUL4_LUT[bhi].as_ptr() as *const v128);
            let p_lo = i8x16_swizzle(lut_lo, a_vec);
            let p_hi = i8x16_swizzle(lut_hi, a_vec);

            let p_lo_e = u64x2_extract_lane::<0>(p_lo) as u128;
            let p_lo_o = u64x2_extract_lane::<1>(p_lo) as u128;
            let p_hi_e = u64x2_extract_lane::<0>(p_hi) as u128;
            let p_hi_o = u64x2_extract_lane::<1>(p_hi) as u128;

            let shift = 8 * k;
            acc_even ^= (p_lo_e << shift) ^ (p_hi_o << (shift + 8));
            acc_odd ^= (p_lo_o ^ p_hi_e) << shift;
            k += 1;
        }
        acc_even ^ (acc_odd << 4)
    }
}

#[cfg(all(
    feature = "hardware-accel",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[inline]
pub(crate) fn carryless_mul_64_wasm_simd(a: BinaryPoly64, b: BinaryPoly64) -> BinaryPoly128 {
    BinaryPoly128::new(clmul64_wasm_simd_u128(a.value(), b.value()))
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
    if lambda.poly().value() == 0 {
        let mut i = 0;
        while i + 4 <= len {
            unsafe {
                let u_vec = v128_load(u.as_ptr().add(i) as *const v128);
                let w_vec = v128_load(w.as_ptr().add(i) as *const v128);
                v128_store(w.as_mut_ptr().add(i) as *mut v128, v128_xor(w_vec, u_vec));
            }
            i += 4;
        }
        while i < len {
            w[i] = w[i].add(&u[i]);
            i += 1;
        }
        return;
    }

    if len < 16 {
        fft_butterfly_gf32_scalar(u, w, lambda);
        return;
    }

    // Precompute byte-oriented 4-bit nibble LUTs for 16-wide transposed i8x16_swizzle.
    let scalar_lut = Gf32NibbleLut::new(lambda);
    let mut blut = [[[0u8; 16]; 4]; 8];
    let mut k = 0usize;
    while k < 8 {
        let mut n = 0usize;
        while n < 16 {
            let v = scalar_lut.table[k][n];
            blut[k][0][n] = v as u8;
            blut[k][1][n] = (v >> 8) as u8;
            blut[k][2][n] = (v >> 16) as u8;
            blut[k][3][n] = (v >> 24) as u8;
            n += 1;
        }
        k += 1;
    }

    unsafe {
        let mask_0f = u8x16_splat(0x0F);
        let mut v_lut: [[v128; 4]; 8] = [[u8x16_splat(0); 4]; 8];
        let mut k = 0usize;
        while k < 8 {
            v_lut[k][0] = v128_load(blut[k][0].as_ptr() as *const v128);
            v_lut[k][1] = v128_load(blut[k][1].as_ptr() as *const v128);
            v_lut[k][2] = v128_load(blut[k][2].as_ptr() as *const v128);
            v_lut[k][3] = v128_load(blut[k][3].as_ptr() as *const v128);
            k += 1;
        }

        let mut i = 0;
        while i + 16 <= len {
            let w0 = v128_load(w.as_ptr().add(i) as *const v128);
            let w1 = v128_load(w.as_ptr().add(i + 4) as *const v128);
            let w2 = v128_load(w.as_ptr().add(i + 8) as *const v128);
            let w3 = v128_load(w.as_ptr().add(i + 12) as *const v128);

            // Transpose 16 x u32 into 4 byte-planes (b0..b3).
            let t01_02 =
                i8x16_shuffle::<0, 4, 8, 12, 16, 20, 24, 28, 2, 6, 10, 14, 18, 22, 26, 30>(w0, w1);
            let t01_13 =
                i8x16_shuffle::<1, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15, 19, 23, 27, 31>(w0, w1);
            let t23_02 =
                i8x16_shuffle::<0, 4, 8, 12, 16, 20, 24, 28, 2, 6, 10, 14, 18, 22, 26, 30>(w2, w3);
            let t23_13 =
                i8x16_shuffle::<1, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15, 19, 23, 27, 31>(w2, w3);

            let b0 =
                i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(t01_02, t23_02);
            let b2 =
                i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31>(
                    t01_02, t23_02,
                );
            let b1 =
                i8x16_shuffle::<0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23>(t01_13, t23_13);
            let b3 =
                i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31>(
                    t01_13, t23_13,
                );

            let lo0 = v128_and(b0, mask_0f);
            let hi0 = u8x16_shr(b0, 4);
            let lo1 = v128_and(b1, mask_0f);
            let hi1 = u8x16_shr(b1, 4);
            let lo2 = v128_and(b2, mask_0f);
            let hi2 = u8x16_shr(b2, 4);
            let lo3 = v128_and(b3, mask_0f);
            let hi3 = u8x16_shr(b3, 4);

            let r0 = v128_xor(
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[0][0], lo0), i8x16_swizzle(v_lut[1][0], hi0)),
                    v128_xor(i8x16_swizzle(v_lut[2][0], lo1), i8x16_swizzle(v_lut[3][0], hi1)),
                ),
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[4][0], lo2), i8x16_swizzle(v_lut[5][0], hi2)),
                    v128_xor(i8x16_swizzle(v_lut[6][0], lo3), i8x16_swizzle(v_lut[7][0], hi3)),
                ),
            );
            let r1 = v128_xor(
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[0][1], lo0), i8x16_swizzle(v_lut[1][1], hi0)),
                    v128_xor(i8x16_swizzle(v_lut[2][1], lo1), i8x16_swizzle(v_lut[3][1], hi1)),
                ),
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[4][1], lo2), i8x16_swizzle(v_lut[5][1], hi2)),
                    v128_xor(i8x16_swizzle(v_lut[6][1], lo3), i8x16_swizzle(v_lut[7][1], hi3)),
                ),
            );
            let r2 = v128_xor(
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[0][2], lo0), i8x16_swizzle(v_lut[1][2], hi0)),
                    v128_xor(i8x16_swizzle(v_lut[2][2], lo1), i8x16_swizzle(v_lut[3][2], hi1)),
                ),
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[4][2], lo2), i8x16_swizzle(v_lut[5][2], hi2)),
                    v128_xor(i8x16_swizzle(v_lut[6][2], lo3), i8x16_swizzle(v_lut[7][2], hi3)),
                ),
            );
            let r3 = v128_xor(
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[0][3], lo0), i8x16_swizzle(v_lut[1][3], hi0)),
                    v128_xor(i8x16_swizzle(v_lut[2][3], lo1), i8x16_swizzle(v_lut[3][3], hi1)),
                ),
                v128_xor(
                    v128_xor(i8x16_swizzle(v_lut[4][3], lo2), i8x16_swizzle(v_lut[5][3], hi2)),
                    v128_xor(i8x16_swizzle(v_lut[6][3], lo3), i8x16_swizzle(v_lut[7][3], hi3)),
                ),
            );

            // Inverse transpose 4 byte-planes back to 4 x (4 u32).
            let p01_lo =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r0, r1);
            let p01_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(r0, r1);
            let p23_lo =
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(r2, r3);
            let p23_hi =
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(r2, r3);

            let prod0 =
                i8x16_shuffle::<0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23>(p01_lo, p23_lo);
            let prod1 =
                i8x16_shuffle::<8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31>(
                    p01_lo, p23_lo,
                );
            let prod2 =
                i8x16_shuffle::<0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23>(p01_hi, p23_hi);
            let prod3 =
                i8x16_shuffle::<8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31>(
                    p01_hi, p23_hi,
                );

            let u0 = v128_load(u.as_ptr().add(i) as *const v128);
            let u1 = v128_load(u.as_ptr().add(i + 4) as *const v128);
            let u2 = v128_load(u.as_ptr().add(i + 8) as *const v128);
            let u3 = v128_load(u.as_ptr().add(i + 12) as *const v128);

            let nu0 = v128_xor(u0, prod0);
            let nu1 = v128_xor(u1, prod1);
            let nu2 = v128_xor(u2, prod2);
            let nu3 = v128_xor(u3, prod3);

            v128_store(u.as_mut_ptr().add(i) as *mut v128, nu0);
            v128_store(u.as_mut_ptr().add(i + 4) as *mut v128, nu1);
            v128_store(u.as_mut_ptr().add(i + 8) as *mut v128, nu2);
            v128_store(u.as_mut_ptr().add(i + 12) as *mut v128, nu3);

            v128_store(w.as_mut_ptr().add(i) as *mut v128, v128_xor(w0, nu0));
            v128_store(w.as_mut_ptr().add(i + 4) as *mut v128, v128_xor(w1, nu1));
            v128_store(w.as_mut_ptr().add(i + 8) as *mut v128, v128_xor(w2, nu2));
            v128_store(w.as_mut_ptr().add(i + 12) as *mut v128, v128_xor(w3, nu3));

            i += 16;
        }

        while i < len {
            let prod = scalar_lut.mul(w[i].poly().value());
            let nu = u[i].poly().value() ^ prod;
            u[i] = BinaryElem32::from_value(nu);
            w[i] = BinaryElem32::from_value(w[i].poly().value() ^ nu);
            i += 1;
        }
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
