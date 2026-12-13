//! Bare-metal GF(2^128) arithmetic in GHASH form (x^128 + x^7 + x^2 + x + 1).
//!
//! Derived from Succinct Labs' Flock (`crates/flock-field/src/gf2_128.rs`).
//! Uses ARM64 `PMULL` (6 instructions per mul) on Apple Silicon / modern mobile
//! ARMv8-A, `PCLMULQDQ` on x86-64, and a branchless 4-bit-windowed carry-less
//! multiplier on WebAssembly and other portable targets.

use core::ops::{Add, AddAssign, BitXor, BitXorAssign, Mul, MulAssign};

/// An element of GF(2^128) = GF(2)[x] / (x^128 + x^7 + x^2 + x + 1).
///
/// `lo` holds coefficients x^0..x^63; `hi` holds coefficients x^64..x^127.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(C, align(16))]
pub struct F128 {
    pub lo: u64,
    pub hi: u64,
}

impl F128 {
    pub const ZERO: Self = Self { lo: 0, hi: 0 };
    pub const ONE: Self = Self { lo: 1, hi: 0 };

    #[inline(always)]
    pub const fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi }
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.lo == 0 && self.hi == 0
    }

    #[inline(always)]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.lo.to_le_bytes());
        out[8..].copy_from_slice(&self.hi.to_le_bytes());
        out
    }

    #[inline(always)]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Self {
        let lo = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let hi = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        Self { lo, hi }
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        self * self
    }

    /// Multiplicative inverse via Fermat's little theorem: x^(2^128 - 2).
    /// Only used during one-time NTT setup (never in hot sign/verify paths).
    pub fn inv(self) -> Self {
        debug_assert!(!self.is_zero(), "division by zero in GF(2^128)");
        let mut r = Self::ONE;
        let mut cur = self.square();
        for _ in 1..128 {
            r *= cur;
            cur = cur.square();
        }
        r
    }

    /// Portable reference multiply (exposed for cross-checking against SIMD).
    #[inline]
    pub fn mul_portable(self, rhs: Self) -> Self {
        ghash_mul_portable(self, rhs)
    }
}

impl Add for F128 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            lo: self.lo ^ rhs.lo,
            hi: self.hi ^ rhs.hi,
        }
    }
}

impl AddAssign for F128 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.lo ^= rhs.lo;
        self.hi ^= rhs.hi;
    }
}

impl BitXor for F128 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl BitXorAssign for F128 {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
}

// `F128 { lo, hi }` (repr C, align 16) and `BinaryElem128` (repr transparent over `u128`) hold the
// same GHASH element in the same 16 bytes on little-endian targets.
#[cfg(target_endian = "little")]
const _: () = assert!(
    core::mem::size_of::<F128>() == core::mem::size_of::<ligerito_binary_fields::BinaryElem128>()
        && core::mem::align_of::<ligerito_binary_fields::BinaryElem128>()
            <= core::mem::align_of::<F128>()
);

/// Reinterpret `F128` slices as `BinaryElem128` for the shared SIMD kernels.
#[cfg(target_endian = "little")]
#[inline(always)]
pub fn as_elem128_mut(s: &mut [F128]) -> &mut [ligerito_binary_fields::BinaryElem128] {
    // SAFETY: equal size, compatible alignment (checked above), and every bit pattern is valid
    // for both types; `lo` is the low 64 bits of the `u128` on little-endian.
    unsafe { core::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), s.len()) }
}

impl Mul for F128 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            // SAFETY: compile-time cfg guarantees ARMv8 PMULL (`aes`) support.
            unsafe { ghash_mul_aarch64(self, rhs) }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
        {
            // SAFETY: compile-time cfg guarantees PCLMULQDQ support.
            unsafe { ghash_mul_x86_64(self, rhs) }
        }
        // x86-64 built without `+pclmulqdq` (plain `cargo build --release`): detect at runtime.
        // `is_x86_feature_detected!` is a cached atomic load, so the branch is effectively free.
        #[cfg(all(
            target_arch = "x86_64",
            not(target_feature = "pclmulqdq"),
            feature = "std",
            feature = "hardware-accel"
        ))]
        {
            if std::arch::is_x86_feature_detected!("pclmulqdq")
                && std::arch::is_x86_feature_detected!("sse4.1")
            {
                // SAFETY: both features were just detected on this CPU.
                return unsafe { ghash_mul_x86_64(self, rhs) };
            }
            ghash_mul_portable(self, rhs)
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
            all(target_arch = "x86_64", feature = "std", feature = "hardware-accel"),
        )))]
        {
            ghash_mul_portable(self, rhs)
        }
    }
}

impl MulAssign for F128 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// Fold the upper 128 bits (r2:r3) into the lower 128 bits (r0:r1) mod x^128+x^7+x^2+x+1.
#[inline(always)]
pub fn ghash_reduce(r0: u64, r1: u64, r2: u64, r3: u64) -> F128 {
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

    F128 {
        lo: r0 ^ t_lo ^ corr,
        hi: r1 ^ t_hi,
    }
}

/// 64×64 carry-less multiply via 4-bit windowing (16 iterations, branchless).
/// ~4× faster than bit-by-bit on WebAssembly and scalar targets.
#[inline(always)]
fn clmul64_portable(a: u64, b: u64) -> (u64, u64) {
    // Precompute a * n for 4-bit nibbles n ∈ [0..16).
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

/// Portable Karatsuba 3-clmul GHASH multiplication.
#[inline]
pub fn ghash_mul_portable(a: F128, b: F128) -> F128 {
    let (d0_lo, d0_hi) = clmul64_portable(a.lo, b.lo);
    let (d2_lo, d2_hi) = clmul64_portable(a.hi, b.hi);
    let (dm_lo, dm_hi) = clmul64_portable(a.lo ^ a.hi, b.lo ^ b.hi);
    let d1_lo = dm_lo ^ d0_lo ^ d2_lo;
    let d1_hi = dm_hi ^ d0_hi ^ d2_hi;
    ghash_reduce(d0_lo, d0_hi ^ d1_lo, d2_lo ^ d1_hi, d2_hi)
}

/// ARM64 Binius-style 6-PMULL GHASH multiplication (from Flock `gf2_128/aarch64.rs`).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn ghash_mul_aarch64(a: F128, b: F128) -> F128 {
    use core::arch::aarch64::{
        uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_p64,
    };
    use core::mem::transmute;

    #[inline(always)]
    unsafe fn pmull(x: u64, y: u64) -> uint64x2_t {
        unsafe { transmute::<u128, uint64x2_t>(vmull_p64(x, y)) }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let t0 = pmull(a.lo, b.lo);
        let t1a = pmull(a.lo, b.hi);
        let t1b = pmull(a.hi, b.lo);
        let t2 = pmull(a.hi, b.hi);
        let mut t1 = veorq_u64(t1a, t1b);

        let t2_shifted = vextq_u64::<1>(zero, t2);
        t1 = veorq_u64(t1, t2_shifted);
        let t2_red = pmull(vgetq_lane_u64::<1>(t2), 0x87);
        t1 = veorq_u64(t1, t2_red);

        let mut t0 = t0;
        let t1_shifted = vextq_u64::<1>(zero, t1);
        t0 = veorq_u64(t0, t1_shifted);
        let t1_red = pmull(vgetq_lane_u64::<1>(t1), 0x87);
        t0 = veorq_u64(t0, t1_red);

        F128 {
            lo: vgetq_lane_u64::<0>(t0),
            hi: vgetq_lane_u64::<1>(t0),
        }
    }
}

/// x86-64 Karatsuba + Barrett PCLMULQDQ GHASH multiplication.
///
/// `#[target_feature]` lets it be called after runtime detection; when the crate is built with
/// `+pclmulqdq` the caller has the feature too and LLVM inlines it as before.
#[cfg(all(
    target_arch = "x86_64",
    any(target_feature = "pclmulqdq", all(feature = "std", feature = "hardware-accel"))
))]
#[inline]
#[target_feature(enable = "pclmulqdq,sse4.1")]
unsafe fn ghash_mul_x86_64(a: F128, b: F128) -> F128 {
    use core::arch::x86_64::{
        _mm_clmulepi64_si128, _mm_extract_epi64, _mm_set_epi64x, _mm_xor_si128,
    };

    unsafe {
        let va = _mm_set_epi64x(a.hi as i64, a.lo as i64);
        let vb = _mm_set_epi64x(b.hi as i64, b.lo as i64);
        let d0 = _mm_clmulepi64_si128::<0x00>(va, vb);
        let d2 = _mm_clmulepi64_si128::<0x11>(va, vb);
        let t1a = _mm_clmulepi64_si128::<0x01>(va, vb);
        let t1b = _mm_clmulepi64_si128::<0x10>(va, vb);
        let d1 = _mm_xor_si128(t1a, t1b);

        let r0 = _mm_extract_epi64::<0>(d0) as u64;
        let r1 = (_mm_extract_epi64::<1>(d0) ^ _mm_extract_epi64::<0>(d1)) as u64;
        let r2 = (_mm_extract_epi64::<0>(d2) ^ _mm_extract_epi64::<1>(d1)) as u64;
        let r3 = _mm_extract_epi64::<1>(d2) as u64;
        ghash_reduce(r0, r1, r2, r3)
    }
}
