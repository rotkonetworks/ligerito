//! Pluggable SIMD execution tokens and operation dispatch for binary extension fields.
//!
//! Modeled after `commonware-simd`: each hardware profile is a zero-sized capability token
//! (`Copy + Send + Sync + 'static`) whose construction proves CPU feature availability —
//! via runtime detection under `std`, or compile-time `target_feature` under `no_std`.
//! Entering a kernel through [`BinarySimd::execute`] establishes the target-feature scope
//! once at the outer boundary, so plain `cargo build --release` (no `RUSTFLAGS`) gets full
//! AVX-512 / AVX2 / PCLMULQDQ / NEON+PMULL acceleration.

use crate::elem::{BinaryElem128, BinaryElem32};

/// Pluggable SIMD backend token for GF(2^32) and GF(2^128) field & Additive NTT kernels.
pub trait BinarySimd: Copy + Send + Sync + 'static {
    /// Human-readable backend name (e.g. `"x86-v4"`, `"x86-v3"`, `"x86-sse"`, `"neon"`, `"portable"`).
    const NAME: &'static str;

    /// Number of GF(2^128) elements processed per vector register.
    const GF128_LANES: usize;

    /// Number of GF(2^32) elements processed per vector iteration.
    const GF32_LANES: usize;

    /// Execute an [`Operation`] inside this backend's native target-feature scope.
    fn execute<O: Operation<Self>>(self, op: O) -> O::Output;

    /// Single-element GF(2^128) GHASH multiplication (`x^128 + x^7 + x^2 + x + 1`).
    fn mul_gf128(self, a: BinaryElem128, b: BinaryElem128) -> BinaryElem128;

    /// Elementwise GF(2^128) multiplication: `out[i] = a[i] * b[i]`.
    fn batch_mul_gf128(
        self,
        a: &[BinaryElem128],
        b: &[BinaryElem128],
        out: &mut [BinaryElem128],
    );

    /// Fused multiply-add (AXPY) over GF(2^128): `dst[i] ^= scalar * src[i]`.
    fn axpy_gf128(
        self,
        dst: &mut [BinaryElem128],
        src: &[BinaryElem128],
        scalar: BinaryElem128,
    );

    /// Zero-twiddle GF(2^128) butterfly: `w[i] ^= u[i]`.
    fn fft_butterfly_gf128_zero(self, u: &[BinaryElem128], w: &mut [BinaryElem128]);

    /// GF(2^128) Additive NTT butterfly: `u[i] ^= lambda * w[i]; w[i] ^= u[i]`.
    fn fft_butterfly_gf128(
        self,
        u: &mut [BinaryElem128],
        w: &mut [BinaryElem128],
        lambda: BinaryElem128,
    );

    /// GF(2^128) Additive NTT layer for `half == 2` (`block_size == 4`).
    fn fft_layer_gf128_half2(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]);

    /// GF(2^128) Additive NTT layer for `half == 1` (`block_size == 2`).
    fn fft_layer_gf128_half1(self, data: &mut [BinaryElem128], twiddles: &[BinaryElem128]);

    /// GF(2^32) Additive NTT butterfly: `u[i] ^= lambda * w[i]; w[i] ^= u[i]`.
    fn fft_butterfly_gf32(
        self,
        u: &mut [BinaryElem32],
        w: &mut [BinaryElem32],
        lambda: BinaryElem32,
    );
}

/// Marker trait for x86-64 AVX-512F + AVX-512BW + VPCLMULQDQ backends (`NativeX86V4`).
pub trait X86V4: BinarySimd {}

/// Marker trait for x86-64 AVX2 + VPCLMULQDQ backends (`NativeX86V3`).
pub trait X86V3: BinarySimd {}

/// Marker trait for x86-64 SSE4.1 + PCLMULQDQ backends (`NativeX86Sse`).
pub trait X86Sse: BinarySimd {}

/// Marker trait for AArch64 NEON + AES/PMULL backends (`NativeNeon`).
pub trait Neon: BinarySimd {}

/// Equivalent algorithm paths selected by a concrete [`BinarySimd`] backend token.
///
/// Implement [`Operation::portable`] using `BinarySimd` methods, and optionally override
/// profile-specific paths (`x86_v4`, `x86_v3`, `x86_sse`, `neon`). Closures implementing
/// `FnMut(S) -> R` also implement `Operation<S>` automatically.
pub trait Operation<S: BinarySimd>: Sized {
    type Output;

    fn portable(self, simd: S) -> Self::Output;

    #[inline(always)]
    fn x86_v4(self, simd: S) -> Self::Output
    where
        S: X86V4,
    {
        self.portable(simd)
    }

    #[inline(always)]
    fn x86_v3(self, simd: S) -> Self::Output
    where
        S: X86V3,
    {
        self.portable(simd)
    }

    #[inline(always)]
    fn x86_sse(self, simd: S) -> Self::Output
    where
        S: X86Sse,
    {
        self.portable(simd)
    }

    #[inline(always)]
    fn neon(self, simd: S) -> Self::Output
    where
        S: Neon,
    {
        self.portable(simd)
    }
}

impl<S: BinarySimd, R, F: FnMut(S) -> R> Operation<S> for F {
    type Output = R;

    #[inline(always)]
    fn portable(mut self, simd: S) -> R {
        self(simd)
    }
}
