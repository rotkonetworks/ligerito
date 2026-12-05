//! Runtime & compile-time SIMD backend dispatch.
//!
//! Modeled after `commonware-simd`'s `dispatch!`: selects the widest available
//! hardware execution token on the current CPU and enters its `#[target_feature]`
//! scope once at the outer boundary via [`BinarySimd::execute`].

use super::core::{BinarySimd, Operation};
use super::portable::Portable;

macro_rules! define_dispatch {
    ($($backend:ty),* $(,)?) => {
        /// Execute `op` on the fastest SIMD backend available on this CPU.
        ///
        /// Under `std`, CPU features are detected at runtime via `is_x86_feature_detected!` /
        /// `is_aarch64_feature_detected!`, so plain `cargo build --release` (with no `RUSTFLAGS`)
        /// gets full AVX-512 / AVX2 / PCLMULQDQ / NEON+PMULL acceleration.
        /// Under `no_std`, feature availability is resolved at compile time.
        #[inline(always)]
        pub fn dispatch<O, R>(op: O) -> R
        where
            O: Operation<Portable, Output = R> $(+ Operation<$backend, Output = R>)*,
        {
            $(
                if let Some(token) = <$backend>::new() {
                    return token.execute(op);
                }
            )*
            Portable.execute(op)
        }

        /// Return the human-readable name of the backend selected by [`dispatch`].
        #[inline]
        pub fn active_backend_name() -> &'static str {
            $(
                if <$backend>::new().is_some() {
                    return <$backend as BinarySimd>::NAME;
                }
            )*
            Portable::NAME
        }
    };
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
define_dispatch!(
    super::x86_v4::NativeX86V4,
    super::x86_v3::NativeX86V3,
    super::x86_sse::NativeX86Sse,
);

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
define_dispatch!(super::neon::NativeNeon);

#[cfg(not(all(
    feature = "hardware-accel",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
define_dispatch!();

/// Execute `op` directly on the [`Portable`] scalar/WASM backend (useful for oracle tests).
#[inline(always)]
pub fn test_dispatch<O, R>(op: O) -> R
where
    O: Operation<Portable, Output = R>,
{
    Portable.execute(op)
}
