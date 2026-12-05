//! Cross-backend consistency verification harness.
//!
//! Modeled after `commonware-simd`'s `check_consistent`: executes an [`Operation`]
//! on [`Portable`] and on every native SIMD backend supported by the host CPU
//! (e.g. `NativeX86V4`, `NativeX86V3`, `NativeX86Sse` on Zen 4 / Ice Lake; `NativeNeon`
//! on Apple Silicon / ARMv8), asserting bit-exact equality against `Portable`.

use core::fmt::Debug;

use super::core::{BinarySimd, Operation};
use super::portable::Portable;

macro_rules! define_check_consistent {
    ($($backend:ty),* $(,)?) => {
        /// Run `make_op()` on [`Portable`] and on every native backend available on this CPU,
        /// asserting exact equality against the portable reference output.
        ///
        /// Returns the number of backends tested (always at least 1 for `Portable`).
        #[allow(unused_variables, unused_mut)]
        pub fn check_consistent<O, R>(mut make_op: impl FnMut() -> O) -> usize
        where
            O: Operation<Portable, Output = R> $(+ Operation<$backend, Output = R>)*,
            R: PartialEq + Debug,
        {
            let expected = Portable.execute(make_op());
            let mut tested = 1usize;
            $(
                if let Some(token) = <$backend>::new() {
                    let got = token.execute(make_op());
                    assert_eq!(
                        got,
                        expected,
                        "SIMD backend `{}` disagreed with `{}`",
                        <$backend as BinarySimd>::NAME,
                        Portable::NAME,
                    );
                    tested += 1;
                }
            )*
            tested
        }
    };
}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
define_check_consistent!(
    super::x86_v4::NativeX86V4,
    super::x86_v3::NativeX86V3,
    super::x86_sse::NativeX86Sse,
);

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
define_check_consistent!(super::neon::NativeNeon);

#[cfg(not(all(
    feature = "hardware-accel",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
define_check_consistent!();
