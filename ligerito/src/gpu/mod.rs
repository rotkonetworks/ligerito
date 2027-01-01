//! WebGPU acceleration for Ligerito polynomial commitment scheme.
//!
//! Provides resident GPU implementations of core Ligerito operations:
//! - Non-systematic binary-field Reed-Solomon encoding (GF(2^32) and GF(2^128))
//! - Fused SHA-256 row hashing and BLAKE3 Merkle tree commitment
//! - Resident query openings (rows + deduplicated batched Merkle siblings)
//! - Adapter limit probing via [`DeviceLimits::probe`]

#[cfg(feature = "webgpu")]
pub mod device;

#[cfg(feature = "webgpu")]
pub mod commit;

#[cfg(feature = "webgpu")]
pub mod prover;

#[cfg(feature = "webgpu")]
pub mod fft;

#[cfg(feature = "webgpu")]
pub mod sumcheck;

#[cfg(feature = "webgpu")]
pub mod buffers;

#[cfg(feature = "webgpu")]
pub mod shaders;

#[cfg(feature = "webgpu")]
pub use commit::{GpuCommitment, WebGpuCommitBackend};

#[cfg(feature = "webgpu")]
pub use prover::{GpuProverError, WebGpuProver};

#[cfg(feature = "webgpu")]
pub use device::{CommitBufferPlan, DeviceLimits, GpuCapabilities, GpuDevice, GpuError};

/// Check if WebGPU is available in the current environment.
#[cfg(feature = "webgpu")]
pub async fn is_webgpu_available() -> bool {
    device::is_available().await
}

/// Stub for when WebGPU feature is disabled.
#[cfg(not(feature = "webgpu"))]
pub async fn is_webgpu_available() -> bool {
    false
}
