//! WASM bindings for Ligerito prover and verifier
//!
//! This module enables running Ligerito in the browser!
//!
//! ## Usage in JavaScript:
//!
//! ```javascript
//! import init, { prove, verify } from './ligerito_wasm.js';
//!
//! async function main() {
//!   // Initialize WASM module
//!   await init();
//!
//!   // Generate a proof
//!   const polynomial = new Uint32Array(4096); // 2^12 elements
//!   for (let i = 0; i < polynomial.length; i++) {
//!     polynomial[i] = Math.floor(Math.random() * 0xFFFFFFFF);
//!   }
//!
//!   const proof = prove(polynomial, 12); // config_size = 12 (2^12)
//!   console.log('Proof size:', proof.length, 'bytes');
//!
//!   // Verify the proof
//!   const isValid = verify(proof, 12);
//!   console.log('Proof is valid:', isValid);
//! }
//! ```

use crate::{
    hardcoded_config_12, hardcoded_config_12_verifier, hardcoded_config_16,
    hardcoded_config_16_verifier, hardcoded_config_20, hardcoded_config_20_verifier,
    hardcoded_config_24, hardcoded_config_24_verifier, hardcoded_config_26,
    hardcoded_config_26_verifier, hardcoded_config_28, hardcoded_config_28_verifier,
    hardcoded_config_30, hardcoded_config_30_verifier, prover::prove_with_transcript,
    transcript::FiatShamir, verifier::verify_with_transcript, FinalizedLigeritoProof,
};
use binary_fields::{BinaryElem128, BinaryElem32};
use std::marker::PhantomData;
use wasm_bindgen::prelude::*;

// Re-export wasm-bindgen-rayon's init_thread_pool for JavaScript
#[cfg(feature = "wasm-parallel")]
pub use wasm_bindgen_rayon::init_thread_pool;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn log(s: &str);
}

macro_rules! console_log {
    ($($t:tt)*) => (log(&format!($($t)*)))
}

/// Create transcript based on type string
fn create_transcript(transcript_type: &str) -> Result<FiatShamir, JsValue> {
    match transcript_type {
        "blake3" => Ok(FiatShamir::new_blake3()),
        "sha256" => Ok(FiatShamir::new_sha256(0)),
        #[cfg(feature = "transcript-merlin")]
        "merlin" => Ok(FiatShamir::new_merlin()),
        #[cfg(feature = "transcript-blake2b")]
        "blake2b" => Ok(FiatShamir::new_blake2b()),
        _ => Err(JsValue::from_str(&format!(
            "Unsupported transcript: {}. Available: blake3, sha256{}{}",
            transcript_type,
            if cfg!(feature = "transcript-merlin") {
                ", merlin"
            } else {
                ""
            },
            if cfg!(feature = "transcript-blake2b") {
                ", blake2b"
            } else {
                ""
            },
        ))),
    }
}

/// Generate a Ligerito proof from a polynomial
///
/// # Arguments
/// * `polynomial` - Polynomial coefficients as u32 array
/// * `config_size` - Log2 of polynomial size (12, 20, or 24)
/// * `transcript` - Optional transcript type: "blake3" (default), "sha256", "merlin", or "blake2b"
///
/// # Returns
/// Serialized proof bytes
///
/// # Example (JavaScript)
/// ```javascript
/// const polynomial = new Uint32Array(4096); // 2^12
/// // Fill with data...
/// const proof = prove(polynomial, 12, "blake3");
/// ```
#[wasm_bindgen]
pub fn prove(
    polynomial: &[u32],
    config_size: u8,
    transcript: Option<String>,
) -> Result<Vec<u8>, JsValue> {
    let transcript_type = transcript.as_deref().unwrap_or("blake3");
    let fs = create_transcript(transcript_type)?;

    // Zero-copy view: BinaryElem32 is #[repr(transparent)] over BinaryPoly32(u32) + Pod
    let poly: &[BinaryElem32] = bytemuck::cast_slice(polynomial);

    // Helper macro to reduce repetition
    macro_rules! prove_with_config {
        ($config_fn:ident, $expected_size:expr) => {{
            let config = $config_fn(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);

            if poly.len() != (1 << $expected_size) {
                return Err(JsValue::from_str(&format!(
                    "Expected {} elements for config_size {}, got {}",
                    1 << $expected_size,
                    $expected_size,
                    poly.len()
                )));
            }

            prove_with_transcript(&config, poly, fs)
                .map_err(|e| JsValue::from_str(&format!("Proving failed: {}", e)))?
        }};
    }

    // Get appropriate config and prove
    let proof = match config_size {
        12 => prove_with_config!(hardcoded_config_12, 12),
        16 => prove_with_config!(hardcoded_config_16, 16),
        20 => prove_with_config!(hardcoded_config_20, 20),
        24 => prove_with_config!(hardcoded_config_24, 24),
        26 => prove_with_config!(hardcoded_config_26, 26),
        28 => prove_with_config!(hardcoded_config_28, 28),
        30 => prove_with_config!(hardcoded_config_30, 30),
        _ => {
            return Err(JsValue::from_str(&format!(
                "Unsupported config_size: {}. Supported: 12, 16, 20, 24, 26, 28, 30",
                config_size
            )));
        }
    };

    // Serialize proof
    bincode::serialize(&proof)
        .map_err(|e| JsValue::from_str(&format!("Serialization failed: {}", e)))
}

/// Verify a Ligerito proof
///
/// # Arguments
/// * `proof_bytes` - Serialized proof bytes (from `prove()`)
/// * `config_size` - Log2 of polynomial size (12, 20, or 24)
/// * `transcript` - Optional transcript type: "blake3" (default), "sha256", "merlin", or "blake2b"
///   Must match the transcript used when generating the proof!
///
/// # Returns
/// true if proof is valid, false otherwise
///
/// # Example (JavaScript)
/// ```javascript
/// const isValid = verify(proofBytes, 12, "blake3");
/// console.log('Valid:', isValid);
/// ```
#[wasm_bindgen]
pub fn verify(
    proof_bytes: &[u8],
    config_size: u8,
    transcript: Option<String>,
) -> Result<bool, JsValue> {
    let transcript_type = transcript.as_deref().unwrap_or("blake3");
    let fs = create_transcript(transcript_type)?;

    // Deserialize proof with explicit type
    let proof: FinalizedLigeritoProof<BinaryElem32, BinaryElem128> =
        bincode::deserialize(proof_bytes)
            .map_err(|e| JsValue::from_str(&format!("Deserialization failed: {}", e)))?;

    // Helper macro to reduce repetition
    macro_rules! verify_with_config {
        ($config_fn:ident) => {{
            let config = $config_fn();
            verify_with_transcript(&config, &proof, fs)
                .map_err(|e| JsValue::from_str(&format!("Verification failed: {}", e)))?
        }};
    }

    // Get appropriate config and verify
    let result = match config_size {
        12 => verify_with_config!(hardcoded_config_12_verifier),
        16 => verify_with_config!(hardcoded_config_16_verifier),
        20 => verify_with_config!(hardcoded_config_20_verifier),
        24 => verify_with_config!(hardcoded_config_24_verifier),
        26 => verify_with_config!(hardcoded_config_26_verifier),
        28 => verify_with_config!(hardcoded_config_28_verifier),
        30 => verify_with_config!(hardcoded_config_30_verifier),
        _ => {
            return Err(JsValue::from_str(&format!(
                "Unsupported config_size: {}. Supported: 12, 16, 20, 24, 26, 28, 30",
                config_size
            )));
        }
    };

    Ok(result)
}

/// Get the expected polynomial size for a given config
///
/// # Example (JavaScript)
/// ```javascript
/// const size = get_polynomial_size(12); // Returns 4096 (2^12)
/// ```
#[wasm_bindgen]
pub fn get_polynomial_size(config_size: u8) -> Result<usize, JsValue> {
    match config_size {
        12 | 16 | 20 | 24 | 28 | 30 => Ok(1 << config_size),
        _ => Err(JsValue::from_str(&format!(
            "Unsupported config_size: {}",
            config_size
        ))),
    }
}

/// Generate random polynomial and prove it entirely within WASM
///
/// This avoids copying large polynomials from JS to WASM, which is crucial
/// for large sizes like 2^28 (1GB of data).
///
/// # Arguments
/// * `config_size` - Log2 of polynomial size (12, 16, 20, 24, 28, 30)
/// * `seed` - Random seed for reproducibility
/// * `transcript` - Optional transcript type: "blake3" (default), "sha256", "merlin", or "blake2b"
///
/// # Returns
/// Serialized proof bytes
#[wasm_bindgen]
pub fn generate_and_prove(
    config_size: u8,
    seed: u64,
    transcript: Option<String>,
) -> Result<Vec<u8>, JsValue> {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let transcript_type = transcript.as_deref().unwrap_or("blake3");
    let fs = create_transcript(transcript_type)?;

    let size: usize = 1 << config_size;
    console_log!("Generating {} random elements in WASM...", size);

    // Generate random polynomial directly in WASM memory
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let poly: Vec<BinaryElem32> = (0..size)
        .map(|_| BinaryElem32::from(rng.gen::<u32>()))
        .collect();

    console_log!("Polynomial generated, starting proof...");

    // Helper macro to reduce repetition
    macro_rules! prove_with_config {
        ($config_fn:ident) => {{
            let config = $config_fn(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
            prove_with_transcript(&config, &poly, fs)
                .map_err(|e| JsValue::from_str(&format!("Proving failed: {}", e)))?
        }};
    }

    // Get appropriate config and prove
    let proof = match config_size {
        12 => prove_with_config!(hardcoded_config_12),
        16 => prove_with_config!(hardcoded_config_16),
        20 => prove_with_config!(hardcoded_config_20),
        24 => prove_with_config!(hardcoded_config_24),
        26 => prove_with_config!(hardcoded_config_26),
        28 => prove_with_config!(hardcoded_config_28),
        30 => prove_with_config!(hardcoded_config_30),
        _ => {
            return Err(JsValue::from_str(&format!(
                "Unsupported config_size: {}. Supported: 12, 16, 20, 24, 26, 28, 30",
                config_size
            )));
        }
    };

    console_log!("Proof generated, serializing...");

    // Serialize proof
    bincode::serialize(&proof)
        .map_err(|e| JsValue::from_str(&format!("Serialization failed: {}", e)))
}

/// Initialize the WASM module (sets up panic hook for better error messages)
#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
    console_log!("Ligerito WASM module initialized");
}

// NOTE: init_thread_pool is re-exported from wasm-bindgen-rayon (see top of file)
// JavaScript can import it as initThreadPool
//
// Example usage:
// ```javascript
// import init, { initThreadPool } from './ligerito.js';
//
// await init();
// const numThreads = await initThreadPool(navigator.hardwareConcurrency || 4);
// console.log(`Initialized ${numThreads} worker threads`);
// ```


/// Browser WebGPU bindings (`--features webgpu-wasm`).
///
/// Holds a single persistent `WebGpuProver` (`wgpu::Device` + compiled WGSL pipelines)
/// across repeated browser proofs (e.g. per-frame or per-batch proving in Web Workers).
#[cfg(feature = "webgpu")]
pub mod webgpu_bindings {
    use super::*;
    use crate::{
        eval_proof::EvalClaim,
        gpu::{device::is_available, WebGpuProver},
        ZkLayout,
    };

    fn prover_config_for(
        config_size: u8,
    ) -> Result<crate::ProverConfig<BinaryElem32, BinaryElem128>, JsValue> {
        let cfg = match config_size {
            12 => hardcoded_config_12(PhantomData, PhantomData),
            16 => hardcoded_config_16(PhantomData, PhantomData),
            20 => hardcoded_config_20(PhantomData, PhantomData),
            24 => hardcoded_config_24(PhantomData, PhantomData),
            26 => hardcoded_config_26(PhantomData, PhantomData),
            28 => hardcoded_config_28(PhantomData, PhantomData),
            30 => hardcoded_config_30(PhantomData, PhantomData),
            _ => {
                return Err(JsValue::from_str(&format!(
                    "Unsupported config_size: {config_size}. Supported: 12, 16, 20, 24, 26, 28, 30"
                )));
            }
        };
        Ok(cfg)
    }

    fn verifier_config_for(config_size: u8) -> Result<crate::VerifierConfig, JsValue> {
        let vcfg = match config_size {
            12 => hardcoded_config_12_verifier(),
            16 => hardcoded_config_16_verifier(),
            20 => hardcoded_config_20_verifier(),
            24 => hardcoded_config_24_verifier(),
            26 => hardcoded_config_26_verifier(),
            28 => hardcoded_config_28_verifier(),
            30 => hardcoded_config_30_verifier(),
            _ => {
                return Err(JsValue::from_str(&format!(
                    "Unsupported config_size: {config_size}. Supported: 12, 16, 20, 24, 26, 28, 30"
                )));
            }
        };
        Ok(vcfg)
    }

    /// Check whether a WebGPU adapter is available in the current browser context.
    #[wasm_bindgen]
    pub async fn is_webgpu_available() -> bool {
        is_available().await
    }

    use std::cell::RefCell;

    /// Persistent browser WebGPU Ligerito prover sharing one `GPUDevice` and compiled WGSL pipelines.
    #[wasm_bindgen]
    pub struct WebGpuLigeritoProver {
        inner: WebGpuProver,
        /// Reusable evaluation-claim buffer across consecutive frames (never borrowed across `.await`).
        claims_scratch: RefCell<Vec<EvalClaim<BinaryElem32>>>,
        /// Reusable serialization buffer across consecutive frames (avoids repeated reallocations).
        ser_scratch: RefCell<Vec<u8>>,
    }

    impl WebGpuLigeritoProver {
        fn serialize_bincode_reusing<T: serde::Serialize>(
            &self,
            value: &T,
        ) -> Result<Vec<u8>, JsValue> {
            let mut buf = self.ser_scratch.take();
            buf.clear();
            let res = bincode::serialize_into(&mut buf, value)
                .map_err(|e| JsValue::from_str(&format!("Serialization failed: {e}")));
            let out = res.map(|()| buf.to_vec());
            self.ser_scratch.replace(buf);
            out
        }

        #[cfg(feature = "postcard-serde")]
        fn serialize_postcard_reusing<T: serde::Serialize>(
            &self,
            value: &T,
        ) -> Result<Vec<u8>, JsValue> {
            let mut buf = self.ser_scratch.take();
            buf.clear();
            let buf = postcard::to_extend(value, buf)
                .map_err(|e| JsValue::from_str(&format!("Postcard serialization failed: {e}")))?;
            let out = buf.to_vec();
            self.ser_scratch.replace(buf);
            Ok(out)
        }
    }

    #[wasm_bindgen]
    impl WebGpuLigeritoProver {
        /// Request a high-performance WebGPU adapter and compile Ligerito's WGSL compute pipelines.
        #[wasm_bindgen(js_name = "create")]
        pub async fn create() -> Result<WebGpuLigeritoProver, JsValue> {
            let inner = WebGpuProver::new_async()
                .await
                .map_err(|e| JsValue::from_str(&format!("WebGPU init failed: {e}")))?;
            Ok(Self {
                inner,
                claims_scratch: RefCell::new(Vec::new()),
                ser_scratch: RefCell::new(Vec::new()),
            })
        }

        /// Active WebGPU adapter name.
        pub fn adapter_name(&self) -> String {
            self.inner.device().capabilities.adapter_name.clone()
        }

        /// Active wgpu backend name (e.g. `"BrowserWebGpu"`).
        pub fn backend(&self) -> String {
            self.inner.device().capabilities.backend.clone()
        }

        /// Probed `max_buffer_size` in bytes.
        pub fn max_buffer_size(&self) -> u64 {
            self.inner.device().capabilities.max_buffer_size
        }

        /// Probed `max_storage_buffer_binding_size` in bytes.
        pub fn max_storage_buffer_binding_size(&self) -> u32 {
            self.inner.device().capabilities.max_storage_buffer_binding_size
        }

        /// Prove a `BinaryElem32` polynomial on WebGPU and return bincode-serialized proof bytes
        /// (async GPU drop-in for `prove()`).
        pub async fn prove(
            &self,
            polynomial: &[u32],
            config_size: u8,
            transcript: Option<String>,
        ) -> Result<Vec<u8>, JsValue> {
            let expected_len = 1usize << (config_size as usize);
            if polynomial.len() != expected_len {
                return Err(JsValue::from_str(&format!(
                    "Expected {expected_len} elements for config_size {config_size}, got {}",
                    polynomial.len()
                )));
            }
            let cfg = prover_config_for(config_size)?;
            let fs = create_transcript(transcript.as_deref().unwrap_or("blake3"))?;
            // Zero-copy view: BinaryElem32 is #[repr(transparent)] over BinaryPoly32(u32) + Pod
            let poly: &[BinaryElem32] = bytemuck::cast_slice(polynomial);
            let proof = self
                .inner
                .prove_with_transcript_async(&cfg, poly, fs)
                .await
                .map_err(|e| JsValue::from_str(&format!("WebGPU prove failed: {e}")))?;
            self.serialize_bincode_reusing(&proof)
        }

        /// Prove a `BinaryElem32` polynomial on WebGPU and return `postcard`-serialized proof bytes.
        #[cfg(feature = "postcard-serde")]
        pub async fn prove_postcard(
            &self,
            polynomial: &[u32],
            config_size: u8,
            transcript: Option<String>,
        ) -> Result<Vec<u8>, JsValue> {
            let expected_len = 1usize << (config_size as usize);
            if polynomial.len() != expected_len {
                return Err(JsValue::from_str(&format!(
                    "Expected {expected_len} elements for config_size {config_size}, got {}",
                    polynomial.len()
                )));
            }
            let cfg = prover_config_for(config_size)?;
            let fs = create_transcript(transcript.as_deref().unwrap_or("blake3"))?;
            let poly: &[BinaryElem32] = bytemuck::cast_slice(polynomial);
            let proof = self
                .inner
                .prove_with_transcript_async(&cfg, poly, fs)
                .await
                .map_err(|e| JsValue::from_str(&format!("WebGPU prove failed: {e}")))?;
            self.serialize_postcard_reusing(&proof)
        }

        /// Prove a `BinaryElem32` polynomial with explicit evaluation claims on WebGPU and return
        /// `postcard`-serialized `FinalizedLigeritoProof` bytes.
        #[cfg(feature = "postcard-serde")]
        #[allow(clippy::too_many_arguments)]
        pub async fn prove_with_evaluations_postcard(
            &self,
            polynomial: &[u32],
            eval_indices: &[u32],
            config_size: u8,
            stmt_label: &str,
            stmt: &[u8],
            transcript: Option<String>,
        ) -> Result<Vec<u8>, JsValue> {
            use crate::Transcript;

            let expected_len = 1usize << (config_size as usize);
            if polynomial.len() != expected_len {
                return Err(JsValue::from_str(&format!(
                    "Expected {expected_len} elements for config_size {config_size}, got {}",
                    polynomial.len()
                )));
            }
            let cfg = prover_config_for(config_size)?;
            let mut fs = create_transcript(transcript.as_deref().unwrap_or("blake3"))?;
            if !stmt_label.is_empty() {
                fs.absorb_bytes(stmt_label.as_bytes(), stmt);
            }
            let poly: &[BinaryElem32] = bytemuck::cast_slice(polynomial);
            let mut claims = self.claims_scratch.take();
            claims.clear();
            claims.reserve(eval_indices.len());
            for &idx_u32 in eval_indices {
                let index = idx_u32 as usize;
                if index >= poly.len() {
                    self.claims_scratch.replace(claims);
                    return Err(JsValue::from_str(&format!(
                        "eval index {index} out of bounds for len {}",
                        poly.len()
                    )));
                }
                claims.push(EvalClaim {
                    index,
                    value: poly[index],
                });
            }
            let proof_res = self
                .inner
                .prove_with_evaluations_async(&cfg, poly, &claims, fs)
                .await;
            self.claims_scratch.replace(claims);
            let proof = proof_res
                .map_err(|e| JsValue::from_str(&format!("WebGPU eval prove failed: {e}")))?;
            self.serialize_postcard_reusing(&proof)
        }

        /// Prove an HVZK `ZkLayout` commitment with public evaluation claims on WebGPU and return
        /// `postcard`-serialized `FinalizedLigeritoProof` bytes (matching `zkdoom` HVZK schemes).
        #[cfg(feature = "postcard-serde")]
        #[allow(clippy::too_many_arguments)]
        pub async fn prove_zk_postcard(
            &self,
            public_words: &[u32],
            private_witness: &[u32],
            config_size: u8,
            public_rows: usize,
            stmt_label: &str,
            stmt: &[u8],
            transcript: Option<String>,
        ) -> Result<Vec<u8>, JsValue> {
            use crate::Transcript;

            let cfg = prover_config_for(config_size)?;
            let vcfg = verifier_config_for(config_size)?;
            let layout = ZkLayout::for_config(&vcfg, public_rows)
                .map_err(|e| JsValue::from_str(&format!("ZkLayout failed: {e:?}")))?;

            let pub_elems: &[BinaryElem32] = bytemuck::cast_slice(public_words);
            let priv_len = private_witness.len().min(layout.private_capacity());
            let priv_elems: &[BinaryElem32] = bytemuck::cast_slice(&private_witness[..priv_len]);

            let mut fs = create_transcript(transcript.as_deref().unwrap_or("blake3"))?;
            if !stmt_label.is_empty() {
                fs.absorb_bytes(stmt_label.as_bytes(), stmt);
            }

            let mut claims = self.claims_scratch.take();
            claims.clear();
            claims.reserve(pub_elems.len());
            for (slot, &value) in pub_elems.iter().enumerate() {
                claims.push(EvalClaim {
                    index: layout.public_index(slot),
                    value,
                });
            }

            let mut rng = rand::thread_rng();
            let proof_res = self
                .inner
                .prove_zk_with_evaluations_async(
                    &cfg,
                    &layout,
                    pub_elems,
                    priv_elems,
                    &claims,
                    fs,
                    &mut rng,
                )
                .await;
            self.claims_scratch.replace(claims);
            let proof = proof_res
                .map_err(|e| JsValue::from_str(&format!("WebGPU HVZK prove failed: {e}")))?;
            self.serialize_postcard_reusing(&proof)
        }
    }
}

#[cfg(feature = "webgpu")]
pub use webgpu_bindings::{is_webgpu_available, WebGpuLigeritoProver};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_polynomial_size() {
        assert_eq!(get_polynomial_size(12).unwrap(), 4096);
        assert_eq!(get_polynomial_size(20).unwrap(), 1048576);
        assert_eq!(get_polynomial_size(24).unwrap(), 16777216);
    }
}
