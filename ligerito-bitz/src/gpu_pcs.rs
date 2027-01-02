//! End-to-end WebGPU-resident BitZ-PCS prover sharing a single `wgpu::Device`.
//!
//! Wires [`ligerito::WebGpuProver`] (RS encode, SHA-256 + BLAKE3 Merkle commit,
//! GPU-resident lifting, basis induction/gluing, sumcheck, and openings) together
//! with [`crate::WebGpuGkrProver`] (workgroup shared-memory bucketed GKR layers
//! `r1 - 1`, `r1 - 2`, `r1 - 3`) on one shared [`GpuDevice`].
//!
//! Produces [`BitzMultiClaimProof`] and [`BitzTensorIpProof`] outputs bit-for-bit
//! identical to CPU [`crate::BitzPcs`], verified by standard `BitzPcs::verify_*`.

use std::sync::Arc;

use ligerito::gpu::GpuDevice;
use ligerito::{
    admit, prover_config_narrow_with_rate, verifier_config_narrow_with_rate, AdmissionPolicy,
    FiatShamir, LinearClaim, Transcript, WebGpuProver,
};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryElem32 as T};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::gkr::{absorb_f, build_nibbles_16, challenge, pow_g};
use crate::gpu_gkr::WebGpuGkrProver;
use crate::pcs::{
    absorb_claim_params, bitify_matrix, expand_u1_and_y_from_v1, prof, select_layout, select_queries_for_rate,
    validate_prime_no_overflow, BitzClaimOpening, BitzError, BitzMultiClaimProof, BitzPcsTimings,
    BitzTensorIpProof, PostCommitClaim, Timer, LOG_INV_RATE,
};
use crate::prime::{mod_add, mod_mul};
use crate::ring_switch::{pack_bits_matrix, ring_switch_claim};

/// End-to-end WebGPU BitZ-PCS prover holding a single shared [`GpuDevice`] for both
/// Ligerito polynomial commitments/sumchecks and bucketed GKR grand products.
pub struct WebGpuBitzPcs {
    gpu: Arc<GpuDevice>,
    ligerito: WebGpuProver,
    gkr: WebGpuGkrProver,
}

impl WebGpuBitzPcs {
    /// Initialize WebGPU once and compile both Ligerito and GKR compute pipelines
    /// asynchronously (works on browser `wasm32` WebGPU and native Vulkan/Metal/DX12).
    pub async fn new_async() -> Result<Self, BitzError> {
        let gpu = Arc::new(
            GpuDevice::new()
                .await
                .map_err(|e| BitzError::PcsError(format!("WebGPU init failed: {e}")))?,
        );
        Ok(Self::from_gpu_device(gpu))
    }

    /// Synchronous native constructor.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, BitzError> {
        pollster::block_on(Self::new_async())
    }

    /// Construct around an already-initialized shared [`Arc<GpuDevice>`].
    pub fn from_gpu_device(gpu: Arc<GpuDevice>) -> Self {
        let ligerito = WebGpuProver::from_device(Arc::clone(&gpu));
        let gkr = WebGpuGkrProver::from_gpu_device(Arc::clone(&gpu));
        Self {
            gpu,
            ligerito,
            gkr,
        }
    }

    /// Access the shared [`GpuDevice`].
    pub fn device(&self) -> &GpuDevice {
        &self.gpu
    }

    /// Clone the shared [`Arc<GpuDevice>`] handle.
    pub fn device_arc(&self) -> Arc<GpuDevice> {
        Arc::clone(&self.gpu)
    }

    /// Access the underlying resident [`WebGpuProver`].
    pub fn ligerito_prover(&self) -> &WebGpuProver {
        &self.ligerito
    }

    /// Access the underlying resident [`WebGpuGkrProver`].
    pub fn gkr_prover(&self) -> &WebGpuGkrProver {
        &self.gkr
    }

    /// Toggle GPU-accelerated bucketed GKR execution live on the resident prover.
    pub fn set_fast_gpu_gkr(&self, enabled: bool) {
        self.gkr.set_fast_gpu_gkr(enabled);
    }

    /// Whether GPU-accelerated bucketed GKR execution is currently enabled.
    pub fn fast_gpu_gkr(&self) -> bool {
        self.gkr.fast_gpu_gkr()
    }

    /// Async WebGPU equivalent of [`crate::BitzPcs::prove_post_commit_hybrid_claims_with_rate`]
    /// with an **async** post-commit claim callback (used by `ligerito-vm` to run nested
    /// GPU commitments like `cm_2` on the same shared `GpuDevice` inside `cm_1`'s callback).
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_post_commit_hybrid_claims_with_rate_async_cb<S, Fut, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        log_inv_rate: usize,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(Arc<Vec<u8>>, FiatShamir, [u8; 32]) -> Fut,
        Fut: core::future::Future<
            Output = Result<(FiatShamir, Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
        >,
    {
        let (proof, aux, _) = self
            .prove_post_commit_hybrid_claims_with_rate_async_cb_timed(
                f,
                rows_f,
                l2,
                bits_per_elem,
                context,
                policy,
                grind_bits,
                log_inv_rate,
                make_claims,
            )
            .await?;
        Ok((proof, aux))
    }

    /// Like [`Self::prove_post_commit_hybrid_claims_with_rate_async_cb`], also returning
    /// structured per-phase wall-clock timings ([`BitzPcsTimings`]).
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_post_commit_hybrid_claims_with_rate_async_cb_timed<S, Fut, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        log_inv_rate: usize,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A, BitzPcsTimings), BitzError>
    where
        S: FnOnce(Arc<Vec<u8>>, FiatShamir, [u8; 32]) -> Fut,
        Fut: core::future::Future<
            Output = Result<(FiatShamir, Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
        >,
    {
        if !(1..=4).contains(&log_inv_rate) {
            return Err(BitzError::InvalidParams(format!(
                "log_inv_rate {log_inv_rate} must be in 1..=4"
            )));
        }
        let (r1, log_poly) = select_layout(rows_f, bits_per_elem, l2)?;
        let l1 = 1usize << r1;
        let r2 = l2.trailing_zeros() as usize;

        let t_bitify_pack = Timer::now();
        let p = prof::start("gpu: bitify");
        let bits = Arc::new(bitify_matrix(f, rows_f, l2, bits_per_elem, l1)?);
        drop(p);
        let p = prof::start("gpu: pack bits");
        let poly = pack_bits_matrix(&bits, l1, l2, 1usize << log_poly);
        drop(p);
        let bitify_pack_ms = t_bitify_pack.elapsed_ms();

        let queries = select_queries_for_rate(policy, grind_bits, log_inv_rate)?;
        let vcfg = verifier_config_narrow_with_rate(log_poly, log_inv_rate, queries);
        admit(&vcfg, grind_bits, policy)
            .map_err(|e| BitzError::InvalidParams(format!("cm1 rejected by policy: {e:?}")))?;
        let pcfg = prover_config_narrow_with_rate::<T, F>(log_poly, log_inv_rate, queries);

        let mut fs = FiatShamir::new_sha256(0);
        fs.absorb_bytes(b"ligerito-bitz-post-commit-v2", context);
        let mut shape = [0u8; 13];
        shape[0] = bits_per_elem as u8;
        shape[1] = r1 as u8;
        shape[2] = r2 as u8;
        shape[3] = log_poly as u8;
        shape[4] = log_inv_rate as u8;
        shape[5..13].copy_from_slice(&(rows_f as u64).to_le_bytes());
        fs.absorb_bytes(b"bitz-shape", &shape);

        let gkr = &self.gkr;
        let bits_arc = Arc::clone(&bits);

        let _p_core = prof::start("gpu: ligerito prove (commit+sumcheck+open+claims)");
        let t_commit = Timer::now();
        let (pcs, (openings, aux, commit_ms, make_claims_ms, gkr_and_ring_switch_ms, t_open_start)) =
            self.ligerito
                .prove_grinded_with_post_commit_linear_claims_async(
                    &pcfg,
                    &poly,
                    fs,
                    grind_bits,
                    |mut fs, root| async move {
                        let commit_ms = t_commit.elapsed_ms();
                        fs.absorb_bytes(b"bitz-root", &root);
                        let t_mc = Timer::now();
                        let p_mc = prof::start("gpu: make_claims (caller closure)");
                        let (mut fs, claims, extra_claims, aux) =
                            make_claims(Arc::clone(&bits_arc), fs, root)
                                .await
                                .map_err(|e| {
                                    ligerito::LigeritoError::InvalidConfig(format!("make_claims: {e}"))
                                })?;
                        drop(p_mc);
                        let make_claims_ms = t_mc.elapsed_ms();
                        let bits_ref: &[u8] = &bits_arc;
                        if claims.is_empty() && extra_claims.is_empty() {
                            return Err(ligerito::LigeritoError::InvalidProof);
                        }
                        let t_gkr = Timer::now();

                    let nib16 = if !claims.is_empty() && l1 >= 16 && r1 >= 4 {
                        Some(build_nibbles_16(bits_ref, l1, l2))
                    } else {
                        None
                    };
                    let nib16_gpu = if gkr.fast_gpu_gkr()
                        && claims.len() > 1
                        && l1.saturating_mul(l2) >= gkr.gpu_cutoff()
                    {
                        match nib16.as_deref() {
                            Some(n) => Some(gkr.acquire_nib16_shared(n).map_err(|e| {
                                ligerito::LigeritoError::InvalidConfig(format!(
                                    "gpu gkr nib16 upload: {e}"
                                ))
                            })?),
                            None => None,
                        }
                    } else {
                        None
                    };

                    let mut lin_claims: Vec<LinearClaim<F>> =
                        Vec::with_capacity(claims.len() + extra_claims.len());
                    let mut openings: Vec<BitzClaimOpening> = Vec::with_capacity(claims.len());
                    let mut mu_buf = Vec::with_capacity(if claims.is_empty() { 0 } else { l2 * 16 });
                    let mut g_mu: Vec<F> = Vec::with_capacity(if claims.is_empty() { 0 } else { l2 });
                    let active_rows = rows_f * bits_per_elem;
                    #[cfg(feature = "parallel")]
                    let mut col_mu_partials: Vec<u128> = Vec::new();

                    for cl in &claims {
                        if cl.v1.len() != rows_f || cl.v2.len() != l2 {
                            return Err(ligerito::LigeritoError::InvalidProof);
                        }
                        if validate_prime_no_overflow(cl.q, l1).is_err() {
                            return Err(ligerito::LigeritoError::InvalidProof);
                        }
                        absorb_claim_params(&mut fs, cl.q, cl.mu, &cl.v1, &cl.v2);

                        let (u1, y) = expand_u1_and_y_from_v1(&cl.v1, bits_per_elem, l1, cl.q);

                        let accumulate_range = |acc: &mut [u128], start: usize, end: usize| {
                            for i in start..end {
                                let ui = u1[i] as u128;
                                if ui != 0 {
                                    let row = &bits_ref[i * l2..(i + 1) * l2];
                                    for (a, &bit) in acc.iter_mut().zip(row.iter()) {
                                        let mask = ((bit & 1) as u128).wrapping_neg();
                                        *a += ui & mask;
                                    }
                                }
                            }
                        };

                        #[cfg(feature = "parallel")]
                        let col_mu = if active_rows * l2 >= 8192 {
                            let n_chunks = rayon::current_num_threads()
                                .max(1)
                                .min(active_rows.max(1));
                            let chunk_rows = active_rows.div_ceil(n_chunks);
                            let actual_chunks = active_rows.div_ceil(chunk_rows);
                            let needed = actual_chunks * l2;
                            col_mu_partials.clear();
                            col_mu_partials.resize(needed, 0u128);
                            col_mu_partials
                                .par_chunks_mut(l2)
                                .enumerate()
                                .for_each(|(c, acc)| {
                                    let start = c * chunk_rows;
                                    let end = (start + chunk_rows).min(active_rows);
                                    accumulate_range(acc, start, end);
                                });
                            let mut out = vec![0u128; l2];
                            for partial in col_mu_partials.chunks_exact(l2) {
                                for (dst, &src) in out.iter_mut().zip(partial.iter()) {
                                    *dst += src;
                                }
                            }
                            out
                        } else {
                            let mut out = vec![0u128; l2];
                            accumulate_range(&mut out, 0, active_rows);
                            out
                        };
                        #[cfg(not(feature = "parallel"))]
                        let col_mu = {
                            let mut out = vec![0u128; l2];
                            accumulate_range(&mut out, 0, active_rows);
                            out
                        };

                        let q = cl.q;
                        let q_u128 = q as u128;
                        let mut check_mu = 0u64;
                        mu_buf.clear();
                        for (&m, &v2j) in col_mu.iter().zip(cl.v2.iter()) {
                            let s_mod = if m < q_u128 {
                                m as u64
                            } else {
                                (m % q_u128) as u64
                            };
                            let v2j_mod = if v2j < q { v2j } else { v2j % q };
                            check_mu = mod_add(check_mu, mod_mul(s_mod, v2j_mod, q), q);
                            mu_buf.extend_from_slice(&m.to_le_bytes());
                        }
                        if check_mu != cl.mu % q {
                            return Err(ligerito::LigeritoError::InvalidProof);
                        }

                        g_mu.clear();
                        #[cfg(feature = "parallel")]
                        if l2 >= 128 {
                            col_mu
                                .par_iter()
                                .with_min_len(32)
                                .map(|&m| pow_g(m))
                                .collect_into_vec(&mut g_mu);
                        } else {
                            g_mu.extend(col_mu.iter().map(|&m| pow_g(m)));
                        }
                        #[cfg(not(feature = "parallel"))]
                        g_mu.extend(col_mu.iter().map(|&m| pow_g(m)));

                        fs.absorb_bytes(b"bitz-col-mu", &mu_buf);

                        let (gkr_proof, red) = gkr
                            .prove_batched_grand_product_with_uploaded_nibbles_async(
                                bits_ref,
                                &y,
                                &g_mu,
                                r1,
                                r2,
                                nib16.as_deref(),
                                nib16_gpu.as_deref(),
                                &mut fs,
                            )
                            .await
                            .map_err(|e| {
                                ligerito::LigeritoError::InvalidConfig(format!("gpu gkr: {e}"))
                            })?;

                        let alpha = challenge(&mut fs);
                        let gamma = challenge(&mut fs);
                        let lin =
                            ring_switch_claim(&red.z, &red.col_claims, l1, l2, alpha, gamma);
                        absorb_f(&mut fs, b"bitz-rs-val", &[lin.value]);
                        lin_claims.push(lin);
                        openings.push(BitzClaimOpening {
                            col_mu,
                            gkr: gkr_proof,
                        });
                    }
                    lin_claims.extend(extra_claims);
                    let gkr_and_ring_switch_ms = t_gkr.elapsed_ms();
                    let t_open_start = Timer::now();

                    Ok((
                        fs,
                        lin_claims,
                        (openings, aux, commit_ms, make_claims_ms, gkr_and_ring_switch_ms, t_open_start),
                    ))
                },
            )
            .await
            .map_err(|e| BitzError::PcsError(format!("{e}")))?;

        let ligerito_open_ms = t_open_start.elapsed_ms();
        let timings = BitzPcsTimings {
            bitify_pack_ms,
            commit_ms,
            make_claims_ms,
            gkr_and_ring_switch_ms,
            ligerito_open_ms,
        };

        Ok((
            BitzMultiClaimProof {
                bits_per_elem,
                rows_f,
                l2,
                r1,
                r2,
                log_poly,
                log_inv_rate: log_inv_rate as u8,
                queries: queries as u32,
                grind_bits,
                openings,
                pcs,
            },
            aux,
            timings,
        ))
    }

    /// Async WebGPU equivalent of [`crate::BitzPcs::prove_post_commit_hybrid_claims_with_rate`].
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_post_commit_hybrid_claims_with_rate_async<S, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        log_inv_rate: usize,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        self.prove_post_commit_hybrid_claims_with_rate_async_cb(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            log_inv_rate,
            |bits, mut fs, root| async move {
                let (claims, extra_claims, aux) = make_claims(&bits, &mut fs, &root)?;
                Ok((fs, claims, extra_claims, aux))
            },
        )
        .await
    }

    /// Async WebGPU equivalent of [`crate::BitzPcs::prove_post_commit_hybrid_claims`].
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_post_commit_hybrid_claims_async<S, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        self.prove_post_commit_hybrid_claims_with_rate_async(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            LOG_INV_RATE,
            make_claims,
        )
        .await
    }

    /// Async WebGPU equivalent of [`crate::BitzPcs::prove_post_commit_claims`].
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_post_commit_claims_async<S, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> Result<(Vec<PostCommitClaim>, A), BitzError>,
    {
        self.prove_post_commit_hybrid_claims_async(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            |_bits, fs, root| {
                let (claims, aux) = make_claims(fs, root)?;
                Ok((claims, Vec::new(), aux))
            },
        )
        .await
    }

    /// Async WebGPU equivalent of [`crate::BitzPcs::prove_tensor_ip`].
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_tensor_ip_async(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        v1: &[u64],
        v2: &[u64],
        q: u64,
        mu: u64,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<BitzTensorIpProof, BitzError> {
        let (r1, _log_poly) = select_layout(rows_f, bits_per_elem, l2)?;
        let l1 = 1usize << r1;
        validate_prime_no_overflow(q, l1)?;
        let (multi, ()) = self
            .prove_post_commit_claims_async(
                f,
                rows_f,
                l2,
                bits_per_elem,
                context,
                policy,
                grind_bits,
                |_fs, _root| {
                    Ok((
                        vec![PostCommitClaim {
                            q,
                            v1: v1.to_vec(),
                            v2: v2.to_vec(),
                            mu,
                        }],
                        (),
                    ))
                },
            )
            .await?;
        let op = multi
            .openings
            .into_iter()
            .next()
            .ok_or_else(|| BitzError::PcsError("missing tensor-ip opening".into()))?;
        Ok(BitzTensorIpProof {
            bits_per_elem: multi.bits_per_elem,
            rows_f: multi.rows_f,
            r1: multi.r1,
            r2: multi.r2,
            log_poly: multi.log_poly,
            log_inv_rate: multi.log_inv_rate,
            queries: multi.queries,
            grind_bits: multi.grind_bits,
            col_mu: op.col_mu,
            gkr: op.gkr,
            pcs: multi.pcs,
        })
    }

    /// Synchronous native wrapper around [`Self::prove_post_commit_hybrid_claims_with_rate_async`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_hybrid_claims_with_rate<S, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        log_inv_rate: usize,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        pollster::block_on(self.prove_post_commit_hybrid_claims_with_rate_async(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            log_inv_rate,
            make_claims,
        ))
    }

    /// Synchronous native wrapper around [`Self::prove_post_commit_hybrid_claims_async`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_hybrid_claims<S, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        pollster::block_on(self.prove_post_commit_hybrid_claims_async(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            make_claims,
        ))
    }

    /// Synchronous native wrapper around [`Self::prove_post_commit_claims_async`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_claims<S, A>(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> Result<(Vec<PostCommitClaim>, A), BitzError>,
    {
        pollster::block_on(self.prove_post_commit_claims_async(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            make_claims,
        ))
    }

    /// Synchronous native wrapper around [`Self::prove_tensor_ip_async`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_tensor_ip(
        &self,
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        v1: &[u64],
        v2: &[u64],
        q: u64,
        mu: u64,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<BitzTensorIpProof, BitzError> {
        pollster::block_on(self.prove_tensor_ip_async(
            f,
            rows_f,
            l2,
            bits_per_elem,
            v1,
            v2,
            q,
            mu,
            context,
            policy,
            grind_bits,
        ))
    }
}
