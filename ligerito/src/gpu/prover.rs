//! End-to-end resident WebGPU Ligerito prover.
//!
//! Keeps `poly`, all RS-encoded matrices, all Merkle trees, folded message
//! vectors `v`, and sumcheck basis polynomials `basis` resident in GPU memory.
//! Only 32-byte Merkle roots, tiny workgroup partial sums, `Q` opened rows +
//! deduplicated Merkle siblings, and the small final `yr` vector cross the
//! GPU <-> host/WASM boundary.
//!
//! Produces proofs bit-for-bit identical to [`crate::prove_with_transcript`]
//! and [`crate::prove_with_evaluations`], verified by the standard CPU/WASM
//! [`crate::verify_with_transcript`] and [`crate::verify_with_evaluations`].

use core::any::TypeId;
use std::sync::Arc;

use binary_fields::{BinaryElem128, BinaryElem32, BinaryFieldElement};
use bytemuck::{Pod, Zeroable};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use thiserror::Error;
use wgpu::util::DeviceExt;
use wgpu::{
    BindGroupLayout, Buffer, BufferDescriptor, BufferUsages, ComputePipeline,
    PipelineLayoutDescriptor,
};

use crate::{
    data_structures::finalize,
    eval_proof::{absorb_claims, absorb_linear_claims, EvalClaim, EvalSumcheckRound, LinearClaim},
    ligero::ligero_commit,
    sumcheck_polys::{fold_lsb_in_place, precompute_alpha_powers, product_round_coeffs, tensorized_dot_product},
    transcript::{FiatShamir, Transcript, QUERY_GRIND_DOMAIN},
    utils::{eq_table_lsb, eval_sk_at_vks, partial_eval_lift},
    FinalLigeroProof, FinalizedLigeritoProof, GrindedLigeritoProof, LigeritoError, LigeritoProof,
    ProverConfig, RecursiveLigeroCommitment, RecursiveLigeroProof, RecursiveLigeroWitness,
    SumcheckTranscript,
};

#[cfg(feature = "parallel")]
use crate::sumcheck_polys::induce_sumcheck_poly_parallel_fast as induce_sumcheck_poly_auto;
#[cfg(not(feature = "parallel"))]
use crate::sumcheck_polys::induce_sumcheck_poly as induce_sumcheck_poly_auto;

use super::commit::{GpuCommitment, WebGpuCommitBackend};
use super::device::{GpuDevice, GpuError, MIN_WORKGROUP_SIZE_X};
use super::shaders;

const GF128_BYTES: usize = 16;

/// Default vector-length threshold (in GF(2^128) elements) below which the
/// recursive sumcheck + small recursive commitments hand off to host CPU to
/// avoid per-round WebGPU fence/readback latency dominating tiny vectors.
#[cfg(not(target_arch = "wasm32"))]
pub const DEFAULT_GPU_SUMCHECK_CPU_CUTOFF: usize = 131_072;
/// On multi-threaded browser WASM, avoid ~15–20 tiny Dawn `mapAsync` fences
/// while keeping initial RS+Merkle commit on GPU.
#[cfg(all(target_arch = "wasm32", feature = "parallel"))]
pub const DEFAULT_GPU_SUMCHECK_CPU_CUTOFF: usize = 16_384;
/// On single-threaded browser WASM, keep smaller vectors on GPU longer, handing
/// off only once per-round Dawn IPC `mapAsync` overhead dominates compute.
#[cfg(all(target_arch = "wasm32", not(feature = "parallel")))]
pub const DEFAULT_GPU_SUMCHECK_CPU_CUTOFF: usize = 2_048;

enum WitnessPrev<U: BinaryFieldElement + Send + Sync + Pod + 'static> {
    Gpu(GpuCommitment<U>),
    Cpu(RecursiveLigeroWitness<U>),
}

impl<U: BinaryFieldElement + Send + Sync + Pod + 'static> WitnessPrev<U> {
    fn num_rows(&self) -> usize {
        match self {
            Self::Gpu(w) => w.num_rows(),
            Self::Cpu(w) => w.num_rows(),
        }
    }

    async fn open_queries_async(
        &self,
        queries: &[usize],
    ) -> Result<(Vec<Vec<U>>, ligerito_merkle::BatchedMerkleProof), GpuError> {
        match self {
            Self::Gpu(w) => w.open_queries_async(queries).await,
            Self::Cpu(w) => {
                let opened_rows = queries.iter().map(|&q| w.row(q)).collect();
                let merkle_proof = w.tree.prove(queries);
                Ok((opened_rows, merkle_proof))
            }
        }
    }
}

/// Typed error for resident WebGPU proving.
#[derive(Debug, Error)]
pub enum GpuProverError {
    #[error(transparent)]
    Gpu(#[from] GpuError),

    #[error(transparent)]
    Prover(#[from] LigeritoError),

    #[error("WebGPU prover requires a 128-bit extension field U, got {bit_width}-bit")]
    UnsupportedExtensionField { bit_width: usize },
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct LiftParams {
    num_rows: u32,
    num_cols: u32,
    _pad0: u32,
    _pad1: u32,
}
unsafe impl Pod for LiftParams {}
unsafe impl Zeroable for LiftParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct InduceParams {
    basis_len: u32,
    log_dim: u32,
    num_queries: u32,
    glue_mode: u32,
    beta: [u32; 4],
}
unsafe impl Pod for InduceParams {}
unsafe impl Zeroable for InduceParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct SumcheckParams {
    half_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    challenge: [u32; 4],
}
unsafe impl Pod for SumcheckParams {}
unsafe impl Zeroable for SumcheckParams {}

struct ProverPipelines {
    lift_gf32_layout: BindGroupLayout,
    lift_gf32: ComputePipeline,

    lift_gf128_layout: BindGroupLayout,
    lift_gf128: ComputePipeline,

    induce_layout: BindGroupLayout,
    induce_and_glue_basis: ComputePipeline,

    sumcheck_layout: BindGroupLayout,
    sumcheck_round_reduce: ComputePipeline,
    fold_lsb_pair: ComputePipeline,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl ProverPipelines {
    fn compile(device: &wgpu::Device) -> Self {
        let lift_gf32_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_lift_gf32_bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        });
        let lift_gf32_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_lift_gf32_pl"),
            bind_group_layouts: &[&lift_gf32_layout],
            push_constant_ranges: &[],
        });
        let lift_gf32_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_prover_lift_gf32"),
            source: wgpu::ShaderSource::Wgsl(shaders::get_prover_lift_gf32_shader_source().into()),
        });
        let lift_gf32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("partial_eval_lift_gf32_to_gf128"),
            layout: Some(&lift_gf32_pl),
            module: &lift_gf32_mod,
            entry_point: Some("partial_eval_lift_gf32_to_gf128"),
            compilation_options: Default::default(),
            cache: None,
        });

        let lift_gf128_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_lift_gf128_bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        });
        let lift_gf128_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_lift_gf128_pl"),
            bind_group_layouts: &[&lift_gf128_layout],
            push_constant_ranges: &[],
        });
        let lift_gf128_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_prover_lift_gf128"),
            source: wgpu::ShaderSource::Wgsl(
                shaders::get_prover_lift_gf128_shader_source().into(),
            ),
        });
        let lift_gf128 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("partial_eval_lift_gf128_to_gf128"),
            layout: Some(&lift_gf128_pl),
            module: &lift_gf128_mod,
            entry_point: Some("partial_eval_lift_gf128_to_gf128"),
            compilation_options: Default::default(),
            cache: None,
        });

        let induce_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_induce_basis_bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
            ],
        });
        let induce_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_induce_basis_pl"),
            bind_group_layouts: &[&induce_layout],
            push_constant_ranges: &[],
        });
        let induce_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_prover_induce_basis"),
            source: wgpu::ShaderSource::Wgsl(
                shaders::get_prover_induce_basis_shader_source().into(),
            ),
        });
        let induce_and_glue_basis =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("induce_and_glue_basis_gf128"),
                layout: Some(&induce_pl),
                module: &induce_mod,
                entry_point: Some("induce_and_glue_basis_gf128"),
                compilation_options: Default::default(),
                cache: None,
            });

        let sumcheck_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_prover_sumcheck_bgl"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4),
            ],
        });
        let sumcheck_pl = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_prover_sumcheck_pl"),
            bind_group_layouts: &[&sumcheck_layout],
            push_constant_ranges: &[],
        });
        let sumcheck_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_prover_sumcheck"),
            source: wgpu::ShaderSource::Wgsl(shaders::get_prover_sumcheck_shader_source().into()),
        });
        let sumcheck_round_reduce =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("sumcheck_round_reduce_gf128"),
                layout: Some(&sumcheck_pl),
                module: &sumcheck_mod,
                entry_point: Some("sumcheck_round_reduce_gf128"),
                compilation_options: Default::default(),
                cache: None,
            });
        let fold_lsb_pair = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fold_lsb_pair_gf128"),
            layout: Some(&sumcheck_pl),
            module: &sumcheck_mod,
            entry_point: Some("fold_lsb_pair_gf128"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            lift_gf32_layout,
            lift_gf32,
            lift_gf128_layout,
            lift_gf128,
            induce_layout,
            induce_and_glue_basis,
            sumcheck_layout,
            sumcheck_round_reduce,
            fold_lsb_pair,
        }
    }
}

/// Build the 4 × 256 byte-lookup table for `BinaryElem128::from(BinaryElem32)`
/// directly from `ligerito-binary-fields` so GPU lifting is guaranteed bit-exact.
fn build_embed_gf32_to_gf128_lut() -> Vec<BinaryElem128> {
    let mut lut = Vec::with_capacity(4 * 256);
    for chunk in 0..4u32 {
        let shift = chunk * 8;
        for byte in 0..256u32 {
            lut.push(BinaryElem128::from(BinaryElem32::from(byte << shift)));
        }
    }
    lut
}

/// Precompute `s_j(from_bits(q))` lifted to `U` for every query `q` and bit `0..log_dim`.
fn compute_sks_x_lifted<F, U>(log_dim: usize, sks_vks: &[F], queries: &[usize]) -> Vec<U>
where
    F: BinaryFieldElement,
    U: BinaryFieldElement + From<F>,
{
    if log_dim == 0 || queries.is_empty() {
        return vec![U::zero()];
    }
    let mut out = Vec::with_capacity(queries.len() * log_dim);
    let mut sks_x = vec![F::zero(); log_dim];
    for &query in queries {
        sks_x[0] = F::from_bits(query as u64);
        for j in 1..log_dim {
            let s_prev = sks_x[j - 1];
            sks_x[j] = s_prev.mul(&s_prev).add(&sks_vks[j - 1].mul(&s_prev));
        }
        for &val in &sks_x {
            out.push(U::from(val));
        }
    }
    out
}

/// End-to-end resident WebGPU Ligerito prover.
///
/// Reuses compiled WGSL pipelines and the 16 KiB GF(2^32) -> GF(2^128) field
/// embedding table across proofs.
pub struct WebGpuProver {
    gpu: Arc<GpuDevice>,
    commit_backend: WebGpuCommitBackend,
    pipelines: ProverPipelines,
    embed_lut_buf: Buffer,
    cpu_cutoff: usize,
}

impl WebGpuProver {
    /// Probe adapter limits, initialize WebGPU, and compile all prover pipelines.
    pub async fn new_async() -> Result<Self, GpuError> {
        let gpu = Arc::new(GpuDevice::new().await?);
        Ok(Self::from_device(gpu))
    }

    /// Construct a prover around an already-initialized [`GpuDevice`].
    pub fn from_device(gpu: Arc<GpuDevice>) -> Self {
        let commit_backend = WebGpuCommitBackend::from_device(Arc::clone(&gpu));
        let pipelines = ProverPipelines::compile(&gpu.device);
        let lut = build_embed_gf32_to_gf128_lut();
        let embed_lut_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_embed_gf32_lut"),
                contents: bytemuck::cast_slice(&lut),
                usage: BufferUsages::STORAGE,
            });
        Self {
            gpu,
            commit_backend,
            pipelines,
            embed_lut_buf,
            cpu_cutoff: DEFAULT_GPU_SUMCHECK_CPU_CUTOFF,
        }
    }

    /// Override the vector-length threshold (in GF(2^128) elements) below which
    /// recursive sumcheck + small recursive commits run on CPU instead of GPU.
    /// Setting `0` forces all recursive rounds onto GPU shaders (useful for tests).
    pub fn with_cpu_cutoff(mut self, cutoff: usize) -> Self {
        self.cpu_cutoff = cutoff;
        self
    }

    /// Current hybrid GPU->CPU cutoff for recursive sumcheck rounds.
    pub fn cpu_cutoff(&self) -> usize {
        self.cpu_cutoff
    }

    /// Synchronous native constructor.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    /// Access the underlying probed [`GpuDevice`].
    pub fn device(&self) -> &GpuDevice {
        &self.gpu
    }

    /// Clone the shared [`Arc<GpuDevice>`] handle (e.g. to share one WebGPU device
    /// across `WebGpuProver` and `WebGpuGkrProver`).
    pub fn device_arc(&self) -> Arc<GpuDevice> {
        Arc::clone(&self.gpu)
    }

    /// Prove with a caller-supplied transcript (no evaluation claims) fully on GPU.
    pub async fn prove_with_transcript_async<T, U>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        mut fs: impl Transcript,
    ) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
    {
        let (proof, _) = self
            .prove_inner_async(config, poly, &mut fs, |_| Vec::new())
            .await?;
        Ok(proof)
    }

    /// Prove the commitment together with evaluation claims `P(z_k) = v_k` on GPU.
    pub async fn prove_with_evaluations_async<T, U>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        claims: &[EvalClaim<T>],
        mut fs: impl Transcript,
    ) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
    {
        let (proof, _) = self
            .prove_inner_async(config, poly, &mut fs, |_| claims.to_vec())
            .await?;
        Ok(proof)
    }

    /// Async WebGPU equivalent of [`crate::prove_with_post_commit_claims`].
    ///
    /// Commits to `poly` on GPU first, absorbs `cm_0.root` into `fs`, invokes
    /// `select_indices(&mut fs)` to choose post-commit evaluation coordinates, and
    /// opens those claims inside the same GPU proof.
    pub async fn prove_with_post_commit_claims_async<T, U, F, S>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        mut fs: F,
        select_indices: S,
    ) -> Result<(FinalizedLigeritoProof<T, U>, Vec<EvalClaim<T>>), GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        F: Transcript,
        S: FnOnce(&mut F) -> Vec<usize>,
    {
        self.prove_inner_async(config, poly, &mut fs, |tr| {
            select_indices(tr)
                .into_iter()
                .map(|index| EvalClaim {
                    index,
                    value: if index < poly.len() {
                        poly[index]
                    } else {
                        T::zero()
                    },
                })
                .collect()
        })
        .await
    }

    /// Async WebGPU equivalent of [`crate::prove_zk_with_evaluations`].
    ///
    /// Packs `public_data` + `private_witness` with HVZK blinding rows via
    /// [`crate::zk::pack_zk_poly`], enforces all claims target public indices, and
    /// proves on GPU.
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_zk_with_evaluations_async<T, U, F>(
        &self,
        config: &ProverConfig<T, U>,
        layout: &crate::ZkLayout,
        public_data: &[T],
        private_witness: &[T],
        claims: &[EvalClaim<T>],
        fs: F,
        rng: &mut impl rand::RngCore,
    ) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        F: Transcript,
    {
        if claims.iter().any(|c| !layout.is_public_index(c.index)) {
            return Err(LigeritoError::InvalidProof.into());
        }
        let poly = crate::zk::pack_zk_poly(layout, public_data, private_witness, rng)?;
        self.prove_with_evaluations_async(config, &poly, claims, fs)
            .await
    }

    /// Synchronous native wrapper around [`Self::prove_with_transcript_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prove_with_transcript<T, U>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        fs: impl Transcript,
    ) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
    {
        pollster::block_on(self.prove_with_transcript_async(config, poly, fs))
    }

    /// Synchronous native wrapper around [`Self::prove_with_evaluations_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prove_with_evaluations<T, U>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        claims: &[EvalClaim<T>],
        fs: impl Transcript,
    ) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
    {
        pollster::block_on(self.prove_with_evaluations_async(config, poly, claims, fs))
    }

    /// Synchronous native wrapper around [`Self::prove_with_post_commit_claims_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prove_with_post_commit_claims<T, U, F, S>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        fs: F,
        select_indices: S,
    ) -> Result<(FinalizedLigeritoProof<T, U>, Vec<EvalClaim<T>>), GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        F: Transcript,
        S: FnOnce(&mut F) -> Vec<usize>,
    {
        pollster::block_on(self.prove_with_post_commit_claims_async(
            config,
            poly,
            fs,
            select_indices,
        ))
    }

    /// Synchronous native wrapper around [`Self::prove_zk_with_evaluations_async`].
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_zk_with_evaluations<T, U, F>(
        &self,
        config: &ProverConfig<T, U>,
        layout: &crate::ZkLayout,
        public_data: &[T],
        private_witness: &[T],
        claims: &[EvalClaim<T>],
        fs: F,
        rng: &mut impl rand::RngCore,
    ) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        F: Transcript,
    {
        pollster::block_on(self.prove_zk_with_evaluations_async(
            config,
            layout,
            public_data,
            private_witness,
            claims,
            fs,
            rng,
        ))
    }

    /// Prove a polynomial commitment with post-commit linear claims and per-phase
    /// Fiat-Shamir grinding asynchronously on GPU.
    ///
    /// Commits to `poly` on GPU first, absorbs the Merkle root into `fs`, and then
    /// awaits `select_claims(fs, root_bytes)` before running GPU-resident lifting,
    /// sumcheck, recursive commitments, and query openings.
    pub async fn prove_grinded_with_post_commit_linear_claims_async<T, U, S, Fut, R>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        fs: FiatShamir,
        grind_bits: u32,
        select_claims: S,
    ) -> Result<(GrindedLigeritoProof<T, U>, R), GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        S: FnOnce(FiatShamir, [u8; 32]) -> Fut,
        Fut: core::future::Future<Output = crate::Result<(FiatShamir, Vec<LinearClaim<U>>, R)>>,
    {
        let (proof, grind_nonces, aux) = self
            .prove_post_commit_linear_claims_inner_async(
                config,
                poly,
                fs,
                grind_bits,
                select_claims,
            )
            .await?;
        Ok((
            GrindedLigeritoProof {
                grind_bits,
                grind_nonces,
                proof,
            },
            aux,
        ))
    }

    /// Synchronous native wrapper around
    /// [`Self::prove_grinded_with_post_commit_linear_claims_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prove_grinded_with_post_commit_linear_claims<T, U, S, R>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        fs: FiatShamir,
        grind_bits: u32,
        select_claims: S,
    ) -> Result<(GrindedLigeritoProof<T, U>, R), GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> crate::Result<(Vec<LinearClaim<U>>, R)>,
    {
        pollster::block_on(self.prove_grinded_with_post_commit_linear_claims_async(
            config,
            poly,
            fs,
            grind_bits,
            |mut fs, root| async move {
                let (claims, aux) = select_claims(&mut fs, &root)?;
                Ok((fs, claims, aux))
            },
        ))
    }

    async fn prove_post_commit_linear_claims_inner_async<T, U, S, Fut, R>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        mut fs: FiatShamir,
        grind_bits: u32,
        select_claims: S,
    ) -> Result<(FinalizedLigeritoProof<T, U>, Vec<u64>, R), GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        S: FnOnce(FiatShamir, [u8; 32]) -> Fut,
        Fut: core::future::Future<Output = crate::Result<(FiatShamir, Vec<LinearClaim<U>>, R)>>,
    {
        if TypeId::of::<U>() != TypeId::of::<BinaryElem128>() {
            return Err(GpuProverError::UnsupportedExtensionField {
                bit_width: U::BIT_WIDTH,
            });
        }
        let is_t_gf32 = TypeId::of::<T>() == TypeId::of::<BinaryElem32>();
        let is_t_gf128 = TypeId::of::<T>() == TypeId::of::<BinaryElem128>();
        if !is_t_gf32 && !is_t_gf128 {
            return Err(GpuError::UnsupportedField {
                bit_width: T::BIT_WIDTH,
            }
            .into());
        }

        config.validate_with_grind(grind_bits)?;
        let vcfg = config.verifier_config();
        if poly.len() != 1 << vcfg.poly_log_size() {
            return Err(LigeritoError::InvalidProof.into());
        }

        let m0 = config.initial_dims.0;
        let n0 = config.initial_dims.1;
        let raw_poly_bytes = core::mem::size_of_val(poly) as u64;
        let vec_bytes = (m0 as u64)
            .checked_mul(GF128_BYTES as u64)
            .ok_or(GpuError::InvalidDimensions {
                reason: "initial folded vector byte size overflow",
            })?;
        self.gpu
            .limits
            .check_storage_buffer("raw_poly", raw_poly_bytes)?;
        self.gpu
            .limits
            .check_storage_buffer("sumcheck_vector", vec_bytes)?;

        vcfg.absorb_into(&mut fs);

        let raw_poly_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_raw_poly"),
                contents: bytemuck::cast_slice(poly),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            });

        let wtns_0 = self
            .commit_backend
            .commit_resident_buffer_async(&raw_poly_buf, m0, n0, &config.initial_reed_solomon)
            .await?;
        let cm_0_root = wtns_0.root();
        let cm_0 = RecursiveLigeroCommitment {
            root: cm_0_root.clone(),
        };
        fs.absorb_root(&cm_0.root);
        let root_bytes = cm_0_root.root.unwrap_or([0u8; 32]);

        let (mut fs, claims, aux) = select_claims(fs, root_bytes).await?;
        if claims
            .iter()
            .any(|c| c.weights.iter().any(|(idx, _)| *idx >= poly.len()))
        {
            return Err(LigeritoError::InvalidProof.into());
        }
        absorb_linear_claims(&mut fs, &claims);

        let mut proof = LigeritoProof::<T, U>::new();
        proof.initial_ligero_cm = Some(cm_0);
        let mut grind_nonces = Vec::with_capacity(config.recursive_steps + 1);

        let mut eval_rounds = Vec::new();
        let (rho_0, eval_residual): (Vec<U>, Option<Vec<U>>) = if claims.is_empty() {
            let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
            (rho, None)
        } else {
            let alphas: Vec<U> = (0..claims.len()).map(|_| fs.get_challenge()).collect();
            let k = config.initial_k;
            let row_width = 1usize << k;
            let col_mask = row_width - 1;
            let num_rows = poly.len() >> k;

            let mut row_slot: Vec<Option<usize>> = vec![None; num_rows];
            let mut active_rows: Vec<(usize, Vec<U>, Vec<U>)> = Vec::new();
            for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
                for &(idx, w) in &claim.weights {
                    if w == U::zero() {
                        continue;
                    }
                    let contrib = alpha.mul(&w);
                    let row_idx = idx >> k;
                    let col_idx = idx & col_mask;
                    if let Some(pos) = row_slot[row_idx] {
                        active_rows[pos].2[col_idx] = active_rows[pos].2[col_idx].add(&contrib);
                    } else {
                        let start = row_idx << k;
                        let v_row: Vec<U> = poly[start..start + row_width]
                            .iter()
                            .map(|&x| U::from(x))
                            .collect();
                        let mut q_row = vec![U::zero(); row_width];
                        q_row[col_idx] = contrib;
                        row_slot[row_idx] = Some(active_rows.len());
                        active_rows.push((row_idx, v_row, q_row));
                    }
                }
            }

            let mut rho = Vec::with_capacity(k);
            for _ in 0..k {
                #[cfg(feature = "parallel")]
                let (s0, s1, s2) = if active_rows.len() >= 16 {
                    active_rows
                        .par_iter()
                        .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                        .reduce(
                            || (U::zero(), U::zero(), U::zero()),
                            |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                        )
                } else {
                    active_rows
                        .iter()
                        .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                        .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                            (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                        })
                };
                #[cfg(not(feature = "parallel"))]
                let (s0, s1, s2) = active_rows
                    .iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                        (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                    });
                fs.absorb_elem(s0);
                fs.absorb_elem(s1);
                fs.absorb_elem(s2);
                let r = fs.get_challenge::<U>();
                eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
                rho.push(r);
                #[cfg(feature = "parallel")]
                if active_rows.len() >= 16 {
                    active_rows.par_iter_mut().for_each(|(_, v_row, q_row)| {
                        fold_lsb_in_place(v_row, r);
                        fold_lsb_in_place(q_row, r);
                    });
                } else {
                    for (_, v_row, q_row) in &mut active_rows {
                        fold_lsb_in_place(v_row, r);
                        fold_lsb_in_place(q_row, r);
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (_, v_row, q_row) in &mut active_rows {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                }
            }

            let mut q_residual = vec![U::zero(); num_rows];
            for (row_idx, _, q_row) in active_rows {
                q_residual[row_idx] = q_row[0];
            }
            (rho, Some(q_residual))
        };

        // Hybrid fast path: when `m0 <= cpu_cutoff`, `wtns_0` already got the big GPU
        // RS+Merkle speedup; finishing the tiny folded vector `v` (<= 256 KiB) and
        // recursive sumcheck rounds on CPU avoids 15-20 blocking GPU fences.
        if m0 <= self.cpu_cutoff {
            drop(raw_poly_buf);
            let v = partial_eval_lift(poly, &rho_0);
            let wtns_1 = ligero_commit(
                &v,
                config.dims[0].0,
                config.dims[0].1,
                &config.reed_solomon_codes[0],
            );
            let cm_1 = RecursiveLigeroCommitment {
                root: wtns_1.tree.get_root(),
            };
            proof.recursive_commitments.push(cm_1.clone());
            fs.absorb_root(&cm_1.root);

            if grind_bits > 0 {
                grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
            }
            let queries_0 = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
            let alpha_0 = fs.get_challenge::<U>();
            let (opened_rows_0, merkle_proof_0) = wtns_0.open_queries_async(&queries_0).await?;
            drop(wtns_0);

            let sks_vks_0: Vec<T> = eval_sk_at_vks(m0);
            let (b_0, s_0) = induce_sumcheck_poly_auto(
                vcfg.initial_dim,
                &sks_vks_0,
                &opened_rows_0,
                &rho_0,
                &queries_0,
                alpha_0,
            );
            fs.absorb_elem(s_0);
            proof.initial_ligero_proof = Some(RecursiveLigeroProof {
                opened_rows: opened_rows_0,
                merkle_proof: merkle_proof_0,
            });
            let basis = match eval_residual {
                None => b_0,
                Some(q_res) => {
                    let beta = fs.get_challenge::<U>();
                    q_res
                        .iter()
                        .zip(&b_0)
                        .map(|(qi, bi)| qi.add(&beta.mul(bi)))
                        .collect()
                }
            };
            let finalized = finish_recursive_on_cpu_grinded_async(
                config,
                &vcfg,
                0,
                v,
                basis,
                WitnessPrev::Cpu(wtns_1),
                Vec::new(),
                proof,
                eval_rounds,
                &mut fs,
                grind_bits,
                &mut grind_nonces,
            )
            .await?;
            return Ok((finalized, grind_nonces, aux));
        }

        let make_vec_buf = |label: &'static str| {
            self.gpu.device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: vec_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut v_cur = make_vec_buf("ligerito_v_a");
        let mut v_next = make_vec_buf("ligerito_v_b");
        let mut b_cur = make_vec_buf("ligerito_b_a");
        let mut b_next = make_vec_buf("ligerito_b_b");

        self.dispatch_partial_eval_lift(&raw_poly_buf, &rho_0, m0, n0, is_t_gf32, &v_cur)?;
        drop(raw_poly_buf);

        let mut wtns_prev = self
            .commit_backend
            .commit_resident_buffer_async(
                &v_cur,
                config.dims[0].0,
                config.dims[0].1,
                &config.reed_solomon_codes[0],
            )
            .await?;
        let cm_1 = RecursiveLigeroCommitment {
            root: wtns_prev.root(),
        };
        proof.recursive_commitments.push(cm_1.clone());
        fs.absorb_root(&cm_1.root);

        if grind_bits > 0 {
            grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
        }
        let queries_0 = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
        let alpha_0 = fs.get_challenge::<U>();
        let (opened_rows_0, merkle_proof_0) = wtns_0.open_queries_async(&queries_0).await?;
        drop(wtns_0);

        let alpha_pows_0 = precompute_alpha_powers(alpha_0, opened_rows_0.len());
        let s_0 = opened_rows_0
            .iter()
            .zip(&alpha_pows_0)
            .fold(U::zero(), |acc, (row, &ap)| {
                acc.add(&tensorized_dot_product(row, &rho_0).mul(&ap))
            });
        fs.absorb_elem(s_0);
        proof.initial_ligero_proof = Some(RecursiveLigeroProof {
            opened_rows: opened_rows_0,
            merkle_proof: merkle_proof_0,
        });

        let sks_vks_0: Vec<T> = eval_sk_at_vks(m0);
        let sks_x_0: Vec<U> = compute_sks_x_lifted(vcfg.initial_dim, &sks_vks_0, &queries_0);
        match eval_residual {
            None => {
                self.dispatch_induce_and_glue_basis(
                    &sks_x_0,
                    &alpha_pows_0,
                    m0,
                    vcfg.initial_dim,
                    queries_0.len(),
                    false,
                    U::zero(),
                    &b_cur,
                )?;
            }
            Some(q_res) => {
                let beta = fs.get_challenge::<U>();
                self.gpu
                    .queue
                    .write_buffer(&b_cur, 0, bytemuck::cast_slice(&q_res));
                self.dispatch_induce_and_glue_basis(
                    &sks_x_0,
                    &alpha_pows_0,
                    m0,
                    vcfg.initial_dim,
                    queries_0.len(),
                    true,
                    beta,
                    &b_cur,
                )?;
            }
        }

        let max_wg = ((m0 / 2) as u64).div_ceil(MIN_WORKGROUP_SIZE_X as u64).max(1);
        let partials_bytes = max_wg * 3 * (GF128_BYTES as u64);
        let partials_gpu = self.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_sumcheck_partials"),
            size: partials_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let partials_staging = self.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_sumcheck_partials_staging"),
            size: partials_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut cur_len = m0;
        let mut sumcheck_transcript = Vec::new();

        for i in 0..config.recursive_steps {
            if cur_len <= self.cpu_cutoff {
                let (v_host, b_host) = self.read_pair_from_gpu_async(&v_cur, &b_cur, cur_len).await?;
                let finalized = finish_recursive_on_cpu_grinded_async(
                    config,
                    &vcfg,
                    i,
                    v_host,
                    b_host,
                    WitnessPrev::Gpu(wtns_prev),
                    sumcheck_transcript,
                    proof,
                    eval_rounds,
                    &mut fs,
                    grind_bits,
                    &mut grind_nonces,
                )
                .await?;
                return Ok((finalized, grind_nonces, aux));
            }

            let k_i = config.ks[i];
            let mut rs = Vec::with_capacity(k_i);
            let mut pending_fold: Option<(usize, U)> = None;
            for round_idx in 0..k_i {
                let half_len = cur_len / 2;
                let coeffs = if let Some((fold_half_len, fold_r)) = pending_fold.take() {
                    // Coalesce previous round's fold + this round's reduction into ONE submit.
                    let c = self
                        .fold_and_sumcheck_round_coeffs_async(
                            &v_cur,
                            &b_cur,
                            &v_next,
                            &b_next,
                            &partials_gpu,
                            &partials_staging,
                            fold_half_len,
                            fold_r,
                            half_len,
                        )
                        .await?;
                    core::mem::swap(&mut v_cur, &mut v_next);
                    core::mem::swap(&mut b_cur, &mut b_next);
                    c
                } else {
                    self.sumcheck_round_coeffs_async(
                        &v_cur,
                        &b_cur,
                        &partials_gpu,
                        &partials_staging,
                        &b_next,
                        half_len,
                    )
                    .await?
                };
                fs.absorb_elem(coeffs.0);
                fs.absorb_elem(coeffs.1);
                fs.absorb_elem(coeffs.2);
                let r = fs.get_challenge::<U>();
                sumcheck_transcript.push(coeffs);
                rs.push(r);

                if round_idx + 1 < k_i {
                    pending_fold = Some((half_len, r));
                } else {
                    self.dispatch_fold_lsb_pair(&v_cur, &b_cur, &v_next, &b_next, half_len, r)?;
                    core::mem::swap(&mut v_cur, &mut v_next);
                    core::mem::swap(&mut b_cur, &mut b_next);
                }
                cur_len = half_len;
            }

            let rows = wtns_prev.num_rows();

            if i == config.recursive_steps - 1 {
                let yr_bytes = (cur_len as u64) * (GF128_BYTES as u64);
                let yr_staging = self.gpu.device.create_buffer(&BufferDescriptor {
                    label: Some("ligerito_yr_staging"),
                    size: yr_bytes,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder =
                    self.gpu
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ligerito_read_yr_encoder"),
                        });
                encoder.copy_buffer_to_buffer(&v_cur, 0, &yr_staging, 0, yr_bytes);
                self.gpu.queue.submit(Some(encoder.finish()));

                let yr_raw =
                    super::commit::read_staging_buffer(&self.gpu.device, &yr_staging, yr_bytes)
                        .await?;
                let yr: Vec<U> = bytemuck::pod_collect_to_vec(&yr_raw);

                fs.absorb_elems(&yr);
                if grind_bits > 0 {
                    grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
                }
                let queries = fs.get_distinct_queries(rows, config.num_queries);
                let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
                proof.final_ligero_proof = Some(FinalLigeroProof {
                    yr,
                    opened_rows,
                    merkle_proof,
                });
                proof.sumcheck_transcript = Some(SumcheckTranscript {
                    transcript: sumcheck_transcript,
                });
                let mut finalized = finalize(proof)?;
                finalized.eval_rounds = eval_rounds;
                return Ok((finalized, grind_nonces, aux));
            }

            let wtns_next = self
                .commit_backend
                .commit_resident_buffer_async(
                    &v_cur,
                    config.dims[i + 1].0,
                    config.dims[i + 1].1,
                    &config.reed_solomon_codes[i + 1],
                )
                .await?;
            let cm_next = RecursiveLigeroCommitment {
                root: wtns_next.root(),
            };
            proof.recursive_commitments.push(cm_next.clone());
            fs.absorb_root(&cm_next.root);

            if grind_bits > 0 {
                grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
            }
            let queries = fs.get_distinct_queries(rows, config.num_queries);
            let alpha = fs.get_challenge::<U>();
            let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
            drop(wtns_prev);

            let alpha_pows = precompute_alpha_powers(alpha, opened_rows.len());
            let s = opened_rows
                .iter()
                .zip(&alpha_pows)
                .fold(U::zero(), |acc, (row, &ap)| {
                    acc.add(&tensorized_dot_product(row, &rs).mul(&ap))
                });
            fs.absorb_elem(s);
            proof.recursive_proofs.push(RecursiveLigeroProof {
                opened_rows,
                merkle_proof,
            });

            let beta = fs.get_challenge::<U>();
            let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
            let sks_x: Vec<U> = compute_sks_x_lifted(vcfg.log_dims[i], &sks_vks, &queries);
            self.dispatch_induce_and_glue_basis(
                &sks_x,
                &alpha_pows,
                cur_len,
                vcfg.log_dims[i],
                queries.len(),
                true,
                beta,
                &b_cur,
            )?;

            wtns_prev = wtns_next;
        }

        unreachable!("recursive_steps >= 1 is enforced by validate()")
    }

    async fn prove_inner_async<T, U, F, S>(
        &self,
        config: &ProverConfig<T, U>,
        poly: &[T],
        fs: &mut F,
        select_claims: S,
    ) -> Result<(FinalizedLigeritoProof<T, U>, Vec<EvalClaim<T>>), GpuProverError>
    where
        T: BinaryFieldElement + Send + Sync + Pod + 'static,
        U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
        F: Transcript,
        S: FnOnce(&mut F) -> Vec<EvalClaim<T>>,
    {
        if TypeId::of::<U>() != TypeId::of::<BinaryElem128>() {
            return Err(GpuProverError::UnsupportedExtensionField {
                bit_width: U::BIT_WIDTH,
            });
        }
        let is_t_gf32 = TypeId::of::<T>() == TypeId::of::<BinaryElem32>();
        let is_t_gf128 = TypeId::of::<T>() == TypeId::of::<BinaryElem128>();
        if !is_t_gf32 && !is_t_gf128 {
            return Err(GpuError::UnsupportedField {
                bit_width: T::BIT_WIDTH,
            }
            .into());
        }

        config.validate()?;
        let vcfg = config.verifier_config();
        if poly.len() != 1 << vcfg.poly_log_size() {
            return Err(LigeritoError::InvalidProof.into());
        }

        let m0 = config.initial_dims.0;
        let n0 = config.initial_dims.1;
        let raw_poly_bytes = core::mem::size_of_val(poly) as u64;
        let vec_bytes = (m0 as u64)
            .checked_mul(GF128_BYTES as u64)
            .ok_or(GpuError::InvalidDimensions {
                reason: "initial folded vector byte size overflow",
            })?;
        self.gpu
            .limits
            .check_storage_buffer("raw_poly", raw_poly_bytes)?;
        self.gpu
            .limits
            .check_storage_buffer("sumcheck_vector", vec_bytes)?;

        vcfg.absorb_into(fs);

        // Upload `poly` ONCE; reused for both `wtns_0` commitment and GPU `partial_eval_lift`.
        let raw_poly_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_raw_poly"),
                contents: bytemuck::cast_slice(poly),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            });

        let wtns_0 = self
            .commit_backend
            .commit_resident_buffer_async(&raw_poly_buf, m0, n0, &config.initial_reed_solomon)
            .await?;
        let cm_0 = RecursiveLigeroCommitment {
            root: wtns_0.root(),
        };
        fs.absorb_root(&cm_0.root);
        let claims = select_claims(fs);
        if claims.iter().any(|c| c.index >= poly.len()) {
            return Err(LigeritoError::InvalidProof.into());
        }
        absorb_claims(fs, &claims);

        let mut proof = LigeritoProof::<T, U>::new();
        proof.initial_ligero_cm = Some(cm_0);

        // Compute `rho_0` (plus sparse active-row eval sumcheck if claims are present).
        let mut eval_rounds = Vec::new();
        let (rho_0, eval_residual): (Vec<U>, Option<Vec<U>>) = if claims.is_empty() {
            let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
            (rho, None)
        } else {
            let alphas: Vec<U> = (0..claims.len()).map(|_| fs.get_challenge()).collect();
            let k = config.initial_k;
            let row_width = 1usize << k;
            let col_mask = row_width - 1;

            let mut active_rows: Vec<(usize, Vec<U>, Vec<U>)> = Vec::new();
            for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
                let row_idx = claim.index >> k;
                let col_idx = claim.index & col_mask;
                if let Some(entry) = active_rows.iter_mut().find(|(r, _, _)| *r == row_idx) {
                    entry.2[col_idx] = entry.2[col_idx].add(&alpha);
                } else {
                    let start = row_idx << k;
                    let v_row: Vec<U> = poly[start..start + row_width]
                        .iter()
                        .map(|&x| U::from(x))
                        .collect();
                    let mut q_row = vec![U::zero(); row_width];
                    q_row[col_idx] = alpha;
                    active_rows.push((row_idx, v_row, q_row));
                }
            }

            let mut rho = Vec::with_capacity(k);
            for _ in 0..k {
                #[cfg(feature = "parallel")]
                let (s0, s1, s2) = if active_rows.len() >= 16 {
                    active_rows
                        .par_iter()
                        .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                        .reduce(
                            || (U::zero(), U::zero(), U::zero()),
                            |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                        )
                } else {
                    active_rows
                        .iter()
                        .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                        .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                            (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                        })
                };
                #[cfg(not(feature = "parallel"))]
                let (s0, s1, s2) = active_rows
                    .iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                        (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                    });
                fs.absorb_elem(s0);
                fs.absorb_elem(s1);
                fs.absorb_elem(s2);
                let r = fs.get_challenge::<U>();
                eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
                rho.push(r);
                #[cfg(feature = "parallel")]
                if active_rows.len() >= 16 {
                    active_rows.par_iter_mut().for_each(|(_, v_row, q_row)| {
                        fold_lsb_in_place(v_row, r);
                        fold_lsb_in_place(q_row, r);
                    });
                } else {
                    for (_, v_row, q_row) in &mut active_rows {
                        fold_lsb_in_place(v_row, r);
                        fold_lsb_in_place(q_row, r);
                    }
                }
                #[cfg(not(feature = "parallel"))]
                for (_, v_row, q_row) in &mut active_rows {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                }
            }

            let mut q_residual = vec![U::zero(); m0];
            for (row_idx, _, q_row) in active_rows {
                q_residual[row_idx] = q_row[0];
            }
            (rho, Some(q_residual))
        };

        if m0 <= self.cpu_cutoff {
            drop(raw_poly_buf);
            let v = partial_eval_lift(poly, &rho_0);
            let wtns_1 = ligero_commit(
                &v,
                config.dims[0].0,
                config.dims[0].1,
                &config.reed_solomon_codes[0],
            );
            let cm_1 = RecursiveLigeroCommitment {
                root: wtns_1.tree.get_root(),
            };
            proof.recursive_commitments.push(cm_1.clone());
            fs.absorb_root(&cm_1.root);

            let queries_0 = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
            let alpha_0 = fs.get_challenge::<U>();
            let (opened_rows_0, merkle_proof_0) = wtns_0.open_queries_async(&queries_0).await?;
            drop(wtns_0);

            let sks_vks_0: Vec<T> = eval_sk_at_vks(m0);
            let (b_0, s_0) = induce_sumcheck_poly_auto(
                vcfg.initial_dim,
                &sks_vks_0,
                &opened_rows_0,
                &rho_0,
                &queries_0,
                alpha_0,
            );
            fs.absorb_elem(s_0);
            proof.initial_ligero_proof = Some(RecursiveLigeroProof {
                opened_rows: opened_rows_0,
                merkle_proof: merkle_proof_0,
            });
            let basis = match eval_residual {
                None => b_0,
                Some(q_res) => {
                    let beta = fs.get_challenge::<U>();
                    q_res
                        .iter()
                        .zip(&b_0)
                        .map(|(qi, bi)| qi.add(&beta.mul(bi)))
                        .collect()
                }
            };
            let finalized = finish_recursive_on_cpu_async(
                config,
                &vcfg,
                0,
                v,
                basis,
                WitnessPrev::Cpu(wtns_1),
                Vec::new(),
                proof,
                eval_rounds,
                fs,
            )
            .await?;
            return Ok((finalized, claims));
        }

        // Allocate reusable ping-pong resident buffers for `v` and `basis`.
        let make_vec_buf = |label: &'static str| {
            self.gpu.device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: vec_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut v_cur = make_vec_buf("ligerito_v_a");
        let mut v_next = make_vec_buf("ligerito_v_b");
        let mut b_cur = make_vec_buf("ligerito_b_a");
        let mut b_next = make_vec_buf("ligerito_b_b");

        // GPU `partial_eval_lift(raw_poly_buf, eq(rho_0)) -> v_cur`.
        self.dispatch_partial_eval_lift(&raw_poly_buf, &rho_0, m0, n0, is_t_gf32, &v_cur)?;
        drop(raw_poly_buf);

        // Commit `wtns_1` directly from resident GPU `v_cur` (zero host round-trip).
        let mut wtns_prev = self
            .commit_backend
            .commit_resident_buffer_async(
                &v_cur,
                config.dims[0].0,
                config.dims[0].1,
                &config.reed_solomon_codes[0],
            )
            .await?;
        let cm_1 = RecursiveLigeroCommitment {
            root: wtns_prev.root(),
        };
        proof.recursive_commitments.push(cm_1.clone());
        fs.absorb_root(&cm_1.root);

        // Open `wtns_0` (reads back ONLY `Q` rows + deduplicated Merkle siblings).
        let queries_0 = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
        let alpha_0 = fs.get_challenge::<U>();
        let (opened_rows_0, merkle_proof_0) = wtns_0.open_queries_async(&queries_0).await?;
        drop(wtns_0);

        let alpha_pows_0 = precompute_alpha_powers(alpha_0, opened_rows_0.len());
        let s_0 = opened_rows_0
            .iter()
            .zip(&alpha_pows_0)
            .fold(U::zero(), |acc, (row, &ap)| {
                acc.add(&tensorized_dot_product(row, &rho_0).mul(&ap))
            });
        fs.absorb_elem(s_0);
        proof.initial_ligero_proof = Some(RecursiveLigeroProof {
            opened_rows: opened_rows_0,
            merkle_proof: merkle_proof_0,
        });

        let sks_vks_0: Vec<T> = eval_sk_at_vks(m0);
        let sks_x_0: Vec<U> = compute_sks_x_lifted(vcfg.initial_dim, &sks_vks_0, &queries_0);
        match eval_residual {
            None => {
                self.dispatch_induce_and_glue_basis(
                    &sks_x_0,
                    &alpha_pows_0,
                    m0,
                    vcfg.initial_dim,
                    queries_0.len(),
                    false,
                    U::zero(),
                    &b_cur,
                )?;
            }
            Some(q_res) => {
                let beta = fs.get_challenge::<U>();
                self.gpu
                    .queue
                    .write_buffer(&b_cur, 0, bytemuck::cast_slice(&q_res));
                self.dispatch_induce_and_glue_basis(
                    &sks_x_0,
                    &alpha_pows_0,
                    m0,
                    vcfg.initial_dim,
                    queries_0.len(),
                    true,
                    beta,
                    &b_cur,
                )?;
            }
        }

        // Allocate tiny reusable workgroup partial-sum buffers for sumcheck reductions.
        let max_wg = ((m0 / 2) as u64).div_ceil(MIN_WORKGROUP_SIZE_X as u64).max(1);
        let partials_bytes = max_wg * 3 * (GF128_BYTES as u64);
        let partials_gpu = self.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_sumcheck_partials"),
            size: partials_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let partials_staging = self.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_sumcheck_partials_staging"),
            size: partials_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut cur_len = m0;
        let mut sumcheck_transcript = Vec::new();

        for i in 0..config.recursive_steps {
            if cur_len <= self.cpu_cutoff {
                let (v_host, b_host) = self.read_pair_from_gpu_async(&v_cur, &b_cur, cur_len).await?;
                let finalized = finish_recursive_on_cpu_async(
                    config,
                    &vcfg,
                    i,
                    v_host,
                    b_host,
                    WitnessPrev::Gpu(wtns_prev),
                    sumcheck_transcript,
                    proof,
                    eval_rounds,
                    fs,
                )
                .await?;
                return Ok((finalized, claims));
            }

            let k_i = config.ks[i];
            let mut rs = Vec::with_capacity(k_i);
            let mut pending_fold: Option<(usize, U)> = None;
            for round_idx in 0..k_i {
                let half_len = cur_len / 2;
                let coeffs = if let Some((fold_half_len, fold_r)) = pending_fold.take() {
                    let c = self
                        .fold_and_sumcheck_round_coeffs_async(
                            &v_cur,
                            &b_cur,
                            &v_next,
                            &b_next,
                            &partials_gpu,
                            &partials_staging,
                            fold_half_len,
                            fold_r,
                            half_len,
                        )
                        .await?;
                    core::mem::swap(&mut v_cur, &mut v_next);
                    core::mem::swap(&mut b_cur, &mut b_next);
                    c
                } else {
                    self.sumcheck_round_coeffs_async(
                        &v_cur,
                        &b_cur,
                        &partials_gpu,
                        &partials_staging,
                        &b_next,
                        half_len,
                    )
                    .await?
                };
                fs.absorb_elem(coeffs.0);
                fs.absorb_elem(coeffs.1);
                fs.absorb_elem(coeffs.2);
                let r = fs.get_challenge::<U>();
                sumcheck_transcript.push(coeffs);
                rs.push(r);

                if round_idx + 1 < k_i {
                    pending_fold = Some((half_len, r));
                } else {
                    self.dispatch_fold_lsb_pair(&v_cur, &b_cur, &v_next, &b_next, half_len, r)?;
                    core::mem::swap(&mut v_cur, &mut v_next);
                    core::mem::swap(&mut b_cur, &mut b_next);
                }
                cur_len = half_len;
            }

            let rows = wtns_prev.num_rows();

            if i == config.recursive_steps - 1 {
                // Final round: read back ONLY the tiny `yr` vector (`cur_len` elements).
                let yr_bytes = (cur_len as u64) * (GF128_BYTES as u64);
                let yr_staging = self.gpu.device.create_buffer(&BufferDescriptor {
                    label: Some("ligerito_yr_staging"),
                    size: yr_bytes,
                    usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut encoder =
                    self.gpu
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("ligerito_read_yr_encoder"),
                        });
                encoder.copy_buffer_to_buffer(&v_cur, 0, &yr_staging, 0, yr_bytes);
                self.gpu.queue.submit(Some(encoder.finish()));

                let yr_raw =
                    super::commit::read_staging_buffer(&self.gpu.device, &yr_staging, yr_bytes)
                        .await?;
                let yr: Vec<U> = bytemuck::pod_collect_to_vec(&yr_raw);

                fs.absorb_elems(&yr);
                let queries = fs.get_distinct_queries(rows, config.num_queries);
                let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
                proof.final_ligero_proof = Some(FinalLigeroProof {
                    yr,
                    opened_rows,
                    merkle_proof,
                });
                proof.sumcheck_transcript = Some(SumcheckTranscript {
                    transcript: sumcheck_transcript,
                });
                let mut finalized = finalize(proof)?;
                finalized.eval_rounds = eval_rounds;
                return Ok((finalized, claims));
            }

            // Next recursive commitment directly from resident GPU `v_cur`.
            let wtns_next = self
                .commit_backend
                .commit_resident_buffer_async(
                    &v_cur,
                    config.dims[i + 1].0,
                    config.dims[i + 1].1,
                    &config.reed_solomon_codes[i + 1],
                )
                .await?;
            let cm_next = RecursiveLigeroCommitment {
                root: wtns_next.root(),
            };
            proof.recursive_commitments.push(cm_next.clone());
            fs.absorb_root(&cm_next.root);

            let queries = fs.get_distinct_queries(rows, config.num_queries);
            let alpha = fs.get_challenge::<U>();
            let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
            drop(wtns_prev);

            let alpha_pows = precompute_alpha_powers(alpha, opened_rows.len());
            let s = opened_rows
                .iter()
                .zip(&alpha_pows)
                .fold(U::zero(), |acc, (row, &ap)| {
                    acc.add(&tensorized_dot_product(row, &rs).mul(&ap))
                });
            fs.absorb_elem(s);
            proof.recursive_proofs.push(RecursiveLigeroProof {
                opened_rows,
                merkle_proof,
            });

            let beta = fs.get_challenge::<U>();
            let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
            let sks_x: Vec<U> = compute_sks_x_lifted(vcfg.log_dims[i], &sks_vks, &queries);
            self.dispatch_induce_and_glue_basis(
                &sks_x,
                &alpha_pows,
                cur_len,
                vcfg.log_dims[i],
                queries.len(),
                true,
                beta,
                &b_cur,
            )?;

            wtns_prev = wtns_next;
        }

        unreachable!("recursive_steps >= 1 is enforced by validate()")
    }

    fn dispatch_partial_eval_lift<U: BinaryFieldElement + Pod>(
        &self,
        raw_poly_buf: &Buffer,
        rho: &[U],
        num_rows: usize,
        num_cols: usize,
        is_t_gf32: bool,
        out_v: &Buffer,
    ) -> Result<(), GpuError> {
        let eq = eq_table_lsb(rho);
        let eq_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_eq_table"),
                contents: bytemuck::cast_slice(&eq),
                usage: BufferUsages::STORAGE,
            });
        let params = LiftParams {
            num_rows: num_rows as u32,
            num_cols: num_cols as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let params_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_lift_params"),
                contents: bytemuck::bytes_of(&params),
                usage: BufferUsages::UNIFORM,
            });

        let (wx, wy) = self.gpu.limits.dispatch_2d(num_rows as u64)?;
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_partial_eval_lift_encoder"),
            });

        if is_t_gf32 {
            let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ligerito_lift_gf32_bg"),
                layout: &self.pipelines.lift_gf32_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: raw_poly_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: eq_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.embed_lut_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_v.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: params_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("partial_eval_lift_gf32"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.lift_gf32);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        } else {
            let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ligerito_lift_gf128_bg"),
                layout: &self.pipelines.lift_gf128_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: raw_poly_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: eq_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_v.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("partial_eval_lift_gf128"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.lift_gf128);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        self.gpu.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_induce_and_glue_basis<U: BinaryFieldElement + Pod>(
        &self,
        sks_x_lifted: &[U],
        alpha_pows: &[U],
        basis_len: usize,
        log_dim: usize,
        num_queries: usize,
        glue: bool,
        beta: U,
        basis_buf: &Buffer,
    ) -> Result<(), GpuError> {
        let sks_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_sks_x_lifted"),
                contents: bytemuck::cast_slice(sks_x_lifted),
                usage: BufferUsages::STORAGE,
            });
        let alpha_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_alpha_pows"),
                contents: bytemuck::cast_slice(alpha_pows),
                usage: BufferUsages::STORAGE,
            });
        let beta_words: [u32; 4] = *bytemuck::from_bytes(bytemuck::bytes_of(&beta));
        let params = InduceParams {
            basis_len: basis_len as u32,
            log_dim: log_dim as u32,
            num_queries: num_queries as u32,
            glue_mode: u32::from(glue),
            beta: beta_words,
        };
        let params_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_induce_params"),
                contents: bytemuck::bytes_of(&params),
                usage: BufferUsages::UNIFORM,
            });

        let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ligerito_induce_basis_bg"),
            layout: &self.pipelines.induce_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sks_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: alpha_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: basis_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let (wx, wy) = self.gpu.limits.dispatch_2d(basis_len as u64)?;
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_induce_basis_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("induce_and_glue_basis"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.induce_and_glue_basis);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        self.gpu.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    async fn sumcheck_round_coeffs_async<U: BinaryFieldElement + Pod>(
        &self,
        v_cur: &Buffer,
        b_cur: &Buffer,
        partials_gpu: &Buffer,
        partials_staging: &Buffer,
        unused_b_dst: &Buffer,
        half_len: usize,
    ) -> Result<(U, U, U), GpuError> {
        let (wx, wy) = self.gpu.limits.dispatch_2d(half_len as u64)?;
        let num_wg = (wx as u64) * (wy as u64);
        let read_bytes = num_wg * 3 * (GF128_BYTES as u64);

        let params = SumcheckParams {
            half_len: half_len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            challenge: [0u32; 4],
        };
        let params_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_sumcheck_reduce_params"),
                contents: bytemuck::bytes_of(&params),
                usage: BufferUsages::UNIFORM,
            });

        let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ligerito_sumcheck_reduce_bg"),
            layout: &self.pipelines.sumcheck_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: v_cur.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_cur.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: partials_gpu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: unused_b_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_sumcheck_reduce_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sumcheck_round_reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.sumcheck_round_reduce);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        encoder.copy_buffer_to_buffer(partials_gpu, 0, partials_staging, 0, read_bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let raw =
            super::commit::read_staging_buffer(&self.gpu.device, partials_staging, read_bytes)
                .await?;
        let partials: Vec<U> = bytemuck::pod_collect_to_vec(&raw);
        let (mut s0, mut s1, mut s2) = (U::zero(), U::zero(), U::zero());
        for triple in partials.chunks_exact(3) {
            s0 = s0.add(&triple[0]);
            s1 = s1.add(&triple[1]);
            s2 = s2.add(&triple[2]);
        }
        Ok((s0, s1, s2))
    }

    fn dispatch_fold_lsb_pair<U: BinaryFieldElement + Pod>(
        &self,
        v_src: &Buffer,
        b_src: &Buffer,
        v_dst: &Buffer,
        b_dst: &Buffer,
        half_len: usize,
        challenge: U,
    ) -> Result<(), GpuError> {
        let (wx, wy) = self.gpu.limits.dispatch_2d(half_len as u64)?;
        let challenge_words: [u32; 4] = *bytemuck::from_bytes(bytemuck::bytes_of(&challenge));
        let params = SumcheckParams {
            half_len: half_len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            challenge: challenge_words,
        };
        let params_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ligerito_fold_params"),
                contents: bytemuck::bytes_of(&params),
                usage: BufferUsages::UNIFORM,
            });

        let bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ligerito_fold_bg"),
            layout: &self.pipelines.sumcheck_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: v_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_fold_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fold_lsb_pair"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.fold_lsb_pair);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
        self.gpu.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    async fn read_pair_from_gpu_async<U: BinaryFieldElement + Pod>(
        &self,
        v_cur: &Buffer,
        b_cur: &Buffer,
        len: usize,
    ) -> Result<(Vec<U>, Vec<U>), GpuError> {
        let single_bytes = (len as u64) * (GF128_BYTES as u64);
        let total_bytes = single_bytes * 2;
        let staging = self.gpu.device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_hybrid_pair_staging"),
            size: total_bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_hybrid_pair_read_encoder"),
            });
        encoder.copy_buffer_to_buffer(v_cur, 0, &staging, 0, single_bytes);
        encoder.copy_buffer_to_buffer(b_cur, 0, &staging, single_bytes, single_bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let raw =
            super::commit::read_staging_buffer(&self.gpu.device, &staging, total_bytes).await?;
        let half = single_bytes as usize;
        let v_host: Vec<U> = bytemuck::pod_collect_to_vec(&raw[..half]);
        let b_host: Vec<U> = bytemuck::pod_collect_to_vec(&raw[half..]);
        Ok((v_host, b_host))
    }

    #[allow(clippy::too_many_arguments)]
    async fn fold_and_sumcheck_round_coeffs_async<U: BinaryFieldElement + Pod>(
        &self,
        v_src: &Buffer,
        b_src: &Buffer,
        v_dst: &Buffer,
        b_dst: &Buffer,
        partials_gpu: &Buffer,
        partials_staging: &Buffer,
        fold_half_len: usize,
        challenge: U,
        next_half_len: usize,
    ) -> Result<(U, U, U), GpuError> {
        let (fold_wx, fold_wy) = self.gpu.limits.dispatch_2d(fold_half_len as u64)?;
        let challenge_words: [u32; 4] = *bytemuck::from_bytes(bytemuck::bytes_of(&challenge));
        let fold_params = SumcheckParams {
            half_len: fold_half_len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            challenge: challenge_words,
        };
        let fold_params_buf =
            self.gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ligerito_fold_params"),
                    contents: bytemuck::bytes_of(&fold_params),
                    usage: BufferUsages::UNIFORM,
                });
        let fold_bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ligerito_fold_bg"),
            layout: &self.pipelines.sumcheck_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: v_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fold_params_buf.as_entire_binding(),
                },
            ],
        });

        let (red_wx, red_wy) = self.gpu.limits.dispatch_2d(next_half_len as u64)?;
        let num_wg = (red_wx as u64) * (red_wy as u64);
        let read_bytes = num_wg * 3 * (GF128_BYTES as u64);
        let red_params = SumcheckParams {
            half_len: next_half_len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            challenge: [0u32; 4],
        };
        let red_params_buf =
            self.gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ligerito_sumcheck_reduce_params"),
                    contents: bytemuck::bytes_of(&red_params),
                    usage: BufferUsages::UNIFORM,
                });
        let red_bg = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ligerito_sumcheck_reduce_bg"),
            layout: &self.pipelines.sumcheck_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: v_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: partials_gpu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: red_params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_fold_and_reduce_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fold_lsb_pair"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.fold_lsb_pair);
            pass.set_bind_group(0, &fold_bg, &[]);
            pass.dispatch_workgroups(fold_wx, fold_wy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sumcheck_round_reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.sumcheck_round_reduce);
            pass.set_bind_group(0, &red_bg, &[]);
            pass.dispatch_workgroups(red_wx, red_wy, 1);
        }
        encoder.copy_buffer_to_buffer(partials_gpu, 0, partials_staging, 0, read_bytes);
        self.gpu.queue.submit(Some(encoder.finish()));

        let raw =
            super::commit::read_staging_buffer(&self.gpu.device, partials_staging, read_bytes)
                .await?;
        let partials: Vec<U> = bytemuck::pod_collect_to_vec(&raw);
        let (mut s0, mut s1, mut s2) = (U::zero(), U::zero(), U::zero());
        for triple in partials.chunks_exact(3) {
            s0 = s0.add(&triple[0]);
            s1 = s1.add(&triple[1]);
            s2 = s2.add(&triple[2]);
        }
        Ok((s0, s1, s2))
    }
}

#[allow(clippy::too_many_arguments)]
async fn finish_recursive_on_cpu_grinded_async<T, U>(
    config: &ProverConfig<T, U>,
    vcfg: &crate::VerifierConfig,
    start_step: usize,
    mut v: Vec<U>,
    mut basis: Vec<U>,
    mut wtns_prev: WitnessPrev<U>,
    mut sumcheck_transcript: Vec<(U, U, U)>,
    mut proof: LigeritoProof<T, U>,
    eval_rounds: Vec<EvalSumcheckRound<U>>,
    fs: &mut FiatShamir,
    grind_bits: u32,
    grind_nonces: &mut Vec<u64>,
) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
where
    T: BinaryFieldElement + Send + Sync + Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
{
    for i in start_step..config.recursive_steps {
        let mut rs = Vec::with_capacity(config.ks[i]);
        for _ in 0..config.ks[i] {
            let coeffs = product_round_coeffs(&v, &basis);
            fs.absorb_elem(coeffs.0);
            fs.absorb_elem(coeffs.1);
            fs.absorb_elem(coeffs.2);
            let r = fs.get_challenge::<U>();
            fold_lsb_in_place(&mut v, r);
            fold_lsb_in_place(&mut basis, r);
            sumcheck_transcript.push(coeffs);
            rs.push(r);
        }

        let rows = wtns_prev.num_rows();

        if i == config.recursive_steps - 1 {
            fs.absorb_elems(&v);
            if grind_bits > 0 {
                grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
            }
            let queries = fs.get_distinct_queries(rows, config.num_queries);
            let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
            proof.final_ligero_proof = Some(FinalLigeroProof {
                yr: v,
                opened_rows,
                merkle_proof,
            });
            proof.sumcheck_transcript = Some(SumcheckTranscript {
                transcript: sumcheck_transcript,
            });
            let mut finalized = finalize(proof)?;
            finalized.eval_rounds = eval_rounds;
            return Ok(finalized);
        }

        let wtns_next = ligero_commit(
            &v,
            config.dims[i + 1].0,
            config.dims[i + 1].1,
            &config.reed_solomon_codes[i + 1],
        );
        let cm_next = RecursiveLigeroCommitment {
            root: wtns_next.tree.get_root(),
        };
        proof.recursive_commitments.push(cm_next.clone());
        fs.absorb_root(&cm_next.root);

        if grind_bits > 0 {
            grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
        }
        let queries = fs.get_distinct_queries(rows, config.num_queries);
        let alpha = fs.get_challenge::<U>();
        let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
        drop(wtns_prev);

        let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
        let (b, s) = induce_sumcheck_poly_auto(
            vcfg.log_dims[i],
            &sks_vks,
            &opened_rows,
            &rs,
            &queries,
            alpha,
        );
        fs.absorb_elem(s);
        proof.recursive_proofs.push(RecursiveLigeroProof {
            opened_rows,
            merkle_proof,
        });

        let beta = fs.get_challenge::<U>();
        basis = basis
            .iter()
            .zip(&b)
            .map(|(x, y)| x.add(&beta.mul(y)))
            .collect();
        wtns_prev = WitnessPrev::Cpu(wtns_next);
    }

    unreachable!("recursive_steps >= 1 is enforced by validate()")
}

#[allow(clippy::too_many_arguments)]
async fn finish_recursive_on_cpu_async<T, U, F>(
    config: &ProverConfig<T, U>,
    vcfg: &crate::VerifierConfig,
    start_step: usize,
    mut v: Vec<U>,
    mut basis: Vec<U>,
    mut wtns_prev: WitnessPrev<U>,
    mut sumcheck_transcript: Vec<(U, U, U)>,
    mut proof: LigeritoProof<T, U>,
    eval_rounds: Vec<EvalSumcheckRound<U>>,
    fs: &mut F,
) -> Result<FinalizedLigeritoProof<T, U>, GpuProverError>
where
    T: BinaryFieldElement + Send + Sync + Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + Pod + 'static,
    F: Transcript,
{
    for i in start_step..config.recursive_steps {
        let mut rs = Vec::with_capacity(config.ks[i]);
        for _ in 0..config.ks[i] {
            let coeffs = product_round_coeffs(&v, &basis);
            fs.absorb_elem(coeffs.0);
            fs.absorb_elem(coeffs.1);
            fs.absorb_elem(coeffs.2);
            let r = fs.get_challenge::<U>();
            fold_lsb_in_place(&mut v, r);
            fold_lsb_in_place(&mut basis, r);
            sumcheck_transcript.push(coeffs);
            rs.push(r);
        }

        let rows = wtns_prev.num_rows();

        if i == config.recursive_steps - 1 {
            fs.absorb_elems(&v);
            let queries = fs.get_distinct_queries(rows, config.num_queries);
            let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
            proof.final_ligero_proof = Some(FinalLigeroProof {
                yr: v,
                opened_rows,
                merkle_proof,
            });
            proof.sumcheck_transcript = Some(SumcheckTranscript {
                transcript: sumcheck_transcript,
            });
            let mut finalized = finalize(proof)?;
            finalized.eval_rounds = eval_rounds;
            return Ok(finalized);
        }

        let wtns_next = ligero_commit(
            &v,
            config.dims[i + 1].0,
            config.dims[i + 1].1,
            &config.reed_solomon_codes[i + 1],
        );
        let cm_next = RecursiveLigeroCommitment {
            root: wtns_next.tree.get_root(),
        };
        proof.recursive_commitments.push(cm_next.clone());
        fs.absorb_root(&cm_next.root);

        let queries = fs.get_distinct_queries(rows, config.num_queries);
        let alpha = fs.get_challenge::<U>();
        let (opened_rows, merkle_proof) = wtns_prev.open_queries_async(&queries).await?;
        drop(wtns_prev);

        let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
        let (b, s) = induce_sumcheck_poly_auto(
            vcfg.log_dims[i],
            &sks_vks,
            &opened_rows,
            &rs,
            &queries,
            alpha,
        );
        fs.absorb_elem(s);
        proof.recursive_proofs.push(RecursiveLigeroProof {
            opened_rows,
            merkle_proof,
        });

        let beta = fs.get_challenge::<U>();
        basis = basis
            .iter()
            .zip(&b)
            .map(|(x, y)| x.add(&beta.mul(y)))
            .collect();
        wtns_prev = WitnessPrev::Cpu(wtns_next);
    }

    unreachable!("recursive_steps >= 1 is enforced by validate()")
}
