//! WebGPU-resident bucketed GKR grand-product prover (`GF(2^128)`).
//!
//! Offloads the top three bucketed GKR sumcheck layers (`r1 - 1`, `r1 - 2`, `r1 - 3`)
//! to WGSL compute shaders using workgroup shared-memory `atomicXor` histograms
//! (`<= 8.5 KiB` per workgroup, safely under WebGPU's 16 KiB floor):
//! - Packed `nib16` column nibbles and `y` values are uploaded once per GKR proof.
//! - Each bucketed round accumulates 16-bucket or 256-bucket histograms in workgroup
//!   shared memory with zero `GF(2^128)` multiplications in the `O(l2)` inner loop.
//! - Per-workgroup `[t0, t_inf]` pairs are reduced on GPU via XOR tree reduction,
//!   transferring only **32 bytes** (`[t0_acc, t_inf_acc]`) from GPU to host per round.
//! - Produces bit-for-bit identical [`GkrGrandProductProof`] and [`GkrReduction`]
//!   outputs to CPU [`crate::gkr::prove_batched_grand_product`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use ligerito::gpu::shaders::BINARY_FIELD_SHADER;
use ligerito::gpu::{DeviceLimits, GpuDevice, GpuError};
use ligerito::FiatShamir;
use ligerito_binary_fields::{BinaryElem128 as F, BinaryFieldElement};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::gkr::{
    absorb_f, build_bucketed_layers, build_nibbles_16, challenge, emit_gruen_round, eq_eval,
    eval_gruen_round, fold_2_to_4, fold_4_to_16, fold_b_rows_lsb, fold_b_rows_strided,
    fold_half_c_lsb, materialize_from_t16, mle_eval, quad_entry_table,
    split_interleaved_16, split_paired_16, split_quad_16, GkrGrandProductProof, GkrLayerProof,
    GkrReduction,
};
use crate::ring_switch::{fe, val};

const GKR_BUCKET_R0_16_BODY: &str = include_str!("shaders/gkr_bucket_r0_16.wgsl");
const GKR_BUCKET_256_BODY: &str = include_str!("shaders/gkr_bucket_256.wgsl");
const GKR_BUCKET_EQ62_BODY: &str = include_str!("shaders/gkr_bucket_eq62.wgsl");
const GKR_MATERIALIZE_T16_BODY: &str = include_str!("shaders/gkr_materialize_t16.wgsl");
const GKR_EVAL_B_ROUND_BODY: &str = include_str!("shaders/gkr_eval_b_round.wgsl");
const GKR_FOLD_B_ROWS_BODY: &str = include_str!("shaders/gkr_fold_b_rows.wgsl");
const GKR_FOLD_AND_EVAL_B_BODY: &str = include_str!("shaders/gkr_fold_and_eval_b.wgsl");
const GKR_MAT_AND_EVAL_B_BODY: &str = include_str!("shaders/gkr_mat_and_eval_b.wgsl");
const GKR_BUILD_LAYERS_BODY: &str = include_str!("shaders/gkr_build_layers.wgsl");
const GKR_REDUCE_PAIRS_SHADER: &str = include_str!("shaders/gkr_reduce_pairs.wgsl");

const MAX_WORKGROUPS_PER_DIM: usize = 65_535;
const REDUCE_WG_SIZE: usize = 64;
const CPU_REDUCE_PAIR_THRESHOLD: usize = 128; // 128 * 32B = 4 KiB
const B_ROUND_WG_SIZE: usize = 128;

/// Default bit-matrix element count (`l1 * l2`) below which bucketed GKR runs
/// directly on host CPU to avoid Vulkan/WebGPU fence overhead on small matrices.
#[cfg(not(target_arch = "wasm32"))]
pub const DEFAULT_GKR_GPU_CUTOFF: usize = 1 << 21;
/// On single-threaded browser WASM, offload bucketed GKR layers to GPU much earlier.
#[cfg(target_arch = "wasm32")]
pub const DEFAULT_GKR_GPU_CUTOFF: usize = 1 << 16;

/// Default `(rows * l2)` threshold below which post-bucketed GKR `b`-rounds hand
/// off back to host CPU (avoids tiny per-round fence latency).
/// On native 32T AVX-512 (`VPCLMULQDQ`), CPU `b`-rounds outperform Vulkan round-trips;
/// set `with_b_round_gpu_cutoff(0)` to force GPU execution in tests.
#[cfg(not(target_arch = "wasm32"))]
pub const DEFAULT_GKR_B_ROUND_GPU_CUTOFF: usize = 1 << 16;
/// On browser WASM (no hardware PCLMULQDQ), keep bucketed `b`-rounds GPU-resident down to 16K elems.
#[cfg(target_arch = "wasm32")]
pub const DEFAULT_GKR_B_ROUND_GPU_CUTOFF: usize = 1 << 14;

/// Typed errors for the WebGPU-resident GKR prover.
#[derive(Debug, Error)]
pub enum GkrGpuError {
    #[error("GPU device or buffer error: {0}")]
    Device(#[from] GpuError),
    #[error("invalid GKR input dimensions: {0}")]
    InvalidInput(&'static str),
    #[error("buffer size {requested} bytes exceeds GPU limit {limit} bytes")]
    BufferLimitExceeded { requested: u64, limit: u64 },
    #[error("GPU buffer readback failed: {0}")]
    ReadbackFailed(&'static str),
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BucketParams {
    l2: u32,
    b_rest_rows: u32,
    grid_x: u32,
    mode: u32,
}

unsafe impl Pod for BucketParams {}
unsafe impl Zeroable for BucketParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ReducePairsParams {
    count: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
}

unsafe impl Pod for ReducePairsParams {}
unsafe impl Zeroable for ReducePairsParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MaterializeParams {
    l2: u32,
    rem_rows: u32,
    grid_x: u32,
    mode: u32,
    one_m: [u32; 4],
    r_fold: [u32; 4],
}

unsafe impl Pod for MaterializeParams {}
unsafe impl Zeroable for MaterializeParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct EvalBParams {
    l2: u32,
    next_rows: u32,
    grid_x: u32,
    stride: u32,
}

unsafe impl Pod for EvalBParams {}
unsafe impl Zeroable for EvalBParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct FoldBParams {
    l2: u32,
    next_rows: u32,
    grid_x: u32,
    stride: u32,
    r_fold: [u32; 4],
}

unsafe impl Pod for FoldBParams {}
unsafe impl Zeroable for FoldBParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct FoldAndEvalBParams {
    l2: u32,
    fold_rows: u32,
    eval_rows: u32,
    grid_x: u32,
    stride: u32,
    fold_even: u32,
    _pad0: u32,
    _pad1: u32,
    r_fold: [u32; 4],
}

unsafe impl Pod for FoldAndEvalBParams {}
unsafe impl Zeroable for FoldAndEvalBParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MatAndEvalBParams {
    l2: u32,
    mat_rows: u32,
    eval_rows: u32,
    grid_x: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    one_m: [u32; 4],
    r_fold: [u32; 4],
}

unsafe impl Pod for MatAndEvalBParams {}
unsafe impl Zeroable for MatAndEvalBParams {}

#[repr(C)]
#[derive(Clone, Copy)]
struct BuildLayerParams {
    l2: u32,
    active_rows: u32,
    needed_rows: u32,
    grid_x: u32,
}

unsafe impl Pod for BuildLayerParams {}
unsafe impl Zeroable for BuildLayerParams {}

#[inline]
fn f_to_u32x4(x: F) -> [u32; 4] {
    let v = val(x);
    [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32]
}

enum GpuHandle {
    Shared(Arc<GpuDevice>),
    Split {
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        limits: DeviceLimits,
    },
}

impl GpuHandle {
    #[inline]
    fn device(&self) -> &wgpu::Device {
        match self {
            Self::Shared(gpu) => &gpu.device,
            Self::Split { device, .. } => device,
        }
    }

    #[inline]
    fn queue(&self) -> &wgpu::Queue {
        match self {
            Self::Shared(gpu) => &gpu.queue,
            Self::Split { queue, .. } => queue,
        }
    }

    #[inline]
    fn limits(&self) -> &DeviceLimits {
        match self {
            Self::Shared(gpu) => &gpu.limits,
            Self::Split { limits, .. } => limits,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum GkrBgKey {
    R0_16([usize; 6]),
    Bucket256([usize; 7]),
    Eq62([usize; 7]),
    MatT16([usize; 6]),
    FoldB([usize; 5]),
    EvalB([usize; 6]),
    FoldAndEvalB([usize; 8]),
    MatAndEvalB([usize; 9]),
    BuildLayerStart([usize; 4]),
    ReduceLayer([usize; 3]),
    Reduce([usize; 3]),
}

impl GkrBgKey {
    #[inline]
    fn contains_ptr(&self, ptr: usize) -> bool {
        match self {
            Self::R0_16(ptrs) | Self::MatT16(ptrs) | Self::EvalB(ptrs) => ptrs.contains(&ptr),
            Self::Bucket256(ptrs) | Self::Eq62(ptrs) => ptrs.contains(&ptr),
            Self::FoldB(ptrs) => ptrs.contains(&ptr),
            Self::FoldAndEvalB(ptrs) => ptrs.contains(&ptr),
            Self::MatAndEvalB(ptrs) => ptrs.contains(&ptr),
            Self::BuildLayerStart(ptrs) => ptrs.contains(&ptr),
            Self::ReduceLayer(ptrs) | Self::Reduce(ptrs) => ptrs.contains(&ptr),
        }
    }
}

#[inline]
fn evict_bind_groups_for(bind_groups: &mut HashMap<GkrBgKey, Arc<wgpu::BindGroup>>, old_ptr: usize) {
    if !bind_groups.is_empty() {
        bind_groups.retain(|k, _| !k.contains_ptr(old_ptr));
    }
}

#[inline]
fn buf_ptr(buf: &wgpu::Buffer) -> usize {
    buf as *const wgpu::Buffer as usize
}

#[derive(Default)]
struct GkrScratchPool {
    out_pairs_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    out_pairs_alt_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    eq_b_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    y_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    eq_c_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    t_p0_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    t_p1_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    nib16_buf: Option<(Arc<wgpu::Buffer>, u64)>,
    pp_p0_a: Option<(Arc<wgpu::Buffer>, u64)>,
    pp_p1_a: Option<(Arc<wgpu::Buffer>, u64)>,
    pp_p0_b: Option<(Arc<wgpu::Buffer>, u64)>,
    pp_p1_b: Option<(Arc<wgpu::Buffer>, u64)>,
    layer_bufs: Vec<Option<(Arc<wgpu::Buffer>, u64)>>,
    pair_readback_staging: Option<(Arc<wgpu::Buffer>, u64)>,
    uniforms: Vec<(Arc<wgpu::Buffer>, u64)>,
    bind_groups: HashMap<GkrBgKey, Arc<wgpu::BindGroup>>,
    host_upload_scratch: Vec<u32>,
    t4_p0: Vec<[F; 4]>,
    t4_p1: Vec<[F; 4]>,
    t16_p0: Vec<[F; 16]>,
    t16_p1: Vec<[F; 16]>,
    host_eq_c: Vec<F>,
    host_eq_b: Vec<F>,
    host_eq_b_rest: Vec<F>,
    host_eq_scratch: Vec<F>,
}

/// WebGPU-resident GKR grand-product prover with workgroup shared-memory bucketing.
pub struct WebGpuGkrProver {
    handle: GpuHandle,
    pipe_r0_16: wgpu::ComputePipeline,
    bgl_r0_16: wgpu::BindGroupLayout,
    pipe_256: wgpu::ComputePipeline,
    bgl_256: wgpu::BindGroupLayout,
    pipe_eq62: wgpu::ComputePipeline,
    bgl_eq62: wgpu::BindGroupLayout,
    pipe_mat_t16: wgpu::ComputePipeline,
    bgl_mat_t16: wgpu::BindGroupLayout,
    pipe_eval_b: wgpu::ComputePipeline,
    bgl_eval_b: wgpu::BindGroupLayout,
    pipe_fold_b: wgpu::ComputePipeline,
    bgl_fold_b: wgpu::BindGroupLayout,
    pipe_fold_and_eval_b: wgpu::ComputePipeline,
    bgl_fold_and_eval_b: wgpu::BindGroupLayout,
    pipe_mat_and_eval_b: wgpu::ComputePipeline,
    bgl_mat_and_eval_b: wgpu::BindGroupLayout,
    pipe_build_layer_start: wgpu::ComputePipeline,
    bgl_build_layer_start: wgpu::BindGroupLayout,
    pipe_reduce_layer: wgpu::ComputePipeline,
    bgl_reduce_layer: wgpu::BindGroupLayout,
    pipe_reduce: wgpu::ComputePipeline,
    bgl_reduce: wgpu::BindGroupLayout,
    pair_staging: wgpu::Buffer,
    scratch: Mutex<GkrScratchPool>,
    gpu_cutoff: usize,
    b_round_gpu_cutoff: usize,
    fast_gpu_gkr: AtomicBool,
}

impl WebGpuGkrProver {
    /// Initialize a standalone WebGPU GKR prover asynchronously (browser `wasm32` and native).
    pub async fn new_async() -> Result<Self, GkrGpuError> {
        let gpu = Arc::new(GpuDevice::new().await?);
        Ok(Self::from_gpu_device(gpu))
    }

    /// Synchronous native constructor.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, GkrGpuError> {
        pollster::block_on(Self::new_async())
    }

    /// Construct from a shared [`Arc<GpuDevice>`] (zero-copy sharing with `ligerito::WebGpuProver`).
    pub fn from_gpu_device(gpu: Arc<GpuDevice>) -> Self {
        let (pipe_r0_16, bgl_r0_16) = build_r0_16_pipeline(&gpu.device);
        let (pipe_256, bgl_256) = build_256_pipeline(&gpu.device);
        let (pipe_eq62, bgl_eq62) = build_eq62_pipeline(&gpu.device);
        let (pipe_mat_t16, bgl_mat_t16) = build_mat_t16_pipeline(&gpu.device);
        let (pipe_eval_b, bgl_eval_b) = build_eval_b_pipeline(&gpu.device);
        let (pipe_fold_b, bgl_fold_b) = build_fold_b_pipeline(&gpu.device);
        let (pipe_fold_and_eval_b, bgl_fold_and_eval_b) =
            build_fold_and_eval_b_pipeline(&gpu.device);
        let (pipe_mat_and_eval_b, bgl_mat_and_eval_b) =
            build_mat_and_eval_b_pipeline(&gpu.device);
        let (pipe_build_layer_start, bgl_build_layer_start, pipe_reduce_layer, bgl_reduce_layer) =
            build_layers_pipelines(&gpu.device);
        let (pipe_reduce, bgl_reduce) = build_reduce_pipeline(&gpu.device);
        let pair_staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_pair_staging"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            handle: GpuHandle::Shared(gpu),
            pipe_r0_16,
            bgl_r0_16,
            pipe_256,
            bgl_256,
            pipe_eq62,
            bgl_eq62,
            pipe_mat_t16,
            bgl_mat_t16,
            pipe_eval_b,
            bgl_eval_b,
            pipe_fold_b,
            bgl_fold_b,
            pipe_fold_and_eval_b,
            bgl_fold_and_eval_b,
            pipe_mat_and_eval_b,
            bgl_mat_and_eval_b,
            pipe_build_layer_start,
            bgl_build_layer_start,
            pipe_reduce_layer,
            bgl_reduce_layer,
            pipe_reduce,
            bgl_reduce,
            pair_staging,
            scratch: Mutex::new(GkrScratchPool::default()),
            gpu_cutoff: DEFAULT_GKR_GPU_CUTOFF,
            b_round_gpu_cutoff: DEFAULT_GKR_B_ROUND_GPU_CUTOFF,
            fast_gpu_gkr: AtomicBool::new(true),
        }
    }

    /// Construct from an existing `wgpu::Device` / `wgpu::Queue` pair.
    pub fn from_device(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        limits: DeviceLimits,
    ) -> Self {
        let (pipe_r0_16, bgl_r0_16) = build_r0_16_pipeline(&device);
        let (pipe_256, bgl_256) = build_256_pipeline(&device);
        let (pipe_eq62, bgl_eq62) = build_eq62_pipeline(&device);
        let (pipe_mat_t16, bgl_mat_t16) = build_mat_t16_pipeline(&device);
        let (pipe_eval_b, bgl_eval_b) = build_eval_b_pipeline(&device);
        let (pipe_fold_b, bgl_fold_b) = build_fold_b_pipeline(&device);
        let (pipe_fold_and_eval_b, bgl_fold_and_eval_b) =
            build_fold_and_eval_b_pipeline(&device);
        let (pipe_mat_and_eval_b, bgl_mat_and_eval_b) =
            build_mat_and_eval_b_pipeline(&device);
        let (pipe_build_layer_start, bgl_build_layer_start, pipe_reduce_layer, bgl_reduce_layer) =
            build_layers_pipelines(&device);
        let (pipe_reduce, bgl_reduce) = build_reduce_pipeline(&device);
        let pair_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gkr_pair_staging"),
            size: 32,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            handle: GpuHandle::Split {
                device,
                queue,
                limits,
            },
            pipe_r0_16,
            bgl_r0_16,
            pipe_256,
            bgl_256,
            pipe_eq62,
            bgl_eq62,
            pipe_mat_t16,
            bgl_mat_t16,
            pipe_eval_b,
            bgl_eval_b,
            pipe_fold_b,
            bgl_fold_b,
            pipe_fold_and_eval_b,
            bgl_fold_and_eval_b,
            pipe_mat_and_eval_b,
            bgl_mat_and_eval_b,
            pipe_build_layer_start,
            bgl_build_layer_start,
            pipe_reduce_layer,
            bgl_reduce_layer,
            pipe_reduce,
            bgl_reduce,
            pair_staging,
            scratch: Mutex::new(GkrScratchPool::default()),
            gpu_cutoff: DEFAULT_GKR_GPU_CUTOFF,
            b_round_gpu_cutoff: DEFAULT_GKR_B_ROUND_GPU_CUTOFF,
            fast_gpu_gkr: AtomicBool::new(true),
        }
    }

    /// Override the bit-matrix element threshold (`l1 * l2`) below which GKR
    /// delegates directly to CPU bucketing. Setting `0` forces GPU shaders on all sizes.
    pub fn with_gpu_cutoff(mut self, cutoff: usize) -> Self {
        self.gpu_cutoff = cutoff;
        self
    }

    /// Override the `(rows * l2)` threshold below which post-bucketed GKR `b`-rounds
    /// hand off back to CPU. Setting `0` forces GPU `b`-rounds and `materialize_t16`.
    pub fn with_b_round_gpu_cutoff(mut self, cutoff: usize) -> Self {
        self.b_round_gpu_cutoff = cutoff;
        self
    }

    /// Current GPU dispatch threshold (`rows * l2`) for resident GKR `b`-rounds.
    pub fn b_round_gpu_cutoff(&self) -> usize {
        self.b_round_gpu_cutoff
    }

    /// Current GPU dispatch threshold (`l1 * l2`) for bucketed GKR layers.
    pub fn gpu_cutoff(&self) -> usize {
        self.gpu_cutoff
    }

    /// Toggle GPU-accelerated bucketed GKR execution live (without restarting WebGPU).
    /// When `false`, falls back cleanly to CPU bucketed GKR for A/B comparison.
    pub fn set_fast_gpu_gkr(&self, enabled: bool) {
        self.fast_gpu_gkr.store(enabled, Ordering::Relaxed);
    }

    /// Whether GPU-accelerated bucketed GKR execution is currently enabled.
    pub fn fast_gpu_gkr(&self) -> bool {
        self.fast_gpu_gkr.load(Ordering::Relaxed)
    }

    /// Pre-upload packed `nib16` nibbles once so multiple primes sharing the same
    /// bit matrix avoid duplicate host-to-GPU uploads.
    pub fn upload_nib16_buffer(&self, nib16: &[u16]) -> Result<wgpu::Buffer, GkrGpuError> {
        self.upload_nib16(nib16)
    }

    /// Adapter limits probed from the active WebGPU device.
    pub fn limits(&self) -> &DeviceLimits {
        self.handle.limits()
    }

    /// Prove `prod_{i=0..l1} ((y[i] - 1) * bits[i, j] + 1) = g_mu[j]` asynchronously using
    /// GPU workgroup shared-memory histograms for the top bucketed GKR layers (`r1 - 1`,
    /// `r1 - 2`, `r1 - 3`).
    pub async fn prove_batched_grand_product_async(
        &self,
        bits: &[u8],
        y: &[F],
        g_mu: &[F],
        r1: usize,
        r2: usize,
        fs: &mut FiatShamir,
    ) -> Result<(GkrGrandProductProof, GkrReduction), GkrGpuError> {
        self.prove_batched_grand_product_with_nibbles_async(bits, y, g_mu, r1, r2, None, fs)
            .await
    }

    /// Synchronous native wrapper around [`Self::prove_batched_grand_product_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prove_batched_grand_product(
        &self,
        bits: &[u8],
        y: &[F],
        g_mu: &[F],
        r1: usize,
        r2: usize,
        fs: &mut FiatShamir,
    ) -> Result<(GkrGrandProductProof, GkrReduction), GkrGpuError> {
        pollster::block_on(self.prove_batched_grand_product_async(bits, y, g_mu, r1, r2, fs))
    }

    /// Same as [`Self::prove_batched_grand_product_async`], optionally reusing precomputed
    /// 16-bit column nibbles.
    pub async fn prove_batched_grand_product_with_nibbles_async(
        &self,
        bits: &[u8],
        y: &[F],
        g_mu: &[F],
        r1: usize,
        r2: usize,
        nib16_opt: Option<&[u16]>,
        fs: &mut FiatShamir,
    ) -> Result<(GkrGrandProductProof, GkrReduction), GkrGpuError> {
        self.prove_batched_grand_product_with_uploaded_nibbles_async(
            bits, y, g_mu, r1, r2, nib16_opt, None, fs,
        )
        .await
    }

    /// Same as [`Self::prove_batched_grand_product_with_nibbles_async`], also accepting
    /// a pre-uploaded GPU `nib16` buffer (shared across multiple primes on the same matrix).
    #[allow(clippy::too_many_arguments)]
    pub async fn prove_batched_grand_product_with_uploaded_nibbles_async(
        &self,
        bits: &[u8],
        y: &[F],
        g_mu: &[F],
        r1: usize,
        r2: usize,
        nib16_opt: Option<&[u16]>,
        nib16_gpu_opt: Option<&wgpu::Buffer>,
        fs: &mut FiatShamir,
    ) -> Result<(GkrGrandProductProof, GkrReduction), GkrGpuError> {
        if r1 > 26 || r2 > 26 {
            return Err(GkrGpuError::InvalidInput("r1 or r2 exceeds 26"));
        }
        let l1 = 1usize
            .checked_shl(r1 as u32)
            .ok_or(GkrGpuError::InvalidInput("l1 overflow"))?;
        let l2 = 1usize
            .checked_shl(r2 as u32)
            .ok_or(GkrGpuError::InvalidInput("l2 overflow"))?;
        if bits.len() != l1.saturating_mul(l2) || y.len() != l1 || g_mu.len() != l2 {
            return Err(GkrGpuError::InvalidInput(
                "bits, y, or g_mu length mismatch",
            ));
        }

        // Hybrid cutoff / live toggle: when disabled or for small bit matrices,
        // CPU bucketed GKR avoids blocking Vulkan/WebGPU fence round-trips and
        // produces bit-identical proofs.
        if !self.fast_gpu_gkr() || l1.saturating_mul(l2) < self.gpu_cutoff {
            return Ok(crate::gkr::prove_batched_grand_product_with_nibbles(
                bits, y, g_mu, r1, r2, nib16_opt, fs,
            ));
        }

        let use_bucketing = l1 >= 16 && r1 >= 4;

        // Precompute or reuse `nib16` before building layers so layers r1, r1 - 1, and r1 - 2
        // are skipped completely when bucketing is active.
        let owned_nib;
        let nib16: &[u16] = if use_bucketing {
            if let Some(n) = nib16_opt {
                if n.len() != (l1 / 16) * l2 {
                    return Err(GkrGpuError::InvalidInput("nib16_opt length mismatch"));
                }
                n
            } else {
                owned_nib = build_nibbles_16(bits, l1, l2);
                &owned_nib
            }
        } else {
            &[]
        };

        let active_y = y.iter().rposition(|&yi| yi != F::one()).map_or(0, |i| i + 1);

        let owned_nib16_buf = if use_bucketing && nib16_gpu_opt.is_none() {
            Some(self.acquire_nib16_buf(nib16)?)
        } else {
            None
        };
        let gpu_resident = if use_bucketing {
            let nib16_buf: &wgpu::Buffer = nib16_gpu_opt
                .or(owned_nib16_buf.as_deref())
                .expect("nib16 GPU buffer");
            let y_buf = self.acquire_y_buf(y)?;
            Some((nib16_buf, y_buf))
        } else {
            None
        };

        let max_layer_bytes = ((l1 / 8).saturating_mul(l2) as u64).saturating_mul(16);
        let use_gpu_layers = use_bucketing
            && (l1 / 16).saturating_mul(l2) >= self.b_round_gpu_cutoff
            && self.check_buffer_size(max_layer_bytes).is_ok();

        let (layers_data, gpu_layers): (Vec<Vec<F>>, Option<Vec<Option<Arc<wgpu::Buffer>>>>) =
            if use_gpu_layers {
                let (nib16_buf, y_buf) = gpu_resident.as_ref().expect("bucketed GPU state");
                let (built, cpu_layers) = self
                    .build_bucketed_layers_gpu(nib16_buf, y_buf, r1, l2, active_y, g_mu)
                    .await?;
                (cpu_layers, Some(built))
            } else if use_bucketing {
                let layers = build_bucketed_layers(nib16, y, r1, l2);
                debug_assert_eq!(&layers[0], g_mu);
                (layers, None)
            } else {
                let mut layers_data: Vec<Vec<F>> = vec![Vec::new(); r1 + 1];
                let mut bottom = Vec::with_capacity(l1 * l2);
                for i in 0..l1 {
                    let yi = y[i];
                    let row = &bits[i * l2..(i + 1) * l2];
                    for &b in row {
                        bottom.push(if b & 1 == 1 { yi } else { F::one() });
                    }
                }
                layers_data[r1] = bottom;
                for k in (0..r1).rev() {
                    let prev = &layers_data[k + 1];
                    let rows = 1usize << k;
                    let mut cur = Vec::with_capacity(rows * l2);
                    for b in 0..rows {
                        let r0 = &prev[(2 * b) * l2..(2 * b + 1) * l2];
                        let r1_s = &prev[(2 * b + 1) * l2..(2 * b + 2) * l2];
                        for c in 0..l2 {
                            cur.push(r0[c].mul(&r1_s[c]));
                        }
                    }
                    layers_data[k] = cur;
                }
                debug_assert_eq!(&layers_data[0], g_mu);
                (layers_data, None)
            };

        let mut cur_r_b: Vec<F> = Vec::new();
        let mut cur_r_c: Vec<F> = (0..r2).map(|_| challenge(fs)).collect();
        let mut cur_claim = mle_eval(g_mu, &cur_r_c);
        let mut layer_proofs = Vec::with_capacity(r1);

        // Reuse one pooled ping-pong buffer set across primes and consecutive proofs
        // for bucketed GPU `b`-rounds. All 4 buffers are sized for `max_rem_rows = l1 / 16`
        // so swapping across layers r1-3, r1-2, r1-1 never shrinks a buffer below
        // `rem_rows * l2 * 16`.
        let mut t16_ping_pong = if use_bucketing
            && (l1 / 16).saturating_mul(l2) >= self.b_round_gpu_cutoff
            && self
                .check_buffer_size(((l1 / 16).saturating_mul(l2) as u64).saturating_mul(16))
                .is_ok()
        {
            let max_rem_rows = l1 / 16;
            let bytes = (max_rem_rows.saturating_mul(l2).max(1) as u64) * 16;
            Some(self.acquire_ping_pong(bytes))
        } else {
            None
        };

        let (
            mut t4_p0,
            mut t4_p1,
            mut t16_p0,
            mut t16_p1,
            mut host_eq_c,
            mut host_eq_b,
            mut host_eq_b_rest,
            mut host_eq_scratch,
        ) = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::take(&mut pool.t4_p0),
                std::mem::take(&mut pool.t4_p1),
                std::mem::take(&mut pool.t16_p0),
                std::mem::take(&mut pool.t16_p1),
                std::mem::take(&mut pool.host_eq_c),
                std::mem::take(&mut pool.host_eq_b),
                std::mem::take(&mut pool.host_eq_b_rest),
                std::mem::take(&mut pool.host_eq_scratch),
            )
        };

        for k in 0..r1 {
            let n_vars = k + r2;
            let mut cur_rows = 1usize << k;
            let mut active_cur = active_y.div_ceil(1usize << (r1 - k));

            eq_table_into(&cur_r_c, &mut host_eq_c, &mut host_eq_scratch);

            let mut rounds = Vec::with_capacity(n_vars);
            let mut r_b_new = Vec::with_capacity(k);
            let mut r_c_new = Vec::with_capacity(r2);

            let max_bucket_rounds = if gpu_resident.is_some() && r1 >= 4 {
                if k + 1 == r1 && k >= 3 {
                    3usize
                } else if k + 2 == r1 && k >= 2 {
                    2usize
                } else if k + 3 == r1 && k >= 1 {
                    1usize
                } else {
                    0usize
                }
            } else {
                0usize
            };

            let mut eq_prefix = F::one();

            let mut cpu_b_start = max_bucket_rounds;
            let (mut p0, mut p1) = if max_bucket_rounds == 3 {
                let (nib16_buf, y_buf) = gpu_resident.as_ref().expect("bucketed GPU state");
                let eq_c_buf = self.acquire_eq_c_buf(&host_eq_c)?;
                let one = F::one();

                // --- Round 0 (b_0): GPU 16-bucket shared-memory histogram ---
                let r0 = {
                    let active_b_rest = active_cur.div_ceil(2);
                    let alpha = cur_r_b[0];
                    eq_table_into(&cur_r_b[1..], &mut host_eq_b_rest, &mut host_eq_scratch);
                    let (t0_acc, t_inf_acc) = self
                        .eval_r0_16_gpu(
                            nib16_buf,
                            &eq_c_buf,
                            &host_eq_b_rest,
                            y_buf,
                            l2,
                            active_b_rest,
                        )
                        .await?;
                    active_cur = active_b_rest;
                    emit_gruen_round(
                        fs,
                        alpha,
                        t0_acc,
                        t_inf_acc,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                    )
                };

                // Build T^{(2)} tables: 4 entries per `(g in 0..l1/4, side in 0..2)`.
                let groups_r1 = cur_rows / 2;
                t4_p0.clear();
                t4_p1.clear();
                t4_p0.reserve(groups_r1.saturating_sub(t4_p0.capacity()));
                t4_p1.reserve(groups_r1.saturating_sub(t4_p1.capacity()));
                for g in 0..groups_r1 {
                    t4_p0.push(fold_2_to_4([one, y[4 * g]], [one, y[4 * g + 2]], r0));
                    t4_p1.push(fold_2_to_4(
                        [one, y[4 * g + 1]],
                        [one, y[4 * g + 3]],
                        r0,
                    ));
                }

                // --- Round 1 (b_1): GPU 256-bucket shared-memory histogram (mode = 0) ---
                let r1_ch = {
                    let active_b_rest = active_cur.div_ceil(2);
                    let alpha = cur_r_b[1];
                    eq_table_into(&cur_r_b[2..], &mut host_eq_b_rest, &mut host_eq_scratch);
                    let (t0_acc, t_inf_acc) = self
                        .eval_bucket_256_gpu(
                            nib16_buf,
                            &eq_c_buf,
                            &host_eq_b_rest,
                            &t4_p0,
                            &t4_p1,
                            l2,
                            active_b_rest,
                            0,
                        )
                        .await?;
                    active_cur = active_b_rest;
                    emit_gruen_round(
                        fs,
                        alpha,
                        t0_acc,
                        t_inf_acc,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                    )
                };

                // Build T^{(3)} tables: 16 entries per `(g in 0..l1/8, side in 0..2)`.
                let groups_r2 = groups_r1 / 2;
                t16_p0.clear();
                t16_p1.clear();
                t16_p0.reserve(groups_r2.saturating_sub(t16_p0.capacity()));
                t16_p1.reserve(groups_r2.saturating_sub(t16_p1.capacity()));
                for g in 0..groups_r2 {
                    t16_p0.push(fold_4_to_16(&t4_p0[2 * g], &t4_p0[2 * g + 1], r1_ch));
                    t16_p1.push(fold_4_to_16(&t4_p1[2 * g], &t4_p1[2 * g + 1], r1_ch));
                }

                let t3_p0_buf = self.acquire_t_p0_buf(&t16_p0)?;
                let t3_p1_buf = self.acquire_t_p1_buf(&t16_p1)?;

                // --- Round 2 (b_2): GPU Eq. 62 4-way 256-bucket shared-memory histogram (mode = 0) ---
                let r2_ch = {
                    let active_b_rest = active_cur.div_ceil(2);
                    let alpha = cur_r_b[2];
                    eq_table_into(&cur_r_b[3..], &mut host_eq_b_rest, &mut host_eq_scratch);
                    let (t0_acc, t_inf_acc) = self
                        .eval_eq62_bufs_gpu(
                            nib16_buf,
                            &eq_c_buf,
                            &host_eq_b_rest,
                            &t3_p0_buf,
                            &t3_p1_buf,
                            l2,
                            active_b_rest,
                            0,
                        )
                        .await?;
                    active_cur = active_b_rest;
                    emit_gruen_round(
                        fs,
                        alpha,
                        t0_acc,
                        t_inf_acc,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                    )
                };

                let rem_rows = groups_r2 / 2;
                let mat_bytes = (rem_rows.saturating_mul(l2) as u64).saturating_mul(16);
                if active_cur == 0 {
                    cur_rows = rem_rows;
                    (Vec::new(), Vec::new())
                } else if rem_rows * l2 >= self.b_round_gpu_cutoff
                    && t16_ping_pong.is_some()
                    && self.check_buffer_size(mat_bytes).is_ok()
                {
                    let (p0_mat, p1_mat, next_b, final_rows, final_active) = self
                        .run_gpu_b_rounds_from_t16(
                            t16_ping_pong.as_mut().expect("ping-pong buffers"),
                            nib16_buf,
                            &t3_p0_buf,
                            &t3_p1_buf,
                            &eq_c_buf,
                            &cur_r_b,
                            max_bucket_rounds,
                            k,
                            rem_rows,
                            active_cur,
                            l2,
                            0,
                            r2_ch,
                            fs,
                            &mut cur_claim,
                            &mut eq_prefix,
                            &mut rounds,
                            &mut r_b_new,
                            &mut host_eq_b_rest,
                            &mut host_eq_scratch,
                        )
                        .await?;
                    cpu_b_start = next_b;
                    cur_rows = final_rows;
                    active_cur = final_active;
                    (p0_mat, p1_mat)
                } else {
                    let active_even = ((active_cur + 1) & !1).min(rem_rows);
                    let (p0_mat, p1_mat) = materialize_from_t16(
                        nib16,
                        l2,
                        &t16_p0,
                        &t16_p1,
                        active_even,
                        r2_ch,
                        split_interleaved_16,
                    );
                    cur_rows = rem_rows;
                    (p0_mat, p1_mat)
                }
            } else if max_bucket_rounds == 2 {
                let (nib16_buf, _) = gpu_resident.as_ref().expect("bucketed GPU state");
                let eq_c_buf = self.acquire_eq_c_buf(&host_eq_c)?;
                let one = F::one();

                t4_p0.clear();
                t4_p1.clear();
                t4_p0.reserve(cur_rows.saturating_sub(t4_p0.capacity()));
                t4_p1.reserve(cur_rows.saturating_sub(t4_p1.capacity()));
                for b in 0..cur_rows {
                    let y0 = y[4 * b];
                    let y1 = y[4 * b + 1];
                    let y2 = y[4 * b + 2];
                    let y3 = y[4 * b + 3];
                    t4_p0.push([one, y0, y1, y0.mul(&y1)]);
                    t4_p1.push([one, y2, y3, y2.mul(&y3)]);
                }

                // --- Round 0 (b_0): GPU 256-bucket shared-memory histogram (mode = 1) ---
                let r0 = {
                    let active_b_rest = active_cur.div_ceil(2);
                    let alpha = cur_r_b[0];
                    eq_table_into(&cur_r_b[1..], &mut host_eq_b_rest, &mut host_eq_scratch);
                    let (t0_acc, t_inf_acc) = self
                        .eval_bucket_256_gpu(
                            nib16_buf,
                            &eq_c_buf,
                            &host_eq_b_rest,
                            &t4_p0,
                            &t4_p1,
                            l2,
                            active_b_rest,
                            1,
                        )
                        .await?;
                    active_cur = active_b_rest;
                    emit_gruen_round(
                        fs,
                        alpha,
                        t0_acc,
                        t_inf_acc,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                    )
                };

                let groups_r1 = cur_rows / 2;
                t16_p0.clear();
                t16_p1.clear();
                t16_p0.reserve(groups_r1.saturating_sub(t16_p0.capacity()));
                t16_p1.reserve(groups_r1.saturating_sub(t16_p1.capacity()));
                for g in 0..groups_r1 {
                    t16_p0.push(fold_4_to_16(&t4_p0[2 * g], &t4_p0[2 * g + 1], r0));
                    t16_p1.push(fold_4_to_16(&t4_p1[2 * g], &t4_p1[2 * g + 1], r0));
                }

                let t2_p0_buf = self.acquire_t_p0_buf(&t16_p0)?;
                let t2_p1_buf = self.acquire_t_p1_buf(&t16_p1)?;

                // --- Round 1 (b_1): GPU Eq. 62 4-way 256-bucket shared-memory histogram (mode = 1) ---
                let r1_ch = {
                    let active_b_rest = active_cur.div_ceil(2);
                    let alpha = cur_r_b[1];
                    eq_table_into(&cur_r_b[2..], &mut host_eq_b_rest, &mut host_eq_scratch);
                    let (t0_acc, t_inf_acc) = self
                        .eval_eq62_bufs_gpu(
                            nib16_buf,
                            &eq_c_buf,
                            &host_eq_b_rest,
                            &t2_p0_buf,
                            &t2_p1_buf,
                            l2,
                            active_b_rest,
                            1,
                        )
                        .await?;
                    active_cur = active_b_rest;
                    emit_gruen_round(
                        fs,
                        alpha,
                        t0_acc,
                        t_inf_acc,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                    )
                };

                let rem_rows = groups_r1 / 2;
                let mat_bytes = (rem_rows.saturating_mul(l2) as u64).saturating_mul(16);
                if active_cur == 0 {
                    cur_rows = rem_rows;
                    (Vec::new(), Vec::new())
                } else if rem_rows * l2 >= self.b_round_gpu_cutoff
                    && t16_ping_pong.is_some()
                    && self.check_buffer_size(mat_bytes).is_ok()
                {
                    let (p0_mat, p1_mat, next_b, final_rows, final_active) = self
                        .run_gpu_b_rounds_from_t16(
                            t16_ping_pong.as_mut().expect("ping-pong buffers"),
                            nib16_buf,
                            &t2_p0_buf,
                            &t2_p1_buf,
                            &eq_c_buf,
                            &cur_r_b,
                            max_bucket_rounds,
                            k,
                            rem_rows,
                            active_cur,
                            l2,
                            1,
                            r1_ch,
                            fs,
                            &mut cur_claim,
                            &mut eq_prefix,
                            &mut rounds,
                            &mut r_b_new,
                            &mut host_eq_b_rest,
                            &mut host_eq_scratch,
                        )
                        .await?;
                    cpu_b_start = next_b;
                    cur_rows = final_rows;
                    active_cur = final_active;
                    (p0_mat, p1_mat)
                } else {
                    let active_even = ((active_cur + 1) & !1).min(rem_rows);
                    let (p0_mat, p1_mat) = materialize_from_t16(
                        nib16,
                        l2,
                        &t16_p0,
                        &t16_p1,
                        active_even,
                        r1_ch,
                        split_paired_16,
                    );
                    cur_rows = rem_rows;
                    (p0_mat, p1_mat)
                }
            } else if max_bucket_rounds == 1 {
                let (nib16_buf, _) = gpu_resident.as_ref().expect("bucketed GPU state");
                let eq_c_buf = self.acquire_eq_c_buf(&host_eq_c)?;

                t16_p0.clear();
                t16_p1.clear();
                t16_p0.reserve(cur_rows.saturating_sub(t16_p0.capacity()));
                t16_p1.reserve(cur_rows.saturating_sub(t16_p1.capacity()));
                for b in 0..cur_rows {
                    t16_p0.push(quad_entry_table(&y[8 * b..8 * b + 4]));
                    t16_p1.push(quad_entry_table(&y[8 * b + 4..8 * b + 8]));
                }

                let t1_p0_buf = self.acquire_t_p0_buf(&t16_p0)?;
                let t1_p1_buf = self.acquire_t_p1_buf(&t16_p1)?;

                // --- Round 0 (b_0): GPU Eq. 62 4-way 256-bucket shared-memory histogram (mode = 2) ---
                let r0 = {
                    let active_b_rest = active_cur.div_ceil(2);
                    let alpha = cur_r_b[0];
                    eq_table_into(&cur_r_b[1..], &mut host_eq_b_rest, &mut host_eq_scratch);
                    let (t0_acc, t_inf_acc) = self
                        .eval_eq62_bufs_gpu(
                            nib16_buf,
                            &eq_c_buf,
                            &host_eq_b_rest,
                            &t1_p0_buf,
                            &t1_p1_buf,
                            l2,
                            active_b_rest,
                            2,
                        )
                        .await?;
                    active_cur = active_b_rest;
                    emit_gruen_round(
                        fs,
                        alpha,
                        t0_acc,
                        t_inf_acc,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                    )
                };

                let rem_rows = cur_rows / 2;
                let mat_bytes = (rem_rows.saturating_mul(l2) as u64).saturating_mul(16);
                if active_cur == 0 {
                    cur_rows = rem_rows;
                    (Vec::new(), Vec::new())
                } else if rem_rows * l2 >= self.b_round_gpu_cutoff
                    && t16_ping_pong.is_some()
                    && self.check_buffer_size(mat_bytes).is_ok()
                {
                    let (p0_mat, p1_mat, next_b, final_rows, final_active) = self
                        .run_gpu_b_rounds_from_t16(
                            t16_ping_pong.as_mut().expect("ping-pong buffers"),
                            nib16_buf,
                            &t1_p0_buf,
                            &t1_p1_buf,
                            &eq_c_buf,
                            &cur_r_b,
                            max_bucket_rounds,
                            k,
                            rem_rows,
                            active_cur,
                            l2,
                            2,
                            r0,
                            fs,
                            &mut cur_claim,
                            &mut eq_prefix,
                            &mut rounds,
                            &mut r_b_new,
                            &mut host_eq_b_rest,
                            &mut host_eq_scratch,
                        )
                        .await?;
                    cpu_b_start = next_b;
                    cur_rows = final_rows;
                    active_cur = final_active;
                    (p0_mat, p1_mat)
                } else {
                    let active_even = ((active_cur + 1) & !1).min(rem_rows);
                    let (p0_mat, p1_mat) = materialize_from_t16(
                        nib16,
                        l2,
                        &t16_p0,
                        &t16_p1,
                        active_even,
                        r0,
                        split_quad_16,
                    );
                    cur_rows = rem_rows;
                    (p0_mat, p1_mat)
                }
            } else if k == 0 {
                if active_cur == 0 {
                    (vec![F::one(); l2], vec![F::one(); l2])
                } else if layers_data.len() > 1 && !layers_data[1].is_empty() {
                    let next_layer = &layers_data[1];
                    (
                        next_layer[..l2].to_vec(),
                        next_layer[l2..2 * l2].to_vec(),
                    )
                } else if let Some(gl) = gpu_layers.as_ref() {
                    let buf = gl[1].as_ref().expect("GPU layer 1 buffer");
                    let encoder = self.handle.device().create_command_encoder(
                        &wgpu::CommandEncoderDescriptor {
                            label: Some("gkr_layer1_readback_enc"),
                        },
                    );
                    let mut layer1 = self.read_gf128_from_gpu_async(encoder, buf, 2 * l2).await?;
                    let p1_vec = layer1.split_off(l2);
                    (layer1, p1_vec)
                } else {
                    unreachable!("layer 1 missing")
                }
            } else if cur_rows * l2 >= self.b_round_gpu_cutoff
                && active_cur > 0
                && self
                    .check_buffer_size(
                        ((((active_cur + 1) & !1).min(cur_rows) * 2).saturating_mul(l2) as u64)
                            .saturating_mul(16),
                    )
                    .is_ok()
            {
                let eq_c_buf = self.acquire_eq_c_buf(&host_eq_c)?;
                let owned_next_layer_buf;
                let next_layer_buf: &wgpu::Buffer = if let Some(gl) = gpu_layers.as_ref() {
                    gl[k + 1].as_deref().expect("GPU layer buffer")
                } else {
                    let active_even = ((active_cur + 1) & !1).min(cur_rows);
                    let active_slice_len = (active_even * 2) * l2;
                    let slice = &layers_data[k + 1][..active_slice_len];
                    let bytes = (slice.len().max(1) as u64) * 16;
                    self.check_buffer_size(bytes)?;
                    owned_next_layer_buf = self.acquire_layer_buf(k + 1, bytes);
                    self.write_gf128_slice_to_buf(&owned_next_layer_buf, slice);
                    &owned_next_layer_buf
                };
                let (p0_mat, p1_mat, next_b, final_rows, final_active) = self
                    .run_gpu_b_rounds_from_interleaved(
                        next_layer_buf,
                        &eq_c_buf,
                        &cur_r_b,
                        k,
                        cur_rows,
                        active_cur,
                        l2,
                        fs,
                        &mut cur_claim,
                        &mut eq_prefix,
                        &mut rounds,
                        &mut r_b_new,
                        &mut host_eq_b_rest,
                        &mut host_eq_scratch,
                    )
                    .await?;
                cpu_b_start = next_b;
                cur_rows = final_rows;
                active_cur = final_active;
                (p0_mat, p1_mat)
            } else {
                (Vec::new(), Vec::new())
            };

            // Remaining `b` rounds (already reduced by bucketed + GPU-resident `b`-rounds).
            let mut in_place = p0.is_empty();
            let has_cpu_next_layer = k + 1 < layers_data.len() && !layers_data[k + 1].is_empty();
            let owned_cpu_next_layer: Vec<F> =
                if in_place && cpu_b_start < k && active_cur > 0 && !has_cpu_next_layer {
                    if let Some(gl) = gpu_layers.as_ref() {
                        let active_even = ((active_cur + 1) & !1).min(cur_rows);
                        let buf = gl[k + 1]
                            .as_ref()
                            .expect("GPU layer buffer for CPU fallback");
                        let encoder = self.handle.device().create_command_encoder(
                            &wgpu::CommandEncoderDescriptor {
                                label: Some("gkr_cpu_fallback_layer_readback_enc"),
                            },
                        );
                        self.read_gf128_from_gpu_async(encoder, buf, (active_even * 2) * l2)
                            .await?
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
            let next_layer: &[F] = if !owned_cpu_next_layer.is_empty() {
                &owned_cpu_next_layer
            } else if has_cpu_next_layer {
                &layers_data[k + 1]
            } else {
                &[]
            };
            for b_round in cpu_b_start..k {
                let alpha = cur_r_b[b_round];
                let next_rows = cur_rows / 2;
                let active_next = active_cur.div_ceil(2);
                eq_table_into(&cur_r_b[b_round + 1..], &mut host_eq_b_rest, &mut host_eq_scratch);
                let tail_t0 = host_eq_b_rest[active_next..]
                    .iter()
                    .fold(F::zero(), |a, b| a.add(b));
                let (t0_acc, t_inf_acc) = if active_next == 0 {
                    (tail_t0, F::zero())
                } else {
                    let (m0, m1, stride, off0, off1): (&[F], &[F], usize, usize, usize) =
                        if in_place {
                            (next_layer, next_layer, 2, 0, 1)
                        } else {
                            (&p0, &p1, 1, 0, 0)
                        };
                    let eval_br = |br: usize| {
                        let ra0 = ((2 * br) * stride + off0) * l2;
                        let ra1 = ((2 * br + 1) * stride + off0) * l2;
                        let rb0 = ((2 * br) * stride + off1) * l2;
                        let rb1 = ((2 * br + 1) * stride + off1) * l2;
                        let a0_row = &m0[ra0..ra0 + l2];
                        let a1_row = &m0[ra1..ra1 + l2];
                        let b0_row = &m1[rb0..rb0 + l2];
                        let b1_row = &m1[rb1..rb1 + l2];
                        let mut s0 = F::zero();
                        let mut s2 = F::zero();
                        for c in 0..l2 {
                            let ec = host_eq_c[c];
                            let a0 = a0_row[c];
                            let b0 = b0_row[c];
                            s0 = s0.add(&ec.mul(&a0).mul(&b0));
                            s2 = s2.add(&ec.mul(&a0.add(&a1_row[c])).mul(&b0.add(&b1_row[c])));
                        }
                        let eb = host_eq_b_rest[br];
                        (eb.mul(&s0), eb.mul(&s2))
                    };
                    #[cfg(feature = "parallel")]
                    let (t0_active, t_inf_active) = if active_next * l2 >= 2048 {
                        (0..active_next)
                            .into_par_iter()
                            .map(eval_br)
                            .reduce(
                                || (F::zero(), F::zero()),
                                |a, b| (a.0.add(&b.0), a.1.add(&b.1)),
                            )
                    } else {
                        (0..active_next).map(eval_br).fold(
                            (F::zero(), F::zero()),
                            |a, b| (a.0.add(&b.0), a.1.add(&b.1)),
                        )
                    };
                    #[cfg(not(feature = "parallel"))]
                    let (t0_active, t_inf_active) = (0..active_next).map(eval_br).fold(
                        (F::zero(), F::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1)),
                    );
                    (t0_active.add(&tail_t0), t_inf_active)
                };
                let rj = emit_gruen_round(
                    fs,
                    alpha,
                    t0_acc,
                    t_inf_acc,
                    &mut cur_claim,
                    &mut eq_prefix,
                    &mut rounds,
                    &mut r_b_new,
                );
                if active_next > 0 {
                    let active_even = ((active_cur + 1) & !1).min(cur_rows);
                    let next_active_even = ((active_next + 1) & !1).min(next_rows);
                    let (mut np0, mut np1) = if in_place {
                        (
                            fold_b_rows_strided(next_layer, active_even, l2, rj, 2, 0),
                            fold_b_rows_strided(next_layer, active_even, l2, rj, 2, 1),
                        )
                    } else {
                        (
                            fold_b_rows_lsb(&p0, active_even, l2, rj),
                            fold_b_rows_lsb(&p1, active_even, l2, rj),
                        )
                    };
                    if next_active_even > active_next {
                        np0.resize(next_active_even * l2, F::one());
                        np1.resize(next_active_even * l2, F::one());
                    }
                    p0 = np0;
                    p1 = np1;
                    in_place = false;
                }
                cur_rows = next_rows;
                active_cur = active_next;
            }

            if active_cur == 0 {
                p0 = vec![F::one(); l2];
                p1 = vec![F::one(); l2];
            }

            // Fold `c` variables (0..r2) with Gruen eq-factorization.
            debug_assert_eq!(eq_prefix, eq_eval(&cur_r_b, &r_b_new));
            for c_round in 0..r2 {
                let alpha = cur_r_c[c_round];
                eq_table_into(&cur_r_c[c_round + 1..], &mut host_eq_c, &mut host_eq_scratch);
                let half = host_eq_c.len();
                let mut t0_acc = F::zero();
                let mut t_inf_acc = F::zero();
                for i in 0..half {
                    let ec = host_eq_c[i];
                    let a0 = p0[2 * i];
                    let a1 = p0[2 * i + 1];
                    let b0 = p1[2 * i];
                    let b1 = p1[2 * i + 1];
                    t0_acc = t0_acc.add(&ec.mul(&a0).mul(&b0));
                    t_inf_acc = t_inf_acc.add(&ec.mul(&a0.add(&a1)).mul(&b0.add(&b1)));
                }
                let t0_scaled = eq_prefix.mul(&t0_acc);
                let t_inf_scaled = eq_prefix.mul(&t_inf_acc);
                let raw = [val(t0_scaled), val(t_inf_scaled)];
                absorb_f(fs, b"bitz-gkr-round", &[t0_scaled, t_inf_scaled]);
                let rj = challenge(fs);
                cur_claim = eval_gruen_round(cur_claim, alpha, t0_scaled, t_inf_scaled, rj)
                    .expect("nonzero alpha");
                eq_prefix = eq_prefix.mul(&F::one().add(&alpha).add(&rj));
                rounds.push(raw);
                r_c_new.push(rj);
                p0 = fold_half_c_lsb(&p0, rj);
                p1 = fold_half_c_lsb(&p1, rj);
            }

            let v0 = p0[0];
            let v1 = p1[0];
            absorb_f(fs, b"bitz-gkr-layer-evals", &[v0, v1]);
            let s = challenge(fs);
            cur_claim = F::one().add(&s).mul(&v0).add(&s.mul(&v1));
            cur_r_b = std::iter::once(s).chain(r_b_new).collect();
            cur_r_c = r_c_new;

            layer_proofs.push(GkrLayerProof {
                rounds,
                v0: val(v0),
                v1: val(v1),
            });
        }

        eq_table_into(&cur_r_b, &mut host_eq_b, &mut host_eq_scratch);
        let mut z = Vec::with_capacity(l1);
        for i in 0..l1 {
            z.push(y[i].add(&F::one()).mul(&host_eq_b[i]));
        }
        {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            pool.t4_p0 = t4_p0;
            pool.t4_p1 = t4_p1;
            pool.t16_p0 = t16_p0;
            pool.t16_p1 = t16_p1;
            pool.host_eq_c = host_eq_c;
            pool.host_eq_b = host_eq_b;
            pool.host_eq_b_rest = host_eq_b_rest;
            pool.host_eq_scratch = host_eq_scratch;
        }
        let fold_row = |mut acc: Vec<F>, i: usize| {
            let zi = z[i];
            if zi != F::zero() {
                let row = &bits[i * l2..(i + 1) * l2];
                for j in 0..l2 {
                    if row[j] & 1 == 1 {
                        acc[j] = acc[j].add(&zi);
                    }
                }
            }
            acc
        };
        #[cfg(feature = "parallel")]
        let col_claims = if l1 * l2 >= 8192 {
            (0..l1)
                .into_par_iter()
                .fold(|| vec![F::zero(); l2], fold_row)
                .reduce(
                    || vec![F::zero(); l2],
                    |mut a, b| {
                        for j in 0..l2 {
                            a[j] = a[j].add(&b[j]);
                        }
                        a
                    },
                )
        } else {
            (0..l1).fold(vec![F::zero(); l2], fold_row)
        };
        #[cfg(not(feature = "parallel"))]
        let col_claims = (0..l1).fold(vec![F::zero(); l2], fold_row);

        absorb_f(fs, b"bitz-gkr-col-claims", &col_claims);

        Ok((
            GkrGrandProductProof {
                r1,
                r2,
                layers: layer_proofs,
                col_claims: col_claims.iter().copied().map(val).collect(),
            },
            GkrReduction { z, col_claims },
        ))
    }

    fn check_buffer_size(&self, bytes: u64) -> Result<(), GkrGpuError> {
        let limit = (self.handle.limits().max_storage_buffer_binding_size() as u64)
            .min(self.handle.limits().max_buffer_size());
        if bytes > limit {
            return Err(GkrGpuError::BufferLimitExceeded {
                requested: bytes,
                limit,
            });
        }
        Ok(())
    }

    fn storage_buffer_limit(&self) -> u64 {
        (self.handle.limits().max_storage_buffer_binding_size() as u64)
            .min(self.handle.limits().max_buffer_size())
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_storage_slot(
        device: &wgpu::Device,
        limit: u64,
        slot: &mut Option<(Arc<wgpu::Buffer>, u64)>,
        bind_groups: &mut HashMap<GkrBgKey, Arc<wgpu::BindGroup>>,
        min_bytes: u64,
        min_floor: u64,
        align_mask: u64,
        usage: wgpu::BufferUsages,
        label: &'static str,
    ) -> Arc<wgpu::Buffer> {
        let min_bytes = min_bytes.max(min_floor);
        if let Some((buf, cap)) = slot.as_ref() {
            if *cap >= min_bytes {
                return Arc::clone(buf);
            }
        }
        let prev_cap = slot.as_ref().map_or(0, |(_, c)| *c);
        let mut alloc_bytes = min_bytes
            .max(prev_cap.saturating_mul(2))
            .checked_next_power_of_two()
            .unwrap_or(limit);
        if alloc_bytes > limit && limit >= min_bytes {
            alloc_bytes = (limit & !align_mask).max(min_bytes);
        }
        let buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: alloc_bytes,
            usage,
            mapped_at_creation: false,
        }));
        let old_buf = slot.replace((Arc::clone(&buf), alloc_bytes));
        if let Some((old, _)) = old_buf {
            evict_bind_groups_for(bind_groups, buf_ptr(&old));
        }
        buf
    }

    fn is_pooled_nib16(&self, buf: &wgpu::Buffer) -> bool {
        let pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        pool.nib16_buf
            .as_ref()
            .is_some_and(|(b, _)| std::ptr::eq(b.as_ref(), buf))
    }

    fn get_or_create_bg<C>(&self, key: Option<GkrBgKey>, create: C) -> Arc<wgpu::BindGroup>
    where
        C: FnOnce() -> wgpu::BindGroup,
    {
        if let Some(k) = key {
            let pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bg) = pool.bind_groups.get(&k) {
                return Arc::clone(bg);
            }
            drop(pool);
            let bg = Arc::new(create());
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            pool.bind_groups.insert(k, Arc::clone(&bg));
            bg
        } else {
            Arc::new(create())
        }
    }

    fn acquire_out_pairs(&self, min_bytes: u64) -> Arc<wgpu::Buffer> {
        let limit = self.storage_buffer_limit();
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let pool = &mut *pool;
        Self::acquire_storage_slot(
            self.handle.device(),
            limit,
            &mut pool.out_pairs_buf,
            &mut pool.bind_groups,
            min_bytes,
            32,
            31,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            "gkr_scratch_out_pairs",
        )
    }

    fn acquire_out_pairs_alt(&self, min_bytes: u64) -> Arc<wgpu::Buffer> {
        let limit = self.storage_buffer_limit();
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let pool = &mut *pool;
        Self::acquire_storage_slot(
            self.handle.device(),
            limit,
            &mut pool.out_pairs_alt_buf,
            &mut pool.bind_groups,
            min_bytes,
            32,
            31,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            "gkr_scratch_out_pairs_alt",
        )
    }

    fn acquire_ping_pong(
        &self,
        min_bytes: u64,
    ) -> (
        Arc<wgpu::Buffer>,
        Arc<wgpu::Buffer>,
        Arc<wgpu::Buffer>,
        Arc<wgpu::Buffer>,
    ) {
        let limit = self.storage_buffer_limit();
        let dev = self.handle.device();
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let pool = &mut *pool;
        let p0_a = Self::acquire_storage_slot(
            dev,
            limit,
            &mut pool.pp_p0_a,
            &mut pool.bind_groups,
            min_bytes,
            16,
            15,
            usage,
            "gkr_pp_p0_a",
        );
        let p1_a = Self::acquire_storage_slot(
            dev,
            limit,
            &mut pool.pp_p1_a,
            &mut pool.bind_groups,
            min_bytes,
            16,
            15,
            usage,
            "gkr_pp_p1_a",
        );
        let p0_b = Self::acquire_storage_slot(
            dev,
            limit,
            &mut pool.pp_p0_b,
            &mut pool.bind_groups,
            min_bytes,
            16,
            15,
            usage,
            "gkr_pp_p0_b",
        );
        let p1_b = Self::acquire_storage_slot(
            dev,
            limit,
            &mut pool.pp_p1_b,
            &mut pool.bind_groups,
            min_bytes,
            16,
            15,
            usage,
            "gkr_pp_p1_b",
        );
        (p0_a, p1_a, p0_b, p1_b)
    }

    fn acquire_layer_buf(&self, layer_idx: usize, min_bytes: u64) -> Arc<wgpu::Buffer> {
        let limit = self.storage_buffer_limit();
        let dev = self.handle.device();
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let pool = &mut *pool;
        if pool.layer_bufs.len() <= layer_idx {
            pool.layer_bufs.resize_with(layer_idx + 1, || None);
        }
        Self::acquire_storage_slot(
            dev,
            limit,
            &mut pool.layer_bufs[layer_idx],
            &mut pool.bind_groups,
            min_bytes,
            16,
            15,
            usage,
            "gkr_scratch_layer",
        )
    }

    fn acquire_pair_readback_staging(
        &self,
        min_bytes: u64,
    ) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let min_bytes = min_bytes.max(16);
        let limit = self.handle.limits().max_buffer_size();
        if min_bytes > limit {
            return Err(GkrGpuError::BufferLimitExceeded {
                requested: min_bytes,
                limit,
            });
        }
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let pool = &mut *pool;
        Ok(Self::acquire_storage_slot(
            self.handle.device(),
            limit,
            &mut pool.pair_readback_staging,
            &mut pool.bind_groups,
            min_bytes,
            16,
            15,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            "gkr_scratch_pair_readback_staging",
        ))
    }

    fn write_gf128_slice_to_buf(&self, buf: &wgpu::Buffer, elems: &[F]) {
        if elems.is_empty() {
            self.handle.queue().write_buffer(buf, 0, &[0u8; 16]);
            return;
        }
        #[cfg(target_endian = "little")]
        {
            self.handle
                .queue()
                .write_buffer(buf, 0, bytemuck::cast_slice::<F, u8>(elems));
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let raw = &mut pool.host_upload_scratch;
            raw.clear();
            raw.reserve(elems.len() * 4);
            for &e in elems {
                let v = val(e);
                raw.push(v as u32);
                raw.push((v >> 32) as u32);
                raw.push((v >> 64) as u32);
                raw.push((v >> 96) as u32);
            }
            self.handle
                .queue()
                .write_buffer(buf, 0, bytemuck::cast_slice(raw));
        }
    }

    fn write_nested_gf128_to_buf<T: AsRef<[F]>>(
        &self,
        buf: &wgpu::Buffer,
        tables: &[T],
        total: usize,
    ) {
        if total == 0 {
            self.handle.queue().write_buffer(buf, 0, &[0u8; 16]);
            return;
        }
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let raw = &mut pool.host_upload_scratch;
        raw.clear();
        let needed_u32 = total * 4;
        if raw.capacity() < needed_u32 {
            raw.reserve(needed_u32 - raw.len());
        }
        for t in tables {
            #[cfg(target_endian = "little")]
            {
                raw.extend_from_slice(bytemuck::cast_slice::<F, u32>(t.as_ref()));
            }
            #[cfg(not(target_endian = "little"))]
            {
                for &e in t.as_ref() {
                    let v = val(e);
                    raw.push(v as u32);
                    raw.push((v >> 32) as u32);
                    raw.push((v >> 64) as u32);
                    raw.push((v >> 96) as u32);
                }
            }
        }
        self.handle
            .queue()
            .write_buffer(buf, 0, bytemuck::cast_slice(raw));
    }

    fn acquire_eq_b(&self, data: &[F]) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let len = data.len().max(1);
        let min_bytes = (len as u64) * 16;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            Self::acquire_storage_slot(
                self.handle.device(),
                limit,
                &mut pool.eq_b_buf,
            &mut pool.bind_groups,
                min_bytes,
                16,
                15,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "gkr_scratch_eq_b",
            )
        };
        self.write_gf128_slice_to_buf(&buf, data);
        Ok(buf)
    }

    fn acquire_y_buf(&self, data: &[F]) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let len = data.len().max(1);
        let min_bytes = (len as u64) * 16;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            Self::acquire_storage_slot(
                self.handle.device(),
                limit,
                &mut pool.y_buf,
            &mut pool.bind_groups,
                min_bytes,
                16,
                15,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "gkr_scratch_y",
            )
        };
        self.write_gf128_slice_to_buf(&buf, data);
        Ok(buf)
    }

    fn acquire_eq_c_buf(&self, data: &[F]) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let len = data.len().max(1);
        let min_bytes = (len as u64) * 16;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            Self::acquire_storage_slot(
                self.handle.device(),
                limit,
                &mut pool.eq_c_buf,
            &mut pool.bind_groups,
                min_bytes,
                16,
                15,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "gkr_scratch_eq_c",
            )
        };
        self.write_gf128_slice_to_buf(&buf, data);
        Ok(buf)
    }

    fn acquire_t_p0_buf<T: AsRef<[F]>>(&self, tables: &[T]) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let total: usize = tables.iter().map(|t| t.as_ref().len()).sum();
        let min_bytes = (total.max(1) as u64) * 16;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            Self::acquire_storage_slot(
                self.handle.device(),
                limit,
                &mut pool.t_p0_buf,
            &mut pool.bind_groups,
                min_bytes,
                16,
                15,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "gkr_scratch_t_p0",
            )
        };
        self.write_nested_gf128_to_buf(&buf, tables, total);
        Ok(buf)
    }

    fn acquire_t_p1_buf<T: AsRef<[F]>>(&self, tables: &[T]) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let total: usize = tables.iter().map(|t| t.as_ref().len()).sum();
        let min_bytes = (total.max(1) as u64) * 16;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            Self::acquire_storage_slot(
                self.handle.device(),
                limit,
                &mut pool.t_p1_buf,
            &mut pool.bind_groups,
                min_bytes,
                16,
                15,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "gkr_scratch_t_p1",
            )
        };
        self.write_nested_gf128_to_buf(&buf, tables, total);
        Ok(buf)
    }

    fn write_nib16_to_buf(&self, buf: &wgpu::Buffer, nib16: &[u16], word_count: usize) {
        #[cfg(target_endian = "little")]
        if nib16.len() % 2 == 0 && !nib16.is_empty() {
            self.handle
                .queue()
                .write_buffer(buf, 0, bytemuck::cast_slice::<u16, u8>(nib16));
            return;
        }
        let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let packed = &mut pool.host_upload_scratch;
        packed.clear();
        packed.reserve(word_count);
        let mut chunks = nib16.chunks_exact(2);
        for c in &mut chunks {
            packed.push((c[0] as u32) | ((c[1] as u32) << 16));
        }
        if let Some(&last) = chunks.remainder().first() {
            packed.push(last as u32);
        }
        if packed.is_empty() {
            packed.push(0);
        }
        self.handle
            .queue()
            .write_buffer(buf, 0, bytemuck::cast_slice(packed));
    }

    pub(crate) fn acquire_nib16_shared(
        &self,
        nib16: &[u16],
    ) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let word_count = nib16.len().div_ceil(2).max(1);
        let min_bytes = (word_count as u64) * 4;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            if let Some((cached, cap)) = pool.nib16_buf.as_ref() {
                if *cap >= min_bytes && Arc::strong_count(cached) == 1 {
                    Arc::clone(cached)
                } else if Arc::strong_count(cached) > 1 {
                    let prev_cap = *cap;
                    let mut alloc_bytes = min_bytes
                        .max(prev_cap.saturating_mul(2))
                        .checked_next_power_of_two()
                        .unwrap_or(limit);
                    if alloc_bytes > limit && limit >= min_bytes {
                        alloc_bytes = (limit & !3).max(min_bytes);
                    }
                    Arc::new(self.handle.device().create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gkr_scratch_nib16_standalone"),
                        size: alloc_bytes,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }))
                } else {
                    Self::acquire_storage_slot(
                        self.handle.device(),
                        limit,
                        &mut pool.nib16_buf,
                        &mut pool.bind_groups,
                        min_bytes,
                        4,
                        3,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        "gkr_scratch_nib16",
                    )
                }
            } else {
                Self::acquire_storage_slot(
                    self.handle.device(),
                    limit,
                    &mut pool.nib16_buf,
                    &mut pool.bind_groups,
                    min_bytes,
                    4,
                    3,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    "gkr_scratch_nib16",
                )
            }
        };
        self.write_nib16_to_buf(&buf, nib16, word_count);
        Ok(buf)
    }

    fn acquire_nib16_buf(&self, nib16: &[u16]) -> Result<Arc<wgpu::Buffer>, GkrGpuError> {
        let word_count = nib16.len().div_ceil(2).max(1);
        let min_bytes = (word_count as u64) * 4;
        self.check_buffer_size(min_bytes)?;
        let limit = self.storage_buffer_limit();
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            Self::acquire_storage_slot(
                self.handle.device(),
                limit,
                &mut pool.nib16_buf,
                &mut pool.bind_groups,
                min_bytes,
                4,
                3,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                "gkr_scratch_nib16",
            )
        };
        self.write_nib16_to_buf(&buf, nib16, word_count);
        Ok(buf)
    }

    fn acquire_uniform(&self, slot: usize, bytes: &[u8]) -> Arc<wgpu::Buffer> {
        let min_bytes = (bytes.len() as u64).max(16);
        let buf = {
            let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let pool = &mut *pool;
            if slot < pool.uniforms.len() && pool.uniforms[slot].1 >= min_bytes {
                Arc::clone(&pool.uniforms[slot].0)
            } else {
                let alloc_bytes = min_bytes.next_power_of_two().max(64);
                let new_buf = Arc::new(self.handle.device().create_buffer(
                    &wgpu::BufferDescriptor {
                        label: Some("gkr_scratch_uniform"),
                        size: alloc_bytes,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    },
                ));
                if slot < pool.uniforms.len() {
                    let old =
                        std::mem::replace(&mut pool.uniforms[slot], (Arc::clone(&new_buf), alloc_bytes));
                    evict_bind_groups_for(&mut pool.bind_groups, buf_ptr(&old.0));
                } else {
                    while pool.uniforms.len() < slot {
                        let filler = Arc::new(self.handle.device().create_buffer(
                            &wgpu::BufferDescriptor {
                                label: Some("gkr_scratch_uniform"),
                                size: 64,
                                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            },
                        ));
                        pool.uniforms.push((filler, 64));
                    }
                    pool.uniforms.push((Arc::clone(&new_buf), alloc_bytes));
                }
                new_buf
            }
        };
        self.handle.queue().write_buffer(&buf, 0, bytes);
        buf
    }

    fn upload_nib16(&self, nib16: &[u16]) -> Result<wgpu::Buffer, GkrGpuError> {
        let word_count = nib16.len().div_ceil(2).max(1);
        let bytes = (word_count as u64) * 4;
        self.check_buffer_size(bytes)?;
        #[cfg(target_endian = "little")]
        if nib16.len() % 2 == 0 && !nib16.is_empty() {
            return Ok(self.handle.device().create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("gkr_nib16"),
                    contents: bytemuck::cast_slice::<u16, u8>(nib16),
                    usage: wgpu::BufferUsages::STORAGE,
                },
            ));
        }
        let mut packed = vec![0u32; word_count];
        for (i, &w) in nib16.iter().enumerate() {
            packed[i >> 1] |= (w as u32) << ((i & 1) * 16);
        }
        Ok(self
            .handle.device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gkr_nib16"),
                contents: bytemuck::cast_slice(&packed),
                usage: wgpu::BufferUsages::STORAGE,
            }))
    }

    async fn eval_r0_16_gpu(
        &self,
        nib16_buf: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        eq_b_rest: &[F],
        y_buf: &wgpu::Buffer,
        l2: usize,
        active_b_rest: usize,
    ) -> Result<(F, F), GkrGpuError> {
        let tail_t0 = eq_b_rest[active_b_rest..]
            .iter()
            .fold(F::zero(), |a, b| a.add(b));
        if active_b_rest == 0 {
            return Ok((tail_t0, F::zero()));
        }
        let eq_b_buf = self.acquire_eq_b(&eq_b_rest[..active_b_rest])?;
        let out_bytes = (active_b_rest as u64) * 32;
        self.check_buffer_size(out_bytes)?;
        let out_buf = self.acquire_out_pairs(out_bytes);

        let (grid_x, grid_y) = dispatch_2d(active_b_rest);
        let params = BucketParams {
            l2: l2 as u32,
            b_rest_rows: active_b_rest as u32,
            grid_x,
            mode: 0,
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));

        let bg = self.get_or_create_bg(self.is_pooled_nib16(nib16_buf).then(|| GkrBgKey::R0_16([buf_ptr(nib16_buf), buf_ptr(eq_c_buf), buf_ptr(&eq_b_buf), buf_ptr(y_buf), buf_ptr(&out_buf), buf_ptr(&params_buf)])), || self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gkr_r0_bg"),
            layout: &self.bgl_r0_16,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: nib16_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: eq_c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: eq_b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        }));

        let mut encoder = self
            .handle.device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gkr_r0_16_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_r0_16_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_r0_16);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }

        let (t0_gpu, t_inf_gpu) = self
            .reduce_pairs_and_readback(encoder, out_buf, active_b_rest)
            .await?;
        Ok((t0_gpu.add(&tail_t0), t_inf_gpu))
    }

    #[allow(clippy::too_many_arguments)]
    async fn eval_bucket_256_gpu<T: AsRef<[F]>>(
        &self,
        nib16_buf: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        eq_b_rest: &[F],
        t_p0: &[T],
        t_p1: &[T],
        l2: usize,
        active_b_rest: usize,
        mode: u32,
    ) -> Result<(F, F), GkrGpuError> {
        let tail_t0 = eq_b_rest[active_b_rest..]
            .iter()
            .fold(F::zero(), |a, b| a.add(b));
        if active_b_rest == 0 {
            return Ok((tail_t0, F::zero()));
        }
        let eq_b_buf = self.acquire_eq_b(&eq_b_rest[..active_b_rest])?;
        let t_p0_buf = self.acquire_t_p0_buf(&t_p0[..2 * active_b_rest])?;
        let t_p1_buf = self.acquire_t_p1_buf(&t_p1[..2 * active_b_rest])?;
        let out_bytes = (active_b_rest as u64) * 32;
        self.check_buffer_size(out_bytes)?;
        let out_buf = self.acquire_out_pairs(out_bytes);

        let (grid_x, grid_y) = dispatch_2d(active_b_rest);
        let params = BucketParams {
            l2: l2 as u32,
            b_rest_rows: active_b_rest as u32,
            grid_x,
            mode,
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));

        let bg = self.get_or_create_bg(self.is_pooled_nib16(nib16_buf).then(|| GkrBgKey::Bucket256([buf_ptr(nib16_buf), buf_ptr(eq_c_buf), buf_ptr(&eq_b_buf), buf_ptr(&t_p0_buf), buf_ptr(&t_p1_buf), buf_ptr(&out_buf), buf_ptr(&params_buf)])), || self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gkr_256_bg"),
            layout: &self.bgl_256,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: nib16_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: eq_c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: eq_b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: t_p0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: t_p1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        }));

        let mut encoder = self
            .handle.device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gkr_256_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_256_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_256);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }

        let (t0_gpu, t_inf_gpu) = self
            .reduce_pairs_and_readback(encoder, out_buf, active_b_rest)
            .await?;
        Ok((t0_gpu.add(&tail_t0), t_inf_gpu))
    }

    #[allow(clippy::too_many_arguments)]
    async fn eval_eq62_bufs_gpu(
        &self,
        nib16_buf: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        eq_b_rest: &[F],
        t_p0_buf: &wgpu::Buffer,
        t_p1_buf: &wgpu::Buffer,
        l2: usize,
        active_b_rest: usize,
        mode: u32,
    ) -> Result<(F, F), GkrGpuError> {
        let tail_t0 = eq_b_rest[active_b_rest..]
            .iter()
            .fold(F::zero(), |a, b| a.add(b));
        if active_b_rest == 0 {
            return Ok((tail_t0, F::zero()));
        }
        let eq_b_buf = self.acquire_eq_b(&eq_b_rest[..active_b_rest])?;
        let out_bytes = (active_b_rest as u64) * 32;
        self.check_buffer_size(out_bytes)?;
        let out_buf = self.acquire_out_pairs(out_bytes);

        let (grid_x, grid_y) = dispatch_2d(active_b_rest);
        let params = BucketParams {
            l2: l2 as u32,
            b_rest_rows: active_b_rest as u32,
            grid_x,
            mode,
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));

        let bg = self.get_or_create_bg(self.is_pooled_nib16(nib16_buf).then(|| GkrBgKey::Eq62([buf_ptr(nib16_buf), buf_ptr(eq_c_buf), buf_ptr(&eq_b_buf), buf_ptr(t_p0_buf), buf_ptr(t_p1_buf), buf_ptr(&out_buf), buf_ptr(&params_buf)])), || self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gkr_eq62_bg"),
            layout: &self.bgl_eq62,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: nib16_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: eq_c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: eq_b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: t_p0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: t_p1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        }));

        let mut encoder = self
            .handle
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gkr_eq62_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_eq62_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_eq62);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }

        let (t0_gpu, t_inf_gpu) = self
            .reduce_pairs_and_readback(encoder, out_buf, active_b_rest)
            .await?;
        Ok((t0_gpu.add(&tail_t0), t_inf_gpu))
    }

    fn encode_materialize_t16(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        nib16_buf: &wgpu::Buffer,
        t_p0_buf: &wgpu::Buffer,
        t_p1_buf: &wgpu::Buffer,
        p0_out: &wgpu::Buffer,
        p1_out: &wgpu::Buffer,
        l2: usize,
        rem_rows: usize,
        mode: u32,
        r_fold: F,
    ) -> (Arc<wgpu::Buffer>, Arc<wgpu::BindGroup>) {
        let (grid_x, grid_y) = dispatch_2d(rem_rows);
        let one_m = F::one().add(&r_fold);
        let params = MaterializeParams {
            l2: l2 as u32,
            rem_rows: rem_rows as u32,
            grid_x,
            mode,
            one_m: f_to_u32x4(one_m),
            r_fold: f_to_u32x4(r_fold),
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));
        let bg = self.get_or_create_bg(self.is_pooled_nib16(nib16_buf).then(|| GkrBgKey::MatT16([buf_ptr(nib16_buf), buf_ptr(t_p0_buf), buf_ptr(t_p1_buf), buf_ptr(p0_out), buf_ptr(p1_out), buf_ptr(&params_buf)])), || self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gkr_mat_t16_bg"),
            layout: &self.bgl_mat_t16,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: nib16_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: t_p0_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: t_p1_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: p0_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: p1_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: params_buf.as_entire_binding() },
            ],
        }));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_mat_t16_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_mat_t16);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }
        (params_buf, bg)
    }

    fn encode_fold_b_rows(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p0_in: &wgpu::Buffer,
        p1_in: &wgpu::Buffer,
        p0_out: &wgpu::Buffer,
        p1_out: &wgpu::Buffer,
        l2: usize,
        next_rows: usize,
        stride: u32,
        r_fold: F,
    ) -> (Arc<wgpu::Buffer>, Arc<wgpu::BindGroup>) {
        let total = next_rows * l2;
        let total_wg = total.div_ceil(B_ROUND_WG_SIZE);
        let (grid_x, grid_y) = dispatch_2d(total_wg);
        let params = FoldBParams {
            l2: l2 as u32,
            next_rows: next_rows as u32,
            grid_x,
            stride,
            r_fold: f_to_u32x4(r_fold),
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));
        let bg = self.get_or_create_bg(Some(GkrBgKey::FoldB([buf_ptr(p0_in), buf_ptr(p1_in), buf_ptr(p0_out), buf_ptr(p1_out), buf_ptr(&params_buf)])), || self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gkr_fold_b_bg"),
            layout: &self.bgl_fold_b,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p0_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p1_in.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: p0_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: p1_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: params_buf.as_entire_binding() },
            ],
        }));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_fold_b_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_fold_b);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }
        (params_buf, bg)
    }

    fn encode_eval_b_round(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p0: &wgpu::Buffer,
        p1: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        eq_b_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        l2: usize,
        next_rows: usize,
        stride: u32,
    ) -> (Arc<wgpu::Buffer>, Arc<wgpu::BindGroup>) {
        let (grid_x, grid_y) = dispatch_2d(next_rows);
        let params = EvalBParams {
            l2: l2 as u32,
            next_rows: next_rows as u32,
            grid_x,
            stride,
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));
        let bg = self.get_or_create_bg(Some(GkrBgKey::EvalB([buf_ptr(p0), buf_ptr(p1), buf_ptr(eq_c_buf), buf_ptr(eq_b_buf), buf_ptr(out_buf), buf_ptr(&params_buf)])), || self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gkr_eval_b_bg"),
            layout: &self.bgl_eval_b,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: eq_c_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: eq_b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: params_buf.as_entire_binding() },
            ],
        }));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_eval_b_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_eval_b);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }
        (params_buf, bg)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_fold_and_eval_b(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p0_in: &wgpu::Buffer,
        p1_in: &wgpu::Buffer,
        p0_out: &wgpu::Buffer,
        p1_out: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        eq_b_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        l2: usize,
        fold_rows: usize,
        fold_even: usize,
        eval_rows: usize,
        stride: u32,
        r_fold: F,
    ) -> (Arc<wgpu::Buffer>, Arc<wgpu::BindGroup>) {
        let (grid_x, grid_y) = dispatch_2d(eval_rows);
        let params = FoldAndEvalBParams {
            l2: l2 as u32,
            fold_rows: fold_rows as u32,
            eval_rows: eval_rows as u32,
            grid_x,
            stride,
            fold_even: fold_even as u32,
            _pad0: 0,
            _pad1: 0,
            r_fold: f_to_u32x4(r_fold),
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));
        let bg = self.get_or_create_bg(Some(GkrBgKey::FoldAndEvalB([buf_ptr(p0_in), buf_ptr(p1_in), buf_ptr(p0_out), buf_ptr(p1_out), buf_ptr(eq_c_buf), buf_ptr(eq_b_buf), buf_ptr(out_buf), buf_ptr(&params_buf)])), || self
            .handle
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gkr_fold_and_eval_b_bg"),
                layout: &self.bgl_fold_and_eval_b,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: p0_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: p1_in.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: p0_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: p1_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: eq_c_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: eq_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: params_buf.as_entire_binding() },
                ],
            }));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_fold_and_eval_b_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_fold_and_eval_b);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }
        (params_buf, bg)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mat_and_eval_b(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        nib16_buf: &wgpu::Buffer,
        t_p0_buf: &wgpu::Buffer,
        t_p1_buf: &wgpu::Buffer,
        p0_out: &wgpu::Buffer,
        p1_out: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        eq_b_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        l2: usize,
        mat_rows: usize,
        eval_rows: usize,
        mode: u32,
        r_fold: F,
    ) -> (Arc<wgpu::Buffer>, Arc<wgpu::BindGroup>) {
        let (grid_x, grid_y) = dispatch_2d(eval_rows);
        let one_m = F::one().add(&r_fold);
        let params = MatAndEvalBParams {
            l2: l2 as u32,
            mat_rows: mat_rows as u32,
            eval_rows: eval_rows as u32,
            grid_x,
            mode,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            one_m: f_to_u32x4(one_m),
            r_fold: f_to_u32x4(r_fold),
        };
        let params_buf = self.acquire_uniform(0, bytemuck::bytes_of(&params));
        let bg = self.get_or_create_bg(self.is_pooled_nib16(nib16_buf).then(|| GkrBgKey::MatAndEvalB([buf_ptr(nib16_buf), buf_ptr(t_p0_buf), buf_ptr(t_p1_buf), buf_ptr(p0_out), buf_ptr(p1_out), buf_ptr(eq_c_buf), buf_ptr(eq_b_buf), buf_ptr(out_buf), buf_ptr(&params_buf)])), || self
            .handle
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gkr_mat_and_eval_b_bg"),
                layout: &self.bgl_mat_and_eval_b,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: nib16_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: t_p0_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: t_p1_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: p0_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: p1_out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: eq_c_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: eq_b_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: out_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: params_buf.as_entire_binding() },
                ],
            }));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_mat_and_eval_b_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_mat_and_eval_b);
            pass.set_bind_group(0, bg.as_ref(), &[]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        }
        (params_buf, bg)
    }

    async fn build_bucketed_layers_gpu(
        &self,
        nib16_buf: &wgpu::Buffer,
        y_buf: &wgpu::Buffer,
        r1: usize,
        l2: usize,
        active_y: usize,
        #[allow(unused_variables)] g_mu: &[F],
    ) -> Result<(Vec<Option<Arc<wgpu::Buffer>>>, Vec<Vec<F>>), GkrGpuError> {
        debug_assert!(r1 >= 4);
        let start_k = r1 - 3;
        let mut layers: Vec<Option<Arc<wgpu::Buffer>>> = (0..=start_k).map(|_| None).collect();
        let mut cpu_layers: Vec<Vec<F>> = (0..=start_k).map(|_| Vec::new()).collect();
        if active_y == 0 {
            #[cfg(debug_assertions)]
            debug_assert!(g_mu.iter().all(|&v| v == F::one()));
            return Ok((layers, cpu_layers));
        }

        let dev = self.handle.device();
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gkr_build_layers_enc"),
        });
        let mut keep_alive_params = Vec::with_capacity(start_k);
        let mut keep_alive_bgs = Vec::with_capacity(start_k);
        let mut pass_dispatches: Vec<(u32, u32)> = Vec::with_capacity(start_k);
        let mut layer_needed_rows = vec![0usize; start_k + 1];

        let needed_rows_for = |m: usize, active_rows: usize| -> usize {
            if active_rows == 0 {
                return 0;
            }
            if m == 0 {
                return 1;
            }
            if m == 1 {
                return 2;
            }
            let total_rows = 1usize << m;
            let active_k = active_rows.div_ceil(2);
            let active_even_k = ((active_k + 1) & !1).min(total_rows / 2);
            2 * active_even_k
        };

        // Entry 1: build layers[start_k] directly from (nib16_buf, y_buf).
        let mut uniform_step = 0usize;
        let start_active = active_y.div_ceil(1usize << (r1 - start_k));
        let start_needed = needed_rows_for(start_k, start_active);
        layer_needed_rows[start_k] = start_needed;
        let start_bytes = (start_needed.saturating_mul(l2).max(1) as u64) * 16;
        self.check_buffer_size(start_bytes)?;
        let start_buf = self.acquire_layer_buf(start_k, start_bytes);
        {
            let (grid_x, grid_y) = dispatch_2d(start_needed);
            let params = BuildLayerParams {
                l2: l2 as u32,
                active_rows: start_active as u32,
                needed_rows: start_needed as u32,
                grid_x,
            };
            let params_buf = self.acquire_uniform(16 + uniform_step, bytemuck::bytes_of(&params));
            uniform_step += 1;
            let bg = self.get_or_create_bg(
                self.is_pooled_nib16(nib16_buf).then(|| {
                    GkrBgKey::BuildLayerStart([
                        buf_ptr(nib16_buf),
                        buf_ptr(y_buf),
                        buf_ptr(&start_buf),
                        buf_ptr(&params_buf),
                    ])
                }),
                || {
                    dev.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gkr_build_start_bg"),
                        layout: &self.bgl_build_layer_start,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: nib16_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: y_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: start_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: params_buf.as_entire_binding(),
                            },
                        ],
                    })
                },
            );
            keep_alive_params.push(params_buf);
            keep_alive_bgs.push(bg);
            pass_dispatches.push((grid_x, grid_y));
        }
        layers[start_k] = Some(start_buf);

        // Entry 2: pairwise row multiplication reducing layers[m + 1] -> layers[m] down to m = 1.
        for m in (1..start_k).rev() {
            let active_rows = active_y.div_ceil(1usize << (r1 - m));
            let needed_rows = needed_rows_for(m, active_rows);
            layer_needed_rows[m] = needed_rows;
            let bytes = (needed_rows.saturating_mul(l2).max(1) as u64) * 16;
            self.check_buffer_size(bytes)?;
            let dst_buf = self.acquire_layer_buf(m, bytes);
            let prev_buf = layers[m + 1].as_ref().expect("previous GPU layer");
            let total = needed_rows * l2;
            let total_wg = total.div_ceil(B_ROUND_WG_SIZE);
            let (grid_x, grid_y) = dispatch_2d(total_wg);
            let params = BuildLayerParams {
                l2: l2 as u32,
                active_rows: active_rows as u32,
                needed_rows: needed_rows as u32,
                grid_x,
            };
            let params_buf = self.acquire_uniform(16 + uniform_step, bytemuck::bytes_of(&params));
            uniform_step += 1;
            let bg = self.get_or_create_bg(
                Some(GkrBgKey::ReduceLayer([
                    buf_ptr(prev_buf),
                    buf_ptr(&dst_buf),
                    buf_ptr(&params_buf),
                ])),
                || {
                    dev.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gkr_reduce_layer_bg"),
                        layout: &self.bgl_reduce_layer,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: prev_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: dst_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: params_buf.as_entire_binding(),
                            },
                        ],
                    })
                },
            );
            keep_alive_params.push(params_buf);
            keep_alive_bgs.push(bg);
            pass_dispatches.push((grid_x, grid_y));
            layers[m] = Some(dst_buf);
        }

        // Encode build_layer_start and all reduce_layer dispatches in a single ComputePass.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_build_layers_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_build_layer_start);
            pass.set_bind_group(0, keep_alive_bgs[0].as_ref(), &[]);
            pass.dispatch_workgroups(pass_dispatches[0].0, pass_dispatches[0].1, 1);
            if keep_alive_bgs.len() > 1 {
                pass.set_pipeline(&self.pipe_reduce_layer);
                for (bg, &(grid_x, grid_y)) in keep_alive_bgs[1..]
                    .iter()
                    .zip(pass_dispatches[1..].iter())
                {
                    pass.set_bind_group(0, bg.as_ref(), &[]);
                    pass.dispatch_workgroups(grid_x, grid_y, 1);
                }
            }
        }

        // Batch-copy layer 1 (always consumed on CPU at k = 0) and every CPU-fallback layer
        // (`cur_rows * l2 < b_round_gpu_cutoff`) into a single staging buffer on the same
        // CommandEncoder, collapsing up to `start_k` separate submit + map_async stalls into 1.
        let max_buf = self.handle.limits().max_buffer_size();
        let mut readback_plan: Vec<(usize, usize, u64, u64)> = Vec::with_capacity(start_k);
        let mut total_readback_bytes: u64 = 0;
        for m in 1..=start_k {
            let want_cpu =
                m == 1 || (1usize << (m - 1)).saturating_mul(l2) < self.b_round_gpu_cutoff;
            if want_cpu {
                let elem_count = layer_needed_rows[m].saturating_mul(l2);
                let byte_len = (elem_count as u64).saturating_mul(16);
                if elem_count > 0 && total_readback_bytes.saturating_add(byte_len) <= max_buf {
                    readback_plan.push((m, elem_count, total_readback_bytes, byte_len));
                    total_readback_bytes += byte_len;
                }
            }
        }

        if !readback_plan.is_empty() {
            let staging = self.acquire_pair_readback_staging(total_readback_bytes)?;
            for &(m, _elem_count, byte_offset, byte_len) in &readback_plan {
                let buf = layers[m].as_ref().expect("GPU layer for batched readback");
                encoder.copy_buffer_to_buffer(buf, 0, &staging, byte_offset, byte_len);
            }
            self.handle.queue().submit(std::iter::once(encoder.finish()));

            let slice = staging.slice(0..total_readback_bytes);
            let (tx, rx) = futures::channel::oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            #[cfg(not(target_arch = "wasm32"))]
            self.handle.device().poll(wgpu::Maintain::Wait);
            #[cfg(target_arch = "wasm32")]
            let _ = self.handle.device();
            rx.await
                .map_err(|_| GkrGpuError::ReadbackFailed("batched layers oneshot dropped"))?
                .map_err(|_| GkrGpuError::ReadbackFailed("batched layers map_async failed"))?;

            let data = slice.get_mapped_range();
            for &(m, elem_count, byte_offset, byte_len) in &readback_plan {
                let start = byte_offset as usize;
                let end = (byte_offset + byte_len) as usize;
                cpu_layers[m] = decode_gf128_bytes(&data[start..end], elem_count);
            }
            drop(data);
            staging.unmap();

            #[cfg(debug_assertions)]
            if cpu_layers[1].len() == 2 * l2 {
                for c in 0..l2 {
                    debug_assert_eq!(cpu_layers[1][c].mul(&cpu_layers[1][l2 + c]), g_mu[c]);
                }
            }
        } else {
            self.handle.queue().submit(std::iter::once(encoder.finish()));
        }

        drop(keep_alive_bgs);
        drop(keep_alive_params);

        Ok((layers, cpu_layers))
    }

    async fn read_gf128_from_gpu_async(
        &self,
        mut encoder: wgpu::CommandEncoder,
        buf: &wgpu::Buffer,
        len: usize,
    ) -> Result<Vec<F>, GkrGpuError> {
        let bytes = (len.max(1) as u64) * 16;
        let staging = self.acquire_pair_readback_staging(bytes)?;
        if len > 0 {
            encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        }
        self.handle.queue().submit(std::iter::once(encoder.finish()));
        if len == 0 {
            return Ok(Vec::new());
        }

        let slice = staging.slice(0..bytes);
        let (tx, rx) = futures::channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.handle.device().poll(wgpu::Maintain::Wait);
        #[cfg(target_arch = "wasm32")]
        let _ = self.handle.device();
        rx.await
            .map_err(|_| GkrGpuError::ReadbackFailed("single oneshot dropped"))?
            .map_err(|_| GkrGpuError::ReadbackFailed("single map_async failed"))?;

        let data = slice.get_mapped_range();
        let out = decode_gf128_bytes(&data, len);
        drop(data);
        staging.unmap();
        Ok(out)
    }

    async fn read_gf128_pair_from_gpu_async(
        &self,
        mut encoder: wgpu::CommandEncoder,
        p0_buf: &wgpu::Buffer,
        p1_buf: &wgpu::Buffer,
        len: usize,
    ) -> Result<(Vec<F>, Vec<F>), GkrGpuError> {
        let bytes = (len.max(1) as u64) * 16;
        let st_bytes = bytes * 2;
        let staging = self.acquire_pair_readback_staging(st_bytes)?;
        if len > 0 {
            encoder.copy_buffer_to_buffer(p0_buf, 0, &staging, 0, bytes);
            encoder.copy_buffer_to_buffer(p1_buf, 0, &staging, bytes, bytes);
        }
        self.handle.queue().submit(std::iter::once(encoder.finish()));
        if len == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let slice = staging.slice(0..st_bytes);
        let (tx, rx) = futures::channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.handle.device().poll(wgpu::Maintain::Wait);
        #[cfg(target_arch = "wasm32")]
        let _ = self.handle.device();
        rx.await
            .map_err(|_| GkrGpuError::ReadbackFailed("pair oneshot dropped"))?
            .map_err(|_| GkrGpuError::ReadbackFailed("pair map_async failed"))?;

        let data = slice.get_mapped_range();
        let half = bytes as usize;
        let p0 = decode_gf128_bytes(&data[..half], len);
        let p1 = decode_gf128_bytes(&data[half..half * 2], len);
        drop(data);
        staging.unmap();
        Ok((p0, p1))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_gpu_b_rounds_from_t16(
        &self,
        ping_pong: &mut (
            Arc<wgpu::Buffer>,
            Arc<wgpu::Buffer>,
            Arc<wgpu::Buffer>,
            Arc<wgpu::Buffer>,
        ),
        nib16_buf: &wgpu::Buffer,
        t_p0_buf: &wgpu::Buffer,
        t_p1_buf: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        cur_r_b: &[F],
        start_b: usize,
        k: usize,
        rem_rows: usize,
        init_active: usize,
        l2: usize,
        mode: u32,
        r_mat: F,
        fs: &mut FiatShamir,
        cur_claim: &mut F,
        eq_prefix: &mut F,
        rounds: &mut Vec<[u128; 2]>,
        r_b_new: &mut Vec<F>,
        eq_b_rest: &mut Vec<F>,
        eq_scratch: &mut Vec<F>,
    ) -> Result<(Vec<F>, Vec<F>, usize, usize, usize), GkrGpuError> {
        let dev = self.handle.device();
        let (p0_a, p1_a, p0_b, p1_b) = ping_pong;

        let mut cur_rows = rem_rows;
        let mut active_cur = init_active;
        let mut b_round = start_b;
        let mut pending_mat = true;
        let mut pending_fold: Option<(usize, usize, F)> = None;

        while b_round < k && cur_rows * l2 >= self.b_round_gpu_cutoff && active_cur > 0 {
            let next_rows = cur_rows / 2;
            let active_next = active_cur.div_ceil(2);
            eq_table_into(&cur_r_b[b_round + 1..], eq_b_rest, eq_scratch);
            let tail_t0 = eq_b_rest[active_next..]
                .iter()
                .fold(F::zero(), |a, b| a.add(b));
            let eq_b_buf = self.acquire_eq_b(&eq_b_rest[..active_next])?;
            let out_bytes = (active_next.max(1) as u64) * 32;
            self.check_buffer_size(out_bytes)?;
            let out_buf = self.acquire_out_pairs(out_bytes);
            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gkr_b_round_enc"),
            });
            let keep_alive = if pending_mat {
                let mat_rows = ((active_cur + 1) & !1).min(rem_rows);
                pending_mat = false;
                self.encode_mat_and_eval_b(
                    &mut encoder,
                    nib16_buf,
                    t_p0_buf,
                    t_p1_buf,
                    p0_a,
                    p1_a,
                    eq_c_buf,
                    &eq_b_buf,
                    &out_buf,
                    l2,
                    mat_rows,
                    active_next,
                    mode,
                    r_mat,
                )
            } else if let Some((fold_rows, fold_even, fold_r)) = pending_fold.take() {
                let ka = self.encode_fold_and_eval_b(
                    &mut encoder,
                    p0_a,
                    p1_a,
                    p0_b,
                    p1_b,
                    eq_c_buf,
                    &eq_b_buf,
                    &out_buf,
                    l2,
                    fold_rows,
                    fold_even,
                    active_next,
                    1,
                    fold_r,
                );
                std::mem::swap(p0_a, p0_b);
                std::mem::swap(p1_a, p1_b);
                ka
            } else {
                self.encode_eval_b_round(
                    &mut encoder,
                    p0_a,
                    p1_a,
                    eq_c_buf,
                    &eq_b_buf,
                    &out_buf,
                    l2,
                    active_next,
                    1,
                )
            };
            let (t0_gpu, t_inf_acc) = self
                .reduce_pairs_and_readback(encoder, out_buf, active_next)
                .await?;
            let t0_acc = t0_gpu.add(&tail_t0);
            drop(keep_alive);
            let rj = emit_gruen_round(
                fs,
                cur_r_b[b_round],
                t0_acc,
                t_inf_acc,
                cur_claim,
                eq_prefix,
                rounds,
                r_b_new,
            );
            let next_even = ((active_next + 1) & !1).min(next_rows);
            pending_fold = Some((active_next, next_even, rj));
            cur_rows = next_rows;
            active_cur = active_next;
            b_round += 1;
        }

        // Flush any pending materialize/fold into `(p0_a, p1_a)` and read back once.
        let active_even = ((active_cur + 1) & !1).min(cur_rows);
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gkr_b_readback_enc"),
        });
        let (keep_alive, read_rows) = if pending_mat {
            (
                Some(self.encode_materialize_t16(
                    &mut encoder,
                    nib16_buf,
                    t_p0_buf,
                    t_p1_buf,
                    p0_a,
                    p1_a,
                    l2,
                    active_even,
                    mode,
                    r_mat,
                )),
                active_even,
            )
        } else if let Some((fold_rows, _fold_even, fold_r)) = pending_fold.take() {
            let ka = self.encode_fold_b_rows(
                &mut encoder,
                p0_a,
                p1_a,
                p0_b,
                p1_b,
                l2,
                fold_rows,
                1,
                fold_r,
            );
            std::mem::swap(p0_a, p0_b);
            std::mem::swap(p1_a, p1_b);
            (Some(ka), fold_rows)
        } else {
            (None, active_cur)
        };
        let (mut p0, mut p1) = if read_rows == 0 && keep_alive.is_none() {
            (Vec::new(), Vec::new())
        } else {
            self.read_gf128_pair_from_gpu_async(encoder, p0_a, p1_a, read_rows * l2)
                .await?
        };
        drop(keep_alive);
        if active_even > read_rows {
            p0.resize(active_even * l2, F::one());
            p1.resize(active_even * l2, F::one());
        }
        Ok((p0, p1, b_round, cur_rows, active_cur))
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_gpu_b_rounds_from_interleaved(
        &self,
        next_layer_buf: &wgpu::Buffer,
        eq_c_buf: &wgpu::Buffer,
        cur_r_b: &[F],
        k: usize,
        init_rows: usize,
        init_active: usize,
        l2: usize,
        fs: &mut FiatShamir,
        cur_claim: &mut F,
        eq_prefix: &mut F,
        rounds: &mut Vec<[u128; 2]>,
        r_b_new: &mut Vec<F>,
        eq_b_rest: &mut Vec<F>,
        eq_scratch: &mut Vec<F>,
    ) -> Result<(Vec<F>, Vec<F>, usize, usize, usize), GkrGpuError> {
        let dev = self.handle.device();
        let active_after_1 = init_active.div_ceil(2);
        let even_a = ((active_after_1 + 1) & !1).min(init_rows / 2);
        let even_b = ((active_after_1.div_ceil(2) + 1) & !1).min(init_rows / 4);
        let bytes_a = (even_a.saturating_mul(l2).max(1) as u64) * 16;
        let bytes_b = (even_b.saturating_mul(l2).max(1) as u64) * 16;
        let (mut p0_a, mut p1_a, mut p0_b, mut p1_b) =
            self.acquire_ping_pong(bytes_a.max(bytes_b));

        let mut cur_rows = init_rows;
        let mut active_cur = init_active;
        let mut b_round = 0usize;
        let mut in_interleaved = true;
        let mut pending_fold: Option<(usize, usize, F, bool)> = None;

        while b_round < k && cur_rows * l2 >= self.b_round_gpu_cutoff && active_cur > 0 {
            let next_rows = cur_rows / 2;
            let active_next = active_cur.div_ceil(2);
            eq_table_into(&cur_r_b[b_round + 1..], eq_b_rest, eq_scratch);
            let tail_t0 = eq_b_rest[active_next..]
                .iter()
                .fold(F::zero(), |a, b| a.add(b));
            let eq_b_buf = self.acquire_eq_b(&eq_b_rest[..active_next])?;
            let out_bytes = (active_next.max(1) as u64) * 32;
            self.check_buffer_size(out_bytes)?;
            let out_buf = self.acquire_out_pairs(out_bytes);
            let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gkr_b_il_enc"),
            });
            let keep_alive = if let Some((fold_rows, fold_even, fold_r, from_il)) =
                pending_fold.take()
            {
                if from_il {
                    in_interleaved = false;
                    self.encode_fold_and_eval_b(
                        &mut encoder,
                        next_layer_buf,
                        next_layer_buf,
                        &p0_a,
                        &p1_a,
                        eq_c_buf,
                        &eq_b_buf,
                        &out_buf,
                        l2,
                        fold_rows,
                        fold_even,
                        active_next,
                        2,
                        fold_r,
                    )
                } else {
                    let ka = self.encode_fold_and_eval_b(
                        &mut encoder,
                        &p0_a,
                        &p1_a,
                        &p0_b,
                        &p1_b,
                        eq_c_buf,
                        &eq_b_buf,
                        &out_buf,
                        l2,
                        fold_rows,
                        fold_even,
                        active_next,
                        1,
                        fold_r,
                    );
                    std::mem::swap(&mut p0_a, &mut p0_b);
                    std::mem::swap(&mut p1_a, &mut p1_b);
                    ka
                }
            } else if in_interleaved {
                self.encode_eval_b_round(
                    &mut encoder,
                    next_layer_buf,
                    next_layer_buf,
                    eq_c_buf,
                    &eq_b_buf,
                    &out_buf,
                    l2,
                    active_next,
                    2,
                )
            } else {
                self.encode_eval_b_round(
                    &mut encoder,
                    &p0_a,
                    &p1_a,
                    eq_c_buf,
                    &eq_b_buf,
                    &out_buf,
                    l2,
                    active_next,
                    1,
                )
            };
            let (t0_gpu, t_inf_acc) = self
                .reduce_pairs_and_readback(encoder, out_buf, active_next)
                .await?;
            let t0_acc = t0_gpu.add(&tail_t0);
            drop(keep_alive);
            let rj = emit_gruen_round(
                fs,
                cur_r_b[b_round],
                t0_acc,
                t_inf_acc,
                cur_claim,
                eq_prefix,
                rounds,
                r_b_new,
            );
            let next_even = ((active_next + 1) & !1).min(next_rows);
            pending_fold = Some((active_next, next_even, rj, in_interleaved));
            cur_rows = next_rows;
            active_cur = active_next;
            b_round += 1;
        }

        let active_even = ((active_cur + 1) & !1).min(cur_rows);
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gkr_b_il_readback_enc"),
        });
        let (keep_alive, read_rows) =
            if let Some((fold_rows, _fold_even, fold_r, from_il)) = pending_fold.take() {
                if from_il {
                    (
                        Some(self.encode_fold_b_rows(
                            &mut encoder,
                            next_layer_buf,
                            next_layer_buf,
                            &p0_a,
                            &p1_a,
                            l2,
                            fold_rows,
                            2,
                            fold_r,
                        )),
                        fold_rows,
                    )
                } else {
                    let ka = self.encode_fold_b_rows(
                        &mut encoder,
                        &p0_a,
                        &p1_a,
                        &p0_b,
                        &p1_b,
                        l2,
                        fold_rows,
                        1,
                        fold_r,
                    );
                    std::mem::swap(&mut p0_a, &mut p0_b);
                    std::mem::swap(&mut p1_a, &mut p1_b);
                    (Some(ka), fold_rows)
                }
            } else {
                (None, active_cur)
            };
        let (mut p0, mut p1) = if read_rows == 0 && keep_alive.is_none() {
            (Vec::new(), Vec::new())
        } else {
            self.read_gf128_pair_from_gpu_async(encoder, &p0_a, &p1_a, read_rows * l2)
                .await?
        };
        drop(keep_alive);
        if active_even > read_rows {
            p0.resize(active_even * l2, F::one());
            p1.resize(active_even * l2, F::one());
        }
        Ok((p0, p1, b_round, cur_rows, active_cur))
    }

    /// Reduce `count` GPU-resident `[t0, t_inf]` pairs down to at most
    /// `CPU_REDUCE_PAIR_THRESHOLD` (128 pairs = 4 KiB) on GPU, then copy directly
    /// into a pooled staging buffer and XOR-reduce on CPU. Eliminates redundant
    /// `pipe_reduce` compute passes and barriers for small `active_b_rest`.
    async fn reduce_pairs_and_readback(
        &self,
        mut encoder: wgpu::CommandEncoder,
        mut cur_buf: Arc<wgpu::Buffer>,
        mut count: usize,
    ) -> Result<(F, F), GkrGpuError> {
        let mut keep_alive_bufs = Vec::new();
        let mut keep_alive_bgs = Vec::new();
        let mut dispatches = Vec::new();
        let mut step = 0usize;

        while count > CPU_REDUCE_PAIR_THRESHOLD {
            let next_count = count.div_ceil(REDUCE_WG_SIZE);
            let dst_bytes = (next_count as u64) * 32;
            let dst_buf = if step % 2 == 0 {
                self.acquire_out_pairs_alt(dst_bytes)
            } else {
                self.acquire_out_pairs(dst_bytes)
            };
            debug_assert!(!Arc::ptr_eq(&cur_buf, &dst_buf));
            let (grid_x, grid_y) = dispatch_2d(next_count);
            let params = ReducePairsParams {
                count: count as u32,
                grid_x,
                _pad0: 0,
                _pad1: 0,
            };
            let params_buf = self.acquire_uniform(2 + step, bytemuck::bytes_of(&params));
            let bg = self.get_or_create_bg(
                Some(GkrBgKey::Reduce([
                    buf_ptr(&cur_buf),
                    buf_ptr(&dst_buf),
                    buf_ptr(&params_buf),
                ])),
                || {
                    self.handle.device().create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("gkr_reduce_bg"),
                        layout: &self.bgl_reduce,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: cur_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: dst_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: params_buf.as_entire_binding(),
                            },
                        ],
                    })
                },
            );
            keep_alive_bufs.push(cur_buf);
            keep_alive_bufs.push(params_buf);
            keep_alive_bgs.push(bg);
            dispatches.push((grid_x, grid_y));
            cur_buf = dst_buf;
            count = next_count;
            step += 1;
        }

        if !keep_alive_bgs.is_empty() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gkr_reduce_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipe_reduce);
            for (bg, &(grid_x, grid_y)) in keep_alive_bgs.iter().zip(dispatches.iter()) {
                pass.set_bind_group(0, bg.as_ref(), &[]);
                pass.dispatch_workgroups(grid_x, grid_y, 1);
            }
        }

        let copy_bytes = (count as u64) * 32;
        let staging_buf = if count == 1 {
            None
        } else {
            Some(self.acquire_pair_readback_staging(copy_bytes)?)
        };
        let dst_staging: &wgpu::Buffer = staging_buf.as_deref().unwrap_or(&self.pair_staging);
        encoder.copy_buffer_to_buffer(&cur_buf, 0, dst_staging, 0, copy_bytes);
        self.handle.queue().submit(std::iter::once(encoder.finish()));

        let slice = dst_staging.slice(0..copy_bytes);
        let (tx, rx) = futures::channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.handle.device().poll(wgpu::Maintain::Wait);
        #[cfg(target_arch = "wasm32")]
        let _ = self.handle.device();
        rx.await
            .map_err(|_| GkrGpuError::ReadbackFailed("oneshot channel dropped"))?
            .map_err(|_| GkrGpuError::ReadbackFailed("map_async failed"))?;

        let data = slice.get_mapped_range();
        let mut t0_w = [0u32; 4];
        let mut t_inf_w = [0u32; 4];
        for i in 0..count {
            let off = i * 32;
            let words: [u32; 8] = bytemuck::pod_read_unaligned(&data[off..off + 32]);
            t0_w[0] ^= words[0];
            t0_w[1] ^= words[1];
            t0_w[2] ^= words[2];
            t0_w[3] ^= words[3];
            t_inf_w[0] ^= words[4];
            t_inf_w[1] ^= words[5];
            t_inf_w[2] ^= words[6];
            t_inf_w[3] ^= words[7];
        }
        let t0 = u32x4_to_f(t0_w);
        let t_inf = u32x4_to_f(t_inf_w);
        drop(data);
        dst_staging.unmap();
        drop(keep_alive_bgs);
        drop(keep_alive_bufs);
        Ok((t0, t_inf))
    }
}

/// Fill `out` with the equality MLE table `eq(i; r)` (LSB-first), reusing `out` and `scratch`
/// to avoid per-round heap allocations. Matches `crate::gkr::eq_table` bit-for-bit.
#[inline]
fn eq_table_into(r: &[F], out: &mut Vec<F>, scratch: &mut Vec<F>) {
    out.clear();
    out.push(F::one());
    for &rj in r {
        let one_minus_r = F::one().add(&rj);
        let half = out.len();
        scratch.resize(half * 2, F::zero());
        for (i, &v) in out.iter().enumerate() {
            scratch[i] = v.mul(&one_minus_r);
            scratch[half + i] = v.mul(&rj);
        }
        std::mem::swap(out, scratch);
    }
}

#[inline]
fn u32x4_to_f(w: [u32; 4]) -> F {
    let v = (w[0] as u128)
        | ((w[1] as u128) << 32)
        | ((w[2] as u128) << 64)
        | ((w[3] as u128) << 96);
    fe(v)
}

#[inline]
fn decode_gf128_bytes(bytes: &[u8], len: usize) -> Vec<F> {
    if len == 0 {
        return Vec::new();
    }
    #[cfg(target_endian = "little")]
    {
        bytemuck::pod_collect_to_vec(&bytes[..len * 16])
    }
    #[cfg(not(target_endian = "little"))]
    {
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes[..len * 16]);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let o = i * 4;
            out.push(u32x4_to_f([
                words[o],
                words[o + 1],
                words[o + 2],
                words[o + 3],
            ]));
        }
        out
    }
}

#[inline]
fn dispatch_2d(total_wg: usize) -> (u32, u32) {
    let total = total_wg.max(1);
    let gy = total.div_ceil(MAX_WORKGROUPS_PER_DIM);
    let gx = total.div_ceil(gy);
    (gx as u32, gy as u32)
}

fn storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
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

fn build_r0_16_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_BUCKET_R0_16_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_bucket_r0_16"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_bucket_r0_16_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_rw(4),
            uniform_entry(5),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_bucket_r0_16_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_bucket_r0_16_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_bucket_r0_16"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_256_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_BUCKET_256_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_bucket_256"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_bucket_256_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_ro(4),
            storage_rw(5),
            uniform_entry(6),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_bucket_256_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_bucket_256_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_bucket_256"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_eq62_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_BUCKET_EQ62_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_bucket_eq62"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_bucket_eq62_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_ro(4),
            storage_rw(5),
            uniform_entry(6),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_bucket_eq62_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_bucket_eq62_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_bucket_eq62"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_mat_t16_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_MATERIALIZE_T16_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_materialize_t16"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_materialize_t16_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_rw(3),
            storage_rw(4),
            uniform_entry(5),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_materialize_t16_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_materialize_t16_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_materialize_t16"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_eval_b_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_EVAL_B_ROUND_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_eval_b_round"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_eval_b_round_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_rw(4),
            uniform_entry(5),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_eval_b_round_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_eval_b_round_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_eval_b_round"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_fold_b_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_FOLD_B_ROWS_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_fold_b_rows"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_fold_b_rows_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_rw(2),
            storage_rw(3),
            uniform_entry(4),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_fold_b_rows_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_fold_b_rows_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_fold_b_rows"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_fold_and_eval_b_pipeline(
    device: &wgpu::Device,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_FOLD_AND_EVAL_B_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_fold_and_eval_b"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_fold_and_eval_b_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_rw(2),
            storage_rw(3),
            storage_ro(4),
            storage_ro(5),
            storage_rw(6),
            uniform_entry(7),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_fold_and_eval_b_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_fold_and_eval_b_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_fold_and_eval_b"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_mat_and_eval_b_pipeline(
    device: &wgpu::Device,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_MAT_AND_EVAL_B_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_mat_and_eval_b"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_mat_and_eval_b_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_rw(3),
            storage_rw(4),
            storage_ro(5),
            storage_ro(6),
            storage_rw(7),
            uniform_entry(8),
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_mat_and_eval_b_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_mat_and_eval_b_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_mat_and_eval_b"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn build_layers_pipelines(
    device: &wgpu::Device,
) -> (
    wgpu::ComputePipeline,
    wgpu::BindGroupLayout,
    wgpu::ComputePipeline,
    wgpu::BindGroupLayout,
) {
    let source = format!("{BINARY_FIELD_SHADER}\n\n{GKR_BUILD_LAYERS_BODY}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_build_layers"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl_start = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_build_layer_start_bgl"),
        entries: &[
            storage_ro(0),
            storage_ro(1),
            storage_rw(2),
            uniform_entry(3),
        ],
    });
    let layout_start = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_build_layer_start_layout"),
        bind_group_layouts: &[&bgl_start],
        push_constant_ranges: &[],
    });
    let pipe_start = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_build_layer_start_pipe"),
        layout: Some(&layout_start),
        module: &module,
        entry_point: Some("gkr_build_layer_start"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bgl_reduce = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_reduce_layer_bgl"),
        entries: &[storage_ro(1), storage_rw(2), uniform_entry(3)],
    });
    let layout_reduce = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_reduce_layer_layout"),
        bind_group_layouts: &[&bgl_reduce],
        push_constant_ranges: &[],
    });
    let pipe_reduce = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_reduce_layer_pipe"),
        layout: Some(&layout_reduce),
        module: &module,
        entry_point: Some("gkr_reduce_layer"),
        compilation_options: Default::default(),
        cache: None,
    });

    (pipe_start, bgl_start, pipe_reduce, bgl_reduce)
}

fn build_reduce_pipeline(device: &wgpu::Device) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gkr_reduce_pairs"),
        source: wgpu::ShaderSource::Wgsl(GKR_REDUCE_PAIRS_SHADER.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gkr_reduce_pairs_bgl"),
        entries: &[storage_ro(0), storage_rw(1), uniform_entry(2)],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gkr_reduce_pairs_layout"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gkr_reduce_pairs_pipe"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some("gkr_reduce_pairs"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, bgl)
}
