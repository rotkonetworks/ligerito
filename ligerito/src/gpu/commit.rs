//! Resident WebGPU Ligero polynomial commitment and query opening pipeline.
//!
//! Keeps the RS-encoded matrix and complete BLAKE3 Merkle tree resident in GPU
//! memory so neither native Vulkan nor browser WebGPU (`wasm32`) ever copies
//! the full encoded matrix back to host/WASM linear memory.
//!
//! Data flow per commitment:
//! 1. Upload raw polynomial (`m × n` field elements) once.
//! 2. Scale rows `0..m` by `rs.pis` in-place (row-major, coalesced).
//! 3. Execute `log2(block_len)` additive FFT passes over columns in-place.
//! 4. Fused SHA-256 `hash_row` -> BLAKE3 `hash_leaf` into Merkle layer 0.
//! 5. Reduce `depth` BLAKE3 internal layers into the resident Merkle buffer.
//! 6. Read back ONLY the 32-byte Merkle root.
//!
//! At query time (`open_queries` / `open_queries_async`):
//! - Copy only the `Q` requested rows + gather only the deduplicated Merkle
//!   sibling hashes on GPU into one combined staging buffer, reading back
//!   `O(Q * n + Q * depth)` bytes in a single `map_async` round-trip.

use core::any::TypeId;
use core::marker::PhantomData;
use core::num::NonZeroU64;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use binary_fields::{BinaryElem128, BinaryElem32, BinaryFieldElement};
use bytemuck::{Pod, Zeroable};
use merkle_tree::{BatchedMerkleProof, Hash, MerkleRoot};
use reed_solomon::ReedSolomon;
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, BufferDescriptor, BufferUsages, ComputePipeline,
    PipelineLayoutDescriptor,
};

use super::device::{GpuDevice, GpuError, HASH_BYTES};
use super::shaders;

const MAX_RECYCLED_RESIDENT_BUFFERS: usize = 4;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct RsParams {
    num_rows: u32,
    num_cols: u32,
    stride: u32,
    twiddle_base: u32,
}
unsafe impl Pod for RsParams {}
unsafe impl Zeroable for RsParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct HashRowParams {
    num_rows: u32,
    num_cols: u32,
    row_words: u32,
    _pad: u32,
}
unsafe impl Pod for HashRowParams {}
unsafe impl Zeroable for HashRowParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct MerkleLevelParams {
    src_node_offset: u32,
    dst_node_offset: u32,
    num_dst_nodes: u32,
    _pad: u32,
}
unsafe impl Pod for MerkleLevelParams {}
unsafe impl Zeroable for MerkleLevelParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct GatherParams {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
unsafe impl Pod for GatherParams {}
unsafe impl Zeroable for GatherParams {}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct GatherRowsParams {
    num_queries: u32,
    row_words: u32,
    _pad0: u32,
    _pad1: u32,
}
unsafe impl Pod for GatherRowsParams {}
unsafe impl Zeroable for GatherRowsParams {}

/// Self-contained WGSL compute shader to gather `Q` queried rows from the
/// resident row-major encoded matrix into a compact contiguous output buffer
/// in a single dispatch (replacing `Q` separate `copy_buffer_to_buffer` calls).
const GATHER_ROWS_SHADER: &str = r#"
struct GatherRowsParams {
    num_queries: u32,
    row_words: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> matrix_words: array<u32>;
@group(0) @binding(1) var<storage, read> row_indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(3) var<uniform> params: GatherRowsParams;

@compute @workgroup_size(256)
fn gather_matrix_rows(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let q_idx = wg_id.y * num_wg.x + wg_id.x;
    if (q_idx >= params.num_queries) {
        return;
    }

    let row_words = params.row_words;
    let src_base = row_indices[q_idx] * row_words;
    let dst_base = q_idx * row_words;
    var col = local_id.x;
    loop {
        if (col >= row_words) {
            break;
        }
        out_words[dst_base + col] = matrix_words[src_base + col];
        col = col + 256u;
    }
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldKind {
    Gf32,
    Gf128,
}

impl FieldKind {
    fn from_type<F: BinaryFieldElement + 'static>() -> Result<Self, GpuError> {
        if TypeId::of::<F>() == TypeId::of::<BinaryElem32>() {
            Ok(Self::Gf32)
        } else if TypeId::of::<F>() == TypeId::of::<BinaryElem128>() {
            Ok(Self::Gf128)
        } else {
            Err(GpuError::UnsupportedField {
                bit_width: F::BIT_WIDTH,
            })
        }
    }

    const fn elem_bytes(self) -> usize {
        match self {
            Self::Gf32 => 4,
            Self::Gf128 => 16,
        }
    }

    const fn words_per_elem(self) -> u32 {
        match self {
            Self::Gf32 => 1,
            Self::Gf128 => 4,
        }
    }
}

/// Flat node offset (in 32-byte hashes) of `layer` in a complete binary Merkle
/// tree buffer of size `2 * num_rows - 1`.
///
/// Layer `0` (leaves, `num_rows` nodes) starts at `0`; layer `depth` (root, 1
/// node) sits at `2 * num_rows - 2`.
pub(crate) fn merkle_layer_offset(num_rows: usize, layer: usize) -> usize {
    debug_assert!(num_rows.is_power_of_two());
    if layer == 0 {
        0
    } else {
        (num_rows << 1) - (num_rows >> (layer - 1))
    }
}

/// Validate strictly ascending, in-bounds 0-based `queries` and return the flat
/// Merkle buffer node indices of every deduplicated sibling hash in the exact
/// order expected by [`ligerito_merkle::verify_batch`].
pub(crate) fn collect_batch_sibling_flat_indices(
    num_rows: usize,
    queries: &[usize],
) -> Result<Vec<u32>, GpuError> {
    if !num_rows.is_power_of_two() || num_rows == 0 {
        return Err(GpuError::InvalidDimensions {
            reason: "num_rows must be a non-zero power of two",
        });
    }
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    for (pos, &q) in queries.iter().enumerate() {
        if q >= num_rows {
            return Err(GpuError::InvalidQuery {
                index: q,
                num_rows,
                reason: "query index out of bounds",
            });
        }
        if pos > 0 && queries[pos - 1] >= q {
            return Err(GpuError::InvalidQuery {
                index: q,
                num_rows,
                reason: "queries must be strictly ascending and distinct",
            });
        }
    }

    let depth = num_rows.trailing_zeros() as usize;
    if depth == 0 {
        return Ok(Vec::new());
    }

    let mut siblings = Vec::with_capacity(queries.len().saturating_mul(depth));
    let mut queries_buf = queries.to_vec();
    let mut queries_cnt = queries_buf.len();

    for layer_idx in 0..depth {
        let base = merkle_layer_offset(num_rows, layer_idx);
        let mut next_cnt = 0;
        let mut i = 0;

        while i < queries_cnt {
            let query = queries_buf[i];
            let sibling = query ^ 1;

            queries_buf[next_cnt] = query >> 1;
            next_cnt += 1;

            if i == queries_cnt - 1 {
                siblings.push((base + sibling) as u32);
                break;
            }

            if !query.is_multiple_of(2) || queries_buf[i + 1] != sibling {
                siblings.push((base + sibling) as u32);
                i += 1;
            } else {
                i += 2;
            }
        }

        queries_cnt = next_cnt;
    }

    Ok(siblings)
}

/// Map a `MAP_READ | COPY_DST` staging buffer once and invoke `decode` directly
/// on the mapped slice without allocating an intermediate `Vec<u8>`.
async fn map_staging_and_decode<T>(
    device: &wgpu::Device,
    staging: &Buffer,
    size: u64,
    decode: impl FnOnce(&[u8]) -> T,
) -> Result<T, GpuError> {
    if size == 0 {
        return Ok(decode(&[]));
    }
    let slice = staging.slice(0..size);
    let (tx, rx) = futures::channel::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });

    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::Maintain::Wait);
    #[cfg(target_arch = "wasm32")]
    let _ = device;

    match rx.await {
        Ok(Ok(())) => {
            let data = slice.get_mapped_range();
            let out = decode(&data);
            drop(data);
            staging.unmap();
            Ok(out)
        }
        _ => Err(GpuError::BufferMapFailed),
    }
}

/// Compiled WebGPU pipelines shared across commitments and openings.
struct CommitPipelines {
    rs_layout: BindGroupLayout,
    pi_scale_gf32: ComputePipeline,
    fft_pass_gf32: ComputePipeline,
    pi_scale_gf128: ComputePipeline,
    fft_pass_gf128: ComputePipeline,

    merkle_layout: BindGroupLayout,
    hash_rows_to_leaves: ComputePipeline,
    merkle_reduce_level: ComputePipeline,

    gather_layout: BindGroupLayout,
    gather_merkle_nodes: ComputePipeline,
    gather_rows: ComputePipeline,
}

impl CommitPipelines {
    fn compile(device: &wgpu::Device) -> Self {
        let rs_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_rs_encode_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(core::mem::size_of::<RsParams>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let rs_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_rs_encode_pl"),
            bind_group_layouts: &[&rs_layout],
            push_constant_ranges: &[],
        });

        let gf32_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_rs_encode_gf32"),
            source: wgpu::ShaderSource::Wgsl(shaders::RS_ENCODE_GF32_SHADER.into()),
        });
        let pi_scale_gf32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pi_scale_gf32"),
            layout: Some(&rs_pipeline_layout),
            module: &gf32_module,
            entry_point: Some("pi_scale_gf32"),
            compilation_options: Default::default(),
            cache: None,
        });
        let fft_pass_gf32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fft_pass_gf32"),
            layout: Some(&rs_pipeline_layout),
            module: &gf32_module,
            entry_point: Some("fft_pass_gf32"),
            compilation_options: Default::default(),
            cache: None,
        });

        let gf128_src = shaders::get_rs_encode_gf128_shader_source();
        let gf128_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_rs_encode_gf128"),
            source: wgpu::ShaderSource::Wgsl(gf128_src.into()),
        });
        let pi_scale_gf128 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pi_scale_gf128"),
            layout: Some(&rs_pipeline_layout),
            module: &gf128_module,
            entry_point: Some("pi_scale_gf128"),
            compilation_options: Default::default(),
            cache: None,
        });
        let fft_pass_gf128 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fft_pass_gf128"),
            layout: Some(&rs_pipeline_layout),
            module: &gf128_module,
            entry_point: Some("fft_pass_gf128"),
            compilation_options: Default::default(),
            cache: None,
        });

        let merkle_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_merkle_commit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<HashRowParams>() as u64
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<MerkleLevelParams>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });

        let merkle_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_merkle_commit_pl"),
            bind_group_layouts: &[&merkle_layout],
            push_constant_ranges: &[],
        });

        let merkle_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_merkle_commit"),
            source: wgpu::ShaderSource::Wgsl(shaders::MERKLE_COMMIT_SHADER.into()),
        });
        let hash_rows_to_leaves =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hash_rows_to_leaves"),
                layout: Some(&merkle_pipeline_layout),
                module: &merkle_module,
                entry_point: Some("hash_rows_to_leaves"),
                compilation_options: Default::default(),
                cache: None,
            });
        let merkle_reduce_level =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("merkle_reduce_level"),
                layout: Some(&merkle_pipeline_layout),
                module: &merkle_module,
                entry_point: Some("merkle_reduce_level"),
                compilation_options: Default::default(),
                cache: None,
            });

        let gather_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ligerito_gather_nodes_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            core::mem::size_of::<GatherParams>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let gather_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("ligerito_gather_nodes_pl"),
            bind_group_layouts: &[&gather_layout],
            push_constant_ranges: &[],
        });

        let gather_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_gather_nodes"),
            source: wgpu::ShaderSource::Wgsl(shaders::GATHER_NODES_SHADER.into()),
        });
        let gather_merkle_nodes =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gather_merkle_nodes"),
                layout: Some(&gather_pipeline_layout),
                module: &gather_module,
                entry_point: Some("gather_merkle_nodes"),
                compilation_options: Default::default(),
                cache: None,
            });

        let gather_rows_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ligerito_gather_rows"),
            source: wgpu::ShaderSource::Wgsl(GATHER_ROWS_SHADER.into()),
        });
        let gather_rows = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gather_matrix_rows"),
            layout: Some(&gather_pipeline_layout),
            module: &gather_rows_module,
            entry_point: Some("gather_matrix_rows"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            rs_layout,
            pi_scale_gf32,
            fft_pass_gf32,
            pi_scale_gf128,
            fft_pass_gf128,
            merkle_layout,
            hash_rows_to_leaves,
            merkle_reduce_level,
            gather_layout,
            gather_merkle_nodes,
            gather_rows,
        }
    }
}

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct CommitBgKey {
    kind: u8,
    ids: [u64; 4],
}

/// Growable pool of transient staging, uniform, resident recycled buffers, and
/// bind groups reused across commitments and query openings to avoid per-proof
/// WebGPU buffer/bind-group creation IPC overhead.
///
/// Lock discipline: callers acquire a cloned `Arc<Buffer>` / `Arc<BindGroup>`
/// synchronously and drop the [`Mutex`] guard immediately—never across `.await` points.
#[derive(Default)]
struct CommitScratchPool {
    next_buf_id: u64,
    root_staging: Option<Arc<Buffer>>,
    rows_staging: Option<(Arc<Buffer>, u64, u64)>,
    gather_idx_gpu: Option<(Arc<Buffer>, u64, u64)>,
    gather_out_gpu: Option<(Arc<Buffer>, u64, u64)>,
    gather_rows_idx_gpu: Option<(Arc<Buffer>, u64, u64)>,
    gather_rows_out_gpu: Option<(Arc<Buffer>, u64, u64)>,
    row_indices_scratch: Vec<u32>,
    pis_buf: Option<(Arc<Buffer>, u64, u64)>,
    pis_cached_bytes: Vec<u8>,
    twiddles_buf: Option<(Arc<Buffer>, u64, u64)>,
    twiddles_cached_bytes: Vec<u8>,
    uniforms: Vec<(Arc<Buffer>, u64, u64)>,
    recycled_matrices: Vec<(Arc<Buffer>, u64, u64)>,
    recycled_merkles: Vec<(Arc<Buffer>, u64, u64)>,
    bind_groups: HashMap<CommitBgKey, Arc<BindGroup>>,
    rs_params_scratch: Vec<u8>,
    merkle_params_scratch: Vec<u8>,
}

impl CommitScratchPool {
    #[inline]
    fn alloc_id(&mut self) -> u64 {
        self.next_buf_id += 1;
        self.next_buf_id
    }

    fn storage_buffer_limit(gpu: &GpuDevice) -> u64 {
        (gpu.limits.max_storage_buffer_binding_size() as u64).min(gpu.limits.max_buffer_size())
    }

    fn acquire_root_staging(pool: &Mutex<Self>, device: &wgpu::Device) -> Arc<Buffer> {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = guard.root_staging.as_ref() {
            return Arc::clone(buf);
        }
        let buf = Arc::new(device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_root_staging"),
            size: HASH_BYTES as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        guard.root_staging = Some(Arc::clone(&buf));
        buf
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_slot(
        next_buf_id: &mut u64,
        bind_groups: &mut HashMap<CommitBgKey, Arc<BindGroup>>,
        device: &wgpu::Device,
        limit: u64,
        slot: &mut Option<(Arc<Buffer>, u64, u64)>,
        min_bytes: u64,
        min_floor: u64,
        align_mask: u64,
        usage: BufferUsages,
        label: &'static str,
    ) -> (Arc<Buffer>, u64, bool) {
        let min_bytes = min_bytes.max(min_floor);
        if let Some((buf, cap, id)) = slot.as_ref() {
            if *cap >= min_bytes {
                return (Arc::clone(buf), *id, false);
            }
        }
        let had_prev = slot.is_some();
        let prev_cap = slot.as_ref().map_or(0, |(_, c, _)| *c);
        let mut alloc_bytes = min_bytes
            .max(prev_cap.saturating_mul(2))
            .checked_next_power_of_two()
            .unwrap_or(limit);
        if alloc_bytes > limit {
            alloc_bytes = if limit >= min_bytes {
                (limit & !align_mask).max(min_bytes)
            } else {
                min_bytes
            };
        }
        let buf = Arc::new(device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: alloc_bytes,
            usage,
            mapped_at_creation: false,
        }));
        *next_buf_id += 1;
        let id = *next_buf_id;
        *slot = Some((Arc::clone(&buf), alloc_bytes, id));
        if had_prev {
            bind_groups.clear();
        }
        (buf, id, true)
    }

    fn acquire_matrix_buf(
        pool: &Mutex<Self>,
        device: &wgpu::Device,
        min_bytes: u64,
    ) -> (Arc<Buffer>, u64, u64, bool) {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(best_idx) = guard
            .recycled_matrices
            .iter()
            .enumerate()
            .filter(|(_, (_, cap, _))| *cap >= min_bytes)
            .min_by_key(|(_, (_, cap, _))| *cap)
            .map(|(i, _)| i)
        {
            let (buf, cap, id) = guard.recycled_matrices.swap_remove(best_idx);
            return (buf, cap, id, true);
        }
        let buf = Arc::new(device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_encoded_matrix"),
            size: min_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        let id = guard.alloc_id();
        (buf, min_bytes, id, false)
    }

    fn acquire_merkle_buf(
        pool: &Mutex<Self>,
        device: &wgpu::Device,
        min_bytes: u64,
    ) -> (Arc<Buffer>, u64, u64) {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(best_idx) = guard
            .recycled_merkles
            .iter()
            .enumerate()
            .filter(|(_, (_, cap, _))| *cap >= min_bytes)
            .min_by_key(|(_, (_, cap, _))| *cap)
            .map(|(i, _)| i)
        {
            return guard.recycled_merkles.swap_remove(best_idx);
        }
        let buf = Arc::new(device.create_buffer(&BufferDescriptor {
            label: Some("ligerito_merkle_tree"),
            size: min_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        let id = guard.alloc_id();
        (buf, min_bytes, id)
    }

    fn recycle_resident(
        pool: &Mutex<Self>,
        matrix: (Arc<Buffer>, u64, u64),
        merkle: (Arc<Buffer>, u64, u64),
    ) {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if guard.recycled_matrices.len() < MAX_RECYCLED_RESIDENT_BUFFERS {
            guard.recycled_matrices.push(matrix);
        } else {
            guard.bind_groups.clear();
        }
        if guard.recycled_merkles.len() < MAX_RECYCLED_RESIDENT_BUFFERS {
            guard.recycled_merkles.push(merkle);
        } else {
            guard.bind_groups.clear();
        }
    }

    fn get_or_create_bg(
        pool: &Mutex<Self>,
        key: CommitBgKey,
        create: impl FnOnce() -> BindGroup,
    ) -> Arc<BindGroup> {
        {
            let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bg) = guard.bind_groups.get(&key) {
                return Arc::clone(bg);
            }
        }
        let bg = Arc::new(create());
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        guard.bind_groups.insert(key, Arc::clone(&bg));
        bg
    }

    fn acquire_pis(pool: &Mutex<Self>, gpu: &GpuDevice, bytes: &[u8]) -> (Arc<Buffer>, u64) {
        let limit = Self::storage_buffer_limit(gpu);
        let (buf, id, needs_upload) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            let CommitScratchPool {
                next_buf_id,
                bind_groups,
                pis_buf,
                pis_cached_bytes,
                ..
            } = &mut *guard;
            let (buf, id, reallocated) = Self::acquire_slot(
                next_buf_id,
                bind_groups,
                &gpu.device,
                limit,
                pis_buf,
                bytes.len() as u64,
                16,
                3,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
                "ligerito_rs_pis",
            );
            let dirty = reallocated || pis_cached_bytes.as_slice() != bytes;
            if dirty {
                pis_cached_bytes.clear();
                pis_cached_bytes.extend_from_slice(bytes);
            }
            (buf, id, dirty)
        };
        if needs_upload && !bytes.is_empty() {
            gpu.queue.write_buffer(&buf, 0, bytes);
        }
        (buf, id)
    }

    fn acquire_twiddles(pool: &Mutex<Self>, gpu: &GpuDevice, bytes: &[u8]) -> (Arc<Buffer>, u64) {
        let limit = Self::storage_buffer_limit(gpu);
        let (buf, id, needs_upload) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            let CommitScratchPool {
                next_buf_id,
                bind_groups,
                twiddles_buf,
                twiddles_cached_bytes,
                ..
            } = &mut *guard;
            let (buf, id, reallocated) = Self::acquire_slot(
                next_buf_id,
                bind_groups,
                &gpu.device,
                limit,
                twiddles_buf,
                bytes.len() as u64,
                16,
                3,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
                "ligerito_rs_twiddles",
            );
            let dirty = reallocated || twiddles_cached_bytes.as_slice() != bytes;
            if dirty {
                twiddles_cached_bytes.clear();
                twiddles_cached_bytes.extend_from_slice(bytes);
            }
            (buf, id, dirty)
        };
        if needs_upload && !bytes.is_empty() {
            gpu.queue.write_buffer(&buf, 0, bytes);
        }
        (buf, id)
    }

    fn acquire_rows_staging(pool: &Mutex<Self>, gpu: &GpuDevice, min_bytes: u64) -> Arc<Buffer> {
        let limit = gpu.limits.max_buffer_size();
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let CommitScratchPool {
            next_buf_id,
            bind_groups,
            rows_staging,
            ..
        } = &mut *guard;
        Self::acquire_slot(
            next_buf_id,
            bind_groups,
            &gpu.device,
            limit,
            rows_staging,
            min_bytes,
            64,
            31,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            "ligerito_opened_rows_staging",
        )
        .0
    }

    fn acquire_gather_idx(pool: &Mutex<Self>, gpu: &GpuDevice, bytes: &[u8]) -> (Arc<Buffer>, u64) {
        let limit = Self::storage_buffer_limit(gpu);
        let (buf, id) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            let CommitScratchPool {
                next_buf_id,
                bind_groups,
                gather_idx_gpu,
                ..
            } = &mut *guard;
            let (buf, id, _) = Self::acquire_slot(
                next_buf_id,
                bind_groups,
                &gpu.device,
                limit,
                gather_idx_gpu,
                bytes.len() as u64,
                16,
                3,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
                "ligerito_sibling_indices",
            );
            (buf, id)
        };
        if !bytes.is_empty() {
            gpu.queue.write_buffer(&buf, 0, bytes);
        }
        (buf, id)
    }

    fn acquire_gather_out(
        pool: &Mutex<Self>,
        gpu: &GpuDevice,
        min_bytes: u64,
    ) -> (Arc<Buffer>, u64) {
        let limit = Self::storage_buffer_limit(gpu);
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let CommitScratchPool {
            next_buf_id,
            bind_groups,
            gather_out_gpu,
            ..
        } = &mut *guard;
        let (buf, id, _) = Self::acquire_slot(
            next_buf_id,
            bind_groups,
            &gpu.device,
            limit,
            gather_out_gpu,
            min_bytes,
            32,
            31,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            "ligerito_gathered_siblings",
        );
        (buf, id)
    }

    fn acquire_gather_rows_idx(
        pool: &Mutex<Self>,
        gpu: &GpuDevice,
        queries: &[usize],
    ) -> (Arc<Buffer>, u64) {
        let limit = Self::storage_buffer_limit(gpu);
        let byte_len = (queries.len() * core::mem::size_of::<u32>()) as u64;
        let (buf, id) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            let CommitScratchPool {
                next_buf_id,
                bind_groups,
                gather_rows_idx_gpu,
                row_indices_scratch,
                ..
            } = &mut *guard;
            row_indices_scratch.clear();
            row_indices_scratch.reserve(queries.len());
            for &q in queries {
                row_indices_scratch.push(q as u32);
            }
            let (buf, id, _) = Self::acquire_slot(
                next_buf_id,
                bind_groups,
                &gpu.device,
                limit,
                gather_rows_idx_gpu,
                byte_len,
                16,
                3,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
                "ligerito_gather_row_indices",
            );
            if !row_indices_scratch.is_empty() {
                gpu.queue
                    .write_buffer(&buf, 0, bytemuck::cast_slice(row_indices_scratch));
            }
            (buf, id)
        };
        (buf, id)
    }

    fn acquire_gather_rows_out(
        pool: &Mutex<Self>,
        gpu: &GpuDevice,
        min_bytes: u64,
    ) -> (Arc<Buffer>, u64) {
        let limit = Self::storage_buffer_limit(gpu);
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let CommitScratchPool {
            next_buf_id,
            bind_groups,
            gather_rows_out_gpu,
            ..
        } = &mut *guard;
        let (buf, id, _) = Self::acquire_slot(
            next_buf_id,
            bind_groups,
            &gpu.device,
            limit,
            gather_rows_out_gpu,
            min_bytes,
            16,
            3,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            "ligerito_gathered_rows",
        );
        (buf, id)
    }

    fn acquire_uniform(
        pool: &Mutex<Self>,
        gpu: &GpuDevice,
        slot: usize,
        bytes: &[u8],
    ) -> (Arc<Buffer>, u64) {
        let min_bytes = (bytes.len() as u64).max(16);
        let (buf, id) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            if slot < guard.uniforms.len() && guard.uniforms[slot].1 >= min_bytes {
                (Arc::clone(&guard.uniforms[slot].0), guard.uniforms[slot].2)
            } else {
                let alloc_bytes = min_bytes.next_power_of_two().max(64);
                let new_buf = Arc::new(gpu.device.create_buffer(&BufferDescriptor {
                    label: Some("ligerito_commit_scratch_uniform"),
                    size: alloc_bytes,
                    usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                let new_id = guard.alloc_id();
                if slot < guard.uniforms.len() {
                    guard.uniforms[slot] = (Arc::clone(&new_buf), alloc_bytes, new_id);
                    guard.bind_groups.clear();
                } else {
                    while guard.uniforms.len() < slot {
                        let filler = Arc::new(gpu.device.create_buffer(&BufferDescriptor {
                            label: Some("ligerito_commit_scratch_uniform"),
                            size: 64,
                            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        }));
                        let fid = guard.alloc_id();
                        guard.uniforms.push((filler, 64, fid));
                    }
                    guard
                        .uniforms
                        .push((Arc::clone(&new_buf), alloc_bytes, new_id));
                }
                (new_buf, new_id)
            }
        };
        gpu.queue.write_buffer(&buf, 0, bytes);
        (buf, id)
    }

    fn upload_rs_and_merkle_params(
        pool: &Mutex<Self>,
        gpu: &GpuDevice,
        m: usize,
        n: usize,
        block: usize,
        log_block: usize,
        field: FieldKind,
        uniform_stride: u64,
        merkle_stride: u64,
    ) -> ((Arc<Buffer>, u64), (Arc<Buffer>, u64), (Arc<Buffer>, u64)) {
        let rs_param_slots = 1 + log_block;
        let rs_total = rs_param_slots * uniform_stride as usize;
        let merkle_level_slots = log_block.max(1);
        let merkle_total = merkle_level_slots * merkle_stride as usize;

        let (rs_buf_entry, hash_buf_entry, merkle_buf_entry) = {
            let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
            guard.rs_params_scratch.clear();
            guard.rs_params_scratch.resize(rs_total, 0);

            let pi_params = RsParams {
                num_rows: m as u32,
                num_cols: n as u32,
                stride: 0,
                twiddle_base: 0,
            };
            guard.rs_params_scratch[0..core::mem::size_of::<RsParams>()]
                .copy_from_slice(bytemuck::bytes_of(&pi_params));

            for level in 0..log_block {
                let stride = block >> (level + 1);
                let twiddle_base = (1u32 << level) - 1;
                let p = RsParams {
                    num_rows: block as u32,
                    num_cols: n as u32,
                    stride: stride as u32,
                    twiddle_base,
                };
                let off = (1 + level) * uniform_stride as usize;
                guard.rs_params_scratch[off..off + core::mem::size_of::<RsParams>()]
                    .copy_from_slice(bytemuck::bytes_of(&p));
            }

            guard.merkle_params_scratch.clear();
            guard.merkle_params_scratch.resize(merkle_total, 0);
            for level in 0..log_block {
                let src_node_offset = merkle_layer_offset(block, level) as u32;
                let dst_node_offset = merkle_layer_offset(block, level + 1) as u32;
                let num_dst_nodes = (block >> (level + 1)) as u32;
                let p = MerkleLevelParams {
                    src_node_offset,
                    dst_node_offset,
                    num_dst_nodes,
                    _pad: 0,
                };
                let off = level * merkle_stride as usize;
                guard.merkle_params_scratch[off..off + core::mem::size_of::<MerkleLevelParams>()]
                    .copy_from_slice(bytemuck::bytes_of(&p));
            }

            let hash_params = HashRowParams {
                num_rows: block as u32,
                num_cols: n as u32,
                row_words: (n as u32) * field.words_per_elem(),
                _pad: 0,
            };

            let ensure_u = |g: &mut CommitScratchPool, slot: usize, min_bytes: u64| -> (Arc<Buffer>, u64) {
                let min_bytes = min_bytes.max(16);
                if slot < g.uniforms.len() && g.uniforms[slot].1 >= min_bytes {
                    (Arc::clone(&g.uniforms[slot].0), g.uniforms[slot].2)
                } else {
                    let alloc_bytes = min_bytes.next_power_of_two().max(64);
                    let new_buf = Arc::new(gpu.device.create_buffer(&BufferDescriptor {
                        label: Some("ligerito_commit_scratch_uniform"),
                        size: alloc_bytes,
                        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
                    let new_id = g.alloc_id();
                    if slot < g.uniforms.len() {
                        g.uniforms[slot] = (Arc::clone(&new_buf), alloc_bytes, new_id);
                        g.bind_groups.clear();
                    } else {
                        while g.uniforms.len() < slot {
                            let filler = Arc::new(gpu.device.create_buffer(&BufferDescriptor {
                                label: Some("ligerito_commit_scratch_uniform"),
                                size: 64,
                                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                                mapped_at_creation: false,
                            }));
                            let fid = g.alloc_id();
                            g.uniforms.push((filler, 64, fid));
                        }
                        g.uniforms.push((Arc::clone(&new_buf), alloc_bytes, new_id));
                    }
                    (new_buf, new_id)
                }
            };

            let rs_len = guard.rs_params_scratch.len() as u64;
            let rs_entry = ensure_u(&mut guard, 0, rs_len);
            let hash_entry = ensure_u(&mut guard, 1, core::mem::size_of::<HashRowParams>() as u64);
            let merkle_len = guard.merkle_params_scratch.len() as u64;
            let merkle_entry = ensure_u(&mut guard, 2, merkle_len);

            gpu.queue
                .write_buffer(&rs_entry.0, 0, &guard.rs_params_scratch);
            gpu.queue
                .write_buffer(&hash_entry.0, 0, bytemuck::bytes_of(&hash_params));
            gpu.queue
                .write_buffer(&merkle_entry.0, 0, &guard.merkle_params_scratch);

            (rs_entry, hash_entry, merkle_entry)
        };

        (rs_buf_entry, hash_buf_entry, merkle_buf_entry)
    }
}

/// Resident WebGPU Ligero commitment backend.
///
/// Compiles WGSL compute pipelines once at initialization and executes the full
/// RS encode + SHA-256 row hash + BLAKE3 Merkle commit on GPU in a single
/// command submission.
pub struct WebGpuCommitBackend {
    gpu: Arc<GpuDevice>,
    pipelines: Arc<CommitPipelines>,
    scratch: Arc<Mutex<CommitScratchPool>>,
}

/// GPU-resident Ligero commitment handle.
///
/// Holds the encoded matrix and complete Merkle tree in GPU memory without
/// copying either back to the host. Only the 32-byte root is cached on CPU;
/// [`Self::open_queries_async`] (or [`Self::open_queries`] on native) gathers
/// and reads back only the requested rows and deduplicated sibling hashes.
pub struct GpuCommitment<F: BinaryFieldElement + Pod + 'static> {
    gpu: Arc<GpuDevice>,
    pipelines: Arc<CommitPipelines>,
    scratch: Arc<Mutex<CommitScratchPool>>,
    matrix_buf: Arc<Buffer>,
    matrix_cap: u64,
    matrix_id: u64,
    merkle_buf: Arc<Buffer>,
    merkle_cap: u64,
    merkle_id: u64,
    root: MerkleRoot,
    num_rows: usize,
    num_cols: usize,
    elem_bytes: usize,
    _marker: PhantomData<F>,
}

impl<F: BinaryFieldElement + Pod + 'static> Drop for GpuCommitment<F> {
    fn drop(&mut self) {
        CommitScratchPool::recycle_resident(
            &self.scratch,
            (Arc::clone(&self.matrix_buf), self.matrix_cap, self.matrix_id),
            (Arc::clone(&self.merkle_buf), self.merkle_cap, self.merkle_id),
        );
    }
}

impl WebGpuCommitBackend {
    /// Initialize WebGPU device (probing adapter limits) and compile compute pipelines.
    pub async fn new_async() -> Result<Self, GpuError> {
        let gpu = Arc::new(GpuDevice::new().await?);
        Ok(Self::from_device(gpu))
    }

    /// Build a commit backend around an already-initialized [`GpuDevice`].
    pub fn from_device(gpu: Arc<GpuDevice>) -> Self {
        let pipelines = Arc::new(CommitPipelines::compile(&gpu.device));
        let scratch = Arc::new(Mutex::new(CommitScratchPool::default()));
        Self {
            gpu,
            pipelines,
            scratch,
        }
    }

    /// Synchronous native constructor (blocks on [`Self::new_async`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    /// Access the underlying probed WebGPU device.
    pub fn device(&self) -> &GpuDevice {
        &self.gpu
    }

    /// Commit to `poly` (`m × n` message matrix) fully on GPU and return a
    /// resident [`GpuCommitment`] whose only host readback is the 32-byte root.
    pub async fn commit_async<F>(
        &self,
        poly: &[F],
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
    ) -> Result<GpuCommitment<F>, GpuError>
    where
        F: BinaryFieldElement + Send + Sync + Pod + 'static,
    {
        if poly.len() != m.saturating_mul(n) {
            return Err(GpuError::InvalidDimensions {
                reason: "poly length does not equal m * n",
            });
        }
        self.commit_inner_async(
            Some(bytemuck::cast_slice(poly)),
            None,
            None::<fn(&mut wgpu::CommandEncoder)>,
            m,
            n,
            rs,
        )
        .await
    }

    /// Commit to a polynomial that is **already resident** in a GPU buffer
    /// (`src_buf[0 .. m * n * sizeof(F)]`), performing a GPU-to-GPU copy with
    /// zero host/WASM round-trip.
    pub async fn commit_resident_buffer_async<F>(
        &self,
        src_buf: &Buffer,
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
    ) -> Result<GpuCommitment<F>, GpuError>
    where
        F: BinaryFieldElement + Send + Sync + Pod + 'static,
    {
        self.commit_inner_async(
            None,
            Some(src_buf),
            None::<fn(&mut wgpu::CommandEncoder)>,
            m,
            n,
            rs,
        )
        .await
    }

    /// Commit to a polynomial that will be produced in `src_buf` by
    /// `record_prologue` inside the same `CommandEncoder` and `queue.submit`
    /// batch as the RS encode, Merkle commit, and 32-byte root readback.
    pub(crate) async fn commit_resident_buffer_with_prologue_async<F, P>(
        &self,
        src_buf: &Buffer,
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
        record_prologue: P,
    ) -> Result<GpuCommitment<F>, GpuError>
    where
        F: BinaryFieldElement + Send + Sync + Pod + 'static,
        P: FnOnce(&mut wgpu::CommandEncoder),
    {
        self.commit_inner_async(None, Some(src_buf), Some(record_prologue), m, n, rs)
            .await
    }

    async fn commit_inner_async<F, P>(
        &self,
        host_bytes: Option<&[u8]>,
        gpu_src: Option<&Buffer>,
        record_prologue: Option<P>,
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
    ) -> Result<GpuCommitment<F>, GpuError>
    where
        F: BinaryFieldElement + Send + Sync + Pod + 'static,
        P: FnOnce(&mut wgpu::CommandEncoder),
    {
        let field = FieldKind::from_type::<F>()?;
        let block = rs.block_length();

        if m == 0 || !m.is_power_of_two() || n == 0 || !n.is_power_of_two() {
            return Err(GpuError::InvalidDimensions {
                reason: "m and n must be non-zero powers of two",
            });
        }
        if rs.message_length() != m || block < m || !block.is_power_of_two() {
            return Err(GpuError::InvalidDimensions {
                reason: "reed-solomon message_length/block_length mismatch",
            });
        }

        let elem_bytes = field.elem_bytes();
        let plan = self.gpu.limits.plan_commit_buffers(block, n, elem_bytes)?;
        let log_block = block.trailing_zeros() as usize;
        let msg_bytes = (m as u64) * (n as u64) * (elem_bytes as u64);

        // Acquire (or recycle) resident encoded matrix and complete Merkle tree buffers.
        let (matrix_buf, matrix_cap, matrix_id, matrix_recycled) =
            CommitScratchPool::acquire_matrix_buf(
                &self.scratch,
                &self.gpu.device,
                plan.matrix_bytes,
            );
        if let Some(bytes) = host_bytes {
            self.gpu.queue.write_buffer(&matrix_buf, 0, bytes);
        }

        let (merkle_buf, merkle_cap, merkle_id) = CommitScratchPool::acquire_merkle_buf(
            &self.scratch,
            &self.gpu.device,
            plan.merkle_bytes,
        );

        // Upload `rs.pis[0..m]` and `rs.twiddles` into pooled scratch buffers (skipping
        // redundant GPU writes when unchanged across consecutive commitments).
        let (pis_buf, pis_id) = CommitScratchPool::acquire_pis(
            &self.scratch,
            &self.gpu,
            bytemuck::cast_slice(&rs.pis[..m]),
        );

        let twiddles_entry = if log_block > 0 {
            Some(CommitScratchPool::acquire_twiddles(
                &self.scratch,
                &self.gpu,
                bytemuck::cast_slice(&rs.twiddles),
            ))
        } else {
            None
        };

        // Pack and upload dynamic uniform structs using pooled CPU scratch vectors.
        let uniform_stride = self
            .gpu
            .limits
            .align_uniform_stride(core::mem::size_of::<RsParams>() as u64);
        let merkle_stride = self
            .gpu
            .limits
            .align_uniform_stride(core::mem::size_of::<MerkleLevelParams>() as u64);
        let ((rs_params_buf, rs_params_id), (hash_params_buf, hash_params_id), (merkle_params_buf, merkle_params_id)) =
            CommitScratchPool::upload_rs_and_merkle_params(
                &self.scratch,
                &self.gpu,
                m,
                n,
                block,
                log_block,
                field,
                uniform_stride,
                merkle_stride,
            );

        let rs_param_size = NonZeroU64::new(core::mem::size_of::<RsParams>() as u64);
        let pi_bind_group = CommitScratchPool::get_or_create_bg(
            &self.scratch,
            CommitBgKey {
                kind: 0,
                ids: [matrix_id, pis_id, rs_params_id, 0],
            },
            || {
                self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ligerito_pi_scale_bg"),
                    layout: &self.pipelines.rs_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: matrix_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pis_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &*rs_params_buf,
                                offset: 0,
                                size: rs_param_size,
                            }),
                        },
                    ],
                })
            },
        );

        let fft_bind_group = twiddles_entry.as_ref().map(|(tw, tw_id)| {
            CommitScratchPool::get_or_create_bg(
                &self.scratch,
                CommitBgKey {
                    kind: 1,
                    ids: [matrix_id, *tw_id, rs_params_id, 0],
                },
                || {
                    self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ligerito_fft_bg"),
                        layout: &self.pipelines.rs_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: matrix_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: tw.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &*rs_params_buf,
                                    offset: 0,
                                    size: rs_param_size,
                                }),
                            },
                        ],
                    })
                },
            )
        });

        let hash_param_size = NonZeroU64::new(core::mem::size_of::<HashRowParams>() as u64);
        let merkle_param_size = NonZeroU64::new(core::mem::size_of::<MerkleLevelParams>() as u64);
        let merkle_bind_group = CommitScratchPool::get_or_create_bg(
            &self.scratch,
            CommitBgKey {
                kind: 2,
                ids: [matrix_id, merkle_id, hash_params_id, merkle_params_id],
            },
            || {
                self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ligerito_merkle_bg"),
                    layout: &self.pipelines.merkle_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: matrix_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: merkle_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &*hash_params_buf,
                                offset: 0,
                                size: hash_param_size,
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &*merkle_params_buf,
                                offset: 0,
                                size: merkle_param_size,
                            }),
                        },
                    ],
                })
            },
        );

        // 32-byte pooled staging buffer for the Merkle root ONLY.
        let root_staging =
            CommitScratchPool::acquire_root_staging(&self.scratch, &self.gpu.device);

        let (pi_pipeline, fft_pipeline) = match field {
            FieldKind::Gf32 => (&self.pipelines.pi_scale_gf32, &self.pipelines.fft_pass_gf32),
            FieldKind::Gf128 => (
                &self.pipelines.pi_scale_gf128,
                &self.pipelines.fft_pass_gf128,
            ),
        };

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_resident_commit_encoder"),
            });

        // Record optional fused prologue pass (e.g. partial_eval_lift) before
        // copying `gpu_src` into `matrix_buf`.
        if let Some(prologue) = record_prologue {
            prologue(&mut encoder);
        }

        // Optional GPU-to-GPU copy from resident polynomial buffer.
        if let Some(src) = gpu_src {
            encoder.copy_buffer_to_buffer(src, 0, &matrix_buf, 0, msg_bytes);
        }

        // Recycled matrix buffers must zero parity rows `m..block` on GPU before FFT.
        if matrix_recycled && plan.matrix_bytes > msg_bytes {
            encoder.clear_buffer(&matrix_buf, msg_bytes, None);
        }

        // Pass 1: pi_scale over message rows `0..m`.
        let (pi_wx, pi_wy) = self.gpu.limits.dispatch_2d((m as u64) * (n as u64))?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pi_scale"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pi_pipeline);
            pass.set_bind_group(0, &*pi_bind_group, &[0]);
            pass.dispatch_workgroups(pi_wx, pi_wy, 1);
        }

        // Pass 2: `log_block` additive FFT levels over all `n` columns.
        if let Some(ref fft_bg) = fft_bind_group {
            let (fft_wx, fft_wy) = self
                .gpu
                .limits
                .dispatch_2d(((block >> 1) as u64) * (n as u64))?;
            for level in 0..log_block {
                let dyn_offset = ((1 + level) as u64 * uniform_stride) as u32;
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("fft_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(fft_pipeline);
                pass.set_bind_group(0, &**fft_bg, &[dyn_offset]);
                pass.dispatch_workgroups(fft_wx, fft_wy, 1);
            }
        }

        // Pass 3: fused SHA-256 `hash_row` -> BLAKE3 leaf hash into Merkle layer 0.
        let (leaf_wx, leaf_wy) = self.gpu.limits.dispatch_2d(block as u64)?;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hash_rows_to_leaves"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.hash_rows_to_leaves);
            pass.set_bind_group(0, &*merkle_bind_group, &[0]);
            pass.dispatch_workgroups(leaf_wx, leaf_wy, 1);
        }

        // Pass 4: `log_block` BLAKE3 internal Merkle tree reduction levels.
        for level in 0..log_block {
            let num_dst = (block >> (level + 1)) as u64;
            let (wx, wy) = self.gpu.limits.dispatch_2d(num_dst)?;
            let dyn_offset = (level as u64 * merkle_stride) as u32;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("merkle_reduce_level"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.merkle_reduce_level);
            pass.set_bind_group(0, &*merkle_bind_group, &[dyn_offset]);
            pass.dispatch_workgroups(wx, wy, 1);
        }

        // Copy ONLY the 32-byte Merkle root (last node in `merkle_buf`) to staging.
        let root_byte_offset = (plan.merkle_nodes - 1) as u64 * HASH_BYTES as u64;
        encoder.copy_buffer_to_buffer(
            &merkle_buf,
            root_byte_offset,
            &root_staging,
            0,
            HASH_BYTES as u64,
        );

        self.gpu.queue.submit(Some(encoder.finish()));

        let root_arr: Hash = map_staging_and_decode(
            &self.gpu.device,
            &root_staging,
            HASH_BYTES as u64,
            |bytes| {
                let mut h = [0u8; HASH_BYTES];
                h.copy_from_slice(bytes);
                h
            },
        )
        .await?;

        Ok(GpuCommitment {
            gpu: Arc::clone(&self.gpu),
            pipelines: Arc::clone(&self.pipelines),
            scratch: Arc::clone(&self.scratch),
            matrix_buf,
            matrix_cap,
            matrix_id,
            merkle_buf,
            merkle_cap,
            merkle_id,
            root: MerkleRoot {
                root: Some(root_arr),
            },
            num_rows: block,
            num_cols: n,
            elem_bytes,
            _marker: PhantomData,
        })
    }
}

impl<F: BinaryFieldElement + Pod + 'static> GpuCommitment<F> {
    /// Cached 32-byte Merkle root.
    pub fn root(&self) -> MerkleRoot {
        self.root.clone()
    }

    /// Number of encoded rows (`block_length`).
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of columns (`n`).
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Gather and read back ONLY the requested `queries` rows and their
    /// deduplicated [`BatchedMerkleProof`] siblings from GPU memory in a single
    /// command submission and single `map_async` readback.
    pub async fn open_queries_async(
        &self,
        queries: &[usize],
    ) -> Result<(Vec<Vec<F>>, BatchedMerkleProof), GpuError> {
        let sibling_indices = collect_batch_sibling_flat_indices(self.num_rows, queries)?;
        if queries.is_empty() {
            return Ok((
                Vec::new(),
                BatchedMerkleProof {
                    siblings: Vec::new(),
                },
            ));
        }

        let row_bytes = (self.num_cols as u64) * (self.elem_bytes as u64);
        let total_rows_bytes = (queries.len() as u64) * row_bytes;
        let sib_count = sibling_indices.len();
        let sib_bytes = (sib_count as u64) * (HASH_BYTES as u64);
        let sib_offset = (total_rows_bytes + 31) & !31;
        let total_staging_bytes = if sib_count > 0 {
            sib_offset + sib_bytes
        } else {
            total_rows_bytes
        };

        let combined_staging = CommitScratchPool::acquire_rows_staging(
            &self.scratch,
            &self.gpu,
            total_staging_bytes,
        );

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ligerito_open_queries_encoder"),
            });

        let num_queries = queries.len();
        let row_words = (row_bytes / 4) as u32;
        let (rows_idx_buf, rows_idx_id) =
            CommitScratchPool::acquire_gather_rows_idx(&self.scratch, &self.gpu, queries);
        let (rows_out_gpu, rows_out_id) =
            CommitScratchPool::acquire_gather_rows_out(&self.scratch, &self.gpu, total_rows_bytes);
        let rows_params = GatherRowsParams {
            num_queries: num_queries as u32,
            row_words,
            _pad0: 0,
            _pad1: 0,
        };
        let (rows_params_buf, rows_params_id) = CommitScratchPool::acquire_uniform(
            &self.scratch,
            &self.gpu,
            4,
            bytemuck::bytes_of(&rows_params),
        );
        let gather_param_size = NonZeroU64::new(core::mem::size_of::<GatherRowsParams>() as u64);
        let rows_bg = CommitScratchPool::get_or_create_bg(
            &self.scratch,
            CommitBgKey {
                kind: 4,
                ids: [self.matrix_id, rows_idx_id, rows_out_id, rows_params_id],
            },
            || {
                self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ligerito_gather_rows_bg"),
                    layout: &self.pipelines.gather_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.matrix_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: rows_idx_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: rows_out_gpu.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &*rows_params_buf,
                                offset: 0,
                                size: gather_param_size,
                            }),
                        },
                    ],
                })
            },
        );

        let max_wg_dim = self.gpu.limits.max_compute_workgroups_per_dimension() as u64;
        let q_u64 = num_queries as u64;
        let (rows_wx, rows_wy) = if q_u64 <= max_wg_dim {
            (q_u64 as u32, 1u32)
        } else {
            let x = max_wg_dim;
            let y = q_u64.div_ceil(x);
            if y > max_wg_dim {
                return Err(GpuError::WorkgroupLimitExceeded {
                    requested_workgroups: q_u64,
                    max_per_dim: self.gpu.limits.max_compute_workgroups_per_dimension(),
                });
            }
            (x as u32, y as u32)
        };

        // Gather both the `Q` queried rows and the deduplicated Merkle sibling
        // hashes in one compute pass, then copy each compact block once into
        // `combined_staging` for a single `map_async` readback.
        let sib_gather = if sib_count > 0 {
            let (idx_buf, idx_id) = CommitScratchPool::acquire_gather_idx(
                &self.scratch,
                &self.gpu,
                bytemuck::cast_slice(&sibling_indices),
            );
            let (out_gpu, out_id) =
                CommitScratchPool::acquire_gather_out(&self.scratch, &self.gpu, sib_bytes);
            let params = GatherParams {
                count: sib_count as u32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let (params_buf, params_id) = CommitScratchPool::acquire_uniform(
                &self.scratch,
                &self.gpu,
                3,
                bytemuck::bytes_of(&params),
            );

            let sib_param_size = NonZeroU64::new(core::mem::size_of::<GatherParams>() as u64);
            let bg = CommitScratchPool::get_or_create_bg(
                &self.scratch,
                CommitBgKey {
                    kind: 3,
                    ids: [self.merkle_id, idx_id, out_id, params_id],
                },
                || {
                    self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ligerito_gather_bg"),
                        layout: &self.pipelines.gather_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.merkle_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: idx_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: out_gpu.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &*params_buf,
                                    offset: 0,
                                    size: sib_param_size,
                                }),
                            },
                        ],
                    })
                },
            );

            let (wx, wy) = self.gpu.limits.dispatch_2d(sib_count as u64)?;
            Some((out_gpu, bg, wx, wy))
        } else {
            None
        };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gather_rows_and_merkle_nodes"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.gather_rows);
            pass.set_bind_group(0, &*rows_bg, &[]);
            pass.dispatch_workgroups(rows_wx, rows_wy, 1);

            if let Some((_, ref bg, wx, wy)) = sib_gather {
                pass.set_pipeline(&self.pipelines.gather_merkle_nodes);
                pass.set_bind_group(0, &**bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
        }

        encoder.copy_buffer_to_buffer(&rows_out_gpu, 0, &combined_staging, 0, total_rows_bytes);
        if let Some((out_gpu, _, _, _)) = sib_gather {
            encoder.copy_buffer_to_buffer(&out_gpu, 0, &combined_staging, sib_offset, sib_bytes);
        }

        self.gpu.queue.submit(Some(encoder.finish()));

        let row_bytes_usize = row_bytes as usize;
        let (opened_rows, siblings) = map_staging_and_decode(
            &self.gpu.device,
            &combined_staging,
            total_staging_bytes,
            |data| {
                let mut rows = Vec::with_capacity(num_queries);
                let rows_slice = &data[..total_rows_bytes as usize];
                for chunk in rows_slice.chunks_exact(row_bytes_usize) {
                    rows.push(bytemuck::pod_collect_to_vec::<u8, F>(chunk));
                }

                let sibs = if sib_count > 0 {
                    let sib_slice = &data[sib_offset as usize..(sib_offset + sib_bytes) as usize];
                    let mut out = Vec::with_capacity(sib_count);
                    for c in sib_slice.chunks_exact(HASH_BYTES) {
                        let mut h = [0u8; HASH_BYTES];
                        h.copy_from_slice(c);
                        out.push(h);
                    }
                    out
                } else {
                    Vec::new()
                };

                (rows, sibs)
            },
        )
        .await?;

        Ok((opened_rows, BatchedMerkleProof { siblings }))
    }

    /// Synchronous native wrapper around [`Self::open_queries_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_queries(
        &self,
        queries: &[usize],
    ) -> Result<(Vec<Vec<F>>, BatchedMerkleProof), GpuError> {
        pollster::block_on(self.open_queries_async(queries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use merkle_tree::build_merkle_tree;

    #[test]
    fn merkle_layer_offsets_cover_flat_tree_without_overlap() {
        // 16 leaves -> layers of sizes 16, 8, 4, 2, 1 => offsets 0, 16, 24, 28, 30
        assert_eq!(merkle_layer_offset(16, 0), 0);
        assert_eq!(merkle_layer_offset(16, 1), 16);
        assert_eq!(merkle_layer_offset(16, 2), 24);
        assert_eq!(merkle_layer_offset(16, 3), 28);
        assert_eq!(merkle_layer_offset(16, 4), 30);
    }

    #[test]
    fn collect_batch_siblings_matches_complete_merkle_tree_prove() {
        let leaves: Vec<u64> = (0..64).map(|i| i * 31 + 7).collect();
        let tree = build_merkle_tree(&leaves);

        // Flatten tree layers identically to GPU `merkle_buf`.
        let mut flat: Vec<Hash> = Vec::with_capacity(2 * 64 - 1);
        for layer in &tree.layers {
            flat.extend_from_slice(layer);
        }

        for queries in [
            vec![0],
            vec![63],
            vec![0, 1, 2, 3],
            vec![1, 5, 19, 32, 33, 62],
            vec![0, 7, 8, 15, 16, 41, 42, 63],
        ] {
            let expected = tree.prove(&queries).siblings;
            let flat_indices = collect_batch_sibling_flat_indices(64, &queries).unwrap();
            let gathered: Vec<Hash> = flat_indices.iter().map(|&idx| flat[idx as usize]).collect();
            assert_eq!(gathered, expected, "mismatch for queries={queries:?}");
        }
    }

    #[test]
    fn collect_batch_siblings_rejects_invalid_queries() {
        assert!(matches!(
            collect_batch_sibling_flat_indices(16, &[16]),
            Err(GpuError::InvalidQuery { .. })
        ));
        assert!(matches!(
            collect_batch_sibling_flat_indices(16, &[3, 3]),
            Err(GpuError::InvalidQuery { .. })
        ));
        assert!(matches!(
            collect_batch_sibling_flat_indices(16, &[5, 2]),
            Err(GpuError::InvalidQuery { .. })
        ));
    }
}
