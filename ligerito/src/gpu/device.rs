//! WebGPU device initialization, adapter limit probing, and typed GPU errors.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use thiserror::Error;
use wgpu::{
    Adapter, BindGroupLayout, ComputePipeline, Device, DeviceDescriptor, Features, Instance,
    Limits, Queue, ShaderModule, ShaderModuleDescriptor, ShaderSource,
};

/// Minimum compute workgroup size along X required by Ligerito's WGSL shaders.
pub const MIN_WORKGROUP_SIZE_X: u32 = 256;

/// Minimum storage buffer binding size (bytes) required for resident commit buffers.
pub const MIN_STORAGE_BINDING_BYTES: u32 = 4096;

/// Number of bytes per 256-bit hash digest (SHA-256 / BLAKE3).
pub const HASH_BYTES: usize = 32;

/// Typed error for WebGPU initialization, limit validation, and compute execution.
#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no WebGPU adapter available")]
    NoAdapter,

    #[error("failed to create WebGPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    #[error("adapter compute limits below minimum requirement: {reason}")]
    InsufficientAdapterLimits { reason: &'static str },

    #[error("buffer '{label}' size {requested} bytes exceeds device max_buffer_size ({max} bytes)")]
    BufferTooLarge {
        label: &'static str,
        requested: u64,
        max: u64,
    },

    #[error(
        "storage binding '{label}' size {requested} bytes exceeds device max_storage_buffer_binding_size ({max} bytes)"
    )]
    BindingTooLarge {
        label: &'static str,
        requested: u64,
        max: u64,
    },

    #[error("dispatch requires {requested_workgroups} workgroups, exceeding 2D limit ({max_per_dim}^2)")]
    WorkgroupLimitExceeded {
        requested_workgroups: u64,
        max_per_dim: u32,
    },

    #[error("invalid commitment dimensions: {reason}")]
    InvalidDimensions { reason: &'static str },

    #[error("unsupported binary field bit width: {bit_width} (supported: 32, 128)")]
    UnsupportedField { bit_width: usize },

    #[error("invalid query index {index} for matrix with {num_rows} rows ({reason})")]
    InvalidQuery {
        index: usize,
        num_rows: usize,
        reason: &'static str,
    },

    #[error("failed to map GPU staging buffer for readback")]
    BufferMapFailed,
}

/// Validated GPU buffer sizing plan for a resident Ligero commitment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitBufferPlan {
    pub matrix_bytes: u64,
    pub merkle_nodes: usize,
    pub merkle_bytes: u64,
}

/// Probed and validated WebGPU adapter limits.
///
/// Constructed via [`DeviceLimits::probe`] so every downstream buffer allocation
/// and dispatch is bounds-checked against actual hardware limits rather than
/// WebGPU's conservative 128 MiB / 256 MiB defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLimits {
    max_buffer_size: u64,
    max_storage_buffer_binding_size: u32,
    max_compute_workgroup_size_x: u32,
    max_compute_invocations_per_workgroup: u32,
    max_compute_workgroups_per_dimension: u32,
    min_uniform_buffer_offset_alignment: u32,
}

impl DeviceLimits {
    /// Probe `adapter.limits()` and validate that minimum compute capabilities hold.
    pub fn probe(adapter: &Adapter) -> Result<Self, GpuError> {
        Self::from_wgpu_limits(&adapter.limits())
    }

    /// Parse and validate raw `wgpu::Limits`.
    pub fn from_wgpu_limits(limits: &Limits) -> Result<Self, GpuError> {
        if limits.max_compute_workgroup_size_x < MIN_WORKGROUP_SIZE_X {
            return Err(GpuError::InsufficientAdapterLimits {
                reason: "max_compute_workgroup_size_x < 256",
            });
        }
        if limits.max_compute_invocations_per_workgroup < MIN_WORKGROUP_SIZE_X {
            return Err(GpuError::InsufficientAdapterLimits {
                reason: "max_compute_invocations_per_workgroup < 256",
            });
        }
        if limits.max_storage_buffer_binding_size < MIN_STORAGE_BINDING_BYTES {
            return Err(GpuError::InsufficientAdapterLimits {
                reason: "max_storage_buffer_binding_size < 4096",
            });
        }
        if limits.max_buffer_size < MIN_STORAGE_BINDING_BYTES as u64 {
            return Err(GpuError::InsufficientAdapterLimits {
                reason: "max_buffer_size < 4096",
            });
        }
        if limits.max_compute_workgroups_per_dimension == 0 {
            return Err(GpuError::InsufficientAdapterLimits {
                reason: "max_compute_workgroups_per_dimension == 0",
            });
        }
        if !limits.min_uniform_buffer_offset_alignment.is_power_of_two() {
            return Err(GpuError::InsufficientAdapterLimits {
                reason: "min_uniform_buffer_offset_alignment is not a power of two",
            });
        }

        Ok(Self {
            max_buffer_size: limits.max_buffer_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
            min_uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment,
        })
    }

    /// Build `wgpu::Limits` raising buffer and compute limits to the adapter's probed ceiling.
    pub fn to_wgpu_limits(&self) -> Limits {
        let mut limits = Limits::default();
        limits.max_buffer_size = self.max_buffer_size;
        limits.max_storage_buffer_binding_size = self.max_storage_buffer_binding_size;
        limits.max_compute_workgroup_size_x = self.max_compute_workgroup_size_x;
        limits.max_compute_invocations_per_workgroup = self.max_compute_invocations_per_workgroup;
        limits.max_compute_workgroups_per_dimension = self.max_compute_workgroups_per_dimension;
        limits.min_uniform_buffer_offset_alignment = self.min_uniform_buffer_offset_alignment;
        limits
    }

    pub fn max_buffer_size(&self) -> u64 {
        self.max_buffer_size
    }

    pub fn max_storage_buffer_binding_size(&self) -> u32 {
        self.max_storage_buffer_binding_size
    }

    pub fn max_compute_workgroup_size_x(&self) -> u32 {
        self.max_compute_workgroup_size_x
    }

    pub fn max_compute_invocations_per_workgroup(&self) -> u32 {
        self.max_compute_invocations_per_workgroup
    }

    pub fn max_compute_workgroups_per_dimension(&self) -> u32 {
        self.max_compute_workgroups_per_dimension
    }

    pub fn min_uniform_buffer_offset_alignment(&self) -> u32 {
        self.min_uniform_buffer_offset_alignment
    }

    /// Round `byte_size` up to the device's `min_uniform_buffer_offset_alignment`.
    pub fn align_uniform_stride(&self, byte_size: u64) -> u64 {
        let align = self.min_uniform_buffer_offset_alignment as u64;
        byte_size.div_ceil(align) * align
    }

    /// Verify a storage buffer allocation fits both `max_buffer_size` and
    /// `max_storage_buffer_binding_size`.
    pub fn check_storage_buffer(&self, label: &'static str, bytes: u64) -> Result<(), GpuError> {
        if bytes > self.max_buffer_size {
            return Err(GpuError::BufferTooLarge {
                label,
                requested: bytes,
                max: self.max_buffer_size,
            });
        }
        if bytes > self.max_storage_buffer_binding_size as u64 {
            return Err(GpuError::BindingTooLarge {
                label,
                requested: bytes,
                max: self.max_storage_buffer_binding_size as u64,
            });
        }
        Ok(())
    }

    /// Compute a 2D `(x, y)` workgroup dispatch covering `total_invocations` threads
    /// with workgroup size [`MIN_WORKGROUP_SIZE_X`].
    pub fn dispatch_2d(&self, total_invocations: u64) -> Result<(u32, u32), GpuError> {
        if total_invocations == 0 {
            return Ok((0, 0));
        }
        let total_wg = total_invocations.div_ceil(MIN_WORKGROUP_SIZE_X as u64);
        let max_dim = self.max_compute_workgroups_per_dimension as u64;
        if total_wg <= max_dim {
            return Ok((total_wg as u32, 1));
        }
        let x = max_dim;
        let y = total_wg.div_ceil(x);
        if y > max_dim {
            return Err(GpuError::WorkgroupLimitExceeded {
                requested_workgroups: total_wg,
                max_per_dim: self.max_compute_workgroups_per_dimension,
            });
        }
        Ok((x as u32, y as u32))
    }

    /// Validate all resident buffer allocations required for committing a
    /// `num_rows × num_cols` encoded matrix before allocating any GPU memory.
    pub fn plan_commit_buffers(
        &self,
        num_rows: usize,
        num_cols: usize,
        elem_bytes: usize,
    ) -> Result<CommitBufferPlan, GpuError> {
        if num_rows == 0 || !num_rows.is_power_of_two() {
            return Err(GpuError::InvalidDimensions {
                reason: "num_rows must be a non-zero power of two",
            });
        }
        if num_cols == 0 || !num_cols.is_power_of_two() {
            return Err(GpuError::InvalidDimensions {
                reason: "num_cols must be a non-zero power of two",
            });
        }

        let matrix_elems = (num_rows as u64)
            .checked_mul(num_cols as u64)
            .ok_or(GpuError::InvalidDimensions {
                reason: "matrix element count overflow",
            })?;
        let matrix_bytes =
            matrix_elems
                .checked_mul(elem_bytes as u64)
                .ok_or(GpuError::InvalidDimensions {
                    reason: "matrix byte size overflow",
                })?;

        let merkle_nodes = num_rows
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(GpuError::InvalidDimensions {
                reason: "merkle node count overflow",
            })?;
        let merkle_bytes =
            (merkle_nodes as u64)
                .checked_mul(HASH_BYTES as u64)
                .ok_or(GpuError::InvalidDimensions {
                    reason: "merkle byte size overflow",
                })?;

        self.check_storage_buffer("encoded_matrix", matrix_bytes)?;
        self.check_storage_buffer("merkle_tree", merkle_bytes)?;

        Ok(CommitBufferPlan {
            matrix_bytes,
            merkle_nodes,
            merkle_bytes,
        })
    }
}

#[derive(Default)]
struct PipelineCacheInner {
    shader_modules: HashMap<&'static str, Arc<ShaderModule>>,
    bind_group_layouts: HashMap<&'static str, Arc<BindGroupLayout>>,
    compute_pipelines: HashMap<(&'static str, &'static str), Arc<ComputePipeline>>,
}

/// Reusable cache of compiled WebGPU shader modules, bind group layouts, and compute pipelines.
///
/// Uses `Arc` handles so cached objects avoid extra `Clone` bounds across `wgpu` versions,
/// and releases the mutex before running builder closures to prevent lock contention and
/// re-entrant deadlocks during driver compilation.
#[derive(Default)]
struct PipelineCache {
    inner: Mutex<PipelineCacheInner>,
}

/// GPU device with queue for command submission.
pub struct GpuDevice {
    pub device: Device,
    pub queue: Queue,
    pub adapter: Adapter,
    pub limits: DeviceLimits,
    pub capabilities: GpuCapabilities,
    pipeline_cache: PipelineCache,
}

/// GPU capabilities detected at runtime.
#[derive(Debug, Clone)]
pub struct GpuCapabilities {
    /// Maximum buffer size (bytes).
    pub max_buffer_size: u64,
    /// Maximum storage buffer binding size (bytes).
    pub max_storage_buffer_binding_size: u32,
    /// Maximum compute workgroup size per dimension.
    pub max_compute_workgroup_size_x: u32,
    /// Maximum compute invocations per workgroup.
    pub max_compute_invocations_per_workgroup: u32,
    /// Adapter name.
    pub adapter_name: String,
    /// Backend (Vulkan, Metal, DX12, WebGPU).
    pub backend: String,
}

impl GpuDevice {
    /// Initialize WebGPU device with limits raised to the adapter's probed ceiling.
    pub async fn new() -> Result<Self, GpuError> {
        let instance = Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let limits = DeviceLimits::probe(&adapter)?;

        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("Ligerito GPU Device"),
                    required_features: Features::empty(),
                    required_limits: limits.to_wgpu_limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        let capabilities = GpuCapabilities {
            max_buffer_size: limits.max_buffer_size(),
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size(),
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x(),
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup(),
            adapter_name: info.name.clone(),
            backend: format!("{:?}", info.backend),
        };

        Ok(Self {
            device,
            queue,
            adapter,
            limits,
            capabilities,
            pipeline_cache: PipelineCache::default(),
        })
    }

    /// Retrieve or compile a cached WebGPU [`ShaderModule`] identified by `key`.
    ///
    /// Releases the cache mutex while invoking `build` so driver shader compilation
    /// never blocks other lookups or deadlocks on re-entrant cache calls.
    pub fn get_or_create_shader_module<F>(&self, key: &'static str, build: F) -> Arc<ShaderModule>
    where
        F: FnOnce(&Device) -> ShaderModule,
    {
        {
            let inner = self
                .pipeline_cache
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(module) = inner.shader_modules.get(key) {
                return Arc::clone(module);
            }
        }
        let created = Arc::new(build(&self.device));
        let mut inner = self
            .pipeline_cache
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(inner.shader_modules.entry(key).or_insert(created))
    }

    /// Retrieve or compile a cached WGSL [`ShaderModule`] from source text.
    pub fn cached_wgsl_shader_module(&self, key: &'static str, source: &str) -> Arc<ShaderModule> {
        self.get_or_create_shader_module(key, |device| {
            device.create_shader_module(ShaderModuleDescriptor {
                label: Some(key),
                source: ShaderSource::Wgsl(source.into()),
            })
        })
    }

    /// Retrieve or create a cached WebGPU [`BindGroupLayout`] identified by `key`.
    pub fn get_or_create_bind_group_layout<F>(
        &self,
        key: &'static str,
        build: F,
    ) -> Arc<BindGroupLayout>
    where
        F: FnOnce(&Device) -> BindGroupLayout,
    {
        {
            let inner = self
                .pipeline_cache
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(layout) = inner.bind_group_layouts.get(key) {
                return Arc::clone(layout);
            }
        }
        let created = Arc::new(build(&self.device));
        let mut inner = self
            .pipeline_cache
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(inner.bind_group_layouts.entry(key).or_insert(created))
    }

    /// Retrieve or compile a cached WebGPU [`ComputePipeline`] identified by
    /// `(shader_key, entry_point)`.
    pub fn get_or_create_compute_pipeline<F>(
        &self,
        shader_key: &'static str,
        entry_point: &'static str,
        build: F,
    ) -> Arc<ComputePipeline>
    where
        F: FnOnce(&Device) -> ComputePipeline,
    {
        let key = (shader_key, entry_point);
        {
            let inner = self
                .pipeline_cache
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(pipeline) = inner.compute_pipelines.get(&key) {
                return Arc::clone(pipeline);
            }
        }
        let created = Arc::new(build(&self.device));
        let mut inner = self
            .pipeline_cache
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(inner.compute_pipelines.entry(key).or_insert(created))
    }

    /// Return `(shader_modules, bind_group_layouts, compute_pipelines)` currently cached.
    pub fn pipeline_cache_stats(&self) -> (usize, usize, usize) {
        let inner = self
            .pipeline_cache
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (
            inner.shader_modules.len(),
            inner.bind_group_layouts.len(),
            inner.compute_pipelines.len(),
        )
    }

    /// Drop all cached shader modules, bind group layouts, and compute pipelines.
    pub fn clear_pipeline_cache(&self) {
        let mut inner = self
            .pipeline_cache
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        inner.compute_pipelines.clear();
        inner.bind_group_layouts.clear();
        inner.shader_modules.clear();
    }

    /// Check if device can handle a buffer of given size.
    pub fn can_handle_buffer(&self, size: u64) -> bool {
        size <= self.limits.max_buffer_size()
    }

    /// Get optimal workgroup size for given problem size.
    pub fn optimal_workgroup_size(&self, problem_size: u32) -> u32 {
        let max_size = self.limits.max_compute_workgroup_size_x();
        for size in [256u32, 128, 64, 32, 16, 8, 4, 2, 1] {
            if size <= max_size && problem_size >= size {
                return size;
            }
        }
        1
    }
}

/// Check if WebGPU is available (without creating device).
pub async fn is_available() -> bool {
    let instance = Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });

    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_limits_raises_above_webgpu_defaults() {
        let mut raw = Limits::default();
        raw.max_buffer_size = 2 * 1024 * 1024 * 1024; // 2 GiB
        raw.max_storage_buffer_binding_size = 1024 * 1024 * 1024; // 1 GiB

        let probed = DeviceLimits::from_wgpu_limits(&raw).expect("valid limits");
        assert_eq!(probed.max_buffer_size(), 2 * 1024 * 1024 * 1024);
        assert_eq!(probed.max_storage_buffer_binding_size(), 1024 * 1024 * 1024);

        let requested = probed.to_wgpu_limits();
        assert_eq!(requested.max_buffer_size, raw.max_buffer_size);
        assert_eq!(
            requested.max_storage_buffer_binding_size,
            raw.max_storage_buffer_binding_size
        );
    }

    #[test]
    fn device_limits_rejects_insufficient_workgroup_size() {
        let mut raw = Limits::default();
        raw.max_compute_workgroup_size_x = 128;
        let err = DeviceLimits::from_wgpu_limits(&raw).unwrap_err();
        assert!(matches!(err, GpuError::InsufficientAdapterLimits { .. }));
    }

    #[test]
    fn commit_buffer_plan_rejects_oversized_bindings() {
        let mut raw = Limits::default();
        raw.max_buffer_size = 256 * 1024 * 1024;
        raw.max_storage_buffer_binding_size = 128 * 1024 * 1024;
        let limits = DeviceLimits::from_wgpu_limits(&raw).unwrap();

        // 2^20 rows * 64 cols * 4 bytes = 256 MiB > 128 MiB binding limit
        let err = limits.plan_commit_buffers(1 << 20, 64, 4).unwrap_err();
        assert!(matches!(
            err,
            GpuError::BindingTooLarge {
                label: "encoded_matrix",
                ..
            }
        ));

        // 2^16 rows * 64 cols * 4 bytes = 16 MiB fits comfortably
        let plan = limits.plan_commit_buffers(1 << 16, 64, 4).unwrap();
        assert_eq!(plan.matrix_bytes, 16 * 1024 * 1024);
        assert_eq!(plan.merkle_nodes, (1 << 17) - 1);
        assert_eq!(plan.merkle_bytes, ((1 << 17) - 1) as u64 * 32);
    }

    #[test]
    fn dispatch_2d_splits_large_workloads() {
        let raw = Limits::default();
        let limits = DeviceLimits::from_wgpu_limits(&raw).unwrap();

        assert_eq!(limits.dispatch_2d(0).unwrap(), (0, 0));
        assert_eq!(limits.dispatch_2d(1024).unwrap(), (4, 1));

        // 131072 workgroups > 65535 -> splits cleanly into 2D (65535, 3)
        let (x, y) = limits.dispatch_2d(131_072u64 * 256).unwrap();
        assert_eq!(x, 65535);
        assert_eq!(y, 3);
        assert!((x as u64) * (y as u64) >= 131_072);
    }

    #[test]
    fn device_initialization_gracefully_handles_headless() {
        match pollster::block_on(GpuDevice::new()) {
            Ok(dev) => {
                assert!(dev.limits.max_buffer_size() >= MIN_STORAGE_BINDING_BYTES as u64);
                assert_eq!(dev.optimal_workgroup_size(1024), 256);
            }
            Err(GpuError::NoAdapter) => {
                // Expected in headless CI without a GPU adapter.
            }
            Err(e) => panic!("unexpected GPU init error: {e}"),
        }
    }
}
