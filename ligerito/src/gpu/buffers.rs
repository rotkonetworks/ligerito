//! GPU buffer management utilities

use wgpu::{Buffer, BufferUsages, Device};

/// Helper for creating and managing GPU buffers
pub struct GpuBufferManager {
    device: Device,
}

impl GpuBufferManager {
    pub fn new(device: Device) -> Self {
        Self { device }
    }

    /// Create a storage buffer for compute shaders
    pub fn create_storage_buffer(&self, size: u64, label: &str) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Create a staging buffer for CPU<->GPU transfers
    pub fn create_staging_buffer(&self, size: u64, label: &str) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Create a uniform buffer for shader parameters
    pub fn create_uniform_buffer(&self, size: u64, label: &str) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}

/// Round `size` up to the next multiple of `align` (must be a non-zero power of two).
#[inline]
pub fn align_up(size: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (size + align - 1) & !(align - 1)
}

/// Reusable growable GPU buffer slot.
///
/// Tracks capacity and grows geometrically so repeated shader invocations reuse
/// the underlying allocation and avoid redundant `BindGroup` recreation.
pub struct ScratchBuffer {
    inner: Option<(Buffer, u64)>,
    usage: BufferUsages,
    label: &'static str,
}

impl ScratchBuffer {
    pub fn new(usage: BufferUsages, label: &'static str) -> Self {
        Self {
            inner: None,
            usage,
            label,
        }
    }

    /// Current allocated capacity in bytes (`0` if unallocated).
    pub fn capacity(&self) -> u64 {
        self.inner.as_ref().map_or(0, |(_, cap)| *cap)
    }

    /// Ensure the buffer can hold at least `min_bytes` (aligned to 4 bytes).
    ///
    /// Returns `(buffer, reallocated)` so callers can invalidate cached
    /// `BindGroup`s only when the underlying `Buffer` handle changes.
    pub fn ensure(&mut self, device: &Device, min_bytes: u64) -> (&Buffer, bool) {
        let required = align_up(min_bytes.max(16), wgpu::COPY_BUFFER_ALIGNMENT);
        let needs_alloc = match self.inner.as_ref() {
            Some((_, cap)) => *cap < required,
            None => true,
        };

        if needs_alloc {
            let prev_cap = self.capacity();
            let alloc_bytes = required
                .max(prev_cap.saturating_mul(2))
                .checked_next_power_of_two()
                .unwrap_or(required);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: alloc_bytes,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.inner = Some((buffer, alloc_bytes));
        }

        let (buf, _) = self.inner.as_ref().expect("buffer initialized above");
        (buf, needs_alloc)
    }

    /// Borrow the currently allocated buffer, if any.
    pub fn buffer(&self) -> Option<&Buffer> {
        self.inner.as_ref().map(|(buf, _)| buf)
    }
}
