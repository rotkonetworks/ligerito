//! GPU-accelerated additive FFT over binary extension fields

use super::device::GpuDevice;
use super::shaders;
use binary_fields::BinaryFieldElement;
use bytemuck::{Pod, Zeroable};
use std::num::NonZeroU64;
use wgpu::{BindGroup, BindGroupLayout, Buffer, BufferUsages, ComputePipeline};

/// FFT parameters passed to GPU shader
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct FFTParams {
    size: u32,
    stride: u32,
    log_stride: u32,
    _padding: u32,
}

unsafe impl Pod for FFTParams {}
unsafe impl Zeroable for FFTParams {}

/// GPU-accelerated FFT computation
pub struct GpuFft {
    device: GpuDevice,
    pipeline: Option<ComputePipeline>,
    bind_group_layout: Option<BindGroupLayout>,
    /// Reusable GPU storage buffer for FFT data (4 x u32 per element).
    data_buffer: Option<(Buffer, u64)>,
    /// Reusable GPU staging buffer for readback (MAP_READ | COPY_DST).
    staging_buffer: Option<(Buffer, u64)>,
    /// Reusable dynamic-offset uniform buffer holding per-pass `FFTParams` slots.
    params_buffer: Option<(Buffer, u64)>,
    /// Cached bind group referencing `(data_buffer, params_buffer)`.
    /// Invalidated whenever either buffer is reallocated.
    bind_group: Option<BindGroup>,
    /// Reusable CPU scratch buffer for packing field elements to 4 x u32.
    u32_scratch: Vec<u32>,
    /// Reusable CPU scratch buffer for packing aligned `FFTParams` slots.
    params_scratch: Vec<u8>,
    /// `(n, uniform_stride)` last uploaded to `params_buffer`, cleared on realloc.
    params_uploaded_key: Option<(usize, u64)>,
}

impl GpuFft {
    pub fn new(device: GpuDevice) -> Self {
        Self {
            device,
            pipeline: None,
            bind_group_layout: None,
            data_buffer: None,
            staging_buffer: None,
            params_buffer: None,
            bind_group: None,
            u32_scratch: Vec::new(),
            params_scratch: Vec::new(),
            params_uploaded_key: None,
        }
    }

    /// Initialize the FFT compute pipeline
    async fn init_pipeline(&mut self) -> Result<(), String> {
        if self.pipeline.is_some() {
            return Ok(());
        }

        // Load and compile shader
        let shader_source = shaders::get_fft_shader_source();
        let shader_module = self
            .device
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("FFT Butterfly Shader"),
                source: wgpu::ShaderSource::Wgsl(shader_source.into()),
            });

        // Create bind group layout with dynamic uniform offset so all log(n)
        // butterfly passes can share a single CommandEncoder without overwriting
        // earlier passes' uniform parameters.
        let bind_group_layout =
            self.device
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("FFT Bind Group Layout"),
                    entries: &[
                        // Storage buffer (read-write data)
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
                        // Uniform buffer (per-pass params via dynamic offset)
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: true,
                                min_binding_size: NonZeroU64::new(
                                    core::mem::size_of::<FFTParams>() as u64,
                                ),
                            },
                            count: None,
                        },
                    ],
                });

        // Create pipeline layout
        let pipeline_layout =
            self.device
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("FFT Pipeline Layout"),
                    bind_group_layouts: &[&bind_group_layout],
                    push_constant_ranges: &[],
                });

        // Create compute pipeline
        let pipeline =
            self.device
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("FFT Butterfly Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &shader_module,
                    entry_point: Some("fft_butterfly"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });

        self.bind_group_layout = Some(bind_group_layout);
        self.pipeline = Some(pipeline);

        Ok(())
    }

    /// Perform in-place FFT on GPU
    pub async fn fft_inplace<F: BinaryFieldElement>(&mut self, data: &mut [F]) -> Result<(), String>
    where
        F: bytemuck::Pod,
    {
        let n = data.len();
        if !n.is_power_of_two() {
            return Err("FFT size must be power of 2".to_string());
        }
        if n == 1 {
            return Ok(());
        }

        // Initialize pipeline if needed
        self.init_pipeline().await?;

        let log_n = n.trailing_zeros();
        let data_bytes = (n as u64)
            .checked_mul(16)
            .ok_or_else(|| "FFT buffer size overflow".to_string())?;
        let elem_size = core::mem::size_of::<F>();
        let direct_16b_le = elem_size == 16 && cfg!(target_endian = "little");

        // Pack field elements only when not directly 16-byte little-endian.
        if !direct_16b_le {
            self.pack_elements_to_u32(data);
        }

        // Compute device-aligned uniform stride for all log(n) pass parameters.
        let param_size = core::mem::size_of::<FFTParams>() as u64;
        let uniform_stride = self.device.limits.align_uniform_stride(param_size);
        let params_bytes = (log_n as u64)
            .checked_mul(uniform_stride)
            .ok_or_else(|| "FFT params buffer size overflow".to_string())?;
        let params_total = params_bytes as usize;
        let params_key = (n, uniform_stride);

        // Ensure reusable GPU buffers are large enough, invalidating the cached
        // bind group whenever either bound buffer is reallocated.
        let mut need_rebind = self.bind_group.is_none();

        if self
            .data_buffer
            .as_ref()
            .map_or(true, |(_, cap)| *cap < data_bytes)
        {
            let buf = self.device.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("FFT Data Buffer"),
                size: data_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.data_buffer = Some((buf, data_bytes));
            need_rebind = true;
        }

        if self
            .params_buffer
            .as_ref()
            .map_or(true, |(_, cap)| *cap < params_bytes)
        {
            let buf = self.device.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("FFT Params Buffer"),
                size: params_bytes,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.params_buffer = Some((buf, params_bytes));
            self.params_uploaded_key = None;
            need_rebind = true;
        }

        if self
            .staging_buffer
            .as_ref()
            .map_or(true, |(_, cap)| *cap < data_bytes)
        {
            let buf = self.device.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("FFT Staging Buffer"),
                size: data_bytes,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.staging_buffer = Some((buf, data_bytes));
        }

        let need_params_upload = self.params_uploaded_key != Some(params_key);
        if need_params_upload {
            if self.params_scratch.len() != params_total {
                self.params_scratch.resize(params_total, 0u8);
            }
            for pass in 0..log_n {
                let params = FFTParams {
                    size: n as u32,
                    stride: 1u32 << pass,
                    log_stride: pass,
                    _padding: 0,
                };
                let off = (pass as usize) * (uniform_stride as usize);
                self.params_scratch[off..off + core::mem::size_of::<FFTParams>()]
                    .copy_from_slice(bytemuck::bytes_of(&params));
            }
        }

        if need_rebind {
            let layout = self
                .bind_group_layout
                .as_ref()
                .ok_or("Bind group layout not initialized")?;
            let (data_buf, _) = self.data_buffer.as_ref().ok_or("Data buffer missing")?;
            let (params_buf, _) = self.params_buffer.as_ref().ok_or("Params buffer missing")?;
            let bg = self
                .device
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("FFT Bind Group"),
                    layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: data_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: params_buf,
                                offset: 0,
                                size: NonZeroU64::new(param_size),
                            }),
                        },
                    ],
                });
            self.bind_group = Some(bg);
        }

        // Borrow cached GPU resources immutably for encoding and readback.
        let pipeline = self.pipeline.as_ref().ok_or("Pipeline not initialized")?;
        let bind_group = self.bind_group.as_ref().ok_or("Bind group not initialized")?;
        let (data_buffer, _) = self.data_buffer.as_ref().ok_or("Data buffer missing")?;
        let (params_buffer, _) = self.params_buffer.as_ref().ok_or("Params buffer missing")?;
        let (staging_buffer, _) = self
            .staging_buffer
            .as_ref()
            .ok_or("Staging buffer missing")?;

        // Upload data (zero-copy for 16-byte LE elements) and pass uniforms if stale.
        if direct_16b_le {
            self.device
                .queue
                .write_buffer(data_buffer, 0, bytemuck::cast_slice(data));
        } else {
            self.device
                .queue
                .write_buffer(data_buffer, 0, bytemuck::cast_slice(&self.u32_scratch));
        }
        if need_params_upload {
            self.device
                .queue
                .write_buffer(params_buffer, 0, &self.params_scratch);
            self.params_uploaded_key = Some(params_key);
        }

        let half_n = (n / 2) as u32;
        let workgroup_size = self.device.optimal_workgroup_size(half_n);
        let num_workgroups = half_n.div_ceil(workgroup_size);

        // Batch all log(n) butterfly passes and the readback copy into a single
        // CommandEncoder and single queue.submit. WebGPU inserts implicit storage
        // buffer barriers between consecutive compute passes.
        let mut encoder =
            self.device
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("FFT Command Encoder"),
                });

        for pass in 0..log_n {
            let offset = ((pass as u64) * uniform_stride) as u32;
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FFT Butterfly Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(pipeline);
            compute_pass.set_bind_group(0, bind_group, &[offset]);
            compute_pass.dispatch_workgroups(num_workgroups, 1, 1);
        }

        encoder.copy_buffer_to_buffer(data_buffer, 0, staging_buffer, 0, data_bytes);
        self.device.queue.submit(Some(encoder.finish()));

        // Map only the active slice and decode directly without temporary Vec allocations.
        let buffer_slice = staging_buffer.slice(0..data_bytes);
        let (sender, receiver) = futures::channel::oneshot::channel();

        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });

        #[cfg(not(target_arch = "wasm32"))]
        self.device.device.poll(wgpu::Maintain::Wait);
        #[cfg(target_arch = "wasm32")]
        let _ = &self.device.device;

        receiver
            .await
            .map_err(|_| "Failed to map buffer")?
            .map_err(|e| format!("Buffer mapping error: {:?}", e))?;

        {
            let mapped = buffer_slice.get_mapped_range();
            if direct_16b_le {
                bytemuck::cast_slice_mut::<F, u8>(data).copy_from_slice(&mapped[..data_bytes as usize]);
            } else if elem_size <= 16 {
                for (elem, chunk) in data.iter_mut().zip(mapped.chunks_exact(16)) {
                    *elem = bytemuck::pod_read_unaligned::<F>(&chunk[..elem_size]);
                }
            }
        }

        staging_buffer.unmap();

        Ok(())
    }

    /// Pack field elements into reusable `u32_scratch` buffer.
    /// GPU shader expects 128-bit values (4 x u32) regardless of field size.
    fn pack_elements_to_u32<F: BinaryFieldElement>(&mut self, elements: &[F])
    where
        F: bytemuck::Pod,
    {
        let target_len = elements.len() * 4;
        self.u32_scratch.resize(target_len, 0);
        let elem_size = core::mem::size_of::<F>().min(16);

        for (dst, elem) in self.u32_scratch.chunks_exact_mut(4).zip(elements.iter()) {
            let elem_bytes = bytemuck::bytes_of(elem);
            let mut bytes_128 = [0u8; 16];
            bytes_128[..elem_size].copy_from_slice(&elem_bytes[..elem_size]);

            let bits_u128 = u128::from_le_bytes(bytes_128);
            dst[0] = bits_u128 as u32;
            dst[1] = (bits_u128 >> 32) as u32;
            dst[2] = (bits_u128 >> 64) as u32;
            dst[3] = (bits_u128 >> 96) as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ligerito_binary_fields::{BinaryElem128, BinaryFieldElement};

    #[test]
    fn test_gpu_fft_basic() {
        pollster::block_on(async {
        // Initialize GPU device
        let device = match GpuDevice::new().await {
            Ok(d) => d,
            Err(e) => {
                println!("GPU not available: {}, skipping test", e);
                return;
            }
        };

        let mut gpu_fft = GpuFft::new(device);

        // Create simple test data
        let n = 8;
        let mut data: Vec<BinaryElem128> = (0..n)
            .map(|i| BinaryElem128::from_value(i as u128))
            .collect();

        println!("Input data: {:?}", data);

        // Run GPU FFT
        match gpu_fft.fft_inplace(&mut data).await {
            Ok(_) => println!("GPU FFT completed successfully!"),
            Err(e) => {
                println!("GPU FFT failed: {}", e);
                panic!("GPU FFT test failed");
            }
        }

        println!("Output data: {:?}", data);

        // Basic sanity checks
        // FFT of constant should give [n*const, 0, 0, ...]
        let mut constant_data: Vec<BinaryElem128> = vec![BinaryElem128::from_value(1); n];
        gpu_fft.fft_inplace(&mut constant_data).await.unwrap();

        println!("FFT of all-ones: {:?}", constant_data);

        // In binary fields, sum of n ones = n (if n is odd) or 0 (if n is even)
        // Since n=8 (even), first element should be 0
        // But this depends on the FFT implementation details
        });
    }

    #[test]
    fn test_gpu_fft_vs_cpu() {
        pollster::block_on(async {
        // Initialize GPU device
        let device = match GpuDevice::new().await {
            Ok(d) => d,
            Err(e) => {
                println!("GPU not available: {}, skipping test", e);
                return;
            }
        };

        let mut gpu_fft = GpuFft::new(device);

        // Create test data
        let n = 16;
        let data: Vec<BinaryElem128> = (0..n)
            .map(|i| BinaryElem128::from_value((i * 7) as u128))
            .collect();

        let mut gpu_data = data.clone();

        // Run GPU FFT
        gpu_fft.fft_inplace(&mut gpu_data).await.unwrap();

        println!("GPU FFT result: {:?}", gpu_data);

        // TODO: Compare with CPU FFT when available
        // For now, just verify it runs without crashing
        });
    }
}
