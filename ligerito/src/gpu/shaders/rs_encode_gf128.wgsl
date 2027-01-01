// Non-systematic Reed-Solomon encoding over GF(2^128) (BinaryElem128).
// Concatenated after `binary_field.wgsl` which provides `gf128_mul(vec4<u32>, vec4<u32>)`.
//
// Matrix layout: row-major `matrix[row * num_cols + col]`.

struct RsParams {
    num_rows: u32,      // message_len for pi_scale; block_len for fft_pass
    num_cols: u32,      // number of columns (power of two)
    stride: u32,        // butterfly stride = block_len >> (level + 1)
    twiddle_base: u32,  // (1u << level) - 1u (0-based offset into twiddles)
}

@group(0) @binding(0) var<storage, read_write> matrix: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> aux: array<vec4<u32>>; // pis for pi_scale; twiddles for fft_pass
@group(0) @binding(2) var<uniform> params: RsParams;

@compute @workgroup_size(256)
fn pi_scale_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let tid = linear_wg * 256u + local_id.x;
    let total = params.num_rows * params.num_cols;
    if (tid >= total) {
        return;
    }

    let row = tid / params.num_cols;
    matrix[tid] = gf128_mul(matrix[tid], aux[row]);
}

@compute @workgroup_size(256)
fn fft_pass_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let tid = linear_wg * 256u + local_id.x;
    let half_rows = params.num_rows >> 1u;
    let total = half_rows * params.num_cols;
    if (tid >= total) {
        return;
    }

    let col = tid % params.num_cols;
    let b_flat = tid / params.num_cols;
    let block = b_flat / params.stride;
    let offset = b_flat % params.stride;

    let r0 = block * (params.stride << 1u) + offset;
    let r1 = r0 + params.stride;
    let idx0 = r0 * params.num_cols + col;
    let idx1 = r1 * params.num_cols + col;

    let lambda = aux[params.twiddle_base + block];
    let u = matrix[idx0];
    let w = matrix[idx1];

    let u_new = u ^ gf128_mul(lambda, w);
    let w_new = w ^ u_new;

    matrix[idx0] = u_new;
    matrix[idx1] = w_new;
}
