// Non-systematic Reed-Solomon encoding over GF(2^128) (BinaryElem128).
// Concatenated after `binary_field.wgsl` which provides `gf128_mul(vec4<u32>, vec4<u32>)`
// and `gf128_is_zero(vec4<u32>) -> bool`.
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

    let cols = params.num_cols;
    var row: u32;
    if ((cols & (cols - 1u)) == 0u) {
        row = tid >> countTrailingZeros(cols);
    } else {
        row = tid / cols;
    }

    let pi = aux[row];
    if (gf128_is_zero(pi)) {
        matrix[tid] = vec4<u32>(0u);
        return;
    }
    if (pi.x == 1u && (pi.y | pi.z | pi.w) == 0u) {
        return;
    }

    matrix[tid] = gf128_mul(matrix[tid], pi);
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

    let cols = params.num_cols;
    let stride = params.stride;

    var col: u32;
    var b_flat: u32;
    let cols_is_pow2 = (cols & (cols - 1u)) == 0u;
    var cols_shift: u32 = 0u;
    if (cols_is_pow2) {
        cols_shift = countTrailingZeros(cols);
        col = tid & (cols - 1u);
        b_flat = tid >> cols_shift;
    } else {
        col = tid % cols;
        b_flat = tid / cols;
    }

    var block: u32;
    var r0: u32;
    if ((stride & (stride - 1u)) == 0u) {
        let stride_mask = stride - 1u;
        block = b_flat >> countTrailingZeros(stride);
        r0 = ((b_flat & ~stride_mask) << 1u) | (b_flat & stride_mask);
    } else {
        block = b_flat / stride;
        let offset = b_flat - block * stride;
        r0 = (block << 1u) * stride + offset;
    }

    var idx0: u32;
    var idx1: u32;
    if (cols_is_pow2) {
        idx0 = (r0 << cols_shift) | col;
        idx1 = idx0 + (stride << cols_shift);
    } else {
        idx0 = r0 * cols + col;
        idx1 = idx0 + stride * cols;
    }

    let lambda = aux[params.twiddle_base + block];
    let u = matrix[idx0];
    let w = matrix[idx1];

    if (gf128_is_zero(lambda)) {
        matrix[idx1] = w ^ u;
        return;
    }
    if (lambda.x == 1u && (lambda.y | lambda.z | lambda.w) == 0u) {
        matrix[idx0] = u ^ w;
        matrix[idx1] = u;
        return;
    }

    let u_new = u ^ gf128_mul(lambda, w);
    let w_new = w ^ u_new;

    matrix[idx0] = u_new;
    matrix[idx1] = w_new;
}
