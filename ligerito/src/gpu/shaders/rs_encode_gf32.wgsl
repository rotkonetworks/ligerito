// Non-systematic Reed-Solomon encoding over GF(2^32) (BinaryElem32).
//
// Irreducible polynomial: x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1
// Low 32-bit reduction polynomial: 0x0000_8299.
//
// Matrix layout: row-major `matrix[row * num_cols + col]`.
// Adjacent threads in a workgroup process adjacent columns `col`, giving
// coalesced memory accesses and uniform twiddle/pi broadcasts per warp.

const GF32_IRR_LOW: u32 = 0x00008299u;

struct RsParams {
    num_rows: u32,      // message_len for pi_scale; block_len for fft_pass
    num_cols: u32,      // number of columns (power of two)
    stride: u32,        // butterfly stride = block_len >> (level + 1)
    twiddle_base: u32,  // (1u << level) - 1u (0-based offset into twiddles)
}

@group(0) @binding(0) var<storage, read_write> matrix: array<u32>;
@group(0) @binding(1) var<storage, read> aux: array<u32>; // pis for pi_scale; twiddles for fft_pass
@group(0) @binding(2) var<uniform> params: RsParams;

// Branchless 16x16 -> 32-bit carryless multiply using residue-mod-3 decomposition.
// Inputs must be masked to 16 bits. Max multiplicity per bucket is 6 (< 8), so
// carries stay strictly within each 3-bit lane and never corrupt the mod-3 parity bit.
fn clmul16(a: u32, b: u32) -> u32 {
    let a0 = a & 0x9249u;
    let a1 = a & 0x2492u;
    let a2 = a & 0x4924u;
    let b0 = b & 0x9249u;
    let b1 = b & 0x2492u;
    let b2 = b & 0x4924u;

    let t0 = (a0 * b0) ^ (a1 * b2) ^ (a2 * b1);
    let t1 = (a0 * b1) ^ (a1 * b0) ^ (a2 * b2);
    let t2 = (a0 * b2) ^ (a1 * b1) ^ (a2 * b0);

    return (t0 & 0x49249249u) | (t1 & 0x92492492u) | (t2 & 0x24924924u);
}

// Branchless, loop-free 32x32 -> 64-bit carryless multiply via 3-way Karatsuba over clmul16.
fn clmul32(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;

    let z0 = clmul16(a_lo, b_lo);
    let z2 = clmul16(a_hi, b_hi);
    let z1 = clmul16(a_lo ^ a_hi, b_lo ^ b_hi) ^ z0 ^ z2;

    let lo = z0 ^ (z1 << 16u);
    let hi = z2 ^ (z1 >> 16u);
    return vec2<u32>(lo, hi);
}

fn clmul32_by_irr(x: u32) -> vec2<u32> {
    // GF32_IRR_LOW = 0x8299 = (1<<15)|(1<<9)|(1<<7)|(1<<4)|(1<<3)|1
    let lo = x
        ^ (x << 3u)
        ^ (x << 4u)
        ^ (x << 7u)
        ^ (x << 9u)
        ^ (x << 15u);
    let hi = (x >> 29u)
        ^ (x >> 28u)
        ^ (x >> 25u)
        ^ (x >> 23u)
        ^ (x >> 17u);
    return vec2<u32>(lo, hi);
}

// Exact GF(2^32) multiplication modulo x^32 + x^15 + x^9 + x^7 + x^4 + x^3 + 1.
// Since deg(prod) <= 62, deg(hi) <= 30, deg(r1.y) <= 13, and deg(r2) <= 28 < 32,
// two folding steps are exact with no remainder loop.
fn gf32_mul(a: u32, b: u32) -> u32 {
    let prod = clmul32(a, b);
    let r1 = clmul32_by_irr(prod.y);
    let r1_hi = r1.y;
    // deg(r1_hi) <= 13, so all high-word terms (>> 17..29) are identically 0.
    let r2_lo = r1_hi
        ^ (r1_hi << 3u)
        ^ (r1_hi << 4u)
        ^ (r1_hi << 7u)
        ^ (r1_hi << 9u)
        ^ (r1_hi << 15u);
    return prod.x ^ r1.x ^ r2_lo;
}

@compute @workgroup_size(256)
fn pi_scale_gf32(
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
    if (pi == 0u) {
        matrix[tid] = 0u;
        return;
    }
    if (pi == 1u) {
        return;
    }

    matrix[tid] = gf32_mul(matrix[tid], pi);
}

@compute @workgroup_size(256)
fn fft_pass_gf32(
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

    if (lambda == 0u) {
        matrix[idx1] = w ^ u;
        return;
    }
    if (lambda == 1u) {
        matrix[idx0] = u ^ w;
        matrix[idx1] = u;
        return;
    }

    let u_new = u ^ gf32_mul(lambda, w);
    let w_new = w ^ u_new;

    matrix[idx0] = u_new;
    matrix[idx1] = w_new;
}
