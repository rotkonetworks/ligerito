// Fold LSB `b` row variable of GPU-resident (p0, p1) GF(2^128) matrices in place
// into ping-pong output buffers using 1-mul characteristic-2 folding:
//   out = a0 ^ gf128_mul(a0 ^ a1, r_fold).
// `stride = 1u` for separate (p0, p1); `stride = 2u` for interleaved `next_layer`
// bound to both bindings 0 and 1.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.

struct FoldBParams {
    l2: u32,
    next_rows: u32,
    grid_x: u32,
    stride: u32,
    r_fold: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> p0_in: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> p1_in: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> p0_out: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> p1_out: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: FoldBParams;

@compute @workgroup_size(128)
fn gkr_fold_b_rows(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let idx = linear_wg * 128u + local_id.x;
    let l2 = params.l2;
    let total = params.next_rows * l2;
    if (idx >= total) {
        return;
    }
    let b = idx / l2;
    let c = idx - b * l2;
    let s = params.stride;
    let off1 = s - 1u;

    let ra0 = ((2u * b) * s) * l2 + c;
    let ra1 = ((2u * b + 1u) * s) * l2 + c;
    let rb0 = ((2u * b) * s + off1) * l2 + c;
    let rb1 = ((2u * b + 1u) * s + off1) * l2 + c;

    let a0 = p0_in[ra0];
    let a1 = p0_in[ra1];
    let b0 = p1_in[rb0];
    let b1 = p1_in[rb1];

    p0_out[idx] = a0 ^ gf128_mul(a0 ^ a1, params.r_fold);
    p1_out[idx] = b0 ^ gf128_mul(b0 ^ b1, params.r_fold);
}
