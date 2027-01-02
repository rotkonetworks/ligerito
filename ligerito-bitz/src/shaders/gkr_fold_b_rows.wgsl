// Fold LSB `b` row variable of GPU-resident (p0, p1) GF(2^128) matrices in place
// into ping-pong output buffers using 1-mul characteristic-2 folding:
//   out = a0 ^ mul_r_lut(a0 ^ a1) == a0 ^ gf128_mul(a0 ^ a1, r_fold).
// `stride = 1u` for separate (p0, p1); `stride = 2u` for interleaved `next_layer`
// bound to both bindings 0 and 1.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: (32 + 512) * 16 = 8704 bytes (<= 16384 B WebGPU floor).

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

var<workgroup> sh_r_base: array<vec4<u32>, 32>;
var<workgroup> sh_r_lut: array<vec4<u32>, 512>;

// Exact GF(2^128) multiply by x modulo x^128 + x^7 + x^2 + x + 1 (0x87).
fn gf128_mul_x_mod(v: vec4<u32>) -> vec4<u32> {
    let mask = 0u - (v.w >> 31u);
    return vec4<u32>(
        (v.x << 1u) ^ (0x87u & mask),
        (v.y << 1u) | (v.x >> 31u),
        (v.z << 1u) | (v.y >> 31u),
        (v.w << 1u) | (v.z >> 31u),
    );
}

// Branchless 4-bit nibble LUT multiply by uniform params.r_fold (zero multiplies).
fn mul_r_lut(d: vec4<u32>) -> vec4<u32> {
    var w0 = d.x;
    var w1 = d.y;
    var w2 = d.z;
    var w3 = d.w;
    var acc = sh_r_lut[w0 & 15u]
            ^ sh_r_lut[0x80u | (w1 & 15u)]
            ^ sh_r_lut[0x100u | (w2 & 15u)]
            ^ sh_r_lut[0x180u | (w3 & 15u)];
    for (var k: u32 = 1u; k < 8u; k += 1u) {
        w0 = w0 >> 4u;
        w1 = w1 >> 4u;
        w2 = w2 >> 4u;
        w3 = w3 >> 4u;
        acc ^= sh_r_lut[(k << 4u) | (w0 & 15u)];
        acc ^= sh_r_lut[((k + 8u) << 4u) | (w1 & 15u)];
        acc ^= sh_r_lut[((k + 16u) << 4u) | (w2 & 15u)];
        acc ^= sh_r_lut[((k + 24u) << 4u) | (w3 & 15u)];
    }
    return acc;
}

@compute @workgroup_size(128)
fn gkr_fold_b_rows(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;

    // Build shared-memory 4-bit nibble LUT for params.r_fold BEFORE any non-uniform return.
    if (lid == 0u) {
        var cur = params.r_fold;
        for (var k: u32 = 0u; k < 32u; k += 1u) {
            sh_r_base[k] = cur;
            cur = gf128_mul_x_mod(gf128_mul_x_mod(gf128_mul_x_mod(gf128_mul_x_mod(cur))));
        }
    }
    workgroupBarrier();

    // Each thread populates 4 consecutive LUT entries sharing the same k (1 base load + 3 mul_x_mod).
    let base_idx = lid << 2u;
    let k_lut = lid >> 2u;
    let base_nib = (lid & 3u) << 2u;
    let x0 = sh_r_base[k_lut];
    let x1 = gf128_mul_x_mod(x0);
    let x2 = gf128_mul_x_mod(x1);
    let x3 = gf128_mul_x_mod(x2);
    let hi_part = select(ZERO, x2, (base_nib & 4u) != 0u)
                ^ select(ZERO, x3, (base_nib & 8u) != 0u);
    sh_r_lut[base_idx] = hi_part;
    sh_r_lut[base_idx + 1u] = hi_part ^ x0;
    sh_r_lut[base_idx + 2u] = hi_part ^ x1;
    sh_r_lut[base_idx + 3u] = hi_part ^ x0 ^ x1;
    workgroupBarrier();

    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let idx = linear_wg * 128u + lid;
    let l2 = params.l2;
    let total = params.next_rows * l2;
    if (idx < total) {
        var b: u32;
        var c: u32;
        if ((l2 & (l2 - 1u)) == 0u) {
            let shift = countTrailingZeros(l2);
            b = idx >> shift;
            c = idx & (l2 - 1u);
        } else {
            b = idx / l2;
            c = idx - b * l2;
        }
        let s = params.stride;
        let off1 = s - 1u;

        let step_l2 = s * l2;
        let off1_l2 = off1 * l2;
        let ra0 = (b << 1u) * step_l2 + c;
        let ra1 = ra0 + step_l2;
        let rb0 = ra0 + off1_l2;
        let rb1 = ra1 + off1_l2;

        let a0 = p0_in[ra0];
        let a1 = p0_in[ra1];
        let b0 = p1_in[rb0];
        let b1 = p1_in[rb1];

        p0_out[idx] = a0 ^ mul_r_lut(a0 ^ a1);
        p1_out[idx] = b0 ^ mul_r_lut(b0 ^ b1);
    }
}
