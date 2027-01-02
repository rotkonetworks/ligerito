// Fused GKR `b`-round fold + next-round sumcheck evaluation in ONE compute dispatch.
// Folds `(p0_in, p1_in)` at `r_fold` into `(p0_out, p1_out)` AND immediately accumulates
// `[t0, t_inf]` per output row-pair `br` against `eq_c` and `eq_b_rest[br]` directly in
// registers, eliminating the VRAM round-trip of re-reading folded matrices.
//
// `stride = 1u` for separate `(p0_in, p1_in)`; `stride = 2u` for interleaved `next_layer`
// bound to both bindings 0 and 1.
// Odd `fold_rows` trailing-all-one padding (`row1 == fold_rows < fold_even`) is handled
// inline by writing `ONE` to `(p0_out, p1_out)` and evaluating against `ONE` in registers.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: (128 + 128 + 32 + 512) * 16 = 12800 bytes (<= 16384 B WebGPU floor).

struct FoldAndEvalBParams {
    l2: u32,
    fold_rows: u32,
    eval_rows: u32,
    grid_x: u32,
    stride: u32,
    fold_even: u32,
    _pad0: u32,
    _pad1: u32,
    r_fold: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> p0_in: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> p1_in: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> p0_out: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> p1_out: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> eq_c: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> eq_b_rest: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(7) var<uniform> params: FoldAndEvalBParams;

var<workgroup> sh_s0: array<vec4<u32>, 128>;
var<workgroup> sh_s2: array<vec4<u32>, 128>;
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
    var acc = ZERO;
    var w0 = d.x;
    var w1 = d.y;
    var w2 = d.z;
    var w3 = d.w;
    for (var k: u32 = 0u; k < 8u; k += 1u) {
        acc ^= sh_r_lut[(k << 4u) | (w0 & 15u)];
        acc ^= sh_r_lut[((k + 8u) << 4u) | (w1 & 15u)];
        acc ^= sh_r_lut[((k + 16u) << 4u) | (w2 & 15u)];
        acc ^= sh_r_lut[((k + 24u) << 4u) | (w3 & 15u)];
        w0 = w0 >> 4u;
        w1 = w1 >> 4u;
        w2 = w2 >> 4u;
        w3 = w3 >> 4u;
    }
    return acc;
}

@compute @workgroup_size(128)
fn gkr_fold_and_eval_b(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    let in_bounds = br < params.eval_rows;
    let lid = local_id.x;

    // Build shared-memory 4-bit nibble LUT for params.r_fold (uniform control flow).
    if (lid == 0u) {
        var cur = params.r_fold;
        for (var k: u32 = 0u; k < 32u; k += 1u) {
            sh_r_base[k] = cur;
            cur = gf128_mul_x_mod(gf128_mul_x_mod(gf128_mul_x_mod(gf128_mul_x_mod(cur))));
        }
    }
    workgroupBarrier();

    for (var i: u32 = 0u; i < 4u; i += 1u) {
        let lut_idx = lid + i * 128u;
        let k = lut_idx >> 4u;
        let nib = lut_idx & 15u;
        let x0 = sh_r_base[k];
        let x1 = gf128_mul_x_mod(x0);
        let x2 = gf128_mul_x_mod(x1);
        let x3 = gf128_mul_x_mod(x2);
        sh_r_lut[lut_idx] = select(ZERO, x0, (nib & 1u) != 0u)
                          ^ select(ZERO, x1, (nib & 2u) != 0u)
                          ^ select(ZERO, x2, (nib & 4u) != 0u)
                          ^ select(ZERO, x3, (nib & 8u) != 0u);
    }
    workgroupBarrier();

    var acc0 = U256(ZERO, ZERO);
    var acc2 = U256(ZERO, ZERO);
    if (in_bounds) {
        let l2 = params.l2;
        let s = params.stride;
        let off1 = s - 1u;

        let row0 = 2u * br;
        let row1 = 2u * br + 1u;
        let has_row1 = row1 < params.fold_rows;
        let pad_row1 = !has_row1 && (row1 < params.fold_even);

        let ra00 = ((2u * row0) * s) * l2;
        let ra01 = ((2u * row0 + 1u) * s) * l2;
        let rb00 = ((2u * row0) * s + off1) * l2;
        let rb01 = ((2u * row0 + 1u) * s + off1) * l2;
        let out0 = row0 * l2;

        let ra10 = ((2u * row1) * s) * l2;
        let ra11 = ((2u * row1 + 1u) * s) * l2;
        let rb10 = ((2u * row1) * s + off1) * l2;
        let rb11 = ((2u * row1 + 1u) * s + off1) * l2;
        let out1 = row1 * l2;

        var c = lid;
        while (c + 128u < l2) {
            let c1 = c + 128u;
            // 2x software-pipelined unroll: issue row0 + eq_c loads for c and c + 128u ahead of LUT folding.
            let in_a00_0 = p0_in[ra00 + c];
            let in_a01_0 = p0_in[ra01 + c];
            let in_b00_0 = p1_in[rb00 + c];
            let in_b01_0 = p1_in[rb01 + c];
            let in_a00_1 = p0_in[ra00 + c1];
            let in_a01_1 = p0_in[ra01 + c1];
            let in_b00_1 = p1_in[rb00 + c1];
            let in_b01_1 = p1_in[rb01 + c1];
            let ec0 = eq_c[c];
            let ec1 = eq_c[c1];

            let a0_0 = in_a00_0 ^ mul_r_lut(in_a00_0 ^ in_a01_0);
            let b0_0 = in_b00_0 ^ mul_r_lut(in_b00_0 ^ in_b01_0);
            p0_out[out0 + c] = a0_0;
            p1_out[out0 + c] = b0_0;

            let a0_1 = in_a00_1 ^ mul_r_lut(in_a00_1 ^ in_a01_1);
            let b0_1 = in_b00_1 ^ mul_r_lut(in_b00_1 ^ in_b01_1);
            p0_out[out0 + c1] = a0_1;
            p1_out[out0 + c1] = b0_1;

            var a1_0 = ONE;
            var b1_0 = ONE;
            var a1_1 = ONE;
            var b1_1 = ONE;
            if (has_row1) {
                let in_a10_0 = p0_in[ra10 + c];
                let in_a11_0 = p0_in[ra11 + c];
                let in_b10_0 = p1_in[rb10 + c];
                let in_b11_0 = p1_in[rb11 + c];
                let in_a10_1 = p0_in[ra10 + c1];
                let in_a11_1 = p0_in[ra11 + c1];
                let in_b10_1 = p1_in[rb10 + c1];
                let in_b11_1 = p1_in[rb11 + c1];

                a1_0 = in_a10_0 ^ mul_r_lut(in_a10_0 ^ in_a11_0);
                b1_0 = in_b10_0 ^ mul_r_lut(in_b10_0 ^ in_b11_0);
                p0_out[out1 + c] = a1_0;
                p1_out[out1 + c] = b1_0;

                a1_1 = in_a10_1 ^ mul_r_lut(in_a10_1 ^ in_a11_1);
                b1_1 = in_b10_1 ^ mul_r_lut(in_b10_1 ^ in_b11_1);
                p0_out[out1 + c1] = a1_1;
                p1_out[out1 + c1] = b1_1;
            } else if (pad_row1) {
                p0_out[out1 + c] = ONE;
                p1_out[out1 + c] = ONE;
                p0_out[out1 + c1] = ONE;
                p1_out[out1 + c1] = ONE;
            }

            let da0 = a0_0 ^ a1_0;
            let db0 = b0_0 ^ b1_0;
            let q0_0 = gf128_mul_raw(gf128_mul(ec0, a0_0), b0_0);
            acc0.lo ^= q0_0.lo;
            acc0.hi ^= q0_0.hi;
            let q2_0 = gf128_mul_raw(gf128_mul(ec0, da0), db0);
            acc2.lo ^= q2_0.lo;
            acc2.hi ^= q2_0.hi;

            let da1 = a0_1 ^ a1_1;
            let db1 = b0_1 ^ b1_1;
            let q0_1 = gf128_mul_raw(gf128_mul(ec1, a0_1), b0_1);
            acc0.lo ^= q0_1.lo;
            acc0.hi ^= q0_1.hi;
            let q2_1 = gf128_mul_raw(gf128_mul(ec1, da1), db1);
            acc2.lo ^= q2_1.lo;
            acc2.hi ^= q2_1.hi;

            c += 256u;
        }
        if (c < l2) {
            let in_a00 = p0_in[ra00 + c];
            let in_a01 = p0_in[ra01 + c];
            let in_b00 = p1_in[rb00 + c];
            let in_b01 = p1_in[rb01 + c];
            let a0 = in_a00 ^ mul_r_lut(in_a00 ^ in_a01);
            let b0 = in_b00 ^ mul_r_lut(in_b00 ^ in_b01);
            p0_out[out0 + c] = a0;
            p1_out[out0 + c] = b0;

            var a1 = ONE;
            var b1 = ONE;
            if (has_row1) {
                let in_a10 = p0_in[ra10 + c];
                let in_a11 = p0_in[ra11 + c];
                let in_b10 = p1_in[rb10 + c];
                let in_b11 = p1_in[rb11 + c];
                a1 = in_a10 ^ mul_r_lut(in_a10 ^ in_a11);
                b1 = in_b10 ^ mul_r_lut(in_b10 ^ in_b11);
                p0_out[out1 + c] = a1;
                p1_out[out1 + c] = b1;
            } else if (pad_row1) {
                p0_out[out1 + c] = ONE;
                p1_out[out1 + c] = ONE;
            }

            let ec = eq_c[c];
            let da = a0 ^ a1;
            let db = b0 ^ b1;
            let q0 = gf128_mul_raw(gf128_mul(ec, a0), b0);
            acc0.lo ^= q0.lo;
            acc0.hi ^= q0.hi;
            let q2 = gf128_mul_raw(gf128_mul(ec, da), db);
            acc2.lo ^= q2.lo;
            acc2.hi ^= q2.hi;
        }
    }

    sh_s0[lid] = gf128_reduce_256(acc0);
    sh_s2[lid] = gf128_reduce_256(acc2);
    workgroupBarrier();

    var step: u32 = 64u;
    while (step > 1u) {
        if (lid < step) {
            sh_s0[lid] ^= sh_s0[lid + step];
            sh_s2[lid] ^= sh_s2[lid + step];
        }
        workgroupBarrier();
        step = step >> 1u;
    }

    if (in_bounds && lid == 0u) {
        let eb = eq_b_rest[br];
        let s0 = sh_s0[0] ^ sh_s0[1];
        let s2 = sh_s2[0] ^ sh_s2[1];
        out_pairs[2u * br] = gf128_mul(eb, s0);
        out_pairs[2u * br + 1u] = gf128_mul(eb, s2);
    }
}
