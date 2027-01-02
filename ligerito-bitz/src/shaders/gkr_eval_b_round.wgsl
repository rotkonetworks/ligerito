// Evaluate one GKR `b`-round sumcheck pair [t0, t_inf] per row group `br`
// directly over GPU-resident (p0, p1) GF(2^128) matrices.
// `stride = 1u` for separate (p0, p1); `stride = 2u` for interleaved `next_layer`
// bound to both bindings 0 and 1.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: 2 * 128 * 16 = 4096 bytes.

struct EvalBParams {
    l2: u32,
    next_rows: u32,
    grid_x: u32,
    stride: u32,
}

@group(0) @binding(0) var<storage, read> p0: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> p1: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> eq_c: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> eq_b_rest: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> params: EvalBParams;

var<workgroup> sh_s0: array<vec4<u32>, 128>;
var<workgroup> sh_s2: array<vec4<u32>, 128>;

@compute @workgroup_size(128)
fn gkr_eval_b_round(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    if (br >= params.next_rows) {
        return;
    }
    let lid = local_id.x;
    let l2 = params.l2;
    let s = params.stride;
    let off1 = s - 1u;

    let ra0 = ((2u * br) * s) * l2;
    let ra1 = ((2u * br + 1u) * s) * l2;
    let rb0 = ((2u * br) * s + off1) * l2;
    let rb1 = ((2u * br + 1u) * s + off1) * l2;

    var acc0 = U256(ZERO, ZERO);
    var acc2 = U256(ZERO, ZERO);
    var c = lid;
    while (c < l2) {
        let ec = eq_c[c];
        let a0 = p0[ra0 + c];
        let a1 = p0[ra1 + c];
        let b0 = p1[rb0 + c];
        let b1 = p1[rb1 + c];
        let da = a0 ^ a1;
        let db = b0 ^ b1;
        let p0 = gf128_mul_raw(gf128_mul(ec, a0), b0);
        acc0.lo ^= p0.lo;
        acc0.hi ^= p0.hi;
        let p2 = gf128_mul_raw(gf128_mul(ec, da), db);
        acc2.lo ^= p2.lo;
        acc2.hi ^= p2.hi;
        c += 128u;
    }
    sh_s0[lid] = gf128_reduce_256(acc0);
    sh_s2[lid] = gf128_reduce_256(acc2);
    workgroupBarrier();

    var step: u32 = 64u;
    while (step > 0u) {
        if (lid < step) {
            sh_s0[lid] ^= sh_s0[lid + step];
            sh_s2[lid] ^= sh_s2[lid + step];
        }
        workgroupBarrier();
        step = step >> 1u;
    }

    if (lid == 0u) {
        let eb = eq_b_rest[br];
        out_pairs[2u * br] = gf128_mul(eb, sh_s0[0]);
        out_pairs[2u * br + 1u] = gf128_mul(eb, sh_s2[0]);
    }
}
