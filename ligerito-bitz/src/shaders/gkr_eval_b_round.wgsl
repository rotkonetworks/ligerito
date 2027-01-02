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
    let in_bounds = br < params.next_rows;
    let lid = local_id.x;

    var acc0 = U256(ZERO, ZERO);
    var acc2 = U256(ZERO, ZERO);
    if (in_bounds) {
        let l2 = params.l2;
        let s = params.stride;
        let off1 = s - 1u;

        let step_l2 = s * l2;
        let off1_l2 = off1 * l2;
        let ra0 = (br << 1u) * step_l2;
        let ra1 = ra0 + step_l2;
        let rb0 = ra0 + off1_l2;
        let rb1 = ra1 + off1_l2;

        var c = lid;
        while (c + 128u < l2) {
            let c1 = c + 128u;
            // 2x software-pipelined unroll: issue global loads for c and c + 128u ahead of GF(2^128) math.
            let ec0 = eq_c[c];
            let a0_0 = p0[ra0 + c];
            let a1_0 = p0[ra1 + c];
            let b0_0 = p1[rb0 + c];
            let b1_0 = p1[rb1 + c];

            let ec1 = eq_c[c1];
            let a0_1 = p0[ra0 + c1];
            let a1_1 = p0[ra1 + c1];
            let b0_1 = p1[rb0 + c1];
            let b1_1 = p1[rb1 + c1];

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
            let ec = eq_c[c];
            let a0 = p0[ra0 + c];
            let a1 = p0[ra1 + c];
            let b0 = p1[rb0 + c];
            let b1 = p1[rb1 + c];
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

    if (lid < 64u) {
        sh_s0[lid] ^= sh_s0[lid + 64u];
        sh_s2[lid] ^= sh_s2[lid + 64u];
    }
    workgroupBarrier();

    if (lid < 32u) {
        sh_s0[lid] ^= sh_s0[lid + 32u];
        sh_s2[lid] ^= sh_s2[lid + 32u];
    }
    workgroupBarrier();

    if (lid < 16u) {
        sh_s0[lid] ^= sh_s0[lid + 16u];
        sh_s2[lid] ^= sh_s2[lid + 16u];
    }
    workgroupBarrier();

    if (in_bounds && lid == 0u) {
        let eb = eq_b_rest[br];
        var s0 = sh_s0[0];
        var s2 = sh_s2[0];
        for (var i: u32 = 1u; i < 16u; i += 1u) {
            s0 ^= sh_s0[i];
            s2 ^= sh_s2[i];
        }
        let dst = br << 1u;
        out_pairs[dst] = gf128_mul(eb, s0);
        out_pairs[dst + 1u] = gf128_mul(eb, s2);
    }
}
