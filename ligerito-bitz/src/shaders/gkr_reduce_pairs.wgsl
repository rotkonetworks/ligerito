// Workgroup XOR tree reduction for GF(2^128) [t0, t_inf] pairs.
// Reduces `count` pairs in `src_pairs` into `ceil(count / 64)` pairs in `dst_pairs`.
// Workgroup shared memory: 64 * 16 * 2 = 2048 bytes.

struct ReducePairsParams {
    count: u32,
    grid_x: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> src_pairs: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst_pairs: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: ReducePairsParams;

var<workgroup> sh_t0: array<vec4<u32>, 64>;
var<workgroup> sh_tinf: array<vec4<u32>, 64>;

@compute @workgroup_size(64)
fn gkr_reduce_pairs(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let lid = local_id.x;
    let idx = linear_wg * 64u + lid;

    let src_base = idx << 1u;
    if (idx < params.count) {
        sh_t0[lid] = src_pairs[src_base];
        sh_tinf[lid] = src_pairs[src_base + 1u];
    } else {
        sh_t0[lid] = vec4<u32>(0u);
        sh_tinf[lid] = vec4<u32>(0u);
    }
    workgroupBarrier();

    if (lid < 32u) {
        sh_t0[lid] ^= sh_t0[lid + 32u];
        sh_tinf[lid] ^= sh_tinf[lid + 32u];
    }
    workgroupBarrier();

    if (lid < 16u) {
        sh_t0[lid] ^= sh_t0[lid + 16u];
        sh_tinf[lid] ^= sh_tinf[lid + 16u];
    }
    workgroupBarrier();

    if (lid == 0u) {
        var s0 = sh_t0[0];
        var s1 = sh_tinf[0];
        for (var i: u32 = 1u; i < 16u; i += 1u) {
            s0 ^= sh_t0[i];
            s1 ^= sh_tinf[i];
        }
        let dst_base = linear_wg << 1u;
        dst_pairs[dst_base] = s0;
        dst_pairs[dst_base + 1u] = s1;
    }
}
