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

    if (idx < params.count) {
        sh_t0[lid] = src_pairs[2u * idx];
        sh_tinf[lid] = src_pairs[2u * idx + 1u];
    } else {
        sh_t0[lid] = vec4<u32>(0u);
        sh_tinf[lid] = vec4<u32>(0u);
    }
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 1u) {
        if (lid < stride) {
            sh_t0[lid] ^= sh_t0[lid + stride];
            sh_tinf[lid] ^= sh_tinf[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid == 0u) {
        dst_pairs[2u * linear_wg] = sh_t0[0] ^ sh_t0[1];
        dst_pairs[2u * linear_wg + 1u] = sh_tinf[0] ^ sh_tinf[1];
    }
}
