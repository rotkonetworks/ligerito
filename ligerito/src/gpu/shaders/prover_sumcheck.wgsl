// GPU-resident product sumcheck round reduction and LSB folding over GF(2^128).
// Concatenated after `binary_field.wgsl`.
//
// 1. `sumcheck_round_reduce_gf128`:
//    Computes per-workgroup partial sums `(s0, s1, s2)` for `Σ_i f(i) * g(i)`:
//      s0 = Σ f[2i] * g[2i]
//      s1 = Σ f[2i+1] * g[2i+1]
//      s2 = Σ (f[2i+1] ^ f[2i]) * (g[2i+1] ^ g[2i])
//    Outputs 3 `vec4<u32>` values per workgroup to `partials_out`.
//
// 2. `fold_lsb_pair_gf128`:
//    Binds the LSB variable of both `v` and `basis` to `challenge`:
//      v_dst[i] = v_src[2i] ^ gf128_mul(challenge, v_src[2i+1] ^ v_src[2i])
//      b_dst[i] = b_src[2i] ^ gf128_mul(challenge, b_src[2i+1] ^ b_src[2i])

struct SumcheckParams {
    half_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    challenge: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> v_src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b_src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> v_dst: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> b_dst: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: SumcheckParams;

var<workgroup> sh_s0: array<vec4<u32>, 256>;
var<workgroup> sh_s1: array<vec4<u32>, 256>;
var<workgroup> sh_s2: array<vec4<u32>, 256>;

@compute @workgroup_size(256)
fn sumcheck_round_reduce_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let tid = linear_wg * 256u + local_id.x;
    let lid = local_id.x;

    var s0 = vec4<u32>(0u);
    var s1 = vec4<u32>(0u);
    var s2 = vec4<u32>(0u);

    if (tid < params.half_len) {
        let i0 = tid << 1u;
        let i1 = i0 + 1u;
        let f0 = v_src[i0];
        let f1 = v_src[i1];
        let g0 = b_src[i0];
        let g1 = b_src[i1];
        s0 = gf128_mul(f0, g0);
        s1 = gf128_mul(f1, g1);
        s2 = gf128_mul(f1 ^ f0, g1 ^ g0);
    }

    sh_s0[lid] = s0;
    sh_s1[lid] = s1;
    sh_s2[lid] = s2;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid < stride) {
            sh_s0[lid] ^= sh_s0[lid + stride];
            sh_s1[lid] ^= sh_s1[lid + stride];
            sh_s2[lid] ^= sh_s2[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid == 0u) {
        let out_base = linear_wg * 3u;
        v_dst[out_base] = sh_s0[0];
        v_dst[out_base + 1u] = sh_s1[0];
        v_dst[out_base + 2u] = sh_s2[0];
    }
}

@compute @workgroup_size(256)
fn fold_lsb_pair_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let tid = linear_wg * 256u + local_id.x;
    if (tid >= params.half_len) {
        return;
    }

    let i0 = tid << 1u;
    let i1 = i0 + 1u;
    let r = params.challenge;

    let f0 = v_src[i0];
    let f1 = v_src[i1];
    v_dst[tid] = f0 ^ gf128_mul(r, f1 ^ f0);

    let g0 = b_src[i0];
    let g1 = b_src[i1];
    b_dst[tid] = g0 ^ gf128_mul(r, g1 ^ g0);
}
