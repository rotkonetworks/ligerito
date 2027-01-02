// GPU-resident product sumcheck round reduction and LSB folding over GF(2^128).
// Concatenated after `binary_field.wgsl`.
//
// 1. `sumcheck_round_reduce_gf128`:
//    Computes per-workgroup partial sums `(s0, s1, s2)` for `Σ_i f(i) * g(i)`
//    via a grid-stride loop accumulating unreduced `U256` products and calling
//    `gf128_reduce_256` once per thread:
//      s0 = Σ f[2i] * g[2i]
//      s1 = Σ f[2i+1] * g[2i+1]
//      s2 = Σ (f[2i+1] ^ f[2i]) * (g[2i+1] ^ g[2i])
//    Outputs 3 `vec4<u32>` values per workgroup to `v_dst` (bound to `partials_gpu`).
//
// 2. `fold_lsb_pair_gf128`:
//    Binds the LSB variable of both `v` and `basis` to `challenge` using a
//    workgroup-shared 4-bit nibble LUT (`sh_r_lut`):
//      v_dst[i] = v_src[2i] ^ gf128_mul(challenge, v_src[2i+1] ^ v_src[2i])
//      b_dst[i] = b_src[2i] ^ gf128_mul(challenge, b_src[2i+1] ^ b_src[2i])
//
// 3. `fold_and_sumcheck_round_reduce_gf128`:
//    Fuses LSB folding of `(v_src, b_src)` -> `(v_dst, b_dst)` with the next
//    sumcheck round reduction into `partials_out` in a single compute pass,
//    avoiding re-reading `(v_dst, b_dst)` from VRAM.

struct SumcheckParams {
    half_len: u32,
    grid_x: u32,
    _pad1: u32,
    _pad2: u32,
    challenge: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> v_src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b_src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> v_dst: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> b_dst: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: SumcheckParams;
@group(0) @binding(5) var<storage, read_write> partials_out: array<vec4<u32>>;

// Total workgroup storage: 3 * 128 * 16 B (6,144 B) + 512 * 16 B (8,192 B)
// = 14,336 B <= 16,384 B (WebGPU default maxComputeWorkgroupStorageSize).
var<workgroup> sh_s0: array<vec4<u32>, 128>;
var<workgroup> sh_s1: array<vec4<u32>, 128>;
var<workgroup> sh_s2: array<vec4<u32>, 128>;
var<workgroup> sh_r_lut: array<vec4<u32>, 512>;

// Multiply by `x` modulo `x^128 + x^7 + x^2 + x + 1` (0x87).
fn sumcheck_mul_x(a: vec4<u32>) -> vec4<u32> {
    let carry = (a.w >> 31u) * 0x87u;
    return vec4<u32>(
        (a.x << 1u) ^ carry,
        (a.y << 1u) | (a.x >> 31u),
        (a.z << 1u) | (a.y >> 31u),
        (a.w << 1u) | (a.z >> 31u),
    );
}

// Populate the 32 x 16 = 512-entry 4-bit nibble LUT for multiplication by `r`.
// Each of the 128 threads in the workgroup fills 4 disjoint entries with zero
// branches and zero warp divergence. Caller MUST follow with `workgroupBarrier()`.
fn populate_r_lut(lid: u32, r: vec4<u32>) {
    let nib = lid >> 2u;
    let sub = lid & 3u;
    let word_idx = nib >> 3u;
    let shift = (nib & 7u) << 2u;
    let mask = 1u << shift;
    let unit = vec4<u32>(
        select(0u, mask, word_idx == 0u),
        select(0u, mask, word_idx == 1u),
        select(0u, mask, word_idx == 2u),
        select(0u, mask, word_idx == 3u),
    );
    let b0 = gf128_mul(r, unit);
    let b1 = sumcheck_mul_x(b0);
    let b2 = sumcheck_mul_x(b1);
    let b3 = sumcheck_mul_x(b2);
    let hi = select(ZERO, b2, (sub & 1u) != 0u) ^ select(ZERO, b3, (sub & 2u) != 0u);
    let base_idx = (nib << 4u) | (sub << 2u);
    sh_r_lut[base_idx] = hi;
    sh_r_lut[base_idx + 1u] = hi ^ b0;
    sh_r_lut[base_idx + 2u] = hi ^ b1;
    sh_r_lut[base_idx + 3u] = hi ^ b0 ^ b1;
}

// Multiply `x` by `params.challenge` via 32 shared-memory 4-bit nibble lookups.
fn mul_r_lut(x: vec4<u32>) -> vec4<u32> {
    var acc = sh_r_lut[x.x & 0xFu];
    acc ^= sh_r_lut[16u | ((x.x >> 4u) & 0xFu)];
    acc ^= sh_r_lut[32u | ((x.x >> 8u) & 0xFu)];
    acc ^= sh_r_lut[48u | ((x.x >> 12u) & 0xFu)];
    acc ^= sh_r_lut[64u | ((x.x >> 16u) & 0xFu)];
    acc ^= sh_r_lut[80u | ((x.x >> 20u) & 0xFu)];
    acc ^= sh_r_lut[96u | ((x.x >> 24u) & 0xFu)];
    acc ^= sh_r_lut[112u | (x.x >> 28u)];

    acc ^= sh_r_lut[128u | (x.y & 0xFu)];
    acc ^= sh_r_lut[144u | ((x.y >> 4u) & 0xFu)];
    acc ^= sh_r_lut[160u | ((x.y >> 8u) & 0xFu)];
    acc ^= sh_r_lut[176u | ((x.y >> 12u) & 0xFu)];
    acc ^= sh_r_lut[192u | ((x.y >> 16u) & 0xFu)];
    acc ^= sh_r_lut[208u | ((x.y >> 20u) & 0xFu)];
    acc ^= sh_r_lut[224u | ((x.y >> 24u) & 0xFu)];
    acc ^= sh_r_lut[240u | (x.y >> 28u)];

    acc ^= sh_r_lut[256u | (x.z & 0xFu)];
    acc ^= sh_r_lut[272u | ((x.z >> 4u) & 0xFu)];
    acc ^= sh_r_lut[288u | ((x.z >> 8u) & 0xFu)];
    acc ^= sh_r_lut[304u | ((x.z >> 12u) & 0xFu)];
    acc ^= sh_r_lut[320u | ((x.z >> 16u) & 0xFu)];
    acc ^= sh_r_lut[336u | ((x.z >> 20u) & 0xFu)];
    acc ^= sh_r_lut[352u | ((x.z >> 24u) & 0xFu)];
    acc ^= sh_r_lut[368u | (x.z >> 28u)];

    acc ^= sh_r_lut[384u | (x.w & 0xFu)];
    acc ^= sh_r_lut[400u | ((x.w >> 4u) & 0xFu)];
    acc ^= sh_r_lut[416u | ((x.w >> 8u) & 0xFu)];
    acc ^= sh_r_lut[432u | ((x.w >> 12u) & 0xFu)];
    acc ^= sh_r_lut[448u | ((x.w >> 16u) & 0xFu)];
    acc ^= sh_r_lut[464u | ((x.w >> 20u) & 0xFu)];
    acc ^= sh_r_lut[480u | ((x.w >> 24u) & 0xFu)];
    acc ^= sh_r_lut[496u | (x.w >> 28u)];

    return acc;
}

@compute @workgroup_size(128)
fn sumcheck_round_reduce_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let lid = local_id.x;
    let tid = linear_wg * 128u + lid;
    let stride_tid = params.grid_x * num_wg.y * 128u;

    var acc0_lo = ZERO;
    var acc0_hi = ZERO;
    var acc1_lo = ZERO;
    var acc1_hi = ZERO;
    var acc2_lo = ZERO;
    var acc2_hi = ZERO;

    for (var pair_idx = tid; pair_idx < params.half_len; pair_idx = pair_idx + stride_tid) {
        let i0 = pair_idx << 1u;
        let i1 = i0 + 1u;
        let f0 = v_src[i0];
        let f1 = v_src[i1];
        let g0 = b_src[i0];
        let g1 = b_src[i1];

        let p0 = gf128_mul_raw(f0, g0);
        acc0_lo ^= p0.lo;
        acc0_hi ^= p0.hi;

        let p1 = gf128_mul_raw(f1, g1);
        acc1_lo ^= p1.lo;
        acc1_hi ^= p1.hi;

        let p2 = gf128_mul_raw(f1 ^ f0, g1 ^ g0);
        acc2_lo ^= p2.lo;
        acc2_hi ^= p2.hi;
    }

    var s0 = gf128_reduce_256(U256(acc0_lo, acc0_hi));
    var s1 = gf128_reduce_256(U256(acc1_lo, acc1_hi));
    var s2 = gf128_reduce_256(U256(acc2_lo, acc2_hi));
    sh_s0[lid] = s0;
    sh_s1[lid] = s1;
    sh_s2[lid] = s2;
    workgroupBarrier();

    // Unrolled register-cached tree reduction: halves shared-memory reads and
    // drops the redundant final barrier after stride == 1u.
    if (lid < 64u) {
        s0 ^= sh_s0[lid + 64u];
        s1 ^= sh_s1[lid + 64u];
        s2 ^= sh_s2[lid + 64u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 32u) {
        s0 ^= sh_s0[lid + 32u];
        s1 ^= sh_s1[lid + 32u];
        s2 ^= sh_s2[lid + 32u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 16u) {
        s0 ^= sh_s0[lid + 16u];
        s1 ^= sh_s1[lid + 16u];
        s2 ^= sh_s2[lid + 16u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 8u) {
        s0 ^= sh_s0[lid + 8u];
        s1 ^= sh_s1[lid + 8u];
        s2 ^= sh_s2[lid + 8u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 4u) {
        s0 ^= sh_s0[lid + 4u];
        s1 ^= sh_s1[lid + 4u];
        s2 ^= sh_s2[lid + 4u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 2u) {
        s0 ^= sh_s0[lid + 2u];
        s1 ^= sh_s1[lid + 2u];
        s2 ^= sh_s2[lid + 2u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let out_base = linear_wg * 3u;
        v_dst[out_base] = s0 ^ sh_s0[1u];
        v_dst[out_base + 1u] = s1 ^ sh_s1[1u];
        v_dst[out_base + 2u] = s2 ^ sh_s2[1u];
    }
}

@compute @workgroup_size(128)
fn fold_lsb_pair_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let lid = local_id.x;
    let tid = linear_wg * 128u + lid;
    let stride_tid = params.grid_x * num_wg.y * 128u;

    populate_r_lut(lid, params.challenge);
    workgroupBarrier();

    for (var idx = tid; idx < params.half_len; idx = idx + stride_tid) {
        let i0 = idx << 1u;
        let i1 = i0 + 1u;

        let f0 = v_src[i0];
        let f1 = v_src[i1];
        v_dst[idx] = f0 ^ mul_r_lut(f1 ^ f0);

        let g0 = b_src[i0];
        let g1 = b_src[i1];
        b_dst[idx] = g0 ^ mul_r_lut(g1 ^ g0);
    }
}

@compute @workgroup_size(128)
fn fold_and_sumcheck_round_reduce_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let lid = local_id.x;
    let tid = linear_wg * 128u + lid;
    let stride_tid = params.grid_x * num_wg.y * 128u;

    populate_r_lut(lid, params.challenge);
    workgroupBarrier();

    var acc0_lo = ZERO;
    var acc0_hi = ZERO;
    var acc1_lo = ZERO;
    var acc1_hi = ZERO;
    var acc2_lo = ZERO;
    var acc2_hi = ZERO;

    for (var pair_idx = tid; pair_idx < params.half_len; pair_idx = pair_idx + stride_tid) {
        let s0 = pair_idx << 2u;
        let o0 = pair_idx << 1u;

        let v0 = v_src[s0];
        let v1 = v_src[s0 + 1u];
        let f0 = v0 ^ mul_r_lut(v1 ^ v0);

        let v2 = v_src[s0 + 2u];
        let v3 = v_src[s0 + 3u];
        let f1 = v2 ^ mul_r_lut(v3 ^ v2);

        v_dst[o0] = f0;
        v_dst[o0 + 1u] = f1;

        let b0 = b_src[s0];
        let b1 = b_src[s0 + 1u];
        let g0 = b0 ^ mul_r_lut(b1 ^ b0);

        let b2 = b_src[s0 + 2u];
        let b3 = b_src[s0 + 3u];
        let g1 = b2 ^ mul_r_lut(b3 ^ b2);

        b_dst[o0] = g0;
        b_dst[o0 + 1u] = g1;

        let p0 = gf128_mul_raw(f0, g0);
        acc0_lo ^= p0.lo;
        acc0_hi ^= p0.hi;

        let p1 = gf128_mul_raw(f1, g1);
        acc1_lo ^= p1.lo;
        acc1_hi ^= p1.hi;

        let p2 = gf128_mul_raw(f1 ^ f0, g1 ^ g0);
        acc2_lo ^= p2.lo;
        acc2_hi ^= p2.hi;
    }

    var s0 = gf128_reduce_256(U256(acc0_lo, acc0_hi));
    var s1 = gf128_reduce_256(U256(acc1_lo, acc1_hi));
    var s2 = gf128_reduce_256(U256(acc2_lo, acc2_hi));
    sh_s0[lid] = s0;
    sh_s1[lid] = s1;
    sh_s2[lid] = s2;
    workgroupBarrier();

    // Unrolled register-cached tree reduction: halves shared-memory reads and
    // drops the redundant final barrier after stride == 1u.
    if (lid < 64u) {
        s0 ^= sh_s0[lid + 64u];
        s1 ^= sh_s1[lid + 64u];
        s2 ^= sh_s2[lid + 64u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 32u) {
        s0 ^= sh_s0[lid + 32u];
        s1 ^= sh_s1[lid + 32u];
        s2 ^= sh_s2[lid + 32u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 16u) {
        s0 ^= sh_s0[lid + 16u];
        s1 ^= sh_s1[lid + 16u];
        s2 ^= sh_s2[lid + 16u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 8u) {
        s0 ^= sh_s0[lid + 8u];
        s1 ^= sh_s1[lid + 8u];
        s2 ^= sh_s2[lid + 8u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 4u) {
        s0 ^= sh_s0[lid + 4u];
        s1 ^= sh_s1[lid + 4u];
        s2 ^= sh_s2[lid + 4u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();
    if (lid < 2u) {
        s0 ^= sh_s0[lid + 2u];
        s1 ^= sh_s1[lid + 2u];
        s2 ^= sh_s2[lid + 2u];
        sh_s0[lid] = s0;
        sh_s1[lid] = s1;
        sh_s2[lid] = s2;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let out_base = linear_wg * 3u;
        partials_out[out_base] = s0 ^ sh_s0[1u];
        partials_out[out_base + 1u] = s1 ^ sh_s1[1u];
        partials_out[out_base + 2u] = s2 ^ sh_s2[1u];
    }
}
