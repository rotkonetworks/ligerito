// Fused GKR `t16` materialization + first `b`-round sumcheck evaluation in ONE compute dispatch.
// Materializes row-pair `(row0 = 2*br, row1 = 2*br + 1)` from packed `nib16` column nibbles
// and 16-entry lookup tables `t_p0` / `t_p1` into `(p0_out, p1_out)` (for subsequent folds)
// AND immediately accumulates `[t0, t_inf]` per output row-pair `br` against `eq_c` and
// `eq_b_rest[br]` directly in `U256` registers, eliminating the VRAM round-trip.
//
// Covers:
//   mode = 0u: Layer `r1 - 1` Round 2 (`split_interleaved_16`)
//   mode = 1u: Layer `r1 - 2` Round 1 (`split_paired_16`)
//   mode = 2u: Layer `r1 - 3` Round 0 (`split_quad_16`)
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: 8 * 16 * 16 + 2 * 128 * 16 = 6144 bytes.

struct MatAndEvalBParams {
    l2: u32,
    mat_rows: u32,
    eval_rows: u32,
    grid_x: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    one_m: vec4<u32>,
    r_fold: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> nib16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> t_p0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> t_p1: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> p0_out: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> p1_out: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> eq_c: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> eq_b_rest: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(8) var<uniform> params: MatAndEvalBParams;

var<workgroup> sh_a0_0: array<vec4<u32>, 16>;
var<workgroup> sh_a1_0: array<vec4<u32>, 16>;
var<workgroup> sh_b0_0: array<vec4<u32>, 16>;
var<workgroup> sh_b1_0: array<vec4<u32>, 16>;
var<workgroup> sh_a0_1: array<vec4<u32>, 16>;
var<workgroup> sh_a1_1: array<vec4<u32>, 16>;
var<workgroup> sh_b0_1: array<vec4<u32>, 16>;
var<workgroup> sh_b1_1: array<vec4<u32>, 16>;
var<workgroup> sh_s0: array<vec4<u32>, 128>;
var<workgroup> sh_s2: array<vec4<u32>, 128>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn extract_even_nibble(b: u32) -> u32 {
    return (b & 0x01u)
        | ((b & 0x04u) >> 1u)
        | ((b & 0x10u) >> 2u)
        | ((b & 0x40u) >> 3u);
}

fn split_nib16(w: u32, mode: u32) -> vec4<u32> {
    if (mode == 0u) {
        let lo = w & 0xFFu;
        let hi = (w >> 8u) & 0xFFu;
        return vec4<u32>(
            extract_even_nibble(lo),
            extract_even_nibble(lo >> 1u),
            extract_even_nibble(hi),
            extract_even_nibble(hi >> 1u),
        );
    } else if (mode == 1u) {
        let lo = w & 0xFFu;
        let hi = (w >> 8u) & 0xFFu;
        return vec4<u32>(
            (lo & 0x03u) | ((lo >> 2u) & 0x0Cu),
            ((lo >> 2u) & 0x03u) | ((lo >> 4u) & 0x0Cu),
            (hi & 0x03u) | ((hi >> 2u) & 0x0Cu),
            ((hi >> 2u) & 0x03u) | ((hi >> 4u) & 0x0Cu),
        );
    } else {
        return vec4<u32>(
            w & 0x0Fu,
            (w >> 4u) & 0x0Fu,
            (w >> 8u) & 0x0Fu,
            (w >> 12u) & 0x0Fu,
        );
    }
}

@compute @workgroup_size(128)
fn gkr_mat_and_eval_b(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    let in_bounds = br < params.eval_rows;
    let lid = local_id.x;
    let l2 = params.l2;
    let row0 = 2u * br;
    let row1 = 2u * br + 1u;
    let has_row1 = in_bounds && (row1 < params.mat_rows);

    // Populate all 8 x 16 LUT entries in parallel across all 128 threads (1 gf128_mul per thread).
    if (in_bounds) {
        let slot = lid >> 4u;
        let k = lid & 15u;
        let is_row1 = (slot & 4u) != 0u;
        if (!is_row1 || has_row1) {
            let r = select(row0, row1, is_row1);
            let is_odd = (slot & 1u) != 0u;
            let is_p1 = (slot & 2u) != 0u;
            let base = (((r << 1u) + (slot & 1u)) << 4u) | k;
            let factor = select(params.one_m, params.r_fold, is_odd);
            var raw: vec4<u32>;
            if (is_p1) {
                raw = t_p1[base];
            } else {
                raw = t_p0[base];
            }
            let val = gf128_mul(factor, raw);
            switch (slot) {
                case 0u: { sh_a0_0[k] = val; }
                case 1u: { sh_a1_0[k] = val; }
                case 2u: { sh_b0_0[k] = val; }
                case 3u: { sh_b1_0[k] = val; }
                case 4u: { sh_a0_1[k] = val; }
                case 5u: { sh_a1_1[k] = val; }
                case 6u: { sh_b0_1[k] = val; }
                default: { sh_b1_1[k] = val; }
            }
        }
    }
    workgroupBarrier();

    var acc0 = U256(ZERO, ZERO);
    var acc2 = U256(ZERO, ZERO);
    if (in_bounds) {
        let mode = params.mode;
        let base_row0 = row0 * l2;
        let base_row1 = row1 * l2;

        if ((l2 & 1u) == 0u) {
            // Paired u32 nib16_packed reads halve global transactions when l2 is even.
            let half_l2 = l2 >> 1u;
            let pair_base0 = base_row0 >> 1u;
            let pair_base1 = base_row1 >> 1u;
            var p = lid;
            while (p < half_l2) {
                let c0 = p << 1u;
                let c1 = c0 | 1u;
                let word0 = nib16_packed[pair_base0 + p];
                let nib0_0 = word0 & 0xFFFFu;
                let nib0_1 = word0 >> 16u;
                let ec0 = eq_c[c0];
                let ec1 = eq_c[c1];

                var a1_0 = ONE;
                var b1_0 = ONE;
                var a1_1 = ONE;
                var b1_1 = ONE;
                if (has_row1) {
                    let word1 = nib16_packed[pair_base1 + p];
                    let nib1_0 = word1 & 0xFFFFu;
                    let nib1_1 = word1 >> 16u;
                    let out1_0 = base_row1 + c0;
                    let sp1_0 = split_nib16(nib1_0, mode);
                    a1_0 = sh_a0_1[sp1_0.x] ^ sh_a1_1[sp1_0.z];
                    b1_0 = sh_b0_1[sp1_0.y] ^ sh_b1_1[sp1_0.w];
                    p0_out[out1_0] = a1_0;
                    p1_out[out1_0] = b1_0;

                    let sp1_1 = split_nib16(nib1_1, mode);
                    a1_1 = sh_a0_1[sp1_1.x] ^ sh_a1_1[sp1_1.z];
                    b1_1 = sh_b0_1[sp1_1.y] ^ sh_b1_1[sp1_1.w];
                    p0_out[out1_0 + 1u] = a1_1;
                    p1_out[out1_0 + 1u] = b1_1;
                }

                let out0_0 = base_row0 + c0;
                let sp0_0 = split_nib16(nib0_0, mode);
                let a0_0 = sh_a0_0[sp0_0.x] ^ sh_a1_0[sp0_0.z];
                let b0_0 = sh_b0_0[sp0_0.y] ^ sh_b1_0[sp0_0.w];
                p0_out[out0_0] = a0_0;
                p1_out[out0_0] = b0_0;

                let da0 = a0_0 ^ a1_0;
                let db0 = b0_0 ^ b1_0;
                let q0_0 = gf128_mul_raw(gf128_mul(ec0, a0_0), b0_0);
                acc0.lo ^= q0_0.lo;
                acc0.hi ^= q0_0.hi;
                let q2_0 = gf128_mul_raw(gf128_mul(ec0, da0), db0);
                acc2.lo ^= q2_0.lo;
                acc2.hi ^= q2_0.hi;

                let sp0_1 = split_nib16(nib0_1, mode);
                let a0_1 = sh_a0_0[sp0_1.x] ^ sh_a1_0[sp0_1.z];
                let b0_1 = sh_b0_0[sp0_1.y] ^ sh_b1_0[sp0_1.w];
                p0_out[out0_0 + 1u] = a0_1;
                p1_out[out0_0 + 1u] = b0_1;

                let da1 = a0_1 ^ a1_1;
                let db1 = b0_1 ^ b1_1;
                let q0_1 = gf128_mul_raw(gf128_mul(ec1, a0_1), b0_1);
                acc0.lo ^= q0_1.lo;
                acc0.hi ^= q0_1.hi;
                let q2_1 = gf128_mul_raw(gf128_mul(ec1, da1), db1);
                acc2.lo ^= q2_1.lo;
                acc2.hi ^= q2_1.hi;

                p += 128u;
            }
        } else {
            var c = lid;
            while (c + 128u < l2) {
                let c1 = c + 128u;
                let idx0_0 = base_row0 + c;
                let idx0_1 = base_row0 + c1;

                // 2x software-pipelined unroll: issue nib16 + eq_c loads for c and c + 128u ahead of GF(2^128) math.
                let nib0_0 = read_nib16(idx0_0);
                let nib0_1 = read_nib16(idx0_1);
                let ec0 = eq_c[c];
                let ec1 = eq_c[c1];

                var a1_0 = ONE;
                var b1_0 = ONE;
                var a1_1 = ONE;
                var b1_1 = ONE;
                if (has_row1) {
                    let idx1_0 = base_row1 + c;
                    let idx1_1 = base_row1 + c1;
                    let nib1_0 = read_nib16(idx1_0);
                    let nib1_1 = read_nib16(idx1_1);

                    let sp1_0 = split_nib16(nib1_0, mode);
                    a1_0 = sh_a0_1[sp1_0.x] ^ sh_a1_1[sp1_0.z];
                    b1_0 = sh_b0_1[sp1_0.y] ^ sh_b1_1[sp1_0.w];
                    p0_out[idx1_0] = a1_0;
                    p1_out[idx1_0] = b1_0;

                    let sp1_1 = split_nib16(nib1_1, mode);
                    a1_1 = sh_a0_1[sp1_1.x] ^ sh_a1_1[sp1_1.z];
                    b1_1 = sh_b0_1[sp1_1.y] ^ sh_b1_1[sp1_1.w];
                    p0_out[idx1_1] = a1_1;
                    p1_out[idx1_1] = b1_1;
                }

                let sp0_0 = split_nib16(nib0_0, mode);
                let a0_0 = sh_a0_0[sp0_0.x] ^ sh_a1_0[sp0_0.z];
                let b0_0 = sh_b0_0[sp0_0.y] ^ sh_b1_0[sp0_0.w];
                p0_out[idx0_0] = a0_0;
                p1_out[idx0_0] = b0_0;

                let da0 = a0_0 ^ a1_0;
                let db0 = b0_0 ^ b1_0;
                let q0_0 = gf128_mul_raw(gf128_mul(ec0, a0_0), b0_0);
                acc0.lo ^= q0_0.lo;
                acc0.hi ^= q0_0.hi;
                let q2_0 = gf128_mul_raw(gf128_mul(ec0, da0), db0);
                acc2.lo ^= q2_0.lo;
                acc2.hi ^= q2_0.hi;

                let sp0_1 = split_nib16(nib0_1, mode);
                let a0_1 = sh_a0_0[sp0_1.x] ^ sh_a1_0[sp0_1.z];
                let b0_1 = sh_b0_0[sp0_1.y] ^ sh_b1_0[sp0_1.w];
                p0_out[idx0_1] = a0_1;
                p1_out[idx0_1] = b0_1;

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
                let idx0 = base_row0 + c;
                let sp0 = split_nib16(read_nib16(idx0), mode);
                let a0 = sh_a0_0[sp0.x] ^ sh_a1_0[sp0.z];
                let b0 = sh_b0_0[sp0.y] ^ sh_b1_0[sp0.w];
                p0_out[idx0] = a0;
                p1_out[idx0] = b0;

                var a1 = ONE;
                var b1 = ONE;
                if (has_row1) {
                    let idx1 = base_row1 + c;
                    let sp1 = split_nib16(read_nib16(idx1), mode);
                    a1 = sh_a0_1[sp1.x] ^ sh_a1_1[sp1.z];
                    b1 = sh_b0_1[sp1.y] ^ sh_b1_1[sp1.w];
                    p0_out[idx1] = a1;
                    p1_out[idx1] = b1;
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
