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
    if (br >= params.eval_rows) {
        return;
    }
    let lid = local_id.x;
    let l2 = params.l2;
    let row0 = 2u * br;
    let row1 = 2u * br + 1u;
    let has_row1 = row1 < params.mat_rows;

    // Populate all 8 x 16 LUT entries in parallel across all 128 threads (1 gf128_mul per thread).
    let slot = lid >> 4u;
    let k = lid & 15u;
    let is_row1 = (slot & 4u) != 0u;
    if (!is_row1 || has_row1) {
        let r = select(row0, row1, is_row1);
        let is_odd = (slot & 1u) != 0u;
        let is_p1 = (slot & 2u) != 0u;
        let base = (2u * r + select(0u, 1u, is_odd)) * 16u + k;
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
    workgroupBarrier();

    let base_row0 = row0 * l2;
    let base_row1 = row1 * l2;

    var acc0 = U256(ZERO, ZERO);
    var acc2 = U256(ZERO, ZERO);
    var c = lid;
    while (c < l2) {
        let idx0 = base_row0 + c;
        let sp0 = split_nib16(read_nib16(idx0), params.mode);
        let a0 = sh_a0_0[sp0.x] ^ sh_a1_0[sp0.z];
        let b0 = sh_b0_0[sp0.y] ^ sh_b1_0[sp0.w];
        p0_out[idx0] = a0;
        p1_out[idx0] = b0;

        var a1 = ONE;
        var b1 = ONE;
        if (has_row1) {
            let idx1 = base_row1 + c;
            let sp1 = split_nib16(read_nib16(idx1), params.mode);
            a1 = sh_a0_1[sp1.x] ^ sh_a1_1[sp1.z];
            b1 = sh_b0_1[sp1.y] ^ sh_b1_1[sp1.w];
            p0_out[idx1] = a1;
            p1_out[idx1] = b1;
        }

        let ec = eq_c[c];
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
