// Materialize folded (p0, p1) GF(2^128) matrices directly in GPU memory from
// packed `nib16` column nibbles and 16-entry lookup tables `t_p0` / `t_p1`.
// Covers:
//   mode = 0u: Layer `r1 - 1` Round 2 (`split_interleaved_16`)
//   mode = 1u: Layer `r1 - 2` Round 1 (`split_paired_16`)
//   mode = 2u: Layer `r1 - 3` Round 0 (`split_quad_16`)
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: 4 * 16 * 16 = 1024 bytes.

struct MaterializeParams {
    l2: u32,
    rem_rows: u32,
    grid_x: u32,
    mode: u32,
    one_m: vec4<u32>,
    r_fold: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> nib16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> t_p0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> t_p1: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> p0_out: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> p1_out: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> params: MaterializeParams;

var<workgroup> sh_a0: array<vec4<u32>, 16>;
var<workgroup> sh_a1: array<vec4<u32>, 16>;
var<workgroup> sh_b0: array<vec4<u32>, 16>;
var<workgroup> sh_b1: array<vec4<u32>, 16>;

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

@compute @workgroup_size(64)
fn gkr_materialize_t16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    let in_bounds = br < params.rem_rows;
    let lid = local_id.x;
    if (in_bounds) {
        let slot = lid >> 4u;
        let k = lid & 15u;
        let is_odd = (slot & 1u) != 0u;
        let is_p1 = (slot & 2u) != 0u;
        let base = (((br << 1u) + (slot & 1u)) << 4u) | k;
        let factor = select(params.one_m, params.r_fold, is_odd);
        var raw: vec4<u32>;
        if (is_p1) {
            raw = t_p1[base];
        } else {
            raw = t_p0[base];
        }
        let val = gf128_mul(factor, raw);
        switch (slot) {
            case 0u: { sh_a0[k] = val; }
            case 1u: { sh_a1[k] = val; }
            case 2u: { sh_b0[k] = val; }
            default: { sh_b1[k] = val; }
        }
    }
    workgroupBarrier();

    if (in_bounds) {
        let l2 = params.l2;
        let mode = params.mode;
        let row_base = br * l2;
        if ((l2 & 1u) == 0u) {
            let half_l2 = l2 >> 1u;
            let pair_base = row_base >> 1u;
            var p = lid;
            while (p + 64u < half_l2) {
                let p1 = p + 64u;
                // 2x software-pipelined unroll: issue both packed reads ahead of LUT lookups.
                let word0 = nib16_packed[pair_base + p];
                let word1 = nib16_packed[pair_base + p1];

                let out0 = row_base + (p << 1u);
                let sp00 = split_nib16(word0 & 0xFFFFu, mode);
                let sp01 = split_nib16(word0 >> 16u, mode);
                p0_out[out0] = sh_a0[sp00.x] ^ sh_a1[sp00.z];
                p1_out[out0] = sh_b0[sp00.y] ^ sh_b1[sp00.w];
                p0_out[out0 + 1u] = sh_a0[sp01.x] ^ sh_a1[sp01.z];
                p1_out[out0 + 1u] = sh_b0[sp01.y] ^ sh_b1[sp01.w];

                let out1 = row_base + (p1 << 1u);
                let sp10 = split_nib16(word1 & 0xFFFFu, mode);
                let sp11 = split_nib16(word1 >> 16u, mode);
                p0_out[out1] = sh_a0[sp10.x] ^ sh_a1[sp10.z];
                p1_out[out1] = sh_b0[sp10.y] ^ sh_b1[sp10.w];
                p0_out[out1 + 1u] = sh_a0[sp11.x] ^ sh_a1[sp11.z];
                p1_out[out1 + 1u] = sh_b0[sp11.y] ^ sh_b1[sp11.w];

                p += 128u;
            }
            if (p < half_l2) {
                let word = nib16_packed[pair_base + p];
                let out0 = row_base + (p << 1u);
                let sp0 = split_nib16(word & 0xFFFFu, mode);
                let sp1 = split_nib16(word >> 16u, mode);
                p0_out[out0] = sh_a0[sp0.x] ^ sh_a1[sp0.z];
                p1_out[out0] = sh_b0[sp0.y] ^ sh_b1[sp0.w];
                p0_out[out0 + 1u] = sh_a0[sp1.x] ^ sh_a1[sp1.z];
                p1_out[out0 + 1u] = sh_b0[sp1.y] ^ sh_b1[sp1.w];
            }
        } else {
            var c = lid;
            while (c < l2) {
                let idx = row_base + c;
                let sp = split_nib16(read_nib16(idx), mode);
                p0_out[idx] = sh_a0[sp.x] ^ sh_a1[sp.z];
                p1_out[idx] = sh_b0[sp.y] ^ sh_b1[sp.w];
                c += 64u;
            }
        }
    }
}
