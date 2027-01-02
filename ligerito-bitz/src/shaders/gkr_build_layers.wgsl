// GPU-resident bucketed GKR layer construction directly from `(nib16_packed, y)`.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Entry 1 (`gkr_build_layer_start`): builds `layers_data[r1 - 3]` directly from
//   already-uploaded `(nib16_packed, y)` using a 256-entry workgroup shared-memory LUT
//   (when `l2 >= 256`, zero `gf128_mul`s in the `O(l2)` column loop). Trailing inactive
//   rows (`active_rows <= b < needed_rows`) are filled with `ONE`.
// Entry 2 (`gkr_reduce_layer`): pairwise row multiplication reducing `layers_data[k + 1]`
//   into `layers_data[k]` (`out[b, c] = prev[2*b, c] * prev[2*b + 1, c]`) for active rows
//   and filling trailing padding rows (`active_rows <= b < needed_rows`) with `ONE`.
//
// Workgroup shared memory (Entry 1): (16 + 16 + 256) * 16 = 4608 bytes.

struct BuildLayerParams {
    l2: u32,
    active_rows: u32,
    needed_rows: u32,
    grid_x: u32,
}

@group(0) @binding(0) var<storage, read> nib16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> y_or_prev: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out_layer: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> params: BuildLayerParams;

var<workgroup> sh_lo: array<vec4<u32>, 16>;
var<workgroup> sh_hi: array<vec4<u32>, 16>;
var<workgroup> sh_oct: array<vec4<u32>, 256>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

@compute @workgroup_size(128)
fn gkr_build_layer_start(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let b = wg_id.y * params.grid_x + wg_id.x;
    if (b >= params.needed_rows) {
        return;
    }
    let lid = local_id.x;
    let l2 = params.l2;
    let row_base = b * l2;

    if (b >= params.active_rows) {
        var c = lid;
        while (c + 384u < l2) {
            out_layer[row_base + c] = ONE;
            out_layer[row_base + c + 128u] = ONE;
            out_layer[row_base + c + 256u] = ONE;
            out_layer[row_base + c + 384u] = ONE;
            c += 512u;
        }
        while (c < l2) {
            out_layer[row_base + c] = ONE;
            c += 128u;
        }
        return;
    }

    // Parallelize sh_lo (lid 0..15) and sh_hi (lid 16..31) across 32 threads (1 wave)
    // and skip trivial multiplication by ONE on the first set bit.
    if (lid < 32u) {
        let k = lid & 15u;
        let y_off = b * 8u + select(0u, 4u, lid >= 16u);
        var v = ONE;
        var has_v = false;
        if ((k & 1u) != 0u) {
            v = y_or_prev[y_off + 0u];
            has_v = true;
        }
        if ((k & 2u) != 0u) {
            let y1 = y_or_prev[y_off + 1u];
            if (has_v) { v = gf128_mul(v, y1); } else { v = y1; has_v = true; }
        }
        if ((k & 4u) != 0u) {
            let y2 = y_or_prev[y_off + 2u];
            if (has_v) { v = gf128_mul(v, y2); } else { v = y2; has_v = true; }
        }
        if ((k & 8u) != 0u) {
            let y3 = y_or_prev[y_off + 3u];
            if (has_v) { v = gf128_mul(v, y3); } else { v = y3; }
        }
        if (lid < 16u) {
            sh_lo[k] = v;
        } else {
            sh_hi[k] = v;
        }
    }
    workgroupBarrier();

    let nib_g = b >> 1u;
    let nib_shift = (b & 1u) * 8u;
    let nib_base = nib_g * l2;

    if (l2 >= 256u) {
        // Hoist lo_val since lid and lid + 128 share the same low nibble (lid & 0xFu).
        let lo_idx = lid & 0xFu;
        let lo_val = sh_lo[lo_idx];
        let hi0 = lid >> 4u;
        let hi1 = (lid + 128u) >> 4u;
        var v0 = sh_hi[hi0];
        if (lo_idx != 0u) {
            if (hi0 == 0u) {
                v0 = lo_val;
            } else {
                v0 = gf128_mul(lo_val, v0);
            }
        }
        sh_oct[lid] = v0;
        let v1 = sh_hi[hi1];
        if (lo_idx == 0u) {
            sh_oct[lid + 128u] = v1;
        } else {
            sh_oct[lid + 128u] = gf128_mul(lo_val, v1);
        }
        workgroupBarrier();

        if ((l2 & 1u) == 0u) {
            let half_l2 = l2 >> 1u;
            let pair_base = nib_base >> 1u;
            let nib_shift_hi = 16u + nib_shift;
            var p = lid;
            while (p + 128u < half_l2) {
                let p1 = p + 128u;
                let word0 = nib16_packed[pair_base + p];
                let word1 = nib16_packed[pair_base + p1];
                let b00 = (word0 >> nib_shift) & 0xFFu;
                let b01 = (word0 >> nib_shift_hi) & 0xFFu;
                let b10 = (word1 >> nib_shift) & 0xFFu;
                let b11 = (word1 >> nib_shift_hi) & 0xFFu;
                let v00 = sh_oct[b00];
                let v01 = sh_oct[b01];
                let v10 = sh_oct[b10];
                let v11 = sh_oct[b11];
                let c0 = p << 1u;
                let c1 = p1 << 1u;
                out_layer[row_base + c0] = v00;
                out_layer[row_base + (c0 | 1u)] = v01;
                out_layer[row_base + c1] = v10;
                out_layer[row_base + (c1 | 1u)] = v11;
                p += 256u;
            }
            if (p < half_l2) {
                let word = nib16_packed[pair_base + p];
                let b0 = (word >> nib_shift) & 0xFFu;
                let b1 = (word >> nib_shift_hi) & 0xFFu;
                let c0 = p << 1u;
                out_layer[row_base + c0] = sh_oct[b0];
                out_layer[row_base + (c0 | 1u)] = sh_oct[b1];
            }
        } else {
            var c = lid;
            while (c < l2) {
                let byte_val = (read_nib16(nib_base + c) >> nib_shift) & 0xFFu;
                out_layer[row_base + c] = sh_oct[byte_val];
                c += 128u;
            }
        }
    } else {
        var c = lid;
        while (c < l2) {
            let byte_val = (read_nib16(nib_base + c) >> nib_shift) & 0xFFu;
            out_layer[row_base + c] = gf128_mul(sh_lo[byte_val & 0xFu], sh_hi[byte_val >> 4u]);
            c += 128u;
        }
    }
}

@compute @workgroup_size(128)
fn gkr_reduce_layer(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * params.grid_x + wg_id.x;
    let idx = linear_wg * 128u + local_id.x;
    let l2 = params.l2;
    let total = params.needed_rows * l2;
    if (idx >= total) {
        return;
    }
    var b: u32;
    var c: u32;
    if ((l2 & (l2 - 1u)) == 0u) {
        let shift = countTrailingZeros(l2);
        b = idx >> shift;
        c = idx & (l2 - 1u);
    } else {
        b = idx / l2;
        c = idx - b * l2;
    }
    if (b >= params.active_rows) {
        out_layer[idx] = ONE;
        return;
    }
    let prev_base = (b << 1u) * l2 + c;
    let r0 = y_or_prev[prev_base];
    let r1 = y_or_prev[prev_base + l2];
    out_layer[idx] = gf128_mul(r0, r1);
}
