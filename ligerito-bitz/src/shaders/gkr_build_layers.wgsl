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
        while (c < l2) {
            out_layer[row_base + c] = ONE;
            c += 128u;
        }
        return;
    }

    if (lid < 16u) {
        let y_base = b * 8u;
        var v_lo = ONE;
        if ((lid & 1u) != 0u) { v_lo = gf128_mul(v_lo, y_or_prev[y_base + 0u]); }
        if ((lid & 2u) != 0u) { v_lo = gf128_mul(v_lo, y_or_prev[y_base + 1u]); }
        if ((lid & 4u) != 0u) { v_lo = gf128_mul(v_lo, y_or_prev[y_base + 2u]); }
        if ((lid & 8u) != 0u) { v_lo = gf128_mul(v_lo, y_or_prev[y_base + 3u]); }
        sh_lo[lid] = v_lo;

        var v_hi = ONE;
        if ((lid & 1u) != 0u) { v_hi = gf128_mul(v_hi, y_or_prev[y_base + 4u]); }
        if ((lid & 2u) != 0u) { v_hi = gf128_mul(v_hi, y_or_prev[y_base + 5u]); }
        if ((lid & 4u) != 0u) { v_hi = gf128_mul(v_hi, y_or_prev[y_base + 6u]); }
        if ((lid & 8u) != 0u) { v_hi = gf128_mul(v_hi, y_or_prev[y_base + 7u]); }
        sh_hi[lid] = v_hi;
    }
    workgroupBarrier();

    let nib_g = b >> 1u;
    let nib_shift = (b & 1u) * 8u;
    let nib_base = nib_g * l2;

    if (l2 >= 256u) {
        let idx0 = lid;
        let idx1 = lid + 128u;
        sh_oct[idx0] = gf128_mul(sh_lo[idx0 & 0xFu], sh_hi[idx0 >> 4u]);
        sh_oct[idx1] = gf128_mul(sh_lo[idx1 & 0xFu], sh_hi[idx1 >> 4u]);
        workgroupBarrier();

        var c = lid;
        while (c < l2) {
            let byte_val = (read_nib16(nib_base + c) >> nib_shift) & 0xFFu;
            out_layer[row_base + c] = sh_oct[byte_val];
            c += 128u;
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
    let b = idx / l2;
    let c = idx - b * l2;
    if (b >= params.active_rows) {
        out_layer[idx] = ONE;
        return;
    }
    let r0 = y_or_prev[(2u * b) * l2 + c];
    let r1 = y_or_prev[(2u * b + 1u) * l2 + c];
    out_layer[idx] = gf128_mul(r0, r1);
}
