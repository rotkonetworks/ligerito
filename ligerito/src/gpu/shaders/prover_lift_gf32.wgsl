// Partial evaluation + GF(2^32) -> GF(2^128) field embedding on GPU.
// Concatenated after `binary_field.wgsl`.
//
// Computes `out_v[row] = Σ_{c=0..num_cols} embed(raw_poly[row * num_cols + c]) * eq_table[c]`
// where `embed_lut` holds the 4 x 256 byte-lookup table for `BinaryElem128::from(BinaryElem32)`.

struct LiftParams {
    num_rows: u32,
    num_cols: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> raw_poly: array<u32>;
@group(0) @binding(1) var<storage, read> eq_table: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> embed_lut: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> out_v: array<vec4<u32>>;
@group(0) @binding(4) var<uniform> params: LiftParams;

fn embed_gf32_to_gf128(v: u32) -> vec4<u32> {
    return embed_lut[v & 0xffu]
        ^ embed_lut[256u + ((v >> 8u) & 0xffu)]
        ^ embed_lut[512u + ((v >> 16u) & 0xffu)]
        ^ embed_lut[768u + ((v >> 24u) & 0xffu)];
}

@compute @workgroup_size(256)
fn partial_eval_lift_gf32_to_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let row = linear_wg * 256u + local_id.x;
    if (row >= params.num_rows) {
        return;
    }

    let base = row * params.num_cols;
    var acc = vec4<u32>(0u);
    for (var c: u32 = 0u; c < params.num_cols; c = c + 1u) {
        let lifted = embed_gf32_to_gf128(raw_poly[base + c]);
        acc ^= gf128_mul(lifted, eq_table[c]);
    }
    out_v[row] = acc;
}
