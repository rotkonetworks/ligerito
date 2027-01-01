// Partial evaluation for GF(2^128) -> GF(2^128) on GPU.
// Concatenated after `binary_field.wgsl`.
//
// Computes `out_v[row] = Σ_{c=0..num_cols} raw_poly[row * num_cols + c] * eq_table[c]`.

struct LiftParams {
    num_rows: u32,
    num_cols: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read> raw_poly: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> eq_table: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out_v: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> params: LiftParams;

@compute @workgroup_size(256)
fn partial_eval_lift_gf128_to_gf128(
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
        acc ^= gf128_mul(raw_poly[base + c], eq_table[c]);
    }
    out_v[row] = acc;
}
