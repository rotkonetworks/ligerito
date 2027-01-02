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

var<workgroup> sh_eq: array<vec4<u32>, 256>;

@compute @workgroup_size(256)
fn partial_eval_lift_gf128_to_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let row = linear_wg * 256u + local_id.x;
    let is_active = row < params.num_rows;
    let base = row * params.num_cols;

    var acc_lo = vec4<u32>(0u);
    var acc_hi = vec4<u32>(0u);

    for (var tile_start: u32 = 0u; tile_start < params.num_cols; tile_start = tile_start + 256u) {
        let tile_len = min(256u, params.num_cols - tile_start);
        if (local_id.x < tile_len) {
            sh_eq[local_id.x] = eq_table[tile_start + local_id.x];
        }
        workgroupBarrier();

        if (is_active) {
            let tile_base = base + tile_start;
            for (var t: u32 = 0u; t < tile_len; t = t + 1u) {
                let p = gf128_mul_raw(raw_poly[tile_base + t], sh_eq[t]);
                acc_lo ^= p.lo;
                acc_hi ^= p.hi;
            }
        }
        workgroupBarrier();
    }

    if (is_active) {
        out_v[row] = gf128_reduce_256(U256(acc_lo, acc_hi));
    }
}
