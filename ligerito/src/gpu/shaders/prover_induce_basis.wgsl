// GPU-resident Ligero basis induction and gluing over GF(2^128).
// Concatenated after `binary_field.wgsl`.
//
// For each index `j` in `0..basis_len`:
//   b[j] = Σ_{q=0..num_queries} alpha_pows[q] * Π_{bit b of j} sks_x_lifted[q * log_dim + b]
// If `glue_mode == 0`: `basis[j] = b[j]`
// If `glue_mode == 1`: `basis[j] = basis[j] ^ gf128_mul(beta, b[j])`

struct InduceParams {
    basis_len: u32,
    log_dim: u32,
    num_queries: u32,
    glue_mode: u32,
    beta: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> sks_x_lifted: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> alpha_pows: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> basis: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> params: InduceParams;

@compute @workgroup_size(256)
fn induce_and_glue_basis_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let j = linear_wg * 256u + local_id.x;
    if (j >= params.basis_len) {
        return;
    }

    var sum = vec4<u32>(0u);
    for (var q: u32 = 0u; q < params.num_queries; q = q + 1u) {
        var term = alpha_pows[q];
        let base = q * params.log_dim;
        for (var bit: u32 = 0u; bit < params.log_dim; bit = bit + 1u) {
            if (((j >> bit) & 1u) != 0u) {
                term = gf128_mul(term, sks_x_lifted[base + bit]);
            }
        }
        sum ^= term;
    }

    if (params.glue_mode == 0u) {
        basis[j] = sum;
    } else {
        basis[j] = basis[j] ^ gf128_mul(params.beta, sum);
    }
}
