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

var<workgroup> sh_pref: array<vec4<u32>, 64>;
var<workgroup> sh_sks_lo: array<vec4<u32>, 512>;

@compute @workgroup_size(256)
fn induce_and_glue_basis_gf128(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let linear_wg = wg_id.y * num_wg.x + wg_id.x;
    let j_hi = linear_wg;
    let lid = local_id.x;
    let j = (j_hi << 8u) | lid;
    let is_active = j < params.basis_len;
    let lo_bits = min(params.log_dim, 8u);

    var sum = vec4<u32>(0u);

    for (var q_base: u32 = 0u; q_base < params.num_queries; q_base = q_base + 64u) {
        let tile_q = min(64u, params.num_queries - q_base);

        if (lid < tile_q) {
            let q = q_base + lid;
            var pref = alpha_pows[q];
            let base = q * params.log_dim;
            for (var bit: u32 = 8u; bit < params.log_dim; bit = bit + 1u) {
                if (((j_hi >> (bit - 8u)) & 1u) != 0u) {
                    pref = gf128_mul(pref, sks_x_lifted[base + bit]);
                }
            }
            sh_pref[lid] = pref;
        }

        let lo_total = tile_q * lo_bits;
        let idx0 = lid;
        if (idx0 < lo_total) {
            let qi = idx0 / lo_bits;
            let b = idx0 - qi * lo_bits;
            sh_sks_lo[qi * 8u + b] = sks_x_lifted[(q_base + qi) * params.log_dim + b];
        }
        let idx1 = lid + 256u;
        if (idx1 < lo_total) {
            let qi = idx1 / lo_bits;
            let b = idx1 - qi * lo_bits;
            sh_sks_lo[qi * 8u + b] = sks_x_lifted[(q_base + qi) * params.log_dim + b];
        }

        workgroupBarrier();

        if (is_active) {
            for (var qi: u32 = 0u; qi < tile_q; qi = qi + 1u) {
                var term = sh_pref[qi];
                let lo_base = qi * 8u;
                for (var b: u32 = 0u; b < lo_bits; b = b + 1u) {
                    if (((lid >> b) & 1u) != 0u) {
                        term = gf128_mul(term, sh_sks_lo[lo_base + b]);
                    }
                }
                sum ^= term;
            }
        }

        workgroupBarrier();
    }

    if (is_active) {
        if (params.glue_mode == 0u) {
            basis[j] = sum;
        } else {
            basis[j] = basis[j] ^ gf128_mul(params.beta, sum);
        }
    }
}
