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

// Total workgroup storage:
//   sh_pref[16]    =   256 B
//   sh_sks_lo[128] = 2,048 B
//   sh_lo4[256]    = 4,096 B
//   sh_hi4[256]    = 4,096 B
//   Total          = 10,496 B <= 16,384 B (WebGPU default maxComputeWorkgroupStorageSize).
var<workgroup> sh_pref: array<vec4<u32>, 16>;
var<workgroup> sh_sks_lo: array<vec4<u32>, 128>;
var<workgroup> sh_lo4: array<vec4<u32>, 256>;
var<workgroup> sh_hi4: array<vec4<u32>, 256>;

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
    let log_dim = params.log_dim;
    let num_queries = params.num_queries;
    let lo_bits = min(log_dim, 8u);
    let lo_bits_a = min(lo_bits, 4u);
    let lo4 = lid & 0xFu;
    let hi4 = lid >> 4u;

    // Thread mapping for precomputing 4-bit subset products across 16 queries x 16 masks
    let qi_tbl = lid >> 4u;
    let mask_tbl = lid & 0xFu;

    // Thread mapping for division-free coalesced loading of sh_sks_lo (16 queries x 8 bits)
    let qi_load = lid >> 3u;
    let b_load = lid & 7u;

    var acc_lo = ZERO;
    var acc_hi = ZERO;

    for (var q_base: u32 = 0u; q_base < num_queries; q_base = q_base + 16u) {
        let tile_q = min(16u, num_queries - q_base);

        // 1. Precompute high-bit prefix product for each query in the tile
        if (lid < tile_q) {
            let q = q_base + lid;
            var pref = alpha_pows[q];
            let base = q * log_dim;
            for (var bit: u32 = 8u; bit < log_dim; bit = bit + 1u) {
                if (((j_hi >> (bit - 8u)) & 1u) != 0u) {
                    pref = gf128_mul(pref, sks_x_lifted[base + bit]);
                }
            }
            sh_pref[lid] = pref;
        }

        // 2. Division-free coalesced load of low 8 bits per query
        if (qi_load < tile_q && b_load < lo_bits) {
            sh_sks_lo[lid] = sks_x_lifted[(q_base + qi_load) * log_dim + b_load];
        }

        workgroupBarrier();

        // 3. Cooperatively build 4-bit low (with prefix folded in) and high subset tables
        //    so each thread only needs 1 unreduced GF(2^128) multiply per query.
        if (qi_tbl < tile_q) {
            let sks_base = qi_tbl << 3u;
            var p_lo = sh_pref[qi_tbl];
            for (var b: u32 = 0u; b < lo_bits_a; b = b + 1u) {
                if (((mask_tbl >> b) & 1u) != 0u) {
                    p_lo = gf128_mul(p_lo, sh_sks_lo[sks_base + b]);
                }
            }
            sh_lo4[lid] = p_lo;

            var p_hi = ONE;
            for (var b: u32 = 4u; b < lo_bits; b = b + 1u) {
                if (((mask_tbl >> (b - 4u)) & 1u) != 0u) {
                    p_hi = gf128_mul(p_hi, sh_sks_lo[sks_base + b]);
                }
            }
            sh_hi4[lid] = p_hi;
        }

        workgroupBarrier();

        // 4. Branchless unreduced U256 accumulation (1 mul per query per thread)
        if (is_active) {
            for (var qi: u32 = 0u; qi < tile_q; qi = qi + 1u) {
                let base4 = qi << 4u;
                let p = gf128_mul_raw(sh_lo4[base4 | lo4], sh_hi4[base4 | hi4]);
                acc_lo ^= p.lo;
                acc_hi ^= p.hi;
            }
        }

        if (q_base + 16u < num_queries) {
            workgroupBarrier();
        }
    }

    if (is_active) {
        let sum = gf128_reduce_256(U256(acc_lo, acc_hi));
        if (params.glue_mode == 0u) {
            basis[j] = sum;
        } else {
            basis[j] = basis[j] ^ gf128_mul(params.beta, sum);
        }
    }
}
