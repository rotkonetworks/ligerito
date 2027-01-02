//! Parallel Sumcheck - V2 (Scalable to n=20+)
//!
//! This version eliminates massive buffer allocations by only computing
//! contributions on GPU, then reducing on CPU.
//!
//! Memory usage: O(num_queries) instead of O(num_queries × 2^n)
//! - n=20: 2.4 KB instead of 2.4 GB
//! - n=24: 2.4 KB instead of 38 GB
//!
//! Algorithm:
//! 1. GPU: Compute dot products in parallel (148 queries)
//! 2. GPU: Scale by alpha^i → contributions
//! 3. CPU: Accumulate contributions into basis_poly
//!
//! This works for ANY scale (n=20, n=24, n=28, etc.)

// Import binary field operations
// (Concatenated at compile time)

//
// Sumcheck Parameters
//

struct SumcheckParams {
    n: u32,                  // log size of basis polynomial
    num_queries: u32,        // Number of opened rows (typically 148)
    k: u32,                  // Number of v_challenges
    row_size: u32,           // Actual row size = 2^k
}

//
// Input Buffers (read-only)
//

// opened_rows[query][element]: The opened merkle rows (num_queries x row_size)
@group(0) @binding(0) var<storage, read> opened_rows: array<vec4<u32>>;

// v_challenges[i]: The verifier challenges (k elements)
@group(0) @binding(1) var<storage, read> v_challenges: array<vec4<u32>>;

// alpha_pows[i]: Precomputed powers of alpha
@group(0) @binding(2) var<storage, read> alpha_pows: array<vec4<u32>>;

// sorted_queries[i]: Basis array indices (query positions in basis_poly)
@group(0) @binding(3) var<storage, read> sorted_queries: array<u32>;

//
// Output Buffers (write)
//

// contributions[query]: Scaled dot products (num_queries elements)
// This is the ONLY large output - just 148 × 16 bytes = 2.4 KB
@group(0) @binding(4) var<storage, read_write> contributions: array<vec4<u32>>;

// Uniform buffer
@group(0) @binding(5) var<uniform> params: SumcheckParams;

// Workgroup-shared ping-pong buffers and challenge cache.
// Total workgroup storage: 2 * 128 * 16 B + 8 * 16 B = 4,224 B <= 16,384 B.
var<workgroup> sh_a: array<vec4<u32>, 128>;
var<workgroup> sh_b: array<vec4<u32>, 128>;
var<workgroup> sh_challenges: array<vec4<u32>, 8>;

//
// Main Sumcheck Kernel (Parallel Workgroup Folding)
//
// Each workgroup of 128 threads processes one query:
// 1. Cooperative cache of `v_challenges` into workgroup memory.
// 2. Paired global load fused with the first fold step using the GF(2^128)
//    identity `(1 ^ r) * left ^ r * right == left ^ r * (left ^ right)`
//    (cuts GF(2^128) multiplications in half).
// 3. Ping-pong shared-memory folding with 1 `workgroupBarrier()` per round.
// 4. Thread 0 scales the dot product by `alpha_pows[query_idx]` and writes output.
//

@compute @workgroup_size(128)
fn sumcheck_contribution(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let query_idx = wg_id.x;
    let lid = local_id.x;
    let num_queries = params.num_queries;
    let row_size = params.row_size;
    let num_challenges = params.k;

    if (query_idx >= num_queries) {
        return;
    }

    // SECURITY: Check for integer overflow when row_size > 0
    if (row_size == 0u || row_size > 256u) {
        if (lid == 0u) {
            contributions[query_idx] = ZERO;
        }
        return;
    }
    let max_row_offset = 0xFFFFFFFFu / row_size;
    if (query_idx > max_row_offset) {
        return;
    }

    let row_offset = query_idx * row_size;

    // Fast path for k == 0 (single-element row)
    if (num_challenges == 0u) {
        if (lid == 0u) {
            let dot = opened_rows[row_offset];
            contributions[query_idx] = gf128_mul(dot, alpha_pows[query_idx]);
        }
        return;
    }

    // Cooperatively cache v_challenges (num_challenges <= 8 for row_size <= 256)
    if (lid < num_challenges && lid < 8u) {
        sh_challenges[lid] = v_challenges[lid];
    }
    workgroupBarrier();

    // First fold fused with paired global loads: writes directly into sh_a (<= 128 elements)
    var current_size = row_size >> 1u;
    let r0 = sh_challenges[num_challenges - 1u];
    if (lid < current_size) {
        let idx = row_offset + (lid << 1u);
        let left_val = opened_rows[idx];
        let right_val = opened_rows[idx + 1u];
        sh_a[lid] = left_val ^ gf128_mul(r0, left_val ^ right_val);
    }
    workgroupBarrier();

    // Remaining folds ping-pong between sh_a and sh_b with 1 barrier per round
    var use_a_as_src = true;
    for (var c = 1u; c < num_challenges; c = c + 1u) {
        let r = sh_challenges[num_challenges - 1u - c];
        let half_size = current_size >> 1u;

        if (lid < half_size) {
            let i0 = lid << 1u;
            var left_val: vec4<u32>;
            var right_val: vec4<u32>;
            if (use_a_as_src) {
                left_val = sh_a[i0];
                right_val = sh_a[i0 + 1u];
                sh_b[lid] = left_val ^ gf128_mul(r, left_val ^ right_val);
            } else {
                left_val = sh_b[i0];
                right_val = sh_b[i0 + 1u];
                sh_a[lid] = left_val ^ gf128_mul(r, left_val ^ right_val);
            }
        }

        workgroupBarrier();
        use_a_as_src = !use_a_as_src;
        current_size = half_size;
    }

    if (lid == 0u) {
        var dot: vec4<u32>;
        if (use_a_as_src) {
            dot = sh_a[0];
        } else {
            dot = sh_b[0];
        }
        contributions[query_idx] = gf128_mul(dot, alpha_pows[query_idx]);
    }
}
