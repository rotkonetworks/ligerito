// BitZ GKR Layer `r1 - 1`, Round 0: 16-bucket workgroup shared-memory histogram.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: 2 * (16 * 4 * 4) (dual atomic u32 SOA histograms) + (16 + 4) * 16 (vec4<u32>) = 832 bytes.
// Zero GF(2^128) multiplications in the O(l2) histogram loop; 16-thread parallel s2 contraction
// overlapped with 4-thread parallel s0 partial contraction.
// Dual wave-separated SOA histograms (`bucket + word * 16u`) halve atomic contention and eliminate
// 2-way bank conflicts across all 16 buckets; paired u32 reads halve global nib16_packed
// transactions with zero-word fast skip; fused zero-bucket recovery eliminates the merge barrier.
// Uses exact GF(2^128) zero-bucket elimination: H[0] = 1 ^ XOR_{b=1..15} H[b].

struct BucketR0Params {
    l2: u32,
    b_rest_rows: u32,
    grid_x: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> nib16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> eq_c: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> eq_b_rest: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> y_vals: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> params: BucketR0Params;

var<workgroup> sh_h2_a: array<atomic<u32>, 64>;
var<workgroup> sh_h2_b: array<atomic<u32>, 64>;
var<workgroup> sh_s2: array<vec4<u32>, 16>;
var<workgroup> sh_s0: array<vec4<u32>, 4>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn accum_h2_a(n4: u32, ec: vec4<u32>) {
    atomicXor(&sh_h2_a[n4], ec.x);
    atomicXor(&sh_h2_a[n4 + 16u], ec.y);
    atomicXor(&sh_h2_a[n4 + 32u], ec.z);
    atomicXor(&sh_h2_a[n4 + 48u], ec.w);
}

fn accum_h2_b(n4: u32, ec: vec4<u32>) {
    atomicXor(&sh_h2_b[n4], ec.x);
    atomicXor(&sh_h2_b[n4 + 16u], ec.y);
    atomicXor(&sh_h2_b[n4 + 32u], ec.z);
    atomicXor(&sh_h2_b[n4 + 48u], ec.w);
}

fn load_h_merged(b: u32) -> vec4<u32> {
    return vec4<u32>(
        atomicLoad(&sh_h2_a[b]) ^ atomicLoad(&sh_h2_b[b]),
        atomicLoad(&sh_h2_a[b + 16u]) ^ atomicLoad(&sh_h2_b[b + 16u]),
        atomicLoad(&sh_h2_a[b + 32u]) ^ atomicLoad(&sh_h2_b[b + 32u]),
        atomicLoad(&sh_h2_a[b + 48u]) ^ atomicLoad(&sh_h2_b[b + 48u]),
    );
}

@compute @workgroup_size(64)
fn gkr_bucket_r0_16(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    if (br >= params.b_rest_rows) {
        return;
    }
    let lid = local_id.x;

    // Clear dual 16-bucket histograms (64 atomic u32s each = 1 per thread).
    atomicStore(&sh_h2_a[lid], 0u);
    atomicStore(&sh_h2_b[lid], 0u);
    workgroupBarrier();

    let l2 = params.l2;
    let nib_g = br >> 2u;
    let nib_shift = (br & 3u) * 4u;
    let row_base = nib_g * l2;

    if ((l2 & 1u) == 0u) {
        let half_l2 = l2 >> 1u;
        let pair_base = row_base >> 1u;
        let nib_shift_hi = 16u + nib_shift;
        let mask_both = (0xFu << nib_shift) | (0xFu << nib_shift_hi);
        var pair = lid;
        if (lid < 32u) {
            while (pair < half_l2) {
                let word = nib16_packed[pair_base + pair];
                if ((word & mask_both) != 0u) {
                    let n4_0 = (word >> nib_shift) & 0xFu;
                    let n4_1 = (word >> nib_shift_hi) & 0xFu;
                    let c0 = pair << 1u;
                    if (n4_0 != 0u) {
                        accum_h2_a(n4_0, eq_c[c0]);
                    }
                    if (n4_1 != 0u) {
                        accum_h2_a(n4_1, eq_c[c0 | 1u]);
                    }
                }
                pair += 64u;
            }
        } else {
            while (pair < half_l2) {
                let word = nib16_packed[pair_base + pair];
                if ((word & mask_both) != 0u) {
                    let n4_0 = (word >> nib_shift) & 0xFu;
                    let n4_1 = (word >> nib_shift_hi) & 0xFu;
                    let c0 = pair << 1u;
                    if (n4_0 != 0u) {
                        accum_h2_b(n4_0, eq_c[c0]);
                    }
                    if (n4_1 != 0u) {
                        accum_h2_b(n4_1, eq_c[c0 | 1u]);
                    }
                }
                pair += 64u;
            }
        }
    } else {
        var c = lid;
        if (lid < 32u) {
            while (c < l2) {
                let n4 = (read_nib16(row_base + c) >> nib_shift) & 0xFu;
                if (n4 != 0u) {
                    accum_h2_a(n4, eq_c[c]);
                }
                c += 64u;
            }
        } else {
            while (c < l2) {
                let n4 = (read_nib16(row_base + c) >> nib_shift) & 0xFu;
                if (n4 != 0u) {
                    accum_h2_b(n4, eq_c[c]);
                }
                c += 64u;
            }
        }
    }
    workgroupBarrier();

    // Fused merge + exact GF(2^128) zero-bucket recovery: H[0] = 1 ^ XOR_{b=1..15} (H_a[b] ^ H_b[b]).
    // Writes H[0] into sh_h2_a[lid * 16u]; sh_h2_b[lid * 16u] was never touched (remains 0u).
    if (lid < 4u) {
        let base = lid * 16u;
        var acc = select(0u, 1u, lid == 0u);
        for (var b: u32 = 1u; b < 16u; b += 1u) {
            acc ^= atomicLoad(&sh_h2_a[base + b]) ^ atomicLoad(&sh_h2_b[base + b]);
        }
        atomicStore(&sh_h2_a[base], acc);
    }
    workgroupBarrier();

    // 16-thread parallel contraction for s2 (lid 0..15) overlapped with
    // 4-thread parallel partial contraction for s0 (lid 16..19).
    if (lid < 16u) {
        let y00 = y_vals[4u * br];
        let y10 = y_vals[4u * br + 1u];
        let y01 = y_vals[4u * br + 2u];
        let y11 = y_vals[4u * br + 3u];
        let da = select(ONE, y00, (lid & 1u) == 1u) ^ select(ONE, y01, (lid & 4u) == 4u);
        let db = select(ONE, y10, (lid & 2u) == 2u) ^ select(ONE, y11, (lid & 8u) == 8u);
        let hv = load_h_merged(lid);
        sh_s2[lid] = gf128_reduce_256(gf128_mul_raw(gf128_mul(da, db), hv));
    } else if (lid < 20u) {
        let k = lid - 16u;
        let h0 = load_h_merged(k)
            ^ load_h_merged(k | 4u)
            ^ load_h_merged(k | 8u)
            ^ load_h_merged(k | 12u);
        sh_s0[k] = h0;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let y00 = y_vals[4u * br];
        let y10 = y_vals[4u * br + 1u];
        var acc0 = U256(sh_s0[0u], ZERO);
        let p1 = gf128_mul_raw(y00, sh_s0[1u]);
        acc0.lo ^= p1.lo;
        acc0.hi ^= p1.hi;
        let p2 = gf128_mul_raw(y10, sh_s0[2u]);
        acc0.lo ^= p2.lo;
        acc0.hi ^= p2.hi;
        let p3 = gf128_mul_raw(gf128_mul(y00, y10), sh_s0[3u]);
        acc0.lo ^= p3.lo;
        acc0.hi ^= p3.hi;
        let s0 = gf128_reduce_256(acc0);

        let s2 = (sh_s2[0u] ^ sh_s2[1u] ^ sh_s2[2u] ^ sh_s2[3u])
            ^ (sh_s2[4u] ^ sh_s2[5u] ^ sh_s2[6u] ^ sh_s2[7u])
            ^ (sh_s2[8u] ^ sh_s2[9u] ^ sh_s2[10u] ^ sh_s2[11u])
            ^ (sh_s2[12u] ^ sh_s2[13u] ^ sh_s2[14u] ^ sh_s2[15u]);

        let eb = eq_b_rest[br];
        out_pairs[2u * br] = gf128_mul(eb, s0);
        out_pairs[2u * br + 1u] = gf128_mul(eb, s2);
    }
}
