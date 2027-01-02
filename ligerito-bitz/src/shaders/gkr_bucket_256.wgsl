// BitZ GKR 256-bucket workgroup shared-memory histogram shader.
// Covers Layer `r1 - 1` Round 1 (`mode = 0u`, interleaved 2-bit) and
// Layer `r1 - 2` Round 0 (`mode = 1u`, contiguous 2-bit).
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory:
//   sh_h2_a:    256 * 4 * 4 = 4096 B (wave 0 SOA histogram: lid < 32u)
//   sh_h2_b:    256 * 4 * 4 = 4096 B (wave 1 SOA histogram: lid >= 32u)
//   sh_s0:       16 * 16    =  256 B
//   sh_s2:       16 * 16    =  256 B
//   sh_s2_part:  64 * 16    = 1024 B (64-thread parallel merge/H[0] and s2 contraction)
//   Total                   = 9728 B (9.50 KiB, <= 16384 B WebGPU floor).
// Dual wave-separated SOA histograms (`bucket + word * 256u`) halve atomic contention and
// eliminate 4-way bank conflicts across 32 distinct buckets; paired u32 reads halve global
// nib16_packed transactions with zero-word fast skip; fused merge + zero-bucket recovery
// eliminates a full barrier and 1024-word pass; all 64 threads participate in s2 contraction.
// Uses exact GF(2^128) zero-bucket elimination: H[0] = 1 ^ XOR_{b=1..255} H[b].

struct Bucket256Params {
    l2: u32,
    b_rest_rows: u32,
    grid_x: u32,
    mode: u32, // 0 = interleaved (r1-1 round 1), 1 = contiguous (r1-2 round 0)
}

@group(0) @binding(0) var<storage, read> nib16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> eq_c: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> eq_b_rest: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> t_p0: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> t_p1: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(6) var<uniform> params: Bucket256Params;

var<workgroup> sh_h2_a: array<atomic<u32>, 1024>;
var<workgroup> sh_h2_b: array<atomic<u32>, 1024>;
var<workgroup> sh_s0: array<vec4<u32>, 16>;
var<workgroup> sh_s2: array<vec4<u32>, 16>;
var<workgroup> sh_s2_part: array<vec4<u32>, 64>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn accum_h2_a(n8: u32, ec: vec4<u32>) {
    atomicXor(&sh_h2_a[n8], ec.x);
    atomicXor(&sh_h2_a[n8 + 256u], ec.y);
    atomicXor(&sh_h2_a[n8 + 512u], ec.z);
    atomicXor(&sh_h2_a[n8 + 768u], ec.w);
}

fn accum_h2_b(n8: u32, ec: vec4<u32>) {
    atomicXor(&sh_h2_b[n8], ec.x);
    atomicXor(&sh_h2_b[n8 + 256u], ec.y);
    atomicXor(&sh_h2_b[n8 + 512u], ec.z);
    atomicXor(&sh_h2_b[n8 + 768u], ec.w);
}

fn load_h2_a(b: u32) -> vec4<u32> {
    return vec4<u32>(
        atomicLoad(&sh_h2_a[b]),
        atomicLoad(&sh_h2_a[b + 256u]),
        atomicLoad(&sh_h2_a[b + 512u]),
        atomicLoad(&sh_h2_a[b + 768u]),
    );
}

@compute @workgroup_size(64)
fn gkr_bucket_256(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    if (br >= params.b_rest_rows) {
        return;
    }
    let lid = local_id.x;

    // Clear dual 256-bucket histograms in parallel (16 u32/thread each).
    for (var i: u32 = 0u; i < 16u; i += 1u) {
        let idx = lid + i * 64u;
        atomicStore(&sh_h2_a[idx], 0u);
        atomicStore(&sh_h2_b[idx], 0u);
    }
    workgroupBarrier();

    let l2 = params.l2;
    let nib_g = br >> 1u;
    let nib_shift = (br & 1u) * 8u;
    let row_base = nib_g * l2;

    if ((l2 & 1u) == 0u) {
        let half_l2 = l2 >> 1u;
        let pair_base = row_base >> 1u;
        let nib_shift_hi = 16u + nib_shift;
        let mask_both = (0xFFu << nib_shift) | (0xFFu << nib_shift_hi);
        var pair = lid;
        if (lid < 32u) {
            while (pair < half_l2) {
                let word = nib16_packed[pair_base + pair];
                if ((word & mask_both) != 0u) {
                    let n8_0 = (word >> nib_shift) & 0xFFu;
                    let n8_1 = (word >> nib_shift_hi) & 0xFFu;
                    let c0 = pair << 1u;
                    if (n8_0 != 0u) {
                        accum_h2_a(n8_0, eq_c[c0]);
                    }
                    if (n8_1 != 0u) {
                        accum_h2_a(n8_1, eq_c[c0 | 1u]);
                    }
                }
                pair += 64u;
            }
        } else {
            while (pair < half_l2) {
                let word = nib16_packed[pair_base + pair];
                if ((word & mask_both) != 0u) {
                    let n8_0 = (word >> nib_shift) & 0xFFu;
                    let n8_1 = (word >> nib_shift_hi) & 0xFFu;
                    let c0 = pair << 1u;
                    if (n8_0 != 0u) {
                        accum_h2_b(n8_0, eq_c[c0]);
                    }
                    if (n8_1 != 0u) {
                        accum_h2_b(n8_1, eq_c[c0 | 1u]);
                    }
                }
                pair += 64u;
            }
        }
    } else {
        var c = lid;
        if (lid < 32u) {
            while (c < l2) {
                let n8 = (read_nib16(row_base + c) >> nib_shift) & 0xFFu;
                if (n8 != 0u) {
                    accum_h2_a(n8, eq_c[c]);
                }
                c += 64u;
            }
        } else {
            while (c < l2) {
                let n8 = (read_nib16(row_base + c) >> nib_shift) & 0xFFu;
                if (n8 != 0u) {
                    accum_h2_b(n8, eq_c[c]);
                }
                c += 64u;
            }
        }
    }
    workgroupBarrier();

    // Fused dual-wave merge + partial H[0] XOR reduction across all 64 threads (4 buckets/thread).
    // Reuses sh_s2_part as scratch to eliminate a separate merge barrier and sh_tot buffer.
    var acc_tot = vec4<u32>(0u);
    for (var k: u32 = 0u; k < 4u; k += 1u) {
        let b = lid + k * 64u;
        if (b != 0u) {
            let v0 = atomicLoad(&sh_h2_a[b]) ^ atomicLoad(&sh_h2_b[b]);
            let v1 = atomicLoad(&sh_h2_a[b + 256u]) ^ atomicLoad(&sh_h2_b[b + 256u]);
            let v2 = atomicLoad(&sh_h2_a[b + 512u]) ^ atomicLoad(&sh_h2_b[b + 512u]);
            let v3 = atomicLoad(&sh_h2_a[b + 768u]) ^ atomicLoad(&sh_h2_b[b + 768u]);
            atomicStore(&sh_h2_a[b], v0);
            atomicStore(&sh_h2_a[b + 256u], v1);
            atomicStore(&sh_h2_a[b + 512u], v2);
            atomicStore(&sh_h2_a[b + 768u], v3);
            acc_tot ^= vec4<u32>(v0, v1, v2, v3);
        }
    }
    sh_s2_part[lid] = acc_tot;
    workgroupBarrier();

    // Exact GF(2^128) zero-bucket recovery: H[0] = 1 ^ XOR_{b=1..255} H[b].
    if (lid == 0u) {
        var h0_bucket = vec4<u32>(1u, 0u, 0u, 0u);
        for (var i: u32 = 0u; i < 64u; i += 4u) {
            h0_bucket ^= sh_s2_part[i]
                ^ sh_s2_part[i + 1u]
                ^ sh_s2_part[i + 2u]
                ^ sh_s2_part[i + 3u];
        }
        atomicStore(&sh_h2_a[0u], h0_bucket.x);
        atomicStore(&sh_h2_a[256u], h0_bucket.y);
        atomicStore(&sh_h2_a[512u], h0_bucket.z);
        atomicStore(&sh_h2_a[768u], h0_bucket.w);
    }
    workgroupBarrier();

    // 64-thread parallel s2 contraction over (ia0, ib0, ia1) in 0..4 x 0..4 x 0..4.
    let ia0 = lid & 3u;
    let ib0 = (lid >> 2u) & 3u;
    let ia1 = lid >> 4u;
    let base0 = (2u * br) * 4u;
    let base1 = (2u * br + 1u) * 4u;
    let a0_val = t_p0[base0 + ia0];
    let b0_val = t_p1[base0 + ib0];
    let is_mode0 = params.mode == 0u;

    var low: u32;
    if (is_mode0) {
        let ba0 = (ia0 & 1u) | ((ia0 & 2u) << 1u);
        let bb0 = ((ib0 & 1u) << 1u) | ((ib0 & 2u) << 2u);
        low = ba0 | bb0;
    } else {
        low = ia0 | (ib0 << 2u);
    }

    let da = a0_val ^ t_p0[base1 + ia1];
    var mid: u32;
    if (is_mode0) {
        mid = low | (((ia1 & 1u) | ((ia1 & 2u) << 1u)) << 4u);
    } else {
        mid = low | (ia1 << 4u);
    }

    var acc_s2 = U256(ZERO, ZERO);
    for (var ib1: u32 = 0u; ib1 < 4u; ib1 += 1u) {
        var idx: u32;
        if (is_mode0) {
            idx = mid | ((((ib1 & 1u) << 1u) | ((ib1 & 2u) << 2u)) << 4u);
        } else {
            idx = mid | (ib1 << 6u);
        }
        let hv = load_h2_a(idx);
        if (any(hv != ZERO)) {
            let db = b0_val ^ t_p1[base1 + ib1];
            let p = gf128_mul_raw(gf128_mul(da, db), hv);
            acc_s2.lo ^= p.lo;
            acc_s2.hi ^= p.hi;
        }
    }
    sh_s2_part[lid] = gf128_reduce_256(acc_s2);
    workgroupBarrier();

    // 16-thread s0 contraction and 4-way reduction of sh_s2_part into sh_s2.
    if (lid < 16u) {
        var h0_val = vec4<u32>(0u);
        for (var hi: u32 = 0u; hi < 16u; hi += 1u) {
            h0_val ^= load_h2_a(low | (hi << 4u));
        }
        sh_s0[lid] = gf128_mul(gf128_mul(a0_val, b0_val), h0_val);
        sh_s2[lid] = sh_s2_part[lid]
            ^ sh_s2_part[lid + 16u]
            ^ sh_s2_part[lid + 32u]
            ^ sh_s2_part[lid + 48u];
    }
    workgroupBarrier();

    if (lid == 0u) {
        let s0 = (sh_s0[0u] ^ sh_s0[1u] ^ sh_s0[2u] ^ sh_s0[3u])
            ^ (sh_s0[4u] ^ sh_s0[5u] ^ sh_s0[6u] ^ sh_s0[7u])
            ^ (sh_s0[8u] ^ sh_s0[9u] ^ sh_s0[10u] ^ sh_s0[11u])
            ^ (sh_s0[12u] ^ sh_s0[13u] ^ sh_s0[14u] ^ sh_s0[15u]);
        let s2 = (sh_s2[0u] ^ sh_s2[1u] ^ sh_s2[2u] ^ sh_s2[3u])
            ^ (sh_s2[4u] ^ sh_s2[5u] ^ sh_s2[6u] ^ sh_s2[7u])
            ^ (sh_s2[8u] ^ sh_s2[9u] ^ sh_s2[10u] ^ sh_s2[11u])
            ^ (sh_s2[12u] ^ sh_s2[13u] ^ sh_s2[14u] ^ sh_s2[15u]);
        let eb = eq_b_rest[br];
        out_pairs[2u * br] = gf128_mul(eb, s0);
        out_pairs[2u * br + 1u] = gf128_mul(eb, s2);
    }
}
