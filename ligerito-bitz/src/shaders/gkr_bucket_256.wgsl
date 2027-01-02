// BitZ GKR 256-bucket workgroup shared-memory histogram shader.
// Covers Layer `r1 - 1` Round 1 (`mode = 0u`, interleaved 2-bit) and
// Layer `r1 - 2` Round 0 (`mode = 1u`, contiguous 2-bit).
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory:
//   sh_h2:  256 * 4 * 4 = 4096 B
//   sh_tot:  16 * 16    =  256 B
//   sh_s0:   16 * 16    =  256 B
//   sh_s2:   16 * 16    =  256 B
//   Total               = 4864 B (~4.75 KiB, well under WebGPU's 16 KiB floor).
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

var<workgroup> sh_h2: array<atomic<u32>, 1024>;
var<workgroup> sh_tot: array<vec4<u32>, 16>;
var<workgroup> sh_s0: array<vec4<u32>, 16>;
var<workgroup> sh_s2: array<vec4<u32>, 16>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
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

    // Clear 256-bucket histogram (16 u32/thread).
    for (var i: u32 = 0u; i < 16u; i += 1u) {
        atomicStore(&sh_h2[lid + i * 64u], 0u);
    }
    workgroupBarrier();

    let nib_g = br >> 1u;
    let nib_shift = (br & 1u) * 8u;
    let row_base = nib_g * params.l2;

    var c = lid;
    while (c < params.l2) {
        let n8 = (read_nib16(row_base + c) >> nib_shift) & 0xFFu;
        if (n8 == 0u) {
            c += 64u;
            continue;
        }
        let ec = eq_c[c];
        let b2 = n8 * 4u;
        atomicXor(&sh_h2[b2], ec.x);
        atomicXor(&sh_h2[b2 + 1u], ec.y);
        atomicXor(&sh_h2[b2 + 2u], ec.z);
        atomicXor(&sh_h2[b2 + 3u], ec.w);
        c += 64u;
    }
    workgroupBarrier();

    // Exact GF(2^128) zero-bucket recovery: H[0] = 1 ^ XOR_{b=1..255} H[b].
    if (lid < 16u) {
        var acc = vec4<u32>(0u);
        let start = lid * 16u;
        for (var j: u32 = 0u; j < 16u; j += 1u) {
            let b = start + j;
            if (b == 0u) {
                continue;
            }
            let off = b * 4u;
            acc ^= vec4<u32>(
                atomicLoad(&sh_h2[off]),
                atomicLoad(&sh_h2[off + 1u]),
                atomicLoad(&sh_h2[off + 2u]),
                atomicLoad(&sh_h2[off + 3u]),
            );
        }
        sh_tot[lid] = acc;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var h0_bucket = vec4<u32>(1u, 0u, 0u, 0u);
        for (var i: u32 = 0u; i < 16u; i += 1u) {
            h0_bucket ^= sh_tot[i];
        }
        atomicStore(&sh_h2[0u], h0_bucket.x);
        atomicStore(&sh_h2[1u], h0_bucket.y);
        atomicStore(&sh_h2[2u], h0_bucket.z);
        atomicStore(&sh_h2[3u], h0_bucket.w);
    }
    workgroupBarrier();

    // 16-thread parallel contraction over (ia0, ib0) in 0..4 x 0..4.
    if (lid < 16u) {
        let ia0 = lid & 3u;
        let ib0 = lid >> 2u;
        let base0 = (2u * br) * 4u;
        let base1 = (2u * br + 1u) * 4u;
        let a0_val = t_p0[base0 + ia0];
        let b0_val = t_p1[base0 + ib0];

        var low: u32;
        if (params.mode == 0u) {
            let ba0 = (ia0 & 1u) | ((ia0 & 2u) << 1u);
            let bb0 = ((ib0 & 1u) << 1u) | ((ib0 & 2u) << 2u);
            low = ba0 | bb0;
        } else {
            low = ia0 | (ib0 << 2u);
        }

        var h0_val = vec4<u32>(0u);
        for (var hi: u32 = 0u; hi < 16u; hi += 1u) {
            let h0_off = (low | (hi << 4u)) * 4u;
            h0_val ^= vec4<u32>(
                atomicLoad(&sh_h2[h0_off]),
                atomicLoad(&sh_h2[h0_off + 1u]),
                atomicLoad(&sh_h2[h0_off + 2u]),
                atomicLoad(&sh_h2[h0_off + 3u]),
            );
        }
        sh_s0[lid] = gf128_mul(gf128_mul(a0_val, b0_val), h0_val);

        var acc_s2 = U256(ZERO, ZERO);
        for (var ia1: u32 = 0u; ia1 < 4u; ia1 += 1u) {
            let da = a0_val ^ t_p0[base1 + ia1];
            var mid: u32;
            if (params.mode == 0u) {
                mid = low | (((ia1 & 1u) | ((ia1 & 2u) << 1u)) << 4u);
            } else {
                mid = low | (ia1 << 4u);
            }
            for (var ib1: u32 = 0u; ib1 < 4u; ib1 += 1u) {
                var idx: u32;
                if (params.mode == 0u) {
                    idx = mid | ((((ib1 & 1u) << 1u) | ((ib1 & 2u) << 2u)) << 4u);
                } else {
                    idx = mid | (ib1 << 6u);
                }
                let h2_off = idx * 4u;
                let hv = vec4<u32>(
                    atomicLoad(&sh_h2[h2_off]),
                    atomicLoad(&sh_h2[h2_off + 1u]),
                    atomicLoad(&sh_h2[h2_off + 2u]),
                    atomicLoad(&sh_h2[h2_off + 3u]),
                );
                if (hv.x != 0u || hv.y != 0u || hv.z != 0u || hv.w != 0u) {
                    let db = b0_val ^ t_p1[base1 + ib1];
                    let p = gf128_mul_raw(gf128_mul(da, db), hv);
                    acc_s2.lo ^= p.lo;
                    acc_s2.hi ^= p.hi;
                }
            }
        }
        sh_s2[lid] = gf128_reduce_256(acc_s2);
    }
    workgroupBarrier();

    if (lid == 0u) {
        var s0 = vec4<u32>(0u);
        var s2 = vec4<u32>(0u);
        for (var i: u32 = 0u; i < 16u; i += 1u) {
            s0 ^= sh_s0[i];
            s2 ^= sh_s2[i];
        }
        let eb = eq_b_rest[br];
        out_pairs[2u * br] = gf128_mul(eb, s0);
        out_pairs[2u * br + 1u] = gf128_mul(eb, s2);
    }
}
