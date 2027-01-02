// BitZ GKR Layer `r1 - 1`, Round 0: 16-bucket workgroup shared-memory histogram.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: 2 * (16 * 4 * 4) (dual atomic u32 histograms) + 16 * 16 (vec4<u32>) = 768 bytes.
// Zero GF(2^128) multiplications in the O(l2) histogram loop; 16-thread parallel contraction.
// Dual wave-separated histograms halve shared-memory atomic contention; paired u32 reads halve
// global nib16_packed transactions; unreduced U256 accumulation reduces s0 with a single reduction.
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

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn accum_h2_a(n4: u32, ec: vec4<u32>) {
    let base = n4 * 4u;
    atomicXor(&sh_h2_a[base], ec.x);
    atomicXor(&sh_h2_a[base + 1u], ec.y);
    atomicXor(&sh_h2_a[base + 2u], ec.z);
    atomicXor(&sh_h2_a[base + 3u], ec.w);
}

fn accum_h2_b(n4: u32, ec: vec4<u32>) {
    let base = n4 * 4u;
    atomicXor(&sh_h2_b[base], ec.x);
    atomicXor(&sh_h2_b[base + 1u], ec.y);
    atomicXor(&sh_h2_b[base + 2u], ec.z);
    atomicXor(&sh_h2_b[base + 3u], ec.w);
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
        var pair = lid;
        if (lid < 32u) {
            while (pair < half_l2) {
                let word = nib16_packed[pair_base + pair];
                let n4_0 = (word >> nib_shift) & 0xFu;
                let n4_1 = (word >> nib_shift_hi) & 0xFu;
                let c0 = pair << 1u;
                if (n4_0 != 0u) {
                    accum_h2_a(n4_0, eq_c[c0]);
                }
                if (n4_1 != 0u) {
                    accum_h2_a(n4_1, eq_c[c0 | 1u]);
                }
                pair += 64u;
            }
        } else {
            while (pair < half_l2) {
                let word = nib16_packed[pair_base + pair];
                let n4_0 = (word >> nib_shift) & 0xFu;
                let n4_1 = (word >> nib_shift_hi) & 0xFu;
                let c0 = pair << 1u;
                if (n4_0 != 0u) {
                    accum_h2_b(n4_0, eq_c[c0]);
                }
                if (n4_1 != 0u) {
                    accum_h2_b(n4_1, eq_c[c0 | 1u]);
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

    // Merge dual wave histograms into sh_h2_a (1 u32 per thread).
    atomicStore(&sh_h2_a[lid], atomicLoad(&sh_h2_a[lid]) ^ atomicLoad(&sh_h2_b[lid]));
    workgroupBarrier();

    // Exact GF(2^128) zero-bucket recovery: H[0] = 1 ^ XOR_{b=1..15} H[b].
    if (lid < 4u) {
        var acc = select(0u, 1u, lid == 0u);
        for (var b: u32 = 1u; b < 16u; b += 1u) {
            acc ^= atomicLoad(&sh_h2_a[b * 4u + lid]);
        }
        atomicStore(&sh_h2_a[lid], acc);
    }
    workgroupBarrier();

    // 16-thread parallel contraction for s2.
    if (lid < 16u) {
        let y00 = y_vals[4u * br];
        let y10 = y_vals[4u * br + 1u];
        let y01 = y_vals[4u * br + 2u];
        let y11 = y_vals[4u * br + 3u];
        let b0 = lid & 1u;
        let b1 = (lid >> 1u) & 1u;
        let b2 = (lid >> 2u) & 1u;
        let b3 = (lid >> 3u) & 1u;
        let da = select(ONE, y00, b0 == 1u) ^ select(ONE, y01, b2 == 1u);
        let db = select(ONE, y10, b1 == 1u) ^ select(ONE, y11, b3 == 1u);
        let base = lid * 4u;
        let hv = vec4<u32>(
            atomicLoad(&sh_h2_a[base]),
            atomicLoad(&sh_h2_a[base + 1u]),
            atomicLoad(&sh_h2_a[base + 2u]),
            atomicLoad(&sh_h2_a[base + 3u]),
        );
        sh_s2[lid] = gf128_reduce_256(gf128_mul_raw(gf128_mul(da, db), hv));
    }
    workgroupBarrier();

    if (lid == 0u) {
        let y00 = y_vals[4u * br];
        let y10 = y_vals[4u * br + 1u];
        var acc0 = U256(ZERO, ZERO);
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            var h0 = ZERO;
            for (var hi: u32 = 0u; hi < 4u; hi += 1u) {
                let base = (k | (hi << 2u)) * 4u;
                h0 ^= vec4<u32>(
                    atomicLoad(&sh_h2_a[base]),
                    atomicLoad(&sh_h2_a[base + 1u]),
                    atomicLoad(&sh_h2_a[base + 2u]),
                    atomicLoad(&sh_h2_a[base + 3u]),
                );
            }
            if (k == 0u) {
                acc0.lo ^= h0;
            } else {
                var coeff: vec4<u32>;
                if (k == 1u) {
                    coeff = y00;
                } else if (k == 2u) {
                    coeff = y10;
                } else {
                    coeff = gf128_mul(y00, y10);
                }
                let p = gf128_mul_raw(coeff, h0);
                acc0.lo ^= p.lo;
                acc0.hi ^= p.hi;
            }
        }
        let s0 = gf128_reduce_256(acc0);

        var s2 = ZERO;
        for (var i: u32 = 0u; i < 16u; i += 1u) {
            s2 ^= sh_s2[i];
        }

        let eb = eq_b_rest[br];
        out_pairs[2u * br] = gf128_mul(eb, s0);
        out_pairs[2u * br + 1u] = gf128_mul(eb, s2);
    }
}
