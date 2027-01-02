// BitZ GKR Layer `r1 - 1`, Round 0: 16-bucket workgroup shared-memory histogram.
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Workgroup shared memory: 16 * 4 * 4 (atomic u32) + 16 * 16 (vec4<u32>) = 512 bytes.
// Zero GF(2^128) multiplications in the O(l2) histogram loop; 16-thread parallel contraction.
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

var<workgroup> sh_h2: array<atomic<u32>, 64>;
var<workgroup> sh_s2: array<vec4<u32>, 16>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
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

    // Clear 16-bucket histogram (64 atomic u32s = 1 per thread).
    atomicStore(&sh_h2[lid], 0u);
    workgroupBarrier();

    let nib_g = br >> 2u;
    let nib_shift = (br & 3u) * 4u;
    let row_base = nib_g * params.l2;

    var c = lid;
    while (c < params.l2) {
        let n4 = (read_nib16(row_base + c) >> nib_shift) & 0xFu;
        if (n4 == 0u) {
            c += 64u;
            continue;
        }
        let ec = eq_c[c];
        let base = n4 * 4u;
        atomicXor(&sh_h2[base], ec.x);
        atomicXor(&sh_h2[base + 1u], ec.y);
        atomicXor(&sh_h2[base + 2u], ec.z);
        atomicXor(&sh_h2[base + 3u], ec.w);
        c += 64u;
    }
    workgroupBarrier();

    // Exact GF(2^128) zero-bucket recovery: H[0] = 1 ^ XOR_{b=1..15} H[b].
    if (lid < 4u) {
        var acc = select(0u, 1u, lid == 0u);
        for (var b: u32 = 1u; b < 16u; b += 1u) {
            acc ^= atomicLoad(&sh_h2[b * 4u + lid]);
        }
        atomicStore(&sh_h2[lid], acc);
    }
    workgroupBarrier();

    let one = vec4<u32>(1u, 0u, 0u, 0u);
    let y00 = y_vals[4u * br];
    let y10 = y_vals[4u * br + 1u];
    let y01 = y_vals[4u * br + 2u];
    let y11 = y_vals[4u * br + 3u];

    // 16-thread parallel contraction for s2.
    if (lid < 16u) {
        let b0 = lid & 1u;
        let b1 = (lid >> 1u) & 1u;
        let b2 = (lid >> 2u) & 1u;
        let b3 = (lid >> 3u) & 1u;
        let da = select(one, y00, b0 == 1u) ^ select(one, y01, b2 == 1u);
        let db = select(one, y10, b1 == 1u) ^ select(one, y11, b3 == 1u);
        let base = lid * 4u;
        let hv = vec4<u32>(
            atomicLoad(&sh_h2[base]),
            atomicLoad(&sh_h2[base + 1u]),
            atomicLoad(&sh_h2[base + 2u]),
            atomicLoad(&sh_h2[base + 3u]),
        );
        sh_s2[lid] = gf128_mul(gf128_mul(da, db), hv);
    }
    workgroupBarrier();

    if (lid == 0u) {
        var s0 = vec4<u32>(0u);
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            var h0 = vec4<u32>(0u);
            for (var hi: u32 = 0u; hi < 4u; hi += 1u) {
                let base = (k | (hi << 2u)) * 4u;
                h0 ^= vec4<u32>(
                    atomicLoad(&sh_h2[base]),
                    atomicLoad(&sh_h2[base + 1u]),
                    atomicLoad(&sh_h2[base + 2u]),
                    atomicLoad(&sh_h2[base + 3u]),
                );
            }
            let b0 = k & 1u;
            let b1 = (k >> 1u) & 1u;
            let pa = select(one, y00, b0 == 1u);
            let pb = select(one, y10, b1 == 1u);
            s0 ^= gf128_mul(gf128_mul(pa, pb), h0);
        }

        var s2 = vec4<u32>(0u);
        for (var i: u32 = 0u; i < 16u; i += 1u) {
            s2 ^= sh_s2[i];
        }

        let eb = eq_b_rest[br];
        out_pairs[2u * br] = gf128_mul(eb, s0);
        out_pairs[2u * br + 1u] = gf128_mul(eb, s2);
    }
}
