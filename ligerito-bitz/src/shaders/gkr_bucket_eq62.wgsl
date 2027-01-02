// BitZ GKR Eq. 62 4-way 256-bucket workgroup shared-memory histogram shader.
// Covers:
//   mode = 0u: Layer `r1 - 1` Round 2 (`split_interleaved_16`)
//   mode = 1u: Layer `r1 - 2` Round 1 (`split_paired_16`)
//   mode = 2u: Layer `r1 - 3` Round 0 (`split_quad_16`)
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Uses 2 passes of 2x256-bucket histograms in workgroup shared memory:
//   sh_h0:   256 * 4 * 4 = 4096 B
//   sh_h1:   256 * 4 * 4 = 4096 B
//   sh_tot0:  16 * 16    =  256 B
//   sh_tot1:  16 * 16    =  256 B
//   sh_s0:    16 * 16    =  256 B
//   sh_s2:    16 * 16    =  256 B
//   Total                = 9216 B (9.0 KiB, safely under WebGPU's 16 KiB floor).
// Uses exact GF(2^128) zero-bucket elimination: H[0] = 1 ^ XOR_{b=1..255} H[b].

struct BucketEq62Params {
    l2: u32,
    b_rest_rows: u32,
    grid_x: u32,
    mode: u32, // 0 = interleaved, 1 = paired, 2 = quad
}

@group(0) @binding(0) var<storage, read> nib16_packed: array<u32>;
@group(0) @binding(1) var<storage, read> eq_c: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> eq_b_rest: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> t_p0: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> t_p1: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> out_pairs: array<vec4<u32>>;
@group(0) @binding(6) var<uniform> params: BucketEq62Params;

var<workgroup> sh_h0: array<atomic<u32>, 1024>;
var<workgroup> sh_h1: array<atomic<u32>, 1024>;
var<workgroup> sh_tot0: array<vec4<u32>, 16>;
var<workgroup> sh_tot1: array<vec4<u32>, 16>;
var<workgroup> sh_s0: array<vec4<u32>, 16>;
var<workgroup> sh_s2: array<vec4<u32>, 16>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn extract_even_nibble(b: u32) -> u32 {
    return (b & 0x01u)
        | ((b & 0x04u) >> 1u)
        | ((b & 0x10u) >> 2u)
        | ((b & 0x40u) >> 3u);
}

fn split_nib16(w: u32, mode: u32) -> vec4<u32> {
    if (mode == 0u) {
        let lo = w & 0xFFu;
        let hi = (w >> 8u) & 0xFFu;
        return vec4<u32>(
            extract_even_nibble(lo),
            extract_even_nibble(lo >> 1u),
            extract_even_nibble(hi),
            extract_even_nibble(hi >> 1u),
        );
    } else if (mode == 1u) {
        let lo = w & 0xFFu;
        let hi = (w >> 8u) & 0xFFu;
        return vec4<u32>(
            (lo & 0x03u) | ((lo >> 2u) & 0x0Cu),
            ((lo >> 2u) & 0x03u) | ((lo >> 4u) & 0x0Cu),
            (hi & 0x03u) | ((hi >> 2u) & 0x0Cu),
            ((hi >> 2u) & 0x03u) | ((hi >> 4u) & 0x0Cu),
        );
    } else {
        return vec4<u32>(
            w & 0x0Fu,
            (w >> 4u) & 0x0Fu,
            (w >> 8u) & 0x0Fu,
            (w >> 12u) & 0x0Fu,
        );
    }
}

@compute @workgroup_size(64)
fn gkr_bucket_eq62(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let br = wg_id.y * params.grid_x + wg_id.x;
    if (br >= params.b_rest_rows) {
        return;
    }
    let lid = local_id.x;
    let row_base = br * params.l2;
    let base0 = (2u * br) * 16u;
    let base1 = (2u * br + 1u) * 16u;

    // Pass 1: accumulate H00 (x00 | x10<<4) and H01 (x00 | x11<<4).
    for (var i: u32 = 0u; i < 16u; i += 1u) {
        let idx = lid + i * 64u;
        atomicStore(&sh_h0[idx], 0u);
        atomicStore(&sh_h1[idx], 0u);
    }
    workgroupBarrier();

    var c = lid;
    while (c < params.l2) {
        let w = read_nib16(row_base + c);
        if (w == 0u) {
            c += 64u;
            continue;
        }
        let sp = split_nib16(w, params.mode);
        let b00 = (sp.x | (sp.y << 4u)) * 4u;
        let b01 = (sp.x | (sp.w << 4u)) * 4u;
        if (b00 != 0u || b01 != 0u) {
            let ec = eq_c[c];
            if (b00 != 0u) {
                atomicXor(&sh_h0[b00], ec.x);
                atomicXor(&sh_h0[b00 + 1u], ec.y);
                atomicXor(&sh_h0[b00 + 2u], ec.z);
                atomicXor(&sh_h0[b00 + 3u], ec.w);
            }
            if (b01 != 0u) {
                atomicXor(&sh_h1[b01], ec.x);
                atomicXor(&sh_h1[b01 + 1u], ec.y);
                atomicXor(&sh_h1[b01 + 2u], ec.z);
                atomicXor(&sh_h1[b01 + 3u], ec.w);
            }
        }
        c += 64u;
    }
    workgroupBarrier();

    // Exact GF(2^128) zero-bucket recovery for sh_h0[0..4] and sh_h1[0..4].
    if (lid < 16u) {
        var acc0 = vec4<u32>(0u);
        var acc1 = vec4<u32>(0u);
        let start = lid * 16u;
        for (var j: u32 = 0u; j < 16u; j += 1u) {
            let b = start + j;
            if (b == 0u) {
                continue;
            }
            let off = b * 4u;
            acc0 ^= vec4<u32>(
                atomicLoad(&sh_h0[off]),
                atomicLoad(&sh_h0[off + 1u]),
                atomicLoad(&sh_h0[off + 2u]),
                atomicLoad(&sh_h0[off + 3u]),
            );
            acc1 ^= vec4<u32>(
                atomicLoad(&sh_h1[off]),
                atomicLoad(&sh_h1[off + 1u]),
                atomicLoad(&sh_h1[off + 2u]),
                atomicLoad(&sh_h1[off + 3u]),
            );
        }
        sh_tot0[lid] = acc0;
        sh_tot1[lid] = acc1;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var h0_z = vec4<u32>(1u, 0u, 0u, 0u);
        var h1_z = vec4<u32>(1u, 0u, 0u, 0u);
        for (var i: u32 = 0u; i < 16u; i += 1u) {
            h0_z ^= sh_tot0[i];
            h1_z ^= sh_tot1[i];
        }
        atomicStore(&sh_h0[0u], h0_z.x);
        atomicStore(&sh_h0[1u], h0_z.y);
        atomicStore(&sh_h0[2u], h0_z.z);
        atomicStore(&sh_h0[3u], h0_z.w);
        atomicStore(&sh_h1[0u], h1_z.x);
        atomicStore(&sh_h1[1u], h1_z.y);
        atomicStore(&sh_h1[2u], h1_z.z);
        atomicStore(&sh_h1[3u], h1_z.w);
    }
    workgroupBarrier();

    var local_s0 = vec4<u32>(0u);
    var local_s2 = vec4<u32>(0u);
    if (lid < 16u) {
        let ia = lid;
        var p00 = U256(ZERO, ZERO);
        var p01 = U256(ZERO, ZERO);
        for (var ib: u32 = 0u; ib < 16u; ib += 1u) {
            let off = (ia | (ib << 4u)) * 4u;
            let h00 = vec4<u32>(
                atomicLoad(&sh_h0[off]),
                atomicLoad(&sh_h0[off + 1u]),
                atomicLoad(&sh_h0[off + 2u]),
                atomicLoad(&sh_h0[off + 3u]),
            );
            if (h00.x != 0u || h00.y != 0u || h00.z != 0u || h00.w != 0u) {
                let prod00 = gf128_mul_raw(t_p1[base0 + ib], h00);
                p00.lo ^= prod00.lo;
                p00.hi ^= prod00.hi;
            }
            let h01 = vec4<u32>(
                atomicLoad(&sh_h1[off]),
                atomicLoad(&sh_h1[off + 1u]),
                atomicLoad(&sh_h1[off + 2u]),
                atomicLoad(&sh_h1[off + 3u]),
            );
            if (h01.x != 0u || h01.y != 0u || h01.z != 0u || h01.w != 0u) {
                let prod01 = gf128_mul_raw(t_p1[base1 + ib], h01);
                p01.lo ^= prod01.lo;
                p01.hi ^= prod01.hi;
            }
        }
        let p00_red = gf128_reduce_256(p00);
        let p01_red = gf128_reduce_256(p01);
        let va0 = t_p0[base0 + ia];
        local_s0 = gf128_mul(va0, p00_red);
        local_s2 = gf128_mul(va0, p00_red ^ p01_red);
    }
    workgroupBarrier();

    // Pass 2: accumulate H10 (x01 | x10<<4) and H11 (x01 | x11<<4).
    for (var i: u32 = 0u; i < 16u; i += 1u) {
        let idx = lid + i * 64u;
        atomicStore(&sh_h0[idx], 0u);
        atomicStore(&sh_h1[idx], 0u);
    }
    workgroupBarrier();

    c = lid;
    while (c < params.l2) {
        let w = read_nib16(row_base + c);
        if (w == 0u) {
            c += 64u;
            continue;
        }
        let sp = split_nib16(w, params.mode);
        let b10 = (sp.z | (sp.y << 4u)) * 4u;
        let b11 = (sp.z | (sp.w << 4u)) * 4u;
        if (b10 != 0u || b11 != 0u) {
            let ec = eq_c[c];
            if (b10 != 0u) {
                atomicXor(&sh_h0[b10], ec.x);
                atomicXor(&sh_h0[b10 + 1u], ec.y);
                atomicXor(&sh_h0[b10 + 2u], ec.z);
                atomicXor(&sh_h0[b10 + 3u], ec.w);
            }
            if (b11 != 0u) {
                atomicXor(&sh_h1[b11], ec.x);
                atomicXor(&sh_h1[b11 + 1u], ec.y);
                atomicXor(&sh_h1[b11 + 2u], ec.z);
                atomicXor(&sh_h1[b11 + 3u], ec.w);
            }
        }
        c += 64u;
    }
    workgroupBarrier();

    // Exact GF(2^128) zero-bucket recovery for sh_h0[0..4] and sh_h1[0..4].
    if (lid < 16u) {
        var acc0 = vec4<u32>(0u);
        var acc1 = vec4<u32>(0u);
        let start = lid * 16u;
        for (var j: u32 = 0u; j < 16u; j += 1u) {
            let b = start + j;
            if (b == 0u) {
                continue;
            }
            let off = b * 4u;
            acc0 ^= vec4<u32>(
                atomicLoad(&sh_h0[off]),
                atomicLoad(&sh_h0[off + 1u]),
                atomicLoad(&sh_h0[off + 2u]),
                atomicLoad(&sh_h0[off + 3u]),
            );
            acc1 ^= vec4<u32>(
                atomicLoad(&sh_h1[off]),
                atomicLoad(&sh_h1[off + 1u]),
                atomicLoad(&sh_h1[off + 2u]),
                atomicLoad(&sh_h1[off + 3u]),
            );
        }
        sh_tot0[lid] = acc0;
        sh_tot1[lid] = acc1;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var h0_z = vec4<u32>(1u, 0u, 0u, 0u);
        var h1_z = vec4<u32>(1u, 0u, 0u, 0u);
        for (var i: u32 = 0u; i < 16u; i += 1u) {
            h0_z ^= sh_tot0[i];
            h1_z ^= sh_tot1[i];
        }
        atomicStore(&sh_h0[0u], h0_z.x);
        atomicStore(&sh_h0[1u], h0_z.y);
        atomicStore(&sh_h0[2u], h0_z.z);
        atomicStore(&sh_h0[3u], h0_z.w);
        atomicStore(&sh_h1[0u], h1_z.x);
        atomicStore(&sh_h1[1u], h1_z.y);
        atomicStore(&sh_h1[2u], h1_z.z);
        atomicStore(&sh_h1[3u], h1_z.w);
    }
    workgroupBarrier();

    if (lid < 16u) {
        let ia = lid;
        var p10 = U256(ZERO, ZERO);
        var p11 = U256(ZERO, ZERO);
        for (var ib: u32 = 0u; ib < 16u; ib += 1u) {
            let off = (ia | (ib << 4u)) * 4u;
            let h10 = vec4<u32>(
                atomicLoad(&sh_h0[off]),
                atomicLoad(&sh_h0[off + 1u]),
                atomicLoad(&sh_h0[off + 2u]),
                atomicLoad(&sh_h0[off + 3u]),
            );
            if (h10.x != 0u || h10.y != 0u || h10.z != 0u || h10.w != 0u) {
                let prod10 = gf128_mul_raw(t_p1[base0 + ib], h10);
                p10.lo ^= prod10.lo;
                p10.hi ^= prod10.hi;
            }
            let h11 = vec4<u32>(
                atomicLoad(&sh_h1[off]),
                atomicLoad(&sh_h1[off + 1u]),
                atomicLoad(&sh_h1[off + 2u]),
                atomicLoad(&sh_h1[off + 3u]),
            );
            if (h11.x != 0u || h11.y != 0u || h11.z != 0u || h11.w != 0u) {
                let prod11 = gf128_mul_raw(t_p1[base1 + ib], h11);
                p11.lo ^= prod11.lo;
                p11.hi ^= prod11.hi;
            }
        }
        let va1 = t_p0[base1 + ia];
        let p1_sum = gf128_reduce_256(U256(p10.lo ^ p11.lo, p10.hi ^ p11.hi));
        local_s2 ^= gf128_mul(va1, p1_sum);
        sh_s0[ia] = local_s0;
        sh_s2[ia] = local_s2;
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
