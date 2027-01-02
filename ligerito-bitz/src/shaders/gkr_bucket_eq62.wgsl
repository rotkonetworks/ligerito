// BitZ GKR Eq. 62 4-way 256-bucket workgroup shared-memory histogram shader.
// Covers:
//   mode = 0u: Layer `r1 - 1` Round 2 (`split_interleaved_16`)
//   mode = 1u: Layer `r1 - 2` Round 1 (`split_paired_16`)
//   mode = 2u: Layer `r1 - 3` Round 0 (`split_quad_16`)
// Concatenated after `ligerito/src/gpu/shaders/binary_field.wgsl`.
//
// Uses 2 passes of 2x256-bucket SOA histograms in workgroup shared memory:
//   sh_h0:    256 * 4 * 4 =  4096 B
//   sh_h1:    256 * 4 * 4 =  4096 B
//   sh_s0:     16 * 16    =   256 B
//   sh_s2:     16 * 16    =   256 B
//   sh_tp0_0:  16 * 16    =   256 B (cached t_p0[base0..base0+16])
//   sh_tp0_1:  16 * 16    =   256 B (cached t_p0[base1..base1+16])
//   sh_tp1_0:  16 * 16    =   256 B (cached t_p1[base0..base0+16])
//   sh_tp1_1:  16 * 16    =   256 B (cached t_p1[base1..base1+16])
//   sh_p0:     64 * 16    =  1024 B (64-thread parallel H[0] & contraction scratch)
//   sh_p1:     64 * 16    =  1024 B (64-thread parallel H[0] & contraction scratch)
//   Total                 = 11776 B (11.50 KiB, <= 16384 B WebGPU floor).
// SOA histogram layout (`bucket + word * 256u`) eliminates 4-way bank conflicts across 32
// distinct buckets; paired u32 nib16_packed reads halve global loads on both passes; t_p0/t_p1
// slices are cached once in shared memory; all 64 threads participate in both H[0] recovery
// and both contractions.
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
var<workgroup> sh_s0: array<vec4<u32>, 16>;
var<workgroup> sh_s2: array<vec4<u32>, 16>;
var<workgroup> sh_tp0_0: array<vec4<u32>, 16>;
var<workgroup> sh_tp0_1: array<vec4<u32>, 16>;
var<workgroup> sh_tp1_0: array<vec4<u32>, 16>;
var<workgroup> sh_tp1_1: array<vec4<u32>, 16>;
var<workgroup> sh_p0: array<vec4<u32>, 64>;
var<workgroup> sh_p1: array<vec4<u32>, 64>;

fn read_nib16(idx: u32) -> u32 {
    let word = nib16_packed[idx >> 1u];
    return (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

fn load_h0(b: u32) -> vec4<u32> {
    return vec4<u32>(
        atomicLoad(&sh_h0[b]),
        atomicLoad(&sh_h0[b + 256u]),
        atomicLoad(&sh_h0[b + 512u]),
        atomicLoad(&sh_h0[b + 768u]),
    );
}

fn load_h1(b: u32) -> vec4<u32> {
    return vec4<u32>(
        atomicLoad(&sh_h1[b]),
        atomicLoad(&sh_h1[b + 256u]),
        atomicLoad(&sh_h1[b + 512u]),
        atomicLoad(&sh_h1[b + 768u]),
    );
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

fn accum_pass1(w: u32, c: u32, mode: u32) {
    let sp = split_nib16(w, mode);
    let b00 = sp.x | (sp.y << 4u);
    let b01 = sp.x | (sp.w << 4u);
    if (b00 != 0u || b01 != 0u) {
        let ec = eq_c[c];
        if (b00 != 0u) {
            atomicXor(&sh_h0[b00], ec.x);
            atomicXor(&sh_h0[b00 + 256u], ec.y);
            atomicXor(&sh_h0[b00 + 512u], ec.z);
            atomicXor(&sh_h0[b00 + 768u], ec.w);
        }
        if (b01 != 0u) {
            atomicXor(&sh_h1[b01], ec.x);
            atomicXor(&sh_h1[b01 + 256u], ec.y);
            atomicXor(&sh_h1[b01 + 512u], ec.z);
            atomicXor(&sh_h1[b01 + 768u], ec.w);
        }
    }
}

fn accum_pass2(w: u32, c: u32, mode: u32) {
    let sp = split_nib16(w, mode);
    let b10 = sp.z | (sp.y << 4u);
    let b11 = sp.z | (sp.w << 4u);
    if (b10 != 0u || b11 != 0u) {
        let ec = eq_c[c];
        if (b10 != 0u) {
            atomicXor(&sh_h0[b10], ec.x);
            atomicXor(&sh_h0[b10 + 256u], ec.y);
            atomicXor(&sh_h0[b10 + 512u], ec.z);
            atomicXor(&sh_h0[b10 + 768u], ec.w);
        }
        if (b11 != 0u) {
            atomicXor(&sh_h1[b11], ec.x);
            atomicXor(&sh_h1[b11 + 256u], ec.y);
            atomicXor(&sh_h1[b11 + 512u], ec.z);
            atomicXor(&sh_h1[b11 + 768u], ec.w);
        }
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
    let l2 = params.l2;
    let mode = params.mode;
    let row_base = br * l2;
    let base0 = (2u * br) * 16u;
    let base1 = (2u * br + 1u) * 16u;

    // Cache t_p0 and t_p1 slices once across all 64 threads.
    if (lid < 16u) {
        sh_tp0_0[lid] = t_p0[base0 + lid];
    } else if (lid < 32u) {
        sh_tp0_1[lid - 16u] = t_p0[base1 + (lid - 16u)];
    } else if (lid < 48u) {
        sh_tp1_0[lid - 32u] = t_p1[base0 + (lid - 32u)];
    } else {
        sh_tp1_1[lid - 48u] = t_p1[base1 + (lid - 48u)];
    }

    // Pass 1: accumulate H00 (x00 | x10<<4) and H01 (x00 | x11<<4).
    for (var i: u32 = 0u; i < 16u; i += 1u) {
        let idx = lid + i * 64u;
        atomicStore(&sh_h0[idx], 0u);
        atomicStore(&sh_h1[idx], 0u);
    }
    workgroupBarrier();

    if ((l2 & 1u) == 0u) {
        let half_l2 = l2 >> 1u;
        let pair_base = row_base >> 1u;
        var pair = lid;
        while (pair < half_l2) {
            let word = nib16_packed[pair_base + pair];
            if (word != 0u) {
                let w0 = word & 0xFFFFu;
                let w1 = word >> 16u;
                let c0 = pair << 1u;
                if (w0 != 0u) {
                    accum_pass1(w0, c0, mode);
                }
                if (w1 != 0u) {
                    accum_pass1(w1, c0 | 1u, mode);
                }
            }
            pair += 64u;
        }
    } else {
        var c = lid;
        while (c < l2) {
            let w = read_nib16(row_base + c);
            if (w != 0u) {
                accum_pass1(w, c, mode);
            }
            c += 64u;
        }
    }
    workgroupBarrier();

    // 64-thread parallel partial XOR for exact GF(2^128) zero-bucket recovery.
    {
        var acc0 = vec4<u32>(0u);
        var acc1 = vec4<u32>(0u);
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let b = lid + k * 64u;
            if (b != 0u) {
                acc0 ^= load_h0(b);
                acc1 ^= load_h1(b);
            }
        }
        sh_p0[lid] = acc0;
        sh_p1[lid] = acc1;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var h0_z = vec4<u32>(1u, 0u, 0u, 0u);
        var h1_z = vec4<u32>(1u, 0u, 0u, 0u);
        for (var i: u32 = 0u; i < 64u; i += 4u) {
            h0_z ^= sh_p0[i] ^ sh_p0[i + 1u] ^ sh_p0[i + 2u] ^ sh_p0[i + 3u];
            h1_z ^= sh_p1[i] ^ sh_p1[i + 1u] ^ sh_p1[i + 2u] ^ sh_p1[i + 3u];
        }
        atomicStore(&sh_h0[0u], h0_z.x);
        atomicStore(&sh_h0[256u], h0_z.y);
        atomicStore(&sh_h0[512u], h0_z.z);
        atomicStore(&sh_h0[768u], h0_z.w);
        atomicStore(&sh_h1[0u], h1_z.x);
        atomicStore(&sh_h1[256u], h1_z.y);
        atomicStore(&sh_h1[512u], h1_z.z);
        atomicStore(&sh_h1[768u], h1_z.w);
    }
    workgroupBarrier();

    // 64-thread parallel Pass 1 contraction: ia in 0..16, chunk in 0..4 (4 ib each).
    let ia = lid & 15u;
    let chunk = lid >> 4u;
    let ib_start = chunk * 4u;
    let ib_end = ib_start + 4u;

    {
        var p00 = U256(ZERO, ZERO);
        var p01 = U256(ZERO, ZERO);
        for (var ib: u32 = ib_start; ib < ib_end; ib += 1u) {
            let b = ia | (ib << 4u);
            let h00 = load_h0(b);
            if (any(h00 != ZERO)) {
                let prod00 = gf128_mul_raw(sh_tp1_0[ib], h00);
                p00.lo ^= prod00.lo;
                p00.hi ^= prod00.hi;
            }
            let h01 = load_h1(b);
            if (any(h01 != ZERO)) {
                let prod01 = gf128_mul_raw(sh_tp1_1[ib], h01);
                p01.lo ^= prod01.lo;
                p01.hi ^= prod01.hi;
            }
        }
        sh_p0[lid] = gf128_reduce_256(p00);
        sh_p1[lid] = gf128_reduce_256(p01);
    }
    workgroupBarrier();

    var local_s0 = vec4<u32>(0u);
    var local_s2 = vec4<u32>(0u);
    if (lid < 16u) {
        let p00_red = sh_p0[lid] ^ sh_p0[lid + 16u] ^ sh_p0[lid + 32u] ^ sh_p0[lid + 48u];
        let p01_red = sh_p1[lid] ^ sh_p1[lid + 16u] ^ sh_p1[lid + 32u] ^ sh_p1[lid + 48u];
        let va0 = sh_tp0_0[lid];
        local_s0 = gf128_mul(va0, p00_red);
        local_s2 = gf128_mul(va0, p00_red ^ p01_red);
    }

    // Pass 2: accumulate H10 (x01 | x10<<4) and H11 (x01 | x11<<4).
    // Safe to clear sh_h0/sh_h1 without an extra barrier: Pass 1 reads completed before the
    // barrier above, and the lid < 16u block only reads sh_p0/sh_p1/sh_tp0_0.
    for (var i: u32 = 0u; i < 16u; i += 1u) {
        let idx = lid + i * 64u;
        atomicStore(&sh_h0[idx], 0u);
        atomicStore(&sh_h1[idx], 0u);
    }
    workgroupBarrier();

    if ((l2 & 1u) == 0u) {
        let half_l2 = l2 >> 1u;
        let pair_base = row_base >> 1u;
        var pair = lid;
        while (pair < half_l2) {
            let word = nib16_packed[pair_base + pair];
            if (word != 0u) {
                let w0 = word & 0xFFFFu;
                let w1 = word >> 16u;
                let c0 = pair << 1u;
                if (w0 != 0u) {
                    accum_pass2(w0, c0, mode);
                }
                if (w1 != 0u) {
                    accum_pass2(w1, c0 | 1u, mode);
                }
            }
            pair += 64u;
        }
    } else {
        var c = lid;
        while (c < l2) {
            let w = read_nib16(row_base + c);
            if (w != 0u) {
                accum_pass2(w, c, mode);
            }
            c += 64u;
        }
    }
    workgroupBarrier();

    // 64-thread parallel partial XOR for exact GF(2^128) zero-bucket recovery.
    {
        var acc0 = vec4<u32>(0u);
        var acc1 = vec4<u32>(0u);
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let b = lid + k * 64u;
            if (b != 0u) {
                acc0 ^= load_h0(b);
                acc1 ^= load_h1(b);
            }
        }
        sh_p0[lid] = acc0;
        sh_p1[lid] = acc1;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var h0_z = vec4<u32>(1u, 0u, 0u, 0u);
        var h1_z = vec4<u32>(1u, 0u, 0u, 0u);
        for (var i: u32 = 0u; i < 64u; i += 4u) {
            h0_z ^= sh_p0[i] ^ sh_p0[i + 1u] ^ sh_p0[i + 2u] ^ sh_p0[i + 3u];
            h1_z ^= sh_p1[i] ^ sh_p1[i + 1u] ^ sh_p1[i + 2u] ^ sh_p1[i + 3u];
        }
        atomicStore(&sh_h0[0u], h0_z.x);
        atomicStore(&sh_h0[256u], h0_z.y);
        atomicStore(&sh_h0[512u], h0_z.z);
        atomicStore(&sh_h0[768u], h0_z.w);
        atomicStore(&sh_h1[0u], h1_z.x);
        atomicStore(&sh_h1[256u], h1_z.y);
        atomicStore(&sh_h1[512u], h1_z.z);
        atomicStore(&sh_h1[768u], h1_z.w);
    }
    workgroupBarrier();

    // 64-thread parallel Pass 2 contraction: accumulate p10 ^ p11 directly in U256.
    {
        var p1 = U256(ZERO, ZERO);
        for (var ib: u32 = ib_start; ib < ib_end; ib += 1u) {
            let b = ia | (ib << 4u);
            let h10 = load_h0(b);
            if (any(h10 != ZERO)) {
                let prod10 = gf128_mul_raw(sh_tp1_0[ib], h10);
                p1.lo ^= prod10.lo;
                p1.hi ^= prod10.hi;
            }
            let h11 = load_h1(b);
            if (any(h11 != ZERO)) {
                let prod11 = gf128_mul_raw(sh_tp1_1[ib], h11);
                p1.lo ^= prod11.lo;
                p1.hi ^= prod11.hi;
            }
        }
        sh_p0[lid] = gf128_reduce_256(p1);
    }
    workgroupBarrier();

    if (lid < 16u) {
        let p1_sum = sh_p0[lid] ^ sh_p0[lid + 16u] ^ sh_p0[lid + 32u] ^ sh_p0[lid + 48u];
        let va1 = sh_tp0_1[lid];
        local_s2 ^= gf128_mul(va1, p1_sum);
        sh_s0[lid] = local_s0;
        sh_s2[lid] = local_s2;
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
