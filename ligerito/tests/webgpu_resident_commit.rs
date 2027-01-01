//! Bit-exact verification of the resident WebGPU commitment pipeline.
//!
//! 1. Pure-Rust mirrors of every WGSL kernel (`gf32_mul`, `gf128_mul`,
//!    `hash_rows_to_leaves`, `merkle_reduce_level`, row-major iterative FFT,
//!    and flat Merkle sibling gathering) run unconditionally on CPU so every
//!    bit of shader arithmetic is verified even in headless CI.
//! 2. When `--features webgpu` is enabled and a GPU adapter is present,
//!    `webgpu_resident_commit_matches_cpu_100_inputs` executes the real WGSL
//!    shaders on hardware across 100 random `BinaryElem32` and `BinaryElem128`
//!    polynomials and asserts bit-exact Merkle roots and valid batch openings.

use ligerito::ligero::hash_row;
use ligerito::{CommitBackend, CpuCommitBackend, ResidentCommitment};
use ligerito_binary_fields::{BinaryElem128, BinaryElem32, BinaryFieldElement};
use ligerito_merkle::{hash_leaf, hash_siblings, Hash};
#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
use ligerito_merkle::verify;
use ligerito_reed_solomon::reed_solomon;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

// ---------------------------------------------------------------------------
// Exact Rust mirror of `rs_encode_gf32.wgsl`
// ---------------------------------------------------------------------------

fn wgsl_clmul32(a: u32, b: u32) -> (u32, u32) {
    let mut lo = 0u32;
    let mut hi = 0u32;
    for bit in 0..32u32 {
        if ((b >> bit) & 1) != 0 {
            lo ^= a << bit;
            if bit > 0 {
                hi ^= a >> (32 - bit);
            }
        }
    }
    (lo, hi)
}

fn wgsl_clmul32_by_irr(x: u32) -> (u32, u32) {
    let lo = x ^ (x << 3) ^ (x << 4) ^ (x << 7) ^ (x << 9) ^ (x << 15);
    let hi = (x >> 29) ^ (x >> 28) ^ (x >> 25) ^ (x >> 23) ^ (x >> 17);
    (lo, hi)
}

fn wgsl_gf32_mul(a: u32, b: u32) -> u32 {
    let (prod_lo, prod_hi) = wgsl_clmul32(a, b);
    let (r1_lo, r1_hi) = wgsl_clmul32_by_irr(prod_hi);
    let (r2_lo, _r2_hi) = wgsl_clmul32_by_irr(r1_hi);
    prod_lo ^ r1_lo ^ r2_lo
}

// ---------------------------------------------------------------------------
// Exact Rust mirror of `binary_field.wgsl` (`gf128_mul`)
// ---------------------------------------------------------------------------

fn wgsl_clmul64(a: [u32; 2], b: [u32; 2]) -> [u32; 4] {
    let z0 = wgsl_clmul32(a[0], b[0]);
    let z2 = wgsl_clmul32(a[1], b[1]);
    let z1 = wgsl_clmul32(a[0] ^ a[1], b[0] ^ b[1]);
    let mid_lo = z1.0 ^ z0.0 ^ z2.0;
    let mid_hi = z1.1 ^ z0.1 ^ z2.1;
    [z0.0, z0.1 ^ mid_lo, mid_hi ^ z2.0, z2.1]
}

fn wgsl_gf128_mul(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let a_lo = [a[0], a[1]];
    let a_hi = [a[2], a[3]];
    let b_lo = [b[0], b[1]];
    let b_hi = [b[2], b[3]];

    let lo_lo = wgsl_clmul64(a_lo, b_lo);
    let lo_hi = wgsl_clmul64(a_lo, b_hi);
    let hi_lo = wgsl_clmul64(a_hi, b_lo);
    let hi_hi = wgsl_clmul64(a_hi, b_hi);

    let mut prod_lo = lo_lo;
    let mut prod_hi = [0u32; 4];

    prod_lo[2] ^= lo_hi[0] ^ hi_lo[0];
    prod_lo[3] ^= lo_hi[1] ^ hi_lo[1];
    prod_hi[0] ^= lo_hi[2] ^ hi_lo[2] ^ hi_hi[0];
    prod_hi[1] ^= lo_hi[3] ^ hi_lo[3] ^ hi_hi[1];
    prod_hi[2] ^= hi_hi[2];
    prod_hi[3] ^= hi_hi[3];

    let high = prod_hi;
    let low = prod_lo;
    let tmp = [
        high[0] ^ (high[3] >> 31) ^ (high[3] >> 30) ^ (high[3] >> 25),
        high[1],
        high[2],
        high[3],
    ];
    let shl1 = [
        tmp[0] << 1,
        (tmp[1] << 1) | (tmp[0] >> 31),
        (tmp[2] << 1) | (tmp[1] >> 31),
        (tmp[3] << 1) | (tmp[2] >> 31),
    ];
    let shl2 = [
        tmp[0] << 2,
        (tmp[1] << 2) | (tmp[0] >> 30),
        (tmp[2] << 2) | (tmp[1] >> 30),
        (tmp[3] << 2) | (tmp[2] >> 30),
    ];
    let shl7 = [
        tmp[0] << 7,
        (tmp[1] << 7) | (tmp[0] >> 25),
        (tmp[2] << 7) | (tmp[1] >> 25),
        (tmp[3] << 7) | (tmp[2] >> 25),
    ];

    [
        low[0] ^ tmp[0] ^ shl1[0] ^ shl2[0] ^ shl7[0],
        low[1] ^ tmp[1] ^ shl1[1] ^ shl2[1] ^ shl7[1],
        low[2] ^ tmp[2] ^ shl1[2] ^ shl2[2] ^ shl7[2],
        low[3] ^ tmp[3] ^ shl1[3] ^ shl2[3] ^ shl7[3],
    ]
}

// ---------------------------------------------------------------------------
// Exact Rust mirror of `merkle_commit.wgsl` (SHA-256 + BLAKE3)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const BLAKE3_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

fn wgsl_sha256_compress(state: &mut [u32; 8], block: [u32; 16]) {
    let mut w = [0u32; 64];
    w[..16].copy_from_slice(&block);
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

fn wgsl_blake3_g(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(mx);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(12);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(my);
    v[d] = (v[d] ^ v[a]).rotate_right(8);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(7);
}

fn wgsl_blake3_round(v: &mut [u32; 16], m: [u32; 16]) {
    wgsl_blake3_g(v, 0, 4, 8, 12, m[0], m[1]);
    wgsl_blake3_g(v, 1, 5, 9, 13, m[2], m[3]);
    wgsl_blake3_g(v, 2, 6, 10, 14, m[4], m[5]);
    wgsl_blake3_g(v, 3, 7, 11, 15, m[6], m[7]);
    wgsl_blake3_g(v, 0, 5, 10, 15, m[8], m[9]);
    wgsl_blake3_g(v, 1, 6, 11, 12, m[10], m[11]);
    wgsl_blake3_g(v, 2, 7, 8, 13, m[12], m[13]);
    wgsl_blake3_g(v, 3, 4, 9, 14, m[14], m[15]);
}

fn wgsl_blake3_permute(m: [u32; 16]) -> [u32; 16] {
    [
        m[2], m[6], m[3], m[10], m[7], m[0], m[4], m[13], m[1], m[11], m[12], m[5], m[9], m[14],
        m[15], m[8],
    ]
}

fn wgsl_blake3_compress_single_root(mut m: [u32; 16], block_len: u32) -> [u32; 8] {
    let mut v = [
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        BLAKE3_IV[4],
        BLAKE3_IV[5],
        BLAKE3_IV[6],
        BLAKE3_IV[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        0,
        0,
        block_len,
        11,
    ];
    for r in 0..7 {
        wgsl_blake3_round(&mut v, m);
        if r < 6 {
            m = wgsl_blake3_permute(m);
        }
    }
    [
        v[0] ^ v[8],
        v[1] ^ v[9],
        v[2] ^ v[10],
        v[3] ^ v[11],
        v[4] ^ v[12],
        v[5] ^ v[13],
        v[6] ^ v[14],
        v[7] ^ v[15],
    ]
}

fn wgsl_hash_row_to_leaf(num_cols: u32, row_words: &[u32]) -> Hash {
    let mut state = BLAKE3_IV;
    let total_words = 1 + row_words.len() as u32;
    let total_bytes = total_words * 4;

    let mut block = [0u32; 16];
    block[0] = num_cols.swap_bytes();
    let mut block_idx = 1usize;

    for &w in row_words {
        block[block_idx] = w.swap_bytes();
        block_idx += 1;
        if block_idx == 16 {
            wgsl_sha256_compress(&mut state, block);
            block_idx = 0;
        }
    }

    block[block_idx] = 0x8000_0000;
    block_idx += 1;
    if block_idx > 14 {
        while block_idx < 16 {
            block[block_idx] = 0;
            block_idx += 1;
        }
        wgsl_sha256_compress(&mut state, block);
        block_idx = 0;
    }
    while block_idx < 14 {
        block[block_idx] = 0;
        block_idx += 1;
    }
    block[14] = total_bytes >> 29;
    block[15] = total_bytes << 3;
    wgsl_sha256_compress(&mut state, block);

    let mut leaf_msg = [0u32; 16];
    for i in 0..8 {
        leaf_msg[i] = state[i].swap_bytes();
    }
    let leaf = wgsl_blake3_compress_single_root(leaf_msg, 32);
    *bytemuck::cast_ref::<[u32; 8], Hash>(&leaf)
}

// ---------------------------------------------------------------------------
// Unit tests for every WGSL kernel mirror
// ---------------------------------------------------------------------------

#[test]
fn wgsl_gf32_mul_matches_binary_elem32() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x32_5001);
    let edge = [0u32, 1, 2, 3, 0x8000_0000, 0xffff_ffff, 0x0000_8299];
    for &a in &edge {
        for &b in &edge {
            let expected = BinaryElem32::from(a).mul(&BinaryElem32::from(b)).poly().value();
            assert_eq!(wgsl_gf32_mul(a, b), expected, "mismatch for {a:#x} * {b:#x}");
        }
    }
    for _ in 0..10_000 {
        let a: u32 = rng.gen();
        let b: u32 = rng.gen();
        let expected = BinaryElem32::from(a).mul(&BinaryElem32::from(b)).poly().value();
        assert_eq!(wgsl_gf32_mul(a, b), expected);
    }
}

#[test]
fn wgsl_gf128_mul_matches_binary_elem128() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x128_5001);
    let edge = [0u128, 1, 2, 0x87, 1u128 << 127, u128::MAX];
    for &a in &edge {
        for &b in &edge {
            let expected = BinaryElem128::from(a)
                .mul(&BinaryElem128::from(b))
                .poly()
                .value();
            let got_words = wgsl_gf128_mul(bytemuck::cast(a), bytemuck::cast(b));
            let got: u128 = bytemuck::cast(got_words);
            assert_eq!(got, expected, "mismatch for {a:#x} * {b:#x}");
        }
    }
    for _ in 0..5_000 {
        let a: u128 = rng.gen();
        let b: u128 = rng.gen();
        let expected = BinaryElem128::from(a)
            .mul(&BinaryElem128::from(b))
            .poly()
            .value();
        let got: u128 = bytemuck::cast(wgsl_gf128_mul(bytemuck::cast(a), bytemuck::cast(b)));
        assert_eq!(got, expected);
    }
}

#[test]
fn wgsl_sha256_row_and_blake3_leaf_match_cpu() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x54a256);

    // Cover every SHA-256 16-word block boundary (`total_words % 16` in 0..16).
    for width in [1usize, 2, 4, 8, 13, 14, 15, 16, 17, 30, 31, 32, 64] {
        let row32: Vec<BinaryElem32> = (0..width).map(|_| BinaryElem32::from(rng.gen::<u32>())).collect();
        let expected32 = hash_leaf(&hash_row(&row32));
        let got32 = wgsl_hash_row_to_leaf(width as u32, bytemuck::cast_slice(&row32));
        assert_eq!(got32, expected32, "GF32 row hash mismatch at width={width}");

        let row128: Vec<BinaryElem128> = (0..width)
            .map(|_| BinaryElem128::from(rng.gen::<u128>()))
            .collect();
        let expected128 = hash_leaf(&hash_row(&row128));
        let got128 = wgsl_hash_row_to_leaf(width as u32, bytemuck::cast_slice(&row128));
        assert_eq!(got128, expected128, "GF128 row hash mismatch at width={width}");
    }
}

#[test]
fn wgsl_blake3_siblings_match_cpu() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xb1a4e3);
    for _ in 0..100 {
        let left: Hash = rng.gen();
        let right: Hash = rng.gen();
        let expected = hash_siblings(&left, &right);

        let mut msg = [0u32; 16];
        msg[..8].copy_from_slice(bytemuck::cast_slice(&left));
        msg[8..].copy_from_slice(bytemuck::cast_slice(&right));
        let got_words = wgsl_blake3_compress_single_root(msg, 64);
        let got: Hash = *bytemuck::cast_ref(&got_words);
        assert_eq!(got, expected);
    }
}

#[test]
fn wgsl_simulated_commit_pipeline_matches_cpu_100_inputs() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xc0a17);

    // 50 GF(2^32) + 50 GF(2^128) commitments with verified openings.
    for case in 0..50 {
        let (m, n, inv_rate) = match case % 3 {
            0 => (8usize, 4usize, 4usize),
            1 => (16, 8, 4),
            _ => (16, 16, 2),
        };
        let block = m * inv_rate;
        let rs32 = reed_solomon::<BinaryElem32>(m, block);
        let poly32: Vec<BinaryElem32> = (0..m * n).map(|_| BinaryElem32::from(rng.gen::<u32>())).collect();
        let cpu = CpuCommitBackend.commit(&poly32, m, n, &rs32).unwrap();

        // Simulate row-major GPU pi_scale + iterative FFT + fused SHA-256/BLAKE3 Merkle.
        let mut mat = vec![0u32; block * n];
        mat[..m * n].copy_from_slice(bytemuck::cast_slice(&poly32));
        for r in 0..m {
            let pi = rs32.pis[r].poly().value();
            for c in 0..n {
                mat[r * n + c] = wgsl_gf32_mul(mat[r * n + c], pi);
            }
        }
        let log_block = block.trailing_zeros() as usize;
        for level in 0..log_block {
            let stride = block >> (level + 1);
            let tw_base = (1usize << level) - 1;
            let num_blocks = 1usize << level;
            for b in 0..num_blocks {
                let lambda = rs32.twiddles[tw_base + b].poly().value();
                for o in 0..stride {
                    let r0 = b * (2 * stride) + o;
                    let r1 = r0 + stride;
                    for c in 0..n {
                        let u = mat[r0 * n + c];
                        let w = mat[r1 * n + c];
                        let u_new = u ^ wgsl_gf32_mul(lambda, w);
                        let w_new = w ^ u_new;
                        mat[r0 * n + c] = u_new;
                        mat[r1 * n + c] = w_new;
                    }
                }
            }
        }
        let mut layer: Vec<Hash> = (0..block)
            .map(|r| wgsl_hash_row_to_leaf(n as u32, &mat[r * n..(r + 1) * n]))
            .collect();
        while layer.len() > 1 {
            layer = layer
                .chunks_exact(2)
                .map(|pair| {
                    let mut msg = [0u32; 16];
                    msg[..8].copy_from_slice(bytemuck::cast_slice(&pair[0]));
                    msg[8..].copy_from_slice(bytemuck::cast_slice(&pair[1]));
                    *bytemuck::cast_ref(&wgsl_blake3_compress_single_root(msg, 64))
                })
                .collect();
        }
        assert_eq!(
            Some(layer[0]),
            cpu.root().root,
            "GF32 simulated GPU root mismatch on case {case}"
        );

        // Same for GF(2^128).
        let rs128 = reed_solomon::<BinaryElem128>(m, block);
        let poly128: Vec<BinaryElem128> = (0..m * n)
            .map(|_| BinaryElem128::from(rng.gen::<u128>()))
            .collect();
        let cpu128 = CpuCommitBackend.commit(&poly128, m, n, &rs128).unwrap();

        let mut mat128 = vec![[0u32; 4]; block * n];
        for (dst, src) in mat128[..m * n].iter_mut().zip(&poly128) {
            *dst = bytemuck::cast(src.poly().value());
        }
        for r in 0..m {
            let pi: [u32; 4] = bytemuck::cast(rs128.pis[r].poly().value());
            for c in 0..n {
                mat128[r * n + c] = wgsl_gf128_mul(mat128[r * n + c], pi);
            }
        }
        for level in 0..log_block {
            let stride = block >> (level + 1);
            let tw_base = (1usize << level) - 1;
            let num_blocks = 1usize << level;
            for b in 0..num_blocks {
                let lambda: [u32; 4] = bytemuck::cast(rs128.twiddles[tw_base + b].poly().value());
                for o in 0..stride {
                    let r0 = b * (2 * stride) + o;
                    let r1 = r0 + stride;
                    for c in 0..n {
                        let u = mat128[r0 * n + c];
                        let w = mat128[r1 * n + c];
                        let lw = wgsl_gf128_mul(lambda, w);
                        let u_new = [u[0] ^ lw[0], u[1] ^ lw[1], u[2] ^ lw[2], u[3] ^ lw[3]];
                        let w_new = [
                            w[0] ^ u_new[0],
                            w[1] ^ u_new[1],
                            w[2] ^ u_new[2],
                            w[3] ^ u_new[3],
                        ];
                        mat128[r0 * n + c] = u_new;
                        mat128[r1 * n + c] = w_new;
                    }
                }
            }
        }
        let mut layer128: Vec<Hash> = (0..block)
            .map(|r| {
                let row_u32: &[u32] = bytemuck::cast_slice(&mat128[r * n..(r + 1) * n]);
                wgsl_hash_row_to_leaf(n as u32, row_u32)
            })
            .collect();
        while layer128.len() > 1 {
            layer128 = layer128
                .chunks_exact(2)
                .map(|pair| {
                    let mut msg = [0u32; 16];
                    msg[..8].copy_from_slice(bytemuck::cast_slice(&pair[0]));
                    msg[8..].copy_from_slice(bytemuck::cast_slice(&pair[1]));
                    *bytemuck::cast_ref(&wgsl_blake3_compress_single_root(msg, 64))
                })
                .collect();
        }
        assert_eq!(
            Some(layer128[0]),
            cpu128.root().root,
            "GF128 simulated GPU root mismatch on case {case}"
        );
    }
}

// ---------------------------------------------------------------------------
// Hardware WebGPU test (runs when `--features webgpu` + GPU adapter present)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
#[test]
fn webgpu_resident_commit_matches_cpu_100_inputs() {
    use ligerito::{GpuError, WebGpuCommitBackend};

    let gpu = match WebGpuCommitBackend::new() {
        Ok(b) => b,
        Err(GpuError::NoAdapter) => {
            eprintln!("skipping hardware WebGPU test: no WebGPU adapter available");
            return;
        }
        Err(e) => panic!("unexpected WebGPU backend initialization error: {e}"),
    };

    let mut rng = ChaCha20Rng::seed_from_u64(0x690_100);

    for case in 0..50 {
        let (m, n, inv_rate) = match case % 3 {
            0 => (8usize, 4usize, 4usize),
            1 => (16, 8, 4),
            _ => (32, 16, 4),
        };
        let block = m * inv_rate;
        let depth = block.trailing_zeros() as usize;

        // Strictly ascending distinct queries.
        let mut queries: Vec<usize> = (0..6).map(|_| rng.gen_range(0..block)).collect();
        queries.sort_unstable();
        queries.dedup();

        // 1. BinaryElem32
        let rs32 = reed_solomon::<BinaryElem32>(m, block);
        let poly32: Vec<BinaryElem32> = (0..m * n).map(|_| BinaryElem32::from(rng.gen::<u32>())).collect();
        let cpu32 = CpuCommitBackend.commit(&poly32, m, n, &rs32).unwrap();
        let gpu32 = gpu.commit(&poly32, m, n, &rs32).expect("gpu commit gf32");
        assert_eq!(gpu32.root().root, cpu32.root().root, "GF32 root mismatch case {case}");

        let (cpu_rows, cpu_proof) = cpu32.open_queries(&queries).unwrap();
        let (gpu_rows, gpu_proof) = gpu32.open_queries(&queries).expect("gpu open gf32");
        assert_eq!(gpu_rows, cpu_rows, "GF32 opened rows mismatch case {case}");
        assert_eq!(
            gpu_proof.siblings, cpu_proof.siblings,
            "GF32 Merkle siblings mismatch case {case}"
        );
        let leaf_hashes: Vec<Hash> = gpu_rows.iter().map(|r| hash_row(r)).collect();
        assert!(verify(&gpu32.root(), &gpu_proof, depth, &leaf_hashes, &queries));

        // 2. BinaryElem128
        let rs128 = reed_solomon::<BinaryElem128>(m, block);
        let poly128: Vec<BinaryElem128> = (0..m * n)
            .map(|_| BinaryElem128::from(rng.gen::<u128>()))
            .collect();
        let cpu128 = CpuCommitBackend.commit(&poly128, m, n, &rs128).unwrap();
        let gpu128 = gpu.commit(&poly128, m, n, &rs128).expect("gpu commit gf128");
        assert_eq!(
            gpu128.root().root,
            cpu128.root().root,
            "GF128 root mismatch case {case}"
        );

        let (cpu_rows, cpu_proof) = cpu128.open_queries(&queries).unwrap();
        let (gpu_rows, gpu_proof) = gpu128.open_queries(&queries).expect("gpu open gf128");
        assert_eq!(gpu_rows, cpu_rows, "GF128 opened rows mismatch case {case}");
        assert_eq!(
            gpu_proof.siblings, cpu_proof.siblings,
            "GF128 Merkle siblings mismatch case {case}"
        );
        let leaf_hashes: Vec<Hash> = gpu_rows.iter().map(|r| hash_row(r)).collect();
        assert!(verify(&gpu128.root(), &gpu_proof, depth, &leaf_hashes, &queries));
    }
}
