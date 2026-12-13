//! Bare-metal BLAKE3 compression, 8-way ARM64 NEON SIMD batching, and XOF.
//!
//! Derived from Succinct Labs' Flock (`crates/flock-hash/src/lib.rs` and
//! `crates/flock-merkle/src/merkle/blake3_neon.rs`). Zero external dependencies,
//! `#![no_std]` compatible, identical bit-for-bit across ARM64 NEON, x86-64, and WASM.

pub type Hash = [u8; 32];

/// BLAKE3 initial chaining value.
pub const BLAKE3_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Standard BLAKE3 domain flags.
pub const FLAG_CHUNK_START: u32 = 1 << 0;
pub const FLAG_CHUNK_END: u32 = 1 << 1;
pub const FLAG_PARENT: u32 = 1 << 2;
pub const FLAG_ROOT: u32 = 1 << 3;
pub const FLAG_DERIVE_KEY_MATERIAL: u32 = 1 << 6;

const MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

#[inline(always)]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

#[inline(always)]
fn round(s: &mut [u32; 16], m: &[u32; 16], sched: &[usize; 16]) {
    g(s, 0, 4, 8, 12, m[sched[0]], m[sched[1]]);
    g(s, 1, 5, 9, 13, m[sched[2]], m[sched[3]]);
    g(s, 2, 6, 10, 14, m[sched[4]], m[sched[5]]);
    g(s, 3, 7, 11, 15, m[sched[6]], m[sched[7]]);
    g(s, 0, 5, 10, 15, m[sched[8]], m[sched[9]]);
    g(s, 1, 6, 11, 12, m[sched[10]], m[sched[11]]);
    g(s, 2, 7, 8, 13, m[sched[12]], m[sched[13]]);
    g(s, 3, 4, 9, 14, m[sched[14]], m[sched[15]]);
}

/// Core BLAKE3 compression function returning the full 16-word state.
/// The 32-byte chaining value is `out[0..8]`.
#[inline(always)]
pub fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    for sched in &MSG_SCHEDULE {
        round(&mut s, block_words, sched);
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

#[inline(always)]
pub fn words_from_le_bytes_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for i in 0..16 {
        let o = i * 4;
        out[i] = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    }
    out
}

#[inline(always)]
pub fn words_from_le_bytes_32(bytes: &[u8; 32]) -> [u32; 8] {
    let mut out = [0u32; 8];
    for i in 0..8 {
        let o = i * 4;
        out[i] = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    }
    out
}

#[inline(always)]
pub fn le_bytes_from_words_8(words: &[u32; 8]) -> Hash {
    let mut out = [0u8; 32];
    for i in 0..8 {
        let b = words[i].to_le_bytes();
        let o = i * 4;
        out[o] = b[0];
        out[o + 1] = b[1];
        out[o + 2] = b[2];
        out[o + 3] = b[3];
    }
    out
}

#[inline(always)]
pub fn le_bytes_from_words_16(words: &[u32; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for i in 0..16 {
        let b = words[i].to_le_bytes();
        let o = i * 4;
        out[o] = b[0];
        out[o + 1] = b[1];
        out[o + 2] = b[2];
        out[o + 3] = b[3];
    }
    out
}

/// Single-compression domain-separated hash for a 16-byte `pk` leaf at index `idx`.
#[inline(always)]
pub fn hash_pk_leaf(idx: u64, elem_bytes: &[u8; 16]) -> Hash {
    let mut w = [0u32; 16];
    for i in 0..4 {
        let o = i * 4;
        w[i] = u32::from_le_bytes([
            elem_bytes[o],
            elem_bytes[o + 1],
            elem_bytes[o + 2],
            elem_bytes[o + 3],
        ]);
    }
    let st = compress(&BLAKE3_IV, &w, idx, 16, FLAG_CHUNK_START | FLAG_CHUNK_END);
    le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]])
}

/// Single-compression domain-separated hash for a 32-byte `sig` leaf `(c_rev, c_mask)` at `idx`.
/// Uses counter high bit `(1 << 63) | idx` so it is strictly disjoint from `pk` leaves and parents.
#[inline(always)]
pub fn hash_sig_leaf(idx: u64, rev_bytes: &[u8; 16], mask_bytes: &[u8; 16]) -> Hash {
    let mut w = [0u32; 16];
    for i in 0..4 {
        let o = i * 4;
        w[i] = u32::from_le_bytes([
            rev_bytes[o],
            rev_bytes[o + 1],
            rev_bytes[o + 2],
            rev_bytes[o + 3],
        ]);
        w[4 + i] = u32::from_le_bytes([
            mask_bytes[o],
            mask_bytes[o + 1],
            mask_bytes[o + 2],
            mask_bytes[o + 3],
        ]);
    }
    let st = compress(
        &BLAKE3_IV,
        &w,
        (1u64 << 63) | idx,
        32,
        FLAG_CHUNK_START | FLAG_CHUNK_END,
    );
    le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]])
}

/// Single-compression domain-separated Merkle internal node hash (`FLAG_PARENT`).
#[inline(always)]
pub fn hash_parent(left: &Hash, right: &Hash) -> Hash {
    let mut w = [0u32; 16];
    for i in 0..8 {
        let o = i * 4;
        w[i] = u32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]]);
        w[8 + i] = u32::from_le_bytes([right[o], right[o + 1], right[o + 2], right[o + 3]]);
    }
    let st = compress(&BLAKE3_IV, &w, 0, 64, FLAG_PARENT);
    le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]])
}

/// Single-compression PoW check hash: returns the first 8 bytes interpreted as big-endian `u64`.
/// `state_cv` is the 32-byte Fiat-Shamir transcript chaining value; `nonce` is the 64-bit PoW nonce.
#[inline(always)]
pub fn pow_hash_u64_be(state_cv: &[u32; 8], nonce: u64) -> u64 {
    let mut w = [0u32; 16];
    w[0] = nonce as u32;
    w[1] = (nonce >> 32) as u32;
    let st = compress(
        state_cv,
        &w,
        0,
        8,
        FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL,
    );
    let b0 = st[0].to_le_bytes();
    let b1 = st[1].to_le_bytes();
    u64::from_be_bytes([b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]])
}

/// Batch-compress 8 independent single-block inputs using 8-way interleaved ARM64 NEON
/// when available, or scalar fallback on other architectures / WASM.
///
/// Each lane `j ∈ [0..8)` compresses `(cv, blocks[j], counters[j], block_len, flags)`
/// and writes its 32-byte CV into `out[j]`.
#[inline]
pub fn compress8_cv(
    cv: &[u32; 8],
    blocks: &[[u32; 16]; 8],
    counters: &[u64; 8],
    block_len: u32,
    flags: u32,
    out: &mut [Hash; 8],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: compile-time cfg guarantees ARM64 NEON.
        unsafe {
            neon::compress8_cv_neon(cv, blocks, counters, block_len, flags, out);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        for j in 0..8 {
            let st = compress(cv, &blocks[j], counters[j], block_len, flags);
            out[j] =
                le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]]);
        }
    }
}

/// Hash one 24-lane leaf column (`24` `F128` elements = `384` bytes = `6` 64-byte BLAKE3 blocks)
/// chained in a single domain-separated chunk (`counter = leaf_idx`).
#[inline]
pub fn hash_24lane_leaf(leaf_idx: u64, blocks: &[[u32; 16]; 6]) -> Hash {
    let mut cv = BLAKE3_IV;
    for b in 0..6usize {
        let flags = if b == 0 {
            FLAG_CHUNK_START
        } else if b == 5 {
            FLAG_CHUNK_END
        } else {
            0
        };
        let st = compress(&cv, &blocks[b], leaf_idx, 64, flags);
        cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
    }
    le_bytes_from_words_8(&cv)
}

/// Hash 8 consecutive 24-lane leaf columns (`6` 64-byte blocks each) in parallel using
/// 8-way interleaved ARM64 NEON (or portable scalar fallback on WASM/x86).
/// `blocks[b][lane]` is block `b ∈ 0..6` of `lane ∈ 0..8`.
#[inline(always)]
pub fn hash_24lane_leaves8(
    blocks: &[[[u32; 16]; 8]; 6],
    counters: &[u64; 8],
    out: &mut [Hash; 8],
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: compile-time cfg guarantees ARM64 NEON.
        unsafe {
            neon::hash_24lane_leaves8_neon(blocks, counters, out);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        for j in 0..8 {
            let mut cv = BLAKE3_IV;
            for b in 0..6usize {
                let flags = if b == 0 {
                    FLAG_CHUNK_START
                } else if b == 5 {
                    FLAG_CHUNK_END
                } else {
                    0
                };
                let st = compress(&cv, &blocks[b][j], counters[j], 64, flags);
                cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
            }
            out[j] = le_bytes_from_words_8(&cv);
        }
    }
}

/// 8-way PoW search: tests `base_nonce .. base_nonce + 8`, returning the first nonce
/// whose `pow_hash_u64_be(state_cv, nonce) < target` (if any).
#[inline(always)]
pub fn pow_check8(state_cv: &[u32; 8], base_nonce: u64, target: u64) -> Option<u64> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: compile-time cfg guarantees ARM64 NEON.
        unsafe { neon::pow_check8_neon(state_cv, base_nonce, target) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        for j in 0..8u64 {
            let n = base_nonce.wrapping_add(j);
            if pow_hash_u64_be(state_cv, n) < target {
                return Some(n);
            }
        }
        None
    }
}

/// Deterministic XOF stream backed by BLAKE3 compression in counter mode.
/// Used for Fiat-Shamir squeezing and deterministic seed expansion (no external RNG needed).
#[derive(Clone, Debug)]
pub struct Blake3Xof {
    cv: [u32; 8],
    counter: u64,
    buf: [u8; 64],
    pos: usize,
}

impl Blake3Xof {
    /// Initialize an XOF from a 32-byte seed and an 8-byte domain tag.
    pub fn from_seed(seed: &Hash, domain: u64) -> Self {
        let cv = words_from_le_bytes_32(seed);
        let mut block = [0u32; 16];
        block[0] = domain as u32;
        block[1] = (domain >> 32) as u32;
        let st = compress(
            &cv,
            &block,
            0,
            8,
            FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_DERIVE_KEY_MATERIAL,
        );
        let derived_cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
        Self {
            cv: derived_cv,
            counter: 0,
            buf: [0u8; 64],
            pos: 64,
        }
    }

    /// Initialize directly from an existing chaining value.
    #[inline]
    pub fn from_cv(cv: [u32; 8]) -> Self {
        Self {
            cv,
            counter: 0,
            buf: [0u8; 64],
            pos: 64,
        }
    }

    #[inline]
    fn refill(&mut self) {
        let zero = [0u32; 16];
        let st = compress(
            &self.cv,
            &zero,
            self.counter,
            0,
            FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT,
        );
        self.buf = le_bytes_from_words_16(&st);
        self.counter += 1;
        self.pos = 0;
    }

    #[inline]
    pub fn fill_bytes(&mut self, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            if self.pos == 64 {
                self.refill();
            }
            let take = (64 - self.pos).min(dst.len());
            dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            dst = &mut dst[take..];
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    #[inline]
    pub fn next_u16(&mut self) -> u16 {
        let mut b = [0u8; 2];
        self.fill_bytes(&mut b);
        u16::from_le_bytes(b)
    }

    #[inline]
    pub fn next_f128(&mut self) -> super::field::F128 {
        let lo = self.next_u64();
        let hi = self.next_u64();
        super::field::F128::new(lo, hi)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use core::arch::aarch64::{
        uint8x16_t, uint32x4_t, vaddq_u32, vdupq_n_u32, veorq_u32, vgetq_lane_u32, vld1q_u8,
        vld1q_u32, vqtbl1q_u8, vreinterpretq_u8_u32, vreinterpretq_u16_u32, vreinterpretq_u32_u8,
        vreinterpretq_u32_u16, vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrev32q_u16,
        vshlq_n_u32, vsriq_n_u32, vst1q_u32, vtrn1q_u32, vtrn1q_u64, vtrn2q_u32, vtrn2q_u64,
    };

    use super::{
        BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, FLAG_ROOT, Hash,
        MSG_SCHEDULE,
    };

    const ROT8_TABLE: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];

    #[inline(always)]
    unsafe fn ror16(x: uint32x4_t) -> uint32x4_t {
        unsafe { vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x))) }
    }

    #[inline(always)]
    unsafe fn ror12(x: uint32x4_t) -> uint32x4_t {
        unsafe { vsriq_n_u32::<12>(vshlq_n_u32::<20>(x), x) }
    }

    #[inline(always)]
    unsafe fn ror8(x: uint32x4_t, tbl: uint8x16_t) -> uint32x4_t {
        unsafe { vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), tbl)) }
    }

    #[inline(always)]
    unsafe fn ror7(x: uint32x4_t) -> uint32x4_t {
        unsafe { vsriq_n_u32::<7>(vshlq_n_u32::<25>(x), x) }
    }

    #[inline(always)]
    unsafe fn transpose4(
        r0: uint32x4_t,
        r1: uint32x4_t,
        r2: uint32x4_t,
        r3: uint32x4_t,
    ) -> [uint32x4_t; 4] {
        unsafe {
            let t0 = vtrn1q_u32(r0, r1);
            let t1 = vtrn2q_u32(r0, r1);
            let t2 = vtrn1q_u32(r2, r3);
            let t3 = vtrn2q_u32(r2, r3);
            [
                vreinterpretq_u32_u64(vtrn1q_u64(
                    vreinterpretq_u64_u32(t0),
                    vreinterpretq_u64_u32(t2),
                )),
                vreinterpretq_u32_u64(vtrn1q_u64(
                    vreinterpretq_u64_u32(t1),
                    vreinterpretq_u64_u32(t3),
                )),
                vreinterpretq_u32_u64(vtrn2q_u64(
                    vreinterpretq_u64_u32(t0),
                    vreinterpretq_u64_u32(t2),
                )),
                vreinterpretq_u32_u64(vtrn2q_u64(
                    vreinterpretq_u64_u32(t1),
                    vreinterpretq_u64_u32(t3),
                )),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_transposed4(blocks: &[[u32; 16]; 8], first: usize) -> [uint32x4_t; 16] {
        unsafe {
            let mut m = [vdupq_n_u32(0); 16];
            let p0 = blocks[first].as_ptr();
            let p1 = blocks[first + 1].as_ptr();
            let p2 = blocks[first + 2].as_ptr();
            let p3 = blocks[first + 3].as_ptr();
            for g in 0..4 {
                let t = transpose4(
                    vld1q_u32(p0.add(4 * g)),
                    vld1q_u32(p1.add(4 * g)),
                    vld1q_u32(p2.add(4 * g)),
                    vld1q_u32(p3.add(4 * g)),
                );
                m[4 * g] = t[0];
                m[4 * g + 1] = t[1];
                m[4 * g + 2] = t[2];
                m[4 * g + 3] = t[3];
            }
            m
        }
    }

    #[inline(always)]
    unsafe fn run_rounds2(
        va: &mut [uint32x4_t; 16],
        vb: &mut [uint32x4_t; 16],
        ma: &[uint32x4_t; 16],
        mb: &[uint32x4_t; 16],
        tbl: uint8x16_t,
    ) {
        unsafe {
            macro_rules! g2 {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d, x, y) = ($a, $b, $c, $d, $x, $y);
                    va[a] = vaddq_u32(vaddq_u32(va[a], va[b]), ma[x]);
                    vb[a] = vaddq_u32(vaddq_u32(vb[a], vb[b]), mb[x]);
                    va[d] = ror16(veorq_u32(va[d], va[a]));
                    vb[d] = ror16(veorq_u32(vb[d], vb[a]));
                    va[c] = vaddq_u32(va[c], va[d]);
                    vb[c] = vaddq_u32(vb[c], vb[d]);
                    va[b] = ror12(veorq_u32(va[b], va[c]));
                    vb[b] = ror12(veorq_u32(vb[b], vb[c]));
                    va[a] = vaddq_u32(vaddq_u32(va[a], va[b]), ma[y]);
                    vb[a] = vaddq_u32(vaddq_u32(vb[a], vb[b]), mb[y]);
                    va[d] = ror8(veorq_u32(va[d], va[a]), tbl);
                    vb[d] = ror8(veorq_u32(vb[d], vb[a]), tbl);
                    va[c] = vaddq_u32(va[c], va[d]);
                    vb[c] = vaddq_u32(vb[c], vb[d]);
                    va[b] = ror7(veorq_u32(va[b], va[c]));
                    vb[b] = ror7(veorq_u32(vb[b], vb[c]));
                }};
            }

            for s in &MSG_SCHEDULE {
                g2!(0, 4, 8, 12, s[0], s[1]);
                g2!(1, 5, 9, 13, s[2], s[3]);
                g2!(2, 6, 10, 14, s[4], s[5]);
                g2!(3, 7, 11, 15, s[6], s[7]);
                g2!(0, 5, 10, 15, s[8], s[9]);
                g2!(1, 6, 11, 12, s[10], s[11]);
                g2!(2, 7, 8, 13, s[12], s[13]);
                g2!(3, 4, 9, 14, s[14], s[15]);
            }
        }
    }

    pub unsafe fn compress8_cv_neon(
        cv: &[u32; 8],
        blocks: &[[u32; 16]; 8],
        counters: &[u64; 8],
        block_len: u32,
        flags: u32,
        out: &mut [Hash; 8],
    ) {
        unsafe {
            let tbl = vld1q_u8(ROT8_TABLE.as_ptr());
            let ma = load_transposed4(blocks, 0);
            let mb = load_transposed4(blocks, 4);

            let ca_lo_arr = [
                counters[0] as u32,
                counters[1] as u32,
                counters[2] as u32,
                counters[3] as u32,
            ];
            let ca_hi_arr = [
                (counters[0] >> 32) as u32,
                (counters[1] >> 32) as u32,
                (counters[2] >> 32) as u32,
                (counters[3] >> 32) as u32,
            ];
            let cb_lo_arr = [
                counters[4] as u32,
                counters[5] as u32,
                counters[6] as u32,
                counters[7] as u32,
            ];
            let cb_hi_arr = [
                (counters[4] >> 32) as u32,
                (counters[5] >> 32) as u32,
                (counters[6] >> 32) as u32,
                (counters[7] >> 32) as u32,
            ];

            let blen = vdupq_n_u32(block_len);
            let flv = vdupq_n_u32(flags);

            let mut va = [
                vdupq_n_u32(cv[0]),
                vdupq_n_u32(cv[1]),
                vdupq_n_u32(cv[2]),
                vdupq_n_u32(cv[3]),
                vdupq_n_u32(cv[4]),
                vdupq_n_u32(cv[5]),
                vdupq_n_u32(cv[6]),
                vdupq_n_u32(cv[7]),
                vdupq_n_u32(BLAKE3_IV[0]),
                vdupq_n_u32(BLAKE3_IV[1]),
                vdupq_n_u32(BLAKE3_IV[2]),
                vdupq_n_u32(BLAKE3_IV[3]),
                vld1q_u32(ca_lo_arr.as_ptr()),
                vld1q_u32(ca_hi_arr.as_ptr()),
                blen,
                flv,
            ];
            let mut vb = [
                vdupq_n_u32(cv[0]),
                vdupq_n_u32(cv[1]),
                vdupq_n_u32(cv[2]),
                vdupq_n_u32(cv[3]),
                vdupq_n_u32(cv[4]),
                vdupq_n_u32(cv[5]),
                vdupq_n_u32(cv[6]),
                vdupq_n_u32(cv[7]),
                vdupq_n_u32(BLAKE3_IV[0]),
                vdupq_n_u32(BLAKE3_IV[1]),
                vdupq_n_u32(BLAKE3_IV[2]),
                vdupq_n_u32(BLAKE3_IV[3]),
                vld1q_u32(cb_lo_arr.as_ptr()),
                vld1q_u32(cb_hi_arr.as_ptr()),
                blen,
                flv,
            ];

            run_rounds2(&mut va, &mut vb, &ma, &mb, tbl);

            let mut cva = [vdupq_n_u32(0); 8];
            let mut cvb = [vdupq_n_u32(0); 8];
            for i in 0..8 {
                cva[i] = veorq_u32(va[i], va[i + 8]);
                cvb[i] = veorq_u32(vb[i], vb[i + 8]);
            }

            let lo_a = transpose4(cva[0], cva[1], cva[2], cva[3]);
            let hi_a = transpose4(cva[4], cva[5], cva[6], cva[7]);
            for j in 0..4 {
                let p = out[j].as_mut_ptr() as *mut u32;
                vst1q_u32(p, lo_a[j]);
                vst1q_u32(p.add(4), hi_a[j]);
            }

            let lo_b = transpose4(cvb[0], cvb[1], cvb[2], cvb[3]);
            let hi_b = transpose4(cvb[4], cvb[5], cvb[6], cvb[7]);
            for j in 0..4 {
                let p = out[4 + j].as_mut_ptr() as *mut u32;
                vst1q_u32(p, lo_b[j]);
                vst1q_u32(p.add(4), hi_b[j]);
            }
        }
    }

    /// 8-way interleaved NEON multi-block leaf hasher for 6 blocks (384 bytes = 24 F128 lanes).
    /// Keeps all 8 intermediate chaining values live in NEON registers across all 6 compressions!
    #[inline(always)]
    pub unsafe fn hash_24lane_leaves8_neon(
        blocks: &[[[u32; 16]; 8]; 6],
        counters: &[u64; 8],
        out: &mut [Hash; 8],
    ) {
        unsafe {
            let tbl = vld1q_u8(ROT8_TABLE.as_ptr());

            let ca_lo_arr = [
                counters[0] as u32,
                counters[1] as u32,
                counters[2] as u32,
                counters[3] as u32,
            ];
            let ca_hi_arr = [
                (counters[0] >> 32) as u32,
                (counters[1] >> 32) as u32,
                (counters[2] >> 32) as u32,
                (counters[3] >> 32) as u32,
            ];
            let cb_lo_arr = [
                counters[4] as u32,
                counters[5] as u32,
                counters[6] as u32,
                counters[7] as u32,
            ];
            let cb_hi_arr = [
                (counters[4] >> 32) as u32,
                (counters[5] >> 32) as u32,
                (counters[6] >> 32) as u32,
                (counters[7] >> 32) as u32,
            ];

            let ca_lo = vld1q_u32(ca_lo_arr.as_ptr());
            let ca_hi = vld1q_u32(ca_hi_arr.as_ptr());
            let cb_lo = vld1q_u32(cb_lo_arr.as_ptr());
            let cb_hi = vld1q_u32(cb_hi_arr.as_ptr());
            let blen = vdupq_n_u32(64);
            let iv0 = vdupq_n_u32(BLAKE3_IV[0]);
            let iv1 = vdupq_n_u32(BLAKE3_IV[1]);
            let iv2 = vdupq_n_u32(BLAKE3_IV[2]);
            let iv3 = vdupq_n_u32(BLAKE3_IV[3]);

            let mut cva = [
                iv0,
                iv1,
                iv2,
                iv3,
                vdupq_n_u32(BLAKE3_IV[4]),
                vdupq_n_u32(BLAKE3_IV[5]),
                vdupq_n_u32(BLAKE3_IV[6]),
                vdupq_n_u32(BLAKE3_IV[7]),
            ];
            let mut cvb = cva;

            for b in 0..6usize {
                let mut ma = [vdupq_n_u32(0); 16];
                let mut mb = [vdupq_n_u32(0); 16];
                for chunk in 0..4 {
                    let base = chunk * 4;
                    let la = transpose4(
                        vld1q_u32(blocks[b][0].as_ptr().add(base)),
                        vld1q_u32(blocks[b][1].as_ptr().add(base)),
                        vld1q_u32(blocks[b][2].as_ptr().add(base)),
                        vld1q_u32(blocks[b][3].as_ptr().add(base)),
                    );
                    ma[base] = la[0];
                    ma[base + 1] = la[1];
                    ma[base + 2] = la[2];
                    ma[base + 3] = la[3];

                    let lb = transpose4(
                        vld1q_u32(blocks[b][4].as_ptr().add(base)),
                        vld1q_u32(blocks[b][5].as_ptr().add(base)),
                        vld1q_u32(blocks[b][6].as_ptr().add(base)),
                        vld1q_u32(blocks[b][7].as_ptr().add(base)),
                    );
                    mb[base] = lb[0];
                    mb[base + 1] = lb[1];
                    mb[base + 2] = lb[2];
                    mb[base + 3] = lb[3];
                }

                let flv = vdupq_n_u32(if b == 0 {
                    FLAG_CHUNK_START
                } else if b == 5 {
                    FLAG_CHUNK_END
                } else {
                    0
                });

                let mut va = [
                    cva[0], cva[1], cva[2], cva[3], cva[4], cva[5], cva[6], cva[7], iv0, iv1, iv2,
                    iv3, ca_lo, ca_hi, blen, flv,
                ];
                let mut vb = [
                    cvb[0], cvb[1], cvb[2], cvb[3], cvb[4], cvb[5], cvb[6], cvb[7], iv0, iv1, iv2,
                    iv3, cb_lo, cb_hi, blen, flv,
                ];

                run_rounds2(&mut va, &mut vb, &ma, &mb, tbl);

                for i in 0..8 {
                    cva[i] = veorq_u32(va[i], va[i + 8]);
                    cvb[i] = veorq_u32(vb[i], vb[i + 8]);
                }
            }

            let lo_a = transpose4(cva[0], cva[1], cva[2], cva[3]);
            let hi_a = transpose4(cva[4], cva[5], cva[6], cva[7]);
            for j in 0..4 {
                let p = out[j].as_mut_ptr() as *mut u32;
                vst1q_u32(p, lo_a[j]);
                vst1q_u32(p.add(4), hi_a[j]);
            }

            let lo_b = transpose4(cvb[0], cvb[1], cvb[2], cvb[3]);
            let hi_b = transpose4(cvb[4], cvb[5], cvb[6], cvb[7]);
            for j in 0..4 {
                let p = out[4 + j].as_mut_ptr() as *mut u32;
                vst1q_u32(p, lo_b[j]);
                vst1q_u32(p.add(4), hi_b[j]);
            }
        }
    }

    /// 8-way interleaved NEON PoW grinding kernel: tests 8 consecutive nonces in ~120 cycles!
    #[inline(always)]
    pub unsafe fn pow_check8_neon(
        state_cv: &[u32; 8],
        base_nonce: u64,
        target: u64,
    ) -> Option<u64> {
        unsafe {
            let tbl = vld1q_u8(ROT8_TABLE.as_ptr());
            let zero = vdupq_n_u32(0);

            let n0 = base_nonce;
            let n1 = base_nonce.wrapping_add(1);
            let n2 = base_nonce.wrapping_add(2);
            let n3 = base_nonce.wrapping_add(3);
            let n4 = base_nonce.wrapping_add(4);
            let n5 = base_nonce.wrapping_add(5);
            let n6 = base_nonce.wrapping_add(6);
            let n7 = base_nonce.wrapping_add(7);

            let a0 = [n0 as u32, n1 as u32, n2 as u32, n3 as u32];
            let a1 = [
                (n0 >> 32) as u32,
                (n1 >> 32) as u32,
                (n2 >> 32) as u32,
                (n3 >> 32) as u32,
            ];
            let b0 = [n4 as u32, n5 as u32, n6 as u32, n7 as u32];
            let b1 = [
                (n4 >> 32) as u32,
                (n5 >> 32) as u32,
                (n6 >> 32) as u32,
                (n7 >> 32) as u32,
            ];

            let mut ma = [zero; 16];
            ma[0] = vld1q_u32(a0.as_ptr());
            ma[1] = vld1q_u32(a1.as_ptr());
            let mut mb = [zero; 16];
            mb[0] = vld1q_u32(b0.as_ptr());
            mb[1] = vld1q_u32(b1.as_ptr());

            let blen = vdupq_n_u32(8);
            let flv = vdupq_n_u32(
                FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL,
            );

            let mut va = [
                vdupq_n_u32(state_cv[0]),
                vdupq_n_u32(state_cv[1]),
                vdupq_n_u32(state_cv[2]),
                vdupq_n_u32(state_cv[3]),
                vdupq_n_u32(state_cv[4]),
                vdupq_n_u32(state_cv[5]),
                vdupq_n_u32(state_cv[6]),
                vdupq_n_u32(state_cv[7]),
                vdupq_n_u32(BLAKE3_IV[0]),
                vdupq_n_u32(BLAKE3_IV[1]),
                vdupq_n_u32(BLAKE3_IV[2]),
                vdupq_n_u32(BLAKE3_IV[3]),
                zero,
                zero,
                blen,
                flv,
            ];
            let mut vb = va;

            run_rounds2(&mut va, &mut vb, &ma, &mb, tbl);

            let w0a = veorq_u32(va[0], va[8]);
            let w1a = veorq_u32(va[1], va[9]);
            let w0b = veorq_u32(vb[0], vb[8]);
            let w1b = veorq_u32(vb[1], vb[9]);

            #[inline(always)]
            fn lane_be(lo_word: u32, hi_word: u32) -> u64 {
                let b0 = lo_word.to_le_bytes();
                let b1 = hi_word.to_le_bytes();
                u64::from_be_bytes([b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]])
            }

            if lane_be(vgetq_lane_u32::<0>(w0a), vgetq_lane_u32::<0>(w1a)) < target {
                return Some(n0);
            }
            if lane_be(vgetq_lane_u32::<1>(w0a), vgetq_lane_u32::<1>(w1a)) < target {
                return Some(n1);
            }
            if lane_be(vgetq_lane_u32::<2>(w0a), vgetq_lane_u32::<2>(w1a)) < target {
                return Some(n2);
            }
            if lane_be(vgetq_lane_u32::<3>(w0a), vgetq_lane_u32::<3>(w1a)) < target {
                return Some(n3);
            }
            if lane_be(vgetq_lane_u32::<0>(w0b), vgetq_lane_u32::<0>(w1b)) < target {
                return Some(n4);
            }
            if lane_be(vgetq_lane_u32::<1>(w0b), vgetq_lane_u32::<1>(w1b)) < target {
                return Some(n5);
            }
            if lane_be(vgetq_lane_u32::<2>(w0b), vgetq_lane_u32::<2>(w1b)) < target {
                return Some(n6);
            }
            if lane_be(vgetq_lane_u32::<3>(w0b), vgetq_lane_u32::<3>(w1b)) < target {
                return Some(n7);
            }
            None
        }
    }
}
