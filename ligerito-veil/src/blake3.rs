//! Bare-metal BLAKE3 compression, XOF, and multi-way SIMD batching
//! (16-way AVX-512F, 8-way AVX2, 8-way ARM64 NEON, and portable scalar).
//!
//! `#![no_std]` compatible, zero external dependencies, bit-for-bit identical across
//! AVX-512, AVX2, NEON, WASM, and scalar targets — and wire-compatible with
//! `angeris/silly-ligerito-veil-signature`.

use ligerito_binary_fields::BinaryElem128;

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

// ===========================================================================
// Pluggable BLAKE3 SIMD Capability Tokens (runtime-detected under `std`,
// compile-time checked under `no_std`, matching `commonware-simd`).
// ===========================================================================

/// Zero-sized token proving x86-64 AVX-512F support (16-way BLAKE3).
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug)]
pub struct Blake3X86Avx512(());

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
impl Blake3X86Avx512 {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("avx512f");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "avx512f");
        ok.then_some(Self(()))
    }

    #[inline(always)]
    pub fn compress16_cv(
        self,
        cv: &[u32; 8],
        blocks: &[[u32; 16]; 16],
        counters: &[u64; 16],
        block_len: u32,
        flags: u32,
        out: &mut [Hash; 16],
    ) {
        unsafe { avx512::compress16_cv_avx512(cv, blocks, counters, block_len, flags, out) }
    }

    #[inline(always)]
    pub fn pow_check16(self, state_cv: &[u32; 8], base_nonce: u64, bits: u32) -> Option<u64> {
        unsafe { avx512::pow_check16_avx512(state_cv, base_nonce, bits) }
    }

    #[inline]
    pub fn grind_pow_search(self, state_cv: &[u32; 8], bits: u32) -> u64 {
        unsafe { avx512::grind_pow_avx512(state_cv, bits) }
    }
}

/// Zero-sized token proving x86-64 AVX2 support (8-way BLAKE3).
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug)]
pub struct Blake3X86Avx2(());

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
impl Blake3X86Avx2 {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "avx2");
        ok.then_some(Self(()))
    }

    #[inline(always)]
    pub fn compress8_cv(
        self,
        cv: &[u32; 8],
        blocks: &[[u32; 16]; 8],
        counters: &[u64; 8],
        block_len: u32,
        flags: u32,
        out: &mut [Hash; 8],
    ) {
        unsafe { avx2::compress8_cv_avx2(cv, blocks, counters, block_len, flags, out) }
    }

    #[inline(always)]
    pub fn pow_check8(self, state_cv: &[u32; 8], base_nonce: u64, bits: u32) -> Option<u64> {
        unsafe { avx2::pow_check8_avx2(state_cv, base_nonce, bits) }
    }

    #[inline]
    pub fn grind_pow_search(self, state_cv: &[u32; 8], bits: u32) -> u64 {
        unsafe { avx2::grind_pow_avx2(state_cv, bits) }
    }
}

/// Zero-sized token proving AArch64 NEON support (8-way BLAKE3).
#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
#[derive(Clone, Copy, Debug)]
pub struct Blake3Neon(());

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
impl Blake3Neon {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "neon");
        ok.then_some(Self(()))
    }

    #[inline(always)]
    pub fn compress8_cv(
        self,
        cv: &[u32; 8],
        blocks: &[[u32; 16]; 8],
        counters: &[u64; 8],
        block_len: u32,
        flags: u32,
        out: &mut [Hash; 8],
    ) {
        unsafe { neon::compress8_cv_neon(cv, blocks, counters, block_len, flags, out) }
    }

    #[inline(always)]
    pub fn pow_check8(self, state_cv: &[u32; 8], base_nonce: u64, target: u64) -> Option<u64> {
        unsafe { neon::pow_check8_neon(state_cv, base_nonce, target) }
    }

    #[inline]
    pub fn grind_pow_search(self, state_cv: &[u32; 8], target: u64) -> u64 {
        unsafe { neon::grind_pow_neon(state_cv, target) }
    }
}

/// Return the human-readable name of the active BLAKE3 SIMD backend on this CPU.
pub fn active_backend_name() -> &'static str {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if Blake3X86Avx512::new().is_some() {
            return "x86-avx512f (16-way)";
        }
        if Blake3X86Avx2::new().is_some() {
            return "x86-avx2 (8-way)";
        }
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    {
        if Blake3Neon::new().is_some() {
            return "aarch64-neon (8-way)";
        }
    }
    "portable (1-way)"
}

/// Batch-compress 16 independent single-block inputs using 16-way AVX-512F when available,
/// falling back to 2×8-way AVX2 / NEON or scalar.
#[inline]
pub fn compress16_cv(
    cv: &[u32; 8],
    blocks: &[[u32; 16]; 16],
    counters: &[u64; 16],
    block_len: u32,
    flags: u32,
    out: &mut [Hash; 16],
) {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if let Some(tok) = Blake3X86Avx512::new() {
        tok.compress16_cv(cv, blocks, counters, block_len, flags, out);
        return;
    }

    let b0: &[[u32; 16]; 8] = blocks[0..8].try_into().unwrap();
    let b1: &[[u32; 16]; 8] = blocks[8..16].try_into().unwrap();
    let c0: &[u64; 8] = counters[0..8].try_into().unwrap();
    let c1: &[u64; 8] = counters[8..16].try_into().unwrap();
    let (o0, o1) = out.split_at_mut(8);
    compress8_cv(cv, b0, c0, block_len, flags, o0.try_into().unwrap());
    compress8_cv(cv, b1, c1, block_len, flags, o1.try_into().unwrap());
}

/// Batch-compress 8 independent single-block inputs using AVX2 / NEON or scalar fallback.
#[inline]
pub fn compress8_cv(
    cv: &[u32; 8],
    blocks: &[[u32; 16]; 8],
    counters: &[u64; 8],
    block_len: u32,
    flags: u32,
    out: &mut [Hash; 8],
) {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if let Some(tok) = Blake3X86Avx2::new() {
        tok.compress8_cv(cv, blocks, counters, block_len, flags, out);
        return;
    }

    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if let Some(tok) = Blake3Neon::new() {
        tok.compress8_cv(cv, blocks, counters, block_len, flags, out);
        return;
    }

    for j in 0..8 {
        let st = compress(cv, &blocks[j], counters[j], block_len, flags);
        out[j] =
            le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]]);
    }
}

/// 16 independent single-chunk hashes of `NB` (>= 1) full 64-byte blocks
/// (`blocks[b][lane]`, `CHUNK_START` on block 0, `CHUNK_END` on the last, no `ROOT`), the leaf
/// hash used by the VEIL v2 24-lane Merkle tree. AVX-512 16-way / AVX2 2×8-way / scalar.
pub fn hash_chunks16<const NB: usize>(
    blocks: &[[[u32; 16]; 16]; NB],
    counters: &[u64; 16],
    out: &mut [Hash; 16],
) {
    const { assert!(NB >= 1) };
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if Blake3X86Avx512::new().is_some() {
            // SAFETY: AVX-512F detected.
            unsafe { avx512::hash_chunks16_avx512(blocks, counters, out) };
            return;
        }
        if Blake3X86Avx2::new().is_some() {
            let mut half = [[[0u32; 16]; 8]; NB];
            for g in 0..2 {
                for (dst, src) in half.iter_mut().zip(blocks) {
                    dst.copy_from_slice(&src[8 * g..8 * g + 8]);
                }
                let c: &[u64; 8] = counters[8 * g..8 * g + 8].try_into().unwrap();
                let o: &mut [Hash; 8] = (&mut out[8 * g..8 * g + 8]).try_into().unwrap();
                // SAFETY: AVX2 detected.
                unsafe { avx2::hash_chunks8_avx2(&half, c, o) };
            }
            return;
        }
    }
    hash_chunks16_scalar(blocks, counters, out);
}

/// Portable reference for [`hash_chunks16`].
pub fn hash_chunks16_scalar<const NB: usize>(
    blocks: &[[[u32; 16]; 16]; NB],
    counters: &[u64; 16],
    out: &mut [Hash; 16],
) {
    let last = NB - 1;
    for lane in 0..16 {
        let mut cv = BLAKE3_IV;
        for (b, blk) in blocks.iter().enumerate() {
            let flags = if b == 0 { FLAG_CHUNK_START } else { 0 } | if b == last { FLAG_CHUNK_END } else { 0 };
            let st = compress(&cv, &blk[lane], counters[lane], 64, flags);
            cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
        }
        out[lane] = le_bytes_from_words_8(&cv);
    }
}

/// 16-way PoW search: tests `base_nonce .. base_nonce + 16`, returning the first nonce
/// whose `pow_hash_u64_be(state_cv, nonce) < target` (`1 <= bits <= 32`, `target = 1 << (64 - bits)`).
#[inline(always)]
pub fn pow_check16(state_cv: &[u32; 8], base_nonce: u64, bits: u32, target: u64) -> Option<u64> {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if let Some(tok) = Blake3X86Avx512::new() {
        let _ = target;
        return tok.pow_check16(state_cv, base_nonce, bits);
    }

    if let Some(n) = pow_check8(state_cv, base_nonce, bits, target) {
        return Some(n);
    }
    pow_check8(state_cv, base_nonce.wrapping_add(8), bits, target)
}

/// 8-way PoW search: tests `base_nonce .. base_nonce + 8`.
#[inline(always)]
pub fn pow_check8(state_cv: &[u32; 8], base_nonce: u64, bits: u32, target: u64) -> Option<u64> {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if let Some(tok) = Blake3X86Avx2::new() {
        let _ = target;
        return tok.pow_check8(state_cv, base_nonce, bits);
    }

    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if let Some(tok) = Blake3Neon::new() {
        let _ = bits;
        return tok.pow_check8(state_cv, base_nonce, target);
    }

    let _ = bits;
    for j in 0..8u64 {
        let n = base_nonce.wrapping_add(j);
        if pow_hash_u64_be(state_cv, n) < target {
            return Some(n);
        }
    }
    None
}

/// Whole-loop PoW search: enters the active SIMD `#[target_feature]` scope ONCE
/// for the entire nonce scan (zero per-iteration feature checks).
#[inline]
pub fn grind_pow_search(state_cv: &[u32; 8], bits: u32, target: u64) -> u64 {
    #[cfg(not(all(feature = "hardware-accel", target_arch = "x86_64")))]
    let _ = bits; // x86 kernels take `bits`; NEON and scalar compare against `target`
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if let Some(tok) = Blake3X86Avx512::new() {
            return tok.grind_pow_search(state_cv, bits);
        }
        if let Some(tok) = Blake3X86Avx2::new() {
            return tok.grind_pow_search(state_cv, bits);
        }
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if let Some(tok) = Blake3Neon::new() {
        return tok.grind_pow_search(state_cv, target);
    }

    let mut nonce = 0u64;
    loop {
        if pow_hash_u64_be(state_cv, nonce) < target {
            return nonce;
        }
        nonce = nonce.wrapping_add(1);
    }
}

/// Deterministic XOF stream backed by BLAKE3 compression in counter mode.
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
    pub fn next_f128(&mut self) -> BinaryElem128 {
        let lo = self.next_u64();
        let hi = self.next_u64();
        BinaryElem128::from_value((lo as u128) | ((hi as u128) << 64))
    }
}

// ===========================================================================
// 16-way AVX-512F BLAKE3 Kernel (x86_64)
// Uses single-instruction `_mm512_ror_epi32` for all 4 rotations (16, 12, 8, 7)
// and keeps all 16 state vectors in ZMM registers with zero spills.
// ===========================================================================
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod avx512 {
    use core::arch::x86_64::*;

    use super::{
        BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, FLAG_ROOT, Hash,
        MSG_SCHEDULE,
    };

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn transpose_4_rows(
        r0: __m512i,
        r1: __m512i,
        r2: __m512i,
        r3: __m512i,
    ) -> [__m512i; 4] {
        let t0 = _mm512_unpacklo_epi32(r0, r1);
        let t1 = _mm512_unpackhi_epi32(r0, r1);
        let t2 = _mm512_unpacklo_epi32(r2, r3);
        let t3 = _mm512_unpackhi_epi32(r2, r3);
        [
            _mm512_unpacklo_epi64(t0, t2),
            _mm512_unpackhi_epi64(t0, t2),
            _mm512_unpacklo_epi64(t1, t3),
            _mm512_unpackhi_epi64(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_transposed16(blocks: &[[u32; 16]; 16]) -> [__m512i; 16] {
        let g0 = transpose_4_rows(
            _mm512_loadu_si512(blocks[0].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[1].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[2].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[3].as_ptr() as *const _),
        );
        let g1 = transpose_4_rows(
            _mm512_loadu_si512(blocks[4].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[5].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[6].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[7].as_ptr() as *const _),
        );
        let g2 = transpose_4_rows(
            _mm512_loadu_si512(blocks[8].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[9].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[10].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[11].as_ptr() as *const _),
        );
        let g3 = transpose_4_rows(
            _mm512_loadu_si512(blocks[12].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[13].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[14].as_ptr() as *const _),
            _mm512_loadu_si512(blocks[15].as_ptr() as *const _),
        );

        let mut m = [_mm512_setzero_si512(); 16];
        for k in 0..4 {
            let ab01 = _mm512_shuffle_i32x4(g0[k], g1[k], 0x44);
            let ab23 = _mm512_shuffle_i32x4(g0[k], g1[k], 0xEE);
            let cd01 = _mm512_shuffle_i32x4(g2[k], g3[k], 0x44);
            let cd23 = _mm512_shuffle_i32x4(g2[k], g3[k], 0xEE);
            m[k] = _mm512_shuffle_i32x4(ab01, cd01, 0x88);
            m[4 + k] = _mm512_shuffle_i32x4(ab01, cd01, 0xDD);
            m[8 + k] = _mm512_shuffle_i32x4(ab23, cd23, 0x88);
            m[12 + k] = _mm512_shuffle_i32x4(ab23, cd23, 0xDD);
        }
        m
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn run_rounds16(v: &mut [__m512i; 16], m: &[__m512i; 16]) {
        macro_rules! g16 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d, x, y) = ($a, $b, $c, $d, $x, $y);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), m[x]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 16);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 12);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), m[y]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 8);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 7);
            }};
        }

        for s in &MSG_SCHEDULE {
            g16!(0, 4, 8, 12, s[0], s[1]);
            g16!(1, 5, 9, 13, s[2], s[3]);
            g16!(2, 6, 10, 14, s[4], s[5]);
            g16!(3, 7, 11, 15, s[6], s[7]);
            g16!(0, 5, 10, 15, s[8], s[9]);
            g16!(1, 6, 11, 12, s[10], s[11]);
            g16!(2, 7, 8, 13, s[12], s[13]);
            g16!(3, 4, 9, 14, s[14], s[15]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn compress16_cv_avx512(
        cv: &[u32; 8],
        blocks: &[[u32; 16]; 16],
        counters: &[u64; 16],
        block_len: u32,
        flags: u32,
        out: &mut [Hash; 16],
    ) {
        let m = load_transposed16(blocks);
        let mut c_lo = [0u32; 16];
        let mut c_hi = [0u32; 16];
        for i in 0..16 {
            c_lo[i] = counters[i] as u32;
            c_hi[i] = (counters[i] >> 32) as u32;
        }
        let mut v = [
            _mm512_set1_epi32(cv[0] as i32),
            _mm512_set1_epi32(cv[1] as i32),
            _mm512_set1_epi32(cv[2] as i32),
            _mm512_set1_epi32(cv[3] as i32),
            _mm512_set1_epi32(cv[4] as i32),
            _mm512_set1_epi32(cv[5] as i32),
            _mm512_set1_epi32(cv[6] as i32),
            _mm512_set1_epi32(cv[7] as i32),
            _mm512_set1_epi32(BLAKE3_IV[0] as i32),
            _mm512_set1_epi32(BLAKE3_IV[1] as i32),
            _mm512_set1_epi32(BLAKE3_IV[2] as i32),
            _mm512_set1_epi32(BLAKE3_IV[3] as i32),
            _mm512_loadu_si512(c_lo.as_ptr() as *const _),
            _mm512_loadu_si512(c_hi.as_ptr() as *const _),
            _mm512_set1_epi32(block_len as i32),
            _mm512_set1_epi32(flags as i32),
        ];

        run_rounds16(&mut v, &m);

        let cv0 = _mm512_xor_si512(v[0], v[8]);
        let cv1 = _mm512_xor_si512(v[1], v[9]);
        let cv2 = _mm512_xor_si512(v[2], v[10]);
        let cv3 = _mm512_xor_si512(v[3], v[11]);
        let cv4 = _mm512_xor_si512(v[4], v[12]);
        let cv5 = _mm512_xor_si512(v[5], v[13]);
        let cv6 = _mm512_xor_si512(v[6], v[14]);
        let cv7 = _mm512_xor_si512(v[7], v[15]);

        let lo = transpose_4_rows(cv0, cv1, cv2, cv3);
        let hi = transpose_4_rows(cv4, cv5, cv6, cv7);

        for j in 0..4 {
            let l0 = _mm512_extracti32x4_epi32(lo[j], 0);
            let l1 = _mm512_extracti32x4_epi32(lo[j], 1);
            let l2 = _mm512_extracti32x4_epi32(lo[j], 2);
            let l3 = _mm512_extracti32x4_epi32(lo[j], 3);
            let h0 = _mm512_extracti32x4_epi32(hi[j], 0);
            let h1 = _mm512_extracti32x4_epi32(hi[j], 1);
            let h2 = _mm512_extracti32x4_epi32(hi[j], 2);
            let h3 = _mm512_extracti32x4_epi32(hi[j], 3);

            _mm_storeu_si128(out[j].as_mut_ptr() as *mut __m128i, l0);
            _mm_storeu_si128(out[j].as_mut_ptr().add(16) as *mut __m128i, h0);
            _mm_storeu_si128(out[4 + j].as_mut_ptr() as *mut __m128i, l1);
            _mm_storeu_si128(out[4 + j].as_mut_ptr().add(16) as *mut __m128i, h1);
            _mm_storeu_si128(out[8 + j].as_mut_ptr() as *mut __m128i, l2);
            _mm_storeu_si128(out[8 + j].as_mut_ptr().add(16) as *mut __m128i, h2);
            _mm_storeu_si128(out[12 + j].as_mut_ptr() as *mut __m128i, l3);
            _mm_storeu_si128(out[12 + j].as_mut_ptr().add(16) as *mut __m128i, h3);
        }
    }

    /// 16 independent single-chunk hashes of `blocks.len()` full 64-byte blocks each
    /// (`blocks[b][lane]`, counter = `counters[lane]`, `CHUNK_START` on block 0, `CHUNK_END` on
    /// the last, no `ROOT`). Chaining values stay in ZMM registers between blocks.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn hash_chunks16_avx512(
        blocks: &[[[u32; 16]; 16]],
        counters: &[u64; 16],
        out: &mut [Hash; 16],
    ) {
        let mut c_lo = [0u32; 16];
        let mut c_hi = [0u32; 16];
        for i in 0..16 {
            c_lo[i] = counters[i] as u32;
            c_hi[i] = (counters[i] >> 32) as u32;
        }
        let clo = _mm512_loadu_si512(c_lo.as_ptr() as *const _);
        let chi = _mm512_loadu_si512(c_hi.as_ptr() as *const _);
        let mut cv = [_mm512_setzero_si512(); 8];
        for (i, c) in cv.iter_mut().enumerate() {
            *c = _mm512_set1_epi32(BLAKE3_IV[i] as i32);
        }
        let last = blocks.len() - 1;
        for (b, blk) in blocks.iter().enumerate() {
            let flags = if b == 0 { FLAG_CHUNK_START } else { 0 } | if b == last { FLAG_CHUNK_END } else { 0 };
            let m = load_transposed16(blk);
            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                _mm512_set1_epi32(BLAKE3_IV[0] as i32),
                _mm512_set1_epi32(BLAKE3_IV[1] as i32),
                _mm512_set1_epi32(BLAKE3_IV[2] as i32),
                _mm512_set1_epi32(BLAKE3_IV[3] as i32),
                clo,
                chi,
                _mm512_set1_epi32(64),
                _mm512_set1_epi32(flags as i32),
            ];
            run_rounds16(&mut v, &m);
            for i in 0..8 {
                cv[i] = _mm512_xor_si512(v[i], v[i + 8]);
            }
        }

        let lo = transpose_4_rows(cv[0], cv[1], cv[2], cv[3]);
        let hi = transpose_4_rows(cv[4], cv[5], cv[6], cv[7]);
        for j in 0..4 {
            _mm_storeu_si128(out[j].as_mut_ptr() as *mut __m128i, _mm512_extracti32x4_epi32(lo[j], 0));
            _mm_storeu_si128(out[j].as_mut_ptr().add(16) as *mut __m128i, _mm512_extracti32x4_epi32(hi[j], 0));
            _mm_storeu_si128(out[4 + j].as_mut_ptr() as *mut __m128i, _mm512_extracti32x4_epi32(lo[j], 1));
            _mm_storeu_si128(out[4 + j].as_mut_ptr().add(16) as *mut __m128i, _mm512_extracti32x4_epi32(hi[j], 1));
            _mm_storeu_si128(out[8 + j].as_mut_ptr() as *mut __m128i, _mm512_extracti32x4_epi32(lo[j], 2));
            _mm_storeu_si128(out[8 + j].as_mut_ptr().add(16) as *mut __m128i, _mm512_extracti32x4_epi32(hi[j], 2));
            _mm_storeu_si128(out[12 + j].as_mut_ptr() as *mut __m128i, _mm512_extracti32x4_epi32(lo[j], 3));
            _mm_storeu_si128(out[12 + j].as_mut_ptr().add(16) as *mut __m128i, _mm512_extracti32x4_epi32(hi[j], 3));
        }
    }

    /// 16-way AVX-512 PoW grinding kernel with specialized sparse-message rounds (`m[2..16] == 0`)
    /// and single-instruction bitmask check (`_mm512_testn_epi32_mask`).
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn pow_check16_avx512(
        state_cv: &[u32; 8],
        base_nonce: u64,
        bits: u32,
    ) -> Option<u64> {
        debug_assert!(bits >= 1 && bits <= 32);
        let mask_le: u32 = (u32::MAX << (32 - bits)).swap_bytes();
        let mask_vec = _mm512_set1_epi32(mask_le as i32);

        let mut n_lo = [0u32; 16];
        let mut n_hi = [0u32; 16];
        for i in 0..16 {
            let n = base_nonce.wrapping_add(i as u64);
            n_lo[i] = n as u32;
            n_hi[i] = (n >> 32) as u32;
        }
        let m0 = _mm512_loadu_si512(n_lo.as_ptr() as *const _);
        let m1 = _mm512_loadu_si512(n_hi.as_ptr() as *const _);
        let zero = _mm512_setzero_si512();

        let mut v = [
            _mm512_set1_epi32(state_cv[0] as i32),
            _mm512_set1_epi32(state_cv[1] as i32),
            _mm512_set1_epi32(state_cv[2] as i32),
            _mm512_set1_epi32(state_cv[3] as i32),
            _mm512_set1_epi32(state_cv[4] as i32),
            _mm512_set1_epi32(state_cv[5] as i32),
            _mm512_set1_epi32(state_cv[6] as i32),
            _mm512_set1_epi32(state_cv[7] as i32),
            _mm512_set1_epi32(BLAKE3_IV[0] as i32),
            _mm512_set1_epi32(BLAKE3_IV[1] as i32),
            _mm512_set1_epi32(BLAKE3_IV[2] as i32),
            _mm512_set1_epi32(BLAKE3_IV[3] as i32),
            zero,
            zero,
            _mm512_set1_epi32(8),
            _mm512_set1_epi32(
                (FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL) as i32,
            ),
        ];

        macro_rules! g00 {
            ($a:expr, $b:expr, $c:expr, $d:expr) => {{
                v[$a] = _mm512_add_epi32(v[$a], v[$b]);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 16);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 12);
                v[$a] = _mm512_add_epi32(v[$a], v[$b]);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 8);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 7);
            }};
        }
        macro_rules! gx0 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $mx:expr) => {{
                v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $mx);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 16);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 12);
                v[$a] = _mm512_add_epi32(v[$a], v[$b]);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 8);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 7);
            }};
        }
        macro_rules! g0y {
            ($a:expr, $b:expr, $c:expr, $d:expr, $my:expr) => {{
                v[$a] = _mm512_add_epi32(v[$a], v[$b]);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 16);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 12);
                v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $my);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 8);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 7);
            }};
        }
        macro_rules! gxy {
            ($a:expr, $b:expr, $c:expr, $d:expr, $mx:expr, $my:expr) => {{
                v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $mx);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 16);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 12);
                v[$a] = _mm512_add_epi32(_mm512_add_epi32(v[$a], v[$b]), $my);
                v[$d] = _mm512_ror_epi32(_mm512_xor_si512(v[$d], v[$a]), 8);
                v[$c] = _mm512_add_epi32(v[$c], v[$d]);
                v[$b] = _mm512_ror_epi32(_mm512_xor_si512(v[$b], v[$c]), 7);
            }};
        }

        // Round 0: [0,1, 2,3, 4,5, 6,7, 8,9, 10,11, 12,13, 14,15] -> (0,1) at slot 0
        gxy!(0, 4, 8, 12, m0, m1);
        g00!(1, 5, 9, 13);
        g00!(2, 6, 10, 14);
        g00!(3, 7, 11, 15);
        g00!(0, 5, 10, 15);
        g00!(1, 6, 11, 12);
        g00!(2, 7, 8, 13);
        g00!(3, 4, 9, 14);

        // Round 1: [2,6, 3,10, 7,0, 4,13, 1,11, 12,5, 9,14, 15,8] -> m0 at (2,6,10,14)y, m1 at (0,5,10,15)x
        g00!(0, 4, 8, 12);
        g00!(1, 5, 9, 13);
        g0y!(2, 6, 10, 14, m0);
        g00!(3, 7, 11, 15);
        gx0!(0, 5, 10, 15, m1);
        g00!(1, 6, 11, 12);
        g00!(2, 7, 8, 13);
        g00!(3, 4, 9, 14);

        // Round 2: [3,4, 10,12, 13,2, 7,14, 6,5, 9,0, 11,15, 8,1] -> m0 at (1,6,11,12)y, m1 at (3,4,9,14)y
        g00!(0, 4, 8, 12);
        g00!(1, 5, 9, 13);
        g00!(2, 6, 10, 14);
        g00!(3, 7, 11, 15);
        g00!(0, 5, 10, 15);
        g0y!(1, 6, 11, 12, m0);
        g00!(2, 7, 8, 13);
        g0y!(3, 4, 9, 14, m1);

        // Round 3: [10,7, 12,9, 14,3, 13,15, 4,0, 11,2, 5,8, 1,6] -> m0 at (0,5,10,15)y, m1 at (3,4,9,14)x
        g00!(0, 4, 8, 12);
        g00!(1, 5, 9, 13);
        g00!(2, 6, 10, 14);
        g00!(3, 7, 11, 15);
        g0y!(0, 5, 10, 15, m0);
        g00!(1, 6, 11, 12);
        g00!(2, 7, 8, 13);
        gx0!(3, 4, 9, 14, m1);

        // Round 4: [12,13, 9,11, 15,10, 14,8, 7,2, 5,3, 0,1, 6,4] -> (m0,m1) at (2,7,8,13)
        g00!(0, 4, 8, 12);
        g00!(1, 5, 9, 13);
        g00!(2, 6, 10, 14);
        g00!(3, 7, 11, 15);
        g00!(0, 5, 10, 15);
        g00!(1, 6, 11, 12);
        gxy!(2, 7, 8, 13, m0, m1);
        g00!(3, 4, 9, 14);

        // Round 5: [9,14, 11,5, 8,12, 15,1, 13,3, 0,10, 2,6, 4,7] -> m1 at (3,7,11,15)y, m0 at (1,6,11,12)x
        g00!(0, 4, 8, 12);
        g00!(1, 5, 9, 13);
        g00!(2, 6, 10, 14);
        g0y!(3, 7, 11, 15, m1);
        g00!(0, 5, 10, 15);
        gx0!(1, 6, 11, 12, m0);
        g00!(2, 7, 8, 13);
        g00!(3, 4, 9, 14);

        // Round 6: [11,15, 5,0, 1,9, 8,6, 14,10, 2,12, 3,4, 7,13] -> m0 at (1,5,9,13)y, m1 at (2,6,10,14)x
        g00!(0, 4, 8, 12);
        g0y!(1, 5, 9, 13, m0);
        gx0!(2, 6, 10, 14, m1);
        g00!(3, 7, 11, 15);
        // Second half of round 6: only (0,5,10,15) updates v[0] and (2,7,8,13) updates v[8]!
        g00!(0, 5, 10, 15);
        g00!(2, 7, 8, 13);

        let w0 = _mm512_xor_si512(v[0], v[8]);
        let hit_mask: u16 = _mm512_testn_epi32_mask(w0, mask_vec);
        if hit_mask != 0 {
            return Some(base_nonce.wrapping_add(hit_mask.trailing_zeros() as u64));
        }
        None
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn grind_pow_avx512(state_cv: &[u32; 8], bits: u32) -> u64 {
        let mut base = 0u64;
        loop {
            if let Some(found) = pow_check16_avx512(state_cv, base, bits) {
                return found;
            }
            base = base.wrapping_add(16);
        }
    }
}

// ===========================================================================
// 8-way AVX2 BLAKE3 Kernel (x86_64)
// ===========================================================================
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod avx2 {
    use core::arch::x86_64::*;

    use super::{
        BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, FLAG_ROOT, Hash,
        MSG_SCHEDULE,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ror16(x: __m256i, shuf16: __m256i) -> __m256i {
        _mm256_shuffle_epi8(x, shuf16)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ror12(x: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_srli_epi32(x, 12), _mm256_slli_epi32(x, 20))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ror8(x: __m256i, shuf8: __m256i) -> __m256i {
        _mm256_shuffle_epi8(x, shuf8)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ror7(x: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_srli_epi32(x, 7), _mm256_slli_epi32(x, 25))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_4x4_256(
        r0: __m256i,
        r1: __m256i,
        r2: __m256i,
        r3: __m256i,
    ) -> [__m256i; 4] {
        let t0 = _mm256_unpacklo_epi32(r0, r1);
        let t1 = _mm256_unpackhi_epi32(r0, r1);
        let t2 = _mm256_unpacklo_epi32(r2, r3);
        let t3 = _mm256_unpackhi_epi32(r2, r3);
        [
            _mm256_unpacklo_epi64(t0, t2),
            _mm256_unpackhi_epi64(t0, t2),
            _mm256_unpacklo_epi64(t1, t3),
            _mm256_unpackhi_epi64(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_transposed8(blocks: &[[u32; 16]; 8]) -> [__m256i; 16] {
        let mut m = [_mm256_setzero_si256(); 16];
        for half in 0..2 {
            let off = half * 8;
            let lo = transpose_4x4_256(
                _mm256_loadu_si256(blocks[0].as_ptr().add(off) as *const __m256i),
                _mm256_loadu_si256(blocks[1].as_ptr().add(off) as *const __m256i),
                _mm256_loadu_si256(blocks[2].as_ptr().add(off) as *const __m256i),
                _mm256_loadu_si256(blocks[3].as_ptr().add(off) as *const __m256i),
            );
            let hi = transpose_4x4_256(
                _mm256_loadu_si256(blocks[4].as_ptr().add(off) as *const __m256i),
                _mm256_loadu_si256(blocks[5].as_ptr().add(off) as *const __m256i),
                _mm256_loadu_si256(blocks[6].as_ptr().add(off) as *const __m256i),
                _mm256_loadu_si256(blocks[7].as_ptr().add(off) as *const __m256i),
            );
            for k in 0..4 {
                m[off + k] = _mm256_permute2x128_si256(lo[k], hi[k], 0x20);
                m[off + 4 + k] = _mm256_permute2x128_si256(lo[k], hi[k], 0x31);
            }
        }
        m
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn run_rounds8(v: &mut [__m256i; 16], m: &[__m256i; 16]) {
        let shuf16 = _mm256_set_epi8(
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
        );
        let shuf8 = _mm256_set_epi8(
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
        );

        macro_rules! g8 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d, x, y) = ($a, $b, $c, $d, $x, $y);
                v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m[x]);
                v[d] = ror16(_mm256_xor_si256(v[d], v[a]), shuf16);
                v[c] = _mm256_add_epi32(v[c], v[d]);
                v[b] = ror12(_mm256_xor_si256(v[b], v[c]));
                v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m[y]);
                v[d] = ror8(_mm256_xor_si256(v[d], v[a]), shuf8);
                v[c] = _mm256_add_epi32(v[c], v[d]);
                v[b] = ror7(_mm256_xor_si256(v[b], v[c]));
            }};
        }

        for s in &MSG_SCHEDULE {
            g8!(0, 4, 8, 12, s[0], s[1]);
            g8!(1, 5, 9, 13, s[2], s[3]);
            g8!(2, 6, 10, 14, s[4], s[5]);
            g8!(3, 7, 11, 15, s[6], s[7]);
            g8!(0, 5, 10, 15, s[8], s[9]);
            g8!(1, 6, 11, 12, s[10], s[11]);
            g8!(2, 7, 8, 13, s[12], s[13]);
            g8!(3, 4, 9, 14, s[14], s[15]);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn compress8_cv_avx2(
        cv: &[u32; 8],
        blocks: &[[u32; 16]; 8],
        counters: &[u64; 8],
        block_len: u32,
        flags: u32,
        out: &mut [Hash; 8],
    ) {
        let m = load_transposed8(blocks);
        let mut c_lo = [0u32; 8];
        let mut c_hi = [0u32; 8];
        for i in 0..8 {
            c_lo[i] = counters[i] as u32;
            c_hi[i] = (counters[i] >> 32) as u32;
        }
        let mut v = [
            _mm256_set1_epi32(cv[0] as i32),
            _mm256_set1_epi32(cv[1] as i32),
            _mm256_set1_epi32(cv[2] as i32),
            _mm256_set1_epi32(cv[3] as i32),
            _mm256_set1_epi32(cv[4] as i32),
            _mm256_set1_epi32(cv[5] as i32),
            _mm256_set1_epi32(cv[6] as i32),
            _mm256_set1_epi32(cv[7] as i32),
            _mm256_set1_epi32(BLAKE3_IV[0] as i32),
            _mm256_set1_epi32(BLAKE3_IV[1] as i32),
            _mm256_set1_epi32(BLAKE3_IV[2] as i32),
            _mm256_set1_epi32(BLAKE3_IV[3] as i32),
            _mm256_loadu_si256(c_lo.as_ptr() as *const __m256i),
            _mm256_loadu_si256(c_hi.as_ptr() as *const __m256i),
            _mm256_set1_epi32(block_len as i32),
            _mm256_set1_epi32(flags as i32),
        ];

        run_rounds8(&mut v, &m);

        let cv0 = _mm256_xor_si256(v[0], v[8]);
        let cv1 = _mm256_xor_si256(v[1], v[9]);
        let cv2 = _mm256_xor_si256(v[2], v[10]);
        let cv3 = _mm256_xor_si256(v[3], v[11]);
        let cv4 = _mm256_xor_si256(v[4], v[12]);
        let cv5 = _mm256_xor_si256(v[5], v[13]);
        let cv6 = _mm256_xor_si256(v[6], v[14]);
        let cv7 = _mm256_xor_si256(v[7], v[15]);

        let lo = transpose_4x4_256(cv0, cv1, cv2, cv3);
        let hi = transpose_4x4_256(cv4, cv5, cv6, cv7);

        for j in 0..4 {
            let l0 = _mm256_castsi256_si128(lo[j]);
            let l1 = _mm256_extracti128_si256(lo[j], 1);
            let h0 = _mm256_castsi256_si128(hi[j]);
            let h1 = _mm256_extracti128_si256(hi[j], 1);
            _mm_storeu_si128(out[j].as_mut_ptr() as *mut __m128i, l0);
            _mm_storeu_si128(out[j].as_mut_ptr().add(16) as *mut __m128i, h0);
            _mm_storeu_si128(out[4 + j].as_mut_ptr() as *mut __m128i, l1);
            _mm_storeu_si128(out[4 + j].as_mut_ptr().add(16) as *mut __m128i, h1);
        }
    }

    /// 8-lane AVX2 version of `avx512::hash_chunks16_avx512` (`blocks[b][lane]`).
    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn hash_chunks8_avx2(
        blocks: &[[[u32; 16]; 8]],
        counters: &[u64; 8],
        out: &mut [Hash; 8],
    ) {
        let mut c_lo = [0u32; 8];
        let mut c_hi = [0u32; 8];
        for i in 0..8 {
            c_lo[i] = counters[i] as u32;
            c_hi[i] = (counters[i] >> 32) as u32;
        }
        let clo = _mm256_loadu_si256(c_lo.as_ptr() as *const __m256i);
        let chi = _mm256_loadu_si256(c_hi.as_ptr() as *const __m256i);
        let mut cv = [_mm256_setzero_si256(); 8];
        for (i, c) in cv.iter_mut().enumerate() {
            *c = _mm256_set1_epi32(BLAKE3_IV[i] as i32);
        }
        let last = blocks.len() - 1;
        for (b, blk) in blocks.iter().enumerate() {
            let flags = if b == 0 { FLAG_CHUNK_START } else { 0 } | if b == last { FLAG_CHUNK_END } else { 0 };
            let m = load_transposed8(blk);
            let mut v = [
                cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                _mm256_set1_epi32(BLAKE3_IV[0] as i32),
                _mm256_set1_epi32(BLAKE3_IV[1] as i32),
                _mm256_set1_epi32(BLAKE3_IV[2] as i32),
                _mm256_set1_epi32(BLAKE3_IV[3] as i32),
                clo,
                chi,
                _mm256_set1_epi32(64),
                _mm256_set1_epi32(flags as i32),
            ];
            run_rounds8(&mut v, &m);
            for i in 0..8 {
                cv[i] = _mm256_xor_si256(v[i], v[i + 8]);
            }
        }

        let lo = transpose_4x4_256(cv[0], cv[1], cv[2], cv[3]);
        let hi = transpose_4x4_256(cv[4], cv[5], cv[6], cv[7]);
        for j in 0..4 {
            _mm_storeu_si128(out[j].as_mut_ptr() as *mut __m128i, _mm256_castsi256_si128(lo[j]));
            _mm_storeu_si128(out[j].as_mut_ptr().add(16) as *mut __m128i, _mm256_castsi256_si128(hi[j]));
            _mm_storeu_si128(out[4 + j].as_mut_ptr() as *mut __m128i, _mm256_extracti128_si256(lo[j], 1));
            _mm_storeu_si128(out[4 + j].as_mut_ptr().add(16) as *mut __m128i, _mm256_extracti128_si256(hi[j], 1));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn pow_check8_avx2(state_cv: &[u32; 8], base_nonce: u64, bits: u32) -> Option<u64> {
        debug_assert!(bits >= 1 && bits <= 32);
        let mask_le: u32 = (u32::MAX << (32 - bits)).swap_bytes();
        let mask_vec = _mm256_set1_epi32(mask_le as i32);
        let zero = _mm256_setzero_si256();

        let mut n_lo = [0u32; 8];
        let mut n_hi = [0u32; 8];
        for i in 0..8 {
            let n = base_nonce.wrapping_add(i as u64);
            n_lo[i] = n as u32;
            n_hi[i] = (n >> 32) as u32;
        }
        let mut m = [zero; 16];
        m[0] = _mm256_loadu_si256(n_lo.as_ptr() as *const __m256i);
        m[1] = _mm256_loadu_si256(n_hi.as_ptr() as *const __m256i);

        let mut v = [
            _mm256_set1_epi32(state_cv[0] as i32),
            _mm256_set1_epi32(state_cv[1] as i32),
            _mm256_set1_epi32(state_cv[2] as i32),
            _mm256_set1_epi32(state_cv[3] as i32),
            _mm256_set1_epi32(state_cv[4] as i32),
            _mm256_set1_epi32(state_cv[5] as i32),
            _mm256_set1_epi32(state_cv[6] as i32),
            _mm256_set1_epi32(state_cv[7] as i32),
            _mm256_set1_epi32(BLAKE3_IV[0] as i32),
            _mm256_set1_epi32(BLAKE3_IV[1] as i32),
            _mm256_set1_epi32(BLAKE3_IV[2] as i32),
            _mm256_set1_epi32(BLAKE3_IV[3] as i32),
            zero,
            zero,
            _mm256_set1_epi32(8),
            _mm256_set1_epi32(
                (FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL) as i32,
            ),
        ];

        run_rounds8(&mut v, &m);

        let w0 = _mm256_xor_si256(v[0], v[8]);
        let eq = _mm256_cmpeq_epi32(_mm256_and_si256(w0, mask_vec), zero);
        let hit = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
        if hit != 0 {
            return Some(base_nonce.wrapping_add(hit.trailing_zeros() as u64));
        }
        None
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn grind_pow_avx2(state_cv: &[u32; 8], bits: u32) -> u64 {
        let mut base = 0u64;
        loop {
            if let Some(found) = pow_check8_avx2(state_cv, base, bits) {
                return found;
            }
            base = base.wrapping_add(8);
        }
    }
}

// ===========================================================================
// 8-way ARM64 NEON BLAKE3 Kernel (aarch64)
// ===========================================================================
#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
pub mod neon {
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

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ror16(x: uint32x4_t) -> uint32x4_t {
        unsafe { vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x))) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ror12(x: uint32x4_t) -> uint32x4_t {
        unsafe { vsriq_n_u32::<12>(vshlq_n_u32::<20>(x), x) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ror8(x: uint32x4_t, tbl: uint8x16_t) -> uint32x4_t {
        unsafe { vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), tbl)) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ror7(x: uint32x4_t) -> uint32x4_t {
        unsafe { vsriq_n_u32::<7>(vshlq_n_u32::<25>(x), x) }
    }

    #[inline]
    #[target_feature(enable = "neon")]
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

    #[inline]
    #[target_feature(enable = "neon")]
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

    #[inline]
    #[target_feature(enable = "neon")]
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

    #[inline]
    #[target_feature(enable = "neon")]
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

    #[inline]
    #[target_feature(enable = "neon")]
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

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn grind_pow_neon(state_cv: &[u32; 8], target: u64) -> u64 {
        let mut base = 0u64;
        loop {
            if let Some(found) = pow_check8_neon(state_cv, base, target) {
                return found;
            }
            base = base.wrapping_add(8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_simd_backends_match_scalar() {
        let mut xof = Blake3Xof::from_seed(&[0x42u8; 32], 77);
        let mut blocks = [[0u32; 16]; 16];
        let mut counters = [0u64; 16];
        for lane in 0..16 {
            counters[lane] = lane as u64 + 100;
            for w in 0..16 {
                blocks[lane][w] = xof.next_u64() as u32;
            }
        }

        let mut expected = [[0u8; 32]; 16];
        for j in 0..16 {
            let st = compress(&BLAKE3_IV, &blocks[j], counters[j], 64, FLAG_PARENT);
            expected[j] =
                le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]]);
        }

        let mut got16 = [[0u8; 32]; 16];
        compress16_cv(&BLAKE3_IV, &blocks, &counters, 64, FLAG_PARENT, &mut got16);
        assert_eq!(got16, expected);

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        {
            if let Some(tok) = Blake3X86Avx512::new() {
                let mut out = [[0u8; 32]; 16];
                tok.compress16_cv(&BLAKE3_IV, &blocks, &counters, 64, FLAG_PARENT, &mut out);
                assert_eq!(out, expected);
                let n_avx512 = tok.grind_pow_search(&BLAKE3_IV, 10);
                let target = 1u64 << (64 - 10);
                assert!(pow_hash_u64_be(&BLAKE3_IV, n_avx512) < target);
                for prev in 0..n_avx512 {
                    assert!(pow_hash_u64_be(&BLAKE3_IV, prev) >= target);
                }
            }
            if let Some(tok) = Blake3X86Avx2::new() {
                let b8: &[[u32; 16]; 8] = blocks[0..8].try_into().unwrap();
                let c8: &[u64; 8] = counters[0..8].try_into().unwrap();
                let mut out = [[0u8; 32]; 8];
                tok.compress8_cv(&BLAKE3_IV, b8, c8, 64, FLAG_PARENT, &mut out);
                assert_eq!(&out[..], &expected[0..8]);
                let n_avx2 = tok.grind_pow_search(&BLAKE3_IV, 10);
                let target = 1u64 << (64 - 10);
                assert!(pow_hash_u64_be(&BLAKE3_IV, n_avx2) < target);
                for prev in 0..n_avx2 {
                    assert!(pow_hash_u64_be(&BLAKE3_IV, prev) >= target);
                }
            }
        }

        #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
        if let Some(tok) = Blake3Neon::new() {
            let b8: &[[u32; 16]; 8] = blocks[0..8].try_into().unwrap();
            let c8: &[u64; 8] = counters[0..8].try_into().unwrap();
            let mut out = [[0u8; 32]; 8];
            tok.compress8_cv(&BLAKE3_IV, b8, c8, 64, FLAG_PARENT, &mut out);
            assert_eq!(&out[..], &expected[0..8]);
            let target = 1u64 << (64 - 10);
            let n_neon = tok.grind_pow_search(&BLAKE3_IV, target);
            assert!(pow_hash_u64_be(&BLAKE3_IV, n_neon) < target);
            for prev in 0..n_neon {
                assert!(pow_hash_u64_be(&BLAKE3_IV, prev) >= target);
            }
        }
    }

    fn chunk_tier_case<const NB: usize>(seed: u8) {
        let mut xof = Blake3Xof::from_seed(&[seed; 32], NB as u64);
        let mut blocks = [[[0u32; 16]; 16]; NB];
        for blk in blocks.iter_mut() {
            for lane in blk.iter_mut() {
                for w in lane.iter_mut() {
                    *w = xof.next_u64() as u32;
                }
            }
        }
        let counters: [u64; 16] = core::array::from_fn(|i| xof.next_u64() >> (i % 3) * 20);

        // Independent reference: chain `compress` by hand.
        let mut expected = [[0u8; 32]; 16];
        for lane in 0..16 {
            let mut cv = BLAKE3_IV;
            for b in 0..NB {
                let mut flags = 0;
                if b == 0 {
                    flags |= FLAG_CHUNK_START;
                }
                if b == NB - 1 {
                    flags |= FLAG_CHUNK_END;
                }
                let st = compress(&cv, &blocks[b][lane], counters[lane], 64, flags);
                cv.copy_from_slice(&st[..8]);
            }
            expected[lane] = le_bytes_from_words_8(&cv);
        }

        let mut out = [[0u8; 32]; 16];
        hash_chunks16_scalar(&blocks, &counters, &mut out);
        assert_eq!(out, expected, "scalar NB={NB}");
        hash_chunks16(&blocks, &counters, &mut out);
        assert_eq!(out, expected, "dispatched NB={NB}");

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        {
            if Blake3X86Avx512::new().is_some() {
                let mut o = [[0u8; 32]; 16];
                unsafe { avx512::hash_chunks16_avx512(&blocks, &counters, &mut o) };
                assert_eq!(o, expected, "avx512 NB={NB}");
            }
            if Blake3X86Avx2::new().is_some() {
                for g in 0..2 {
                    let half: [[[u32; 16]; 8]; NB] =
                        core::array::from_fn(|b| core::array::from_fn(|j| blocks[b][8 * g + j]));
                    let c: [u64; 8] = core::array::from_fn(|j| counters[8 * g + j]);
                    let mut o = [[0u8; 32]; 8];
                    unsafe { avx2::hash_chunks8_avx2(&half, &c, &mut o) };
                    assert_eq!(&o[..], &expected[8 * g..8 * g + 8], "avx2 NB={NB} half {g}");
                }
            }
        }
    }

    #[test]
    fn chunk_hash_tiers_match_reference() {
        chunk_tier_case::<1>(1);
        chunk_tier_case::<2>(2);
        chunk_tier_case::<6>(6);
        chunk_tier_case::<16>(16);
    }
}
