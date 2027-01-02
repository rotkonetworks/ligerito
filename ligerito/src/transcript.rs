//! Fiat-Shamir transcript implementations with 0-based indexing
//!
//! Updated to use 0-based indexing throughout for better performance

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

#[cfg(feature = "std")]
use std::collections::HashSet;

use binary_fields::{BinaryElem128, BinaryFieldElement};
use merkle_tree::MerkleRoot;
use sha2::{Digest, Sha256};

// Note: rand imports removed - using deterministic hash-based expansion for
// cross-platform compatibility (native, WASM, etc.)

/// Trait for Fiat-Shamir transcripts (std version with Send + Sync)
#[cfg(feature = "std")]
pub trait Transcript: Send + Sync {
    /// Absorb a Merkle root
    fn absorb_root(&mut self, root: &MerkleRoot);

    /// Absorb field elements
    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]);

    /// Absorb a single field element
    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F);

    /// Absorb raw bytes with a domain label (for binding public data)
    fn absorb_bytes(&mut self, label: &[u8], data: &[u8]);

    /// Get a field element challenge
    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F;

    /// Get a query index (0-based)
    fn get_query(&mut self, max: usize) -> usize;

    /// Get multiple distinct queries (0-based)
    /// Returns min(count, max) queries to avoid infinite loops
    fn get_distinct_queries(&mut self, max: usize, count: usize) -> Vec<usize>;

    /// Verify a Fiat-Shamir proof-of-work grinding nonce (`bits` trailing zero bits).
    /// When `bits == 0`, requires `nonce == 0` and does NOT touch the transcript state.
    fn verify_grind(&mut self, domain: &[u8], bits: u32, nonce: u64) -> bool {
        if bits == 0 {
            return nonce == 0;
        }
        if bits > 32 {
            return false;
        }
        self.absorb_bytes(domain, &nonce.to_le_bytes());
        let c: BinaryElem128 = self.get_challenge();
        (c.poly().value() & ((1u128 << bits) - 1)) == 0
    }
}

/// Trait for Fiat-Shamir transcripts (no_std version)
#[cfg(not(feature = "std"))]
pub trait Transcript {
    /// Absorb a Merkle root
    fn absorb_root(&mut self, root: &MerkleRoot);

    /// Absorb field elements
    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]);

    /// Absorb a single field element
    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F);

    /// Absorb raw bytes with a domain label (for binding public data)
    fn absorb_bytes(&mut self, label: &[u8], data: &[u8]);

    /// Get a field element challenge
    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F;

    /// Get a query index (0-based)
    fn get_query(&mut self, max: usize) -> usize;

    /// Get multiple distinct queries (0-based)
    /// Returns min(count, max) queries to avoid infinite loops
    fn get_distinct_queries(&mut self, max: usize, count: usize) -> alloc::vec::Vec<usize>;

    /// Verify a Fiat-Shamir proof-of-work grinding nonce (`bits` trailing zero bits).
    /// When `bits == 0`, requires `nonce == 0` and does NOT touch the transcript state.
    fn verify_grind(&mut self, domain: &[u8], bits: u32, nonce: u64) -> bool {
        if bits == 0 {
            return nonce == 0;
        }
        if bits > 32 {
            return false;
        }
        self.absorb_bytes(domain, &nonce.to_le_bytes());
        let c: BinaryElem128 = self.get_challenge();
        (c.poly().value() & ((1u128 << bits) - 1)) == 0
    }
}

/// A field element from its little-endian bit representation (on the
/// little-endian targets this crate supports, like `hash_row`).
///
/// Every `BinaryFieldElement` is `repr(transparent)` over an unsigned
/// integer whose bits are the polynomial-basis coefficients, so any byte
/// string of the right length is a valid element and all elements are
/// equally likely for uniform input. (Building the high half by repeated
/// `add`-doubling is wrong in characteristic 2: `x + x = 0`.)
fn elem_from_le_bytes<F: BinaryFieldElement>(bytes: &[u8]) -> F {
    assert!(bytes.len() >= core::mem::size_of::<F>());
    // SAFETY: F is a transparent wrapper over a primitive integer; every bit
    // pattern is valid and read_unaligned has no alignment requirement
    unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const F) }
}

// ===========================================================================
// Bare-metal BLAKE3 Sponge Fiat-Shamir Transcript (Default, no_std, zero deps)
//
// Matches the exact BLAKE3 sponge / ratchet / counter-mode XOF construction
// from `veil-ligerito` (`FsChallenger`), unifying Ligerito's Merkle tree and
// Fiat-Shamir transcript onto a single hash primitive across native, WASM,
// and no_std targets.
// ===========================================================================

const B3_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const B3_FLAG_CHUNK_START: u32 = 1 << 0;
const B3_FLAG_CHUNK_END: u32 = 1 << 1;
const B3_FLAG_ROOT: u32 = 1 << 3;
const B3_FLAG_DERIVE_KEY_MATERIAL: u32 = 1 << 6;

const B3_MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

#[inline(always)]
fn b3_g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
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
fn b3_compress(
    cv: &[u32; 8],
    m: &[u32; 16],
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
        B3_IV[0],
        B3_IV[1],
        B3_IV[2],
        B3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    for sched in &B3_MSG_SCHEDULE {
        b3_g(&mut s, 0, 4, 8, 12, m[sched[0]], m[sched[1]]);
        b3_g(&mut s, 1, 5, 9, 13, m[sched[2]], m[sched[3]]);
        b3_g(&mut s, 2, 6, 10, 14, m[sched[4]], m[sched[5]]);
        b3_g(&mut s, 3, 7, 11, 15, m[sched[6]], m[sched[7]]);
        b3_g(&mut s, 0, 5, 10, 15, m[sched[8]], m[sched[9]]);
        b3_g(&mut s, 1, 6, 11, 12, m[sched[10]], m[sched[11]]);
        b3_g(&mut s, 2, 7, 8, 13, m[sched[12]], m[sched[13]]);
        b3_g(&mut s, 3, 4, 9, 14, m[sched[14]], m[sched[15]]);
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

#[inline(always)]
fn b3_words_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut out = [0u32; 16];
    for i in 0..16 {
        let o = i * 4;
        out[i] = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    }
    out
}

#[inline(always)]
fn b3_bytes_64(words: &[u32; 16]) -> [u8; 64] {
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

#[inline(always)]
fn b3_pow_u64_be(state_cv: &[u32; 8], nonce: u64) -> u64 {
    let mut w = [0u32; 16];
    w[0] = nonce as u32;
    w[1] = (nonce >> 32) as u32;
    let st = b3_compress(
        state_cv,
        &w,
        0,
        8,
        B3_FLAG_CHUNK_START | B3_FLAG_CHUNK_END | B3_FLAG_ROOT | B3_FLAG_DERIVE_KEY_MATERIAL,
    );
    let b0 = st[0].to_le_bytes();
    let b1 = st[1].to_le_bytes();
    u64::from_be_bytes([b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]])
}

struct Blake3Squeeze {
    cv: [u32; 8],
    counter: u64,
    buf: [u8; 64],
    pos: usize,
}

impl Blake3Squeeze {
    #[inline]
    fn from_cv(cv: [u32; 8]) -> Self {
        Self {
            cv,
            counter: 0,
            buf: [0u8; 64],
            pos: 64,
        }
    }

    #[inline]
    fn fill_bytes(&mut self, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            if self.pos == 64 {
                let zero = [0u32; 16];
                let st = b3_compress(
                    &self.cv,
                    &zero,
                    self.counter,
                    0,
                    B3_FLAG_CHUNK_START | B3_FLAG_CHUNK_END | B3_FLAG_ROOT,
                );
                self.buf = b3_bytes_64(&st);
                self.counter += 1;
                self.pos = 0;
            }
            let take = (64 - self.pos).min(dst.len());
            dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            dst = &mut dst[take..];
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }
}

/// Bare-metal BLAKE3-sponge Fiat-Shamir transcript (**default**, `#![no_std]`, zero extra deps).
///
/// Mirrors `veil-ligerito`'s `FsChallenger`: absorbs length-prefixed domain-separated messages
/// into a running BLAKE3 chaining value, ratchets with a monotonic squeeze counter before every
/// squeeze, and expands challenges via counter-mode BLAKE3 XOF.
#[derive(Clone, Debug)]
pub struct Blake3Transcript {
    cv: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    block_counter: u64,
    squeeze_counter: u64,
}

impl Blake3Transcript {
    /// Initialize a new BLAKE3 sponge transcript with an explicit domain-separation label.
    pub fn new(domain_label: &[u8]) -> Self {
        let mut t = Self {
            cv: B3_IV,
            buf: [0u8; 64],
            buf_len: 0,
            block_counter: 0,
            squeeze_counter: 0,
        };
        t.observe_u64(domain_label.len() as u64);
        t.observe_bytes(domain_label);
        t
    }

    #[inline]
    fn compress_block(&mut self, len: usize, extra_flags: u32) {
        if len < 64 {
            self.buf[len..].fill(0);
        }
        let words = b3_words_64(&self.buf);
        let flags = if self.block_counter == 0 {
            B3_FLAG_CHUNK_START | extra_flags
        } else {
            extra_flags
        };
        let st = b3_compress(&self.cv, &words, self.block_counter, len as u32, flags);
        self.cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
        self.block_counter += 1;
        self.buf_len = 0;
    }

    /// Absorb raw bytes into the BLAKE3 sponge.
    #[inline]
    pub fn observe_bytes(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 && !data.is_empty() {
            let space = 64 - self.buf_len;
            let take = space.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                self.compress_block(64, 0);
            }
        }
        while data.len() >= 64 {
            let (block, rest) = data.split_at(64);
            let block_arr: &[u8; 64] = block.try_into().expect("slice length is 64");
            let words = b3_words_64(block_arr);
            let flags = if self.block_counter == 0 {
                B3_FLAG_CHUNK_START
            } else {
                0
            };
            let st = b3_compress(&self.cv, &words, self.block_counter, 64, flags);
            self.cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
            self.block_counter += 1;
            data = rest;
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    #[inline]
    pub fn observe_u64(&mut self, v: u64) {
        self.observe_bytes(&v.to_le_bytes());
    }

    /// Ratchet the sponge state into a domain-separated 32-byte chaining value for squeezing.
    fn ratchet_cv(&mut self) -> [u32; 8] {
        if self.buf_len < 64 {
            self.buf[self.buf_len..].fill(0);
        }
        let words = b3_words_64(&self.buf);
        let st = b3_compress(
            &self.cv,
            &words,
            self.block_counter,
            self.buf_len as u32,
            B3_FLAG_CHUNK_END,
        );
        self.cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
        self.buf_len = 0;
        self.block_counter += 1;

        let mut block = [0u32; 16];
        block[0] = self.squeeze_counter as u32;
        block[1] = (self.squeeze_counter >> 32) as u32;
        self.squeeze_counter += 1;
        let out = b3_compress(
            &self.cv,
            &block,
            0,
            8,
            B3_FLAG_CHUNK_START | B3_FLAG_CHUNK_END | B3_FLAG_DERIVE_KEY_MATERIAL,
        );
        [
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
        ]
    }

    /// Prover-side PoW grinding: finds a `u64` nonce with at least `bits` leading zero bits
    /// and absorbs it into the transcript (exact match with `veil-ligerito::FsChallenger::grind_pow`).
    pub fn grind_pow(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            self.observe_u64(0);
            return 0;
        }
        debug_assert!(bits <= 32);
        let target = 1u64 << (64 - bits);
        let state_cv = self.ratchet_cv();
        let mut nonce = 0u64;
        loop {
            if b3_pow_u64_be(&state_cv, nonce) < target {
                self.observe_u64(nonce);
                return nonce;
            }
            nonce = nonce.wrapping_add(1);
        }
    }

    /// Verifier-side mirror of [`Self::grind_pow`].
    pub fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        if bits == 0 {
            self.observe_u64(nonce);
            return nonce == 0;
        }
        debug_assert!(bits <= 32);
        let target = 1u64 << (64 - bits);
        let state_cv = self.ratchet_cv();
        let ok = b3_pow_u64_be(&state_cv, nonce) < target;
        self.observe_u64(nonce);
        ok
    }

    #[inline]
    fn absorb_labeled(&mut self, label: &[u8], data: &[u8]) {
        self.observe_u64(label.len() as u64);
        self.observe_bytes(label);
        self.observe_u64(data.len() as u64);
        self.observe_bytes(data);
    }

    /// Pre-absorb the constant prefix (`domain.len()`, `domain`, `8u64`) shared by every
    /// `verify_grind(domain, bits, nonce)` trial so each nonce test only clones this stack
    /// struct, absorbs the 8-byte little-endian nonce, and ratchets.
    #[cfg(feature = "prover")]
    #[inline]
    fn grind_prefix(&self, domain: &[u8]) -> Self {
        let mut base = self.clone();
        base.observe_u64(domain.len() as u64);
        base.observe_bytes(domain);
        base.observe_u64(8);
        base
    }

    /// Check whether `nonce` yields `bits` trailing zero bits (via `mask = u32::MAX >> (32 - bits)`)
    /// from a pre-absorbed [`Self::grind_prefix`] state. Matches `Transcript::verify_grind` bit-for-bit.
    #[cfg(feature = "prover")]
    #[inline]
    fn test_grind_nonce(&self, nonce: u64, mask: u32) -> bool {
        let mut trial = self.clone();
        trial.observe_u64(nonce);
        let cv = trial.ratchet_cv();
        let zero = [0u32; 16];
        let st = b3_compress(
            &cv,
            &zero,
            0,
            0,
            B3_FLAG_CHUNK_START | B3_FLAG_CHUNK_END | B3_FLAG_ROOT,
        );
        (st[0] & mask) == 0
    }
}

impl Transcript for Blake3Transcript {
    fn absorb_root(&mut self, root: &MerkleRoot) {
        if let Some(hash) = &root.root {
            self.absorb_labeled(b"merkle_root", hash);
        }
    }

    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]) {
        let bytes = unsafe {
            core::slice::from_raw_parts(elems.as_ptr() as *const u8, core::mem::size_of_val(elems))
        };
        self.absorb_labeled(b"field_elements", bytes);
    }

    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F) {
        let bytes = unsafe {
            core::slice::from_raw_parts(&elem as *const F as *const u8, core::mem::size_of::<F>())
        };
        self.absorb_labeled(b"field_element", bytes);
    }

    fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.absorb_labeled(label, data);
    }

    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F {
        let mut xof = Blake3Squeeze::from_cv(self.ratchet_cv());
        let mut bytes = [0u8; 32];
        let n = core::mem::size_of::<F>();
        xof.fill_bytes(&mut bytes[..n]);
        elem_from_le_bytes(&bytes[..n])
    }

    fn get_query(&mut self, max: usize) -> usize {
        let mut xof = Blake3Squeeze::from_cv(self.ratchet_cv());
        (xof.next_u64() as usize) % max
    }

    fn get_distinct_queries(&mut self, max: usize, count: usize) -> Vec<usize> {
        let actual_count = count.min(max);
        let mut queries = Vec::with_capacity(actual_count);
        let mut xof = Blake3Squeeze::from_cv(self.ratchet_cv());
        while queries.len() < actual_count {
            let q = (xof.next_u64() as usize) % max;
            if !queries.contains(&q) {
                queries.push(q);
            }
        }
        queries.sort_unstable();
        queries
    }
}

/// Merlin-based Fiat-Shamir transcript (recommended, requires std and merlin feature)
#[cfg(feature = "transcript-merlin")]
#[derive(Clone)]
pub struct MerlinTranscript {
    transcript: merlin::Transcript,
}

#[cfg(feature = "transcript-merlin")]
impl MerlinTranscript {
    pub fn new(domain: &'static [u8]) -> Self {
        Self {
            transcript: merlin::Transcript::new(domain),
        }
    }
}

#[cfg(feature = "transcript-merlin")]
impl Transcript for MerlinTranscript {
    fn absorb_root(&mut self, root: &MerkleRoot) {
        if let Some(hash) = &root.root {
            self.transcript.append_message(b"merkle_root", hash);
        }
    }

    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]) {
        let bytes = unsafe {
            core::slice::from_raw_parts(elems.as_ptr() as *const u8, core::mem::size_of_val(elems))
        };
        self.transcript.append_message(b"field_elements", bytes);
    }

    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F) {
        let bytes = unsafe {
            core::slice::from_raw_parts(&elem as *const F as *const u8, core::mem::size_of::<F>())
        };
        self.transcript.append_message(b"field_element", bytes);
    }

    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F {
        let mut bytes = [0u8; 32];
        let n = core::mem::size_of::<F>();
        self.transcript.challenge_bytes(b"challenge", &mut bytes[..n]);
        elem_from_le_bytes(&bytes[..n])
    }

    fn absorb_bytes(&mut self, _label: &[u8], data: &[u8]) {
        // Merlin uses static labels; use a fixed label for public data binding
        self.transcript.append_message(b"bound_data", data);
    }

    fn get_query(&mut self, max: usize) -> usize {
        let mut bytes = [0u8; 8];
        self.transcript.challenge_bytes(b"query", &mut bytes);
        let value = u64::from_le_bytes(bytes);
        (value as usize) % max // Returns 0..max-1 (0-based)
    }

    fn get_distinct_queries(&mut self, max: usize, count: usize) -> Vec<usize> {
        // Can't get more distinct queries than max available
        let actual_count = count.min(max);
        let mut queries = Vec::with_capacity(actual_count);

        // Use Vec for deduplication - efficient for small counts (148 queries)
        while queries.len() < actual_count {
            let q = self.get_query(max);
            if !queries.contains(&q) {
                queries.push(q);
            }
        }

        queries.sort_unstable();
        queries
    }
}

/// SHA-256 Fiat-Shamir transcript (deterministic, no_std, wasm-friendly)
///
/// Uses deterministic hash-based expansion for all random values.
/// This ensures identical behavior across native, WASM, and all platforms.
#[derive(Clone)]
pub struct Sha256Transcript {
    hasher: Sha256,
    counter: u32,
    julia_compatible: bool,
    /// When true, absorb methods include type labels and length prefixes
    /// to prevent message boundary confusion. Enabled by default.
    domain_separated: bool,
}

impl Sha256Transcript {
    pub fn new(seed: i32) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(seed.to_le_bytes());

        Self {
            hasher,
            counter: 0,
            julia_compatible: false,
            domain_separated: true,
        }
    }

    /// Create a raw transcript without domain separation labels.
    /// Use this when you need plain SHA256(data) absorbs without type
    /// tags or length prefixes (e.g. for third-party interop).
    pub fn new_raw(seed: i32) -> Self {
        let mut t = Self::new(seed);
        t.domain_separated = false;
        t
    }

    /// Transcript using Ligerito.jl's 1-based query indexing. Only the
    /// query convention matches; proofs are not interoperable with Ligerito.jl.
    pub fn new_julia_compatible(seed: i32) -> Self {
        let mut transcript = Self::new(seed);
        transcript.julia_compatible = true;
        transcript
    }

    #[inline]
    fn squeeze_block(&mut self) -> [u8; 32] {
        self.hasher.update(self.counter.to_le_bytes());
        self.counter += 1;
        self.hasher.clone().finalize().into()
    }

    /// Squeeze deterministic bytes from the transcript.
    /// Uses pure SHA256 expansion - no external RNG dependencies.
    /// This ensures identical output on native, WASM, and all platforms.
    fn squeeze_bytes(&mut self, count: usize) -> Vec<u8> {
        let digest = self.squeeze_block();

        if count <= 32 {
            digest[..count].to_vec()
        } else {
            // For more than 32 bytes, hash repeatedly
            let mut result = Vec::with_capacity(count);
            result.extend_from_slice(&digest[..]);

            while result.len() < count {
                let digest = self.squeeze_block();
                let needed = count - result.len();
                result.extend_from_slice(&digest[..needed.min(32)]);
            }

            result
        }
    }
}

impl Transcript for Sha256Transcript {
    fn absorb_root(&mut self, root: &MerkleRoot) {
        if let Some(hash) = &root.root {
            if self.domain_separated {
                self.hasher.update(b"merkle_root");
                self.hasher.update(&(hash.len() as u64).to_le_bytes());
            }
            self.hasher.update(hash);
        }
    }

    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]) {
        let bytes = unsafe {
            core::slice::from_raw_parts(elems.as_ptr() as *const u8, core::mem::size_of_val(elems))
        };
        if self.domain_separated {
            self.hasher.update(b"field_elements");
            self.hasher.update(&(bytes.len() as u64).to_le_bytes());
        }
        self.hasher.update(bytes);
    }

    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F) {
        let bytes = unsafe {
            core::slice::from_raw_parts(&elem as *const F as *const u8, core::mem::size_of::<F>())
        };
        if self.domain_separated {
            self.hasher.update(b"field_element");
            self.hasher.update(&(bytes.len() as u64).to_le_bytes());
        }
        self.hasher.update(bytes);
    }

    fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.hasher.update(label);
        self.hasher.update(&(data.len() as u64).to_le_bytes());
        self.hasher.update(data);
    }

    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F {
        let n = core::mem::size_of::<F>();
        if n <= 32 {
            let block = self.squeeze_block();
            return elem_from_le_bytes(&block[..n]);
        }
        // Use deterministic squeeze_bytes for cross-platform compatibility
        let bytes = self.squeeze_bytes(n);
        elem_from_le_bytes(&bytes)
    }

    fn get_query(&mut self, max: usize) -> usize {
        // Use deterministic stack-allocated squeeze_block for cross-platform compatibility
        let block = self.squeeze_block();
        let value = u64::from_le_bytes([
            block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
        ]);

        if self.julia_compatible {
            ((value as usize) % max + 1) - 1 // 1-based generation, 0-based return
        } else {
            (value as usize) % max // Direct 0-based
        }
    }

    fn get_distinct_queries(&mut self, max: usize, count: usize) -> Vec<usize> {
        // Can't get more distinct queries than max available
        let actual_count = count.min(max);
        let mut queries = Vec::with_capacity(actual_count);

        // Use Vec for deduplication - efficient for small counts (148 queries)
        while queries.len() < actual_count {
            let q = self.get_query(max);
            if !queries.contains(&q) {
                queries.push(q);
            }
        }

        queries.sort_unstable();
        queries
    }
}

/// BLAKE2b-based Fiat-Shamir transcript (optimized for Substrate runtimes)
/// Uses sp_io::hashing::blake2_256 host function in no_std
#[cfg(feature = "transcript-blake2b")]
#[derive(Clone)]
pub struct Blake2bTranscript {
    state: [u8; 32],
    counter: u32,
}

#[cfg(feature = "transcript-blake2b")]
impl Blake2bTranscript {
    /// Create a new BLAKE2b transcript with domain separation
    pub fn new(domain: &[u8]) -> Self {
        #[cfg(feature = "std")]
        let state = {
            use blake2::digest::consts::U32;
            use blake2::{Blake2b, Digest};
            type Blake2b256 = Blake2b<U32>;
            let hash = Blake2b256::digest(domain);
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&hash);
            arr
        };

        #[cfg(not(feature = "std"))]
        let state = sp_io::hashing::blake2_256(domain);

        Self { state, counter: 0 }
    }

    /// Hash input data with BLAKE2b-256
    fn hash(data: &[u8]) -> [u8; 32] {
        #[cfg(feature = "std")]
        {
            use blake2::digest::consts::U32;
            use blake2::{Blake2b, Digest};
            type Blake2b256 = Blake2b<U32>;
            let hash = Blake2b256::digest(data);
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&hash);
            arr
        }

        #[cfg(not(feature = "std"))]
        {
            sp_io::hashing::blake2_256(data)
        }
    }

    /// Absorb data into the transcript state
    fn absorb(&mut self, label: &[u8], data: &[u8]) {
        #[cfg(feature = "std")]
        {
            use blake2::digest::consts::U32;
            use blake2::{Blake2b, Digest};
            type Blake2b256 = Blake2b<U32>;
            let mut hasher = Blake2b256::new();
            hasher.update(&self.state);
            hasher.update(label);
            hasher.update((data.len() as u64).to_le_bytes());
            hasher.update(data);
            let hash = hasher.finalize();
            self.state.copy_from_slice(&hash);
        }

        #[cfg(not(feature = "std"))]
        {
            let mut input = Vec::with_capacity(self.state.len() + label.len() + 8 + data.len());
            input.extend_from_slice(&self.state);
            input.extend_from_slice(label);
            input.extend_from_slice(&(data.len() as u64).to_le_bytes());
            input.extend_from_slice(data);
            self.state = Self::hash(&input);
        }
    }

    /// Squeeze challenge bytes from the transcript
    fn squeeze(&mut self, label: &[u8]) -> [u8; 32] {
        #[cfg(feature = "std")]
        {
            use blake2::digest::consts::U32;
            use blake2::{Blake2b, Digest};
            type Blake2b256 = Blake2b<U32>;
            let mut hasher = Blake2b256::new();
            hasher.update(&self.state);
            hasher.update(b"challenge");
            hasher.update(label);
            hasher.update(self.counter.to_le_bytes());
            self.counter += 1;
            let hash = hasher.finalize();
            self.state.copy_from_slice(&hash);
            self.state
        }

        #[cfg(not(feature = "std"))]
        {
            let mut input = Vec::with_capacity(self.state.len() + 9 + label.len() + 4);
            input.extend_from_slice(&self.state);
            input.extend_from_slice(b"challenge");
            input.extend_from_slice(label);
            input.extend_from_slice(&self.counter.to_le_bytes());
            self.counter += 1;
            self.state = Self::hash(&input);
            self.state
        }
    }
}

#[cfg(feature = "transcript-blake2b")]
impl Transcript for Blake2bTranscript {
    fn absorb_root(&mut self, root: &MerkleRoot) {
        if let Some(hash) = &root.root {
            self.absorb(b"merkle_root", hash);
        }
    }

    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]) {
        let bytes = unsafe {
            core::slice::from_raw_parts(elems.as_ptr() as *const u8, core::mem::size_of_val(elems))
        };
        self.absorb(b"field_elements", bytes);
    }

    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F) {
        let bytes = unsafe {
            core::slice::from_raw_parts(&elem as *const F as *const u8, core::mem::size_of::<F>())
        };
        self.absorb(b"field_element", bytes);
    }

    fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.absorb(label, data);
    }

    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F {
        let bytes = self.squeeze(b"field_challenge");
        elem_from_le_bytes(&bytes[..core::mem::size_of::<F>()])
    }

    fn get_query(&mut self, max: usize) -> usize {
        let bytes = self.squeeze(b"query");
        let value = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        (value as usize) % max
    }

    #[cfg(feature = "std")]
    fn get_distinct_queries(&mut self, max: usize, count: usize) -> Vec<usize> {
        let actual_count = count.min(max);
        let mut queries = Vec::with_capacity(actual_count);
        let mut seen = HashSet::new();

        while queries.len() < actual_count {
            let q = self.get_query(max);
            if seen.insert(q) {
                queries.push(q);
            }
        }

        queries.sort_unstable();
        queries
    }

    #[cfg(not(feature = "std"))]
    fn get_distinct_queries(&mut self, max: usize, count: usize) -> alloc::vec::Vec<usize> {
        let actual_count = count.min(max);
        let mut queries = alloc::vec::Vec::with_capacity(actual_count);
        let mut seen = HashSet::new();

        while queries.len() < actual_count {
            let q = self.get_query(max);
            if seen.insert(q) {
                queries.push(q);
            }
        }

        queries.sort_unstable();
        queries
    }
}

/// Factory for creating transcripts
pub enum TranscriptType {
    /// Bare-metal BLAKE3 sponge transcript (default, `no_std`, zero extra deps)
    Blake3,
    #[cfg(feature = "transcript-merlin")]
    Merlin,
    Sha256(i32), // seed
    #[cfg(feature = "transcript-blake2b")]
    Blake2b,
}

/// Domain-separation label for per-phase Fiat-Shamir query grinding.
pub const QUERY_GRIND_DOMAIN: &[u8] = b"ligerito-query-grind-v1";

/// Wrapper type that can hold any supported transcript implementation
#[derive(Clone)]
pub enum FiatShamir {
    Blake3(Blake3Transcript),
    #[cfg(feature = "transcript-merlin")]
    Merlin(MerlinTranscript),
    Sha256(Sha256Transcript),
    #[cfg(feature = "transcript-blake2b")]
    Blake2b(Blake2bTranscript),
}

impl Default for FiatShamir {
    fn default() -> Self {
        Self::new_blake3()
    }
}

impl FiatShamir {
    /// Create a new transcript
    pub fn new(transcript_type: TranscriptType) -> Self {
        match transcript_type {
            TranscriptType::Blake3 => FiatShamir::Blake3(Blake3Transcript::new(b"ligerito-v1")),
            #[cfg(feature = "transcript-merlin")]
            TranscriptType::Merlin => FiatShamir::Merlin(MerlinTranscript::new(b"ligerito-v1")),
            TranscriptType::Sha256(seed) => FiatShamir::Sha256(Sha256Transcript::new(seed)),
            #[cfg(feature = "transcript-blake2b")]
            TranscriptType::Blake2b => FiatShamir::Blake2b(Blake2bTranscript::new(b"ligerito-v1")),
        }
    }

    /// Create BLAKE3 sponge transcript (default across native, WASM, and `no_std`)
    pub fn new_blake3() -> Self {
        Self::new(TranscriptType::Blake3)
    }

    /// Create BLAKE3 sponge transcript with a custom domain-separation label
    pub fn new_blake3_with_domain(domain: &[u8]) -> Self {
        FiatShamir::Blake3(Blake3Transcript::new(domain))
    }

    /// Create Merlin transcript (requires transcript-merlin feature)
    #[cfg(feature = "transcript-merlin")]
    pub fn new_merlin() -> Self {
        Self::new(TranscriptType::Merlin)
    }

    /// Create SHA256 transcript with domain separation
    pub fn new_sha256(seed: i32) -> Self {
        let mut transcript = Sha256Transcript::new(seed);
        transcript.julia_compatible = true;
        FiatShamir::Sha256(transcript)
    }

    /// Create SHA256 transcript without domain separation labels.
    /// For third-party interop where the verifier expects plain absorbs.
    pub fn new_sha256_raw(seed: i32) -> Self {
        let mut transcript = Sha256Transcript::new_raw(seed);
        transcript.julia_compatible = true;
        FiatShamir::Sha256(transcript)
    }

    /// Create BLAKE2b transcript (optimized for Substrate runtimes)
    #[cfg(feature = "transcript-blake2b")]
    pub fn new_blake2b() -> Self {
        Self::new(TranscriptType::Blake2b)
    }

    /// Search for a proof-of-work grinding nonce producing `bits` trailing zero bits in the
    /// next `BinaryElem128` challenge, advancing `self` to the winning transcript state.
    /// When `bits == 0`, returns `0` without touching the transcript.
    #[cfg(feature = "prover")]
    pub fn grind(&mut self, domain: &[u8], bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        assert!(bits <= 32, "grind bits must be <= 32, got {bits}");
        let blake3_base = match self {
            FiatShamir::Blake3(t) => Some(t.grind_prefix(domain)),
            _ => None,
        };
        if let Some(base) = blake3_base {
            let mask = u32::MAX >> (32 - bits);
            let best_nonce = {
                #[cfg(feature = "parallel")]
                {
                    if bits >= 8 {
                        use rayon::prelude::*;
                        const BATCH: u64 = 2048;
                        let mut start = 0u64;
                        loop {
                            let end = start.saturating_add(BATCH);
                            if let Some(found) = (start..end)
                                .into_par_iter()
                                .filter(|&nonce| base.test_grind_nonce(nonce, mask))
                                .min()
                            {
                                break found;
                            }
                            if end == u64::MAX {
                                unreachable!("64-bit nonce search exhausted for <= 32-bit grind");
                            }
                            start = end;
                        }
                    } else {
                        (0u64..)
                            .find(|&nonce| base.test_grind_nonce(nonce, mask))
                            .expect("64-bit nonce search exhausted for <= 32-bit grind")
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    (0u64..)
                        .find(|&nonce| base.test_grind_nonce(nonce, mask))
                        .expect("64-bit nonce search exhausted for <= 32-bit grind")
                }
            };
            let ok = self.verify_grind(domain, bits, best_nonce);
            debug_assert!(ok);
            return best_nonce;
        }
        for nonce in 0u64.. {
            let mut trial = self.clone();
            if trial.verify_grind(domain, bits, nonce) {
                *self = trial;
                return nonce;
            }
        }
        unreachable!("64-bit nonce search exhausted for <= 32-bit grind")
    }
}

// Implement Transcript trait for the wrapper
impl Transcript for FiatShamir {
    fn absorb_root(&mut self, root: &MerkleRoot) {
        match self {
            FiatShamir::Blake3(t) => t.absorb_root(root),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.absorb_root(root),
            FiatShamir::Sha256(t) => t.absorb_root(root),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.absorb_root(root),
        }
    }

    fn absorb_elems<F: BinaryFieldElement>(&mut self, elems: &[F]) {
        match self {
            FiatShamir::Blake3(t) => t.absorb_elems(elems),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.absorb_elems(elems),
            FiatShamir::Sha256(t) => t.absorb_elems(elems),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.absorb_elems(elems),
        }
    }

    fn absorb_elem<F: BinaryFieldElement>(&mut self, elem: F) {
        match self {
            FiatShamir::Blake3(t) => t.absorb_elem(elem),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.absorb_elem(elem),
            FiatShamir::Sha256(t) => t.absorb_elem(elem),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.absorb_elem(elem),
        }
    }

    fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        match self {
            FiatShamir::Blake3(t) => t.absorb_bytes(label, data),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.absorb_bytes(label, data),
            FiatShamir::Sha256(t) => t.absorb_bytes(label, data),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.absorb_bytes(label, data),
        }
    }

    fn get_challenge<F: BinaryFieldElement>(&mut self) -> F {
        match self {
            FiatShamir::Blake3(t) => t.get_challenge(),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.get_challenge(),
            FiatShamir::Sha256(t) => t.get_challenge(),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.get_challenge(),
        }
    }

    fn get_query(&mut self, max: usize) -> usize {
        match self {
            FiatShamir::Blake3(t) => t.get_query(max),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.get_query(max),
            FiatShamir::Sha256(t) => t.get_query(max),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.get_query(max),
        }
    }

    fn get_distinct_queries(&mut self, max: usize, count: usize) -> Vec<usize> {
        match self {
            FiatShamir::Blake3(t) => t.get_distinct_queries(max, count),
            #[cfg(feature = "transcript-merlin")]
            FiatShamir::Merlin(t) => t.get_distinct_queries(max, count),
            FiatShamir::Sha256(t) => t.get_distinct_queries(max, count),
            #[cfg(feature = "transcript-blake2b")]
            FiatShamir::Blake2b(t) => t.get_distinct_queries(max, count),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prover")]
    fn naive_grind(fs: &mut FiatShamir, domain: &[u8], bits: u32) -> u64 {
        if bits == 0 {
            return 0;
        }
        for nonce in 0u64.. {
            let mut trial = fs.clone();
            if trial.verify_grind(domain, bits, nonce) {
                *fs = trial;
                return nonce;
            }
        }
        unreachable!("64-bit nonce search exhausted for <= 32-bit grind")
    }

    #[cfg(feature = "prover")]
    #[test]
    fn test_grind_matches_naive_reference() {
        // Test across different sponge buffer alignments (split block, mid-block, exact 64-byte fill).
        for extra_len in [0usize, 6, 45] {
            let mut init = FiatShamir::new_blake3();
            if extra_len > 0 {
                let pad = [0xA5u8; 45];
                init.absorb_bytes(b"p", &pad[..extra_len]);
            }

            for bits in [0u32, 1, 8, 12] {
                let mut fast = init.clone();
                let mut naive = init.clone();

                let fast_nonce = fast.grind(QUERY_GRIND_DOMAIN, bits);
                let naive_nonce = naive_grind(&mut naive, QUERY_GRIND_DOMAIN, bits);
                assert_eq!(
                    fast_nonce, naive_nonce,
                    "nonce mismatch for extra_len={extra_len}, bits={bits}"
                );

                let fast_challenge: BinaryElem128 = fast.get_challenge();
                let naive_challenge: BinaryElem128 = naive.get_challenge();
                assert_eq!(
                    fast_challenge, naive_challenge,
                    "post-grind challenge mismatch for extra_len={extra_len}, bits={bits}"
                );

                let mut verifier = init.clone();
                assert!(
                    verifier.verify_grind(QUERY_GRIND_DOMAIN, bits, fast_nonce),
                    "verify_grind rejected nonce for extra_len={extra_len}, bits={bits}"
                );
                let verifier_challenge: BinaryElem128 = verifier.get_challenge();
                assert_eq!(fast_challenge, verifier_challenge);
            }
        }
    }
}
