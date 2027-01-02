//! Bare-metal BLAKE3 compression & specialized 16-way AVX-512F / 8-way AVX2 / 8-way NEON
//! kernels for 128-bit WOTS+C chains, batch verification, and fixed-sum salt grinding.
//!
//! Uses runtime-dispatched capability tokens under `std` (compile-time under `no_std`),
//! so plain `cargo build --release` hits full AVX-512 / AVX2 / NEON speed with zero `RUSTFLAGS`.

pub type Hash16 = [u8; 16];
pub type Hash32 = [u8; 32];

pub const BLAKE3_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

pub const FLAG_CHUNK_START: u32 = 1 << 0;
pub const FLAG_CHUNK_END: u32 = 1 << 1;
pub const FLAG_PARENT: u32 = 1 << 2;
pub const FLAG_ROOT: u32 = 1 << 3;
pub const FLAG_KEYED_HASH: u32 = 1 << 4;
pub const FLAG_DERIVE_KEY_MATERIAL: u32 = 1 << 6;

// ---------------------------------------------------------------------------
// Wire format v2 (keyed). Every WOTS+C hash is exactly a standard single-block
// `blake3::keyed_hash(key, block64)` truncated to 16 bytes:
//
//   chain step : key   = entity(16) || slot_le(8) || "WOTS+Cv2"            (packed tweak, no derive)
//                block = 0^40 || chain_le(4) || val(16) || step_le(4)      (6 live words: m10..m15)
//   msg-salt   : key   = msg_cv (32 B pre-hash of (entity, slot, msg))
//                block = "WOTSmsg2" || 0^40 || salt(16)                     (grind counter in m15)
//
// Domain separation is structural: chain-step blocks always have m0 = m1 = 0 while msg-salt
// blocks carry the tag "WOTSmsg2" there, so the two can never be the same compression input
// whatever the keys. The chain-step key additionally ends in "WOTS+Cv2", which no other keyed
// hash in this crate uses (`KEY_LEAF_B` ends in "-leaf-b!").
// ---------------------------------------------------------------------------

/// Little-endian words of the chain-step key tag `b"WOTS+Cv2"` (key bytes 24..32).
pub const CHAIN_KEY_TAG: [u32; 2] = [
    u32::from_le_bytes(*b"WOTS"),
    u32::from_le_bytes(*b"+Cv2"),
];
/// Little-endian words of the msg-salt block tag `b"WOTSmsg2"` (block bytes 0..8).
pub const MSG_BLOCK_TAG: [u32; 2] = [
    u32::from_le_bytes(*b"WOTS"),
    u32::from_le_bytes(*b"msg2"),
];
/// Flags for a WOTS+C chain step: standard BLAKE3 `keyed_hash` of one 64-byte block.
pub const FLAG_CHAIN_STEP: u32 = FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_KEYED_HASH;
/// Flags for a WOTS+C message-salt hash: standard BLAKE3 `keyed_hash` of one 64-byte block.
pub const FLAG_MSG_SALT: u32 = FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_KEYED_HASH;
/// Block length of every WOTS+C chain-step / msg-salt compression.
pub const WOTS_BLOCK_LEN: u32 = 64;

const MSG_SCHEDULE: [[usize; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

/// All 7 BLAKE3 rounds fully unrolled with literal message indices (generated from
/// `MSG_SCHEDULE`), so SIMD kernels index their message array with constants and LLVM can
/// constant-fold the zero words of sparse blocks. `$g!(a, b, c, d, mx, my)` is the backend's G.
#[allow(unused_macros)] // used only by the SIMD backends
macro_rules! blake3_rounds_unrolled {
    ($g:ident) => {{
        // round 0
        $g!(0, 4, 8, 12, 0, 1);
        $g!(1, 5, 9, 13, 2, 3);
        $g!(2, 6, 10, 14, 4, 5);
        $g!(3, 7, 11, 15, 6, 7);
        $g!(0, 5, 10, 15, 8, 9);
        $g!(1, 6, 11, 12, 10, 11);
        $g!(2, 7, 8, 13, 12, 13);
        $g!(3, 4, 9, 14, 14, 15);
        // round 1
        $g!(0, 4, 8, 12, 2, 6);
        $g!(1, 5, 9, 13, 3, 10);
        $g!(2, 6, 10, 14, 7, 0);
        $g!(3, 7, 11, 15, 4, 13);
        $g!(0, 5, 10, 15, 1, 11);
        $g!(1, 6, 11, 12, 12, 5);
        $g!(2, 7, 8, 13, 9, 14);
        $g!(3, 4, 9, 14, 15, 8);
        // round 2
        $g!(0, 4, 8, 12, 3, 4);
        $g!(1, 5, 9, 13, 10, 12);
        $g!(2, 6, 10, 14, 13, 2);
        $g!(3, 7, 11, 15, 7, 14);
        $g!(0, 5, 10, 15, 6, 5);
        $g!(1, 6, 11, 12, 9, 0);
        $g!(2, 7, 8, 13, 11, 15);
        $g!(3, 4, 9, 14, 8, 1);
        // round 3
        $g!(0, 4, 8, 12, 10, 7);
        $g!(1, 5, 9, 13, 12, 9);
        $g!(2, 6, 10, 14, 14, 3);
        $g!(3, 7, 11, 15, 13, 15);
        $g!(0, 5, 10, 15, 4, 0);
        $g!(1, 6, 11, 12, 11, 2);
        $g!(2, 7, 8, 13, 5, 8);
        $g!(3, 4, 9, 14, 1, 6);
        // round 4
        $g!(0, 4, 8, 12, 12, 13);
        $g!(1, 5, 9, 13, 9, 11);
        $g!(2, 6, 10, 14, 15, 10);
        $g!(3, 7, 11, 15, 14, 8);
        $g!(0, 5, 10, 15, 7, 2);
        $g!(1, 6, 11, 12, 5, 3);
        $g!(2, 7, 8, 13, 0, 1);
        $g!(3, 4, 9, 14, 6, 4);
        // round 5
        $g!(0, 4, 8, 12, 9, 14);
        $g!(1, 5, 9, 13, 11, 5);
        $g!(2, 6, 10, 14, 8, 12);
        $g!(3, 7, 11, 15, 15, 1);
        $g!(0, 5, 10, 15, 13, 3);
        $g!(1, 6, 11, 12, 0, 10);
        $g!(2, 7, 8, 13, 2, 6);
        $g!(3, 4, 9, 14, 4, 7);
        // round 6
        $g!(0, 4, 8, 12, 11, 15);
        $g!(1, 5, 9, 13, 5, 0);
        $g!(2, 6, 10, 14, 1, 9);
        $g!(3, 7, 11, 15, 8, 6);
        $g!(0, 5, 10, 15, 14, 10);
        $g!(1, 6, 11, 12, 2, 12);
        $g!(2, 7, 8, 13, 3, 4);
        $g!(3, 4, 9, 14, 7, 13);
    }};
}

/// Round-0 G-functions 0..=4 only. For v2 chain steps they consume message words `m[0..10]`,
/// which are all zero, so this prefix depends only on the per-lane key and is hoisted out of
/// the step loop.
#[allow(unused_macros)] // used only by the SIMD backends
macro_rules! blake3_round0_head {
    ($g:ident) => {{
        $g!(0, 4, 8, 12, 0, 1);
        $g!(1, 5, 9, 13, 2, 3);
        $g!(2, 6, 10, 14, 4, 5);
        $g!(3, 7, 11, 15, 6, 7);
        $g!(0, 5, 10, 15, 8, 9);
    }};
}

/// Everything after [`blake3_round0_head`]: round-0 G5..=G7 and rounds 1..=6.
#[allow(unused_macros)] // used only by the SIMD backends
macro_rules! blake3_after_round0_head {
    ($g:ident) => {{
        $g!(1, 6, 11, 12, 10, 11);
        $g!(2, 7, 8, 13, 12, 13);
        $g!(3, 4, 9, 14, 14, 15);
        $g!(0, 4, 8, 12, 2, 6);
        $g!(1, 5, 9, 13, 3, 10);
        $g!(2, 6, 10, 14, 7, 0);
        $g!(3, 7, 11, 15, 4, 13);
        $g!(0, 5, 10, 15, 1, 11);
        $g!(1, 6, 11, 12, 12, 5);
        $g!(2, 7, 8, 13, 9, 14);
        $g!(3, 4, 9, 14, 15, 8);
        $g!(0, 4, 8, 12, 3, 4);
        $g!(1, 5, 9, 13, 10, 12);
        $g!(2, 6, 10, 14, 13, 2);
        $g!(3, 7, 11, 15, 7, 14);
        $g!(0, 5, 10, 15, 6, 5);
        $g!(1, 6, 11, 12, 9, 0);
        $g!(2, 7, 8, 13, 11, 15);
        $g!(3, 4, 9, 14, 8, 1);
        $g!(0, 4, 8, 12, 10, 7);
        $g!(1, 5, 9, 13, 12, 9);
        $g!(2, 6, 10, 14, 14, 3);
        $g!(3, 7, 11, 15, 13, 15);
        $g!(0, 5, 10, 15, 4, 0);
        $g!(1, 6, 11, 12, 11, 2);
        $g!(2, 7, 8, 13, 5, 8);
        $g!(3, 4, 9, 14, 1, 6);
        $g!(0, 4, 8, 12, 12, 13);
        $g!(1, 5, 9, 13, 9, 11);
        $g!(2, 6, 10, 14, 15, 10);
        $g!(3, 7, 11, 15, 14, 8);
        $g!(0, 5, 10, 15, 7, 2);
        $g!(1, 6, 11, 12, 5, 3);
        $g!(2, 7, 8, 13, 0, 1);
        $g!(3, 4, 9, 14, 6, 4);
        $g!(0, 4, 8, 12, 9, 14);
        $g!(1, 5, 9, 13, 11, 5);
        $g!(2, 6, 10, 14, 8, 12);
        $g!(3, 7, 11, 15, 15, 1);
        $g!(0, 5, 10, 15, 13, 3);
        $g!(1, 6, 11, 12, 0, 10);
        $g!(2, 7, 8, 13, 2, 6);
        $g!(3, 4, 9, 14, 4, 7);
        $g!(0, 4, 8, 12, 11, 15);
        $g!(1, 5, 9, 13, 5, 0);
        $g!(2, 6, 10, 14, 1, 9);
        $g!(3, 7, 11, 15, 8, 6);
        $g!(0, 5, 10, 15, 14, 10);
        $g!(1, 6, 11, 12, 2, 12);
        $g!(2, 7, 8, 13, 3, 4);
        $g!(3, 4, 9, 14, 7, 13);
    }};
}

/// Round-0 G-functions 0..=6 only. For v2 msg-salt grinding they consume only
/// `m[0..14]` (tag, zeros, and fixed salt words `s0..s1`), so this prefix is
/// loop-invariant across all grind iterations.
#[allow(unused_macros)]
macro_rules! blake3_round0_g0_to_g6 {
    ($g:ident) => {{
        $g!(0, 4, 8, 12, 0, 1);
        $g!(1, 5, 9, 13, 2, 3);
        $g!(2, 6, 10, 14, 4, 5);
        $g!(3, 7, 11, 15, 6, 7);
        $g!(0, 5, 10, 15, 8, 9);
        $g!(1, 6, 11, 12, 10, 11);
        $g!(2, 7, 8, 13, 12, 13);
    }};
}

/// Everything after [`blake3_round0_g0_to_g6`]: round-0 G7 and rounds 1..=6.
#[allow(unused_macros)]
macro_rules! blake3_after_round0_g6 {
    ($g:ident) => {{
        // round 0 G7
        $g!(3, 4, 9, 14, 14, 15);
        // round 1
        $g!(0, 4, 8, 12, 2, 6);
        $g!(1, 5, 9, 13, 3, 10);
        $g!(2, 6, 10, 14, 7, 0);
        $g!(3, 7, 11, 15, 4, 13);
        $g!(0, 5, 10, 15, 1, 11);
        $g!(1, 6, 11, 12, 12, 5);
        $g!(2, 7, 8, 13, 9, 14);
        $g!(3, 4, 9, 14, 15, 8);
        // round 2
        $g!(0, 4, 8, 12, 3, 4);
        $g!(1, 5, 9, 13, 10, 12);
        $g!(2, 6, 10, 14, 13, 2);
        $g!(3, 7, 11, 15, 7, 14);
        $g!(0, 5, 10, 15, 6, 5);
        $g!(1, 6, 11, 12, 9, 0);
        $g!(2, 7, 8, 13, 11, 15);
        $g!(3, 4, 9, 14, 8, 1);
        // round 3
        $g!(0, 4, 8, 12, 10, 7);
        $g!(1, 5, 9, 13, 12, 9);
        $g!(2, 6, 10, 14, 14, 3);
        $g!(3, 7, 11, 15, 13, 15);
        $g!(0, 5, 10, 15, 4, 0);
        $g!(1, 6, 11, 12, 11, 2);
        $g!(2, 7, 8, 13, 5, 8);
        $g!(3, 4, 9, 14, 1, 6);
        // round 4
        $g!(0, 4, 8, 12, 12, 13);
        $g!(1, 5, 9, 13, 9, 11);
        $g!(2, 6, 10, 14, 15, 10);
        $g!(3, 7, 11, 15, 14, 8);
        $g!(0, 5, 10, 15, 7, 2);
        $g!(1, 6, 11, 12, 5, 3);
        $g!(2, 7, 8, 13, 0, 1);
        $g!(3, 4, 9, 14, 6, 4);
        // round 5
        $g!(0, 4, 8, 12, 9, 14);
        $g!(1, 5, 9, 13, 11, 5);
        $g!(2, 6, 10, 14, 8, 12);
        $g!(3, 7, 11, 15, 15, 1);
        $g!(0, 5, 10, 15, 13, 3);
        $g!(1, 6, 11, 12, 0, 10);
        $g!(2, 7, 8, 13, 2, 6);
        $g!(3, 4, 9, 14, 4, 7);
        // round 6
        $g!(0, 4, 8, 12, 11, 15);
        $g!(1, 5, 9, 13, 5, 0);
        $g!(2, 6, 10, 14, 1, 9);
        $g!(3, 7, 11, 15, 8, 6);
        $g!(0, 5, 10, 15, 14, 10);
        $g!(1, 6, 11, 12, 2, 12);
        $g!(2, 7, 8, 13, 3, 4);
        $g!(3, 4, 9, 14, 7, 13);
    }};
}

/// One independent WOTS+C chain walk job for multi-signature batch verification.
#[derive(Clone, Copy, Debug)]
pub struct ChainJob {
    pub entity: [u32; 4],
    pub slot_lo: u32,
    pub slot_hi: u32,
    pub chain: u32,
    pub start_step: u32,
    pub steps: u32,
    pub val: [u32; 4],
}

#[inline(always)]
pub fn bytes16_to_words4(b: &Hash16) -> [u32; 4] {
    [
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
    ]
}

#[inline(always)]
pub fn words4_to_bytes16(w: &[u32; 4]) -> Hash16 {
    let mut out = [0u8; 16];
    for i in 0..4 {
        let b = w[i].to_le_bytes();
        out[i * 4..i * 4 + 4].copy_from_slice(&b);
    }
    out
}

#[inline(always)]
pub fn bytes32_to_words8(b: &Hash32) -> [u32; 8] {
    let mut out = [0u32; 8];
    for i in 0..8 {
        out[i] = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    }
    out
}

#[inline(always)]
fn g_scalar(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

/// Core scalar BLAKE3 compression returning the 8-word chaining value (`s[0..8] ^ s[8..16]`).
#[inline(always)]
pub fn compress_cv_scalar(
    cv: &[u32; 8],
    m: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 8] {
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
        g_scalar(&mut s, 0, 4, 8, 12, m[sched[0]], m[sched[1]]);
        g_scalar(&mut s, 1, 5, 9, 13, m[sched[2]], m[sched[3]]);
        g_scalar(&mut s, 2, 6, 10, 14, m[sched[4]], m[sched[5]]);
        g_scalar(&mut s, 3, 7, 11, 15, m[sched[6]], m[sched[7]]);
        g_scalar(&mut s, 0, 5, 10, 15, m[sched[8]], m[sched[9]]);
        g_scalar(&mut s, 1, 6, 11, 12, m[sched[10]], m[sched[11]]);
        g_scalar(&mut s, 2, 7, 8, 13, m[sched[12]], m[sched[13]]);
        g_scalar(&mut s, 3, 4, 9, 14, m[sched[14]], m[sched[15]]);
    }
    [
        s[0] ^ s[8],
        s[1] ^ s[9],
        s[2] ^ s[10],
        s[3] ^ s[11],
        s[4] ^ s[12],
        s[5] ^ s[13],
        s[6] ^ s[14],
        s[7] ^ s[15],
    ]
}

/// Absorb an arbitrary-length byte slice into a 32-byte BLAKE3 chaining value
/// (used to pre-hash `(entity, slot, msg)` before WOTS+C salt grinding, and to hash 16 chain ends).
pub fn absorb_cv(domain_tag: u64, data: &[u8]) -> [u32; 8] {
    let mut cv = BLAKE3_IV;
    let mut block_counter = 0u64;
    let mut off = 0usize;
    if data.is_empty() {
        let zero = [0u32; 16];
        return compress_cv_scalar(
            &cv,
            &zero,
            domain_tag,
            0,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
        );
    }
    while off < data.len() {
        let take = (data.len() - off).min(64);
        let mut buf = [0u8; 64];
        buf[..take].copy_from_slice(&data[off..off + take]);
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = u32::from_le_bytes([
                buf[i * 4],
                buf[i * 4 + 1],
                buf[i * 4 + 2],
                buf[i * 4 + 3],
            ]);
        }
        let mut flags = 0u32;
        if off == 0 {
            flags |= FLAG_CHUNK_START;
        }
        if off + take == data.len() {
            flags |= FLAG_CHUNK_END;
        }
        cv = compress_cv_scalar(&cv, &words, domain_tag ^ block_counter, take as u32, flags);
        block_counter += 1;
        off += take;
    }
    cv
}

/// Single scalar WOTS+C chain step (wire format v2):
/// `keyed_hash(entity || slot || "WOTS+Cv2", 0^40 || chain || val || step)[..16]`.
#[inline(always)]
pub fn chain_step_scalar(
    entity: &[u32; 4],
    slot_lo: u32,
    slot_hi: u32,
    chain: u32,
    step: u32,
    val: &[u32; 4],
) -> [u32; 4] {
    let key = [
        entity[0], entity[1], entity[2], entity[3], slot_lo, slot_hi, CHAIN_KEY_TAG[0],
        CHAIN_KEY_TAG[1],
    ];
    let m = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, chain, val[0], val[1], val[2], val[3], step,
    ];
    let out = compress_cv_scalar(&key, &m, 0, WOTS_BLOCK_LEN, FLAG_CHAIN_STEP);
    [out[0], out[1], out[2], out[3]]
}

/// Single scalar WOTS+C message-salt hash (wire format v2):
/// `keyed_hash(msg_cv, "WOTSmsg2" || 0^40 || salt)[..16]`.
#[inline(always)]
pub fn msg_salt_hash_scalar(msg_cv: &[u32; 8], salt_words: &[u32; 4]) -> [u32; 4] {
    let m = [
        MSG_BLOCK_TAG[0], MSG_BLOCK_TAG[1], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, salt_words[0],
        salt_words[1], salt_words[2], salt_words[3],
    ];
    let out = compress_cv_scalar(msg_cv, &m, 0, WOTS_BLOCK_LEN, FLAG_MSG_SALT);
    [out[0], out[1], out[2], out[3]]
}

/// Exact horizontal byte sum of 16 bytes stored as 4 `u32` words (`0..=4080`).
#[inline(always)]
pub fn byte_sum_words4(w: &[u32; 4]) -> u32 {
    const MASK: u32 = 0x00ff_00ff;
    let even = (w[0] & MASK) + (w[1] & MASK) + (w[2] & MASK) + (w[3] & MASK);
    let odd = ((w[0] >> 8) & MASK)
        + ((w[1] >> 8) & MASK)
        + ((w[2] >> 8) & MASK)
        + ((w[3] >> 8) & MASK);
    let s16 = even + odd;
    (s16 & 0xffff) + (s16 >> 16)
}

/// Round-0 G0..=G4 of a scalar v2 chain step: depends only on `(entity, slot_lo, slot_hi)`.
#[inline(always)]
fn chain_prefix_scalar(entity: &[u32; 4], slot_lo: u32, slot_hi: u32) -> [u32; 16] {
    let mut s = [
        entity[0],
        entity[1],
        entity[2],
        entity[3],
        slot_lo,
        slot_hi,
        CHAIN_KEY_TAG[0],
        CHAIN_KEY_TAG[1],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        0,
        0,
        WOTS_BLOCK_LEN,
        FLAG_CHAIN_STEP,
    ];
    macro_rules! g {
        ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
            g_scalar(&mut s, $a, $b, $c, $d, 0, 0);
        };
    }
    blake3_round0_head!(g);
    s
}

/// Finish a scalar v2 chain step from a [`chain_prefix_scalar`] state.
#[inline(always)]
fn chain_finish_scalar(
    pre: &[u32; 16],
    chain: u32,
    step: u32,
    val: &[u32; 4],
) -> [u32; 4] {
    let mut s = *pre;
    let blk = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, chain, val[0], val[1], val[2], val[3], step,
    ];
    macro_rules! g {
        ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
            g_scalar(&mut s, $a, $b, $c, $d, blk[$x], blk[$y]);
        };
    }
    blake3_after_round0_head!(g);
    [s[0] ^ s[8], s[1] ^ s[9], s[2] ^ s[10], s[3] ^ s[11]]
}

/// Round-0 G0..=G6 of a scalar v2 msg-salt compression: loop-invariant across all grind counters.
#[inline(always)]
fn msg_salt_prefix_scalar(msg_cv: &[u32; 8], salt_base: &[u32; 4]) -> [u32; 16] {
    let mut s = [
        msg_cv[0],
        msg_cv[1],
        msg_cv[2],
        msg_cv[3],
        msg_cv[4],
        msg_cv[5],
        msg_cv[6],
        msg_cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        0,
        0,
        WOTS_BLOCK_LEN,
        FLAG_MSG_SALT,
    ];
    let blk = [
        MSG_BLOCK_TAG[0],
        MSG_BLOCK_TAG[1],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        salt_base[0],
        salt_base[1],
        salt_base[2],
        0,
    ];
    macro_rules! g {
        ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
            g_scalar(&mut s, $a, $b, $c, $d, blk[$x], blk[$y]);
        };
    }
    blake3_round0_g0_to_g6!(g);
    s
}

/// Finish a scalar v2 msg-salt compression from a [`msg_salt_prefix_scalar`] state.
#[inline(always)]
fn msg_salt_finish_scalar(
    pre: &[u32; 16],
    tag0: u32,
    tag1: u32,
    s0: u32,
    s1: u32,
    s2: u32,
    ctr: u32,
) -> [u32; 4] {
    let mut s = *pre;
    let blk = [
        tag0, tag1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, s0, s1, s2, ctr,
    ];
    macro_rules! g {
        ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {
            g_scalar(&mut s, $a, $b, $c, $d, blk[$x], blk[$y]);
        };
    }
    blake3_after_round0_g6!(g);
    [s[0] ^ s[8], s[1] ^ s[9], s[2] ^ s[10], s[3] ^ s[11]]
}

/// Scalar 16-chain lockstep walk (portable oracle & WASM path).
/// Hoists the shared round-0 key prefix once for all 16 chains and pipelines
/// groups of 4 independent chains to expose ILP on scalar/WASM targets.
pub fn walk_chains_16_scalar(
    entity: &[u32; 4],
    slot_lo: u32,
    slot_hi: u32,
    start_steps: &[u32; 16],
    counts: &[u32; 16],
    vals: &mut [[u32; 4]; 16],
) {
    let pre = chain_prefix_scalar(entity, slot_lo, slot_hi);
    let mut base = 0usize;
    while base < 16 {
        let mut s0 = start_steps[base];
        let mut s1 = start_steps[base + 1];
        let mut s2 = start_steps[base + 2];
        let mut s3 = start_steps[base + 3];
        let mut r0 = counts[base];
        let mut r1 = counts[base + 1];
        let mut r2 = counts[base + 2];
        let mut r3 = counts[base + 3];
        let mut v0 = vals[base];
        let mut v1 = vals[base + 1];
        let mut v2 = vals[base + 2];
        let mut v3 = vals[base + 3];
        let c0 = base as u32;
        let c1 = (base + 1) as u32;
        let c2 = (base + 2) as u32;
        let c3 = (base + 3) as u32;

        let min_r = r0.min(r1).min(r2).min(r3);
        for _ in 0..min_r {
            let n0 = chain_finish_scalar(&pre, c0, s0, &v0);
            let n1 = chain_finish_scalar(&pre, c1, s1, &v1);
            let n2 = chain_finish_scalar(&pre, c2, s2, &v2);
            let n3 = chain_finish_scalar(&pre, c3, s3, &v3);
            v0 = n0;
            v1 = n1;
            v2 = n2;
            v3 = n3;
            s0 += 1;
            s1 += 1;
            s2 += 1;
            s3 += 1;
        }
        r0 -= min_r;
        r1 -= min_r;
        r2 -= min_r;
        r3 -= min_r;

        for _ in 0..r0 {
            v0 = chain_finish_scalar(&pre, c0, s0, &v0);
            s0 += 1;
        }
        for _ in 0..r1 {
            v1 = chain_finish_scalar(&pre, c1, s1, &v1);
            s1 += 1;
        }
        for _ in 0..r2 {
            v2 = chain_finish_scalar(&pre, c2, s2, &v2);
            s2 += 1;
        }
        for _ in 0..r3 {
            v3 = chain_finish_scalar(&pre, c3, s3, &v3);
            s3 += 1;
        }

        vals[base] = v0;
        vals[base + 1] = v1;
        vals[base + 2] = v2;
        vals[base + 3] = v3;
        base += 4;
    }
}

/// Scalar pool walk for batch verification.
pub fn walk_chains_pool_scalar(jobs: &mut [ChainJob]) {
    for job in jobs.iter_mut() {
        if job.steps == 0 {
            continue;
        }
        let pre = chain_prefix_scalar(&job.entity, job.slot_lo, job.slot_hi);
        let mut step = job.start_step;
        let mut v = job.val;
        for _ in 0..job.steps {
            v = chain_finish_scalar(&pre, job.chain, step, &v);
            step += 1;
        }
        job.val = v;
    }
}

/// Scalar deterministic salt grinding: finds the smallest `counter >= 0` such that
/// `byte_sum(H_msg(msg_cv, [salt_base[0], salt_base[1], salt_base[2], salt_base[3].wrapping_add(counter)])) == target_sum`
/// (the counter lives in salt word 3 = block word `m[15]`, the last word round 0 consumes, so
/// round 0 G0..=G6 is hoisted outside the grind loop)
pub fn grind_salt_scalar_impl(
    msg_cv: &[u32; 8],
    salt_base: &[u32; 4],
    target_sum: u32,
) -> ([u32; 4], [u32; 4]) {
    let pre = msg_salt_prefix_scalar(msg_cv, salt_base);
    let mut c = 0u32;
    loop {
        let ctr = salt_base[3].wrapping_add(c);
        let digest = msg_salt_finish_scalar(
            &pre,
            MSG_BLOCK_TAG[0],
            MSG_BLOCK_TAG[1],
            salt_base[0],
            salt_base[1],
            salt_base[2],
            ctr,
        );
        if byte_sum_words4(&digest) == target_sum {
            let salt = [salt_base[0], salt_base[1], salt_base[2], ctr];
            return (salt, digest);
        }
        c = c.wrapping_add(1);
    }
}

/// Scalar deterministic salt grinding for standard 16-chain WOTS+C (`272 B`).
pub fn grind_salt_scalar(
    msg_cv: &[u32; 8],
    salt_base: &[u32; 4],
    target_sum: u32,
) -> ([u32; 4], [u32; 4]) {
    grind_salt_scalar_impl(msg_cv, salt_base, target_sum)
}


// ===========================================================================
// Pluggable Runtime-Dispatched SIMD Capability Tokens
// ===========================================================================

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug)]
pub struct WotsX86Avx512(());

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
impl WotsX86Avx512 {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("avx512f");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "avx512f");
        ok.then_some(Self(()))
    }

    #[inline]
    pub fn walk_chains_16(
        self,
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        start_steps: &[u32; 16],
        counts: &[u32; 16],
        vals: &mut [[u32; 4]; 16],
    ) {
        unsafe { avx512::walk_chains_16_avx512(entity, slot_lo, slot_hi, start_steps, counts, vals) }
    }

    #[inline]
    pub fn walk_chains_pool(self, jobs: &mut [ChainJob]) {
        unsafe { avx512::walk_chains_pool_avx512(jobs) }
    }

    #[inline]
    pub fn grind_salt(
        self,
        msg_cv: &[u32; 8],
        salt_base: &[u32; 4],
        target_sum: u32,
    ) -> ([u32; 4], [u32; 4]) {
        unsafe { avx512::grind_salt_avx512(msg_cv, salt_base, target_sum) }
    }

}

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug)]
pub struct WotsX86Avx2(());

#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
impl WotsX86Avx2 {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "avx2");
        ok.then_some(Self(()))
    }

    #[inline]
    pub fn walk_chains_16(
        self,
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        start_steps: &[u32; 16],
        counts: &[u32; 16],
        vals: &mut [[u32; 4]; 16],
    ) {
        unsafe { avx2::walk_chains_16_avx2(entity, slot_lo, slot_hi, start_steps, counts, vals) }
    }

    #[inline]
    pub fn walk_chains_pool(self, jobs: &mut [ChainJob]) {
        unsafe { avx2::walk_chains_pool_avx2(jobs) }
    }

    #[inline]
    pub fn grind_salt(
        self,
        msg_cv: &[u32; 8],
        salt_base: &[u32; 4],
        target_sum: u32,
    ) -> ([u32; 4], [u32; 4]) {
        unsafe { avx2::grind_salt_avx2(msg_cv, salt_base, target_sum) }
    }

}

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
#[derive(Clone, Copy, Debug)]
pub struct WotsNeon(());

#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
impl WotsNeon {
    #[inline(always)]
    pub fn new() -> Option<Self> {
        #[cfg(feature = "std")]
        let ok = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(not(feature = "std"))]
        let ok = cfg!(target_feature = "neon");
        ok.then_some(Self(()))
    }

    #[inline]
    pub fn walk_chains_16(
        self,
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        start_steps: &[u32; 16],
        counts: &[u32; 16],
        vals: &mut [[u32; 4]; 16],
    ) {
        unsafe { neon::walk_chains_16_neon(entity, slot_lo, slot_hi, start_steps, counts, vals) }
    }

    #[inline]
    pub fn walk_chains_pool(self, jobs: &mut [ChainJob]) {
        unsafe { neon::walk_chains_pool_neon(jobs) }
    }

    #[inline]
    pub fn grind_salt(
        self,
        msg_cv: &[u32; 8],
        salt_base: &[u32; 4],
        target_sum: u32,
    ) -> ([u32; 4], [u32; 4]) {
        unsafe { neon::grind_salt_neon(msg_cv, salt_base, target_sum) }
    }

}

/// Active WOTS+C SIMD backend name on this CPU.
pub fn active_backend_name() -> &'static str {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if WotsX86Avx512::new().is_some() {
            return "x86-avx512f (16-way in-register ZMM)";
        }
        if WotsX86Avx2::new().is_some() {
            return "x86-avx2 (8-way in-register YMM)";
        }
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if WotsNeon::new().is_some() {
        return "aarch64-neon (4-way in-register NEON)";
    }
    "portable (scalar 1-way)"
}

/// Dispatched 16-chain lockstep walk (1-to-1 mapped to 16 ZMM lanes on AVX-512F!).
#[inline]
pub fn walk_chains_16(
    entity: &[u32; 4],
    slot_lo: u32,
    slot_hi: u32,
    start_steps: &[u32; 16],
    counts: &[u32; 16],
    vals: &mut [[u32; 4]; 16],
) {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if let Some(tok) = WotsX86Avx512::new() {
            tok.walk_chains_16(entity, slot_lo, slot_hi, start_steps, counts, vals);
            return;
        }
        if let Some(tok) = WotsX86Avx2::new() {
            tok.walk_chains_16(entity, slot_lo, slot_hi, start_steps, counts, vals);
            return;
        }
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if let Some(tok) = WotsNeon::new() {
        tok.walk_chains_16(entity, slot_lo, slot_hi, start_steps, counts, vals);
        return;
    }
    walk_chains_16_scalar(entity, slot_lo, slot_hi, start_steps, counts, vals);
}

/// Full per-chain position table for one 16-chain WOTS+C key, structure-of-arrays:
/// `table[pos][word][chain]` is word `word` of chain `chain` at position `pos` (`0 = seed`,
/// `255 = chain end`). 256 × 4 × 16 × 4 B = 64 KiB.
pub type ChainTable = [[[u32; 16]; 4]; 256];

/// Walk all 16 chains from their seeds (position 0) to position 255, recording every
/// intermediate value into `table`. Bit-identical to 255 successive `walk_chains_16` steps.
#[inline]
pub fn walk_chains_16_record(
    entity: &[u32; 4],
    slot_lo: u32,
    slot_hi: u32,
    seeds: &[[u32; 4]; 16],
    table: &mut ChainTable,
) {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    if WotsX86Avx512::new().is_some() {
        unsafe { avx512::walk_chains_16_record_avx512(entity, slot_lo, slot_hi, seeds, table) };
        return;
    }
    walk_chains_16_record_generic(entity, slot_lo, slot_hi, seeds, table);
}

/// Portable recording walk: one dispatched `walk_chains_16` step per position.
pub fn walk_chains_16_record_generic(
    entity: &[u32; 4],
    slot_lo: u32,
    slot_hi: u32,
    seeds: &[[u32; 4]; 16],
    table: &mut ChainTable,
) {
    let mut vals = *seeds;
    let ones = [1u32; 16];
    let mut starts = [0u32; 16];
    for pos in 0..256usize {
        for c in 0..16 {
            for w in 0..4 {
                table[pos][w][c] = vals[c][w];
            }
        }
        if pos == 255 {
            break;
        }
        walk_chains_16(entity, slot_lo, slot_hi, &starts, &ones, &mut vals);
        for st in starts.iter_mut() {
            *st += 1;
        }
    }
}

/// Dispatched dynamic-refill chain pool walk (100% SIMD lane utilization for batch verify!).
#[inline]
pub fn walk_chains_pool(jobs: &mut [ChainJob]) {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if let Some(tok) = WotsX86Avx512::new() {
            tok.walk_chains_pool(jobs);
            return;
        }
        if let Some(tok) = WotsX86Avx2::new() {
            tok.walk_chains_pool(jobs);
            return;
        }
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if let Some(tok) = WotsNeon::new() {
        tok.walk_chains_pool(jobs);
        return;
    }
    walk_chains_pool_scalar(jobs);
}

/// Dispatched deterministic WOTS+C salt grinding (finds smallest counter with `sum(d) == target_sum`).
#[inline]
pub fn grind_salt(
    msg_cv: &[u32; 8],
    salt_base: &[u32; 4],
    target_sum: u32,
) -> ([u32; 4], [u32; 4]) {
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        if let Some(tok) = WotsX86Avx512::new() {
            return tok.grind_salt(msg_cv, salt_base, target_sum);
        }
        if let Some(tok) = WotsX86Avx2::new() {
            return tok.grind_salt(msg_cv, salt_base, target_sum);
        }
    }
    #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
    if let Some(tok) = WotsNeon::new() {
        return tok.grind_salt(msg_cv, salt_base, target_sum);
    }
    grind_salt_scalar(msg_cv, salt_base, target_sum)
}


// ===========================================================================
// 16-way AVX-512F In-Register WOTS+C Kernels (x86_64)
// ===========================================================================
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod avx512 {
    use core::arch::x86_64::*;

    use super::{
        BLAKE3_IV, CHAIN_KEY_TAG, ChainJob, FLAG_CHAIN_STEP, FLAG_MSG_SALT, MSG_BLOCK_TAG,
        WOTS_BLOCK_LEN,
    };

    /// 16-way BLAKE3 compression of one block (`counter = 0`), returning output words 0..4.
    /// Written over the full schedule; zero message words are constant-folded by LLVM.
    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn compress16(cv: &[__m512i; 8], m: &[__m512i; 16], flags: u32) -> [__m512i; 4] {
        let zero = _mm512_setzero_si512();
        let mut v = [
            cv[0],
            cv[1],
            cv[2],
            cv[3],
            cv[4],
            cv[5],
            cv[6],
            cv[7],
            _mm512_set1_epi32(BLAKE3_IV[0] as i32),
            _mm512_set1_epi32(BLAKE3_IV[1] as i32),
            _mm512_set1_epi32(BLAKE3_IV[2] as i32),
            _mm512_set1_epi32(BLAKE3_IV[3] as i32),
            zero,
            zero,
            _mm512_set1_epi32(WOTS_BLOCK_LEN as i32),
            _mm512_set1_epi32(flags as i32),
        ];
        macro_rules! g {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), m[$x]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 16);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 12);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), m[$y]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 8);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 7);
            }};
        }
        blake3_rounds_unrolled!(g);
        [
            _mm512_xor_si512(v[0], v[8]),
            _mm512_xor_si512(v[1], v[9]),
            _mm512_xor_si512(v[2], v[10]),
            _mm512_xor_si512(v[3], v[11]),
        ]
    }

    /// Round-0 G0..=G4 of a v2 chain step: depends only on the per-lane key (`m[0..6]`), so it
    /// is computed once per walk (or per pool refill) instead of once per step.
    /// Register layout: `m[0..4]` entity, `m[4..6]` slot, `m[6]` chain, `m[7]` step, `m[8..12]` val.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn chain_prefix16(m: &[__m512i; 12]) -> [__m512i; 16] {
        let zero = _mm512_setzero_si512();
        let mut v = [
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[5],
            _mm512_set1_epi32(CHAIN_KEY_TAG[0] as i32),
            _mm512_set1_epi32(CHAIN_KEY_TAG[1] as i32),
            _mm512_set1_epi32(BLAKE3_IV[0] as i32),
            _mm512_set1_epi32(BLAKE3_IV[1] as i32),
            _mm512_set1_epi32(BLAKE3_IV[2] as i32),
            _mm512_set1_epi32(BLAKE3_IV[3] as i32),
            zero,
            zero,
            _mm512_set1_epi32(WOTS_BLOCK_LEN as i32),
            _mm512_set1_epi32(FLAG_CHAIN_STEP as i32),
        ];
        let blk = [zero; 16];
        macro_rules! g {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), blk[$x]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 16);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 12);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), blk[$y]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 8);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 7);
            }};
        }
        blake3_round0_head!(g);
        v
    }

    /// Finish a v2 chain step from a [`chain_prefix16`] state (round-0 G5.. and rounds 1..6).
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn chain_finish16(pre: &[__m512i; 16], m: &[__m512i; 12]) -> [__m512i; 4] {
        let zero = _mm512_setzero_si512();
        let mut v = *pre;
        let blk = [
            zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m[6], m[8], m[9], m[10],
            m[11], m[7],
        ];
        macro_rules! g {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), blk[$x]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 16);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 12);
                v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), blk[$y]);
                v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 8);
                v[c] = _mm512_add_epi32(v[c], v[d]);
                v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 7);
            }};
        }
        blake3_after_round0_head!(g);
        [
            _mm512_xor_si512(v[0], v[8]),
            _mm512_xor_si512(v[1], v[9]),
            _mm512_xor_si512(v[2], v[10]),
            _mm512_xor_si512(v[3], v[11]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn walk_chains_16_avx512(
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        start_steps: &[u32; 16],
        counts: &[u32; 16],
        vals: &mut [[u32; 4]; 16],
    ) {
        let mut v0 = [0u32; 16];
        let mut v1 = [0u32; 16];
        let mut v2 = [0u32; 16];
        let mut v3 = [0u32; 16];
        for i in 0..16 {
            v0[i] = vals[i][0];
            v1[i] = vals[i][1];
            v2[i] = vals[i][2];
            v3[i] = vals[i][3];
        }

        let chains_arr: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut m = [
            _mm512_set1_epi32(entity[0] as i32),
            _mm512_set1_epi32(entity[1] as i32),
            _mm512_set1_epi32(entity[2] as i32),
            _mm512_set1_epi32(entity[3] as i32),
            _mm512_set1_epi32(slot_lo as i32),
            _mm512_set1_epi32(slot_hi as i32),
            _mm512_loadu_si512(chains_arr.as_ptr() as *const _),
            _mm512_loadu_si512(start_steps.as_ptr() as *const _),
            _mm512_loadu_si512(v0.as_ptr() as *const _),
            _mm512_loadu_si512(v1.as_ptr() as *const _),
            _mm512_loadu_si512(v2.as_ptr() as *const _),
            _mm512_loadu_si512(v3.as_ptr() as *const _),
        ];

        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi32(1);
        let mut rem = _mm512_loadu_si512(counts.as_ptr() as *const _);

        let pre = chain_prefix16(&m);
        loop {
            let active = _mm512_cmpgt_epi32_mask(rem, zero);
            if active == 0 {
                break;
            }
            let out = chain_finish16(&pre, &m);
            m[8] = _mm512_mask_mov_epi32(m[8], active, out[0]);
            m[9] = _mm512_mask_mov_epi32(m[9], active, out[1]);
            m[10] = _mm512_mask_mov_epi32(m[10], active, out[2]);
            m[11] = _mm512_mask_mov_epi32(m[11], active, out[3]);
            m[7] = _mm512_mask_add_epi32(m[7], active, m[7], one);
            rem = _mm512_mask_sub_epi32(rem, active, rem, one);
        }

        _mm512_storeu_si512(v0.as_mut_ptr() as *mut _, m[8]);
        _mm512_storeu_si512(v1.as_mut_ptr() as *mut _, m[9]);
        _mm512_storeu_si512(v2.as_mut_ptr() as *mut _, m[10]);
        _mm512_storeu_si512(v3.as_mut_ptr() as *mut _, m[11]);
        for i in 0..16 {
            vals[i] = [v0[i], v1[i], v2[i], v3[i]];
        }
    }

    /// Recording variant of `walk_chains_16_avx512`: all 16 lanes walk 255 steps in lockstep
    /// from position 0, storing the 4 value registers into `table[pos]` before every step
    /// (and the chain ends into `table[255]`). No masking: every lane is always active.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn walk_chains_16_record_avx512(
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        seeds: &[[u32; 4]; 16],
        table: &mut super::ChainTable,
    ) {
        for c in 0..16 {
            for w in 0..4 {
                table[0][w][c] = seeds[c][w];
            }
        }
        let chains_arr: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut m = [
            _mm512_set1_epi32(entity[0] as i32),
            _mm512_set1_epi32(entity[1] as i32),
            _mm512_set1_epi32(entity[2] as i32),
            _mm512_set1_epi32(entity[3] as i32),
            _mm512_set1_epi32(slot_lo as i32),
            _mm512_set1_epi32(slot_hi as i32),
            _mm512_loadu_si512(chains_arr.as_ptr() as *const _),
            _mm512_setzero_si512(),
            _mm512_loadu_si512(table[0][0].as_ptr() as *const _),
            _mm512_loadu_si512(table[0][1].as_ptr() as *const _),
            _mm512_loadu_si512(table[0][2].as_ptr() as *const _),
            _mm512_loadu_si512(table[0][3].as_ptr() as *const _),
        ];
        let one = _mm512_set1_epi32(1);
        let pre = chain_prefix16(&m);
        for pos in 1..256usize {
            let out = chain_finish16(&pre, &m);
            m[8] = out[0];
            m[9] = out[1];
            m[10] = out[2];
            m[11] = out[3];
            m[7] = _mm512_add_epi32(m[7], one);
            let row = &mut table[pos];
            _mm512_storeu_si512(row[0].as_mut_ptr() as *mut _, out[0]);
            _mm512_storeu_si512(row[1].as_mut_ptr() as *mut _, out[1]);
            _mm512_storeu_si512(row[2].as_mut_ptr() as *mut _, out[2]);
            _mm512_storeu_si512(row[3].as_mut_ptr() as *mut _, out[3]);
        }
    }

    /// Dynamic lane-refilling 16-way AVX-512F pool executor for batch signature verification.
    /// Keeps all 16 ZMM lanes saturated by immediately refilling any lane that completes.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn walk_chains_pool_avx512(jobs: &mut [ChainJob]) {
        let total = jobs.len();
        if total == 0 {
            return;
        }

        let mut lane_job = [usize::MAX; 16];
        let mut next_idx = 0usize;

        let mut m_arr = [[0u32; 16]; 12];
        let mut rem_arr = [0u32; 16];

        #[inline(always)]
        fn load_lane(
            lane: usize,
            idx: usize,
            j: &ChainJob,
            m_arr: &mut [[u32; 16]; 12],
            rem_arr: &mut [u32; 16],
            lane_job: &mut [usize; 16],
        ) {
            lane_job[lane] = idx;
            m_arr[0][lane] = j.entity[0];
            m_arr[1][lane] = j.entity[1];
            m_arr[2][lane] = j.entity[2];
            m_arr[3][lane] = j.entity[3];
            m_arr[4][lane] = j.slot_lo;
            m_arr[5][lane] = j.slot_hi;
            m_arr[6][lane] = j.chain;
            m_arr[7][lane] = j.start_step;
            m_arr[8][lane] = j.val[0];
            m_arr[9][lane] = j.val[1];
            m_arr[10][lane] = j.val[2];
            m_arr[11][lane] = j.val[3];
            rem_arr[lane] = j.steps;
        }

        // Initial fill (skip 0-step jobs)
        for lane in 0..16 {
            while next_idx < total && jobs[next_idx].steps == 0 {
                next_idx += 1;
            }
            if next_idx < total {
                let j = jobs[next_idx];
                load_lane(lane, next_idx, &j, &mut m_arr, &mut rem_arr, &mut lane_job);
                next_idx += 1;
            }
        }

        let mut m = [
            _mm512_loadu_si512(m_arr[0].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[1].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[2].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[3].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[4].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[5].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[6].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[7].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[8].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[9].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[10].as_ptr() as *const _),
            _mm512_loadu_si512(m_arr[11].as_ptr() as *const _),
        ];
        let mut rem = _mm512_loadu_si512(rem_arr.as_ptr() as *const _);
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi32(1);

        loop {
            let active = _mm512_cmpgt_epi32_mask(rem, zero);
            if active == 0 {
                break;
            }

            // Compute min remaining steps among active lanes to run a tight inner loop with ZERO refills!
            _mm512_storeu_si512(rem_arr.as_mut_ptr() as *mut _, rem);
            let mut min_steps = u32::MAX;
            let mut tmp = active;
            while tmp != 0 {
                let lane = tmp.trailing_zeros() as usize;
                let r = rem_arr[lane];
                if r < min_steps {
                    min_steps = r;
                }
                tmp &= tmp - 1;
            }

            // Lane keys only change on refill, so the round-0 prefix is per outer iteration.
            let pre = chain_prefix16(&m);
            for _ in 0..min_steps {
                let out = chain_finish16(&pre, &m);
                m[8] = _mm512_mask_mov_epi32(m[8], active, out[0]);
                m[9] = _mm512_mask_mov_epi32(m[9], active, out[1]);
                m[10] = _mm512_mask_mov_epi32(m[10], active, out[2]);
                m[11] = _mm512_mask_mov_epi32(m[11], active, out[3]);
                m[7] = _mm512_add_epi32(m[7], one);
            }
            rem = _mm512_mask_sub_epi32(rem, active, rem, _mm512_set1_epi32(min_steps as i32));

            // Drain completed lanes and refill from queue
            let finished = active & _mm512_cmpeq_epi32_mask(rem, zero);
            if finished != 0 {
                for k in 0..12 {
                    _mm512_storeu_si512(m_arr[k].as_mut_ptr() as *mut _, m[k]);
                }
                _mm512_storeu_si512(rem_arr.as_mut_ptr() as *mut _, rem);

                let mut f = finished;
                let mut refilled_any = false;
                while f != 0 {
                    let lane = f.trailing_zeros() as usize;
                    let job_idx = lane_job[lane];
                    jobs[job_idx].val = [
                        m_arr[8][lane],
                        m_arr[9][lane],
                        m_arr[10][lane],
                        m_arr[11][lane],
                    ];
                    lane_job[lane] = usize::MAX;

                    while next_idx < total && jobs[next_idx].steps == 0 {
                        next_idx += 1;
                    }
                    if next_idx < total {
                        let j = jobs[next_idx];
                        load_lane(lane, next_idx, &j, &mut m_arr, &mut rem_arr, &mut lane_job);
                        next_idx += 1;
                        refilled_any = true;
                    }
                    f &= f - 1;
                }

                if refilled_any {
                    for k in 0..12 {
                        m[k] = _mm512_loadu_si512(m_arr[k].as_ptr() as *const _);
                    }
                    rem = _mm512_loadu_si512(rem_arr.as_ptr() as *const _);
                }
            }
        }
    }

    /// 16-way AVX-512F deterministic WOTS+C v2 salt grinding (counter in `m[15]`, ZMM SWAR byte sum).
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn grind_salt_avx512(
        msg_cv: &[u32; 8],
        salt_base: &[u32; 4],
        target_sum: u32,
    ) -> ([u32; 4], [u32; 4]) {
        let zero = _mm512_setzero_si512();
        let lane_off: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // Counter lives in salt word 3 = block word m[15].
        let mut ctr = _mm512_add_epi32(
            _mm512_set1_epi32(salt_base[3] as i32),
            _mm512_loadu_si512(lane_off.as_ptr() as *const _),
        );
        let step16 = _mm512_set1_epi32(16);
        let s0 = _mm512_set1_epi32(salt_base[0] as i32);
        let s1 = _mm512_set1_epi32(salt_base[1] as i32);
        let s2 = _mm512_set1_epi32(salt_base[2] as i32);
        let tag0 = _mm512_set1_epi32(MSG_BLOCK_TAG[0] as i32);
        let tag1 = _mm512_set1_epi32(MSG_BLOCK_TAG[1] as i32);
        let cv = [
            _mm512_set1_epi32(msg_cv[0] as i32),
            _mm512_set1_epi32(msg_cv[1] as i32),
            _mm512_set1_epi32(msg_cv[2] as i32),
            _mm512_set1_epi32(msg_cv[3] as i32),
            _mm512_set1_epi32(msg_cv[4] as i32),
            _mm512_set1_epi32(msg_cv[5] as i32),
            _mm512_set1_epi32(msg_cv[6] as i32),
            _mm512_set1_epi32(msg_cv[7] as i32),
        ];
        let mask_ff = _mm512_set1_epi32(0x00ff_00ff);
        let mask_ffff = _mm512_set1_epi32(0x0000_ffff);
        let target_vec = _mm512_set1_epi32(target_sum as i32);

        // Hoist round-0 G0..=G6 (depends only on msg_cv, tag, zeros, s0, s1 — invariant across all counters).
        let pre = {
            let mut v = [
                cv[0],
                cv[1],
                cv[2],
                cv[3],
                cv[4],
                cv[5],
                cv[6],
                cv[7],
                _mm512_set1_epi32(BLAKE3_IV[0] as i32),
                _mm512_set1_epi32(BLAKE3_IV[1] as i32),
                _mm512_set1_epi32(BLAKE3_IV[2] as i32),
                _mm512_set1_epi32(BLAKE3_IV[3] as i32),
                zero,
                zero,
                _mm512_set1_epi32(WOTS_BLOCK_LEN as i32),
                _mm512_set1_epi32(FLAG_MSG_SALT as i32),
            ];
            let block_pre = [
                tag0, tag1, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, s0, s1, s2,
                zero,
            ];
            macro_rules! g {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d) = ($a, $b, $c, $d);
                    v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), block_pre[$x]);
                    v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 16);
                    v[c] = _mm512_add_epi32(v[c], v[d]);
                    v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 12);
                    v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), block_pre[$y]);
                    v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 8);
                    v[c] = _mm512_add_epi32(v[c], v[d]);
                    v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 7);
                }};
            }
            blake3_round0_g0_to_g6!(g);
            v
        };

        let mut base_c = 0u32;
        loop {
            let block = [
                tag0, tag1, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, s0, s1, s2,
                ctr,
            ];
            let mut v = pre;
            macro_rules! g {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d) = ($a, $b, $c, $d);
                    v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), block[$x]);
                    v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 16);
                    v[c] = _mm512_add_epi32(v[c], v[d]);
                    v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 12);
                    v[a] = _mm512_add_epi32(_mm512_add_epi32(v[a], v[b]), block[$y]);
                    v[d] = _mm512_ror_epi32(_mm512_xor_si512(v[d], v[a]), 8);
                    v[c] = _mm512_add_epi32(v[c], v[d]);
                    v[b] = _mm512_ror_epi32(_mm512_xor_si512(v[b], v[c]), 7);
                }};
            }
            blake3_after_round0_g6!(g);
            let o0 = _mm512_xor_si512(v[0], v[8]);
            let o1 = _mm512_xor_si512(v[1], v[9]);
            let o2 = _mm512_xor_si512(v[2], v[10]);
            let o3 = _mm512_xor_si512(v[3], v[11]);

            let even = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_and_si512(o0, mask_ff), _mm512_and_si512(o1, mask_ff)),
                _mm512_add_epi32(_mm512_and_si512(o2, mask_ff), _mm512_and_si512(o3, mask_ff)),
            );
            let odd = _mm512_add_epi32(
                _mm512_add_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(o0, 8), mask_ff),
                    _mm512_and_si512(_mm512_srli_epi32(o1, 8), mask_ff),
                ),
                _mm512_add_epi32(
                    _mm512_and_si512(_mm512_srli_epi32(o2, 8), mask_ff),
                    _mm512_and_si512(_mm512_srli_epi32(o3, 8), mask_ff),
                ),
            );
            let s16 = _mm512_add_epi32(even, odd);
            let total =
                _mm512_add_epi32(_mm512_and_si512(s16, mask_ffff), _mm512_srli_epi32(s16, 16));

            let hit = _mm512_cmpeq_epi32_mask(total, target_vec);
            if hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                let mut a = [[0u32; 16]; 4];
                _mm512_storeu_si512(a[0].as_mut_ptr() as *mut _, o0);
                _mm512_storeu_si512(a[1].as_mut_ptr() as *mut _, o1);
                _mm512_storeu_si512(a[2].as_mut_ptr() as *mut _, o2);
                _mm512_storeu_si512(a[3].as_mut_ptr() as *mut _, o3);
                let salt = [
                    salt_base[0],
                    salt_base[1],
                    salt_base[2],
                    salt_base[3].wrapping_add(base_c.wrapping_add(lane as u32)),
                ];
                return (salt, [a[0][lane], a[1][lane], a[2][lane], a[3][lane]]);
            }

            ctr = _mm512_add_epi32(ctr, step16);
            base_c = base_c.wrapping_add(16);
        }
    }
}

// ===========================================================================
// 8-way AVX2 In-Register WOTS+C Kernels (x86_64)
// ===========================================================================
#[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
pub mod avx2 {
    use core::arch::x86_64::*;

    use super::{
        BLAKE3_IV, CHAIN_KEY_TAG, ChainJob, FLAG_CHAIN_STEP, FLAG_MSG_SALT, MSG_BLOCK_TAG,
        WOTS_BLOCK_LEN,
    };

    /// Round-0 G0..=G4 of an 8-way AVX2 v2 chain step (depends only on per-lane keys `m[0..6]`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn chain_prefix8(m: &[__m256i; 12], shuf16: __m256i, shuf8: __m256i) -> [__m256i; 16] {
        let zero = _mm256_setzero_si256();
        let blk = [zero; 16];
        let mut v = [
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[5],
            _mm256_set1_epi32(CHAIN_KEY_TAG[0] as i32),
            _mm256_set1_epi32(CHAIN_KEY_TAG[1] as i32),
            _mm256_set1_epi32(BLAKE3_IV[0] as i32),
            _mm256_set1_epi32(BLAKE3_IV[1] as i32),
            _mm256_set1_epi32(BLAKE3_IV[2] as i32),
            _mm256_set1_epi32(BLAKE3_IV[3] as i32),
            zero,
            zero,
            _mm256_set1_epi32(WOTS_BLOCK_LEN as i32),
            _mm256_set1_epi32(FLAG_CHAIN_STEP as i32),
        ];

        macro_rules! g8 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), blk[$x]);
                v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf16);
                v[c] = _mm256_add_epi32(v[c], v[d]);
                let t = _mm256_xor_si256(v[b], v[c]);
                v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
                v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), blk[$y]);
                v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf8);
                v[c] = _mm256_add_epi32(v[c], v[d]);
                let t = _mm256_xor_si256(v[b], v[c]);
                v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
            }};
        }

        blake3_round0_head!(g8);
        v
    }

    /// Finish an 8-way AVX2 v2 chain step from a [`chain_prefix8`] state (round-0 G5.. and rounds 1..6).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn chain_finish8(
        pre: &[__m256i; 16],
        m: &[__m256i; 12],
        shuf16: __m256i,
        shuf8: __m256i,
    ) -> [__m256i; 4] {
        let zero = _mm256_setzero_si256();
        let m16 = [
            zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m[6], m[8], m[9], m[10],
            m[11], m[7],
        ];
        let mut v = *pre;

        macro_rules! g8 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m16[$x]);
                v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf16);
                v[c] = _mm256_add_epi32(v[c], v[d]);
                let t = _mm256_xor_si256(v[b], v[c]);
                v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
                v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m16[$y]);
                v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf8);
                v[c] = _mm256_add_epi32(v[c], v[d]);
                let t = _mm256_xor_si256(v[b], v[c]);
                v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
            }};
        }

        blake3_after_round0_head!(g8);

        [
            _mm256_xor_si256(v[0], v[8]),
            _mm256_xor_si256(v[1], v[9]),
            _mm256_xor_si256(v[2], v[10]),
            _mm256_xor_si256(v[3], v[11]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn walk_chains_16_avx2(
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        start_steps: &[u32; 16],
        counts: &[u32; 16],
        vals: &mut [[u32; 4]; 16],
    ) {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);
        let shuf16 = _mm256_set_epi8(
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
        );
        let shuf8 = _mm256_set_epi8(
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
        );

        for half in 0..2 {
            let base = half * 8;
            let mut v0 = [0u32; 8];
            let mut v1 = [0u32; 8];
            let mut v2 = [0u32; 8];
            let mut v3 = [0u32; 8];
            let mut ch = [0u32; 8];
            let mut st = [0u32; 8];
            let mut rm = [0u32; 8];
            for i in 0..8 {
                let idx = base + i;
                v0[i] = vals[idx][0];
                v1[i] = vals[idx][1];
                v2[i] = vals[idx][2];
                v3[i] = vals[idx][3];
                ch[i] = idx as u32;
                st[i] = start_steps[idx];
                rm[i] = counts[idx];
            }
            let mut m = [
                _mm256_set1_epi32(entity[0] as i32),
                _mm256_set1_epi32(entity[1] as i32),
                _mm256_set1_epi32(entity[2] as i32),
                _mm256_set1_epi32(entity[3] as i32),
                _mm256_set1_epi32(slot_lo as i32),
                _mm256_set1_epi32(slot_hi as i32),
                _mm256_loadu_si256(ch.as_ptr() as *const __m256i),
                _mm256_loadu_si256(st.as_ptr() as *const __m256i),
                _mm256_loadu_si256(v0.as_ptr() as *const __m256i),
                _mm256_loadu_si256(v1.as_ptr() as *const __m256i),
                _mm256_loadu_si256(v2.as_ptr() as *const __m256i),
                _mm256_loadu_si256(v3.as_ptr() as *const __m256i),
            ];
            let mut rem = _mm256_loadu_si256(rm.as_ptr() as *const __m256i);
            let pre = chain_prefix8(&m, shuf16, shuf8);

            loop {
                let mask_vec = _mm256_cmpgt_epi32(rem, zero);
                if _mm256_testz_si256(mask_vec, mask_vec) != 0 {
                    break;
                }
                let out = chain_finish8(&pre, &m, shuf16, shuf8);
                m[8] = _mm256_blendv_epi8(m[8], out[0], mask_vec);
                m[9] = _mm256_blendv_epi8(m[9], out[1], mask_vec);
                m[10] = _mm256_blendv_epi8(m[10], out[2], mask_vec);
                m[11] = _mm256_blendv_epi8(m[11], out[3], mask_vec);
                m[7] = _mm256_add_epi32(m[7], _mm256_and_si256(one, mask_vec));
                rem = _mm256_sub_epi32(rem, _mm256_and_si256(one, mask_vec));
            }

            _mm256_storeu_si256(v0.as_mut_ptr() as *mut __m256i, m[8]);
            _mm256_storeu_si256(v1.as_mut_ptr() as *mut __m256i, m[9]);
            _mm256_storeu_si256(v2.as_mut_ptr() as *mut __m256i, m[10]);
            _mm256_storeu_si256(v3.as_mut_ptr() as *mut __m256i, m[11]);
            for i in 0..8 {
                vals[base + i] = [v0[i], v1[i], v2[i], v3[i]];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn walk_chains_pool_avx2(jobs: &mut [ChainJob]) {
        let total = jobs.len();
        if total == 0 {
            return;
        }
        let shuf16 = _mm256_set_epi8(
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
        );
        let shuf8 = _mm256_set_epi8(
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
        );
        let mut lane_job = [usize::MAX; 8];
        let mut next_idx = 0usize;
        let mut m_arr = [[0u32; 8]; 12];
        let mut rem_arr = [0u32; 8];

        #[inline(always)]
        fn load_lane(
            lane: usize,
            idx: usize,
            j: &ChainJob,
            m_arr: &mut [[u32; 8]; 12],
            rem_arr: &mut [u32; 8],
            lane_job: &mut [usize; 8],
        ) {
            lane_job[lane] = idx;
            m_arr[0][lane] = j.entity[0];
            m_arr[1][lane] = j.entity[1];
            m_arr[2][lane] = j.entity[2];
            m_arr[3][lane] = j.entity[3];
            m_arr[4][lane] = j.slot_lo;
            m_arr[5][lane] = j.slot_hi;
            m_arr[6][lane] = j.chain;
            m_arr[7][lane] = j.start_step;
            m_arr[8][lane] = j.val[0];
            m_arr[9][lane] = j.val[1];
            m_arr[10][lane] = j.val[2];
            m_arr[11][lane] = j.val[3];
            rem_arr[lane] = j.steps;
        }

        for lane in 0..8 {
            while next_idx < total && jobs[next_idx].steps == 0 {
                next_idx += 1;
            }
            if next_idx < total {
                let j = jobs[next_idx];
                load_lane(lane, next_idx, &j, &mut m_arr, &mut rem_arr, &mut lane_job);
                next_idx += 1;
            }
        }

        let mut m = [
            _mm256_loadu_si256(m_arr[0].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[1].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[2].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[3].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[4].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[5].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[6].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[7].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[8].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[9].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[10].as_ptr() as *const __m256i),
            _mm256_loadu_si256(m_arr[11].as_ptr() as *const __m256i),
        ];
        let mut rem = _mm256_loadu_si256(rem_arr.as_ptr() as *const __m256i);
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi32(1);

        loop {
            let active_vec = _mm256_cmpgt_epi32(rem, zero);
            let active_mask = _mm256_movemask_ps(_mm256_castsi256_ps(active_vec)) as u32;
            if active_mask == 0 {
                break;
            }
            _mm256_storeu_si256(rem_arr.as_mut_ptr() as *mut __m256i, rem);
            let mut min_steps = u32::MAX;
            let mut tmp = active_mask;
            while tmp != 0 {
                let lane = tmp.trailing_zeros() as usize;
                if rem_arr[lane] < min_steps {
                    min_steps = rem_arr[lane];
                }
                tmp &= tmp - 1;
            }

            let pre = chain_prefix8(&m, shuf16, shuf8);
            for _ in 0..min_steps {
                let out = chain_finish8(&pre, &m, shuf16, shuf8);
                m[8] = _mm256_blendv_epi8(m[8], out[0], active_vec);
                m[9] = _mm256_blendv_epi8(m[9], out[1], active_vec);
                m[10] = _mm256_blendv_epi8(m[10], out[2], active_vec);
                m[11] = _mm256_blendv_epi8(m[11], out[3], active_vec);
                m[7] = _mm256_add_epi32(m[7], one);
            }
            let sub = _mm256_and_si256(_mm256_set1_epi32(min_steps as i32), active_vec);
            rem = _mm256_sub_epi32(rem, sub);

            let zero_mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(rem, zero))) as u32;
            let finished = active_mask & zero_mask;
            if finished != 0 {
                for k in 0..12 {
                    _mm256_storeu_si256(m_arr[k].as_mut_ptr() as *mut __m256i, m[k]);
                }
                _mm256_storeu_si256(rem_arr.as_mut_ptr() as *mut __m256i, rem);

                let mut f = finished;
                let mut refilled = false;
                while f != 0 {
                    let lane = f.trailing_zeros() as usize;
                    let job_idx = lane_job[lane];
                    jobs[job_idx].val = [
                        m_arr[8][lane],
                        m_arr[9][lane],
                        m_arr[10][lane],
                        m_arr[11][lane],
                    ];
                    lane_job[lane] = usize::MAX;
                    while next_idx < total && jobs[next_idx].steps == 0 {
                        next_idx += 1;
                    }
                    if next_idx < total {
                        let j = jobs[next_idx];
                        load_lane(lane, next_idx, &j, &mut m_arr, &mut rem_arr, &mut lane_job);
                        next_idx += 1;
                        refilled = true;
                    }
                    f &= f - 1;
                }
                if refilled {
                    for k in 0..12 {
                        m[k] = _mm256_loadu_si256(m_arr[k].as_ptr() as *const __m256i);
                    }
                    rem = _mm256_loadu_si256(rem_arr.as_ptr() as *const __m256i);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn grind_salt_avx2(
        msg_cv: &[u32; 8],
        salt_base: &[u32; 4],
        target_sum: u32,
    ) -> ([u32; 4], [u32; 4]) {
        let zero = _mm256_setzero_si256();
        let lane_off: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut m0 = _mm256_add_epi32(
            _mm256_set1_epi32(salt_base[3] as i32),
            _mm256_loadu_si256(lane_off.as_ptr() as *const __m256i),
        );
        let step8 = _mm256_set1_epi32(8);
        let m1 = _mm256_set1_epi32(salt_base[0] as i32);
        let m2 = _mm256_set1_epi32(salt_base[1] as i32);
        let m3 = _mm256_set1_epi32(salt_base[2] as i32);
        let tag0 = _mm256_set1_epi32(MSG_BLOCK_TAG[0] as i32);
        let tag1 = _mm256_set1_epi32(MSG_BLOCK_TAG[1] as i32);
        let shuf16 = _mm256_set_epi8(
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
            13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2,
        );
        let shuf8 = _mm256_set_epi8(
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
            12, 15, 14, 13, 8, 11, 10, 9, 4, 7, 6, 5, 0, 3, 2, 1,
        );
        let mask_ff = _mm256_set1_epi32(0x00ff_00ff);
        let mask_ffff = _mm256_set1_epi32(0x0000_ffff);
        let target_vec = _mm256_set1_epi32(target_sum as i32);

        // Hoist round-0 G0..=G6 (depends only on msg_cv, tag, zeros, s0, s1 — invariant across all counters).
        let pre = {
            let m16_pre = [
                tag0, tag1, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m1, m2, m3,
                zero,
            ];
            let mut v = [
                _mm256_set1_epi32(msg_cv[0] as i32),
                _mm256_set1_epi32(msg_cv[1] as i32),
                _mm256_set1_epi32(msg_cv[2] as i32),
                _mm256_set1_epi32(msg_cv[3] as i32),
                _mm256_set1_epi32(msg_cv[4] as i32),
                _mm256_set1_epi32(msg_cv[5] as i32),
                _mm256_set1_epi32(msg_cv[6] as i32),
                _mm256_set1_epi32(msg_cv[7] as i32),
                _mm256_set1_epi32(BLAKE3_IV[0] as i32),
                _mm256_set1_epi32(BLAKE3_IV[1] as i32),
                _mm256_set1_epi32(BLAKE3_IV[2] as i32),
                _mm256_set1_epi32(BLAKE3_IV[3] as i32),
                zero,
                zero,
                _mm256_set1_epi32(WOTS_BLOCK_LEN as i32),
                _mm256_set1_epi32(FLAG_MSG_SALT as i32),
            ];
            macro_rules! g8 {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d) = ($a, $b, $c, $d);
                    v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m16_pre[$x]);
                    v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf16);
                    v[c] = _mm256_add_epi32(v[c], v[d]);
                    let t = _mm256_xor_si256(v[b], v[c]);
                    v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
                    v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m16_pre[$y]);
                    v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf8);
                    v[c] = _mm256_add_epi32(v[c], v[d]);
                    let t = _mm256_xor_si256(v[b], v[c]);
                    v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
                }};
            }
            blake3_round0_g0_to_g6!(g8);
            v
        };

        let mut base_c = 0u32;
        loop {
            // v2: block = "WOTSmsg2" || 0^40 || salt0 || salt1 || salt2 || (salt3 + ctr)
            let m16 = [
                tag0, tag1, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m1, m2, m3,
                m0,
            ];
            let mut v = pre;

            macro_rules! g8 {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d) = ($a, $b, $c, $d);
                    v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m16[$x]);
                    v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf16);
                    v[c] = _mm256_add_epi32(v[c], v[d]);
                    let t = _mm256_xor_si256(v[b], v[c]);
                    v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 12), _mm256_slli_epi32(t, 20));
                    v[a] = _mm256_add_epi32(_mm256_add_epi32(v[a], v[b]), m16[$y]);
                    v[d] = _mm256_shuffle_epi8(_mm256_xor_si256(v[d], v[a]), shuf8);
                    v[c] = _mm256_add_epi32(v[c], v[d]);
                    let t = _mm256_xor_si256(v[b], v[c]);
                    v[b] = _mm256_or_si256(_mm256_srli_epi32(t, 7), _mm256_slli_epi32(t, 25));
                }};
            }

            blake3_after_round0_g6!(g8);

            let o0 = _mm256_xor_si256(v[0], v[8]);
            let o1 = _mm256_xor_si256(v[1], v[9]);
            let o2 = _mm256_xor_si256(v[2], v[10]);
            let o3 = _mm256_xor_si256(v[3], v[11]);

            let even = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_and_si256(o0, mask_ff), _mm256_and_si256(o1, mask_ff)),
                _mm256_add_epi32(_mm256_and_si256(o2, mask_ff), _mm256_and_si256(o3, mask_ff)),
            );
            let odd = _mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(o0, 8), mask_ff),
                    _mm256_and_si256(_mm256_srli_epi32(o1, 8), mask_ff),
                ),
                _mm256_add_epi32(
                    _mm256_and_si256(_mm256_srli_epi32(o2, 8), mask_ff),
                    _mm256_and_si256(_mm256_srli_epi32(o3, 8), mask_ff),
                ),
            );
            let s16 = _mm256_add_epi32(even, odd);
            let total = _mm256_add_epi32(_mm256_and_si256(s16, mask_ffff), _mm256_srli_epi32(s16, 16));
            let eq = _mm256_cmpeq_epi32(total, target_vec);
            let hit = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
            if hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                let mut a0 = [0u32; 8];
                let mut a1 = [0u32; 8];
                let mut a2 = [0u32; 8];
                let mut a3 = [0u32; 8];
                _mm256_storeu_si256(a0.as_mut_ptr() as *mut __m256i, o0);
                _mm256_storeu_si256(a1.as_mut_ptr() as *mut __m256i, o1);
                _mm256_storeu_si256(a2.as_mut_ptr() as *mut __m256i, o2);
                _mm256_storeu_si256(a3.as_mut_ptr() as *mut __m256i, o3);
                let salt = [
                    salt_base[0],
                    salt_base[1],
                    salt_base[2],
                    salt_base[3].wrapping_add(base_c.wrapping_add(lane as u32)),
                ];
                return (salt, [a0[lane], a1[lane], a2[lane], a3[lane]]);
            }

            m0 = _mm256_add_epi32(m0, step8);
            base_c = base_c.wrapping_add(8);
        }
    }
}

// ===========================================================================
// 8-way AArch64 NEON In-Register WOTS+C Kernels (Apple Silicon / ARMv8)
// ===========================================================================
#[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
pub mod neon {
    use core::arch::aarch64::*;

    use super::{
        BLAKE3_IV, CHAIN_KEY_TAG, ChainJob, FLAG_CHAIN_STEP, FLAG_MSG_SALT, MSG_BLOCK_TAG,
        WOTS_BLOCK_LEN,
    };

    const ROT8_TABLE: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];

    /// Round-0 G0..=G4 of a 4-way NEON v2 chain step (depends only on per-lane keys `m[0..6]`).
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn chain_prefix4(m: &[uint32x4_t; 12], tbl: uint8x16_t) -> [uint32x4_t; 16] {
        let zero = vdupq_n_u32(0);
        let blk = [zero; 16];
        let mut v = [
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[5],
            vdupq_n_u32(CHAIN_KEY_TAG[0]),
            vdupq_n_u32(CHAIN_KEY_TAG[1]),
            vdupq_n_u32(BLAKE3_IV[0]),
            vdupq_n_u32(BLAKE3_IV[1]),
            vdupq_n_u32(BLAKE3_IV[2]),
            vdupq_n_u32(BLAKE3_IV[3]),
            zero,
            zero,
            vdupq_n_u32(WOTS_BLOCK_LEN),
            vdupq_n_u32(FLAG_CHAIN_STEP),
        ];

        macro_rules! g4 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), blk[$x]);
                v[d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32(
                    v[d], v[a],
                ))));
                v[c] = vaddq_u32(v[c], v[d]);
                let t = veorq_u32(v[b], v[c]);
                v[b] = vsriq_n_u32::<12>(vshlq_n_u32::<20>(t), t);
                v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), blk[$y]);
                v[d] = vreinterpretq_u32_u8(vqtbl1q_u8(
                    vreinterpretq_u8_u32(veorq_u32(v[d], v[a])),
                    tbl,
                ));
                v[c] = vaddq_u32(v[c], v[d]);
                let t = veorq_u32(v[b], v[c]);
                v[b] = vsriq_n_u32::<7>(vshlq_n_u32::<25>(t), t);
            }};
        }

        blake3_round0_head!(g4);
        v
    }

    /// Finish a 4-way NEON v2 chain step from a [`chain_prefix4`] state (round-0 G5.. and rounds 1..6).
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn chain_finish4(
        pre: &[uint32x4_t; 16],
        m: &[uint32x4_t; 12],
        tbl: uint8x16_t,
    ) -> [uint32x4_t; 4] {
        let zero = vdupq_n_u32(0);
        let m16 = [
            zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m[6], m[8], m[9], m[10],
            m[11], m[7],
        ];
        let mut v = *pre;

        macro_rules! g4 {
            ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                let (a, b, c, d) = ($a, $b, $c, $d);
                v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), m16[$x]);
                v[d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32(
                    v[d], v[a],
                ))));
                v[c] = vaddq_u32(v[c], v[d]);
                let t = veorq_u32(v[b], v[c]);
                v[b] = vsriq_n_u32::<12>(vshlq_n_u32::<20>(t), t);
                v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), m16[$y]);
                v[d] = vreinterpretq_u32_u8(vqtbl1q_u8(
                    vreinterpretq_u8_u32(veorq_u32(v[d], v[a])),
                    tbl,
                ));
                v[c] = vaddq_u32(v[c], v[d]);
                let t = veorq_u32(v[b], v[c]);
                v[b] = vsriq_n_u32::<7>(vshlq_n_u32::<25>(t), t);
            }};
        }

        blake3_after_round0_head!(g4);

        [
            veorq_u32(v[0], v[8]),
            veorq_u32(v[1], v[9]),
            veorq_u32(v[2], v[10]),
            veorq_u32(v[3], v[11]),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn walk_chains_16_neon(
        entity: &[u32; 4],
        slot_lo: u32,
        slot_hi: u32,
        start_steps: &[u32; 16],
        counts: &[u32; 16],
        vals: &mut [[u32; 4]; 16],
    ) {
        let tbl = vld1q_u8(ROT8_TABLE.as_ptr());
        let zero = vdupq_n_u32(0);
        let one = vdupq_n_u32(1);

        for chunk in 0..4 {
            let base = chunk * 4;
            let mut v0 = [0u32; 4];
            let mut v1 = [0u32; 4];
            let mut v2 = [0u32; 4];
            let mut v3 = [0u32; 4];
            let mut ch = [0u32; 4];
            let mut st = [0u32; 4];
            let mut rm = [0u32; 4];
            for i in 0..4 {
                let idx = base + i;
                v0[i] = vals[idx][0];
                v1[i] = vals[idx][1];
                v2[i] = vals[idx][2];
                v3[i] = vals[idx][3];
                ch[i] = idx as u32;
                st[i] = start_steps[idx];
                rm[i] = counts[idx];
            }
            let mut m = [
                vdupq_n_u32(entity[0]),
                vdupq_n_u32(entity[1]),
                vdupq_n_u32(entity[2]),
                vdupq_n_u32(entity[3]),
                vdupq_n_u32(slot_lo),
                vdupq_n_u32(slot_hi),
                vld1q_u32(ch.as_ptr()),
                vld1q_u32(st.as_ptr()),
                vld1q_u32(v0.as_ptr()),
                vld1q_u32(v1.as_ptr()),
                vld1q_u32(v2.as_ptr()),
                vld1q_u32(v3.as_ptr()),
            ];
            let mut rem = vld1q_u32(rm.as_ptr());
            let pre = chain_prefix4(&m, tbl);

            loop {
                let mask = vcgtq_u32(rem, zero);
                if vmaxvq_u32(mask) == 0 {
                    break;
                }
                let out = chain_finish4(&pre, &m, tbl);
                m[8] = vbslq_u32(mask, out[0], m[8]);
                m[9] = vbslq_u32(mask, out[1], m[9]);
                m[10] = vbslq_u32(mask, out[2], m[10]);
                m[11] = vbslq_u32(mask, out[3], m[11]);
                m[7] = vaddq_u32(m[7], one);
                rem = vsubq_u32(rem, vandq_u32(one, mask));
            }

            vst1q_u32(v0.as_mut_ptr(), m[8]);
            vst1q_u32(v1.as_mut_ptr(), m[9]);
            vst1q_u32(v2.as_mut_ptr(), m[10]);
            vst1q_u32(v3.as_mut_ptr(), m[11]);
            for i in 0..4 {
                vals[base + i] = [v0[i], v1[i], v2[i], v3[i]];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn walk_chains_pool_neon(jobs: &mut [ChainJob]) {
        let total = jobs.len();
        if total == 0 {
            return;
        }
        let tbl = vld1q_u8(ROT8_TABLE.as_ptr());
        let zero = vdupq_n_u32(0);
        let one = vdupq_n_u32(1);

        let mut lane_job = [usize::MAX; 4];
        let mut next_idx = 0usize;
        let mut m_arr = [[0u32; 4]; 12];
        let mut rem_arr = [0u32; 4];

        #[inline(always)]
        fn load_lane(
            lane: usize,
            idx: usize,
            j: &ChainJob,
            m_arr: &mut [[u32; 4]; 12],
            rem_arr: &mut [u32; 4],
            lane_job: &mut [usize; 4],
        ) {
            lane_job[lane] = idx;
            m_arr[0][lane] = j.entity[0];
            m_arr[1][lane] = j.entity[1];
            m_arr[2][lane] = j.entity[2];
            m_arr[3][lane] = j.entity[3];
            m_arr[4][lane] = j.slot_lo;
            m_arr[5][lane] = j.slot_hi;
            m_arr[6][lane] = j.chain;
            m_arr[7][lane] = j.start_step;
            m_arr[8][lane] = j.val[0];
            m_arr[9][lane] = j.val[1];
            m_arr[10][lane] = j.val[2];
            m_arr[11][lane] = j.val[3];
            rem_arr[lane] = j.steps;
        }

        for lane in 0..4 {
            while next_idx < total && jobs[next_idx].steps == 0 {
                next_idx += 1;
            }
            if next_idx < total {
                let j = jobs[next_idx];
                load_lane(lane, next_idx, &j, &mut m_arr, &mut rem_arr, &mut lane_job);
                next_idx += 1;
            }
        }

        let mut m = [
            vld1q_u32(m_arr[0].as_ptr()),
            vld1q_u32(m_arr[1].as_ptr()),
            vld1q_u32(m_arr[2].as_ptr()),
            vld1q_u32(m_arr[3].as_ptr()),
            vld1q_u32(m_arr[4].as_ptr()),
            vld1q_u32(m_arr[5].as_ptr()),
            vld1q_u32(m_arr[6].as_ptr()),
            vld1q_u32(m_arr[7].as_ptr()),
            vld1q_u32(m_arr[8].as_ptr()),
            vld1q_u32(m_arr[9].as_ptr()),
            vld1q_u32(m_arr[10].as_ptr()),
            vld1q_u32(m_arr[11].as_ptr()),
        ];
        let mut rem = vld1q_u32(rem_arr.as_ptr());

        loop {
            let active = vcgtq_u32(rem, zero);
            if vmaxvq_u32(active) == 0 {
                break;
            }
            vst1q_u32(rem_arr.as_mut_ptr(), rem);
            let mut min_steps = u32::MAX;
            for lane in 0..4 {
                if rem_arr[lane] > 0 && rem_arr[lane] < min_steps {
                    min_steps = rem_arr[lane];
                }
            }
            let pre = chain_prefix4(&m, tbl);
            for _ in 0..min_steps {
                let out = chain_finish4(&pre, &m, tbl);
                m[8] = vbslq_u32(active, out[0], m[8]);
                m[9] = vbslq_u32(active, out[1], m[9]);
                m[10] = vbslq_u32(active, out[2], m[10]);
                m[11] = vbslq_u32(active, out[3], m[11]);
                m[7] = vaddq_u32(m[7], one);
            }
            rem = vsubq_u32(rem, vandq_u32(vdupq_n_u32(min_steps), active));

            vst1q_u32(rem_arr.as_mut_ptr(), rem);
            let mut any_done = false;
            for lane in 0..4 {
                if lane_job[lane] != usize::MAX && rem_arr[lane] == 0 {
                    any_done = true;
                }
            }
            if any_done {
                for k in 0..12 {
                    vst1q_u32(m_arr[k].as_mut_ptr(), m[k]);
                }
                let mut refilled = false;
                for lane in 0..4 {
                    if lane_job[lane] != usize::MAX && rem_arr[lane] == 0 {
                        let job_idx = lane_job[lane];
                        jobs[job_idx].val = [
                            m_arr[8][lane],
                            m_arr[9][lane],
                            m_arr[10][lane],
                            m_arr[11][lane],
                        ];
                        lane_job[lane] = usize::MAX;
                        while next_idx < total && jobs[next_idx].steps == 0 {
                            next_idx += 1;
                        }
                        if next_idx < total {
                            let j = jobs[next_idx];
                            load_lane(lane, next_idx, &j, &mut m_arr, &mut rem_arr, &mut lane_job);
                            next_idx += 1;
                            refilled = true;
                        }
                    }
                }
                if refilled {
                    for k in 0..12 {
                        m[k] = vld1q_u32(m_arr[k].as_ptr());
                    }
                    rem = vld1q_u32(rem_arr.as_ptr());
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn grind_salt_neon(
        msg_cv: &[u32; 8],
        salt_base: &[u32; 4],
        target_sum: u32,
    ) -> ([u32; 4], [u32; 4]) {
        let tbl = vld1q_u8(ROT8_TABLE.as_ptr());
        let zero = vdupq_n_u32(0);
        let lane_off: [u32; 4] = [0, 1, 2, 3];
        let mut m0 = vaddq_u32(vdupq_n_u32(salt_base[3]), vld1q_u32(lane_off.as_ptr()));
        let step4 = vdupq_n_u32(4);
        let m1 = vdupq_n_u32(salt_base[0]);
        let m2 = vdupq_n_u32(salt_base[1]);
        let m3 = vdupq_n_u32(salt_base[2]);
        let tag0 = vdupq_n_u32(MSG_BLOCK_TAG[0]);
        let tag1 = vdupq_n_u32(MSG_BLOCK_TAG[1]);
        let mask_ff = vdupq_n_u32(0x00ff_00ff);
        let mask_ffff = vdupq_n_u32(0x0000_ffff);

        // Hoist round-0 G0..=G6 (depends only on msg_cv, tag, zeros, s0, s1 — invariant across all counters).
        let pre = {
            let m16_pre = [
                tag0, tag1, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m1, m2, m3,
                zero,
            ];
            let mut v = [
                vdupq_n_u32(msg_cv[0]),
                vdupq_n_u32(msg_cv[1]),
                vdupq_n_u32(msg_cv[2]),
                vdupq_n_u32(msg_cv[3]),
                vdupq_n_u32(msg_cv[4]),
                vdupq_n_u32(msg_cv[5]),
                vdupq_n_u32(msg_cv[6]),
                vdupq_n_u32(msg_cv[7]),
                vdupq_n_u32(BLAKE3_IV[0]),
                vdupq_n_u32(BLAKE3_IV[1]),
                vdupq_n_u32(BLAKE3_IV[2]),
                vdupq_n_u32(BLAKE3_IV[3]),
                zero,
                zero,
                vdupq_n_u32(WOTS_BLOCK_LEN),
                vdupq_n_u32(FLAG_MSG_SALT),
            ];
            macro_rules! g4 {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d) = ($a, $b, $c, $d);
                    v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), m16_pre[$x]);
                    v[d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32(
                        v[d], v[a],
                    ))));
                    v[c] = vaddq_u32(v[c], v[d]);
                    let t = veorq_u32(v[b], v[c]);
                    v[b] = vsriq_n_u32::<12>(vshlq_n_u32::<20>(t), t);
                    v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), m16_pre[$y]);
                    v[d] = vreinterpretq_u32_u8(vqtbl1q_u8(
                        vreinterpretq_u8_u32(veorq_u32(v[d], v[a])),
                        tbl,
                    ));
                    v[c] = vaddq_u32(v[c], v[d]);
                    let t = veorq_u32(v[b], v[c]);
                    v[b] = vsriq_n_u32::<7>(vshlq_n_u32::<25>(t), t);
                }};
            }
            blake3_round0_g0_to_g6!(g4);
            v
        };

        let mut base_c = 0u32;
        loop {
            // v2: block = "WOTSmsg2" || 0^40 || salt0 || salt1 || salt2 || (salt3 + ctr)
            let m16 = [
                tag0, tag1, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, m1, m2, m3,
                m0,
            ];
            let mut v = pre;
            macro_rules! g4 {
                ($a:expr, $b:expr, $c:expr, $d:expr, $x:expr, $y:expr) => {{
                    let (a, b, c, d) = ($a, $b, $c, $d);
                    v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), m16[$x]);
                    v[d] = vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(veorq_u32(
                        v[d], v[a],
                    ))));
                    v[c] = vaddq_u32(v[c], v[d]);
                    let t = veorq_u32(v[b], v[c]);
                    v[b] = vsriq_n_u32::<12>(vshlq_n_u32::<20>(t), t);
                    v[a] = vaddq_u32(vaddq_u32(v[a], v[b]), m16[$y]);
                    v[d] = vreinterpretq_u32_u8(vqtbl1q_u8(
                        vreinterpretq_u8_u32(veorq_u32(v[d], v[a])),
                        tbl,
                    ));
                    v[c] = vaddq_u32(v[c], v[d]);
                    let t = veorq_u32(v[b], v[c]);
                    v[b] = vsriq_n_u32::<7>(vshlq_n_u32::<25>(t), t);
                }};
            }
            blake3_after_round0_g6!(g4);
            let o0 = veorq_u32(v[0], v[8]);
            let o1 = veorq_u32(v[1], v[9]);
            let o2 = veorq_u32(v[2], v[10]);
            let o3 = veorq_u32(v[3], v[11]);

            let even = vaddq_u32(
                vaddq_u32(vandq_u32(o0, mask_ff), vandq_u32(o1, mask_ff)),
                vaddq_u32(vandq_u32(o2, mask_ff), vandq_u32(o3, mask_ff)),
            );
            let odd = vaddq_u32(
                vaddq_u32(
                    vandq_u32(vshrq_n_u32::<8>(o0), mask_ff),
                    vandq_u32(vshrq_n_u32::<8>(o1), mask_ff),
                ),
                vaddq_u32(
                    vandq_u32(vshrq_n_u32::<8>(o2), mask_ff),
                    vandq_u32(vshrq_n_u32::<8>(o3), mask_ff),
                ),
            );
            let s16 = vaddq_u32(even, odd);
            let total = vaddq_u32(vandq_u32(s16, mask_ffff), vshrq_n_u32::<16>(s16));
            let mut sums = [0u32; 4];
            vst1q_u32(sums.as_mut_ptr(), total);
            for lane in 0..4 {
                if sums[lane] == target_sum {
                    let mut a0 = [0u32; 4];
                    let mut a1 = [0u32; 4];
                    let mut a2 = [0u32; 4];
                    let mut a3 = [0u32; 4];
                    vst1q_u32(a0.as_mut_ptr(), o0);
                    vst1q_u32(a1.as_mut_ptr(), o1);
                    vst1q_u32(a2.as_mut_ptr(), o2);
                    vst1q_u32(a3.as_mut_ptr(), o3);
                    let salt = [
                        salt_base[0],
                        salt_base[1],
                        salt_base[2],
                        salt_base[3].wrapping_add(base_c.wrapping_add(lane as u32)),
                    ];
                    return (salt, [a0[lane], a1[lane], a2[lane], a3[lane]]);
                }
            }
            m0 = vaddq_u32(m0, step4);
            base_c = base_c.wrapping_add(4);
        }
    }
}
