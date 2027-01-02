//! 128-bit BLAKE3 WOTS+C (Winternitz One-Time Signatures with Fixed Digit Sum).
//!
//! Parameters match `commonwarexyz/monorepo#6022` Section 1 (NIST Level 1, 128-bit):
//! - `N = 16` bytes (truncated BLAKE3)
//! - `L = 16` hash chains (maps 1-to-1 onto 16 AVX-512F ZMM lanes!)
//! - `W = 256` (`MAX_STEP = 255` steps per chain)
//! - `TARGET_SUM = 2,585` (shifted above the `2,040` midpoint): fixed digit sum eliminates checksum
//!   chains; the shift moves work from verifier to signer (verify = `16 × 255 − 2,585 = 1,495` hashes,
//!   −27% vs midpoint) at unchanged 128-bit security (see `TARGET_SUM`)
//! - Signature size: **272 bytes** (`16 × 16 B` chain values + `16 B` salt)
//! - Public key size: **16 bytes** (`K = H_pk(entity, slot, e_0 || ... || e_15)`)

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::simd_blake3::{
    ChainJob, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, FLAG_ROOT, Hash16,
    Hash32, absorb_cv, byte_sum_words4, bytes16_to_words4, bytes32_to_words8, compress_cv_scalar,
    ChainTable, grind_salt, msg_salt_hash_scalar, walk_chains_16,
    walk_chains_16_record, walk_chains_pool, words4_to_bytes16,
};

pub const HASH_BYTES: usize = 16;
pub const CHAINS: usize = 16;
pub const MAX_STEP: u32 = 255;
/// Fixed digit sum. Above the `2,040` midpoint so verification walks `16 × 255 − 2,585 = 1,495`
/// hashes instead of `2,040`; signing grinds ~5.3× more salts (≈4,000 tries). Security is
/// unchanged: no-dominance holds for any fixed sum (`WotsC.wotsc_fixed_sum_no_dominance`), and an
/// exact digest match costs `(|layer S| / 2^128) · (1 / |layer S|) = 2^-128` per query for every `S`.
pub const TARGET_SUM: u32 = 2_585;
/// Hash-chain steps a verifier walks per standard signature (`16 × 255 − TARGET_SUM`).
pub const VERIFY_HASHES: u32 = CHAINS as u32 * MAX_STEP - TARGET_SUM;
pub const SIGNATURE_BYTES: usize = CHAINS * HASH_BYTES + HASH_BYTES; // 272 B


const DOMAIN_MSG: u64 = 0x574F_5453_4D53_4701;
const DOMAIN_PK: u64 = 0x574F_5453_504B_0002;
const DOMAIN_SEED: u64 = 0x574F_5453_5345_4544;
const DOMAIN_SALT: u64 = 0x574F_5453_5341_4C54;

/// Per-key domain label `(entity_id, slot_or_view)` mixed into every chain hash step
/// so precomputation cannot amortize across keys, accounts, epochs, or views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    pub entity_id: Hash16,
    pub slot: u64,
}

impl Domain {
    #[inline]
    pub const fn new(entity_id: Hash16, slot: u64) -> Self {
        Self { entity_id, slot }
    }

    #[inline(always)]
    pub(crate) fn words(&self) -> ([u32; 4], u32, u32) {
        (
            bytes16_to_words4(&self.entity_id),
            self.slot as u32,
            (self.slot >> 32) as u32,
        )
    }
}

/// 16-byte WOTS+C public key (`K = H_pk(entity, slot, e_0..e_15)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WotsPublicKey(pub Hash16);

/// 272-byte WOTS+C signature (`16 × 16 B` chain values + `16 B` salt).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WotsSignature {
    pub chains: [Hash16; CHAINS],
    pub salt: Hash16,
}

impl WotsSignature {
    pub fn to_bytes(&self) -> [u8; SIGNATURE_BYTES] {
        let mut out = [0u8; SIGNATURE_BYTES];
        for i in 0..CHAINS {
            out[i * 16..(i + 1) * 16].copy_from_slice(&self.chains[i]);
        }
        out[256..272].copy_from_slice(&self.salt);
        out
    }

    pub fn from_bytes(bytes: &[u8; SIGNATURE_BYTES]) -> Self {
        let mut chains = [[0u8; 16]; CHAINS];
        for i in 0..CHAINS {
            chains[i].copy_from_slice(&bytes[i * 16..(i + 1) * 16]);
        }
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&bytes[256..272]);
        Self { chains, salt }
    }
}

/// Deterministic WOTS+C keypair derived from `(master_seed, domain)`.
#[derive(Clone, Debug)]
pub struct WotsKeyPair {
    pub domain: Domain,
    pub pk: WotsPublicKey,
    seeds: [[u32; 4]; CHAINS],
    salt_seed: [u32; 4],
}

/// Pre-hash `(entity_id, slot, msg)` into a 32-byte BLAKE3 chaining value for salt grinding & verify.
#[inline]
pub fn prehash_message(domain: &Domain, msg: &[u8]) -> [u32; 8] {
    let mut header = [0u8; 24];
    header[..16].copy_from_slice(&domain.entity_id);
    header[16..24].copy_from_slice(&domain.slot.to_le_bytes());

    if msg.len() <= 40 {
        let mut buf = [0u8; 64];
        buf[..24].copy_from_slice(&header);
        buf[24..24 + msg.len()].copy_from_slice(msg);
        return absorb_cv(DOMAIN_MSG, &buf[..24 + msg.len()]);
    }

    // For longer messages, compress header + msg[..40] first, then stream msg[40..] branchlessly.
    #[inline(always)]
    fn block_to_words(buf: &[u8; 64]) -> [u32; 16] {
        let mut words = [0u32; 16];
        for i in 0..16 {
            words[i] = u32::from_le_bytes([
                buf[i * 4],
                buf[i * 4 + 1],
                buf[i * 4 + 2],
                buf[i * 4 + 3],
            ]);
        }
        words
    }

    let mut cv = crate::simd_blake3::BLAKE3_IV;
    let mut buf = [0u8; 64];
    buf[..24].copy_from_slice(&header);
    buf[24..64].copy_from_slice(&msg[..40]);
    cv = compress_cv_scalar(&cv, &block_to_words(&buf), DOMAIN_MSG, 64, FLAG_CHUNK_START);

    let rest = &msg[40..];
    let mut chunks = rest.chunks_exact(64);
    let rem = chunks.remainder();
    let num_chunks = chunks.len();
    let mut block_idx = 1u64;

    for (ci, chunk) in chunks.by_ref().enumerate() {
        let chunk_arr: &[u8; 64] = chunk.try_into().unwrap();
        let flags = if rem.is_empty() && ci + 1 == num_chunks {
            FLAG_CHUNK_END
        } else {
            0
        };
        cv = compress_cv_scalar(
            &cv,
            &block_to_words(chunk_arr),
            DOMAIN_MSG ^ block_idx,
            64,
            flags,
        );
        block_idx += 1;
    }

    if !rem.is_empty() {
        let mut tail = [0u8; 64];
        tail[..rem.len()].copy_from_slice(rem);
        cv = compress_cv_scalar(
            &cv,
            &block_to_words(&tail),
            DOMAIN_MSG ^ block_idx,
            rem.len() as u32,
            FLAG_CHUNK_END,
        );
    }
    cv
}

/// Compress the 16 chain endpoints (`16 × 16 B = 256 B`) with `(entity, slot)` into the 16 B public key `K`.
#[inline]
pub fn hash_chain_ends(domain: &Domain, ends: &[[u32; 4]; CHAINS]) -> WotsPublicKey {
    // 4 blocks of 64 bytes (4 endpoints per block) + domain mixed into block counters
    let mut cv = crate::simd_blake3::BLAKE3_IV;
    let (ent, slot_lo, slot_hi) = domain.words();
    let hdr = [
        ent[0], ent[1], ent[2], ent[3], slot_lo, slot_hi, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    cv = compress_cv_scalar(&cv, &hdr, DOMAIN_PK, 24, FLAG_CHUNK_START);

    for blk in 0..4 {
        let mut w = [0u32; 16];
        for j in 0..4 {
            let e = ends[blk * 4 + j];
            w[j * 4] = e[0];
            w[j * 4 + 1] = e[1];
            w[j * 4 + 2] = e[2];
            w[j * 4 + 3] = e[3];
        }
        let flags = if blk == 3 {
            FLAG_CHUNK_END | FLAG_ROOT
        } else {
            0
        };
        cv = compress_cv_scalar(&cv, &w, DOMAIN_PK ^ ((blk + 1) as u64), 64, flags);
    }
    WotsPublicKey(words4_to_bytes16(&[cv[0], cv[1], cv[2], cv[3]]))
}

/// Extract 16 byte digits `d_0..d_15` from the 4-word 16-byte message digest.
#[inline(always)]
pub fn digest_to_digits(digest: &[u32; 4]) -> [u32; CHAINS] {
    [
        digest[0] & 0xff,
        (digest[0] >> 8) & 0xff,
        (digest[0] >> 16) & 0xff,
        digest[0] >> 24,
        digest[1] & 0xff,
        (digest[1] >> 8) & 0xff,
        (digest[1] >> 16) & 0xff,
        digest[1] >> 24,
        digest[2] & 0xff,
        (digest[2] >> 8) & 0xff,
        (digest[2] >> 16) & 0xff,
        digest[2] >> 24,
        digest[3] & 0xff,
        (digest[3] >> 8) & 0xff,
        (digest[3] >> 16) & 0xff,
        digest[3] >> 24,
    ]
}

impl WotsKeyPair {
    /// Deterministically derive a WOTS+C keypair from `(master_seed, domain)` and compute its
    /// 16-byte public key via 16-way in-register SIMD BLAKE3 (all 16 chains × 255 steps in lockstep).
    /// Derive the 16 chain seeds and the salt seed for `(master_seed, domain)`.
    fn derive_secrets(master_seed: &Hash32, domain: &Domain) -> ([[u32; 4]; CHAINS], [u32; 4]) {
        let seed_cv = bytes32_to_words8(master_seed);
        let (ent, slot_lo, slot_hi) = domain.words();

        let mut seeds = [[0u32; 4]; CHAINS];
        for c in 0..CHAINS {
            let m = [
                ent[0], ent[1], ent[2], ent[3], slot_lo, slot_hi, c as u32, 0, 0, 0, 0, 0, 0, 0, 0,
                0,
            ];
            let out = compress_cv_scalar(
                &seed_cv,
                &m,
                DOMAIN_SEED,
                28,
                FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL,
            );
            seeds[c] = [out[0], out[1], out[2], out[3]];
        }

        let salt_m = [
            ent[0], ent[1], ent[2], ent[3], slot_lo, slot_hi, 0xffff_ffff, 0, 0, 0, 0, 0, 0, 0, 0,
            0,
        ];
        let salt_out = compress_cv_scalar(
            &seed_cv,
            &salt_m,
            DOMAIN_SALT,
            28,
            FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL,
        );
        let salt_seed = [salt_out[0], salt_out[1], salt_out[2], salt_out[3]];

        (seeds, salt_seed)
    }

    pub fn derive(master_seed: &Hash32, domain: Domain) -> Self {
        let (ent, slot_lo, slot_hi) = domain.words();
        let (seeds, salt_seed) = Self::derive_secrets(master_seed, &domain);
        let mut ends = seeds;
        let starts = [0u32; CHAINS];
        let counts = [MAX_STEP; CHAINS];
        walk_chains_16(&ent, slot_lo, slot_hi, &starts, &counts, &mut ends);
        let pk = hash_chain_ends(&domain, &ends);

        Self {
            domain,
            pk,
            seeds,
            salt_seed,
        }
    }

    /// Deterministically sign `msg` (idempotent on retries: same `(seed, domain, msg)` always
    /// produces the exact same 272-byte signature!).
    /// Deterministic message grind shared by [`WotsKeyPair::sign`] and
    /// [`WotsPrecomputed::sign`]: returns `(salt_words, digits)`.
    fn grind_message(&self, msg: &[u8]) -> ([u32; 4], [u32; CHAINS]) {
        let msg_cv = prehash_message(&self.domain, msg);
        // Derive deterministic base salt from `(salt_seed, msg_cv)` so retries emit identical bytes.
        let m_salt = [
            self.salt_seed[0],
            self.salt_seed[1],
            self.salt_seed[2],
            self.salt_seed[3],
            msg_cv[0],
            msg_cv[1],
            msg_cv[2],
            msg_cv[3],
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let s_out = compress_cv_scalar(
            &crate::simd_blake3::BLAKE3_IV,
            &m_salt,
            DOMAIN_SALT,
            32,
            FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL,
        );
        let salt_base = [s_out[0], s_out[1], s_out[2], s_out[3]];

        let (salt_words, digest_words) = grind_salt(&msg_cv, &salt_base, TARGET_SUM);
        (salt_words, digest_to_digits(&digest_words))
    }

    pub fn sign(&self, msg: &[u8]) -> WotsSignature {
        let (salt_words, digits) = self.grind_message(msg);

        let (ent, slot_lo, slot_hi) = self.domain.words();
        let mut vals = self.seeds;
        let starts = [0u32; CHAINS];
        walk_chains_16(&ent, slot_lo, slot_hi, &starts, &digits, &mut vals);

        let mut chains = [[0u8; 16]; CHAINS];
        for i in 0..CHAINS {
            chains[i] = words4_to_bytes16(&vals[i]);
        }

        WotsSignature {
            chains,
            salt: words4_to_bytes16(&salt_words),
        }
    }
}

impl WotsKeyPair {
    /// Build the 64 KiB [`WotsPrecomputed`] signing table for this key (one 4,080-hash walk).
    /// Signing from the table costs only the salt grind plus 16 lookups and is bit-identical
    /// to [`WotsKeyPair::sign`].
    pub fn precompute(&self) -> WotsPrecomputed {
        let (ent, slot_lo, slot_hi) = self.domain.words();
        let mut table = new_chain_table();
        walk_chains_16_record(&ent, slot_lo, slot_hi, &self.seeds, &mut table);
        let pre = WotsPrecomputed {
            kp: self.clone(),
            table,
        };
        debug_assert_eq!(pre.table_pk(), self.pk);
        pre
    }

    /// Derive a keypair and its signing table in a single chain walk (same cost as
    /// [`WotsKeyPair::derive`], which already walks every chain to its end).
    pub fn derive_precomputed(master_seed: &Hash32, domain: Domain) -> WotsPrecomputed {
        let (ent, slot_lo, slot_hi) = domain.words();
        let (seeds, salt_seed) = Self::derive_secrets(master_seed, &domain);
        let mut table = new_chain_table();
        walk_chains_16_record(&ent, slot_lo, slot_hi, &seeds, &mut table);
        let mut ends = [[0u32; 4]; CHAINS];
        for c in 0..CHAINS {
            for w in 0..4 {
                ends[c][w] = table[255][w][c];
            }
        }
        let pk = hash_chain_ends(&domain, &ends);
        WotsPrecomputed {
            kp: WotsKeyPair {
                domain,
                pk,
                seeds,
                salt_seed,
            },
            table,
        }
    }
}

/// Heap-allocate a zeroed [`ChainTable`] without a 64 KiB stack temporary.
fn new_chain_table() -> Box<ChainTable> {
    alloc::vec![[[0u32; 16]; 4]; 256]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!())
}

/// A WOTS+C key with every chain position precomputed (64 KiB).
///
/// Built off the critical path (e.g. for the next consensus view while the current one runs),
/// it turns signing into the salt grind plus 16 table lookups. The table holds secret chain
/// values and is zeroed on drop.
pub struct WotsPrecomputed {
    kp: WotsKeyPair,
    table: Box<ChainTable>,
}

impl WotsPrecomputed {
    #[inline]
    pub fn keypair(&self) -> &WotsKeyPair {
        &self.kp
    }

    #[inline]
    pub fn pk(&self) -> WotsPublicKey {
        self.kp.pk
    }

    /// Sign `msg` from the table. Bit-identical to `self.keypair().sign(msg)`, so a signer that
    /// switches between the two paths (e.g. across a restart) never emits two different
    /// signatures under one key for the same message.
    pub fn sign(&self, msg: &[u8]) -> WotsSignature {
        let (salt_words, digits) = self.kp.grind_message(msg);
        let mut chains = [[0u8; 16]; CHAINS];
        for c in 0..CHAINS {
            let row = &self.table[digits[c] as usize];
            chains[c] = words4_to_bytes16(&[row[0][c], row[1][c], row[2][c], row[3][c]]);
        }
        WotsSignature {
            chains,
            salt: words4_to_bytes16(&salt_words),
        }
    }

    /// Recompute the public key from the table's chain ends (self-check).
    pub fn table_pk(&self) -> WotsPublicKey {
        let mut ends = [[0u32; 4]; CHAINS];
        for c in 0..CHAINS {
            for w in 0..4 {
                ends[c][w] = self.table[255][w][c];
            }
        }
        hash_chain_ends(&self.kp.domain, &ends)
    }
}

impl Drop for WotsPrecomputed {
    fn drop(&mut self) {
        let words = self.table.as_flattened_mut().as_flattened_mut();
        for w in words.iter_mut() {
            // Volatile so the wipe of secret chain values is not elided as a dead store.
            unsafe { core::ptr::write_volatile(w, 0) };
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

/// Verify a single 272-byte WOTS+C signature (zero heap allocations, 16-way in-register SIMD).
pub fn verify_one(pk: &WotsPublicKey, domain: &Domain, msg: &[u8], sig: &WotsSignature) -> bool {
    let msg_cv = prehash_message(domain, msg);
    let salt_words = bytes16_to_words4(&sig.salt);
    let digest = msg_salt_hash_scalar(&msg_cv, &salt_words);
    if byte_sum_words4(&digest) != TARGET_SUM {
        return false;
    }

    let digits = digest_to_digits(&digest);
    let mut rem = [0u32; CHAINS];
    let mut vals = [[0u32; 4]; CHAINS];
    for i in 0..CHAINS {
        rem[i] = MAX_STEP - digits[i];
        vals[i] = bytes16_to_words4(&sig.chains[i]);
    }

    let (ent, slot_lo, slot_hi) = domain.words();
    walk_chains_16(&ent, slot_lo, slot_hi, &digits, &rem, &mut vals);

    hash_chain_ends(domain, &vals) == *pk
}

/// Recover the 16-byte WOTS+C public key implied by `(domain, msg, sig)` (returns `None` if
/// the fixed digit sum `!= TARGET_SUM`). Used when verifying against a Merkle tree root!
pub fn recover_pk(domain: &Domain, msg: &[u8], sig: &WotsSignature) -> Option<WotsPublicKey> {
    let msg_cv = prehash_message(domain, msg);
    let salt_words = bytes16_to_words4(&sig.salt);
    let digest = msg_salt_hash_scalar(&msg_cv, &salt_words);
    if byte_sum_words4(&digest) != TARGET_SUM {
        return None;
    }

    let digits = digest_to_digits(&digest);
    let mut rem = [0u32; CHAINS];
    let mut vals = [[0u32; 4]; CHAINS];
    for i in 0..CHAINS {
        rem[i] = MAX_STEP - digits[i];
        vals[i] = bytes16_to_words4(&sig.chains[i]);
    }

    let (ent, slot_lo, slot_hi) = domain.words();
    walk_chains_16(&ent, slot_lo, slot_hi, &digits, &rem, &mut vals);

    Some(hash_chain_ends(domain, &vals))
}

/// Maximum number of signatures verified on a stack-allocated `ChainJob` buffer
/// (`4 * 16 = 64` jobs ≈ 3.3 KiB, safe even on constrained WASM stacks).
const BATCH_STACK_SIGS: usize = 4;

const ZERO_JOB: ChainJob = ChainJob {
    entity: [0; 4],
    slot_lo: 0,
    slot_hi: 0,
    chain: 0,
    start_step: 0,
    steps: 0,
    val: [0; 4],
};

#[inline]
fn fill_chain_jobs(domain: &Domain, msg: &[u8], sig: &WotsSignature, dst: &mut [ChainJob]) -> bool {
    let msg_cv = prehash_message(domain, msg);
    let salt_words = bytes16_to_words4(&sig.salt);
    let digest = msg_salt_hash_scalar(&msg_cv, &salt_words);
    if byte_sum_words4(&digest) != TARGET_SUM {
        return false;
    }
    let digits = digest_to_digits(&digest);
    let (ent, slot_lo, slot_hi) = domain.words();
    for c in 0..CHAINS {
        dst[c] = ChainJob {
            entity: ent,
            slot_lo,
            slot_hi,
            chain: c as u32,
            start_step: digits[c],
            steps: MAX_STEP - digits[c],
            val: bytes16_to_words4(&sig.chains[c]),
        };
    }
    true
}

#[inline]
fn ends_from_jobs(jobs: &[ChainJob]) -> [[u32; 4]; CHAINS] {
    let mut ends = [[0u32; 4]; CHAINS];
    for c in 0..CHAINS {
        ends[c] = jobs[c].val;
    }
    ends
}

/// Batch-verify `N` independent WOTS+C signatures using dynamic lane-refilling 16-way AVX-512F /
/// 8-way AVX2 / 4-way NEON (`100%` SIMD lane utilization across all `16 * N` chains!).
///
/// Returns `true` iff EVERY signature in `items` is valid.
pub fn verify_batch(items: &[(&WotsPublicKey, Domain, &[u8], &WotsSignature)]) -> bool {
    if items.is_empty() {
        return true;
    }
    if items.len() == 1 {
        let (pk, domain, msg, sig) = items[0];
        return verify_one(pk, &domain, msg, sig);
    }

    let total_jobs = items.len() * CHAINS;
    if items.len() <= BATCH_STACK_SIGS {
        let mut jobs = [ZERO_JOB; BATCH_STACK_SIGS * CHAINS];
        for (idx, &(_pk, domain, msg, sig)) in items.iter().enumerate() {
            if !fill_chain_jobs(&domain, msg, sig, &mut jobs[idx * CHAINS..(idx + 1) * CHAINS]) {
                return false;
            }
        }
        walk_chains_pool(&mut jobs[..total_jobs]);
        for (idx, &(pk, domain, _msg, _sig)) in items.iter().enumerate() {
            let ends = ends_from_jobs(&jobs[idx * CHAINS..(idx + 1) * CHAINS]);
            if hash_chain_ends(&domain, &ends) != *pk {
                return false;
            }
        }
        return true;
    }

    let mut jobs = alloc::vec![ZERO_JOB; total_jobs];
    for (idx, &(_pk, domain, msg, sig)) in items.iter().enumerate() {
        if !fill_chain_jobs(&domain, msg, sig, &mut jobs[idx * CHAINS..(idx + 1) * CHAINS]) {
            return false;
        }
    }

    walk_chains_pool(&mut jobs);

    for (idx, &(pk, domain, _msg, _sig)) in items.iter().enumerate() {
        let ends = ends_from_jobs(&jobs[idx * CHAINS..(idx + 1) * CHAINS]);
        if hash_chain_ends(&domain, &ends) != *pk {
            return false;
        }
    }
    true
}

/// Batch-recover public keys for `N` signatures (for consensus Merkle certificate batch verification).
/// Returns `None` if any signature fails the fixed-sum check `sum(d) == TARGET_SUM`.
pub fn recover_pks_batch(items: &[(Domain, &[u8], &WotsSignature)]) -> Option<Vec<WotsPublicKey>> {
    if items.is_empty() {
        return Some(Vec::new());
    }

    let total_jobs = items.len() * CHAINS;
    let mut out = Vec::with_capacity(items.len());
    if items.len() <= BATCH_STACK_SIGS {
        let mut jobs = [ZERO_JOB; BATCH_STACK_SIGS * CHAINS];
        for (idx, &(domain, msg, sig)) in items.iter().enumerate() {
            if !fill_chain_jobs(&domain, msg, sig, &mut jobs[idx * CHAINS..(idx + 1) * CHAINS]) {
                return None;
            }
        }
        walk_chains_pool(&mut jobs[..total_jobs]);
        for (idx, &(domain, _msg, _sig)) in items.iter().enumerate() {
            let ends = ends_from_jobs(&jobs[idx * CHAINS..(idx + 1) * CHAINS]);
            out.push(hash_chain_ends(&domain, &ends));
        }
        return Some(out);
    }

    let mut jobs = alloc::vec![ZERO_JOB; total_jobs];
    for (idx, &(domain, msg, sig)) in items.iter().enumerate() {
        if !fill_chain_jobs(&domain, msg, sig, &mut jobs[idx * CHAINS..(idx + 1) * CHAINS]) {
            return None;
        }
    }

    walk_chains_pool(&mut jobs);

    for (idx, &(domain, _msg, _sig)) in items.iter().enumerate() {
        let ends = ends_from_jobs(&jobs[idx * CHAINS..(idx + 1) * CHAINS]);
        out.push(hash_chain_ends(&domain, &ends));
    }
    Some(out)
}
