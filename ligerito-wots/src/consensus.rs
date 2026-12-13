//! 2-Level Per-View Merkle + WOTS+C + Preimage-Reveal Consensus Votes
//! (`commonwarexyz/monorepo#6022` Section 3).
//!
//! Each lower subtree covers `VIEWS_PER_SUBTREE = 32` views (`64` leaves, depth `6`, `96 B` lower path):
//! - Even leaf `2 * local_view`: `leaf_A = K_notarize` (16 B WOTS+C pubkey)
//! - Odd leaf `2 * local_view + 1`: `leaf_B = H_keyed(H(N), H(F), K_fin, validator_id; counter = view)` (16 B commitment)
//!
//! Above the lower subtrees, [`EpochTree`] aggregates `2^upper_depth` subtree roots into a single
//! 16-byte `epoch_root` using global `(level, pos)` domain separation, so verifying a lower path
//! (`levels 0..6`) followed by an upper path (`levels 6..6+upper_depth`) is cryptographically
//! identical to a unified Merkle inclusion proof of depth `6 + upper_depth`.
//!
//! **Stateless verification.** Each validator registers one [`EpochRegistration`] (its 16 B epoch
//! root, base view and depth) on-chain during epoch `e - 1`. Every vote and fault carries the
//! *full* authentication path from its leaf to that registered root
//! (`SUBTREE_DEPTH + upper_depth` siblings), so verification needs no cached subtree roots, no
//! upper-path gossip and no extra round trips: a vote verifies on arrival against chain state.
//!
//! Wire sizes for path depth `D = 6 + upper_depth` (`D = 23` for a 2^22-view, ~1 week epoch):
//! - `NotarizeVote`: 272 B WOTS+C + 16·D B path (**640 B** at D = 23)
//! - `NullifyVote`: 48 B `(N, H(F), K_fin)` + 16·D B path (**416 B**)
//! - `FinalizeFastVote` (validator-to-validator): 48 B `(F, H(N), K_fin)` + 16·D B (**416 B**)
//! - `FinalizeFullVote` (self-contained): 304 B `(F, H(N), WOTS+C(K_fin))` + 16·D B (**672 B**)
//! - `NullifyFinalizeFault`: 48 B `(N, F, K_fin)` + 16·D B (**416 B**)
//!
//! Archived votes need not carry the shared upper siblings: [`crate::archive::PathArchive`] stores
//! them once per validator per 32-view window.
//!
//! Not implemented here (see `commonwarexyz/monorepo#6022` follow-ups): multi-root registration
//! (shorter paths for a larger registration) and the hypertree / SLH-DSA fallback tiers.

#[cfg(feature = "std")]
use alloc::vec;
use alloc::vec::Vec;

use crate::simd_blake3::{
    BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, FLAG_KEYED_HASH,
    FLAG_PARENT, FLAG_ROOT, Hash16, Hash32, bytes16_to_words4, bytes32_to_words8,
    compress_cv_scalar, words4_to_bytes16,
};
use crate::wots::{
    Domain, SIGNATURE_BYTES, WotsKeyPair, WotsPrecomputed, WotsPublicKey, WotsSignature,
    recover_pk, recover_pks_batch,
};

pub const SUBTREE_DEPTH: usize = 6; // 64 leaves = 32 views × 2 leaves/view
pub const VIEWS_PER_SUBTREE: usize = 1 << (SUBTREE_DEPTH - 1); // 32
pub const LEAVES_PER_SUBTREE: usize = 1 << SUBTREE_DEPTH; // 64
pub const LOWER_PATH_BYTES: usize = SUBTREE_DEPTH * 16; // 96 B

/// Vote body sizes, excluding the `16 × path_len` authentication path.
pub const NOTARIZE_BODY_BYTES: usize = SIGNATURE_BYTES; // 272 B
pub const NULLIFY_BODY_BYTES: usize = 48;
pub const FINALIZE_FAST_BODY_BYTES: usize = 48;
pub const FINALIZE_FULL_BODY_BYTES: usize = 32 + SIGNATURE_BYTES; // 304 B
pub const FAULT_BODY_BYTES: usize = 48;

const DOMAIN_NODE: u64 = 0x4D54_4E4F_4445_0001;
const DOMAIN_SECRET_N: u64 = 0x5345_4352_4554_4E03;
const DOMAIN_SECRET_F: u64 = 0x5345_4352_4554_4604;
const DOMAIN_HASH16: u64 = 0x4841_5348_3136_0005;

const fn key_words_from_ascii(s: &[u8; 32]) -> [u32; 8] {
    [
        u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
        u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
        u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
        u32::from_le_bytes([s[16], s[17], s[18], s[19]]),
        u32::from_le_bytes([s[20], s[21], s[22], s[23]]),
        u32::from_le_bytes([s[24], s[25], s[26], s[27]]),
        u32::from_le_bytes([s[28], s[29], s[30], s[31]]),
    ]
}

/// Fixed 32-byte BLAKE3 keyed-hash domain key for `leaf_B`, allowing all 64 input bytes
/// `(H(N) || H(F) || K_fin || validator_id)` plus `view: u64` in the BLAKE3 counter with
/// zero field XOR mixing.
const KEY_LEAF_B: [u32; 8] = key_words_from_ascii(b"ligerito-wots-v1-simplex-leaf-b!");

/// Domain-separated 16-byte hash of a single 16-byte secret (`H(N)` or `H(F)`).
#[inline]
pub fn hash_secret16(validator_id: &Hash16, view: u64, tag: u32, secret: &Hash16) -> Hash16 {
    let e = bytes16_to_words4(validator_id);
    let s = bytes16_to_words4(secret);
    let m = [
        e[0],
        e[1],
        e[2],
        e[3],
        view as u32,
        (view >> 32) as u32,
        tag,
        0,
        s[0],
        s[1],
        s[2],
        s[3],
        0,
        0,
        0,
        0,
    ];
    let out = compress_cv_scalar(
        &BLAKE3_IV,
        &m,
        DOMAIN_HASH16,
        48,
        FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT,
    );
    words4_to_bytes16(&[out[0], out[1], out[2], out[3]])
}

/// Collision-free domain-separated `leaf_B = H_keyed(H(N) || H(F) || K_fin || validator_id; view)`.
#[inline]
pub fn hash_leaf_b(
    validator_id: &Hash16,
    view: u64,
    h_n: &Hash16,
    h_f: &Hash16,
    k_fin: &WotsPublicKey,
) -> Hash16 {
    let hn = bytes16_to_words4(h_n);
    let hf = bytes16_to_words4(h_f);
    let kf = bytes16_to_words4(&k_fin.0);
    let e = bytes16_to_words4(validator_id);
    let m = [
        hn[0], hn[1], hn[2], hn[3], hf[0], hf[1], hf[2], hf[3], kf[0], kf[1], kf[2], kf[3], e[0],
        e[1], e[2], e[3],
    ];
    let out = compress_cv_scalar(
        &KEY_LEAF_B,
        &m,
        view,
        64,
        FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_KEYED_HASH,
    );
    words4_to_bytes16(&[out[0], out[1], out[2], out[3]])
}

/// Domain-separated 16-byte Merkle parent hash (`H_parent(left, right, validator_id, level, global_pos)`).
#[inline]
pub fn hash_parent16(
    validator_id: &Hash16,
    level: u32,
    global_pos: u64,
    left: &Hash16,
    right: &Hash16,
) -> Hash16 {
    let l = bytes16_to_words4(left);
    let r = bytes16_to_words4(right);
    let e = bytes16_to_words4(validator_id);
    let m = [
        l[0],
        l[1],
        l[2],
        l[3],
        r[0],
        r[1],
        r[2],
        r[3],
        e[0],
        e[1],
        e[2],
        e[3],
        level,
        global_pos as u32,
        (global_pos >> 32) as u32,
        0,
    ];
    let out = compress_cv_scalar(&BLAKE3_IV, &m, DOMAIN_NODE, 60, FLAG_PARENT | FLAG_ROOT);
    words4_to_bytes16(&[out[0], out[1], out[2], out[3]])
}

#[inline]
fn derive_view_secret(seed: &Hash32, validator_id: &Hash16, view: u64, domain_tag: u64) -> Hash16 {
    let cv = bytes32_to_words8(seed);
    let e = bytes16_to_words4(validator_id);
    let m = [
        e[0],
        e[1],
        e[2],
        e[3],
        view as u32,
        (view >> 32) as u32,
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
    ];
    let out = compress_cv_scalar(
        &cv,
        &m,
        domain_tag,
        24,
        FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_ROOT | FLAG_DERIVE_KEY_MATERIAL,
    );
    words4_to_bytes16(&[out[0], out[1], out[2], out[3]])
}

/// Slot encoding separating `leaf_A` (`notarize`) from `K_fin` (`finalize`) at the same `view`.
#[inline(always)]
pub const fn notarize_slot(view: u64) -> u64 {
    view << 1
}

#[inline(always)]
pub const fn finalize_slot(view: u64) -> u64 {
    (view << 1) | 1
}

#[inline]
fn write_path(out: &mut Vec<u8>, path: &[Hash16]) {
    for h in path {
        out.extend_from_slice(h);
    }
}

/// Parse exactly `path_len` 16-byte siblings; `None` on any length mismatch.
#[inline]
fn read_path(src: &[u8], path_len: usize) -> Option<Vec<Hash16>> {
    if src.len() != path_len * 16 {
        return None;
    }
    Some(src.chunks_exact(16).map(|c| c.try_into().unwrap()).collect())
}

#[inline]
fn read16(src: &[u8], off: usize) -> Hash16 {
    src[off..off + 16].try_into().unwrap()
}

/// A 32-view (64-leaf, depth-6) validator subtree for one aligned 32-view window.
#[derive(Clone, Debug)]
pub struct ValidatorSubtree {
    pub validator_id: Hash16,
    pub base_view: u64,
    pub root: Hash16,
    layers: [[Hash16; LEAVES_PER_SUBTREE]; SUBTREE_DEPTH + 1],
    /// `K_fin` per view, cached at build time so `sign_nullify` needs no WOTS+C keygen.
    fin_pks: [WotsPublicKey; VIEWS_PER_SUBTREE],
}

/// Precomputed signing tables for one view's two WOTS+C keys (`K_notarize`, `K_fin`), 128 KiB.
///
/// Build it for view `v + 1` while view `v` runs ([`EpochSigner::precompute_view`]); the
/// critical-path `notarize` / `finalize` then cost only the salt grind plus 16 lookups.
/// Signatures are bit-identical to the on-demand path.
pub struct ViewSigningKeys {
    pub view: u64,
    notarize: WotsPrecomputed,
    finalize: WotsPrecomputed,
}

/// Full 2-level per-view validator epoch tree (`2^upper_depth` subtrees × 32 views each).
///
/// For a week-long epoch (`2^22` views = `4,194,304` views), `upper_depth = 17` (`131,072` subtrees);
/// every vote then carries a 23-sibling (368 B) path to [`EpochTree::root`].
#[derive(Clone, Debug)]
pub struct EpochTree {
    pub validator_id: Hash16,
    pub epoch_base_view: u64,
    pub upper_depth: usize,
    pub root: Hash16,
    upper_layers: Vec<Vec<Hash16>>,
}

/// Largest accepted `upper_depth` (2^32 subtrees = 2^37 views); registrations are chain data,
/// so this bounds the shift in [`EpochRegistration::total_views`].
pub const MAX_UPPER_DEPTH: u8 = 32;

/// What the chain stores per validator for one epoch (registered during epoch `e - 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpochRegistration {
    pub validator_id: Hash16,
    /// First view of the epoch (aligned to `VIEWS_PER_SUBTREE << upper_depth`).
    pub base_view: u64,
    /// Upper-tree depth: the epoch covers `32 << upper_depth` views.
    pub upper_depth: u8,
    /// 16-byte root over all `2 × 32 << upper_depth` leaves.
    pub root: Hash16,
}

impl EpochRegistration {
    /// Siblings carried by every vote: `SUBTREE_DEPTH + upper_depth`.
    #[inline]
    pub const fn path_len(&self) -> usize {
        SUBTREE_DEPTH + self.upper_depth as usize
    }

    /// Views covered (`32 << upper_depth`); 0 for an out-of-range `upper_depth`.
    #[inline]
    pub const fn total_views(&self) -> u64 {
        if self.upper_depth > MAX_UPPER_DEPTH {
            return 0;
        }
        (VIEWS_PER_SUBTREE as u64) << self.upper_depth
    }

    /// `view` lies in this epoch (always false for a malformed registration).
    #[inline]
    pub fn contains(&self, view: u64) -> bool {
        view.checked_sub(self.base_view).is_some_and(|d| d < self.total_views())
    }
}

/// Fold a full authentication path from global leaf index `2·view + slot_bit` to the root, using
/// the same global `(level, pos)` domain separation as subtree and epoch tree construction.
#[inline]
pub fn fold_path(validator_id: &Hash16, global_leaf: u64, leaf: Hash16, path: &[Hash16]) -> Hash16 {
    let mut cur = leaf;
    let mut idx = global_leaf;
    for (level, sib) in path.iter().enumerate() {
        let parent_pos = idx >> 1;
        cur = if idx & 1 == 0 {
            hash_parent16(validator_id, level as u32, parent_pos, &cur, sib)
        } else {
            hash_parent16(validator_id, level as u32, parent_pos, sib, &cur)
        };
        idx >>= 1;
    }
    cur
}

/// Stateless leaf check against a registered epoch root (`slot_bit`: 0 = `leaf_A`, 1 = `leaf_B`).
#[inline]
pub fn verify_path(
    reg: &EpochRegistration,
    view: u64,
    slot_bit: u64,
    leaf: Hash16,
    path: &[Hash16],
) -> bool {
    if !reg.contains(view)
        || path.len() != reg.path_len()
        || reg.base_view % reg.total_views() != 0
    {
        return false;
    }
    fold_path(&reg.validator_id, (view << 1) | slot_bit, leaf, path) == reg.root
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotarizeVote {
    pub sig: WotsSignature,
    pub path: Vec<Hash16>,
}

impl NotarizeVote {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NOTARIZE_BODY_BYTES + 16 * self.path.len());
        out.extend_from_slice(&self.sig.to_bytes());
        write_path(&mut out, &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8], path_len: usize) -> Option<Self> {
        if bytes.len() < NOTARIZE_BODY_BYTES {
            return None;
        }
        let sig_bytes: &[u8; SIGNATURE_BYTES] = bytes[..SIGNATURE_BYTES].try_into().ok()?;
        Some(Self {
            sig: WotsSignature::from_bytes(sig_bytes),
            path: read_path(&bytes[NOTARIZE_BODY_BYTES..], path_len)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NullifyVote {
    pub secret_n: Hash16,
    pub h_f: Hash16,
    pub k_fin: WotsPublicKey,
    pub path: Vec<Hash16>,
}

impl NullifyVote {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(NULLIFY_BODY_BYTES + 16 * self.path.len());
        out.extend_from_slice(&self.secret_n);
        out.extend_from_slice(&self.h_f);
        out.extend_from_slice(&self.k_fin.0);
        write_path(&mut out, &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8], path_len: usize) -> Option<Self> {
        if bytes.len() < NULLIFY_BODY_BYTES {
            return None;
        }
        Some(Self {
            secret_n: read16(bytes, 0),
            h_f: read16(bytes, 16),
            k_fin: WotsPublicKey(read16(bytes, 32)),
            path: read_path(&bytes[NULLIFY_BODY_BYTES..], path_len)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalizeFastVote {
    pub secret_f: Hash16,
    pub h_n: Hash16,
    pub k_fin: WotsPublicKey,
    pub path: Vec<Hash16>,
}

impl FinalizeFastVote {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FINALIZE_FAST_BODY_BYTES + 16 * self.path.len());
        out.extend_from_slice(&self.secret_f);
        out.extend_from_slice(&self.h_n);
        out.extend_from_slice(&self.k_fin.0);
        write_path(&mut out, &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8], path_len: usize) -> Option<Self> {
        if bytes.len() < FINALIZE_FAST_BODY_BYTES {
            return None;
        }
        Some(Self {
            secret_f: read16(bytes, 0),
            h_n: read16(bytes, 16),
            k_fin: WotsPublicKey(read16(bytes, 32)),
            path: read_path(&bytes[FINALIZE_FAST_BODY_BYTES..], path_len)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalizeFullVote {
    pub secret_f: Hash16,
    pub h_n: Hash16,
    pub sig_fin: WotsSignature,
    pub path: Vec<Hash16>,
}

impl FinalizeFullVote {
    /// Strip the WOTS+C signature for validator-to-validator fast finalization.
    pub fn to_fast(&self, k_fin: WotsPublicKey) -> FinalizeFastVote {
        FinalizeFastVote {
            secret_f: self.secret_f,
            h_n: self.h_n,
            k_fin,
            path: self.path.clone(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FINALIZE_FULL_BODY_BYTES + 16 * self.path.len());
        out.extend_from_slice(&self.secret_f);
        out.extend_from_slice(&self.h_n);
        out.extend_from_slice(&self.sig_fin.to_bytes());
        write_path(&mut out, &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8], path_len: usize) -> Option<Self> {
        if bytes.len() < FINALIZE_FULL_BODY_BYTES {
            return None;
        }
        let sig_bytes: &[u8; SIGNATURE_BYTES] = bytes[32..32 + SIGNATURE_BYTES].try_into().ok()?;
        Some(Self {
            secret_f: read16(bytes, 0),
            h_n: read16(bytes, 16),
            sig_fin: WotsSignature::from_bytes(sig_bytes),
            path: read_path(&bytes[FINALIZE_FULL_BODY_BYTES..], path_len)?,
        })
    }
}

/// `NullifyFinalize` equivocation proof (proves validator revealed BOTH `N` and `F` for `view`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NullifyFinalizeFault {
    pub secret_n: Hash16,
    pub secret_f: Hash16,
    pub k_fin: WotsPublicKey,
    pub path: Vec<Hash16>,
}

impl NullifyFinalizeFault {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FAULT_BODY_BYTES + 16 * self.path.len());
        out.extend_from_slice(&self.secret_n);
        out.extend_from_slice(&self.secret_f);
        out.extend_from_slice(&self.k_fin.0);
        write_path(&mut out, &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8], path_len: usize) -> Option<Self> {
        if bytes.len() < FAULT_BODY_BYTES {
            return None;
        }
        Some(Self {
            secret_n: read16(bytes, 0),
            secret_f: read16(bytes, 16),
            k_fin: WotsPublicKey(read16(bytes, 32)),
            path: read_path(&bytes[FAULT_BODY_BYTES..], path_len)?,
        })
    }
}

impl ValidatorSubtree {
    /// Build a 32-view (`64`-leaf) validator subtree from `(seed, validator_id, base_view)`.
    ///
    /// `base_view` must be aligned to [`VIEWS_PER_SUBTREE`] (`32`).
    pub fn build(seed: Hash32, validator_id: Hash16, base_view: u64) -> Self {
        assert!(
            base_view % (VIEWS_PER_SUBTREE as u64) == 0,
            "base_view must be aligned to VIEWS_PER_SUBTREE (32)"
        );
        let subtree_idx = base_view / (VIEWS_PER_SUBTREE as u64);
        let mut layers = [[[0u8; 16]; LEAVES_PER_SUBTREE]; SUBTREE_DEPTH + 1];
        let mut fin_pks = [WotsPublicKey([0u8; 16]); VIEWS_PER_SUBTREE];

        for local in 0..VIEWS_PER_SUBTREE {
            let view = base_view + local as u64;
            let kp_not = WotsKeyPair::derive(&seed, Domain::new(validator_id, notarize_slot(view)));
            let kp_fin = WotsKeyPair::derive(&seed, Domain::new(validator_id, finalize_slot(view)));
            let n = derive_view_secret(&seed, &validator_id, view, DOMAIN_SECRET_N);
            let f = derive_view_secret(&seed, &validator_id, view, DOMAIN_SECRET_F);
            let h_n = hash_secret16(&validator_id, view, 0, &n);
            let h_f = hash_secret16(&validator_id, view, 1, &f);

            layers[0][2 * local] = kp_not.pk.0;
            layers[0][2 * local + 1] = hash_leaf_b(&validator_id, view, &h_n, &h_f, &kp_fin.pk);
            fin_pks[local] = kp_fin.pk;
        }

        for level in 0..SUBTREE_DEPTH {
            let count = LEAVES_PER_SUBTREE >> (level + 1);
            let base_pos = subtree_idx << (SUBTREE_DEPTH - 1 - level);
            for pos in 0..count {
                layers[level + 1][pos] = hash_parent16(
                    &validator_id,
                    level as u32,
                    base_pos | (pos as u64),
                    &layers[level][2 * pos],
                    &layers[level][2 * pos + 1],
                );
            }
        }

        let root = layers[SUBTREE_DEPTH][0];
        Self {
            validator_id,
            base_view,
            root,
            layers,
            fin_pks,
        }
    }

    /// Compute only the 16-byte subtree root (without storing internal layers; used for fast epoch builds).
    #[inline]
    pub fn compute_root(seed: Hash32, validator_id: Hash16, base_view: u64) -> Hash16 {
        Self::build(seed, validator_id, base_view).root
    }

    #[inline]
    pub fn subtree_idx(&self) -> u64 {
        self.base_view / (VIEWS_PER_SUBTREE as u64)
    }

    pub(crate) fn lower_path(&self, leaf_idx: usize) -> [Hash16; SUBTREE_DEPTH] {
        let mut path = [[0u8; 16]; SUBTREE_DEPTH];
        let mut idx = leaf_idx;
        for level in 0..SUBTREE_DEPTH {
            path[level] = self.layers[level][idx ^ 1];
            idx >>= 1;
        }
        path
    }
}

impl EpochTree {
    /// Construct the upper Merkle tree over `subtree_roots` (`len == 1 << upper_depth`).
    ///
    /// `epoch_base_view` must be aligned to `VIEWS_PER_SUBTREE << upper_depth`.
    pub fn from_subtree_roots(
        validator_id: Hash16,
        epoch_base_view: u64,
        subtree_roots: Vec<Hash16>,
    ) -> Self {
        let n = subtree_roots.len();
        assert!(n.is_power_of_two(), "subtree_roots len must be a power of 2");
        let upper_depth = n.trailing_zeros() as usize;
        let epoch_span = (VIEWS_PER_SUBTREE as u64) << upper_depth;
        assert!(
            epoch_base_view % epoch_span == 0,
            "epoch_base_view must be aligned to VIEWS_PER_SUBTREE << upper_depth"
        );
        let base_subtree_idx = epoch_base_view / (VIEWS_PER_SUBTREE as u64);

        let mut upper_layers = Vec::with_capacity(upper_depth + 1);
        upper_layers.push(subtree_roots);

        for u_level in 0..upper_depth {
            let prev = &upper_layers[u_level];
            let count = prev.len() >> 1;
            let global_level = (SUBTREE_DEPTH + u_level) as u32;
            let base_pos = base_subtree_idx >> (u_level + 1);
            let mut next = Vec::with_capacity(count);
            for pos in 0..count {
                next.push(hash_parent16(
                    &validator_id,
                    global_level,
                    base_pos | (pos as u64),
                    &prev[2 * pos],
                    &prev[2 * pos + 1],
                ));
            }
            upper_layers.push(next);
        }

        let root = upper_layers[upper_depth][0];
        Self {
            validator_id,
            epoch_base_view,
            upper_depth,
            root,
            upper_layers,
        }
    }

    /// Sequentially build an `EpochTree` covering `VIEWS_PER_SUBTREE << upper_depth` views (`no_std` safe).
    pub fn build_sequential(
        seed: Hash32,
        validator_id: Hash16,
        epoch_base_view: u64,
        upper_depth: usize,
    ) -> Self {
        let num_subtrees = 1usize << upper_depth;
        let mut roots = Vec::with_capacity(num_subtrees);
        for k in 0..num_subtrees {
            let base_view = epoch_base_view + (k as u64) * (VIEWS_PER_SUBTREE as u64);
            roots.push(ValidatorSubtree::compute_root(seed, validator_id, base_view));
        }
        Self::from_subtree_roots(validator_id, epoch_base_view, roots)
    }

    /// Build an `EpochTree` in parallel across `num_threads` OS threads using `std::thread::scope`
    /// (zero external threadpool dependencies!).
    #[cfg(feature = "std")]
    pub fn build_parallel(
        seed: Hash32,
        validator_id: Hash16,
        epoch_base_view: u64,
        upper_depth: usize,
        num_threads: usize,
    ) -> Self {
        let num_subtrees = 1usize << upper_depth;
        let threads = num_threads.max(1).min(num_subtrees);
        if threads == 1 {
            return Self::build_sequential(seed, validator_id, epoch_base_view, upper_depth);
        }

        let mut roots = vec![[0u8; 16]; num_subtrees];
        let chunk_size = num_subtrees.div_ceil(threads);
        std::thread::scope(|s| {
            for (t_idx, chunk) in roots.chunks_mut(chunk_size).enumerate() {
                let start_k = t_idx * chunk_size;
                s.spawn(move || {
                    for (offset, dst) in chunk.iter_mut().enumerate() {
                        let k = start_k + offset;
                        let base_view =
                            epoch_base_view + (k as u64) * (VIEWS_PER_SUBTREE as u64);
                        *dst = ValidatorSubtree::compute_root(seed, validator_id, base_view);
                    }
                });
            }
        });

        Self::from_subtree_roots(validator_id, epoch_base_view, roots)
    }

    /// Total views covered by this epoch tree (`32 << upper_depth`).
    #[inline]
    pub const fn total_views(&self) -> u64 {
        (VIEWS_PER_SUBTREE as u64) << self.upper_depth
    }

    /// Cached 16-byte root of local subtree `local_subtree_idx` (`0..(1 << upper_depth)`).
    #[inline]
    pub fn subtree_root(&self, local_subtree_idx: usize) -> Hash16 {
        self.upper_layers[0][local_subtree_idx]
    }

    /// Upper authentication path (`upper_depth × 16 B`) from `local_subtree_idx` to `self.root`.
    pub fn upper_path(&self, local_subtree_idx: usize) -> Vec<Hash16> {
        let mut path = Vec::with_capacity(self.upper_depth);
        let mut idx = local_subtree_idx;
        for u_level in 0..self.upper_depth {
            path.push(self.upper_layers[u_level][idx ^ 1]);
            idx >>= 1;
        }
        path
    }

    /// Derive the active 32-view [`ValidatorSubtree`] containing `view` on demand.
    pub fn derive_subtree_for_view(&self, seed: Hash32, view: u64) -> ValidatorSubtree {
        assert!(view >= self.epoch_base_view && view < self.epoch_base_view + self.total_views());
        let local_sub = ((view - self.epoch_base_view) / (VIEWS_PER_SUBTREE as u64)) as usize;
        let base_view = self.epoch_base_view + (local_sub as u64) * (VIEWS_PER_SUBTREE as u64);
        ValidatorSubtree::build(seed, self.validator_id, base_view)
    }
}

impl EpochTree {
    /// The on-chain registration a verifier needs for this epoch.
    pub fn registration(&self) -> EpochRegistration {
        EpochRegistration {
            validator_id: self.validator_id,
            base_view: self.epoch_base_view,
            upper_depth: self.upper_depth as u8,
            root: self.root,
        }
    }
}

/// Signs stateless votes for one validator and epoch: lower path from the (cached) 32-view
/// subtree plus the upper path from the [`EpochTree`], i.e. a full path to the registered root.
///
/// It keeps two 32-view subtrees: the current window and the next one. `precompute_view` builds
/// the window of the view it prepares, so a lookahead across a 32-view boundary moves the ~2 ms
/// subtree build off the critical path along with the WOTS+C tables.
pub struct EpochSigner {
    seed: Hash32,
    tree: EpochTree,
    /// Two-slot cache; `subtrees[mru]` was used last.
    subtrees: [Option<ValidatorSubtree>; 2],
    mru: usize,
}

impl EpochSigner {
    pub fn new(seed: Hash32, tree: EpochTree) -> Self {
        Self { seed, tree, subtrees: [None, None], mru: 0 }
    }

    #[inline]
    pub fn registration(&self) -> EpochRegistration {
        self.tree.registration()
    }

    #[inline]
    pub fn tree(&self) -> &EpochTree {
        &self.tree
    }

    /// Subtree holding `view`: served from the two-slot cache, otherwise built into the
    /// least-recently-used slot.
    fn subtree(&mut self, view: u64) -> &ValidatorSubtree {
        let reg = self.tree.registration();
        assert!(reg.contains(view), "view outside this epoch");
        let base = view - view % VIEWS_PER_SUBTREE as u64;
        let hit = (0..2).find(|&i| self.subtrees[i].as_ref().is_some_and(|s| s.base_view == base));
        let slot = match hit {
            Some(i) => i,
            None => {
                let lru = 1 - self.mru;
                self.subtrees[lru] =
                    Some(ValidatorSubtree::build(self.seed, self.tree.validator_id, base));
                lru
            }
        };
        self.mru = slot;
        self.subtrees[slot].as_ref().unwrap()
    }

    /// Full path (`SUBTREE_DEPTH + upper_depth` siblings) for leaf `slot_bit` of `view`.
    fn full_path(&mut self, view: u64, slot_bit: usize) -> Vec<Hash16> {
        let local_sub = ((view - self.tree.epoch_base_view) / VIEWS_PER_SUBTREE as u64) as usize;
        let local = (view % VIEWS_PER_SUBTREE as u64) as usize;
        let lower = self.subtree(view).lower_path(2 * local + slot_bit);
        let mut path = Vec::with_capacity(SUBTREE_DEPTH + self.tree.upper_depth);
        path.extend_from_slice(&lower);
        path.extend(self.tree.upper_path(local_sub));
        path
    }

    fn view_secrets(&self, view: u64) -> (Hash16, Hash16) {
        let vid = self.tree.validator_id;
        (
            derive_view_secret(&self.seed, &vid, view, DOMAIN_SECRET_N),
            derive_view_secret(&self.seed, &vid, view, DOMAIN_SECRET_F),
        )
    }

    /// Sign `notarize(view, block_digest)` (on-demand keygen).
    pub fn sign_notarize(&mut self, view: u64, block_digest: &[u8]) -> NotarizeVote {
        let path = self.full_path(view, 0);
        let kp = WotsKeyPair::derive(&self.seed, Domain::new(self.tree.validator_id, notarize_slot(view)));
        NotarizeVote { sig: kp.sign(block_digest), path }
    }

    /// Emit `nullify(view)` by revealing preimage `N` (zero WOTS+C work: `K_fin` is cached).
    pub fn sign_nullify(&mut self, view: u64) -> NullifyVote {
        let path = self.full_path(view, 1);
        let local = (view % VIEWS_PER_SUBTREE as u64) as usize;
        let k_fin = self.subtree(view).fin_pks[local];
        let (n, f) = self.view_secrets(view);
        NullifyVote {
            secret_n: n,
            h_f: hash_secret16(&self.tree.validator_id, view, 1, &f),
            k_fin,
            path,
        }
    }

    /// Emit `finalize(view, block_digest)` (self-contained; strips to fast form via `to_fast`).
    pub fn sign_finalize(&mut self, view: u64, block_digest: &[u8]) -> FinalizeFullVote {
        let path = self.full_path(view, 1);
        let kp_fin = WotsKeyPair::derive(&self.seed, Domain::new(self.tree.validator_id, finalize_slot(view)));
        let (n, f) = self.view_secrets(view);
        FinalizeFullVote {
            secret_f: f,
            h_n: hash_secret16(&self.tree.validator_id, view, 0, &n),
            sig_fin: kp_fin.sign(block_digest),
            path,
        }
    }

    /// Build both of `view`'s signing tables (2 × 4,080 hashes, 128 KiB); run one view ahead.
    pub fn precompute_view(&mut self, view: u64) -> ViewSigningKeys {
        let vid = self.tree.validator_id;
        let notarize = WotsKeyPair::derive_precomputed(&self.seed, Domain::new(vid, notarize_slot(view)));
        let finalize = WotsKeyPair::derive_precomputed(&self.seed, Domain::new(vid, finalize_slot(view)));
        // Build (or touch) the view's subtree now, off the critical path. Done unconditionally:
        // when `view` starts a new 32-view window this is the ~2 ms subtree build.
        let local = (view % VIEWS_PER_SUBTREE as u64) as usize;
        let fin_pk = self.subtree(view).fin_pks[local];
        debug_assert_eq!(finalize.pk(), fin_pk);
        ViewSigningKeys { view, notarize, finalize }
    }

    /// `sign_notarize` from precomputed tables (bit-identical output).
    pub fn sign_notarize_precomputed(&mut self, keys: &ViewSigningKeys, block_digest: &[u8]) -> NotarizeVote {
        NotarizeVote { sig: keys.notarize.sign(block_digest), path: self.full_path(keys.view, 0) }
    }

    /// `sign_finalize` from precomputed tables (bit-identical output).
    pub fn sign_finalize_precomputed(&mut self, keys: &ViewSigningKeys, block_digest: &[u8]) -> FinalizeFullVote {
        let view = keys.view;
        let (n, f) = self.view_secrets(view);
        FinalizeFullVote {
            secret_f: f,
            h_n: hash_secret16(&self.tree.validator_id, view, 0, &n),
            sig_fin: keys.finalize.sign(block_digest),
            path: self.full_path(view, 1),
        }
    }
}

/// Verify a `NotarizeVote` statelessly against the validator's registered epoch root.
pub fn verify_notarize(reg: &EpochRegistration, view: u64, block_digest: &[u8], vote: &NotarizeVote) -> bool {
    if !reg.contains(view) {
        return false;
    }
    let domain = Domain::new(reg.validator_id, notarize_slot(view));
    let Some(pk) = recover_pk(&domain, block_digest, &vote.sig) else {
        return false;
    };
    verify_path(reg, view, 0, pk.0, &vote.path)
}

/// Batch-verify a notarization quorum (e.g. 67 Simplex / 667 Polkadot validators) with the
/// dynamic lane-refilling SIMD pool.
pub fn verify_notarize_batch(view: u64, block_digest: &[u8], votes: &[(&EpochRegistration, &NotarizeVote)]) -> bool {
    if votes.iter().any(|(reg, _)| !reg.contains(view)) {
        return false;
    }
    let items: Vec<_> = votes
        .iter()
        .map(|(reg, vote)| (Domain::new(reg.validator_id, notarize_slot(view)), block_digest, &vote.sig))
        .collect();
    let Some(pks) = recover_pks_batch(&items) else {
        return false;
    };
    votes
        .iter()
        .zip(pks.iter())
        .all(|((reg, vote), pk)| verify_path(reg, view, 0, pk.0, &vote.path))
}

/// Verify a `NullifyVote` (preimage reveal, zero WOTS+C work).
pub fn verify_nullify(reg: &EpochRegistration, view: u64, vote: &NullifyVote) -> bool {
    let h_n = hash_secret16(&reg.validator_id, view, 0, &vote.secret_n);
    let leaf_b = hash_leaf_b(&reg.validator_id, view, &h_n, &vote.h_f, &vote.k_fin);
    verify_path(reg, view, 1, leaf_b, &vote.path)
}

/// Verify a `FinalizeFastVote` (validator already holds the notarization for `view`).
pub fn verify_finalize_fast(reg: &EpochRegistration, view: u64, vote: &FinalizeFastVote) -> bool {
    let h_f = hash_secret16(&reg.validator_id, view, 1, &vote.secret_f);
    let leaf_b = hash_leaf_b(&reg.validator_id, view, &vote.h_n, &h_f, &vote.k_fin);
    verify_path(reg, view, 1, leaf_b, &vote.path)
}

/// Verify a self-contained `FinalizeFullVote` (binds `block_digest`).
pub fn verify_finalize_full(
    reg: &EpochRegistration,
    view: u64,
    block_digest: &[u8],
    vote: &FinalizeFullVote,
) -> bool {
    if !reg.contains(view) {
        return false;
    }
    let domain = Domain::new(reg.validator_id, finalize_slot(view));
    let Some(k_fin) = recover_pk(&domain, block_digest, &vote.sig_fin) else {
        return false;
    };
    let h_f = hash_secret16(&reg.validator_id, view, 1, &vote.secret_f);
    let leaf_b = hash_leaf_b(&reg.validator_id, view, &vote.h_n, &h_f, &k_fin);
    verify_path(reg, view, 1, leaf_b, &vote.path)
}

/// Batch-verify a self-contained finalization certificate with the SIMD pool.
pub fn verify_finalize_full_batch(
    view: u64,
    block_digest: &[u8],
    votes: &[(&EpochRegistration, &FinalizeFullVote)],
) -> bool {
    if votes.iter().any(|(reg, _)| !reg.contains(view)) {
        return false;
    }
    let items: Vec<_> = votes
        .iter()
        .map(|(reg, vote)| (Domain::new(reg.validator_id, finalize_slot(view)), block_digest, &vote.sig_fin))
        .collect();
    let Some(k_fins) = recover_pks_batch(&items) else {
        return false;
    };
    votes.iter().zip(k_fins.iter()).all(|((reg, vote), k_fin)| {
        let h_f = hash_secret16(&reg.validator_id, view, 1, &vote.secret_f);
        let leaf_b = hash_leaf_b(&reg.validator_id, view, &vote.h_n, &h_f, k_fin);
        verify_path(reg, view, 1, leaf_b, &vote.path)
    })
}

/// Verify a `NullifyFinalize` equivocation fault (validator revealed BOTH `N` and `F`).
pub fn verify_nullify_finalize_fault(reg: &EpochRegistration, view: u64, fault: &NullifyFinalizeFault) -> bool {
    let h_n = hash_secret16(&reg.validator_id, view, 0, &fault.secret_n);
    let h_f = hash_secret16(&reg.validator_id, view, 1, &fault.secret_f);
    let leaf_b = hash_leaf_b(&reg.validator_id, view, &h_n, &h_f, &fault.k_fin);
    verify_path(reg, view, 1, leaf_b, &fault.path)
}
