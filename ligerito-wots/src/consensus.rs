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
//! Exact wire vote sizes (before cached upper path):
//! - `NotarizeVote`: 272 B WOTS+C + 96 B path = **368 B**
//! - `NullifyVote`: 48 B `(N, H(F), K_fin)` + 96 B path = **144 B**
//! - `FinalizeFastVote` (validator-to-validator): 48 B `(F, H(N), K_fin)` + 96 B path = **144 B**
//! - `FinalizeFullVote` (self-contained): 304 B `(F, H(N), WOTS+C(K_fin))` + 96 B path = **400 B**
//! - `NullifyFinalizeFault`: 48 B `(N, F, K_fin)` + 96 B path = **144 B**

#[cfg(feature = "std")]
use alloc::vec;
use alloc::vec::Vec;

use crate::simd_blake3::{
    BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, FLAG_KEYED_HASH,
    FLAG_PARENT, FLAG_ROOT, Hash16, Hash32, bytes16_to_words4, bytes32_to_words8,
    compress_cv_scalar, words4_to_bytes16,
};
use crate::wots::{
    Domain, SIGNATURE_BYTES, WotsKeyPair, WotsPublicKey, WotsSignature, recover_pk,
    recover_pks_batch,
};

pub const SUBTREE_DEPTH: usize = 6; // 64 leaves = 32 views × 2 leaves/view
pub const VIEWS_PER_SUBTREE: usize = 1 << (SUBTREE_DEPTH - 1); // 32
pub const LEAVES_PER_SUBTREE: usize = 1 << SUBTREE_DEPTH; // 64
pub const LOWER_PATH_BYTES: usize = SUBTREE_DEPTH * 16; // 96 B

pub const NOTARIZE_VOTE_BYTES: usize = SIGNATURE_BYTES + LOWER_PATH_BYTES; // 368 B
pub const NULLIFY_VOTE_BYTES: usize = 48 + LOWER_PATH_BYTES; // 144 B
pub const FINALIZE_FAST_BYTES: usize = 48 + LOWER_PATH_BYTES; // 144 B
pub const FINALIZE_FULL_BYTES: usize = 32 + SIGNATURE_BYTES + LOWER_PATH_BYTES; // 400 B
pub const FAULT_BYTES: usize = 48 + LOWER_PATH_BYTES; // 144 B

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

/// Fold a 6-level lower authentication path (`96 B`) from `leaf` up to its `subtree_root`.
#[inline]
pub fn fold_lower_path(
    validator_id: &Hash16,
    base_view: u64,
    leaf_idx: usize,
    leaf: Hash16,
    path: &[Hash16; SUBTREE_DEPTH],
) -> Hash16 {
    let mut cur = leaf;
    let mut global_idx = (base_view << 1) | (leaf_idx as u64);
    for level in 0..SUBTREE_DEPTH {
        let parent_pos = global_idx >> 1;
        cur = if global_idx & 1 == 0 {
            hash_parent16(validator_id, level as u32, parent_pos, &cur, &path[level])
        } else {
            hash_parent16(validator_id, level as u32, parent_pos, &path[level], &cur)
        };
        global_idx >>= 1;
    }
    cur
}

/// Verify a 6-level lower Merkle authentication path (`96 B`) up to a 16-byte `subtree_root`.
#[inline]
pub fn verify_lower_path(
    validator_id: &Hash16,
    base_view: u64,
    leaf_idx: usize,
    leaf: Hash16,
    path: &[Hash16; SUBTREE_DEPTH],
    subtree_root: &Hash16,
) -> bool {
    if base_view % (VIEWS_PER_SUBTREE as u64) != 0 || leaf_idx >= LEAVES_PER_SUBTREE {
        return false;
    }
    fold_lower_path(validator_id, base_view, leaf_idx, leaf, path) == *subtree_root
}

/// Verify an upper-tree authentication path from a cached `subtree_root` (at `subtree_idx = base_view / 32`)
/// up to the validator's on-chain `epoch_root`.
#[inline]
pub fn verify_upper_path(
    validator_id: &Hash16,
    subtree_idx: u64,
    subtree_root: &Hash16,
    upper_path: &[Hash16],
    epoch_root: &Hash16,
) -> bool {
    let mut cur = *subtree_root;
    let mut idx = subtree_idx;
    for (u_level, sib) in upper_path.iter().enumerate() {
        let global_level = (SUBTREE_DEPTH + u_level) as u32;
        let parent_pos = idx >> 1;
        cur = if idx & 1 == 0 {
            hash_parent16(validator_id, global_level, parent_pos, &cur, sib)
        } else {
            hash_parent16(validator_id, global_level, parent_pos, sib, &cur)
        };
        idx >>= 1;
    }
    cur == *epoch_root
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
fn write_path(dst: &mut [u8], path: &[Hash16; SUBTREE_DEPTH]) {
    for i in 0..SUBTREE_DEPTH {
        dst[i * 16..(i + 1) * 16].copy_from_slice(&path[i]);
    }
}

#[inline]
fn read_path(src: &[u8]) -> [Hash16; SUBTREE_DEPTH] {
    let mut path = [[0u8; 16]; SUBTREE_DEPTH];
    for i in 0..SUBTREE_DEPTH {
        path[i].copy_from_slice(&src[i * 16..(i + 1) * 16]);
    }
    path
}

/// A 32-view (64-leaf, depth-6) validator subtree for one aligned 32-view window.
#[derive(Clone, Debug)]
pub struct ValidatorSubtree {
    pub validator_id: Hash16,
    pub base_view: u64,
    pub root: Hash16,
    layers: [[Hash16; LEAVES_PER_SUBTREE]; SUBTREE_DEPTH + 1],
    seed: Hash32,
}

/// Full 2-level per-view validator epoch tree (`2^upper_depth` subtrees × 32 views each).
///
/// For a week-long epoch (`2^22` views = `4,194,304` views), `upper_depth = 17` (`131,072` subtrees,
/// `272 B` upper path cached once per 32-view window).
#[derive(Clone, Debug)]
pub struct EpochTree {
    pub validator_id: Hash16,
    pub epoch_base_view: u64,
    pub upper_depth: usize,
    pub root: Hash16,
    upper_layers: Vec<Vec<Hash16>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotarizeVote {
    pub sig: WotsSignature,
    pub path: [Hash16; SUBTREE_DEPTH],
}

impl NotarizeVote {
    pub fn to_bytes(&self) -> [u8; NOTARIZE_VOTE_BYTES] {
        let mut out = [0u8; NOTARIZE_VOTE_BYTES];
        out[..SIGNATURE_BYTES].copy_from_slice(&self.sig.to_bytes());
        write_path(&mut out[SIGNATURE_BYTES..], &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8; NOTARIZE_VOTE_BYTES]) -> Self {
        let sig_bytes: &[u8; SIGNATURE_BYTES] = bytes[..SIGNATURE_BYTES].try_into().unwrap();
        Self {
            sig: WotsSignature::from_bytes(sig_bytes),
            path: read_path(&bytes[SIGNATURE_BYTES..]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NullifyVote {
    pub secret_n: Hash16,
    pub h_f: Hash16,
    pub k_fin: WotsPublicKey,
    pub path: [Hash16; SUBTREE_DEPTH],
}

impl NullifyVote {
    pub fn to_bytes(&self) -> [u8; NULLIFY_VOTE_BYTES] {
        let mut out = [0u8; NULLIFY_VOTE_BYTES];
        out[0..16].copy_from_slice(&self.secret_n);
        out[16..32].copy_from_slice(&self.h_f);
        out[32..48].copy_from_slice(&self.k_fin.0);
        write_path(&mut out[48..], &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8; NULLIFY_VOTE_BYTES]) -> Self {
        let mut secret_n = [0u8; 16];
        let mut h_f = [0u8; 16];
        let mut k_fin = [0u8; 16];
        secret_n.copy_from_slice(&bytes[0..16]);
        h_f.copy_from_slice(&bytes[16..32]);
        k_fin.copy_from_slice(&bytes[32..48]);
        Self {
            secret_n,
            h_f,
            k_fin: WotsPublicKey(k_fin),
            path: read_path(&bytes[48..]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalizeFastVote {
    pub secret_f: Hash16,
    pub h_n: Hash16,
    pub k_fin: WotsPublicKey,
    pub path: [Hash16; SUBTREE_DEPTH],
}

impl FinalizeFastVote {
    pub fn to_bytes(&self) -> [u8; FINALIZE_FAST_BYTES] {
        let mut out = [0u8; FINALIZE_FAST_BYTES];
        out[0..16].copy_from_slice(&self.secret_f);
        out[16..32].copy_from_slice(&self.h_n);
        out[32..48].copy_from_slice(&self.k_fin.0);
        write_path(&mut out[48..], &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8; FINALIZE_FAST_BYTES]) -> Self {
        let mut secret_f = [0u8; 16];
        let mut h_n = [0u8; 16];
        let mut k_fin = [0u8; 16];
        secret_f.copy_from_slice(&bytes[0..16]);
        h_n.copy_from_slice(&bytes[16..32]);
        k_fin.copy_from_slice(&bytes[32..48]);
        Self {
            secret_f,
            h_n,
            k_fin: WotsPublicKey(k_fin),
            path: read_path(&bytes[48..]),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalizeFullVote {
    pub secret_f: Hash16,
    pub h_n: Hash16,
    pub sig_fin: WotsSignature,
    pub path: [Hash16; SUBTREE_DEPTH],
}

impl FinalizeFullVote {
    /// Strip the WOTS+C signature for validator-to-validator fast finalization (`144 B`).
    pub fn to_fast(&self, k_fin: WotsPublicKey) -> FinalizeFastVote {
        FinalizeFastVote {
            secret_f: self.secret_f,
            h_n: self.h_n,
            k_fin,
            path: self.path,
        }
    }

    pub fn to_bytes(&self) -> [u8; FINALIZE_FULL_BYTES] {
        let mut out = [0u8; FINALIZE_FULL_BYTES];
        out[0..16].copy_from_slice(&self.secret_f);
        out[16..32].copy_from_slice(&self.h_n);
        out[32..32 + SIGNATURE_BYTES].copy_from_slice(&self.sig_fin.to_bytes());
        write_path(&mut out[32 + SIGNATURE_BYTES..], &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8; FINALIZE_FULL_BYTES]) -> Self {
        let mut secret_f = [0u8; 16];
        let mut h_n = [0u8; 16];
        secret_f.copy_from_slice(&bytes[0..16]);
        h_n.copy_from_slice(&bytes[16..32]);
        let sig_bytes: &[u8; SIGNATURE_BYTES] =
            bytes[32..32 + SIGNATURE_BYTES].try_into().unwrap();
        Self {
            secret_f,
            h_n,
            sig_fin: WotsSignature::from_bytes(sig_bytes),
            path: read_path(&bytes[32 + SIGNATURE_BYTES..]),
        }
    }
}

/// `NullifyFinalize` equivocation proof (proves validator revealed BOTH `N` and `F` for `view`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NullifyFinalizeFault {
    pub secret_n: Hash16,
    pub secret_f: Hash16,
    pub k_fin: WotsPublicKey,
    pub path: [Hash16; SUBTREE_DEPTH],
}

impl NullifyFinalizeFault {
    pub fn to_bytes(&self) -> [u8; FAULT_BYTES] {
        let mut out = [0u8; FAULT_BYTES];
        out[0..16].copy_from_slice(&self.secret_n);
        out[16..32].copy_from_slice(&self.secret_f);
        out[32..48].copy_from_slice(&self.k_fin.0);
        write_path(&mut out[48..], &self.path);
        out
    }

    pub fn from_bytes(bytes: &[u8; FAULT_BYTES]) -> Self {
        let mut secret_n = [0u8; 16];
        let mut secret_f = [0u8; 16];
        let mut k_fin = [0u8; 16];
        secret_n.copy_from_slice(&bytes[0..16]);
        secret_f.copy_from_slice(&bytes[16..32]);
        k_fin.copy_from_slice(&bytes[32..48]);
        Self {
            secret_n,
            secret_f,
            k_fin: WotsPublicKey(k_fin),
            path: read_path(&bytes[48..]),
        }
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
            seed,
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

    fn lower_path(&self, leaf_idx: usize) -> [Hash16; SUBTREE_DEPTH] {
        let mut path = [[0u8; 16]; SUBTREE_DEPTH];
        let mut idx = leaf_idx;
        for level in 0..SUBTREE_DEPTH {
            path[level] = self.layers[level][idx ^ 1];
            idx >>= 1;
        }
        path
    }

    /// Sign `notarize(view, block_digest)` (368 B).
    pub fn sign_notarize(&self, view: u64, block_digest: &[u8]) -> NotarizeVote {
        let local = (view - self.base_view) as usize;
        assert!(local < VIEWS_PER_SUBTREE);
        let kp = WotsKeyPair::derive(&self.seed, Domain::new(self.validator_id, notarize_slot(view)));
        NotarizeVote {
            sig: kp.sign(block_digest),
            path: self.lower_path(2 * local),
        }
    }

    /// Emit `nullify(view)` by revealing preimage `N` (144 B, zero WOTS+C signing!).
    pub fn sign_nullify(&self, view: u64) -> NullifyVote {
        let local = (view - self.base_view) as usize;
        assert!(local < VIEWS_PER_SUBTREE);
        let kp_fin =
            WotsKeyPair::derive(&self.seed, Domain::new(self.validator_id, finalize_slot(view)));
        let n = derive_view_secret(&self.seed, &self.validator_id, view, DOMAIN_SECRET_N);
        let f = derive_view_secret(&self.seed, &self.validator_id, view, DOMAIN_SECRET_F);
        NullifyVote {
            secret_n: n,
            h_f: hash_secret16(&self.validator_id, view, 1, &f),
            k_fin: kp_fin.pk,
            path: self.lower_path(2 * local + 1),
        }
    }

    /// Emit `finalize(view, block_digest)` (400 B full, also strips to 144 B fast-path).
    pub fn sign_finalize(&self, view: u64, block_digest: &[u8]) -> FinalizeFullVote {
        let local = (view - self.base_view) as usize;
        assert!(local < VIEWS_PER_SUBTREE);
        let kp_fin =
            WotsKeyPair::derive(&self.seed, Domain::new(self.validator_id, finalize_slot(view)));
        let n = derive_view_secret(&self.seed, &self.validator_id, view, DOMAIN_SECRET_N);
        let f = derive_view_secret(&self.seed, &self.validator_id, view, DOMAIN_SECRET_F);
        FinalizeFullVote {
            secret_f: f,
            h_n: hash_secret16(&self.validator_id, view, 0, &n),
            sig_fin: kp_fin.sign(block_digest),
            path: self.lower_path(2 * local + 1),
        }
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

/// Verify a single `NotarizeVote` (`368 B`) against the cached `subtree_root`.
pub fn verify_notarize(
    validator_id: &Hash16,
    base_view: u64,
    view: u64,
    block_digest: &[u8],
    vote: &NotarizeVote,
    subtree_root: &Hash16,
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let domain = Domain::new(*validator_id, notarize_slot(view));
    let Some(pk) = recover_pk(&domain, block_digest, &vote.sig) else {
        return false;
    };
    verify_lower_path(
        validator_id,
        base_view,
        2 * (local as usize),
        pk.0,
        &vote.path,
        subtree_root,
    )
}

/// Batch-verify a notarization quorum (`N` validators, e.g. 67 for Simplex or 667 for Polkadot)
/// using dynamic lane-refilling 16-way AVX-512F / 8-way AVX2 / 4-way NEON!
pub fn verify_notarize_batch(
    base_view: u64,
    view: u64,
    block_digest: &[u8],
    votes: &[(&Hash16, &NotarizeVote, &Hash16)],
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let mut items = Vec::with_capacity(votes.len());
    for &(vid, vote, _root) in votes {
        items.push((Domain::new(*vid, notarize_slot(view)), block_digest, &vote.sig));
    }
    let Some(pks) = recover_pks_batch(&items) else {
        return false;
    };
    for ((vid, vote, root), pk) in votes.iter().zip(pks.iter()) {
        if !verify_lower_path(
            vid,
            base_view,
            2 * (local as usize),
            pk.0,
            &vote.path,
            root,
        ) {
            return false;
        }
    }
    true
}

/// Verify a `NullifyVote` (`144 B` — pure 7-hash preimage check, zero WOTS+C!).
pub fn verify_nullify(
    validator_id: &Hash16,
    base_view: u64,
    view: u64,
    vote: &NullifyVote,
    subtree_root: &Hash16,
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let h_n = hash_secret16(validator_id, view, 0, &vote.secret_n);
    let leaf_b = hash_leaf_b(validator_id, view, &h_n, &vote.h_f, &vote.k_fin);
    verify_lower_path(
        validator_id,
        base_view,
        2 * (local as usize) + 1,
        leaf_b,
        &vote.path,
        subtree_root,
    )
}

/// Verify a fast `FinalizeFastVote` (`144 B` — validator already holds notarization for `view`).
pub fn verify_finalize_fast(
    validator_id: &Hash16,
    base_view: u64,
    view: u64,
    vote: &FinalizeFastVote,
    subtree_root: &Hash16,
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let h_f = hash_secret16(validator_id, view, 1, &vote.secret_f);
    let leaf_b = hash_leaf_b(validator_id, view, &vote.h_n, &h_f, &vote.k_fin);
    verify_lower_path(
        validator_id,
        base_view,
        2 * (local as usize) + 1,
        leaf_b,
        &vote.path,
        subtree_root,
    )
}

/// Verify a full `FinalizeFullVote` (`400 B` — binds `block_digest` for self-contained certs).
pub fn verify_finalize_full(
    validator_id: &Hash16,
    base_view: u64,
    view: u64,
    block_digest: &[u8],
    vote: &FinalizeFullVote,
    subtree_root: &Hash16,
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let domain = Domain::new(*validator_id, finalize_slot(view));
    let Some(k_fin) = recover_pk(&domain, block_digest, &vote.sig_fin) else {
        return false;
    };
    let h_f = hash_secret16(validator_id, view, 1, &vote.secret_f);
    let leaf_b = hash_leaf_b(validator_id, view, &vote.h_n, &h_f, &k_fin);
    verify_lower_path(
        validator_id,
        base_view,
        2 * (local as usize) + 1,
        leaf_b,
        &vote.path,
        subtree_root,
    )
}

/// Batch-verify a self-contained finalization certificate (`N` validators) using the dynamic
/// lane-refilling SIMD pool.
pub fn verify_finalize_full_batch(
    base_view: u64,
    view: u64,
    block_digest: &[u8],
    votes: &[(&Hash16, &FinalizeFullVote, &Hash16)],
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let mut items = Vec::with_capacity(votes.len());
    for &(vid, vote, _root) in votes {
        items.push((Domain::new(*vid, finalize_slot(view)), block_digest, &vote.sig_fin));
    }
    let Some(k_fins) = recover_pks_batch(&items) else {
        return false;
    };
    for ((vid, vote, root), k_fin) in votes.iter().zip(k_fins.iter()) {
        let h_f = hash_secret16(vid, view, 1, &vote.secret_f);
        let leaf_b = hash_leaf_b(vid, view, &vote.h_n, &h_f, k_fin);
        if !verify_lower_path(
            vid,
            base_view,
            2 * (local as usize) + 1,
            leaf_b,
            &vote.path,
            root,
        ) {
            return false;
        }
    }
    true
}

/// Verify a `NullifyFinalize` equivocation fault (proves validator revealed BOTH `N` and `F`).
pub fn verify_nullify_finalize_fault(
    validator_id: &Hash16,
    base_view: u64,
    view: u64,
    fault: &NullifyFinalizeFault,
    subtree_root: &Hash16,
) -> bool {
    let Some(local) = view.checked_sub(base_view) else {
        return false;
    };
    if local as usize >= VIEWS_PER_SUBTREE {
        return false;
    }
    let h_n = hash_secret16(validator_id, view, 0, &fault.secret_n);
    let h_f = hash_secret16(validator_id, view, 1, &fault.secret_f);
    let leaf_b = hash_leaf_b(validator_id, view, &h_n, &h_f, &fault.k_fin);
    verify_lower_path(
        validator_id,
        base_view,
        2 * (local as usize) + 1,
        leaf_b,
        &fault.path,
        subtree_root,
    )
}
