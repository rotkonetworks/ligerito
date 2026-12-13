//! **Bonsai-style Stateless Post-Quantum Hash-Based Signatures** (`#![no_std]` + `alloc`,
//! zero external dependencies) for cold / air-gapped hardware wallets and long-lived custody keys.
//!
//! Combines:
//! - **FORS forest:** `K = 18` Merkle trees of height `A = 10` (`2^10 = 1,024` leaves each,
//!   160-bit truncated BLAKE3 nodes) signing 180 bits of message digest.
//! - **4-layer `WOTS+C` Hypertree:** `D = 4` layers of height `H_SUB = 8` (`2^8 = 256` leaves per
//!   subtree, total virtual height `H = 32` → `2^32` FORS instances), reusing `ligerito-wots`'s
//!   16-way SIMD BLAKE3 `WOTS+C` (`272 B` per layer).
//! - **Hedged stateless signing:** `R = BLAKE3(sk_prf || opt_rand || msg)` selects one of `2^32`
//!   FORS keypairs unpredictably with zero mutable state on the signer (safe to clone/restore from
//!   a single 32-byte seed phrase forever).
//!
//! Size & performance summary:
//! - Public key: **`36 bytes`** (`16 B pk_seed || 20 B top_root`)
//! - Signature: **`5,720 bytes`** (`32 B R + 4 × (272 B WOTS+C + 160 B path) + 18 × 220 B FORS`)
//! - Keygen: ~4 ms (builds only the top 256-leaf subtree)
//! - Sign: ~15–25 ms (builds 4 × 256-leaf WOTS+C subtrees + 18 × 1024-leaf FORS trees)
//! - Verify: < 0.3 ms (4 WOTS+C recoveries + 32 HT hashes + 180 FORS hashes)

use alloc::vec::Vec;

use crate::simd_blake3::{Hash16, Hash32, absorb_cv};
use crate::wots::{Domain, SIGNATURE_BYTES, WotsKeyPair, WotsPublicKey, WotsSignature, recover_pk};

/// Truncated hash width in bytes for FORS & Merkle tree nodes (160 bits, matching Bonsai).
pub const BONSAI_NODE_BYTES: usize = 20;
/// Number of FORS trees.
pub const BONSAI_FORS_TREES: usize = 18;
/// Height of each FORS tree (`2^10 = 1,024` leaves).
pub const BONSAI_FORS_HEIGHT: usize = 10;
/// Number of hypertree layers (`4 × 8 = 32` total height → `2^32` FORS instances).
pub const BONSAI_HT_LAYERS: usize = 4;
/// Height of each hypertree subtree (`2^8 = 256` WOTS+C leaves).
pub const BONSAI_HT_SUBTREE_HEIGHT: usize = 8;
/// Public key size in bytes (`16 B pk_seed + 20 B top_root`).
pub const BONSAI_PK_BYTES: usize = 16 + BONSAI_NODE_BYTES;
/// Per-layer hypertree signature bytes (`272 B WOTS+C + 8 × 20 B auth path`).
pub const BONSAI_HT_LAYER_BYTES: usize = SIGNATURE_BYTES + BONSAI_HT_SUBTREE_HEIGHT * BONSAI_NODE_BYTES;
/// Per-tree FORS signature bytes (`20 B secret leaf + 10 × 20 B auth path`).
pub const BONSAI_FORS_TREE_BYTES: usize = (1 + BONSAI_FORS_HEIGHT) * BONSAI_NODE_BYTES;
/// Total serialized Bonsai signature size in bytes (`32 + 4*432 + 18*220 = 5,720 B`).
pub const BONSAI_SIG_BYTES: usize =
    32 + BONSAI_HT_LAYERS * BONSAI_HT_LAYER_BYTES + BONSAI_FORS_TREES * BONSAI_FORS_TREE_BYTES;

pub type Node20 = [u8; BONSAI_NODE_BYTES];

// Domain separation tags for BLAKE3 `absorb_cv`.
const TAG_KEYGEN_SK: u64 = 0xB045_A100_0000_0001;
const TAG_KEYGEN_PRF: u64 = 0xB045_A100_0000_0002;
const TAG_KEYGEN_PKSEED: u64 = 0xB045_A100_0000_0003;
const TAG_HEDGED_R: u64 = 0xB045_A100_0000_0004;
const TAG_MSG_DIGEST: u64 = 0xB045_A100_0000_0005;
const TAG_FORS_SK: u64 = 0xB045_A100_0000_0006;
const TAG_FORS_LEAF: u64 = 0xB045_A100_0000_0007;
const TAG_FORS_NODE: u64 = 0xB045_A100_0000_0008;
const TAG_FORS_PK: u64 = 0xB045_A100_0000_0009;
const TAG_HT_LEAF: u64 = 0xB045_A100_0000_000A;
const TAG_HT_NODE: u64 = 0xB045_A100_0000_000B;

#[inline]
fn words8_to_bytes32(w: &[u32; 8]) -> Hash32 {
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    out
}

#[inline]
fn hash32(tag: u64, data: &[u8]) -> Hash32 {
    words8_to_bytes32(&absorb_cv(tag, data))
}

#[inline]
fn hash20(tag: u64, data: &[u8]) -> Node20 {
    let full = hash32(tag, data);
    let mut out = [0u8; BONSAI_NODE_BYTES];
    out.copy_from_slice(&full[..BONSAI_NODE_BYTES]);
    out
}

/// Derive the `WOTS+C` [`Domain`] for hypertree `(layer, tree_addr, leaf_idx)` keyed by `pk_seed`.
#[inline]
fn ht_wots_domain(pk_seed: &Hash16, layer: u8, tree_addr: u32, leaf_idx: u8) -> Domain {
    // Pack `(layer: 8b | tree_addr: 32b | leaf_idx: 8b)` into the 64-bit slot (unique across all
    // 4 layers × 2^24 trees × 256 leaves) with `entity_id = pk_seed`.
    let slot = ((layer as u64) << 40) | ((tree_addr as u64) << 8) | (leaf_idx as u64);
    Domain::new(*pk_seed, slot)
}

#[inline]
fn hash_ht_leaf(pk_seed: &Hash16, layer: u8, tree_addr: u32, leaf_idx: u8, wots_pk: &WotsPublicKey) -> Node20 {
    let mut buf = [0u8; 16 + 1 + 4 + 1 + 16];
    buf[0..16].copy_from_slice(pk_seed);
    buf[16] = layer;
    buf[17..21].copy_from_slice(&tree_addr.to_le_bytes());
    buf[21] = leaf_idx;
    buf[22..38].copy_from_slice(&wots_pk.0);
    hash20(TAG_HT_LEAF, &buf)
}

#[inline]
fn hash_ht_node(
    pk_seed: &Hash16,
    layer: u8,
    tree_addr: u32,
    height: u8,
    index: u16,
    left: &Node20,
    right: &Node20,
) -> Node20 {
    let mut buf = [0u8; 16 + 1 + 4 + 1 + 2 + 20 + 20];
    buf[0..16].copy_from_slice(pk_seed);
    buf[16] = layer;
    buf[17..21].copy_from_slice(&tree_addr.to_le_bytes());
    buf[21] = height;
    buf[22..24].copy_from_slice(&index.to_le_bytes());
    buf[24..44].copy_from_slice(left);
    buf[44..64].copy_from_slice(right);
    hash20(TAG_HT_NODE, &buf)
}

#[inline]
fn fors_sk(sk_seed: &Hash32, pk_seed: &Hash16, ht_index: u32, tree: u8, leaf: u16) -> Node20 {
    let mut buf = [0u8; 32 + 16 + 4 + 1 + 2];
    buf[0..32].copy_from_slice(sk_seed);
    buf[32..48].copy_from_slice(pk_seed);
    buf[48..52].copy_from_slice(&ht_index.to_le_bytes());
    buf[52] = tree;
    buf[53..55].copy_from_slice(&leaf.to_le_bytes());
    hash20(TAG_FORS_SK, &buf)
}

#[inline]
fn fors_leaf_hash(pk_seed: &Hash16, ht_index: u32, tree: u8, leaf: u16, sk_val: &Node20) -> Node20 {
    let mut buf = [0u8; 16 + 4 + 1 + 2 + 20];
    buf[0..16].copy_from_slice(pk_seed);
    buf[16..20].copy_from_slice(&ht_index.to_le_bytes());
    buf[20] = tree;
    buf[21..23].copy_from_slice(&leaf.to_le_bytes());
    buf[23..43].copy_from_slice(sk_val);
    hash20(TAG_FORS_LEAF, &buf)
}

#[inline]
fn fors_node_hash(
    pk_seed: &Hash16,
    ht_index: u32,
    tree: u8,
    height: u8,
    index: u16,
    left: &Node20,
    right: &Node20,
) -> Node20 {
    let mut buf = [0u8; 16 + 4 + 1 + 1 + 2 + 20 + 20];
    buf[0..16].copy_from_slice(pk_seed);
    buf[16..20].copy_from_slice(&ht_index.to_le_bytes());
    buf[20] = tree;
    buf[21] = height;
    buf[22..24].copy_from_slice(&index.to_le_bytes());
    buf[24..44].copy_from_slice(left);
    buf[44..64].copy_from_slice(right);
    hash20(TAG_FORS_NODE, &buf)
}

fn hash_fors_pk(pk_seed: &Hash16, ht_index: u32, roots: &[Node20; BONSAI_FORS_TREES]) -> Node20 {
    let mut buf = Vec::with_capacity(16 + 4 + BONSAI_FORS_TREES * BONSAI_NODE_BYTES);
    buf.extend_from_slice(pk_seed);
    buf.extend_from_slice(&ht_index.to_le_bytes());
    for r in roots {
        buf.extend_from_slice(r);
    }
    hash20(TAG_FORS_PK, &buf)
}

/// Derive `(ht_index: u32, fors_indices: [u16; 18])` (212 bits total = 32 + 18×10) from
/// `(R, pk_seed, top_root, msg)`.
fn expand_msg_digest(
    r: &Hash32,
    pk_seed: &Hash16,
    top_root: &Node20,
    msg: &[u8],
) -> (u32, [u16; BONSAI_FORS_TREES]) {
    let mut buf = Vec::with_capacity(32 + 16 + 20 + msg.len());
    buf.extend_from_slice(r);
    buf.extend_from_slice(pk_seed);
    buf.extend_from_slice(top_root);
    buf.extend_from_slice(msg);
    let digest = hash32(TAG_MSG_DIGEST, &buf); // 256 bits >= 212 bits needed

    let ht_index = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]);
    // Extract 18 × 10-bit indices starting at bit 32 (bits 32..212 = bytes 4..27).
    let mut fors_indices = [0u16; BONSAI_FORS_TREES];
    let mut bit_pos = 32usize;
    for slot in &mut fors_indices {
        let mut idx = 0u16;
        for b in 0..BONSAI_FORS_HEIGHT {
            let byte = digest[bit_pos >> 3];
            let bit = (byte >> (bit_pos & 7)) & 1;
            idx |= (bit as u16) << b;
            bit_pos += 1;
        }
        *slot = idx;
    }
    (ht_index, fors_indices)
}

/// Build a complete height-8 hypertree subtree (`256` WOTS+C leaves), returning
/// `(root, auth_path_for_target_leaf, target_wots_keypair)`.
fn build_ht_subtree(
    sk_seed: &Hash32,
    pk_seed: &Hash16,
    layer: u8,
    tree_addr: u32,
    target_leaf: Option<u8>,
) -> (Node20, [Node20; BONSAI_HT_SUBTREE_HEIGHT], Option<WotsKeyPair>) {
    const N_LEAVES: usize = 1 << BONSAI_HT_SUBTREE_HEIGHT;
    let mut level: Vec<Node20> = Vec::with_capacity(N_LEAVES);
    let mut target_kp = None;
    for leaf in 0..N_LEAVES {
        let domain = ht_wots_domain(pk_seed, layer, tree_addr, leaf as u8);
        let kp = WotsKeyPair::derive(sk_seed, domain);
        level.push(hash_ht_leaf(pk_seed, layer, tree_addr, leaf as u8, &kp.pk));
        if target_leaf == Some(leaf as u8) {
            target_kp = Some(kp);
        }
    }
    let mut path = [[0u8; BONSAI_NODE_BYTES]; BONSAI_HT_SUBTREE_HEIGHT];
    let mut cur_idx = target_leaf.unwrap_or(0) as usize;
    for h in 0..BONSAI_HT_SUBTREE_HEIGHT {
        path[h] = level[cur_idx ^ 1];
        let next_len = level.len() / 2;
        let mut next = Vec::with_capacity(next_len);
        for i in 0..next_len {
            next.push(hash_ht_node(
                pk_seed,
                layer,
                tree_addr,
                (h + 1) as u8,
                i as u16,
                &level[2 * i],
                &level[2 * i + 1],
            ));
        }
        level = next;
        cur_idx >>= 1;
    }
    (level[0], path, target_kp)
}

fn fold_ht_path(
    pk_seed: &Hash16,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    mut node: Node20,
    path: &[Node20; BONSAI_HT_SUBTREE_HEIGHT],
) -> Node20 {
    let mut idx = leaf_idx as usize;
    for (h, sib) in path.iter().enumerate() {
        let parent_idx = (idx >> 1) as u16;
        node = if idx & 1 == 0 {
            hash_ht_node(pk_seed, layer, tree_addr, (h + 1) as u8, parent_idx, &node, sib)
        } else {
            hash_ht_node(pk_seed, layer, tree_addr, (h + 1) as u8, parent_idx, sib, &node)
        };
        idx >>= 1;
    }
    node
}

/// Build one FORS tree (`1,024` leaves) and extract `(root, secret_leaf, auth_path)` for `target_idx`.
fn build_fors_tree(
    sk_seed: &Hash32,
    pk_seed: &Hash16,
    ht_index: u32,
    tree: u8,
    target_idx: u16,
) -> (Node20, Node20, [Node20; BONSAI_FORS_HEIGHT]) {
    const N_LEAVES: usize = 1 << BONSAI_FORS_HEIGHT;
    let mut level: Vec<Node20> = Vec::with_capacity(N_LEAVES);
    let mut target_sk = [0u8; BONSAI_NODE_BYTES];
    for leaf in 0..N_LEAVES {
        let sk = fors_sk(sk_seed, pk_seed, ht_index, tree, leaf as u16);
        if leaf as u16 == target_idx {
            target_sk = sk;
        }
        level.push(fors_leaf_hash(pk_seed, ht_index, tree, leaf as u16, &sk));
    }
    let mut path = [[0u8; BONSAI_NODE_BYTES]; BONSAI_FORS_HEIGHT];
    let mut cur_idx = target_idx as usize;
    for h in 0..BONSAI_FORS_HEIGHT {
        path[h] = level[cur_idx ^ 1];
        let next_len = level.len() / 2;
        let mut next = Vec::with_capacity(next_len);
        for i in 0..next_len {
            next.push(fors_node_hash(
                pk_seed,
                ht_index,
                tree,
                (h + 1) as u8,
                i as u16,
                &level[2 * i],
                &level[2 * i + 1],
            ));
        }
        level = next;
        cur_idx >>= 1;
    }
    (level[0], target_sk, path)
}

fn fold_fors_path(
    pk_seed: &Hash16,
    ht_index: u32,
    tree: u8,
    leaf_idx: u16,
    sk_val: &Node20,
    path: &[Node20; BONSAI_FORS_HEIGHT],
) -> Node20 {
    let mut node = fors_leaf_hash(pk_seed, ht_index, tree, leaf_idx, sk_val);
    let mut idx = leaf_idx as usize;
    for (h, sib) in path.iter().enumerate() {
        let parent_idx = (idx >> 1) as u16;
        node = if idx & 1 == 0 {
            fors_node_hash(pk_seed, ht_index, tree, (h + 1) as u8, parent_idx, &node, sib)
        } else {
            fors_node_hash(pk_seed, ht_index, tree, (h + 1) as u8, parent_idx, sib, &node)
        };
        idx >>= 1;
    }
    node
}

/// Compact 36-byte Bonsai stateless public key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiPublicKey {
    pub pk_seed: Hash16,
    pub top_root: Node20,
}

impl BonsaiPublicKey {
    pub fn to_bytes(&self) -> [u8; BONSAI_PK_BYTES] {
        let mut out = [0u8; BONSAI_PK_BYTES];
        out[0..16].copy_from_slice(&self.pk_seed);
        out[16..36].copy_from_slice(&self.top_root);
        out
    }

    pub fn from_bytes(bytes: &[u8; BONSAI_PK_BYTES]) -> Self {
        let mut pk_seed = [0u8; 16];
        let mut top_root = [0u8; BONSAI_NODE_BYTES];
        pk_seed.copy_from_slice(&bytes[0..16]);
        top_root.copy_from_slice(&bytes[16..36]);
        Self { pk_seed, top_root }
    }
}

/// One hypertree layer proof (`WOTS+C` signature + height-8 Merkle auth path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiHtLayerSig {
    pub wots_sig: WotsSignature,
    pub auth_path: [Node20; BONSAI_HT_SUBTREE_HEIGHT],
}

/// One FORS tree opening (`sk_leaf` + height-10 Merkle auth path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiForsTreeSig {
    pub sk_leaf: Node20,
    pub auth_path: [Node20; BONSAI_FORS_HEIGHT],
}

/// Stateless 5,720-byte Bonsai post-quantum signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiSignature {
    pub randomizer: Hash32,
    pub ht_layers: Vec<BonsaiHtLayerSig>,
    pub fors_trees: Vec<BonsaiForsTreeSig>,
}

impl BonsaiSignature {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(BONSAI_SIG_BYTES);
        out.extend_from_slice(&self.randomizer);
        for l in &self.ht_layers {
            out.extend_from_slice(&l.wots_sig.to_bytes());
            for n in &l.auth_path {
                out.extend_from_slice(n);
            }
        }
        for f in &self.fors_trees {
            out.extend_from_slice(&f.sk_leaf);
            for n in &f.auth_path {
                out.extend_from_slice(n);
            }
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != BONSAI_SIG_BYTES {
            return None;
        }
        let mut off = 0usize;
        let mut randomizer = [0u8; 32];
        randomizer.copy_from_slice(&bytes[off..off + 32]);
        off += 32;

        let mut ht_layers = Vec::with_capacity(BONSAI_HT_LAYERS);
        for _ in 0..BONSAI_HT_LAYERS {
            let mut wots_raw = [0u8; SIGNATURE_BYTES];
            wots_raw.copy_from_slice(&bytes[off..off + SIGNATURE_BYTES]);
            off += SIGNATURE_BYTES;
            let mut auth_path = [[0u8; BONSAI_NODE_BYTES]; BONSAI_HT_SUBTREE_HEIGHT];
            for node in &mut auth_path {
                node.copy_from_slice(&bytes[off..off + BONSAI_NODE_BYTES]);
                off += BONSAI_NODE_BYTES;
            }
            ht_layers.push(BonsaiHtLayerSig {
                wots_sig: WotsSignature::from_bytes(&wots_raw),
                auth_path,
            });
        }

        let mut fors_trees = Vec::with_capacity(BONSAI_FORS_TREES);
        for _ in 0..BONSAI_FORS_TREES {
            let mut sk_leaf = [0u8; BONSAI_NODE_BYTES];
            sk_leaf.copy_from_slice(&bytes[off..off + BONSAI_NODE_BYTES]);
            off += BONSAI_NODE_BYTES;
            let mut auth_path = [[0u8; BONSAI_NODE_BYTES]; BONSAI_FORS_HEIGHT];
            for node in &mut auth_path {
                node.copy_from_slice(&bytes[off..off + BONSAI_NODE_BYTES]);
                off += BONSAI_NODE_BYTES;
            }
            fors_trees.push(BonsaiForsTreeSig { sk_leaf, auth_path });
        }
        debug_assert_eq!(off, BONSAI_SIG_BYTES);
        Some(Self {
            randomizer,
            ht_layers,
            fors_trees,
        })
    }
}

/// Stateless Bonsai cold-wallet signing keypair (derivable from a single 32-byte seed, zero state).
#[derive(Clone)]
pub struct BonsaiKeyPair {
    sk_seed: Hash32,
    sk_prf: Hash32,
    pub pk: BonsaiPublicKey,
}

impl core::fmt::Debug for BonsaiKeyPair {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BonsaiKeyPair")
            .field("pk", &self.pk)
            .finish_non_exhaustive()
    }
}

impl BonsaiKeyPair {
    /// Deterministically derive a stateless Bonsai keypair from a 32-byte master seed.
    /// Only builds the top 256-leaf subtree (~3–4 ms).
    pub fn from_seed(master_seed: &Hash32) -> Self {
        let sk_seed = hash32(TAG_KEYGEN_SK, master_seed);
        let sk_prf = hash32(TAG_KEYGEN_PRF, master_seed);
        let pk_seed_full = hash32(TAG_KEYGEN_PKSEED, master_seed);
        let mut pk_seed = [0u8; 16];
        pk_seed.copy_from_slice(&pk_seed_full[..16]);

        let top_layer = (BONSAI_HT_LAYERS - 1) as u8;
        let (top_root, _, _) = build_ht_subtree(&sk_seed, &pk_seed, top_layer, 0, None);
        Self {
            sk_seed,
            sk_prf,
            pk: BonsaiPublicKey { pk_seed, top_root },
        }
    }

    /// Stateless deterministic signing (`opt_rand = [0; 32]`). Safe for air-gapped signers with
    /// no RNG: signing the same message twice produces the same FORS leaf set (zero extra leakage).
    pub fn sign_deterministic(&self, msg: &[u8]) -> BonsaiSignature {
        self.sign_hedged(msg, &[0u8; 32])
    }

    /// Hedged stateless signing (SPHINCS+ best practice): mixes `sk_prf`, caller `opt_rand`, and `msg`
    /// so signatures remain secure even if `opt_rand` is weak or repeated.
    pub fn sign_hedged(&self, msg: &[u8], opt_rand: &Hash32) -> BonsaiSignature {
        let mut r_in = Vec::with_capacity(64 + msg.len());
        r_in.extend_from_slice(&self.sk_prf);
        r_in.extend_from_slice(opt_rand);
        r_in.extend_from_slice(msg);
        let randomizer = hash32(TAG_HEDGED_R, &r_in);

        let (ht_index, fors_indices) =
            expand_msg_digest(&randomizer, &self.pk.pk_seed, &self.pk.top_root, msg);

        // 1. Sign message digest with FORS forest at `ht_index`.
        let mut fors_roots = [[0u8; BONSAI_NODE_BYTES]; BONSAI_FORS_TREES];
        let mut fors_trees = Vec::with_capacity(BONSAI_FORS_TREES);
        for t in 0..BONSAI_FORS_TREES {
            let (root, sk_leaf, auth_path) = build_fors_tree(
                &self.sk_seed,
                &self.pk.pk_seed,
                ht_index,
                t as u8,
                fors_indices[t],
            );
            fors_roots[t] = root;
            fors_trees.push(BonsaiForsTreeSig { sk_leaf, auth_path });
        }
        let mut cur_msg = hash_fors_pk(&self.pk.pk_seed, ht_index, &fors_roots);

        // 2. Authenticate `cur_msg` up through the 4-layer height-8 WOTS+C hypertree.
        let mut ht_layers = Vec::with_capacity(BONSAI_HT_LAYERS);
        let mut idx_rem = ht_index;
        for layer in 0..BONSAI_HT_LAYERS {
            let leaf_idx = (idx_rem & 0xFF) as u8;
            let tree_addr = idx_rem >> BONSAI_HT_SUBTREE_HEIGHT;
            let (root, auth_path, kp_opt) = build_ht_subtree(
                &self.sk_seed,
                &self.pk.pk_seed,
                layer as u8,
                tree_addr,
                Some(leaf_idx),
            );
            let kp = kp_opt.expect("target leaf present");
            let wots_sig = kp.sign(&cur_msg);
            ht_layers.push(BonsaiHtLayerSig { wots_sig, auth_path });
            cur_msg = root;
            idx_rem = tree_addr;
        }
        debug_assert_eq!(cur_msg, self.pk.top_root);

        BonsaiSignature {
            randomizer,
            ht_layers,
            fors_trees,
        }
    }
}

/// Verify a stateless Bonsai signature against `pk` and `msg`.
pub fn verify_bonsai(pk: &BonsaiPublicKey, msg: &[u8], sig: &BonsaiSignature) -> bool {
    if sig.ht_layers.len() != BONSAI_HT_LAYERS || sig.fors_trees.len() != BONSAI_FORS_TREES {
        return false;
    }
    let (ht_index, fors_indices) =
        expand_msg_digest(&sig.randomizer, &pk.pk_seed, &pk.top_root, msg);

    // 1. Reconstruct FORS public key from the 18 revealed leaves & Merkle paths.
    let mut fors_roots = [[0u8; BONSAI_NODE_BYTES]; BONSAI_FORS_TREES];
    for t in 0..BONSAI_FORS_TREES {
        let ft = &sig.fors_trees[t];
        fors_roots[t] = fold_fors_path(
            &pk.pk_seed,
            ht_index,
            t as u8,
            fors_indices[t],
            &ft.sk_leaf,
            &ft.auth_path,
        );
    }
    let mut cur_msg = hash_fors_pk(&pk.pk_seed, ht_index, &fors_roots);

    // 2. Walk up the 4-layer WOTS+C hypertree recovering each layer's WOTS+C public key.
    let mut idx_rem = ht_index;
    for layer in 0..BONSAI_HT_LAYERS {
        let leaf_idx = (idx_rem & 0xFF) as u8;
        let tree_addr = idx_rem >> BONSAI_HT_SUBTREE_HEIGHT;
        let domain = ht_wots_domain(&pk.pk_seed, layer as u8, tree_addr, leaf_idx);
        let Some(wots_pk) = recover_pk(&domain, &cur_msg, &sig.ht_layers[layer].wots_sig) else {
            return false;
        };
        let leaf_node = hash_ht_leaf(&pk.pk_seed, layer as u8, tree_addr, leaf_idx, &wots_pk);
        cur_msg = fold_ht_path(
            &pk.pk_seed,
            layer as u8,
            tree_addr,
            leaf_idx,
            leaf_node,
            &sig.ht_layers[layer].auth_path,
        );
        idx_rem = tree_addr;
    }

    cur_msg == pk.top_root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonsai_sign_verify_serialize_and_tamper_rejection() {
        let seed = [0x42u8; 32];
        #[cfg(feature = "std")]
        let t0 = std::time::Instant::now();
        let kp = BonsaiKeyPair::from_seed(&seed);
        #[cfg(feature = "std")]
        let kg_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let msg = b"penumbra2-effect-hash-cold-wallet-tx-001";
        #[cfg(feature = "std")]
        let t1 = std::time::Instant::now();
        let sig = kp.sign_hedged(msg, &[0x99u8; 32]);
        #[cfg(feature = "std")]
        let sign_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let raw = sig.to_bytes();
        assert_eq!(raw.len(), BONSAI_SIG_BYTES);
        assert_eq!(BONSAI_SIG_BYTES, 5_720);
        let decoded = BonsaiSignature::from_bytes(&raw).expect("decode");
        assert_eq!(decoded, sig);

        let pk_raw = kp.pk.to_bytes();
        assert_eq!(pk_raw.len(), BONSAI_PK_BYTES);
        let pk_dec = BonsaiPublicKey::from_bytes(&pk_raw);
        assert_eq!(pk_dec, kp.pk);

        #[cfg(feature = "std")]
        let t2 = std::time::Instant::now();
        assert!(verify_bonsai(&pk_dec, msg, &decoded));
        #[cfg(feature = "std")]
        let verify_us = t2.elapsed().as_secs_f64() * 1_000_000.0;

        #[cfg(feature = "std")]
        std::eprintln!(
            "Bonsai stateless PQ sig: pk={} B, sig={} B, keygen={:.2} ms, sign={:.2} ms, verify={:.1} µs",
            BONSAI_PK_BYTES, BONSAI_SIG_BYTES, kg_ms, sign_ms, verify_us
        );

        // Deterministic stateless signing verifies too
        let sig_det = kp.sign_deterministic(msg);
        assert!(verify_bonsai(&kp.pk, msg, &sig_det));
        assert_ne!(sig_det.randomizer, sig.randomizer);

        // Wrong message rejected
        assert!(!verify_bonsai(&kp.pk, b"other tx", &sig));
        // Wrong public key rejected
        let other_kp = BonsaiKeyPair::from_seed(&[0x77u8; 32]);
        assert!(!verify_bonsai(&other_kp.pk, msg, &sig));

        // Tamper every component: randomizer, FORS leaf, FORS path, WOTS sig, HT path
        let mut s = sig.clone();
        s.randomizer[0] ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered randomizer");

        let mut s = sig.clone();
        s.fors_trees[7].sk_leaf[3] ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered FORS leaf");

        let mut s = sig.clone();
        s.fors_trees[12].auth_path[4][0] ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered FORS path");

        let mut s = sig.clone();
        s.ht_layers[2].wots_sig.chains[5][0] ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered HT WOTS+C sig");

        let mut s = sig.clone();
        s.ht_layers[3].auth_path[6][19] ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered HT path");
    }
}
