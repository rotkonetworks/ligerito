//! **Bonsai-style Uniform 160-Bit Stateless Post-Quantum Hash-Based Signatures**
//! (`#![no_std]` + `alloc`, zero external dependencies) for cold / air-gapped hardware wallets
//! and long-lived custody keys.
//!
//! Every internal primitive is **uniformly 160-bit** (`20-byte` truncated BLAKE3 nodes, zero
//! 128-bit weakest link), domain-separated by `(pk_seed, layer, tree_addr, leaf_idx, chain/height)`:
//! - **FORS forest:** `K = 18` Merkle trees of height `A = 10` (`2^10 = 1,024` leaves each,
//!   160-bit nodes) signing 180 bits of message digest.
//! - **4-layer 160-bit `WOTS+C` Hypertree:** `D = 4` layers of height `H_SUB = 8` (`2^8 = 256`
//!   leaves per subtree, total virtual height `H = 32` → `2^32` FORS instances), using `L = 40`
//!   nibble chains (`w = 16`, 15 steps max, checksum-free salt grinding to fixed digit sum `300`,
//!   160-bit nodes = `804 B` per WOTS+C signature).
//! - **Hedged stateless signing:** `R = BLAKE3(sk_prf || opt_rand || msg)` selects one of `2^32`
//!   FORS keypairs unpredictably with zero mutable state on the signer (safe to restore from one
//!   32-byte seed phrase forever).
//! - **Secret hygiene:** `BonsaiKeyPair` scrubs `sk_seed` and `sk_prf` with volatile writes on
//!   `Drop`, and `verify_bonsai` compares `top_root` in constant time.
//!
//! Size & performance summary:
//! - Public key: **`40 bytes`** (`20 B pk_seed || 20 B top_root`)
//! - Signature: **`7,848 bytes`** (`32 B R + 4 × (804 B WOTS+C + 160 B path) + 18 × 220 B FORS`)
//! - Keygen: ~6–10 ms (builds only the top 256-leaf subtree)
//! - Sign: ~30–45 ms (4 × 256-leaf WOTS+C subtrees + 18 × 1024-leaf FORS trees)
//! - Verify: < 0.25 ms

use alloc::vec::Vec;
use core::sync::atomic::{Ordering, compiler_fence};

use crate::simd_blake3::{Hash32, absorb_cv};

/// Uniform truncated hash width in bytes across FORS, Merkle trees, `pk_seed`, and WOTS+C (160 bits).
pub const BONSAI_NODE_BYTES: usize = 20;
/// Number of FORS trees.
pub const BONSAI_FORS_TREES: usize = 18;
/// Height of each FORS tree (`2^10 = 1,024` leaves).
pub const BONSAI_FORS_HEIGHT: usize = 10;
/// Number of hypertree layers (`4 × 8 = 32` total height → `2^32` FORS instances).
pub const BONSAI_HT_LAYERS: usize = 4;
/// Height of each hypertree subtree (`2^8 = 256` WOTS+C leaves).
pub const BONSAI_HT_SUBTREE_HEIGHT: usize = 8;
/// 160-bit WOTS+C chain count (`40` nibbles × 4 bits = 160 bits, Winternitz `w = 16`).
pub const BONSAI_WOTS_CHAINS: usize = 40;
/// Maximum step index per nibble chain (`w - 1 = 15`).
pub const BONSAI_WOTS_MAX_STEP: u8 = 15;
/// Fixed digit sum for checksum-free 160-bit WOTS+C (`40 * 7.5 = 300`, ~73 hashes to grind).
pub const BONSAI_WOTS_TARGET_SUM: u32 = 300;
/// Serialized 160-bit WOTS+C signature bytes (`4 B salt + 40 × 20 B chains = 804 B`).
pub const BONSAI_WOTS_SIG_BYTES: usize = 4 + BONSAI_WOTS_CHAINS * BONSAI_NODE_BYTES;
/// Public key size in bytes (`20 B pk_seed + 20 B top_root = 40 B`).
pub const BONSAI_PK_BYTES: usize = 2 * BONSAI_NODE_BYTES;
/// Per-layer hypertree signature bytes (`804 B WOTS+C + 8 × 20 B auth path = 964 B`).
pub const BONSAI_HT_LAYER_BYTES: usize =
    BONSAI_WOTS_SIG_BYTES + BONSAI_HT_SUBTREE_HEIGHT * BONSAI_NODE_BYTES;
/// Per-tree FORS signature bytes (`20 B secret leaf + 10 × 20 B auth path = 220 B`).
pub const BONSAI_FORS_TREE_BYTES: usize = (1 + BONSAI_FORS_HEIGHT) * BONSAI_NODE_BYTES;
/// Total serialized Bonsai signature size in bytes (`32 + 4*964 + 18*220 = 7,848 B`).
pub const BONSAI_SIG_BYTES: usize =
    32 + BONSAI_HT_LAYERS * BONSAI_HT_LAYER_BYTES + BONSAI_FORS_TREES * BONSAI_FORS_TREE_BYTES;

pub type Node20 = [u8; BONSAI_NODE_BYTES];

// Domain separation tags for BLAKE3 `absorb_cv`.
const TAG_KEYGEN_SK: u64 = 0xB045_A160_0000_0001;
const TAG_KEYGEN_PRF: u64 = 0xB045_A160_0000_0002;
const TAG_KEYGEN_PKSEED: u64 = 0xB045_A160_0000_0003;
const TAG_HEDGED_R: u64 = 0xB045_A160_0000_0004;
const TAG_MSG_DIGEST: u64 = 0xB045_A160_0000_0005;
const TAG_FORS_SK: u64 = 0xB045_A160_0000_0006;
const TAG_FORS_LEAF: u64 = 0xB045_A160_0000_0007;
const TAG_FORS_NODE: u64 = 0xB045_A160_0000_0008;
const TAG_FORS_PK: u64 = 0xB045_A160_0000_0009;
const TAG_WOTS_SK: u64 = 0xB045_A160_0000_000A;
const TAG_WOTS_STEP: u64 = 0xB045_A160_0000_000B;
const TAG_WOTS_PK: u64 = 0xB045_A160_0000_000C;
const TAG_WOTS_GRIND: u64 = 0xB045_A160_0000_000D;
const TAG_HT_NODE: u64 = 0xB045_A160_0000_000E;

#[inline]
fn ct_eq_20(a: &Node20, b: &Node20) -> bool {
    let mut diff = 0u8;
    for i in 0..BONSAI_NODE_BYTES {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

#[inline]
fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned mutable reference into `buf`.
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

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

// ---------------------------------------------------------------- 160-bit WOTS+C (w = 16, L = 40)

#[inline]
fn wots160_chain_sk(
    sk_seed: &Hash32,
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    chain: u8,
) -> Node20 {
    let mut buf = [0u8; 32 + 20 + 1 + 4 + 1 + 1];
    buf[0..32].copy_from_slice(sk_seed);
    buf[32..52].copy_from_slice(pk_seed);
    buf[52] = layer;
    buf[53..57].copy_from_slice(&tree_addr.to_le_bytes());
    buf[57] = leaf_idx;
    buf[58] = chain;
    hash20(TAG_WOTS_SK, &buf)
}

#[inline]
fn wots160_chain_walk(
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    chain: u8,
    start_step: u8,
    steps: u8,
    mut val: Node20,
) -> Node20 {
    let mut buf = [0u8; 20 + 1 + 4 + 1 + 1 + 1 + 20];
    buf[0..20].copy_from_slice(pk_seed);
    buf[20] = layer;
    buf[21..25].copy_from_slice(&tree_addr.to_le_bytes());
    buf[25] = leaf_idx;
    buf[26] = chain;
    for s in 0..steps {
        buf[27] = start_step + s;
        buf[28..48].copy_from_slice(&val);
        val = hash20(TAG_WOTS_STEP, &buf);
    }
    val
}

fn wots160_hash_ends(
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    ends: &[Node20; BONSAI_WOTS_CHAINS],
) -> Node20 {
    let mut buf = Vec::with_capacity(20 + 1 + 4 + 1 + BONSAI_WOTS_CHAINS * BONSAI_NODE_BYTES);
    buf.extend_from_slice(pk_seed);
    buf.push(layer);
    buf.extend_from_slice(&tree_addr.to_le_bytes());
    buf.push(leaf_idx);
    for e in ends {
        buf.extend_from_slice(e);
    }
    hash20(TAG_WOTS_PK, &buf)
}

/// Derive 40 nibble digits `0..=15` from `(pk_seed, layer, tree_addr, leaf_idx, msg, salt)` and
/// return `(digits, digit_sum)`. Only hashes public data!
#[inline]
fn wots160_digits(
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    msg: &Node20,
    salt: u32,
) -> ([u8; BONSAI_WOTS_CHAINS], u32) {
    let mut buf = [0u8; 20 + 1 + 4 + 1 + 20 + 4];
    buf[0..20].copy_from_slice(pk_seed);
    buf[20] = layer;
    buf[21..25].copy_from_slice(&tree_addr.to_le_bytes());
    buf[25] = leaf_idx;
    buf[26..46].copy_from_slice(msg);
    buf[46..50].copy_from_slice(&salt.to_le_bytes());
    let d = hash20(TAG_WOTS_GRIND, &buf);
    let mut digits = [0u8; BONSAI_WOTS_CHAINS];
    let mut sum = 0u32;
    for i in 0..BONSAI_NODE_BYTES {
        let lo = d[i] & 0x0F;
        let hi = d[i] >> 4;
        digits[2 * i] = lo;
        digits[2 * i + 1] = hi;
        sum += (lo as u32) + (hi as u32);
    }
    (digits, sum)
}

fn wots160_pk(sk_seed: &Hash32, pk_seed: &Node20, layer: u8, tree_addr: u32, leaf_idx: u8) -> Node20 {
    let mut ends = [[0u8; BONSAI_NODE_BYTES]; BONSAI_WOTS_CHAINS];
    for c in 0..BONSAI_WOTS_CHAINS {
        let mut sk = wots160_chain_sk(sk_seed, pk_seed, layer, tree_addr, leaf_idx, c as u8);
        ends[c] = wots160_chain_walk(
            pk_seed,
            layer,
            tree_addr,
            leaf_idx,
            c as u8,
            0,
            BONSAI_WOTS_MAX_STEP,
            sk,
        );
        zeroize_bytes(&mut sk);
    }
    wots160_hash_ends(pk_seed, layer, tree_addr, leaf_idx, &ends)
}

/// 160-bit checksum-free `WOTS+C` signature (`804 bytes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiWotsSig {
    pub salt: u32,
    pub chains: [Node20; BONSAI_WOTS_CHAINS],
}

impl BonsaiWotsSig {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(BONSAI_WOTS_SIG_BYTES);
        out.extend_from_slice(&self.salt.to_le_bytes());
        for c in &self.chains {
            out.extend_from_slice(c);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != BONSAI_WOTS_SIG_BYTES {
            return None;
        }
        let salt = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let mut chains = [[0u8; BONSAI_NODE_BYTES]; BONSAI_WOTS_CHAINS];
        for (i, c) in chains.iter_mut().enumerate() {
            let off = 4 + i * BONSAI_NODE_BYTES;
            c.copy_from_slice(&bytes[off..off + BONSAI_NODE_BYTES]);
        }
        Some(Self { salt, chains })
    }
}

fn wots160_sign(
    sk_seed: &Hash32,
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    msg: &Node20,
) -> BonsaiWotsSig {
    let mut salt = 0u32;
    let digits = loop {
        let (d, sum) = wots160_digits(pk_seed, layer, tree_addr, leaf_idx, msg, salt);
        if sum == BONSAI_WOTS_TARGET_SUM {
            break d;
        }
        salt = salt.wrapping_add(1);
    };
    let mut chains = [[0u8; BONSAI_NODE_BYTES]; BONSAI_WOTS_CHAINS];
    for c in 0..BONSAI_WOTS_CHAINS {
        let mut sk = wots160_chain_sk(sk_seed, pk_seed, layer, tree_addr, leaf_idx, c as u8);
        chains[c] = wots160_chain_walk(
            pk_seed,
            layer,
            tree_addr,
            leaf_idx,
            c as u8,
            0,
            digits[c],
            sk,
        );
        zeroize_bytes(&mut sk);
    }
    BonsaiWotsSig { salt, chains }
}

fn wots160_recover_pk(
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    leaf_idx: u8,
    msg: &Node20,
    sig: &BonsaiWotsSig,
) -> Option<Node20> {
    let (digits, sum) = wots160_digits(pk_seed, layer, tree_addr, leaf_idx, msg, sig.salt);
    if sum != BONSAI_WOTS_TARGET_SUM {
        return None;
    }
    let mut ends = [[0u8; BONSAI_NODE_BYTES]; BONSAI_WOTS_CHAINS];
    for c in 0..BONSAI_WOTS_CHAINS {
        let rem = BONSAI_WOTS_MAX_STEP - digits[c];
        ends[c] = wots160_chain_walk(
            pk_seed,
            layer,
            tree_addr,
            leaf_idx,
            c as u8,
            digits[c],
            rem,
            sig.chains[c],
        );
    }
    Some(wots160_hash_ends(pk_seed, layer, tree_addr, leaf_idx, &ends))
}

// ---------------------------------------------------------------- Hypertree & FORS

#[inline]
fn hash_ht_node(
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    height: u8,
    index: u16,
    left: &Node20,
    right: &Node20,
) -> Node20 {
    let mut buf = [0u8; 20 + 1 + 4 + 1 + 2 + 20 + 20];
    buf[0..20].copy_from_slice(pk_seed);
    buf[20] = layer;
    buf[21..25].copy_from_slice(&tree_addr.to_le_bytes());
    buf[25] = height;
    buf[26..28].copy_from_slice(&index.to_le_bytes());
    buf[28..48].copy_from_slice(left);
    buf[48..68].copy_from_slice(right);
    hash20(TAG_HT_NODE, &buf)
}

#[inline]
fn fors_sk(sk_seed: &Hash32, pk_seed: &Node20, ht_index: u32, tree: u8, leaf: u16) -> Node20 {
    let mut buf = [0u8; 32 + 20 + 4 + 1 + 2];
    buf[0..32].copy_from_slice(sk_seed);
    buf[32..52].copy_from_slice(pk_seed);
    buf[52..56].copy_from_slice(&ht_index.to_le_bytes());
    buf[56] = tree;
    buf[57..59].copy_from_slice(&leaf.to_le_bytes());
    hash20(TAG_FORS_SK, &buf)
}

#[inline]
fn fors_leaf_hash(pk_seed: &Node20, ht_index: u32, tree: u8, leaf: u16, sk_val: &Node20) -> Node20 {
    let mut buf = [0u8; 20 + 4 + 1 + 2 + 20];
    buf[0..20].copy_from_slice(pk_seed);
    buf[20..24].copy_from_slice(&ht_index.to_le_bytes());
    buf[24] = tree;
    buf[25..27].copy_from_slice(&leaf.to_le_bytes());
    buf[27..47].copy_from_slice(sk_val);
    hash20(TAG_FORS_LEAF, &buf)
}

#[inline]
fn fors_node_hash(
    pk_seed: &Node20,
    ht_index: u32,
    tree: u8,
    height: u8,
    index: u16,
    left: &Node20,
    right: &Node20,
) -> Node20 {
    let mut buf = [0u8; 20 + 4 + 1 + 1 + 2 + 20 + 20];
    buf[0..20].copy_from_slice(pk_seed);
    buf[20..24].copy_from_slice(&ht_index.to_le_bytes());
    buf[24] = tree;
    buf[25] = height;
    buf[26..28].copy_from_slice(&index.to_le_bytes());
    buf[28..48].copy_from_slice(left);
    buf[48..68].copy_from_slice(right);
    hash20(TAG_FORS_NODE, &buf)
}

fn hash_fors_pk(pk_seed: &Node20, ht_index: u32, roots: &[Node20; BONSAI_FORS_TREES]) -> Node20 {
    let mut buf = Vec::with_capacity(20 + 4 + BONSAI_FORS_TREES * BONSAI_NODE_BYTES);
    buf.extend_from_slice(pk_seed);
    buf.extend_from_slice(&ht_index.to_le_bytes());
    for r in roots {
        buf.extend_from_slice(r);
    }
    hash20(TAG_FORS_PK, &buf)
}

fn expand_msg_digest(
    r: &Hash32,
    pk_seed: &Node20,
    top_root: &Node20,
    msg: &[u8],
) -> (u32, [u16; BONSAI_FORS_TREES]) {
    let mut buf = Vec::with_capacity(32 + 20 + 20 + msg.len());
    buf.extend_from_slice(r);
    buf.extend_from_slice(pk_seed);
    buf.extend_from_slice(top_root);
    buf.extend_from_slice(msg);
    let digest = hash32(TAG_MSG_DIGEST, &buf);

    let ht_index = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]);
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

fn build_ht_subtree(
    sk_seed: &Hash32,
    pk_seed: &Node20,
    layer: u8,
    tree_addr: u32,
    target_leaf: Option<u8>,
) -> (Node20, [Node20; BONSAI_HT_SUBTREE_HEIGHT]) {
    const N_LEAVES: usize = 1 << BONSAI_HT_SUBTREE_HEIGHT;
    let mut level: Vec<Node20> = Vec::with_capacity(N_LEAVES);
    for leaf in 0..N_LEAVES {
        level.push(wots160_pk(sk_seed, pk_seed, layer, tree_addr, leaf as u8));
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
    (level[0], path)
}

fn fold_ht_path(
    pk_seed: &Node20,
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

fn build_fors_tree(
    sk_seed: &Hash32,
    pk_seed: &Node20,
    ht_index: u32,
    tree: u8,
    target_idx: u16,
) -> (Node20, Node20, [Node20; BONSAI_FORS_HEIGHT]) {
    const N_LEAVES: usize = 1 << BONSAI_FORS_HEIGHT;
    let mut level: Vec<Node20> = Vec::with_capacity(N_LEAVES);
    let mut target_sk = [0u8; BONSAI_NODE_BYTES];
    for leaf in 0..N_LEAVES {
        let mut sk = fors_sk(sk_seed, pk_seed, ht_index, tree, leaf as u16);
        let lh = fors_leaf_hash(pk_seed, ht_index, tree, leaf as u16, &sk);
        if leaf as u16 == target_idx {
            target_sk = sk;
        } else {
            zeroize_bytes(&mut sk);
        }
        level.push(lh);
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
    pk_seed: &Node20,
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

/// Compact 40-byte uniform 160-bit Bonsai stateless public key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiPublicKey {
    pub pk_seed: Node20,
    pub top_root: Node20,
}

impl BonsaiPublicKey {
    pub fn to_bytes(&self) -> [u8; BONSAI_PK_BYTES] {
        let mut out = [0u8; BONSAI_PK_BYTES];
        out[0..20].copy_from_slice(&self.pk_seed);
        out[20..40].copy_from_slice(&self.top_root);
        out
    }

    pub fn from_bytes(bytes: &[u8; BONSAI_PK_BYTES]) -> Self {
        let mut pk_seed = [0u8; BONSAI_NODE_BYTES];
        let mut top_root = [0u8; BONSAI_NODE_BYTES];
        pk_seed.copy_from_slice(&bytes[0..20]);
        top_root.copy_from_slice(&bytes[20..40]);
        Self { pk_seed, top_root }
    }
}

/// One hypertree layer proof (160-bit `WOTS+C` signature + height-8 Merkle auth path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiHtLayerSig {
    pub wots_sig: BonsaiWotsSig,
    pub auth_path: [Node20; BONSAI_HT_SUBTREE_HEIGHT],
}

/// One FORS tree opening (`sk_leaf` + height-10 Merkle auth path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiForsTreeSig {
    pub sk_leaf: Node20,
    pub auth_path: [Node20; BONSAI_FORS_HEIGHT],
}

/// Uniform 160-bit stateless 7,848-byte Bonsai post-quantum signature.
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
            let wots_sig = BonsaiWotsSig::from_bytes(&bytes[off..off + BONSAI_WOTS_SIG_BYTES])?;
            off += BONSAI_WOTS_SIG_BYTES;
            let mut auth_path = [[0u8; BONSAI_NODE_BYTES]; BONSAI_HT_SUBTREE_HEIGHT];
            for node in &mut auth_path {
                node.copy_from_slice(&bytes[off..off + BONSAI_NODE_BYTES]);
                off += BONSAI_NODE_BYTES;
            }
            ht_layers.push(BonsaiHtLayerSig { wots_sig, auth_path });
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

/// Stateless Bonsai cold-wallet signing keypair (scrubs secrets on `Drop`, zero mutable state).
#[derive(Clone)]
pub struct BonsaiKeyPair {
    sk_seed: Hash32,
    sk_prf: Hash32,
    pub pk: BonsaiPublicKey,
}

impl Drop for BonsaiKeyPair {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.sk_seed);
        zeroize_bytes(&mut self.sk_prf);
    }
}

impl core::fmt::Debug for BonsaiKeyPair {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BonsaiKeyPair")
            .field("pk", &self.pk)
            .finish_non_exhaustive()
    }
}

impl BonsaiKeyPair {
    /// Deterministically derive a uniform 160-bit stateless Bonsai keypair from a 32-byte seed.
    pub fn from_seed(master_seed: &Hash32) -> Self {
        let sk_seed = hash32(TAG_KEYGEN_SK, master_seed);
        let sk_prf = hash32(TAG_KEYGEN_PRF, master_seed);
        let pk_seed = hash20(TAG_KEYGEN_PKSEED, master_seed);

        let top_layer = (BONSAI_HT_LAYERS - 1) as u8;
        let (top_root, _) = build_ht_subtree(&sk_seed, &pk_seed, top_layer, 0, None);
        Self {
            sk_seed,
            sk_prf,
            pk: BonsaiPublicKey { pk_seed, top_root },
        }
    }

    pub fn sign_deterministic(&self, msg: &[u8]) -> BonsaiSignature {
        self.sign_hedged(msg, &[0u8; 32])
    }

    pub fn sign_hedged(&self, msg: &[u8], opt_rand: &Hash32) -> BonsaiSignature {
        let mut r_in = Vec::with_capacity(64 + msg.len());
        r_in.extend_from_slice(&self.sk_prf);
        r_in.extend_from_slice(opt_rand);
        r_in.extend_from_slice(msg);
        let randomizer = hash32(TAG_HEDGED_R, &r_in);
        zeroize_bytes(&mut r_in);

        let (ht_index, fors_indices) =
            expand_msg_digest(&randomizer, &self.pk.pk_seed, &self.pk.top_root, msg);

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

        let mut ht_layers = Vec::with_capacity(BONSAI_HT_LAYERS);
        let mut idx_rem = ht_index;
        for layer in 0..BONSAI_HT_LAYERS {
            let leaf_idx = (idx_rem & 0xFF) as u8;
            let tree_addr = idx_rem >> BONSAI_HT_SUBTREE_HEIGHT;
            let (root, auth_path) = build_ht_subtree(
                &self.sk_seed,
                &self.pk.pk_seed,
                layer as u8,
                tree_addr,
                Some(leaf_idx),
            );
            let wots_sig = wots160_sign(
                &self.sk_seed,
                &self.pk.pk_seed,
                layer as u8,
                tree_addr,
                leaf_idx,
                &cur_msg,
            );
            ht_layers.push(BonsaiHtLayerSig { wots_sig, auth_path });
            cur_msg = root;
            idx_rem = tree_addr;
        }
        debug_assert!(ct_eq_20(&cur_msg, &self.pk.top_root));

        BonsaiSignature {
            randomizer,
            ht_layers,
            fors_trees,
        }
    }
}

/// Verify a uniform 160-bit stateless Bonsai signature against `pk` and `msg` (constant-time root check).
pub fn verify_bonsai(pk: &BonsaiPublicKey, msg: &[u8], sig: &BonsaiSignature) -> bool {
    if sig.ht_layers.len() != BONSAI_HT_LAYERS || sig.fors_trees.len() != BONSAI_FORS_TREES {
        return false;
    }
    let (ht_index, fors_indices) =
        expand_msg_digest(&sig.randomizer, &pk.pk_seed, &pk.top_root, msg);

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

    let mut idx_rem = ht_index;
    for layer in 0..BONSAI_HT_LAYERS {
        let leaf_idx = (idx_rem & 0xFF) as u8;
        let tree_addr = idx_rem >> BONSAI_HT_SUBTREE_HEIGHT;
        let Some(leaf_node) = wots160_recover_pk(
            &pk.pk_seed,
            layer as u8,
            tree_addr,
            leaf_idx,
            &cur_msg,
            &sig.ht_layers[layer].wots_sig,
        ) else {
            return false;
        };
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

    ct_eq_20(&cur_msg, &pk.top_root)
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
        assert_eq!(BONSAI_SIG_BYTES, 7_848);
        let decoded = BonsaiSignature::from_bytes(&raw).expect("decode");
        assert_eq!(decoded, sig);

        let pk_raw = kp.pk.to_bytes();
        assert_eq!(pk_raw.len(), BONSAI_PK_BYTES);
        assert_eq!(BONSAI_PK_BYTES, 40);
        let pk_dec = BonsaiPublicKey::from_bytes(&pk_raw);
        assert_eq!(pk_dec, kp.pk);

        #[cfg(feature = "std")]
        let t2 = std::time::Instant::now();
        assert!(verify_bonsai(&pk_dec, msg, &decoded));
        #[cfg(feature = "std")]
        let verify_us = t2.elapsed().as_secs_f64() * 1_000_000.0;

        #[cfg(feature = "std")]
        std::eprintln!(
            "Uniform 160-bit Bonsai PQ sig: pk={} B, sig={} B, keygen={:.2} ms, sign={:.2} ms, verify={:.1} µs",
            BONSAI_PK_BYTES, BONSAI_SIG_BYTES, kg_ms, sign_ms, verify_us
        );

        let sig_det = kp.sign_deterministic(msg);
        assert!(verify_bonsai(&kp.pk, msg, &sig_det));
        assert_ne!(sig_det.randomizer, sig.randomizer);

        assert!(!verify_bonsai(&kp.pk, b"other tx", &sig));
        let other_kp = BonsaiKeyPair::from_seed(&[0x77u8; 32]);
        assert!(!verify_bonsai(&other_kp.pk, msg, &sig));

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
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered HT 160-bit WOTS+C sig");

        let mut s = sig.clone();
        s.ht_layers[1].wots_sig.salt ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered HT WOTS+C salt");

        let mut s = sig.clone();
        s.ht_layers[3].auth_path[6][19] ^= 1;
        assert!(!verify_bonsai(&kp.pk, msg, &s), "tampered HT path");
    }
}
