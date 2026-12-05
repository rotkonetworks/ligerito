//! Domain-separated 1-compression BLAKE3 Merkle tree and deduplicated multi-proofs
//! accelerated with 16-way AVX-512 / 8-way AVX2 / 8-way NEON batching (including
//! batched leaf & internal-level verification!).

use alloc::vec::Vec;

use crate::blake3::{
    BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_PARENT, Hash, compress8_cv, compress16_cv,
    hash_parent, hash_pk_leaf, hash_sig_leaf,
};
use crate::ntt::{F128, f128_to_le_bytes};

/// Build a flat BLAKE3 Merkle tree for the 1-lane `pk` codeword `c_pk` (length `N`, power of 2).
/// `tree` must have length `2 * N - 1`. Returns the 32-byte Merkle root.
pub fn build_pk_tree(c_pk: &[F128], tree: &mut [Hash]) -> Hash {
    let n = c_pk.len();
    debug_assert!(n.is_power_of_two() && n >= 8);
    debug_assert_eq!(tree.len(), 2 * n - 1);

    let mut i = 0usize;
    if n >= 16 {
        let mut blocks = [[0u32; 16]; 16];
        let mut counters = [0u64; 16];
        let mut out = [[0u8; 32]; 16];
        while i + 16 <= n {
            for j in 0..16 {
                let b = f128_to_le_bytes(c_pk[i + j]);
                blocks[j][0] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                blocks[j][1] = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                blocks[j][2] = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
                blocks[j][3] = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
                for w in 4..16 {
                    blocks[j][w] = 0;
                }
                counters[j] = (i + j) as u64;
            }
            compress16_cv(
                &BLAKE3_IV,
                &blocks,
                &counters,
                16,
                FLAG_CHUNK_START | FLAG_CHUNK_END,
                &mut out,
            );
            tree[i..i + 16].copy_from_slice(&out);
            i += 16;
        }
    }
    while i < n {
        tree[i] = hash_pk_leaf(i as u64, &f128_to_le_bytes(c_pk[i]));
        i += 1;
    }

    build_internal_levels(tree, n)
}

/// Build a flat BLAKE3 Merkle tree for the 2-lane interleaved `sig` codewords `(c_rev, c_mask)`.
/// `tree` must have length `2 * N - 1`. Returns the 32-byte Merkle root.
pub fn build_sig_tree(c_rev: &[F128], c_mask: &[F128], tree: &mut [Hash]) -> Hash {
    let n = c_rev.len();
    debug_assert_eq!(c_mask.len(), n);
    debug_assert!(n.is_power_of_two() && n >= 8);
    debug_assert_eq!(tree.len(), 2 * n - 1);

    let mut i = 0usize;
    if n >= 16 {
        let mut blocks = [[0u32; 16]; 16];
        let mut counters = [0u64; 16];
        let mut out = [[0u8; 32]; 16];
        while i + 16 <= n {
            for j in 0..16 {
                let rb = f128_to_le_bytes(c_rev[i + j]);
                let mb = f128_to_le_bytes(c_mask[i + j]);
                blocks[j][0] = u32::from_le_bytes([rb[0], rb[1], rb[2], rb[3]]);
                blocks[j][1] = u32::from_le_bytes([rb[4], rb[5], rb[6], rb[7]]);
                blocks[j][2] = u32::from_le_bytes([rb[8], rb[9], rb[10], rb[11]]);
                blocks[j][3] = u32::from_le_bytes([rb[12], rb[13], rb[14], rb[15]]);
                blocks[j][4] = u32::from_le_bytes([mb[0], mb[1], mb[2], mb[3]]);
                blocks[j][5] = u32::from_le_bytes([mb[4], mb[5], mb[6], mb[7]]);
                blocks[j][6] = u32::from_le_bytes([mb[8], mb[9], mb[10], mb[11]]);
                blocks[j][7] = u32::from_le_bytes([mb[12], mb[13], mb[14], mb[15]]);
                for w in 8..16 {
                    blocks[j][w] = 0;
                }
                counters[j] = (1u64 << 63) | ((i + j) as u64);
            }
            compress16_cv(
                &BLAKE3_IV,
                &blocks,
                &counters,
                32,
                FLAG_CHUNK_START | FLAG_CHUNK_END,
                &mut out,
            );
            tree[i..i + 16].copy_from_slice(&out);
            i += 16;
        }
    }
    while i < n {
        tree[i] = hash_sig_leaf(
            i as u64,
            &f128_to_le_bytes(c_rev[i]),
            &f128_to_le_bytes(c_mask[i]),
        );
        i += 1;
    }

    build_internal_levels(tree, n)
}

/// Build internal Merkle levels in place from leaf hashes in `tree[..n]` using 16-way / 8-way SIMD.
fn build_internal_levels(tree: &mut [Hash], n: usize) -> Hash {
    let mut read_start = 0usize;
    let mut read_len = n;
    let mut blocks16 = [[0u32; 16]; 16];
    let zeros16 = [0u64; 16];
    let mut out16 = [[0u8; 32]; 16];
    let mut blocks8 = [[0u32; 16]; 8];
    let zeros8 = [0u64; 8];
    let mut out8 = [[0u8; 32]; 8];

    while read_len > 1 {
        let next_len = read_len >> 1;
        let (read_slice, rest) = tree[read_start..].split_at_mut(read_len);
        let write_slice = &mut rest[..next_len];

        let mut p = 0usize;
        while p + 16 <= next_len {
            for j in 0..16 {
                let left = &read_slice[2 * (p + j)];
                let right = &read_slice[2 * (p + j) + 1];
                for w in 0..8 {
                    let o = w * 4;
                    blocks16[j][w] =
                        u32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]]);
                    blocks16[j][8 + w] =
                        u32::from_le_bytes([right[o], right[o + 1], right[o + 2], right[o + 3]]);
                }
            }
            compress16_cv(&BLAKE3_IV, &blocks16, &zeros16, 64, FLAG_PARENT, &mut out16);
            write_slice[p..p + 16].copy_from_slice(&out16);
            p += 16;
        }
        while p + 8 <= next_len {
            for j in 0..8 {
                let left = &read_slice[2 * (p + j)];
                let right = &read_slice[2 * (p + j) + 1];
                for w in 0..8 {
                    let o = w * 4;
                    blocks8[j][w] =
                        u32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]]);
                    blocks8[j][8 + w] =
                        u32::from_le_bytes([right[o], right[o + 1], right[o + 2], right[o + 3]]);
                }
            }
            compress8_cv(&BLAKE3_IV, &blocks8, &zeros8, 64, FLAG_PARENT, &mut out8);
            write_slice[p..p + 8].copy_from_slice(&out8);
            p += 8;
        }
        while p < next_len {
            write_slice[p] = hash_parent(&read_slice[2 * p], &read_slice[2 * p + 1]);
            p += 1;
        }

        read_start += read_len;
        read_len = next_len;
    }

    tree[tree.len() - 1]
}

/// Generate a deduplicated batch Merkle multi-proof for strictly sorted unique leaf indices.
pub fn open_multi(
    tree: &[Hash],
    num_leaves: usize,
    sorted_indices: &[usize],
    siblings_out: &mut Vec<Hash>,
    cur_scratch: &mut Vec<usize>,
    next_scratch: &mut Vec<usize>,
) {
    debug_assert!(num_leaves.is_power_of_two());
    debug_assert_eq!(tree.len(), 2 * num_leaves - 1);
    siblings_out.clear();
    if sorted_indices.is_empty() {
        return;
    }

    cur_scratch.clear();
    cur_scratch.extend_from_slice(sorted_indices);

    let mut level_start = 0usize;
    let mut level_len = num_leaves;

    while level_len > 1 {
        next_scratch.clear();
        let mut i = 0usize;
        let len = cur_scratch.len();
        while i < len {
            let idx = cur_scratch[i];
            if (idx & 1) == 0 && i + 1 < len && cur_scratch[i + 1] == (idx | 1) {
                next_scratch.push(idx >> 1);
                i += 2;
            } else {
                siblings_out.push(tree[level_start + (idx ^ 1)]);
                next_scratch.push(idx >> 1);
                i += 1;
            }
        }
        core::mem::swap(cur_scratch, next_scratch);
        level_start += level_len;
        level_len >>= 1;
    }
}

/// Verify a deduplicated batch Merkle multi-proof using SIMD-batched per-level parent hashing.
///
/// Exact mirror of `Merkle.verifyMulti` in `lean/VeilLigerito/MerkleVerify.lean`.
/// Rejects if sibling hashes are missing, unused (trailing), or do not reconstruct `expected_root`.
#[allow(clippy::too_many_arguments)]
pub fn verify_multi(
    expected_root: &Hash,
    num_leaves: usize,
    sorted_indices: &[usize],
    leaf_hashes: &[Hash],
    siblings: &[Hash],
    cur_idx: &mut Vec<usize>,
    cur_hash: &mut Vec<Hash>,
    next_idx: &mut Vec<usize>,
    next_hash: &mut Vec<Hash>,
) -> bool {
    if sorted_indices.is_empty() || sorted_indices.len() != leaf_hashes.len() {
        return false;
    }
    if !num_leaves.is_power_of_two() {
        return false;
    }

    cur_idx.clear();
    cur_idx.extend_from_slice(sorted_indices);
    cur_hash.clear();
    cur_hash.extend_from_slice(leaf_hashes);

    let mut sib_cursor = 0usize;
    let mut level_len = num_leaves;

    // Reusable stack batch buffers for 16-way / 8-way parent hashing inside each level.
    let mut blocks16 = [[0u32; 16]; 16];
    let zeros16 = [0u64; 16];
    let mut out16 = [[0u8; 32]; 16];

    #[inline(always)]
    fn pack_pair(dst: &mut [u32; 16], left: &Hash, right: &Hash) {
        for w in 0..8 {
            let o = w * 4;
            dst[w] = u32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]]);
            dst[8 + w] = u32::from_le_bytes([right[o], right[o + 1], right[o + 2], right[o + 3]]);
        }
    }

    while level_len > 1 {
        next_idx.clear();
        next_hash.clear();
        let mut batch_cnt = 0usize;

        let mut i = 0usize;
        let len = cur_idx.len();

        while i < len {
            let idx = cur_idx[i];
            if (idx & 1) == 0 && i + 1 < len && cur_idx[i + 1] == (idx | 1) {
                pack_pair(&mut blocks16[batch_cnt], &cur_hash[i], &cur_hash[i + 1]);
                next_idx.push(idx >> 1);
                batch_cnt += 1;
                i += 2;
            } else {
                if sib_cursor >= siblings.len() {
                    return false;
                }
                let sib = &siblings[sib_cursor];
                sib_cursor += 1;
                if (idx & 1) == 0 {
                    pack_pair(&mut blocks16[batch_cnt], &cur_hash[i], sib);
                } else {
                    pack_pair(&mut blocks16[batch_cnt], sib, &cur_hash[i]);
                }
                next_idx.push(idx >> 1);
                batch_cnt += 1;
                i += 1;
            }

            if batch_cnt == 16 {
                compress16_cv(&BLAKE3_IV, &blocks16, &zeros16, 64, FLAG_PARENT, &mut out16);
                next_hash.extend_from_slice(&out16);
                batch_cnt = 0;
            }
        }

        // Flush remaining `< 16` parent compressions (using 8-way SIMD when >= 8).
        let mut rem_start = 0usize;
        if batch_cnt >= 8 {
            let b8: &[[u32; 16]; 8] = blocks16[0..8].try_into().unwrap();
            let zeros8 = [0u64; 8];
            let mut out8 = [[0u8; 32]; 8];
            compress8_cv(&BLAKE3_IV, b8, &zeros8, 64, FLAG_PARENT, &mut out8);
            next_hash.extend_from_slice(&out8);
            rem_start = 8;
        }
        for j in rem_start..batch_cnt {
            let st = crate::blake3::compress(&BLAKE3_IV, &blocks16[j], 0, 64, FLAG_PARENT);
            next_hash.push(crate::blake3::le_bytes_from_words_8(&[
                st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7],
            ]));
        }
        let _ = batch_cnt;

        core::mem::swap(cur_idx, next_idx);
        core::mem::swap(cur_hash, next_hash);
        level_len >>= 1;
    }

    sib_cursor == siblings.len() && cur_hash.len() == 1 && &cur_hash[0] == expected_root
}
