//! Domain-separated 1-compression BLAKE3 Merkle tree and deduplicated multi-proofs.
//!
//! Flat bottom-up layout (matching Flock's `flock-merkle`):
//! - `[0 .. N)` stores the `N` leaf hashes.
//! - `[N .. N + N/2)` stores the first internal level, etc.
//! - `[2*N - 2]` is the 32-byte Merkle root.
//!
//! All tree construction and multi-proof operations write into caller-supplied slices
//! or scratch vectors for minimal/zero allocations on hot paths.

use alloc::vec::Vec;

use super::blake3::{
    BLAKE3_IV, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_PARENT, Hash, compress8_cv,
    hash_24lane_leaf, hash_24lane_leaves8, hash_parent, hash_pk_leaf, hash_sig_leaf,
};
use super::field::F128;

/// Build a flat BLAKE3 Merkle tree for the 1-lane `pk` codeword `c_pk` (length `N`, power of 2).
/// `tree` must have length `2 * N - 1`. Returns the 32-byte Merkle root.
pub fn build_pk_tree(c_pk: &[F128], tree: &mut [Hash]) -> Hash {
    let n = c_pk.len();
    debug_assert!(n.is_power_of_two() && n >= 8);
    debug_assert_eq!(tree.len(), 2 * n - 1);

    // 1. Hash leaves in 8-way NEON batches.
    let mut blocks = [[0u32; 16]; 8];
    let mut counters = [0u64; 8];
    let mut out = [[0u8; 32]; 8];
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            let b = c_pk[i + j].to_le_bytes();
            blocks[j][0] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            blocks[j][1] = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            blocks[j][2] = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
            blocks[j][3] = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
            for w in 4..16 {
                blocks[j][w] = 0;
            }
            counters[j] = (i + j) as u64;
        }
        compress8_cv(
            &BLAKE3_IV,
            &blocks,
            &counters,
            16,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
            &mut out,
        );
        tree[i..i + 8].copy_from_slice(&out);
        i += 8;
    }
    while i < n {
        tree[i] = hash_pk_leaf(i as u64, &c_pk[i].to_le_bytes());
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

    let mut blocks = [[0u32; 16]; 8];
    let mut counters = [0u64; 8];
    let mut out = [[0u8; 32]; 8];
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            let rb = c_rev[i + j].to_le_bytes();
            let mb = c_mask[i + j].to_le_bytes();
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
        compress8_cv(
            &BLAKE3_IV,
            &blocks,
            &counters,
            32,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
            &mut out,
        );
        tree[i..i + 8].copy_from_slice(&out);
        i += 8;
    }
    while i < n {
        tree[i] = hash_sig_leaf(
            i as u64,
            &c_rev[i].to_le_bytes(),
            &c_mask[i].to_le_bytes(),
        );
        i += 1;
    }

    build_internal_levels(tree, n)
}

/// Hash a single 24-lane column of `F128` elements at position `leaf_idx`.
#[inline]
pub fn hash_column_24(leaf_idx: u64, col: &[F128; 24]) -> Hash {
    let mut blocks = [[0u32; 16]; 6];
    for b in 0..6usize {
        for lane_in_blk in 0..4usize {
            let elem = col[b * 4 + lane_in_blk];
            let base = lane_in_blk * 4;
            blocks[b][base] = elem.lo as u32;
            blocks[b][base + 1] = (elem.lo >> 32) as u32;
            blocks[b][base + 2] = elem.hi as u32;
            blocks[b][base + 3] = (elem.hi >> 32) as u32;
        }
    }
    hash_24lane_leaf(leaf_idx, &blocks)
}

/// Build a flat BLAKE3 Merkle tree over 24 row-major codewords `rows[24][N]` (`N` power of 2 >= 8).
/// Uses 8-way interleaved ARM64 NEON for both the 6-block leaf hashes and internal nodes.
pub fn build_24lane_tree(rows: &[&[F128]; 24], tree: &mut [Hash]) -> Hash {
    let n = rows[0].len();
    debug_assert!(n.is_power_of_two() && n >= 8);
    debug_assert_eq!(tree.len(), 2 * n - 1);

    let mut i = 0usize;

    // 16 columns at a time through the shared AVX-512 / AVX2 chunk kernel (same leaf hash).
    // x86 only: on aarch64 upstream's 8-way NEON leaf loop below is the fast path.
    #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
    {
        let mut blocks16 = [[[0u32; 16]; 16]; 6];
        let mut counters16 = [0u64; 16];
        let mut out16 = [[0u8; 32]; 16];
        while i + 16 <= n {
            for (j, c) in counters16.iter_mut().enumerate() {
                *c = (i + j) as u64;
            }
            // Row-major gather: the 24 rows are `N · 16 B` apart (same L1 set for N = 8192), so
            // read each row's 16 contiguous elements in one pass instead of column by column.
            for (r, row) in rows.iter().enumerate() {
                let (b, base) = (r / 4, (r % 4) * 4);
                for (j, elem) in row[i..i + 16].iter().enumerate() {
                    blocks16[b][j][base] = elem.lo as u32;
                    blocks16[b][j][base + 1] = (elem.lo >> 32) as u32;
                    blocks16[b][j][base + 2] = elem.hi as u32;
                    blocks16[b][j][base + 3] = (elem.hi >> 32) as u32;
                }
            }
            crate::blake3::hash_chunks16(&blocks16, &counters16, &mut out16);
            tree[i..i + 16].copy_from_slice(&out16);
            i += 16;
        }
    }

    let mut blocks = [[[0u32; 16]; 8]; 6];
    let mut counters = [0u64; 8];
    let mut out = [[0u8; 32]; 8];

    while i + 8 <= n {
        for j in 0..8usize {
            let col_idx = i + j;
            counters[j] = col_idx as u64;
            for b in 0..6usize {
                for lane_in_blk in 0..4usize {
                    let elem = rows[b * 4 + lane_in_blk][col_idx];
                    let base = lane_in_blk * 4;
                    blocks[b][j][base] = elem.lo as u32;
                    blocks[b][j][base + 1] = (elem.lo >> 32) as u32;
                    blocks[b][j][base + 2] = elem.hi as u32;
                    blocks[b][j][base + 3] = (elem.hi >> 32) as u32;
                }
            }
        }
        hash_24lane_leaves8(&blocks, &counters, &mut out);
        tree[i..i + 8].copy_from_slice(&out);
        i += 8;
    }

    build_internal_levels(tree, n)
}

/// Build internal Merkle levels in place from already-computed leaf hashes in `tree[..n]`.
fn build_internal_levels(tree: &mut [Hash], n: usize) -> Hash {
    let mut read_start = 0usize;
    let mut read_len = n;
    let mut blocks = [[0u32; 16]; 8];
    let zeros = [0u64; 8];
    let mut out = [[0u8; 32]; 8];

    while read_len > 1 {
        let next_len = read_len >> 1;
        let (read_slice, rest) = tree[read_start..].split_at_mut(read_len);
        let write_slice = &mut rest[..next_len];

        let mut p = 0;
        #[cfg(feature = "hardware-accel")]
        {
            let mut blocks16 = [[0u32; 16]; 16];
            let mut out16 = [[0u8; 32]; 16];
            while p + 16 <= next_len {
                for j in 0..16 {
                    let left = &read_slice[2 * (p + j)];
                    let right = &read_slice[2 * (p + j) + 1];
                    for w in 0..8 {
                        let o = w * 4;
                        blocks16[j][w] =
                            u32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]]);
                        blocks16[j][8 + w] = u32::from_le_bytes([
                            right[o],
                            right[o + 1],
                            right[o + 2],
                            right[o + 3],
                        ]);
                    }
                }
                crate::blake3::compress16_cv(&BLAKE3_IV, &blocks16, &[0u64; 16], 64, FLAG_PARENT, &mut out16);
                write_slice[p..p + 16].copy_from_slice(&out16);
                p += 16;
            }
        }
        while p + 8 <= next_len {
            for j in 0..8 {
                let left = &read_slice[2 * (p + j)];
                let right = &read_slice[2 * (p + j) + 1];
                for w in 0..8 {
                    let o = w * 4;
                    blocks[j][w] =
                        u32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]]);
                    blocks[j][8 + w] =
                        u32::from_le_bytes([right[o], right[o + 1], right[o + 2], right[o + 3]]);
                }
            }
            compress8_cv(&BLAKE3_IV, &blocks, &zeros, 64, FLAG_PARENT, &mut out);
            write_slice[p..p + 8].copy_from_slice(&out);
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

/// Generate a deduplicated batch Merkle multi-proof for strictly sorted unique leaf indices
/// `sorted_indices` into a tree of `num_leaves` leaves. Appends minimal required sibling hashes
/// into `siblings_out`.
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
                // Both children are already active — no sibling needed!
                next_scratch.push(idx >> 1);
                i += 2;
            } else {
                // Missing sibling — emit it.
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

/// Verify a deduplicated batch Merkle multi-proof for strictly sorted unique leaf indices
/// `sorted_indices` and corresponding pre-computed `leaf_hashes` against `expected_root`.
///
/// Rejects if sibling hashes are missing, unused (trailing), or do not reconstruct `expected_root`.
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

    while level_len > 1 {
        next_idx.clear();
        next_hash.clear();
        let mut i = 0usize;
        let len = cur_idx.len();

        while i < len {
            let idx = cur_idx[i];
            if (idx & 1) == 0 && i + 1 < len && cur_idx[i + 1] == (idx | 1) {
                let parent = hash_parent(&cur_hash[i], &cur_hash[i + 1]);
                next_idx.push(idx >> 1);
                next_hash.push(parent);
                i += 2;
            } else {
                if sib_cursor >= siblings.len() {
                    return false;
                }
                let sib = &siblings[sib_cursor];
                sib_cursor += 1;
                let parent = if (idx & 1) == 0 {
                    hash_parent(&cur_hash[i], sib)
                } else {
                    hash_parent(sib, &cur_hash[i])
                };
                next_idx.push(idx >> 1);
                next_hash.push(parent);
                i += 1;
            }
        }

        core::mem::swap(cur_idx, next_idx);
        core::mem::swap(cur_hash, next_hash);
        level_len >>= 1;
    }

    sib_cursor == siblings.len() && cur_hash.len() == 1 && &cur_hash[0] == expected_root
}
