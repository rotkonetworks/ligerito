// src/batch.rs
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::{hash_leaf, hash_pair_contiguous, hash_siblings, CompleteMerkleTree, Hash, MerkleRoot};
use bytemuck::Pod;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Inline stack capacity for query/layer scratch buffers in batch opening & verification.
/// Standard Ligerito proofs open `<= 256` leaves, so common calls incur zero heap allocations.
const STACK_SCRATCH_CAP: usize = 256;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct BatchedMerkleProof {
    pub siblings: Vec<Hash>,
}

impl BatchedMerkleProof {
    pub fn size_of(&self) -> usize {
        self.siblings.len() * 32
    }
}

/// Tight upper-bound estimate of deduplicated sibling hashes for `num_queries` over `layers`.
#[inline]
fn estimated_sibling_capacity(num_queries: usize, layers: usize) -> usize {
    if num_queries == 0 || layers == 0 {
        return 0;
    }
    let q_bits = (usize::BITS - num_queries.leading_zeros() - 1) as usize;
    if layers <= q_bits {
        num_queries.saturating_mul(layers)
    } else {
        num_queries
            .saturating_mul(layers - q_bits)
            .saturating_add(1usize << q_bits)
    }
}

/// Hash `leaves` directly into `dst[..leaves.len()]`.
#[inline]
fn hash_leaves_into<T: Pod + Send + Sync>(leaves: &[T], dst: &mut [Hash]) {
    let n = leaves.len();
    debug_assert!(dst.len() >= n);
    #[cfg(feature = "parallel")]
    {
        if n >= 64 {
            dst[..n]
                .par_iter_mut()
                .zip(leaves.par_iter())
                .for_each(|(out, leaf)| {
                    *out = hash_leaf(leaf);
                });
            return;
        }
    }
    for (out, leaf) in dst[..n].iter_mut().zip(leaves.iter()) {
        *out = hash_leaf(leaf);
    }
}

/// Collect deduplicated siblings across `layers[0..num_layers]` using caller-provided scratch.
#[inline]
fn collect_siblings_layers(
    layers: &[Vec<Hash>],
    num_layers: usize,
    queries_buf: &mut [usize],
    mut queries_cnt: usize,
    siblings: &mut Vec<Hash>,
) {
    for layer in &layers[..num_layers] {
        queries_cnt = ith_layer(layer, queries_cnt, queries_buf, siblings);
    }
}

/// Create a batched proof for multiple queries (0-based indices)
pub fn prove_batch(tree: &CompleteMerkleTree, queries: &[usize]) -> BatchedMerkleProof {
    let depth = tree.get_depth();
    if depth == 0 || queries.is_empty() {
        return BatchedMerkleProof {
            siblings: Vec::new(),
        };
    }

    let mut siblings = Vec::with_capacity(estimated_sibling_capacity(queries.len(), depth));
    let n = queries.len();
    if n <= STACK_SCRATCH_CAP {
        let mut stack_buf = [0usize; STACK_SCRATCH_CAP];
        stack_buf[..n].copy_from_slice(queries);
        collect_siblings_layers(&tree.layers, depth, &mut stack_buf[..n], n, &mut siblings);
    } else {
        let mut queries_buff = queries.to_vec();
        collect_siblings_layers(&tree.layers, depth, &mut queries_buff, n, &mut siblings);
    }

    BatchedMerkleProof { siblings }
}

/// Fold `layer[..curr_cnt]` and `queries[..curr_cnt]` upward through `num_layers` using `siblings`.
#[inline]
fn fold_verify_layers(
    layer: &mut [Hash],
    queries: &mut [usize],
    mut curr_cnt: usize,
    num_layers: usize,
    siblings: &[Hash],
) -> Option<(usize, usize)> {
    let mut proof_cnt = 0;
    for _ in 0..num_layers {
        let (next_cnt, next_proof_cnt) =
            verify_ith_layer(layer, queries, curr_cnt, siblings, proof_cnt)?;
        curr_cnt = next_cnt;
        proof_cnt = next_proof_cnt;
    }
    Some((curr_cnt, proof_cnt))
}

/// Verify a batched proof (0-based strictly sorted, distinct, in-bounds indices).
///
/// Formally verified in `lean/VeilLigerito/LigeritoMerkle.lean`
/// (`ligerito_verifyBatch_sound` and `ligerito_verifyBatch_complete`).
pub fn verify_batch<T: Pod + Send + Sync>(
    root: &MerkleRoot,
    proof: &BatchedMerkleProof,
    depth: usize,
    leaves: &[T],
    leaf_indices: &[usize],
) -> bool {
    let Some(expected_root) = root.root else {
        return false;
    };

    if leaves.is_empty() || leaves.len() != leaf_indices.len() {
        return false;
    }

    let Some(num_leaves) = 1usize.checked_shl(depth as u32) else {
        return false;
    };

    // Enforce strictly ascending, in-bounds query indices (`0 <= q_0 < q_1 < ... < 2^depth`).
    // Once strictly ascending is verified, checking only the last index suffices for bounds.
    if leaf_indices.windows(2).any(|w| w[0] >= w[1])
        || *leaf_indices.last().unwrap() >= num_leaves
    {
        return false;
    }

    if depth == 0 {
        // Single-leaf tree: `num_leaves == 1`, so `leaf_indices == [0]`.
        if !proof.siblings.is_empty() {
            return false;
        }
        return hash_leaf(&leaves[0]) == expected_root;
    }

    let n = leaves.len();
    if n <= STACK_SCRATCH_CAP {
        let mut layer = [[0u8; 32]; STACK_SCRATCH_CAP];
        let mut queries = [0usize; STACK_SCRATCH_CAP];
        hash_leaves_into(leaves, &mut layer[..n]);
        queries[..n].copy_from_slice(leaf_indices);

        let Some((curr_cnt, proof_cnt)) =
            fold_verify_layers(&mut layer[..n], &mut queries[..n], n, depth, &proof.siblings)
        else {
            return false;
        };

        curr_cnt == 1
            && queries[0] == 0
            && proof_cnt == proof.siblings.len()
            && layer[0] == expected_root
    } else {
        let mut layer = vec![[0u8; 32]; n];
        hash_leaves_into(leaves, &mut layer);
        let mut queries = leaf_indices.to_vec();

        let Some((curr_cnt, proof_cnt)) =
            fold_verify_layers(&mut layer, &mut queries, n, depth, &proof.siblings)
        else {
            return false;
        };

        curr_cnt == 1
            && queries[0] == 0
            && proof_cnt == proof.siblings.len()
            && layer[0] == expected_root
    }
}

#[inline]
fn ith_layer(
    current_layer: &[Hash],
    queries_len: usize,
    queries: &mut [usize],
    proof: &mut Vec<Hash>,
) -> usize {
    let mut next_queries_len = 0;
    let mut i = 0;

    while i < queries_len {
        let query = queries[i];
        let sibling = query ^ 1;

        queries[next_queries_len] = query >> 1;
        next_queries_len += 1;

        if (query & 1) == 0 && i + 1 < queries_len && queries[i + 1] == sibling {
            i += 2;
        } else {
            proof.push(current_layer[sibling]);
            i += 1;
        }
    }

    next_queries_len
}

#[inline]
fn verify_ith_layer(
    layer: &mut [Hash],
    queries: &mut [usize],
    curr_cnt: usize,
    proof: &[Hash],
    mut proof_cnt: usize,
) -> Option<(usize, usize)> {
    let mut next_cnt = 0;
    let mut i = 0;

    while i < curr_cnt {
        let query = queries[i];
        let sibling = query ^ 1;

        queries[next_cnt] = query >> 1;

        if (query & 1) == 0 && i + 1 < curr_cnt && queries[i + 1] == sibling {
            layer[next_cnt] = hash_siblings(&layer[i], &layer[i + 1]);
            i += 2;
        } else {
            let pp = *proof.get(proof_cnt)?;
            proof_cnt += 1;
            layer[next_cnt] = if (query & 1) != 0 {
                hash_siblings(&pp, &layer[i])
            } else {
                hash_siblings(&layer[i], &pp)
            };
            i += 1;
        }
        next_cnt += 1;
    }

    Some((next_cnt, proof_cnt))
}

/// Capped batched Merkle proof: replaces the top `depth - cap_depth` layers of
/// deduplicated sibling hashes with the full cap layer (`2^(depth - cap_depth)` nodes).
///
/// The verifier folds opened leaves up through `cap_depth` layers using `siblings`,
/// verifies every surviving node matches `cap_nodes[idx]`, and then folds `cap_nodes`
/// upward `depth - cap_depth` layers to match `root`.
///
/// `cap_depth == depth` yields a single cap node (the root) and is equivalent to
/// [`BatchedMerkleProof`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct CappedBatchedMerkleProof {
    /// Layer index from the leaves (`0..=depth`). `depth` means cap at the root only.
    pub cap_depth: usize,
    /// Full slice of `2^(depth - cap_depth)` hashes at layer `cap_depth`, left to right.
    pub cap_nodes: Vec<Hash>,
    /// Deduplicated sibling hashes for layers `0..cap_depth`.
    pub siblings: Vec<Hash>,
}

impl CappedBatchedMerkleProof {
    pub fn size_of(&self) -> usize {
        (self.cap_nodes.len() + self.siblings.len()) * 32
    }
}

/// Pick the cap layer from the bottom (`0..=depth`) minimizing expected node count
/// `2^(depth - cap_depth) + siblings` for `num_queries` openings.
///
/// At `c` cap bits from the top (`cap_depth = depth - c`), `2^c` cap nodes replace
/// the top `c` layers of deduplicated siblings (at most `min(2^c, num_queries)` per layer).
pub fn optimal_cap_depth(depth: usize, num_queries: usize) -> usize {
    if depth == 0 || num_queries == 0 {
        return depth;
    }
    let c = (num_queries.next_power_of_two().trailing_zeros() as usize).min(depth);
    depth - c
}

/// Create a capped batched Merkle proof for strictly sorted, distinct 0-based `queries`.
pub fn prove_batch_with_cap(
    tree: &CompleteMerkleTree,
    queries: &[usize],
    cap_depth: usize,
) -> CappedBatchedMerkleProof {
    let depth = tree.get_depth();
    assert!(cap_depth <= depth, "cap_depth {cap_depth} exceeds tree depth {depth}");

    let cap_nodes = tree.layers[cap_depth].clone();
    if cap_depth == 0 || queries.is_empty() {
        return CappedBatchedMerkleProof {
            cap_depth,
            cap_nodes,
            siblings: Vec::new(),
        };
    }

    let mut siblings = Vec::with_capacity(estimated_sibling_capacity(queries.len(), cap_depth));
    let n = queries.len();
    if n <= STACK_SCRATCH_CAP {
        let mut stack_buf = [0usize; STACK_SCRATCH_CAP];
        stack_buf[..n].copy_from_slice(queries);
        collect_siblings_layers(&tree.layers, cap_depth, &mut stack_buf[..n], n, &mut siblings);
    } else {
        let mut queries_buff = queries.to_vec();
        collect_siblings_layers(&tree.layers, cap_depth, &mut queries_buff, n, &mut siblings);
    }

    CappedBatchedMerkleProof {
        cap_depth,
        cap_nodes,
        siblings,
    }
}

/// Fold a power-of-two `cap_nodes` layer upward in-place to its single root hash.
#[inline]
fn fold_cap_to_root(cap_nodes: &[Hash]) -> Hash {
    debug_assert!(!cap_nodes.is_empty() && cap_nodes.len().is_power_of_two());
    if cap_nodes.len() == 1 {
        return cap_nodes[0];
    }

    #[cfg(feature = "op-count")]
    crate::op_count::NODE.fetch_add(
        (cap_nodes.len() - 1) as u64,
        core::sync::atomic::Ordering::Relaxed,
    );

    let half = cap_nodes.len() >> 1;
    if half <= STACK_SCRATCH_CAP {
        let mut buf = [[0u8; 32]; STACK_SCRATCH_CAP];
        for (dst, pair) in buf[..half].iter_mut().zip(cap_nodes.chunks_exact(2)) {
            *dst = hash_pair_contiguous(pair);
        }
        let mut len = half;
        while len > 1 {
            let next_len = len >> 1;
            for j in 0..next_len {
                buf[j] = hash_pair_contiguous(&buf[2 * j..2 * j + 2]);
            }
            len = next_len;
        }
        buf[0]
    } else {
        let mut buf = Vec::with_capacity(half);
        for pair in cap_nodes.chunks_exact(2) {
            buf.push(hash_pair_contiguous(pair));
        }
        let mut len = half;
        while len > 1 {
            let next_len = len >> 1;
            for j in 0..next_len {
                buf[j] = hash_pair_contiguous(&buf[2 * j..2 * j + 2]);
            }
            len = next_len;
        }
        buf[0]
    }
}

/// Verify a [`CappedBatchedMerkleProof`] against `root`.
///
/// Enforces:
/// 1. `cap_depth <= depth` and `cap_nodes.len() == 2^(depth - cap_depth)`.
/// 2. `leaf_indices` are non-empty, strictly ascending, and in bounds (`< 2^depth`).
/// 3. All `siblings` are consumed to fold `leaves` through `cap_depth` layers,
///    and every resulting `(idx, hash)` equals `cap_nodes[idx]`.
/// 4. Folding `cap_nodes` upward `depth - cap_depth` layers reproduces `root`.
pub fn verify_batch_with_cap<T: Pod + Send + Sync>(
    root: &MerkleRoot,
    proof: &CappedBatchedMerkleProof,
    depth: usize,
    leaves: &[T],
    leaf_indices: &[usize],
) -> bool {
    let Some(expected_root) = root.root else {
        return false;
    };
    if proof.cap_depth > depth || leaves.is_empty() || leaves.len() != leaf_indices.len() {
        return false;
    }
    let Some(num_leaves) = 1usize.checked_shl(depth as u32) else {
        return false;
    };
    let cap_bits = depth - proof.cap_depth;
    let Some(expected_cap_len) = 1usize.checked_shl(cap_bits as u32) else {
        return false;
    };
    if proof.cap_nodes.len() != expected_cap_len {
        return false;
    }
    if leaf_indices.windows(2).any(|w| w[0] >= w[1])
        || *leaf_indices.last().unwrap() >= num_leaves
    {
        return false;
    }

    let n = leaves.len();
    let cap_matches = if n <= STACK_SCRATCH_CAP {
        let mut layer = [[0u8; 32]; STACK_SCRATCH_CAP];
        let mut queries = [0usize; STACK_SCRATCH_CAP];
        hash_leaves_into(leaves, &mut layer[..n]);
        queries[..n].copy_from_slice(leaf_indices);

        let Some((curr_cnt, proof_cnt)) = fold_verify_layers(
            &mut layer[..n],
            &mut queries[..n],
            n,
            proof.cap_depth,
            &proof.siblings,
        ) else {
            return false;
        };

        if proof_cnt != proof.siblings.len() {
            return false;
        }

        (0..curr_cnt).all(|i| {
            proof
                .cap_nodes
                .get(queries[i])
                .is_some_and(|cap_hash| layer[i] == *cap_hash)
        })
    } else {
        let mut layer = vec![[0u8; 32]; n];
        hash_leaves_into(leaves, &mut layer);
        let mut queries = leaf_indices.to_vec();

        let Some((curr_cnt, proof_cnt)) = fold_verify_layers(
            &mut layer,
            &mut queries,
            n,
            proof.cap_depth,
            &proof.siblings,
        ) else {
            return false;
        };

        if proof_cnt != proof.siblings.len() {
            return false;
        }

        (0..curr_cnt).all(|i| {
            proof
                .cap_nodes
                .get(queries[i])
                .is_some_and(|cap_hash| layer[i] == *cap_hash)
        })
    };

    if !cap_matches {
        return false;
    }

    // Fold the full cap layer upward in-place to confirm it commits to `expected_root`.
    fold_cap_to_root(&proof.cap_nodes) == expected_root
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_merkle_tree;

    #[test]
    fn test_capped_batch_all_depths_and_tamper_rejection() {
        let leaves: Vec<u64> = (0..64).map(|i| i * 17 + 3).collect();
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();
        let depth = tree.get_depth();
        assert_eq!(depth, 6);

        let indices = vec![0usize, 1, 5, 19, 32, 33, 62];
        let opened: Vec<u64> = indices.iter().map(|&i| leaves[i]).collect();

        for cap_depth in 0..=depth {
            let proof = prove_batch_with_cap(&tree, &indices, cap_depth);
            assert_eq!(proof.cap_nodes.len(), 1usize << (depth - cap_depth));
            assert!(
                verify_batch_with_cap(&root, &proof, depth, &opened, &indices),
                "valid proof failed at cap_depth={cap_depth}"
            );

            // Tampered cap node must fail.
            let mut bad_cap = proof.clone();
            bad_cap.cap_nodes[0][0] ^= 1;
            assert!(!verify_batch_with_cap(&root, &bad_cap, depth, &opened, &indices));

            // Tampered sibling (when present) must fail.
            if !proof.siblings.is_empty() {
                let mut bad_sib = proof.clone();
                bad_sib.siblings[0][0] ^= 1;
                assert!(!verify_batch_with_cap(&root, &bad_sib, depth, &opened, &indices));

                let mut extra_sib = proof.clone();
                extra_sib.siblings.push([0u8; 32]);
                assert!(!verify_batch_with_cap(&root, &extra_sib, depth, &opened, &indices));
            }

            // Tampered leaf must fail.
            let mut bad_leaves = opened.clone();
            bad_leaves[0] ^= 1;
            assert!(!verify_batch_with_cap(&root, &proof, depth, &bad_leaves, &indices));

            // Wrong cap_depth must fail.
            if cap_depth < depth {
                let mut wrong_depth = proof.clone();
                wrong_depth.cap_depth += 1;
                assert!(!verify_batch_with_cap(&root, &wrong_depth, depth, &opened, &indices));
            }
        }

        // Unsorted, duplicate, and out-of-bounds indices must fail.
        let p = prove_batch_with_cap(&tree, &indices, optimal_cap_depth(depth, indices.len()));
        let mut unsorted = indices.clone();
        unsorted.swap(0, 1);
        assert!(!verify_batch_with_cap(&root, &p, depth, &opened, &unsorted));
        let mut dup = indices.clone();
        dup[1] = dup[0];
        assert!(!verify_batch_with_cap(&root, &p, depth, &opened, &dup));
        let mut oob = indices.clone();
        *oob.last_mut().unwrap() = 64;
        assert!(!verify_batch_with_cap(&root, &p, depth, &opened, &oob));
    }

    #[test]
    fn test_optimal_cap_depth_bounds() {
        assert_eq!(optimal_cap_depth(16, 0), 16);
        assert_eq!(optimal_cap_depth(16, 1), 16);
        assert_eq!(optimal_cap_depth(16, 64), 10);
        assert_eq!(optimal_cap_depth(16, 128), 9);
        assert_eq!(optimal_cap_depth(4, 1024), 0);
    }
}
