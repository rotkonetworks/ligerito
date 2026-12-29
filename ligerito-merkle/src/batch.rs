// src/batch.rs
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::{hash_leaf, hash_siblings, CompleteMerkleTree, Hash, MerkleRoot};
use bytemuck::Pod;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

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

/// Create a batched proof for multiple queries (0-based indices)
pub fn prove_batch(tree: &CompleteMerkleTree, queries: &[usize]) -> BatchedMerkleProof {
    let mut siblings = Vec::new();
    let depth = tree.get_depth();

    if depth == 0 || queries.is_empty() {
        return BatchedMerkleProof { siblings };
    }

    // Work with 0-based indices directly
    let mut queries_buff = queries.to_vec();
    let mut queries_cnt = queries_buff.len();

    // Process each layer
    for layer_idx in 0..depth {
        queries_cnt = ith_layer(
            &tree.layers[layer_idx],
            queries_cnt,
            &mut queries_buff,
            &mut siblings,
        );
    }

    BatchedMerkleProof { siblings }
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
    if leaf_indices.iter().any(|&idx| idx >= num_leaves) {
        return false;
    }
    if leaf_indices.windows(2).any(|w| w[0] >= w[1]) {
        return false;
    }

    if depth == 0 {
        // Single-leaf tree: `num_leaves == 1`, so `leaf_indices == [0]`.
        if !proof.siblings.is_empty() {
            return false;
        }
        return hash_leaf(&leaves[0]) == expected_root;
    }

    // Hash leaves (parallel when feature is enabled)
    let mut layer: Vec<Hash> = {
        #[cfg(feature = "parallel")]
        {
            leaves.par_iter().map(hash_leaf).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            leaves.iter().map(hash_leaf).collect()
        }
    };

    // Work with 0-based indices directly
    let mut queries = leaf_indices.to_vec();

    let mut curr_cnt = queries.len();
    let mut proof_cnt = 0;

    // Process each layer
    for _ in 0..depth {
        let Some((next_cnt, next_proof_cnt)) = verify_ith_layer(
            &mut layer,
            &mut queries,
            curr_cnt,
            &proof.siblings,
            proof_cnt,
        ) else {
            return false;
        };

        curr_cnt = next_cnt;
        proof_cnt = next_proof_cnt;
    }

    // Check that we consumed all siblings, arrived at root index 0, and matched the root hash.
    curr_cnt == 1
        && queries[0] == 0
        && proof_cnt == proof.siblings.len()
        && layer[0] == expected_root
}

fn ith_layer(
    current_layer: &[Hash],
    queries_len: usize,
    queries: &mut Vec<usize>,
    proof: &mut Vec<Hash>,
) -> usize {
    let mut next_queries_len = 0;
    let mut i = 0;

    while i < queries_len {
        let query = queries[i];
        let sibling = query ^ 1;

        queries[next_queries_len] = query >> 1;
        next_queries_len += 1;

        if i == queries_len - 1 {
            proof.push(current_layer[sibling]);
            break;
        }

        if !query.is_multiple_of(2) {
            proof.push(current_layer[sibling]);
            i += 1;
        } else if queries[i + 1] != sibling {
            proof.push(current_layer[sibling]);
            i += 1;
        } else {
            i += 2;
        }
    }

    next_queries_len
}

fn verify_ith_layer(
    layer: &mut Vec<Hash>,
    queries: &mut Vec<usize>,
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
        next_cnt += 1;

        if i == curr_cnt - 1 {
            let pp = *proof.get(proof_cnt)?;
            proof_cnt += 1;
            layer[next_cnt - 1] = if !query.is_multiple_of(2) {
                hash_siblings(&pp, &layer[i])
            } else {
                hash_siblings(&layer[i], &pp)
            };
            break;
        }

        if !query.is_multiple_of(2) {
            let pp = *proof.get(proof_cnt)?;
            proof_cnt += 1;
            layer[next_cnt - 1] = hash_siblings(&pp, &layer[i]);
            i += 1;
        } else if queries[i + 1] != sibling {
            let pp = *proof.get(proof_cnt)?;
            proof_cnt += 1;
            layer[next_cnt - 1] = hash_siblings(&layer[i], &pp);
            i += 1;
        } else {
            layer[next_cnt - 1] = hash_siblings(&layer[i], &layer[i + 1]);
            i += 2;
        }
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
    let mut siblings = Vec::new();
    if cap_depth == 0 || queries.is_empty() {
        return CappedBatchedMerkleProof {
            cap_depth,
            cap_nodes,
            siblings,
        };
    }

    let mut queries_buff = queries.to_vec();
    let mut queries_cnt = queries_buff.len();
    for layer_idx in 0..cap_depth {
        queries_cnt = ith_layer(
            &tree.layers[layer_idx],
            queries_cnt,
            &mut queries_buff,
            &mut siblings,
        );
    }

    CappedBatchedMerkleProof {
        cap_depth,
        cap_nodes,
        siblings,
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
    if leaf_indices.iter().any(|&idx| idx >= num_leaves) {
        return false;
    }
    if leaf_indices.windows(2).any(|w| w[0] >= w[1]) {
        return false;
    }

    // Hash opened leaves.
    let mut layer: Vec<Hash> = {
        #[cfg(feature = "parallel")]
        {
            leaves.par_iter().map(hash_leaf).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            leaves.iter().map(hash_leaf).collect()
        }
    };

    // Fold opened leaves through `cap_depth` layers using deduplicated siblings.
    let mut queries = leaf_indices.to_vec();
    let mut curr_cnt = queries.len();
    let mut proof_cnt = 0;
    for _ in 0..proof.cap_depth {
        let Some((next_cnt, next_proof_cnt)) = verify_ith_layer(
            &mut layer,
            &mut queries,
            curr_cnt,
            &proof.siblings,
            proof_cnt,
        ) else {
            return false;
        };
        curr_cnt = next_cnt;
        proof_cnt = next_proof_cnt;
    }

    if proof_cnt != proof.siblings.len() {
        return false;
    }

    // Every folded node must match its committed cap node.
    for i in 0..curr_cnt {
        let idx = queries[i];
        let Some(cap_hash) = proof.cap_nodes.get(idx) else {
            return false;
        };
        if layer[i] != *cap_hash {
            return false;
        }
    }

    // Fold the full cap layer upward to confirm it commits to `expected_root`.
    let mut cur = proof.cap_nodes.clone();
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len() / 2);
        for pair in cur.chunks_exact(2) {
            next.push(hash_siblings(&pair[0], &pair[1]));
        }
        cur = next;
    }

    cur.len() == 1 && cur[0] == expected_root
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
