// src/lib.rs
//! Merkle tree with batch opening support
//! Matches the Julia BatchedMerkleTree implementation

#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::all, unused_imports)]

#[cfg(not(feature = "std"))]
extern crate alloc;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[macro_use]
extern crate alloc as alloc_crate;

pub mod batch;
pub use batch::{
    optimal_cap_depth, prove_batch, prove_batch_with_cap, verify_batch, verify_batch_with_cap,
    BatchedMerkleProof, CappedBatchedMerkleProof,
};

use bytemuck::Pod;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub type Hash = [u8; 32];

pub struct CompleteMerkleTree {
    pub layers: Vec<Vec<Hash>>,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct MerkleRoot {
    pub root: Option<Hash>,
}

impl MerkleRoot {
    pub fn size_of(&self) -> usize {
        self.root.map_or(0, |_| 32)
    }
}

pub fn is_power_of_two(n: usize) -> bool {
    n > 0 && (n & (n - 1)) == 0
}

/// Leaf and node hash counters (feature `op-count`).
#[cfg(feature = "op-count")]
pub mod op_count {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub(crate) static LEAF: AtomicU64 = AtomicU64::new(0);
    pub(crate) static NODE: AtomicU64 = AtomicU64::new(0);
    /// `(leaf hashes, node hashes)`
    pub fn snapshot() -> (u64, u64) {
        (LEAF.load(Relaxed), NODE.load(Relaxed))
    }
    pub fn reset() {
        LEAF.store(0, Relaxed);
        NODE.store(0, Relaxed);
    }
}

#[inline]
pub fn hash_leaf<T: Pod>(leaf: &T) -> Hash {
    #[cfg(feature = "op-count")]
    op_count::LEAF.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    *blake3::hash(bytemuck::bytes_of(leaf)).as_bytes()
}

#[inline]
pub fn hash_siblings(left: &Hash, right: &Hash) -> Hash {
    #[cfg(feature = "op-count")]
    op_count::NODE.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(left);
    buf[32..].copy_from_slice(right);
    *blake3::hash(&buf).as_bytes()
}

/// Fast zero-copy BLAKE3 hash of two contiguous sibling hashes (`pair.len() == 2`).
#[inline]
pub(crate) fn hash_pair_contiguous(pair: &[Hash]) -> Hash {
    debug_assert_eq!(pair.len(), 2);
    *blake3::hash(bytemuck::cast_slice(pair)).as_bytes()
}

pub fn build_merkle_tree<T: Pod + Send + Sync>(leaves: &[T]) -> CompleteMerkleTree {
    if leaves.is_empty() {
        return CompleteMerkleTree { layers: vec![] };
    }

    if !is_power_of_two(leaves.len()) {
        panic!("Number of leaves must be a power of 2");
    }

    let n = leaves.len();
    let depth = n.trailing_zeros() as usize;

    #[cfg(feature = "op-count")]
    {
        op_count::LEAF.fetch_add(n as u64, core::sync::atomic::Ordering::Relaxed);
        if n > 1 {
            op_count::NODE.fetch_add((n - 1) as u64, core::sync::atomic::Ordering::Relaxed);
        }
    }

    // Preallocate flat leaf hash buffer and hash leaves directly via single-shot blake3::hash.
    let mut current_layer: Vec<Hash> = {
        #[cfg(feature = "parallel")]
        {
            if n >= 64 {
                let mut out = vec![[0u8; 32]; n];
                out.par_iter_mut()
                    .zip(leaves.par_iter())
                    .for_each(|(dst, leaf)| {
                        *dst = *blake3::hash(bytemuck::bytes_of(leaf)).as_bytes();
                    });
                out
            } else {
                let mut out = Vec::with_capacity(n);
                for leaf in leaves {
                    out.push(*blake3::hash(bytemuck::bytes_of(leaf)).as_bytes());
                }
                out
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let mut out = Vec::with_capacity(n);
            for leaf in leaves {
                out.push(*blake3::hash(bytemuck::bytes_of(leaf)).as_bytes());
            }
            out
        }
    };

    let mut layers = Vec::with_capacity(depth + 1);
    while current_layer.len() > 1 {
        let next_len = current_layer.len() >> 1;
        // Hash contiguous 64-byte sibling pairs directly without intermediate Hasher or copy buffers.
        let next_layer: Vec<Hash> = {
            #[cfg(feature = "parallel")]
            {
                if current_layer.len() >= 64 {
                    let mut out = vec![[0u8; 32]; next_len];
                    out.par_iter_mut()
                        .zip(current_layer.par_chunks_exact(2))
                        .for_each(|(dst, chunk)| {
                            *dst = hash_pair_contiguous(chunk);
                        });
                    out
                } else {
                    let mut out = Vec::with_capacity(next_len);
                    for chunk in current_layer.chunks_exact(2) {
                        out.push(hash_pair_contiguous(chunk));
                    }
                    out
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut out = Vec::with_capacity(next_len);
                for chunk in current_layer.chunks_exact(2) {
                    out.push(hash_pair_contiguous(chunk));
                }
                out
            }
        };

        layers.push(core::mem::replace(&mut current_layer, next_layer));
    }
    layers.push(current_layer);

    CompleteMerkleTree { layers }
}

impl CompleteMerkleTree {
    pub fn get_root(&self) -> MerkleRoot {
        MerkleRoot {
            root: self.layers.last().and_then(|layer| layer.first()).copied(),
        }
    }

    pub fn get_depth(&self) -> usize {
        if self.layers.is_empty() {
            0
        } else {
            self.layers.len() - 1
        }
    }

    pub fn prove(&self, queries: &[usize]) -> BatchedMerkleProof {
        prove_batch(self, queries)
    }

    /// Generate trace for a leaf at given index
    ///
    /// Returns each opposite node from top to bottom as the tree is navigated
    /// to arrive at the leaf. This follows the graypaper specification for
    /// creating justifications of data inclusion.
    ///
    /// From graypaper Section "Merklization":
    /// > We also define the trace function T, which returns each opposite node
    /// > from top to bottom as the tree is navigated to arrive at some leaf
    /// > corresponding to the item of a given index into the sequence.
    ///
    /// # Arguments
    /// * `index` - 0-based index of the leaf
    ///
    /// # Returns
    /// Vector of sibling hashes from root to leaf (top to bottom)
    ///
    /// # Example
    /// ```ignore
    /// let leaves: Vec<u64> = (0..8).collect();
    /// let tree = build_merkle_tree(&leaves);
    /// let trace = tree.trace(3);  // Get trace for leaf at index 3
    /// // trace[0] = sibling at top level
    /// // trace[1] = sibling at middle level
    /// // trace[2] = sibling at leaf level
    /// ```
    pub fn trace(&self, index: usize) -> Vec<Hash> {
        if self.layers.is_empty() {
            return vec![];
        }

        let num_leaves = self.layers[0].len();
        if index >= num_leaves {
            panic!(
                "Index {} out of range (tree has {} leaves)",
                index, num_leaves
            );
        }

        if num_leaves == 1 {
            // Single leaf - no siblings
            return vec![];
        }

        let depth = self.layers.len() - 1;
        let mut trace = Vec::with_capacity(depth);
        let mut current_index = index;

        // Iterate from leaf level up to root (but we collect top-to-bottom)
        // So we'll reverse at the end
        for layer_idx in 0..depth {
            let layer = &self.layers[layer_idx];
            let sibling_index = current_index ^ 1;

            if sibling_index < layer.len() {
                trace.push(layer[sibling_index]);
            }

            current_index >>= 1;
        }

        // Reverse to get top-to-bottom order (as per graypaper spec)
        trace.reverse();
        trace
    }
}

/// Verify a batched Merkle proof (0-based indices)
pub fn verify<T: Pod + Send + Sync>(
    root: &MerkleRoot,
    proof: &BatchedMerkleProof,
    depth: usize,
    leaves: &[T],
    leaf_indices: &[usize],
) -> bool {
    verify_batch(root, proof, depth, leaves, leaf_indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{seq::SliceRandom, thread_rng};

    #[test]
    fn test_empty_tree() {
        let leaves: Vec<u64> = vec![];
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();

        assert!(root.root.is_none());
        assert_eq!(tree.get_depth(), 0);
    }

    #[test]
    fn test_single_leaf() {
        let leaves = vec![42u64];
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();

        assert!(root.root.is_some());
        assert_eq!(tree.get_depth(), 0);
    }

    #[test]
    fn test_merkle_tree_basic() {
        let leaves: Vec<[u16; 4]> = (0..16).map(|i| [i, i + 1, i + 2, i + 3]).collect();

        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();

        assert!(root.root.is_some());
        assert_eq!(tree.get_depth(), 4); // log2(16)
    }

    #[test]
    fn test_batch_proof() {
        let leaves: Vec<u64> = (0..16).collect();
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();

        // Use 0-based indices
        let queries = vec![0, 2, 6, 9];
        let proof = tree.prove(&queries);

        let queried_leaves: Vec<u64> = queries.iter().map(|&i| leaves[i]).collect();

        assert!(verify(
            &root,
            &proof,
            tree.get_depth(),
            &queried_leaves,
            &queries
        ));
    }

    #[test]
    fn test_invalid_proof() {
        let leaves: Vec<u64> = (0..16).collect();
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();

        let queries = vec![0, 2, 6, 9];
        let proof = tree.prove(&queries);

        // Use wrong leaves
        let wrong_leaves: Vec<u64> = vec![100, 200, 300, 400];

        assert!(!verify(
            &root,
            &proof,
            tree.get_depth(),
            &wrong_leaves,
            &queries
        ));
    }

    #[test]
    fn test_large_random_subset() {
        // Similar to Julia test but smaller for unit testing
        let n = 10; // 2^10 = 1024 leaves
        let num_leaves = 1 << n;
        let num_queries = 100;

        // Generate random leaves
        let leaves: Vec<[u16; 4]> = (0..num_leaves)
            .map(|_| {
                let val = rand::random::<u16>();
                [val; 4]
            })
            .collect();

        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();

        // Generate random queries (0-based)
        let mut rng = thread_rng();
        let mut queries: Vec<usize> = (0..num_leaves).collect();
        queries.shuffle(&mut rng);
        queries.truncate(num_queries);
        queries.sort_unstable();

        let proof = tree.prove(&queries);

        let queried_leaves: Vec<[u16; 4]> = queries.iter().map(|&q| leaves[q]).collect();

        assert!(verify(
            &root,
            &proof,
            tree.get_depth(),
            &queried_leaves,
            &queries
        ));
    }

    #[test]
    #[should_panic(expected = "Number of leaves must be a power of 2")]
    fn test_non_power_of_two_panics() {
        let leaves: Vec<u64> = (0..15).collect(); // 15 is not a power of 2
        let _ = build_merkle_tree(&leaves);
    }

    #[test]
    fn test_debug_batch_proof() {
        let leaves: Vec<u64> = (0..16).collect();
        let tree = build_merkle_tree(&leaves);

        println!("Tree layers:");
        for (i, layer) in tree.layers.iter().enumerate() {
            println!("  Layer {}: {} nodes", i, layer.len());
        }

        let queries = vec![0, 2, 6, 9];
        let proof = tree.prove(&queries);

        println!("Proof size: {} siblings", proof.siblings.len());

        let queried_leaves: Vec<u64> = queries.iter().map(|&i| leaves[i]).collect();

        println!("Verifying with:");
        println!("  Queries (0-based): {:?}", queries);
        println!("  Leaves: {:?}", queried_leaves);
        println!("  Depth: {}", tree.get_depth());

        let is_valid = verify(
            &tree.get_root(),
            &proof,
            tree.get_depth(),
            &queried_leaves,
            &queries,
        );

        println!("Verification result: {}", is_valid);
        assert!(is_valid);
    }

    #[test]
    fn test_simple_proof() {
        // Test with just 4 leaves for easier debugging
        let leaves: Vec<u64> = vec![0, 1, 2, 3];
        let tree = build_merkle_tree(&leaves);

        // Test single query first
        let queries = vec![0]; // First leaf (0-based)
        let proof = tree.prove(&queries);

        let queried_leaves = vec![leaves[0]];

        let is_valid = verify(
            &tree.get_root(),
            &proof,
            tree.get_depth(),
            &queried_leaves,
            &queries,
        );

        assert!(is_valid, "Single query verification failed");

        // Test multiple queries
        let queries = vec![0, 2]; // First and third leaves (0-based)
        let proof = tree.prove(&queries);

        let queried_leaves: Vec<u64> = queries.iter().map(|&i| leaves[i]).collect();

        let is_valid = verify(
            &tree.get_root(),
            &proof,
            tree.get_depth(),
            &queried_leaves,
            &queries,
        );

        assert!(is_valid, "Multiple query verification failed");
    }

    #[test]
    fn test_trace_basic() {
        // Create a tree with 8 leaves
        let leaves: Vec<u64> = (0..8).collect();
        let tree = build_merkle_tree(&leaves);

        // For index 3 (binary: 011):
        // - At leaf level: sibling is index 2 (pair [2,3])
        // - At middle level: sibling is pair [0,1] (we're in [2,3])
        // - At top level: sibling is entire right subtree [4,5,6,7]
        let trace = tree.trace(3);

        // Should have depth nodes in trace (from top to bottom)
        assert_eq!(trace.len(), tree.get_depth());
        println!("Trace for index 3: {} hashes", trace.len());

        // Verify all hashes are non-zero
        for (i, hash) in trace.iter().enumerate() {
            assert_ne!(*hash, [0u8; 32], "Hash at level {} should not be zero", i);
        }
    }

    #[test]
    fn test_trace_verification() {
        // Test that trace can be used to verify a leaf
        let leaves: Vec<u64> = (0..8).collect();
        let tree = build_merkle_tree(&leaves);

        let index = 5;
        let trace = tree.trace(index);
        let leaf_hash = hash_leaf(&leaves[index]);

        // Reconstruct root from leaf + trace
        let mut current_hash = leaf_hash;
        let mut current_index = index;

        // Work backwards through trace (bottom to top)
        for sibling_hash in trace.iter().rev() {
            if current_index % 2 == 0 {
                // Current is left child
                current_hash = hash_siblings(&current_hash, sibling_hash);
            } else {
                // Current is right child
                current_hash = hash_siblings(sibling_hash, &current_hash);
            }
            current_index /= 2;
        }

        // Should match root
        assert_eq!(current_hash, tree.get_root().root.unwrap());
    }

    #[test]
    fn test_trace_all_leaves() {
        // Verify trace works for every leaf in the tree
        let leaves: Vec<u64> = (0..16).collect();
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root().root.unwrap();

        for index in 0..leaves.len() {
            let trace = tree.trace(index);
            let leaf_hash = hash_leaf(&leaves[index]);

            // Reconstruct root
            let mut current_hash = leaf_hash;
            let mut current_index = index;

            for sibling_hash in trace.iter().rev() {
                if current_index % 2 == 0 {
                    current_hash = hash_siblings(&current_hash, sibling_hash);
                } else {
                    current_hash = hash_siblings(sibling_hash, &current_hash);
                }
                current_index /= 2;
            }

            assert_eq!(
                current_hash, root,
                "Trace verification failed for index {}",
                index
            );
        }
    }

    #[test]
    fn test_trace_empty_tree() {
        let leaves: Vec<u64> = vec![];
        let tree = build_merkle_tree(&leaves);
        let trace = tree.trace(0);
        assert_eq!(trace.len(), 0);
    }

    #[test]
    fn test_trace_single_leaf() {
        let leaves = vec![42u64];
        let tree = build_merkle_tree(&leaves);
        let trace = tree.trace(0);
        // Single leaf has no siblings
        assert_eq!(trace.len(), 0);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_trace_invalid_index() {
        let leaves: Vec<u64> = (0..8).collect();
        let tree = build_merkle_tree(&leaves);
        let _ = tree.trace(8); // Index 8 is out of bounds
    }

    #[test]
    fn test_trace_matches_graypaper_definition() {
        // Test the graypaper definition:
        // T returns opposite nodes from TOP to BOTTOM
        let leaves: Vec<u64> = (0..4).collect();
        let tree = build_merkle_tree(&leaves);

        // For index 2 in 4-leaf tree:
        // Tree structure:
        //       root
        //      /    \
        //    h01    h23  <- top level sibling
        //    / \    / \
        //   h0 h1  h2 h3 <- leaf level sibling
        //
        // Navigating to index 2 (leaf h2):
        // - From root: go right, opposite is h01 (left subtree)
        // - From h23: go left, opposite is h3 (right leaf)

        let trace = tree.trace(2);

        // Should have 2 siblings (depth = 2)
        assert_eq!(trace.len(), 2);

        // trace[0] should be top level (h01)
        // trace[1] should be leaf level (h3)

        // Verify by reconstructing root
        let leaf_hash = hash_leaf(&leaves[2]); // h2
        let h23 = hash_siblings(&leaf_hash, &trace[1]); // h2 + h3
        let root = hash_siblings(&trace[0], &h23); // h01 + h23

        assert_eq!(root, tree.get_root().root.unwrap());
    }

    #[test]
    fn test_verify_rejects_malformed_inputs() {
        let leaves: Vec<u64> = (0..8).collect();
        let tree = build_merkle_tree(&leaves);
        let root = tree.get_root();
        let depth = tree.get_depth();

        // Valid proof for index 0
        let proof0 = tree.prove(&[0]);
        assert!(verify(&root, &proof0, depth, &[leaves[0]], &[0]));

        // Out-of-range index `1 << depth` (same low bits as 0!) MUST be rejected
        assert!(!verify(&root, &proof0, depth, &[leaves[0]], &[1 << depth]));
        assert!(!verify(&root, &proof0, depth, &[leaves[0]], &[999]));

        // Mismatched lengths (must return false, never panic)
        assert!(!verify::<u64>(&root, &proof0, depth, &[], &[0]));
        assert!(!verify(&root, &proof0, depth, &[leaves[0]], &[0, 1]));
        assert!(!verify(&root, &proof0, depth, &[leaves[0], leaves[1]], &[0]));

        // Duplicate or unsorted indices MUST be rejected
        let proof01 = tree.prove(&[0, 1]);
        assert!(verify(&root, &proof01, depth, &[leaves[0], leaves[1]], &[0, 1]));
        assert!(!verify(&root, &proof01, depth, &[leaves[1], leaves[0]], &[1, 0]));
        assert!(!verify(&root, &proof01, depth, &[leaves[0], leaves[0]], &[0, 0]));

        // Truncated or trailing-garbage sibling proofs MUST be rejected
        let mut short_proof = proof0.clone();
        short_proof.siblings.pop();
        assert!(!verify(&root, &short_proof, depth, &[leaves[0]], &[0]));

        let mut extra_proof = proof0.clone();
        extra_proof.siblings.push([0u8; 32]);
        assert!(!verify(&root, &extra_proof, depth, &[leaves[0]], &[0]));

        // Depth-0 single-leaf tree rejects extra siblings
        let single_tree = build_merkle_tree(&[42u64]);
        let single_root = single_tree.get_root();
        let single_proof = single_tree.prove(&[0]);
        assert!(verify(&single_root, &single_proof, 0, &[42u64], &[0]));
        assert!(!verify(
            &single_root,
            &BatchedMerkleProof { siblings: vec![[0u8; 32]] },
            0,
            &[42u64],
            &[0],
        ));
    }
}
