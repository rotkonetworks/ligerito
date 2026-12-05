# ligerito-merkle

BLAKE3 binary Merkle tree with deduplicated batch opening proofs (`BatchedMerkleProof`) and Graypaper top-to-bottom inclusion traces (`CompleteMerkleTree::trace`), `#![no_std]` + `alloc` compatible.

Formally verified in Lean 4 (`lean/VeilLigerito/LigeritoMerkle.lean`: `ligerito_verifyBatch_sound`, `ligerito_verifyBatch_complete`, `ligerito_verifyBatch_rejects_oob`, `ligerito_trace_complete`, `ligerito_trace_sound`).

## features

- `std` (default): standard library support
- `parallel` (default): multi-threaded tree construction & leaf hashing with rayon
- `serde` / `scale`: serialization support
- `op-count`: relaxed atomic leaf/node hash counters for cost audits

## usage

```rust
use ligerito_merkle::{build_merkle_tree, verify};

let leaves: Vec<u64> = (0..16).collect();
let tree = build_merkle_tree(&leaves);
let root = tree.get_root();

let queries = [0, 2, 6, 9];
let proof = tree.prove(&queries);
let opened: Vec<u64> = queries.iter().map(|&i| leaves[i]).collect();

assert!(verify(&root, &proof, tree.get_depth(), &opened, &queries));
```

## reference

Part of the [ligerito](https://crates.io/crates/ligerito) polynomial commitment scheme workspace.

## license

MIT / Apache-2.0
