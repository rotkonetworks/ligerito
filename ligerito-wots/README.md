# `ligerito-wots`

Bare-metal, `#![no_std]` + `alloc`, zero-dependency **128-bit BLAKE3 WOTS+C**, **chained WOTS+C accounts**, and **2-level per-view Merkle Simplex consensus votes**, accelerated by **in-register 16-way AVX-512F / 8-way AVX2 / 4-way NEON** SIMD kernels with zero-`RUSTFLAGS` runtime dispatch and Lean 4 formal proofs.

Built to benchmark and fill in the missing 16-way short-message BLAKE3 kernel row from [`commonwarexyz/monorepo#6022`](https://github.com/commonwarexyz/monorepo/issues/6022) (*Post-quantum stack from hash-based assumptions alone*).

## Why 16-Way In-Register BLAKE3 Beats SHA-256 for WOTS+C

Standard `blake3::hash` compresses a single 48-byte chain step at a time (~136 µs per WOTS+C verify). WOTS+C has `L = 16` independent hash chains, which map **1-to-1 onto 16 AVX-512F ZMM lanes** (or 8-way AVX2 / 4-way NEON):

- **Zero transposes between chain steps**: all 16 × 16 B chain values stay resident in 4 ZMM registers across all 255 steps.
- **Sparse-round specialization**: 48-byte chain steps have `m[12..16] == 0` and 16-byte salt grinding has `m[4..16] == 0`, skipping zero-word additions across all 7 BLAKE3 rounds.
- **Dynamic lane-refilling pool (`walk_chains_pool`)**: during batch verification (quorum certificates or block account batches), finished chains immediately pull the next chain job into the freed SIMD lane, keeping **100% lane saturation** even for heterogeneous chain lengths and 15-chain compact mode.
- **Zero `RUSTFLAGS`**: runtime capability tokens (`WotsX86Avx512`, `WotsX86Avx2`, `WotsNeon`, portable scalar fallback) hit full AVX-512 / AVX2 / NEON speed with plain `cargo build --release`.

## Benchmarks (AMD Ryzen 9 7945HX, plain `cargo run --release -p ligerito-wots --bin wots-bench`, zero `RUSTFLAGS`)

| Operation | `ligerito-wots` (BLAKE3) | Commonware #6022 baseline | Speedup |
|---|---:|---:|---:|
| Single WOTS+C verify (`272 B`, 2,040 hashes, 1 core) | **24.67 µs** (avg 25.15 µs) | 70 µs (SHA-256) / 136 µs (BLAKE3) / 654 µs (Keccak) | **2.8× / 5.5× / 26.5×** |
| Single WOTS+C KeyGen (`4,080` hashes, 1 core) | **26.64 µs** | — | — |
| Single WOTS+C Sign (`272 B`, grind + walk, 1 core) | **21.78 µs** (avg 29.61 µs) | — | — |
| Compact WOTS+C (`256 B`, `L = 15` + 8 zero bits, 67-signer batch) | **0.889 ms (13.27 µs/sig)** | — | `6.94 ns/hash` |
| Batch WOTS+C verify (`67` signers, AVX-512, 1 core) | **0.944 ms (14.09 µs/sig)** | 44 µs/sig (SHA-256 `hash_many x16`) | **3.1×** |
| Batch WOTS+C verify (`667` signers, AVX-512, 1 core) | **9.545 ms (14.31 µs/sig)** | — | `7.01 ns/hash` |
| Batch pool (`67` signers, **AVX2-only**, 1 core) | **1.690 ms (25.22 µs/sig)** | 44 µs/sig (SHA-256 `hash_many x16`) | **1.7×** |
| Batch pool (`67` signers, **AVX-512**, 1 core) | **0.871 ms (13.00 µs/sig)** | 11.427 ms scalar (`83.60 ns/hash`) | **13.1× vs scalar** |
| `67`-signer Simplex `Notarize` cert (`24.7 KB`) | **0.987 ms (14.74 µs/signer)** | — | — |
| `67`-signer Simplex `FinalizeFull` cert (`26.8 KB`) | **1.000 ms (14.92 µs/signer)** | — | — |
| `67`-signer Simplex `Nullify` cert (`9.6 KB`, preimage reveal) | **0.041 ms (0.62 µs/signer)** | — | zero WOTS+C |
| `16,384`-view 2-level `EpochTree` (1 core / 32 threads) | **0.904 s / 0.056 s** | — | **16.1× multi-core** |
| `2²²`-view week `EpochTree` (scaled from 16,384-view build) | **~3.9 min (1c) / 14.4 s (32t)** | ~12 min (1c) / <1 min (mc) | **~3×** |

## Modules & Wire Sizes

- **`wots`**:
  - Standard WOTS+C (`N = 16 B`, `L = 16`, `W = 256`, `TARGET_SUM = 2,040`): **272 B** signature, **16 B** public key, deterministic idempotent signing.
  - Compact WOTS+C (`N = 16 B`, `L = 15`, 8 zero-bit grinding `d[15] == 0`, `COMPACT_TARGET_SUM = 1,912`): **256 B** exact power-of-2 signature, **16 B** public key, ~1.2 ms avg sign, `13.27 µs/sig` batch verify.
- **`account`**:
  - Chained WOTS+C accounts (`AccountState`, `AccountAuth` = **288 B** = `16 B next_key + 272 B sig`), enforcing rotate-on-revert (`verify_and_rotate`), CPFP fee-bump pairs (`verify_cpfp_pair`), and SIMD-pooled `verify_accounts_batch`.
- **`consensus`**:
  - 2-level per-view Merkle tree (`ValidatorSubtree` = 32 views / 64 leaves / 96 B lower path + `EpochTree` with sequential & `std::thread::scope` parallel builders, global `(level, pos)` domain separation, and collision-free keyed-BLAKE3 `leaf_B`).
  - Wire codecs: `NotarizeVote` (**368 B**), `NullifyVote` (**144 B**), `FinalizeFastVote` (**144 B**), `FinalizeFullVote` (**400 B**), `NullifyFinalizeFault` (**144 B** including path, 32 B revealed secrets).

## Security Boundary: 16 B vs. 32 B Digests

16-byte truncated BLAKE3 is used **only** for domain-separated, second-preimage-bound WOTS+C chains and per-validator XMSS/epoch trees (where every hash mixes `(entity_id, slot/view, chain/level, step/pos)`). Untrusted-prover Merkle trees and polynomial commitments (`ligerito-merkle`, `ligerito-veil`, `ligerito`) **must** remain full 32-byte (256-bit) digests for 128-bit birthday collision resistance.

## Lean 4 Formal Verification

Core invariants are machine-checked with zero `sorry`s in [`lean/VeilLigerito/WotsC.lean`](../lean/VeilLigerito/WotsC.lean):

- `wotsc_complete` — chain additivity and verification completeness
- `wotsc_fixed_sum_no_dominance` & `wotsc_forge_yields_unrevealed_preimage` — fixed-sum incomparability and forgery reduction to unrevealed chain-step preimage inversion
- `wotsc_compact_no_dominance` — exact 16-byte digest forcing for compact 256-byte (`L = 15`, `d[15] = 0`, `sum = 1,912`) mode
- `simplex_leafB_binds_secrets` — injective binding of `(N, F, K_fin)` for slashable `NullifyFinalize` equivocation
- `account_rotate_strictly_monotone` & `cpfp_pair_advances_two` — replay impossibility and CPFP sequence binding for chained accounts
- `two_level_merkle_sound` — equivalence of split lower subtree + upper epoch path folding to unified Merkle inclusion

## Running Tests & Benchmarks

```bash
# Unit tests (bit-exactness across AVX-512, AVX2, and scalar; compact mode; 2-level EpochTree)
cargo test --release -p ligerito-wots

# Benchmark suite (zero RUSTFLAGS)
cargo run --release -p ligerito-wots --bin wots-bench

# no_std + alloc build check
cargo check -p ligerito-wots --no-default-features

# Lean 4 formal proofs
cd lean && lake build
```
