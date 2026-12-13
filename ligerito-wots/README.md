# `ligerito-wots`

Bare-metal, `#![no_std]` + `alloc`, zero-dependency **128-bit BLAKE3 WOTS+C**, **chained WOTS+C accounts**, and **2-level per-view Merkle Simplex consensus votes**, accelerated by **in-register 16-way AVX-512F / 8-way AVX2 / 4-way NEON** SIMD kernels with zero-`RUSTFLAGS` runtime dispatch and Lean 4 formal proofs.

Built to benchmark and fill in the missing 16-way short-message BLAKE3 kernel row from [`commonwarexyz/monorepo#6022`](https://github.com/commonwarexyz/monorepo/issues/6022) (*Post-quantum stack from hash-based assumptions alone*).

## Wire Format v2

Every WOTS+C hash is a standard single-block BLAKE3 `keyed_hash`, truncated to 16 bytes, so any BLAKE3 implementation can check it (the test suite pins vectors produced by the reference Python `blake3` package):

| Hash | 32-byte key | 64-byte block | live words |
|---|---|---|---:|
| chain step | `entity(16) ‖ slot_le(8) ‖ "WOTS+Cv2"` (packed tweak, no derivation) | `0^40 ‖ chain_le(4) ‖ val(16) ‖ step_le(4)` | 6 |
| message/salt | `msg_cv` (32 B pre-hash of entity, slot, msg) | `0^48 ‖ salt(16)`, grind counter in salt word 3 | 4 |

- **Target sum `S = 2,585`**, above the 2,040 midpoint, so verify walks `16 × 255 − 2,585 = 1,495` hashes (−27%) while the signer grinds ~4,000 salts. Security is unchanged: no-dominance holds for any fixed sum, and an exact digest match costs `2^-128` per query for every `S`.
- **Compact 256 B mode removed**: at its midpoint sum it verified slower than standard mode for 16 bytes less, and raising its sum would have multiplied an already ~1.5 ms grind.
- **v1 → v2 is a breaking change**: chain values, public keys and signatures all differ.

## Kernels

`L = 16` chains map 1-to-1 onto 16 AVX-512F lanes (8-way AVX2, 4-way NEON):

- **Register-resident chains**: chain values stay in 4 ZMM registers across all steps, with no transposes between steps.
- **Constant-folded sparse blocks**: all 7 rounds are unrolled with literal message indices (generated from `MSG_SCHEDULE`), so LLVM drops the zero message words.
- **Per-lane round-0 hoist (AVX-512)**: chain-step words `m[0..10]` are zero, so round-0 G0..G4 depend only on the lane key. They run once per walk, or once per pool refill. Measured: no change in the plain walker (LLVM already hoists it), about 3% on 67-signer batch verify. In the grinder the counter sits in `m[15]`, the last word round 0 consumes; LLVM hoists that prefix on its own, and an explicit version measured no faster.
- **Dynamic lane-refilling pool (`walk_chains_pool`)** for batch verification.
- **Zero `RUSTFLAGS`**: runtime capability tokens pick AVX-512 / AVX2 / NEON / scalar.

The NEON path is compile-checked for `aarch64-unknown-linux-gnu` but has not been executed on ARM hardware in this revision.

## Benchmarks (AMD Ryzen 9 7945HX, 1 core pinned, plain `cargo run --release -p ligerito-wots --bin wots-bench`)

Every number here comes from one session, two alternating runs per build. The v1 column is the previous format (48-byte chain steps, S = 2,040, subtree-root-cached votes), rebuilt from the pre-v2 tree.

| Operation | v2 | v1 |
|---|---:|---:|
| 16-lane chain-step kernel | **5.85–5.93 ns/hash** (Commonware `step_wots_x16`, same core: 5.68–5.69) | — |
| Batch verify, 67 signers | **10.7–11.7 µs/sig** | 14.9 |
| Batch verify, 667 signers | **10.7–10.9 µs/sig** | 14.8–15.2 |
| Single verify (avg) | **21.3 µs** | 27.1–27.5 |
| AVX2-only 67-signer pool | **15.1–15.8 µs/sig** | 24.9–25.0 |
| KeyGen (4,080 hashes) | 27.0–27.6 µs | 28.7 |
| Salt grind | 22.5–22.9 µs (~3,940 tries, 5.7–5.8 ns/try) | ~4.9 µs (~750 tries) |
| Sign from precomputed table (avg) | 30–31 µs | 5.6 |
| Notarize / finalize, precomputed, avg across a 32-view boundary | 36–37 / 28 µs (max 157–162 / 106–112, grind tail) | 4.1–4.8 / 3.3–3.5 |
| Notarize / finalize, on-demand (cold signer, incl. subtree builds) | 145 / 81 µs | 60–64 / 59–64 |
| `precompute_view` (background, incl. next-window subtree) | 89–91 µs | 59–64 |
| Nullify sign (cached `K_fin`) | 0.3 µs | 0.3 |
| 67-signer Notarize cert | **0.85 ms**, 42.9 KB (stateless, D = 23) | 1.02–1.07 ms, 24.7 KB (lower path + cached subtree roots) |
| 67-signer FinalizeFull cert | **0.84 ms**, 45.0 KB | 1.03–1.08 ms, 26.8 KB |
| 67-signer Nullify cert | 0.135 ms, 27.9 KB | 0.044 ms, 9.6 KB |

**Trade-offs:**
- **Verify vs sign:** S = 2,585 cuts verification by ~27–29% but makes signing grind-bound. Precomputed vote signing goes from ~4 µs to ~30 µs.
- **Stateless certificates:** full paths make certificates larger on the wire (notarize 24.7 → 42.9 KB, nullify 9.6 → 27.9 KB). Storage does not pay this: `PathArchive` keeps the 17 upper siblings once per validator per 32-view window, so a stored 67-signer certificate is 24.7 KB (notarize) / 9.6 KB (nullify) per view plus 0.6 KB per view of shared paths, the same as v1. Nullify verification is also slower (17 path hashes more per vote). In return, there are no subtree-root caches, no upper-path gossip and no fetch round-trips.

## Modules & Wire Sizes

- **`wots`**:
  - Standard WOTS+C (`N = 16 B`, `L = 16`, `W = 256`, `TARGET_SUM = 2,585`): **272 B** signature, **16 B** public key, deterministic idempotent signing.
  - Precomputed signing (`WotsKeyPair::precompute` / `derive_precomputed` → `WotsPrecomputed`): a 64 KiB `[pos][word][chain]` table recorded during the keygen walk (same cost as keygen) and zeroed on drop. Signing is the salt grind plus 16 lookups, **bit-identical** to `sign`, so switching paths across a restart can never produce two signatures under one one-time key.
- **`account`**: chained WOTS+C accounts (`AccountAuth` = **288 B**), rotate-on-revert, CPFP fee-bump pairs, SIMD-pooled `verify_accounts_batch`.
- **`consensus`** (stateless):
  - Each validator registers an `EpochRegistration { validator_id, base_view, upper_depth, root }` during epoch `e − 1`.
  - Every vote carries the full path (`D = 6 + upper_depth` siblings) to that root and verifies on arrival, with no subtree-root caches, upper-path gossip or fetch round-trips.
  - `EpochSigner` owns the `EpochTree`, caches the current 32-view subtree, and signs on demand or from `precompute_view(v + 1)` tables.
  - Vote sizes are body + `16·D`. At D = 23 (2^22 views, ~1 week): `NotarizeVote` **640 B**, `NullifyVote` / `FinalizeFastVote` / `NullifyFinalizeFault` **416 B**, `FinalizeFullVote` **672 B**.
  - Not implemented: multi-root registration (shorter paths) and the hypertree / SLH-DSA fallback tiers.
- **`archive`**: `PathArchive` stores verified votes with only their 6 lower siblings (notarize **368 B**, nullify **144 B**) and a table of upper paths keyed by `(registration root, window)`, 272 B per validator per window at D = 23. `expand_vote` restores the full path, which is verified against the registration like any wire vote; `compress_vote` rejects a vote whose upper siblings conflict with the stored window. The table has a canonical byte encoding (`to_bytes` / `from_bytes`).

## Security Boundary: 16 B vs. 32 B Digests

16-byte truncated BLAKE3 is used **only** for domain-separated, second-preimage-bound WOTS+C chains and per-validator XMSS/epoch trees (where every hash mixes `(entity_id, slot/view, chain/level, step/pos)`). Untrusted-prover Merkle trees and polynomial commitments (`ligerito-merkle`, `ligerito-veil`, `ligerito`) **must** remain full 32-byte (256-bit) digests for 128-bit birthday collision resistance.

## Lean 4 Formal Verification

Core invariants are machine-checked with zero `sorry`s in [`lean/VeilLigerito/WotsC.lean`](../lean/VeilLigerito/WotsC.lean):

- `wotsc_complete` — chain additivity and verification completeness
- `wotsc_fixed_sum_no_dominance` & `wotsc_forge_yields_unrevealed_preimage` — fixed-sum incomparability and forgery reduction to unrevealed chain-step preimage inversion
- `simplex_leafB_binds_secrets` — injective binding of `(N, F, K_fin)` for slashable `NullifyFinalize` equivocation
- `account_rotate_strictly_monotone` & `cpfp_pair_advances_two` — replay impossibility and CPFP sequence binding for chained accounts
- `two_level_merkle_sound` — equivalence of split lower subtree + upper epoch path folding to unified Merkle inclusion (the basis for stateless full-path votes)
- `wotsc_target_sum_2585_realizable`, `wotsc_verify_hashes_2585` — the v2 target sum is realizable and costs 1,495 verify hashes; the security theorems above are generic in the sum

## Running Tests & Benchmarks

```bash
# Unit tests (bit-exactness across AVX-512, AVX2 and scalar; reference-BLAKE3 wire vectors;
# precomputed signing; stateless consensus votes)
cargo test --release -p ligerito-wots

# Benchmark suite (zero RUSTFLAGS)
cargo run --release -p ligerito-wots --bin wots-bench

# no_std + alloc build check, and NEON compile check
cargo check -p ligerito-wots --no-default-features
cargo check -p ligerito-wots --target aarch64-unknown-linux-gnu

# Lean 4 formal proofs
cd lean && lake build
```
