# Ligerito

[![crates.io](https://img.shields.io/crates/v/ligerito.svg)](https://crates.io/crates/ligerito)
[![docs.rs](https://docs.rs/ligerito/badge.svg)](https://docs.rs/ligerito)
[![crates.io ligerito-veil](https://img.shields.io/crates/v/ligerito-veil.svg?label=ligerito-veil)](https://crates.io/crates/ligerito-veil)
[![Lean 4](https://img.shields.io/badge/Lean%204-16%2F16%20jobs%20%7C%200%20sorry-brightgreen)](lean/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](Cargo.toml)

**Fast, transparent polynomial commitments and post-quantum VEIL-ZK prefix-reveal signatures over binary extension fields `GF(2^32)` / `GF(2^128)`** — with zero-`RUSTFLAGS` pluggable SIMD across x86_64 and Apple Silicon / AArch64, full `#![no_std]` + WASM support, and a machine-checked **Lean 4** formal verification suite.

> **Live WASM demo:** [ligerito.rotko.net](https://ligerito.rotko.net)

---

## Highlights (v0.9.0)

- **12 ms proving, 1 ms verifying for 2²⁰ polynomials (4 MB, 149 KB proof)** using a bare-metal BLAKE3 sponge default transcript (zero extra deps, `no_std` + WASM compatible; SHA-256, Merlin, and BLAKE2b remain available).
- **Sub-100 µs post-quantum VEIL-ZK signatures** ([`ligerito-veil`](ligerito-veil/)): `0.093 ms` sign and `0.043 ms` verify (`0 B` verifier allocations) on a single core — **9.4×–34.2× faster** than [`angeris/silly-ligerito-veil-signature`](https://github.com/angeris/silly-ligerito-veil-signature) under plain `cargo run --release` (**3.9×–9.9×** under `-C target-cpu=native`), with byte-identical proof sizes and a full constructive zero-knowledge simulator. Upstream's current **v2** scheme (stateless BLAKE3-preimage circuit) is ported byte-compatibly as `ligerito_veil::v2`: **7.7 ms sign / 1.3 ms verify** vs 103 / 30 ms plain (5.65 / 0.97 vs 22.1 / 2.68 ms native), plus a new programmed-challenge simulator.
- **Pluggable capability-token SIMD — zero `RUSTFLAGS` required**: modeled after `commonware-simd`, zero-sized execution tokens (`NativeX86V4`, `NativeX86V3`, `NativeX86Sse`, `NativeNeon`, `Portable`) perform runtime CPU feature detection under `std` and enter `#[target_feature]` **once** at the outer loop boundary (compile-time fallback under `no_std`). Plain `cargo build --release` gets full AVX-512 + VPCLMULQDQ / AVX2 / PCLMULQDQ on x86_64 and NEON + PMULL on Apple Silicon / AArch64.
- **16-way in-register BLAKE3 WOTS+C, chained accounts & stateless Simplex consensus** ([`ligerito-wots`](ligerito-wots/)): wire format v2 (standard BLAKE3 `keyed_hash` chain steps, target sum 2,585), zero-`RUSTFLAGS` 16-way AVX-512F / 8-way AVX2 / 4-way NEON, **~10.7 µs/sig** 67-signer batch verify and **21.3 µs** single verify on a Ryzen 7945HX, 64 KiB precomputed signing tables, and full-path votes verified against an epoch-registered root.
- **Machine-checked Lean 4 formal verification** ([`lean/`](lean/)): **20/20 Lake jobs, 0 `sorry`s, standard axioms only** — proving VEIL completeness/soundness/single- & multi-use perfect ZK, `ligerito-merkle` `verify_batch` + Graypaper `trace`, `ligerito-wots` WOTS+C fixed-sum unforgeability + chained account replay impossibility + 2-level Merkle soundness, LCH Additive NTT linearity, concrete verifier refinement, zero-axiom `decide` security parameter tables, and bit-for-bit Rust ↔ Lean cross-checks.
- **`#![no_std]` + `alloc` everywhere**: minimal `verifier-only` builds for PolkaVM, Substrate runtimes, embedded targets, and single-/multi-threaded WebAssembly.

---

## Workspace Crates (all `v0.9.0` on crates.io)

| Crate | crates.io | Description | `no_std` |
|---|---|---|---|
| [`ligerito`](ligerito/) | [![ligerito](https://img.shields.io/crates/v/ligerito.svg)](https://crates.io/crates/ligerito) | Polynomial commitment prover & verifier, BLAKE3 default transcript, CLI, WASM | verifier |
| [`ligerito-binary-fields`](ligerito-binary-fields/) | [![ligerito-binary-fields](https://img.shields.io/crates/v/ligerito-binary-fields.svg)](https://crates.io/crates/ligerito-binary-fields) | `GF(2^16)` / `GF(2^32)` / `GF(2^128)` GHASH arithmetic + pluggable SIMD tokens (`BinarySimd` / `Operation` / `dispatch` / `check_consistent`) | yes |
| [`ligerito-merkle`](ligerito-merkle/) | [![ligerito-merkle](https://img.shields.io/crates/v/ligerito-merkle.svg)](https://crates.io/crates/ligerito-merkle) | BLAKE3 binary Merkle trees, hardened deduplicated `BatchedMerkleProof`, and Graypaper `trace` (formally verified in Lean 4) | yes |
| [`ligerito-reed-solomon`](ligerito-reed-solomon/) | [![ligerito-reed-solomon](https://img.shields.io/crates/v/ligerito-reed-solomon.svg)](https://crates.io/crates/ligerito-reed-solomon) | Binary-field Reed-Solomon encoder using outer-boundary SIMD dispatch | yes |
| [`ligerito-veil`](ligerito-veil/) | [![ligerito-veil](https://img.shields.io/crates/v/ligerito-veil.svg)](https://crates.io/crates/ligerito-veil) | VEIL-ZK Ligerito prefix-reveal signatures (`Udr128`, `FastUdr128`, `Slim128`, `Multi4Udr128`), constructive ZK simulator, `v2` BLAKE3-preimage circuit signatures + simulator, 16-way AVX-512 / 8-way AVX2 / 8-way NEON BLAKE3 | yes |
| [`ligerito-wots`](ligerito-wots/) | *(workspace)* | 128-bit BLAKE3 WOTS+C (`272 B`), chained accounts (`288 B`), 2-level per-view Merkle `EpochTree` + Simplex votes, 16-way in-register AVX-512F / 8-way AVX2 / 4-way NEON | yes |
| [`lean/`](lean/) | — | Zero-dependency Lean 4 formal verification suite (17 modules, 20/20 jobs, 0 `sorry`s) | — |

---

## Quick Start

### 1. Polynomial Commitments (`ligerito`)

```toml
[dependencies]
ligerito = "0.9"
ligerito-binary-fields = "0.9"
```

```rust
use std::marker::PhantomData;
use ligerito::{hardcoded_config_20, hardcoded_config_20_verifier, prove, verify};
use ligerito_binary_fields::{BinaryElem32, BinaryElem128};

let config = hardcoded_config_20(
    PhantomData::<BinaryElem32>,
    PhantomData::<BinaryElem128>,
);
let poly: Vec<BinaryElem32> = (0..(1 << 20)).map(|i| BinaryElem32::from(i)).collect();

// Uses bare-metal BLAKE3 sponge transcript & runtime-dispatched SIMD by default
let proof = prove(&config, &poly).unwrap();
let verifier_config = hardcoded_config_20_verifier();
assert!(verify(&verifier_config, &proof).unwrap());
```

### 2. Post-Quantum VEIL-ZK Prefix-Reveal Signatures (`ligerito-veil`)

```toml
[dependencies]
ligerito-veil = "0.9"
```

```rust
use ligerito_veil::{KeyPair, Profile, ProverScratch, VerifierScratch, verify_with_scratch};

let profile = Profile::Udr128; // also: FastUdr128, Slim128, Multi4Udr128
let ntt = profile.build_ntt();
let mut ps = ProverScratch::new(profile);
let mut vs = VerifierScratch::new(profile);

let kp = KeyPair::generate(profile, &ntt, [0x01u8; 32]);
let sig = kp.sign_with_scratch(&ntt, b"hello ligerito", [0x02u8; 32], &mut ps);

// Zero heap allocations during verification
assert!(verify_with_scratch(&kp.pk, &ntt, b"hello ligerito", &sig, &mut vs));
```

### 3. Pluggable SIMD Kernels (`ligerito-binary-fields`)

```rust
use ligerito_binary_fields::BinaryElem128;
use ligerito_binary_fields::simd::{BinarySimd, Operation, check_consistent, dispatch};

struct ButterflyOp<'a>(&'a mut [BinaryElem128], &'a mut [BinaryElem128], BinaryElem128);

impl<S: BinarySimd> Operation<S> for ButterflyOp<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        simd.fft_butterfly_gf128(self.0, self.1, self.2);
    }
}

// Enters the widest available #[target_feature] scope ONCE (AVX-512 / AVX2 / SSE / NEON / Portable)
// dispatch(ButterflyOp(&mut u, &mut w, lambda));
```

---

## Benchmarks

All numbers measured on **AMD Ryzen 9 7945HX** (16 cores / 32 threads, AVX-512F/BW + VPCLMULQDQ).

### Core `ligerito` PCS (32 threads, BLAKE3 default transcript)

| Polynomial Size | Build | Prove (min / avg) | Verify (min / avg) | Proof Size |
|---|---|---:|---:|---:|
| **2²⁰** (4 MB) | plain `cargo run --release` | 13.6 ms / 14.9 ms | 1.19 ms / 1.36 ms | 149 KB |
| **2²⁰** (4 MB) | `-C target-cpu=native` | **11.7 ms / 12.5 ms** | **0.99 ms / 1.11 ms** | 149 KB |
| **2²⁴** (64 MB) | plain `cargo run --release` | 203.9 ms / 206.9 ms | 1.84 ms / 1.87 ms | 244 KB |
| **2²⁴** (64 MB) | `-C target-cpu=native` | **157.3 ms / 163.8 ms** | — | 244 KB |

### `ligerito-veil` Single-Core Signatures (0 B verifier allocations)

Head-to-head on the same CPU against [`angeris/silly-ligerito-veil-signature`](https://github.com/angeris/silly-ligerito-veil-signature) (byte-identical proof sizes):

| Profile | Proof Size | Max ZK Uses | Ours (plain release) KG / Sign / Ver | Ours (`target-cpu=native`) KG / Sign / Ver | Speedup vs. angeris (plain release) | Speedup vs. angeris (`native`) |
|---|---:|---:|---:|---:|---:|---:|
| **`Udr128`** | 31,175 B | 1 | 0.064 / 0.106 / 0.044 ms | **0.061 / 0.093 / 0.043 ms** | **11.6× / 15.2× / 21.1×** | **6.4× / 7.7× / 4.1×** |
| **`FastUdr128`** | 45,559 B | 1 | 0.175 / 0.155 / 0.072 ms | **0.168 / 0.144 / 0.068 ms** | **9.8× / 17.4× / 25.5×** | **5.0× / 6.7× / 4.7×** |
| **`Slim128`** | 16,167 B | 1 | 0.028 / 0.097 / 0.026 ms | **0.025 / 0.086 / 0.024 ms** | **12.4× / 13.7× / 16.2×** | **8.0× / 9.9× / 3.9×** |
| **`Multi4Udr128`** | 58,471 B | 4 | 0.364 / 0.351 / 0.122 ms | **0.340 / 0.324 / 0.118 ms** | **9.4× / 16.5× / 34.2×** | **5.1× / 6.9× / 4.5×** |

### `ligerito-veil::v2` BLAKE3-Preimage Circuit Signatures (upstream's current scheme, byte-compatible)

Same CPU, median sign / verify, reused scratch (`cargo run --release -p ligerito-veil --bin veil-bench`):

| Profile | Proof | Ours (plain) | angeris (plain) | Ours (`native`) | angeris (`native`) |
|---|---:|---:|---:|---:|---:|
| `SecureUdr128` | 97,765 B | **7.7–8.8 / 1.30–1.40 ms** | 102.6–104.9 / 29.6–30.4 ms | **5.65 / 0.97 ms** | 22.1 / 2.68 ms |
| `CompactUdr128` | 95,173 B | **10.7–11.5 / 1.24–1.37 ms** | 154.7–157.1 / 29.0–29.5 ms | **9.01 / 0.94 ms** | 61.8 / 2.64 ms |

Upstream targets Apple Silicon and has no x86 SIMD BLAKE3, so this is a weak bar; see [`ligerito-veil/README.md`](ligerito-veil/README.md#veil-v2-blake3-preimage-circuit-signatures-v2-module) for what changed and for the new v2 simulator, including what it does and does not establish.

### SIMD Kernel Microbenchmarks (single core, plain `cargo run --release`)

| Kernel | Tier | Time | Throughput | vs. Scalar |
|---|---|---:|---:|---:|
| **GF(2¹²⁸) LCH Butterfly** (4096 pairs) | `NativeX86V4` (AVX-512 VPCLMULQDQ, 4-wide) | 3.00 µs | **0.73 ns/elem** | **56.5×** |
| | `NativeX86V3` (AVX2 VPCLMULQDQ, 2-wide) | 4.51 µs | 1.10 ns/elem | 37.5× |
| | `NativeX86Sse` (SSE4.1 PCLMULQDQ, 1-wide) | 9.24 µs | 2.26 ns/elem | 18.3× |
| | `Portable` (4-bit windowed Karatsuba) | 168.94 µs | 41.25 ns/elem | 1.0× |
| **BLAKE3 Batch Compress** (1024 blocks) | `Blake3X86Avx512` (16-way AVX-512F) | 8.60 µs | **8.39 ns/hash** | **9.7×** |
| | `Blake3X86Avx2` (8-way AVX2) | 14.39 µs | 14.05 ns/hash | 5.8× |
| | Scalar (1-way) | 83.39 µs | 81.43 ns/hash | 1.0× |

*On Apple Silicon / AArch64, `NativeNeon` (6-PMULL GHASH) and `Blake3Neon` (8-way NEON) activate automatically via `is_aarch64_feature_detected!` with zero `RUSTFLAGS`.*

### `ligerito-wots` 128-bit BLAKE3 WOTS+C & Simplex Consensus (wire format v2, plain `cargo run --release`, zero `RUSTFLAGS`)

| Benchmark (Ryzen 9 7945HX, 1 core) | `ligerito-wots` v2 |
|---|---:|
| Chain-step kernel (16 lanes) | **5.85–5.93 ns/hash** (Commonware `step_wots_x16`, same core: 5.68–5.69) |
| Batch verify, 67 / 667 signers | **10.7–11.7 / 10.7–10.9 µs/sig** (v1: 14.9 / 15.0) |
| Single verify (1,495 hashes) | **21.3 µs** (v1: 27.3) |
| 67-signer stateless Notarize cert (D = 23, 42.9 KB) | **0.85 ms** |

See [`ligerito-wots/README.md`](ligerito-wots/README.md) for the full table and the v1 comparison.

### Executable VEIL Zero-Knowledge Simulator (`ligerito-veil::simulator`)

Constructive `LchZkCodeEquiv` bijection (`ProverRand ↔ SimRand`) using SIMD Gauss-Jordan inversion over `GF(2^128)`:

| Profile | Points / Pad (`m / k`) | Matrix Inversion | `sim_view` | Bijection Roundtrip | Programmable-ROM Sim |
|---|---:|---:|---:|---:|---:|
| `Udr128` | 123 / 126 | 2.21 ms | 0.023 ms | 0.296 ms | 0.287 ms |
| `FastUdr128` | 141 / 254 | 3.38 ms | 0.034 ms | 0.558 ms | 0.660 ms |
| `Slim128` | 62 / 62 | 0.31 ms | 0.009 ms | 0.095 ms | 0.150 ms |
| `Multi4Udr128` (4-use joint) | **492 / 510** | 135.65 ms | 0.304 ms | 3.860 ms | — |

---

## Lean 4 Formal Verification ([`lean/`](lean/))

Zero external dependencies (no Mathlib), verified with Lean `v4.33.1` (`cd lean && lake build` — **20/20 jobs, 0 errors, 0 `sorry`s**, standard axioms `[propext, Classical.choice, Quot.sound]` only):

| Module | Key Machine-Checked Theorems |
|---|---|
| [`Field.lean`](lean/VeilLigerito/Field.lean) & [`ZkCode.lean`](lean/VeilLigerito/ZkCode.lean) | Characteristic-2 field lemmas, `packZkCoeffs` prefix cancellation, strict-UDR unique decoding, VEIL `ZkCodeEquiv`, 3-row affine `AffineZkPG3` |
| [`Protocol.lean`](lean/VeilLigerito/Protocol.lean) & [`Completeness.lean`](lean/VeilLigerito/Completeness.lean) | `completeness` — honest execution always passes verification |
| [`Soundness.lean`](lean/VeilLigerito/Soundness.lean) | `veil_prefix_soundness`, `unique_bound_preimages`, `wrong_prefix_disagreement_bound` |
| [`ZeroKnowledge.lean`](lean/VeilLigerito/ZeroKnowledge.lean) | `perfect_zk_single_use` (Theorem 3A) & `perfect_zk_multi_use` (Theorem 3B, `T`-use e.g. `Multi4Udr128`) |
| [`Parameters.lean`](lean/VeilLigerito/Parameters.lean) | **0-axiom `decide`** proofs for all 4 VEIL parameter sets AND core `ligerito` 100-bit query counts (`QUERIES_100_BITS` at rates 1/2, 1/4, 1/8, 1/16) |
| [`MerkleVerify.lean`](lean/VeilLigerito/MerkleVerify.lean) | `verifyMulti_sound` & `verifyMulti_complete` for deduplicated bottom-up Merkle multi-proofs |
| [`LigeritoMerkle.lean`](lean/VeilLigerito/LigeritoMerkle.lean) | `ligerito_verifyBatch_sound`, `ligerito_verifyBatch_complete`, `ligerito_verifyBatch_rejects_oob`, `ligerito_verifyBatch_rejects_len_mismatch`, `ligerito_trace_complete`, `ligerito_trace_sound`, plus `decide` checks matching `ligerito-merkle` tests |
| [`WotsC.lean`](lean/VeilLigerito/WotsC.lean) | `wotsc_complete`, `wotsc_fixed_sum_no_dominance`, `wotsc_forge_yields_unrevealed_preimage`, `simplex_leafB_binds_secrets`, `account_rotate_strictly_monotone`, `cpfp_pair_advances_two`, `two_level_merkle_sound`, plus 0-axiom `decide` checks |
| [`ConcreteFieldNtt.lean`](lean/VeilLigerito/ConcreteFieldNtt.lean) | `rsEncodeLinearCode` (`nttLayer_add`, `nttLayer_smul`) — strict `GF(2^128)`-linearity of replicate-fill + LCH Additive NTT |
| [`VerifierImpl.lean`](lean/VeilLigerito/VerifierImpl.lean) | `verifyImpl_refines_protocol` & `verifyImpl_implies_indexAccepts` |
| [`CrossCheck.lean`](lean/VeilLigerito/CrossCheck.lean) | Bit-for-bit `decide` cross-checks of Rust `GF(2^128)` mul/inv, LCH Additive NTT codewords, and deduplicated Merkle proofs |

---

## CLI, Testing & Verification Commands

```bash
# Install the CLI (runtime SIMD dispatch works out of the box)
cargo install ligerito

# Core Ligerito prover + verifier benchmark
cargo run --release -p ligerito --bin ligerito -- bench --size 20 --iterations 10 --verify

# VEIL signature + SIMD tier + ZK simulator benchmark
cargo run --release -p ligerito-veil --bin veil-bench

# WOTS+C + Simplex 2-level EpochTree + SIMD tier benchmark
cargo run --release -p ligerito-wots --bin wots-bench

# Cross-backend SIMD consistency (tests Portable + SSE + AVX2 + AVX-512 / NEON)
cargo test --release -p ligerito-binary-fields --features hardware-accel

# Full protocol, KAT, soundness, Merkle, and VEIL test suites
cargo test --release -p ligerito-merkle
cargo test --release -p ligerito-veil
cargo test --release -p ligerito-wots
cargo test --release -p ligerito

# Verifier operation-count audit (field muls, inversions, hashes)
cargo test --release -p ligerito --features op-count --test verifier_cost -- --nocapture

# no_std checks
cargo check -p ligerito --no-default-features --features verifier-only
cargo check -p ligerito-binary-fields --no-default-features --features hardware-accel
cargo check -p ligerito-merkle --no-default-features
cargo check -p ligerito-reed-solomon --no-default-features --features hardware-accel
cargo check -p ligerito-veil --no-default-features
cargo check -p ligerito-wots --no-default-features

# Machine-check all Lean 4 proofs (0 sorrys)
cd lean && lake build
```

---

## References

- **Ligerito**: Andrija Novakovic & Guillermo Angeris, [*Ligerito: A Small and Concretely Fast Polynomial Commitment Scheme*](https://angeris.github.io/papers/ligerito.pdf)
- **VEIL**: Dalal, Hemo, Rabinovich, Rothblum, [*VEIL*](https://eprint.iacr.org/2026/683) (ePrint 2026/683)
- **VEIL-Ligerito reference & Lean 4 foundation**: [`angeris/silly-ligerito-veil-signature`](https://github.com/angeris/silly-ligerito-veil-signature) & [Succinct Labs' Flock](https://github.com/succinctlabs/flock)
- **Pluggable capability-token SIMD pattern**: `commonware-simd`

## History & License

Core crates lived in [`zcli`](https://github.com/rotkonetworks/zcli) under `crates/` until 2026-10; this repository preserves their full history. Licensed under **MIT** (see [`Cargo.toml`](Cargo.toml)).
