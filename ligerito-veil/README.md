# ligerito-veil

`#![no_std]` + `alloc` **VEIL-ZK Ligerito prefix-reveal signatures**, full executable zero-knowledge simulator (single-use & 4-use), and runtime-dispatched AVX-512 / AVX2 / NEON SIMD primitives over `ligerito-binary-fields::BinaryElem128` (GHASH `x^128 + x^7 + x^2 + x + 1`).

Wire-compatible with [`angeris/silly-ligerito-veil-signature`](https://github.com/angeris/silly-ligerito-veil-signature) and formally verified by the Lean 4 suite in [`../lean/`](../lean/).

## Features

- **4 VEIL-ZK profiles**: `Udr128` (~31.2 KiB, 1-use UDR), `FastUdr128` (~45.6 KiB, 0 query PoW), `Slim128` (~16.2 KiB, 2 OOD points), and `Multi4Udr128` (~58.5 KiB, 4-use UDR).
- **Zero-allocation verification**: `verify_with_scratch` performs `0` heap allocations (`0 B`).
- **Constructive VEIL ZK Simulator** (`simulator.rs`): exact executable `LchZkCodeEquiv` bijection (`ProverRand ↔ SimRand`) via AVX-512/AVX2/NEON Gauss-Jordan over GF(2^128) for both single-use (`ZeroKnowledge.lean` Theorem 3A), 4-use `Multi4Udr128` (Theorem 3B), and full programmable-ROM signature simulation.
- **Runtime-dispatched pluggable SIMD (no `RUSTFLAGS` required)**:
  - LCH Additive NTT via `ligerito-binary-fields::simd::dispatch` (single outer-boundary `#[target_feature]` scope for all layers, including specialized `half == 2` and `half == 1` ZMM/YMM kernels).
  - Bare-metal BLAKE3 via capability tokens: `Blake3X86Avx512` (16-way AVX-512F + sparse-round PoW grinding), `Blake3X86Avx2` (8-way AVX2), `Blake3Neon` (8-way ARM64 NEON), and scalar fallback.

## Single-Core Benchmarks (Ryzen 9 7945HX)

| Profile | Proof B | Plain `cargo run --release` (KG / Sign / Ver) | `-C target-cpu=native` (KG / Sign / Ver) | Ver Allocs | Max Uses |
|---|---:|---:|---:|---:|---:|
| **`Udr128`** | 31,175 | 0.064 / 0.106 / 0.044 ms | 0.061 / 0.093 / 0.043 ms | 0 B | 1 |
| **`FastUdr128`** | 45,559 | 0.175 / 0.155 / 0.072 ms | 0.168 / 0.144 / 0.068 ms | 0 B | 1 |
| **`Slim128`** | 16,167 | 0.028 / 0.097 / 0.026 ms | 0.025 / 0.086 / 0.024 ms | 0 B | 1 |
| **`Multi4Udr128`** | 58,471 | 0.364 / 0.351 / 0.122 ms | 0.340 / 0.324 / 0.118 ms | 0 B | 4 |

On the same x86_64 CPU, this is **9.4×–34.2× faster** than the v1 (prefix-reveal) version of `angeris/silly-ligerito-veil-signature` (upstream HEAD is now the different v2 circuit scheme) under plain `cargo run --release` and **3.9×–9.9× faster** with `RUSTFLAGS="-C target-cpu=native"`.

## Running Tests & Benchmarks

```bash
cargo test --release -p ligerito-veil
cargo run --release -p ligerito-veil --bin veil-bench   # v1 profiles, SIMD tiers, v1 simulator, v2 + v2 simulator
cargo check -p ligerito-veil --no-default-features
```

## VEIL v2: BLAKE3-preimage circuit signatures (`v2` module)

Port of upstream's current scheme ([`angeris/silly-ligerito-veil-signature`](https://github.com/angeris/silly-ligerito-veil-signature) `crates/veil-ligerito`, commit `6314bf5`, MIT OR Apache-2.0). `pk = BLAKE3(sk)` is a 33-byte key. Each signature proves knowledge of `sk` inside a fresh VEIL commitment: a 14,592-constraint carry-free BLAKE3 R1CS, a masked zerocheck + lincheck, and a 24-lane BLAKE3 Merkle commitment. Signing is stateless, so one key signs any number of messages.

- **Byte-compatible with upstream.** In a scratch crate depending on both, 12 signatures (both profiles, 3 keys, 2 messages each) are byte-identical and verify in both directions. A pinned vector in `v2::tests` keeps that from drifting.
- **What changed from upstream** (all output-preserving):
  - GF(2^128) multiply detects PCLMULQDQ at runtime. Upstream only uses it when built with `-C target-feature`, so a plain build falls back to a ~40 ns portable multiply.
  - RS encoding runs on this crate's VPCLMULQDQ NTT (same twiddles; `simd_ntt_matches_scalar_reference`).
  - The 6-block leaf hash runs on a new 16-way AVX-512 / 8-way AVX2 chunk kernel, `blake3::hash_chunks16`.
  - Leaves are gathered row by row, since the 24 rows sit 128 KiB apart and alias in L1.
  - Proof-of-work uses the 16-way grinder.
  - Tier coverage on this machine: AVX-512 and AVX2 kernels run directly in `chunk_hash_tiers_match_reference` and the grinder test; the whole non-accelerated path (`--no-default-features --features std`) passes the pinned upstream vectors. NEON is compile-checked only, and on aarch64 the leaf loop stays on upstream's 8-way NEON kernel.
  - The verifier reads query columns from four full-domain NTT encodings instead of ~550 pointwise polynomial evaluations (`domain_encoding_matches_pointwise_eval`).
- **Simulator (`v2::simulator`, new; upstream has none).** The prover and verifier are generic over a `Transcript`. With programmed challenges (the interactive model), `simulate_signature` produces a view from the public key alone:
  - it commits zero data rows;
  - it samples every masked PIOP message uniformly;
  - it solves one coordinate of the VEIL witness `w'` (outside the Hadamard triples) so the folded `ZkDotProduct` check holds.
  
  Tested: simulated views pass `verify_view` for both profiles and for a public key with no known preimage, fail under Fiat-Shamir and under other challenges, and reject tampering. Replaying recorded Fiat-Shamir challenges reproduces the real signature exactly. **Not tested:** that simulated and real views have the same distribution. That rests on upstream's VEIL argument and is not machine-checked here. `VeilCompilerV2.lean` proves only the per-challenge masking bijections (see its scope note).
- **Negative tests added here:**
  - every entry of the masked PIOP vector, all 20 opened lanes of the first and last column, the root, the pads, the last sibling and every scalar;
  - 300 random bit flips over the encoding;
  - a witness for the wrong key, and a profile swap.

Benchmarks (Ryzen 9 7945HX, 1 core, median of 25 / 15, reused scratch, upstream's methodology). Each cell is sign / verify in ms. Ranges come from two runs:

| Profile (97.8 / 95.2 KB) | Ours, plain release | Upstream, plain release | Ours, `target-cpu=native` | Upstream, `target-cpu=native` |
|---|---:|---:|---:|---:|
| `SecureUdr128` | **7.7–8.8 / 1.30–1.40** | 102.6–104.9 / 29.6–30.4 | **5.65 / 0.97** | 22.1 / 2.68 |
| `CompactUdr128` | **10.7–11.5 / 1.24–1.37** | 154.7–157.1 / 29.0–29.5 | **9.01 / 0.94** | 61.8 / 2.64 |

Upstream targets Apple Silicon (8-way NEON BLAKE3, PMULL) and has no x86 SIMD BLAKE3. The plain-release gap is mostly its compile-time-only PCLMUL path, so the plain-release numbers are a weak bar. On Apple M-series upstream reports 5.75 / 1.44 ms; NEON paths here are compile-checked only. The simulator costs about the same as signing (8.2 ms simulate, 1.27 ms `verify_view`).

## Formal Verification (`../lean/`)

All 17 Lean 4 modules build cleanly with **0 `sorry`s** (`cd lean && lake build`), including the ported v2 circuit proofs (`Blake3AdderR1CS.add32_r1cs_iff`, `Blake3FullR1CS.blake3Compress64_r1cs_iff` — repaired here, it does not compile upstream — plus a kernel-checked known-answer anchor `blake3Compress64_kat` against real BLAKE3, `VeilCompilerV2.veil_rst_bijection`, `ParametersV2.{secure,compact}Udr128_v2_verified`; these describe upstream's v2 BLAKE3-preimage circuit, implemented by `v2` below; the Rust circuit is tested against these on concrete vectors, not extracted), `Merkle.verifyMulti_sound` + `Merkle.verifyMulti_complete`, `Concrete.rsEncodeLinearCode`, `VerifierImpl.verifyImpl_refines_protocol`, `ZeroKnowledge.perfect_zk_{single,multi}_use`, zero-axiom `decide` verification of both VEIL and core `ligerito` security query tables, and bit-for-bit Rust ↔ Lean `CrossCheck` vectors.
