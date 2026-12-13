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
cargo run --release -p ligerito-veil --bin veil-bench
cargo check -p ligerito-veil --no-default-features
```

## Formal Verification (`../lean/`)

All 17 Lean 4 modules build cleanly with **0 `sorry`s** (`cd lean && lake build`), including the ported v2 circuit proofs (`Blake3AdderR1CS.add32_r1cs_iff`, `Blake3FullR1CS.blake3Compress64_r1cs_iff` — repaired here, it does not compile upstream — plus a kernel-checked known-answer anchor `blake3Compress64_kat` against real BLAKE3, `VeilCompilerV2.veil_rst_bijection`, `ParametersV2.{secure,compact}Udr128_v2_verified`; these describe upstream's v2 BLAKE3-preimage circuit, which has no Rust counterpart in this crate yet), `Merkle.verifyMulti_sound` + `Merkle.verifyMulti_complete`, `Concrete.rsEncodeLinearCode`, `VerifierImpl.verifyImpl_refines_protocol`, `ZeroKnowledge.perfect_zk_{single,multi}_use`, zero-axiom `decide` verification of both VEIL and core `ligerito` security query tables, and bit-for-bit Rust ↔ Lean `CrossCheck` vectors.
