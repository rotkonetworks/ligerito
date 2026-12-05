# ligerito

Ligerito, a polynomial commitment scheme over binary extension fields, together with its VEIL-ZK prefix-reveal signature crate, pluggable SIMD kernels, and machine-checked Lean 4 proofs.

## Workspace layout

- [`ligerito`](ligerito/) — polynomial commitment prover & verifier (bare-metal BLAKE3 sponge default transcript, `no_std` verifier, CLI, WASM)
- [`ligerito-binary-fields`](ligerito-binary-fields/) — GF(2^16) / GF(2^32) / GF(2^128) arithmetic with pluggable capability-token SIMD (`NativeX86V4` AVX-512+VPCLMULQDQ, `NativeX86V3` AVX2+VPCLMULQDQ, `NativeX86Sse` PCLMULQDQ, `NativeNeon` AArch64 NEON+PMULL, WASM SIMD128, `Portable`)
- [`ligerito-merkle`](ligerito-merkle/) — BLAKE3 Merkle trees with deduplicated batch proofs & Graypaper `trace` (formally verified in Lean 4)
- [`ligerito-reed-solomon`](ligerito-reed-solomon/) — Reed-Solomon encoding over binary fields using outer-boundary SIMD dispatch
- [`ligerito-veil`](ligerito-veil/) — `#![no_std]` VEIL-ZK Ligerito prefix-reveal signatures (`Udr128`, `FastUdr128`, `Slim128`, `Multi4Udr128`), full constructive ZK simulator (single-use & 4-use), and 16-way AVX-512F / 8-way AVX2 / 8-way NEON BLAKE3
- [`lean/`](lean/) — zero-dependency Lean 4 formal verification suite (completeness, soundness, single- and multi-use perfect ZK, parameter verification, `ligerito-merkle` `verify_batch` + `trace` soundness & completeness, VEIL `verifyMulti` soundness + completeness, LCH NTT linearity, verifier refinement, and Rust bit-identity `decide` cross-checks; 0 `sorry`s)

## Pluggable SIMD (no `RUSTFLAGS` required)

`ligerito-binary-fields` and `ligerito-veil` use zero-sized capability tokens (`BinarySimd` / `Operation` / `dispatch` / `check_consistent`) with runtime CPU feature detection under `std` and compile-time `target_feature` fallback under `no_std`. Plain `cargo build --release` automatically runs AVX-512 + VPCLMULQDQ / AVX2 / PCLMULQDQ on x86_64 and NEON + PMULL on Apple Silicon / AArch64 without needing `RUSTFLAGS="-C target-cpu=native"`.

## Benchmarks

Measured on AMD Ryzen 9 7945HX (16C/32T, AVX-512F/BW + VPCLMULQDQ):

### Core `ligerito` PCS (32 threads, BLAKE3 default transcript)

| Size | Build | Prove (min / avg) | Verify (min / avg) | Proof size |
|---|---|---:|---:|---:|
| 2^20 (4 MB) | plain `cargo run --release` | 13.6 ms / 14.9 ms | 1.19 ms / 1.36 ms | 149 KB |
| 2^20 (4 MB) | `-C target-cpu=native` | 11.7 ms / 12.5 ms | 0.99 ms / 1.11 ms | 149 KB |
| 2^24 (64 MB) | plain `cargo run --release` | 203.9 ms / 206.9 ms | 1.84 ms / 1.87 ms | 244 KB |
| 2^24 (64 MB) | `-C target-cpu=native` | 157.3 ms / 163.8 ms | — | 244 KB |

### `ligerito-veil` single-core signatures (0 B verify allocations)

| Profile | Proof B | Plain release (KG / Sign / Ver) | `-C target-cpu=native` (KG / Sign / Ver) | Max ZK Uses |
|---|---:|---:|---:|---:|
| **`Udr128`** | 31,175 | 0.064 / 0.106 / 0.044 ms | 0.061 / 0.093 / 0.043 ms | 1 |
| **`FastUdr128`** | 45,559 | 0.175 / 0.155 / 0.072 ms | 0.168 / 0.144 / 0.068 ms | 1 |
| **`Slim128`** | 16,167 | 0.028 / 0.097 / 0.026 ms | 0.025 / 0.086 / 0.024 ms | 1 |
| **`Multi4Udr128`** | 58,471 | 0.364 / 0.351 / 0.122 ms | 0.340 / 0.324 / 0.118 ms | 4 |

GF(2^128) butterfly (4096 pairs, single core): **0.73 ns/elem** on AVX-512 VPCLMULQDQ (56× vs portable `41.25 ns`), `1.10 ns` on AVX2, `2.26 ns` on SSE.
BLAKE3 batch compression (1024 blocks, single core): **8.07 ns/hash** on 16-way AVX-512F (9.7× vs scalar `78.44 ns`), `9.82 ns` on 8-way AVX2.

## Quick start

```bash
# Run core Ligerito benchmark (runtime SIMD dispatch, no RUSTFLAGS needed)
cargo run --release -p ligerito --bin ligerito -- bench --size 20 --iterations 10 --verify

# Run VEIL signature + SIMD tier + ZK simulator benchmark
cargo run --release -p ligerito-veil --bin veil-bench

# Run cross-backend SIMD consistency + protocol tests
cargo test --release -p ligerito-binary-fields --features hardware-accel
cargo test --release -p ligerito-veil
cargo test --release -p ligerito

# Machine-check Lean 4 proofs (0 sorrys)
cd lean && lake build
```

Published on crates.io. Core crates lived in [zcli](https://github.com/rotkonetworks/zcli) under `crates/` until 2026-10; this repository carries their history from there.
