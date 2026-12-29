# Ligerito

[![crates.io](https://img.shields.io/crates/v/ligerito.svg)](https://crates.io/crates/ligerito)
[![docs.rs](https://docs.rs/ligerito/badge.svg)](https://docs.rs/ligerito)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](Cargo.toml)

Rust workspace for binary-field (`GF(2^32)` / `GF(2^128)`) polynomial commitments, BitZ integer/ring SNARKs, a gas-metered RV32I zkVM, VEIL prefix-reveal signatures, and BLAKE3 WOTS+C — with runtime SIMD dispatch (`no_std`-compatible) and a standalone Lean 4 verification suite (`lean/`).

Demo: [ligerito.rotko.net](https://ligerito.rotko.net)

## Crates

| Crate | Version | Purpose | `no_std` |
|---|---:|---|---|
| [`ligerito`](ligerito/) | `0.11.0` | Binary-field PCS (UDR and variable-rate BEEP/OOD), BLAKE3 default transcript, grinding, `AdmissionPolicy`, CLI, WASM | verifier |
| [`ligerito-binary-fields`](ligerito-binary-fields/) | `0.11.0` | `GF(2^16)` / `GF(2^32)` / `GF(2^128)` arithmetic and runtime-dispatched SIMD tokens | yes |
| [`ligerito-merkle`](ligerito-merkle/) | `0.11.0` | BLAKE3 binary Merkle trees, deduplicated `BatchedMerkleProof`, Graypaper `trace` | yes |
| [`ligerito-reed-solomon`](ligerito-reed-solomon/) | `0.11.0` | Additive-NTT Reed-Solomon encoder over binary extension fields | yes |
| [`ligerito-bitz`](ligerito-bitz/) | `0.1.0` | BitZ arbitrary-ring PCS, dual-prime fingerprinting `IntegerR1cs`, Section 6 batched GKR | no |
| [`ligerito-vm`](ligerito-vm/) | `0.1.0` | RV32I zkVM (`37` opcodes, ELF32 loader, weighted gas metering, `OutOfGas`, `Fast`/`Hvzk`) | no |
| [`ligerito-veil`](ligerito-veil/) | `0.11.0` | VEIL prefix-reveal signatures (`v1` and `v2` BLAKE3-preimage circuit) + ZK simulator | yes |
| [`ligerito-wots`](ligerito-wots/) | `0.10.0` | 128-bit BLAKE3 WOTS+C (`272 B`), chained accounts, 2-level Merkle consensus votes | yes |
| [`lean/`](lean/) | — | Dependency-free Lean 4 proofs (`24/24` modules, `0` `sorry`, standard axioms) | — |

## Quick Start

### Polynomial commitment (`ligerito`)

```toml
[dependencies]
ligerito = "0.11"
ligerito-binary-fields = "0.11"
```

```rust
use std::marker::PhantomData;
use ligerito::{hardcoded_config_20, hardcoded_config_20_verifier, prove, verify};
use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

let config = hardcoded_config_20(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
let poly: Vec<BinaryElem32> = (0..(1 << 20)).map(BinaryElem32::from).collect();

let proof = prove(&config, &poly).unwrap();
assert!(verify(&hardcoded_config_20_verifier(), &proof).unwrap());
```

For smaller proofs via Johnson-radius OOD checks and decreasing recursive rates (`1/4 → 1/8 → 1/16`), use `ligerito::beep`:

```rust
use ligerito::{beep_config_20, beep_config_20_verifier, prove_beep, verify_beep};
use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

let cfg = beep_config_20::<BinaryElem32, BinaryElem128>();
let proof = prove_beep(&cfg, &poly).unwrap();
assert!(verify_beep(&beep_config_20_verifier(), &proof).unwrap());
```

### BitZ integer R1CS (`ligerito-bitz`)

See [`ligerito-bitz/README.md`](ligerito-bitz/README.md) and runnable examples:

```bash
cargo run --release -p ligerito-bitz --example pq_lattice_proof
cargo run --release -p ligerito-bitz --example zk_rollup_vm
cargo run --release -p ligerito-bitz --example bench_gkr
```

### RV32I zkVM (`ligerito-vm`)

Supports standard little-endian `ET_EXEC` RV32I ELF32 binaries (`LB/LH/LW/LBU/LHU/SB/SH/SW`, `AUIPC`, `FENCE` → `NOP`, `ECALL`/`EBREAK` → `Halt`, relocated `p_vaddr`/`e_entry`) with in-circuit weighted gas metering (`Halt=0`, `ALU=1`, `branch/jump=2`, `RAM=3`) and deterministic `OutOfGas` halting. See [`ligerito-vm/README.md`](ligerito-vm/README.md):

```bash
cargo run --release -p ligerito-vm --example rust_guest_hvzk
cargo run --release -p ligerito-vm --example gas_metered_rollup_tx
cargo run --release -p ligerito-vm --example subword_byte_codec
cargo run --release -p ligerito-vm --example blc_brainfuck_vm
```

### VEIL signatures (`ligerito-veil`)

```rust
use ligerito_veil::{KeyPair, Profile, ProverScratch, VerifierScratch, verify_with_scratch};

let profile = Profile::Udr128; // also: FastUdr128, Slim128, Multi4Udr128
let ntt = profile.build_ntt();
let mut ps = ProverScratch::new(profile);
let mut vs = VerifierScratch::new(profile);

let kp = KeyPair::generate(profile, &ntt, [0x01; 32]);
let sig = kp.sign_with_scratch(&ntt, b"message", [0x02; 32], &mut ps);
assert!(verify_with_scratch(&kp.pk, &ntt, b"message", &sig, &mut vs));
```

## Benchmarks

Measured on AMD Ryzen 9 7945HX (16c/32t, AVX-512F/VPCLMULQDQ). Plain `cargo run --release` uses runtime CPU feature dispatch (`NativeX86V4` / `NativeX86V3` / `NativeX86Sse` / `NativeNeon` / `Portable`) without `RUSTFLAGS`.

### `ligerito` PCS — UDR vs. BEEP (32 threads, BLAKE3 transcript)

| Size | UDR (prove / verify / size) | BEEP (prove / verify / size) | Size Δ |
|---|---|---|---:|
| `2^16` | `2.98 ms` / `1.05 ms` / `88.5 KiB` | `3.94 ms` / `0.83 ms` / `57.8 KiB` | `-34.7%` |
| `2^20` | `12.1 ms` / `1.05 ms` / `145.4 KiB` | `16.5 ms` / `1.36 ms` / `99.8 KiB` | `-31.4%` |
| `2^24` | `177.9 ms` / `2.09 ms` / `237.0 KiB` | `217.4 ms` / `1.96 ms` / `145.3 KiB` | `-38.7%` |

### `ligerito-bitz` GKR batched grand product (single thread)

| Size (`l1 × l2`) | Prove | Verify | Proof size |
|---|---:|---:|---:|
| `2^16` (`2^8 × 2^8`) | `3.66 ms` | `0.161 ms` | `7,296 B` |
| `2^18` (`2^10 × 2^8`) | `13.88 ms` | `0.224 ms` | `8,416 B` |
| `2^20` (`2^10 × 2^10`) | `51.48 ms` | `0.304 ms` | `21,344 B` |
| `2^20` (`2^11 × 2^9`) | `50.44 ms` | `0.323 ms` | `13,472 B` |

### `ligerito-vm` (`Release128`, `grind_bits = 12`)

| Example | Scenario | Gas | Prove | Verify | Size |
|---|---|---|---:|---:|---:|
| `rust_guest_hvzk` | `#![no_std]` ELF32 (`a0=33426`, `Hvzk`) | `101 / 200` | `273.6 ms` | `91.2 ms` | `238.6 KiB` |
| `rust_guest_hvzk` | `OutOfGas` (`Hvzk`) | `50 / 50` | `237.9 ms` | `91.2 ms` | `238.0 KiB` |
| `gas_metered_rollup_tx` | transfer + fee (`Fast` / `Hvzk`) | `40 / 100` | `75.7 / 74.8 ms` | `23.0 / 25.4 ms` | `197.9 / 196.2 KiB` |
| `gas_metered_rollup_tx` | `OutOfGas` revert (`Hvzk`) | `16 / 16` | `74.0 ms` | `25.7 ms` | `196.6 KiB` |
| `subword_byte_codec` | relocated `0x10000` ELF32 (`Hvzk`) | `29` | `78.9 ms` | `24.7 ms` | `197.4 KiB` |

### `ligerito-veil` & `ligerito-wots` (single core)

- **`ligerito-veil` v1 (`Udr128`, 31,175 B):** `0.064 ms` keygen, `0.106 ms` sign, `0.044 ms` verify (`0 B` verifier allocs). See [`ligerito-veil/README.md`](ligerito-veil/README.md) for `FastUdr128`, `Slim128`, `Multi4Udr128`, and `v2` BLAKE3-preimage signatures.
- **`ligerito-wots` v2 (272 B sig):** `21.3 µs` single verify, `10.7–11.7 µs/sig` 67-signer batch verify. See [`ligerito-wots/README.md`](ligerito-wots/README.md).

## Lean 4 Verification ([`lean/`](lean/))

No Mathlib dependency. Run `cd lean && lake build` (`24/24` modules, `0` `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only). Covers VEIL completeness/soundness/single- & multi-use ZK, `ligerito-merkle` batch proofs and `trace`, `ligerito-wots` unforgeability and replay bounds, LCH Additive NTT linearity, verifier refinement, `AdmissionLedger`, `BitZSoundness`, and `LigeritoVmSoundness` (one-hot prefix disjointness, ripple-borrow `<`/`≤`, carry majority, timestamp bounds, gas latch exclusivity).

## Tests & Checks

```bash
cargo test --release --workspace --lib
cargo test --release -p ligerito --features op-count --test verifier_cost -- --nocapture

# no_std checks
cargo check -p ligerito --no-default-features --features verifier-only
cargo check -p ligerito-binary-fields --no-default-features --features hardware-accel
cargo check -p ligerito-merkle --no-default-features
cargo check -p ligerito-reed-solomon --no-default-features --features hardware-accel
cargo check -p ligerito-veil --no-default-features
cargo check -p ligerito-wots --no-default-features

cd lean && lake build
```

## Notes

- All crates are unaudited engineering code; treat accordingly before deploying for high-value custody.
- `ligerito-bitz` and `ligerito-vm` can be combined on a shared packed binary commitment for hybrid `Z` + `GF(2^128)` RV32IM support (tracked in [#1](https://github.com/rotkonetworks/ligerito/issues/1)).

## References

- Novakovic & Angeris, [*Ligerito: A Small and Concretely Fast Polynomial Commitment Scheme*](https://angeris.github.io/papers/ligerito.pdf)
- Bloemen & Garreta, *BEEP* (2026) — Johnson-radius OOD/DEEP and variable-rate recursive schedules
- Bloemen et al., *BitZ: proofs and commitments in arbitrary rings through binary fields* (2026)
- Dalal, Hemo, Rabinovich, Rothblum, [*VEIL*](https://eprint.iacr.org/2026/683) (ePrint 2026/683)

Licensed under **MIT** (see [`Cargo.toml`](Cargo.toml)).
