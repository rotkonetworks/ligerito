# `ligerito`

Polynomial commitment scheme over binary extension fields (`GF(2^32)` / `GF(2^128)`), supporting both the original UDR construction and variable-rate Johnson-radius BEEP/OOD commitments (`ligerito::beep`).

- Transparent setup; bare-metal BLAKE3 sponge default transcript (SHA-256, Merlin, and BLAKE2b optional).
- Runtime-dispatched SIMD under `std` + `hardware-accel` (AVX-512 VPCLMULQDQ, AVX2, SSE4.1/PCLMULQDQ, AArch64 NEON/PMULL, WASM SIMD128, portable fallback).
- `#![no_std]` + `alloc` verifier-only builds for embedded, PolkaVM, Substrate, and WASM targets.
- Explicit query grinding and `AdmissionPolicy` (`Release128`, `Release100`, `Experimental`).

## Usage

```toml
[dependencies]
ligerito = "0.11"
ligerito-binary-fields = "0.11"
```

### Standard UDR (`prove` / `verify`)

```rust
use std::marker::PhantomData;
use ligerito::{hardcoded_config_20, hardcoded_config_20_verifier, prove, verify};
use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

let config = hardcoded_config_20(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
let poly: Vec<BinaryElem32> = (0..(1 << 20)).map(BinaryElem32::from).collect();

let proof = prove(&config, &poly).unwrap();
assert!(verify(&hardcoded_config_20_verifier(), &proof).unwrap());
```

Preset configs: `hardcoded_config_{12,16,20,24,28,30}` and `*_verifier`, plus `prover_config_narrow_r8` / `prover_config_custom` for custom shapes and rates.

### Variable-rate BEEP (`ligerito::beep`)

Reduces proof sizes by ~31–39% using Johnson-radius OOD (DEEP) checks and decreasing recursive rates (`1/4 → 1/8 → 1/16`), with parallel OOD evaluation and factored-basis verification:

```rust
use ligerito::{beep_config_20, beep_config_20_verifier, prove_beep, verify_beep};
use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

let cfg = beep_config_20::<BinaryElem32, BinaryElem128>();
let proof = prove_beep(&cfg, &poly).unwrap();
assert!(verify_beep(&beep_config_20_verifier(), &proof).unwrap());
```

Presets: `beep_config_{16,20,24}` and `*_verifier`.

### Transcripts

- **Default:** `prove` / `verify` use `FiatShamir::new_blake3()` (zero extra deps, `no_std` + WASM).
- **SHA-256:** `prove_sha256` / `verify_sha256` (requires `transcript-sha256`).
- **Custom:** `prove_with_transcript` / `verify_with_transcript` with `FiatShamir` (`transcript-merlin`, `transcript-blake2b`).

### Build Configurations

```bash
# Default (prover + verifier + rayon + SIMD + CLI)
cargo build --release -p ligerito

# Verifier-only no_std
cargo check -p ligerito --no-default-features --features verifier-only

# Benchmarks
cargo run --release -p ligerito --bin ligerito -- bench --size 20 --iterations 10 --verify
cargo run --release -p ligerito --example bench_beep_vs_udr
```

Licensed under **MIT**.
