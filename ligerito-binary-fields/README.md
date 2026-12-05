# ligerito-binary-fields

Binary extension field arithmetic (`GF(2^16)`, `GF(2^32)`, `GF(2^128)` GHASH `x^128 + x^7 + x^2 + x + 1`) with pluggable capability-token SIMD acceleration.

## Features

- `std` (default): standard library + runtime CPU feature detection
- `hardware-accel`: pluggable SIMD backends (x86_64 AVX-512 / AVX2 / SSE, AArch64 NEON + PMULL, WASM SIMD128)
- `serde` / `scale`: serialization support
- `op-count`: relaxed atomic field-operation counters for cost audits

## Pluggable SIMD Architecture

Modeled after `commonware-simd`: each hardware tier is a zero-sized capability token (`Copy + Send + Sync + 'static`) whose construction proves CPU feature availability — via runtime detection (`is_x86_feature_detected!` / `is_aarch64_feature_detected!`) under `std`, or compile-time `target_feature` under `no_std`.

Entering a multi-step kernel (e.g. a full Additive NTT or Gaussian elimination) via `simd::dispatch(op)` enters the backend's `#[target_feature]` scope **once** at the outer boundary, so plain `cargo build --release` (no `RUSTFLAGS`) achieves native SIMD throughput.

### Backends

| Token | Target | Profile | GF(2^128) lanes | GF(2^32) lanes |
|---|---|---|---:|---:|
| `NativeX86V4` | `x86_64` | AVX-512F + AVX-512BW + VPCLMULQDQ | 4 (ZMM, Karatsuba + `VPTERNLOGQ`) | 16 |
| `NativeX86V3` | `x86_64` | AVX2 + VPCLMULQDQ | 2 (YMM, Karatsuba) | 8 |
| `NativeX86Sse` | `x86_64` | SSE4.1 + PCLMULQDQ | 1 (pure-XMM Karatsuba) | 4 |
| `NativeNeon` | `aarch64` | NEON + AES/PMULL | 1 (6-PMULL GHASH) | 2 |
| `Portable` | all / `wasm32` | 4-bit windowed Karatsuba / WASM SIMD128 | 1 | 1 / 4 |

### GF(2^128) Butterfly Microbenchmark (4096 pairs, Ryzen 9 7945HX, plain `cargo run --release`)

| Tier | Time | ns / elem | vs Portable |
|---|---:|---:|---:|
| `NativeX86V4` (AVX-512 VPCLMULQDQ) | 3.00 µs | 0.73 ns | **56.5×** |
| `NativeX86V3` (AVX2 VPCLMULQDQ) | 4.51 µs | 1.10 ns | **37.5×** |
| `NativeX86Sse` (SSE PCLMULQDQ) | 9.24 µs | 2.26 ns | **18.3×** |
| `Portable` (4-bit windowed) | 168.94 µs | 41.25 ns | 1.0× |

### Cross-Backend Consistency Harness

`simd::check_consistent` runs an `Operation` on `Portable` and on every native backend available on the current CPU, asserting bit-exact agreement:

```bash
cargo test --release -p ligerito-binary-fields --features hardware-accel
```

## Usage

```rust
use ligerito_binary_fields::{BinaryElem32, BinaryElem128, BinaryFieldElement};
use ligerito_binary_fields::simd::{BinarySimd, Operation, dispatch};

let a = BinaryElem32::from(42);
let b = BinaryElem32::from(17);
let c = a.mul(&b);

// Whole-kernel dispatch enters #[target_feature] once:
struct MyButterfly<'a>(&'a mut [BinaryElem128], &'a mut [BinaryElem128], BinaryElem128);
impl<S: BinarySimd> Operation<S> for MyButterfly<'_> {
    type Output = ();
    fn portable(self, simd: S) {
        simd.fft_butterfly_gf128(self.0, self.1, self.2);
    }
}
```

## License

MIT / Apache-2.0
