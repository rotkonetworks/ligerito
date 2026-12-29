# `ligerito-bitz`

BitZ polynomial commitment scheme and integer/ring R1CS SNARK over `ligerito` (`GF(2^128)`).

Implements:
- Bit-decomposed witness commitments over `GF(2^128)` with inner-product openings over arbitrary prime fields / integer bounds (integrated range checks from bitification).
- Dual-prime (~122-bit) commit-before-`q` fingerprinting for `IntegerR1cs`.
- Section 6 low-entropy batched GKR grand product with Gruen `eq`-factorization (`[t(0), t(∞)]`, `32 B`/round), row-first folding, 16-bit column nibbles, and zero-mul bucketing for Rounds 0–2.
- Ring-switching reduction into a single `ligerito` commitment opening.

## Examples

```bash
cargo run --release -p ligerito-bitz --example pq_lattice_proof
cargo run --release -p ligerito-bitz --example zk_rollup_vm
cargo run --release -p ligerito-bitz --example bench_gkr
```

## Reference

Bloemen, Garreta, Kostrzewa, Londhe, Soukhanov, Wu, *BitZ: proofs and commitments in arbitrary rings through binary fields* (2026).

Licensed under **MIT**. Unaudited engineering code.
