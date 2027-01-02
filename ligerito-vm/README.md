# `ligerito-vm`

Sound binary-field (`GF(2^128)`) RV32I zkVM over `ligerito` with native weighted gas metering, provable `OutOfGas` halting, and `Fast` / `Hvzk` proving modes under `AdmissionPolicy::Release128`.

## Live Demo

- **Live Demo:** https://ligerito.rotko.net/zkdoom/ — real 1993 DOOM compiled to RV32I, proving frames in-browser with WebGPU + WASM-threads `ligerito-vm` + BLAKE3 WOTS+C.
- **Repository:** https://github.com/rotkonetworks/zkdoom

## Architecture

```mermaid
flowchart TD
    A["RV32I / RV32IM ELF32 Guest (e.g., Rust no_std or DOOM)"] --> B["elf.rs: Program::from_elf_with_ram"]
    B --> C["fast.rs / isa.rs: Simulate & Weighted Gas Meter"]
    C --> D["Statement: program_digest, gas_limit, gas_used, OOG flag"]
    C --> E["arith.rs / cs.rs: Phase 1 Witness & R1CS Constraints"]

    subgraph Prover["Prover Pipeline (CPU / WASM-threads / WebGPU)"]
        E --> F["Commit cm_1: ROM + Regs + RAM + Execution Trace"]
        F --> G["Fiat-Shamir (BLAKE3): Challenges alpha, beta, gamma"]
        G --> H["Offline Memory Checking: Grand Products over GF(2^128)"]
        G --> I["GKR & Zerocheck (ligerito-bitz / WGSL)"]
        H --> J["Commit cm_2: Phase 2 Grand-Product Witness"]
        I --> K["Ring Switch & BitZ PCS Openings"]
        J --> K
        K --> L["Ligerito Additive FFT / RS + BLAKE3 Merkle"]
    end

    D --> M["BitzVmProof / VmProof (Release128, Fast or Hvzk)"]
    L --> M
    M --> N["Verifier: verify_vm_bitz / verify_vm (Shape + Sumcheck + Queries)"]
```

## Supported ISA & Gas Schedule

- **37 RV32I opcodes** (1 cycle per instruction): full ALU, shifts, comparisons, branches, `LUI`, `JAL`, `JALR`, word/halfword/byte loads & stores (`LW`, `LH`, `LHU`, `LB`, `LBU`, `SW`, `SH`, `SB`), and `Halt`.
- **ELF32 loader (`Program::from_elf_with_ram`):** supports little-endian `ET_EXEC` / `EM_RISCV` binaries with arbitrary 4-byte-aligned `p_vaddr` / `e_entry`, `.rodata`/`.data`/`.bss` `PT_LOAD` segments, `AUIPC` lowered at the linked PC, `FENCE`/`FENCE.I` lowered to `NOP`, and `ECALL`/`EBREAK` lowered to `Halt`.
- **In-circuit gas cost schedule** (bound in `Statement`: `gas_limit`, `expected_gas_used`, `expected_out_of_gas`):
  - `Halt`: **0**
  - ALU / shifts / compares / `LUI`: **1**
  - Branches / `JAL` / `JALR`: **2**
  - RAM loads & stores: **3**
- If `gas_used + op_cost > gas_limit`, execution traps deterministically with `expected_out_of_gas = true`, freezes `pc`, and suppresses all register/RAM writes.

## Compiling a `#![no_std]` Rust Guest

A minimal guest crate lives in `ligerito-vm/examples/guest/` with `link.ld` (`.text` at `0x0001_0000`, `.rodata`/`.data` at `0x0010_0000`, private advice/stack at `0x0020_0000..0x0020_0100`):

```bash
cd ligerito-vm/examples/guest
cargo build --offline --release -Z build-std=core --target riscv32i-unknown-none-elf
```

## Running the Examples

```bash
# 1. Compiled #![no_std] Rust RV32I guest ELF (full run + OutOfGas HVZK proof)
cargo run --offline --release -p ligerito-vm --example rust_guest_hvzk

# 2. Gas-metered rollup transfer, atomic OutOfGas revert, and forgery checks
cargo run --offline --release -p ligerito-vm --example gas_metered_rollup_tx

# 3. Relocated ELF32 (0x10000) sub-word packet codec (LB/LBU/LH/LHU/SB/SH + AUIPC/JAL/JALR)
cargo run --offline --release -p ligerito-vm --example subword_byte_codec

# 4. SectorLambda 8-bit BLC Krivine VM running reverse.Blc & John Tromp's 112-byte bf.Blc Brainfuck interpreter
cargo run --offline --release -p ligerito-vm --example blc_brainfuck_vm
```

## Differential Fuzzer (`simulate()` vs BitZ circuit)

```bash
VM_FUZZ_CASES=32 cargo test --release -p ligerito-vm --test differential
```
Generates random well-formed RV32IM programs (16..=256 instructions covering all 45 `Instr` variants), verifies `prove_vm_bitz_with_rate` / `verify_vm_bitz` at rates 1 and 3, and asserts mutated statements/proofs reject without panicking. Failures persist under `ligerito-vm/proptest-regressions/`.
