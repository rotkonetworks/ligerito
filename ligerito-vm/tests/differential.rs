//! Differential fuzzer between `ligerito_vm::simulate` and the BitZ-native RV32IM circuit.
//!
//! Generates well-formed random RV32IM programs (16..=256 instructions covering all 45 `Instr`
//! variants; note `AUIPC` is lowered at link time in `elf.rs`), verifies `prove_vm_bitz_with_rate`
//! and `verify_vm_bitz` at both rate 1 (`log_inv_rate = 1`) and rate 3 (`log_inv_rate = 3`), and
//! verifies that single-field mutations to the `Statement` or `BitzVmProof` are cleanly rejected
//! without panicking.

use ligerito_vm::isa::NUM_OPCODES;
use ligerito_vm::{
    prove_vm_bitz_with_rate, simulate, verify_vm_bitz, AdmissionPolicy, BitzVmProof, Instr,
    Program, Statement,
};
use proptest::prelude::*;
use proptest::test_runner::{Config, FileFailurePersistence};

/// Base address of the small public RAM window used by generated programs.
const RAM_BASE: u32 = 0x0010_0000;
/// Number of initialized 32-bit words in public RAM.
const RAM_WORDS: usize = 8;
/// Dedicated register holding `RAM_BASE`; never targeted by `rd`.
const RAM_BASE_REG: u8 = 31;
/// Disjoint 4-byte-aligned advice base (unused; `advice_words == 0` for BitZ proofs).
const ADVICE_BASE: u32 = 0x0020_0000;
/// Soundness policy used during differential proving (fast with `grind_bits = 0`).
const POLICY: AdmissionPolicy = AdmissionPolicy::Release100;
/// Grinding bits used for differential fuzzing so proving stays fast in CI.
const GRIND_BITS: u32 = 0;
/// Default number of fuzz cases when `VM_FUZZ_CASES` is unset.
const DEFAULT_FUZZ_CASES: u32 = 32;

fn fuzz_cases() -> u32 {
    std::env::var("VM_FUZZ_CASES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_FUZZ_CASES)
}

#[derive(Clone, Debug)]
struct InstrSpec {
    op: u8,
    rd: u8,
    rs1: u8,
    rs2: u8,
    imm: i32,
    shamt: u8,
    target_frac: u16,
    ram_byte_off: u8,
}

#[derive(Clone, Copy, Debug)]
enum StmtMutation {
    FinalReg { reg_idx: usize, xor_mask: u32 },
    GasUsed { delta: u32 },
    FinalRam { word_idx: usize, xor_mask: u32 },
    OutOfGas,
}

#[derive(Clone, Copy, Debug)]
enum ProofMutation {
    FinalPc,
    FinalRegTs { reg_idx: usize },
    FinalRomTs { pc_idx: usize },
    PubFinalRamTs { word_idx: usize },
    IfColClaim { col_idx: usize },
    LogInvRate,
    NumCycles,
    GrindBits,
}

#[derive(Clone, Debug)]
struct FuzzCase {
    initial_regs: [u32; 32],
    initial_ram_words: [u32; RAM_WORDS],
    specs: Vec<InstrSpec>,
    /// When `Some(g)`, run with a tight gas limit to exercise the `OutOfGas` path.
    tight_gas_limit: Option<u32>,
    stmt_mutation: StmtMutation,
    proof_mutation: ProofMutation,
}

fn edge_u32() -> impl Strategy<Value = u32> {
    prop_oneof![
        4 => prop_oneof![
            Just(0u32),
            Just(1u32),
            Just(u32::MAX),
            Just(i32::MIN as u32),
            Just(i32::MAX as u32),
            Just(2u32),
            Just(0x8000_0001u32),
            Just(0x7fff_fffeu32),
            (0u32..32).prop_map(|k| 1u32 << k),
            (0u32..32).prop_map(|k| (1u32 << k).wrapping_neg()),
        ],
        2 => any::<u32>(),
    ]
}

fn signed_imm12() -> impl Strategy<Value = i32> {
    prop_oneof![
        2 => prop_oneof![
            Just(0i32),
            Just(1),
            Just(-1),
            Just(2),
            Just(-2),
            Just(2047),
            Just(-2048),
        ],
        2 => -2048i32..=2047,
    ]
}

fn lui_imm() -> impl Strategy<Value = i32> {
    prop_oneof![
        2 => prop_oneof![
            Just(0i32),
            Just(0x1000),
            Just(0x7fff_f000),
            Just(0x8000_0000u32 as i32),
            Just(0xffff_f000u32 as i32),
        ],
        2 => (0u32..(1u32 << 20)).prop_map(|u| (u << 12) as i32),
    ]
}

fn instr_spec_strategy() -> impl Strategy<Value = InstrSpec> {
    (
        0u8..(NUM_OPCODES as u8),
        0u8..=30,
        0u8..=31,
        0u8..=31,
        signed_imm12(),
        lui_imm(),
        0u8..32,
        any::<u16>(),
        0u8..((RAM_WORDS * 4) as u8),
    )
        .prop_map(|(op, rd, rs1, rs2, imm12, uimm, shamt, target_frac, ram_byte_off)| {
            let imm = if op == 19 { uimm } else { imm12 };
            InstrSpec {
                op,
                rd,
                rs1,
                rs2,
                imm,
                shamt,
                target_frac,
                ram_byte_off,
            }
        })
}

fn stmt_mutation_strategy() -> impl Strategy<Value = StmtMutation> {
    prop_oneof![
        (1usize..32, 1u32..=u32::MAX)
            .prop_map(|(reg_idx, xor_mask)| StmtMutation::FinalReg { reg_idx, xor_mask }),
        (1u32..=64).prop_map(|delta| StmtMutation::GasUsed { delta }),
        (0usize..RAM_WORDS, 1u32..=u32::MAX)
            .prop_map(|(word_idx, xor_mask)| StmtMutation::FinalRam { word_idx, xor_mask }),
        Just(StmtMutation::OutOfGas),
    ]
}

fn proof_mutation_strategy() -> impl Strategy<Value = ProofMutation> {
    prop_oneof![
        Just(ProofMutation::FinalPc),
        (0usize..32).prop_map(|reg_idx| ProofMutation::FinalRegTs { reg_idx }),
        (0usize..16).prop_map(|pc_idx| ProofMutation::FinalRomTs { pc_idx }),
        (0usize..RAM_WORDS).prop_map(|word_idx| ProofMutation::PubFinalRamTs { word_idx }),
        (0usize..32).prop_map(|col_idx| ProofMutation::IfColClaim { col_idx }),
        Just(ProofMutation::LogInvRate),
        Just(ProofMutation::NumCycles),
        Just(ProofMutation::GrindBits),
    ]
}

fn fuzz_case_strategy() -> impl Strategy<Value = FuzzCase> {
    (
        prop::array::uniform32(edge_u32()),
        prop::array::uniform8(edge_u32()),
        prop::collection::vec(instr_spec_strategy(), 15..=255),
        prop_oneof![
            5 => Just(None),
            1 => (1u32..=48).prop_map(Some),
        ],
        stmt_mutation_strategy(),
        proof_mutation_strategy(),
    )
        .prop_map(
            |(mut initial_regs, initial_ram_words, specs, tight_gas_limit, stmt_mutation, proof_mutation)| {
                initial_regs[0] = 0;
                initial_regs[RAM_BASE_REG as usize] = RAM_BASE;
                FuzzCase {
                    initial_regs,
                    initial_ram_words,
                    specs,
                    tight_gas_limit,
                    stmt_mutation,
                    proof_mutation,
                }
            },
        )
}

/// Forward target index strictly in `(idx + 1)..len` so generated programs always terminate.
fn forward_target_idx(idx: usize, len: usize, target_frac: u16) -> usize {
    let min_t = idx + 1;
    let span = len - min_t;
    min_t + ((target_frac as usize) % span)
}

fn materialize_instr(spec: &InstrSpec, idx: usize, len: usize) -> Instr {
    let rd = spec.rd;
    let rs1 = spec.rs1;
    let rs2 = spec.rs2;
    let imm = spec.imm;
    let shamt = spec.shamt & 31;
    let byte_off = spec.ram_byte_off as i32;
    let half_off = (spec.ram_byte_off & !1) as i32;
    let word_off = (spec.ram_byte_off & !3) as i32;
    let fwd_target = forward_target_idx(idx, len, spec.target_frac);
    let rel_off = ((fwd_target as i32) - (idx as i32)) * 4;
    let abs_off = (fwd_target as i32) * 4;

    match spec.op {
        // ALU reg-reg (10)
        0 => Instr::Add { rd, rs1, rs2 },
        1 => Instr::Sub { rd, rs1, rs2 },
        2 => Instr::Xor { rd, rs1, rs2 },
        3 => Instr::Or { rd, rs1, rs2 },
        4 => Instr::And { rd, rs1, rs2 },
        5 => Instr::Sll { rd, rs1, rs2 },
        6 => Instr::Srl { rd, rs1, rs2 },
        7 => Instr::Sra { rd, rs1, rs2 },
        8 => Instr::Slt { rd, rs1, rs2 },
        9 => Instr::Sltu { rd, rs1, rs2 },
        // ALU reg-imm (9)
        10 => Instr::Addi { rd, rs1, imm },
        11 => Instr::Xori { rd, rs1, imm },
        12 => Instr::Ori { rd, rs1, imm },
        13 => Instr::Andi { rd, rs1, imm },
        14 => Instr::Slli { rd, rs1, shamt },
        15 => Instr::Srli { rd, rs1, shamt },
        16 => Instr::Srai { rd, rs1, shamt },
        17 => Instr::Slti { rd, rs1, imm },
        18 => Instr::Sltiu { rd, rs1, imm },
        // Upper immediate (1)
        19 => Instr::Lui { rd, imm },
        // Branches (6) - strictly forward within program
        20 => Instr::Beq { rs1, rs2, offset: rel_off },
        21 => Instr::Bne { rs1, rs2, offset: rel_off },
        22 => Instr::Blt { rs1, rs2, offset: rel_off },
        23 => Instr::Bge { rs1, rs2, offset: rel_off },
        24 => Instr::Bltu { rs1, rs2, offset: rel_off },
        25 => Instr::Bgeu { rs1, rs2, offset: rel_off },
        // Jumps (2) - strictly forward within program (`base_pc == 0`, `rs1 == 0` for `Jalr`)
        26 => Instr::Jal { rd, offset: rel_off },
        27 => Instr::Jalr { rd, rs1: 0, offset: abs_off },
        // Word RAM (2) - aligned to initialized public RAM via `RAM_BASE_REG`
        28 => Instr::Lw { rd, rs1: RAM_BASE_REG, offset: word_off },
        29 => Instr::Sw { rs1: RAM_BASE_REG, rs2, offset: word_off },
        // Halt (1)
        30 => Instr::Halt,
        // Sub-word RAM (6)
        31 => Instr::Lb { rd, rs1: RAM_BASE_REG, offset: byte_off },
        32 => Instr::Lh { rd, rs1: RAM_BASE_REG, offset: half_off },
        33 => Instr::Lbu { rd, rs1: RAM_BASE_REG, offset: byte_off },
        34 => Instr::Lhu { rd, rs1: RAM_BASE_REG, offset: half_off },
        35 => Instr::Sb { rs1: RAM_BASE_REG, rs2, offset: byte_off },
        36 => Instr::Sh { rs1: RAM_BASE_REG, rs2, offset: half_off },
        // RV32M (8)
        37 => Instr::Mul { rd, rs1, rs2 },
        38 => Instr::Mulh { rd, rs1, rs2 },
        39 => Instr::Mulhsu { rd, rs1, rs2 },
        40 => Instr::Mulhu { rd, rs1, rs2 },
        41 => Instr::Div { rd, rs1, rs2 },
        42 => Instr::Divu { rd, rs1, rs2 },
        43 => Instr::Rem { rd, rs1, rs2 },
        44 => Instr::Remu { rd, rs1, rs2 },
        _ => Instr::Addi { rd, rs1, imm: 0 },
    }
}

fn build_program(specs: &[InstrSpec]) -> Program {
    let total_len = specs.len() + 1;
    let mut instrs = Vec::with_capacity(total_len);
    for (i, spec) in specs.iter().enumerate() {
        instrs.push(materialize_instr(spec, i, total_len));
    }
    instrs.push(Instr::Halt);
    Program::new(instrs).expect("generated program must be valid")
}

fn build_initial_ram(words: &[u32; RAM_WORDS]) -> Vec<(u32, u32)> {
    words
        .iter()
        .enumerate()
        .map(|(i, &val)| (RAM_BASE + (i as u32) * 4, val))
        .collect()
}

fn mutate_statement(stmt: &Statement, mutation: StmtMutation) -> Statement {
    let mut s = stmt.clone();
    match mutation {
        StmtMutation::FinalReg { reg_idx, xor_mask } => {
            s.expected_final_regs[reg_idx] ^= xor_mask;
        }
        StmtMutation::GasUsed { delta } => {
            s.expected_gas_used = s.expected_gas_used.wrapping_add(delta);
        }
        StmtMutation::FinalRam { word_idx, xor_mask } => {
            let idx = word_idx % s.expected_public_final_ram.len();
            s.expected_public_final_ram[idx].1 ^= xor_mask;
        }
        StmtMutation::OutOfGas => {
            s.expected_out_of_gas = !s.expected_out_of_gas;
        }
    }
    s
}

fn mutate_proof(proof: &BitzVmProof, mutation: ProofMutation) -> BitzVmProof {
    let mut p = proof.clone();
    match mutation {
        ProofMutation::FinalPc => {
            p.final_pc ^= 4;
        }
        ProofMutation::FinalRegTs { reg_idx } => {
            let idx = reg_idx % p.final_reg_ts.len();
            p.final_reg_ts[idx] = p.final_reg_ts[idx].wrapping_add(1);
        }
        ProofMutation::FinalRomTs { pc_idx } => {
            let idx = pc_idx % p.final_rom_ts.len();
            p.final_rom_ts[idx] = p.final_rom_ts[idx].wrapping_add(1);
        }
        ProofMutation::PubFinalRamTs { word_idx } => {
            let idx = word_idx % p.pub_final_ram_ts.len();
            p.pub_final_ram_ts[idx] = p.pub_final_ram_ts[idx].wrapping_add(1);
        }
        ProofMutation::IfColClaim { col_idx } => {
            let idx = col_idx % p.if_col_claims.len();
            p.if_col_claims[idx] ^= 1;
        }
        ProofMutation::LogInvRate => {
            p.log_inv_rate = if p.log_inv_rate == 1 { 3 } else { 1 };
        }
        ProofMutation::NumCycles => {
            p.num_cycles = p.num_cycles.saturating_mul(2);
        }
        ProofMutation::GrindBits => {
            p.grind_bits = p.grind_bits.wrapping_add(1);
        }
    }
    p
}

fn assert_rejected(program: &Program, stmt: &Statement, proof: &BitzVmProof, label: &str) {
    match verify_vm_bitz(program, stmt, proof, POLICY) {
        Err(_) => {}
        Ok(()) => panic!("{label}: tampered input was unexpectedly accepted"),
    }
}

#[test]
fn opcode_strategy_covers_all_supported_instr_variants() {
    let mut seen = [false; NUM_OPCODES];
    for op in 0..(NUM_OPCODES as u8) {
        let spec = InstrSpec {
            op,
            rd: 1,
            rs1: 2,
            rs2: 3,
            imm: 0,
            shamt: 1,
            target_frac: 0,
            ram_byte_off: 0,
        };
        let instr = materialize_instr(&spec, 0, 16);
        let decoded = instr.decode();
        assert_eq!(decoded.op, op as usize, "op tag mismatch for {op}");
        seen[decoded.op] = true;
    }
    assert!(
        seen.iter().all(|&b| b),
        "missing opcode coverage: {seen:?}"
    );
}

#[test]
fn differential_simulate_vs_bitz_circuit() {
    let cases = fuzz_cases();
    let cfg = Config {
        cases,
        source_file: Some(file!()),
        failure_persistence: Some(Box::new(FileFailurePersistence::Direct(
            "proptest-regressions/differential.txt",
        ))),
        ..Config::default()
    };

    let mut runner = proptest::test_runner::TestRunner::new(cfg);
    runner
        .run(&fuzz_case_strategy(), |case| {
            let program = build_program(&case.specs);
            let num_cycles = program.instrs.len().max(32).next_power_of_two();
            let initial_ram = build_initial_ram(&case.initial_ram_words);
            let gas_limit = case.tight_gas_limit.unwrap_or(u32::MAX);

            let (stmt, _trace) = simulate(
                &program,
                num_cycles,
                case.initial_regs,
                initial_ram,
                ADVICE_BASE,
                &[],
                gas_limit,
            )
            .expect("well-formed generated program must simulate cleanly");

            for rate in [1usize, 3usize] {
                let proof = prove_vm_bitz_with_rate(&program, &stmt, POLICY, GRIND_BITS, rate)
                    .unwrap_or_else(|e| panic!("prove_vm_bitz_with_rate(rate={rate}) failed: {e}"));

                if let Err(e) = verify_vm_bitz(&program, &stmt, &proof, POLICY) {
                    prop_assert!(false, "valid proof at rate={rate} failed verification: {e}");
                }

                let bad_stmt = mutate_statement(&stmt, case.stmt_mutation);
                assert_rejected(
                    &program,
                    &bad_stmt,
                    &proof,
                    &format!("rate={rate} stmt={:?}", case.stmt_mutation),
                );

                let bad_proof = mutate_proof(&proof, case.proof_mutation);
                assert_rejected(
                    &program,
                    &stmt,
                    &bad_proof,
                    &format!("rate={rate} proof={:?}", case.proof_mutation),
                );
            }
            Ok(())
        })
        .expect("differential fuzzing failed");
}
