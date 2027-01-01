//! WebGPU vs CPU RV32IM zkVM benchmark harness with per-phase timing breakdown.
//!
//! Run on a discrete GPU (e.g. AMD RX 9070 XT over Vulkan/RADV):
//! ```bash
//! cargo run --release -p ligerito-vm --features webgpu --example bench_webgpu_zkvm -- \
//!     --cycles 32,256,1024,4096 --rate 3 --grind 4 --warmup 1 --runs 3
//! ```
//!
//! Add `--features webgpu,profile` to also emit fine-grained stderr traces from Ligerito/BitZ.

use std::time::Instant;

use ligerito_vm::{
    prove_vm_bitz_with_rate_profiled, prove_vm_bitz_with_rate_webgpu_profiled, simulate,
    verify_vm_bitz, AdmissionPolicy, BitzVmProof, BitzVmTimings, Instr, Program, WebGpuBitzPcs,
};

#[derive(Debug, Clone)]
struct BenchConfig {
    cycles: Vec<usize>,
    log_inv_rate: usize,
    grind_bits: u32,
    policy: AdmissionPolicy,
    warmup: usize,
    runs: usize,
    run_cpu: bool,
    run_gpu: bool,
    verify: bool,
    json: bool,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            cycles: vec![32, 256, 1024],
            log_inv_rate: 3,
            grind_bits: 4,
            policy: AdmissionPolicy::Release128,
            warmup: 1,
            runs: 1,
            run_cpu: true,
            run_gpu: true,
            verify: true,
            json: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: bench_webgpu_zkvm [OPTIONS]

Options:
  --cycles <list>      Comma-separated power-of-two cycle counts >= 32 (default: 32,256,1024)
  --rate <1..=4>       log2(inverse RS rate): 1=1/2, 2=1/4, 3=1/8, 4=1/16 (default: 3)
  --grind <bits>       Fiat-Shamir PoW grinding bits (default: 4)
  --policy <name>      release128 | release100 | experimental (default: release128)
  --warmup <n>         Warmup iterations per backend per size (default: 1)
  --runs <n>           Measured iterations per backend per size, reports median (default: 1)
  --cpu-only           Run only the CPU prover
  --gpu-only           Run only the WebGPU prover
  --skip-verify        Skip verify_vm_bitz timing check
  --json               Also emit a machine-readable JSON summary at the end
  -h, --help           Show this help message"
    );
}

fn parse_args() -> Result<BenchConfig, String> {
    let mut cfg = BenchConfig::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--cycles" => {
                i += 1;
                let raw = args.get(i).ok_or("--cycles requires a value")?;
                let mut parsed = Vec::new();
                for part in raw.split(',') {
                    let n: usize = part
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid cycle count '{part}'"))?;
                    if n < 32 || !n.is_power_of_two() {
                        return Err(format!("cycle count {n} must be a power of two >= 32"));
                    }
                    parsed.push(n);
                }
                if parsed.is_empty() {
                    return Err("--cycles list cannot be empty".into());
                }
                cfg.cycles = parsed;
            }
            "--rate" => {
                i += 1;
                let raw = args.get(i).ok_or("--rate requires a value")?;
                let r: usize = raw.parse().map_err(|_| format!("invalid rate '{raw}'"))?;
                if !(1..=4).contains(&r) {
                    return Err(format!("--rate {r} must be in 1..=4"));
                }
                cfg.log_inv_rate = r;
            }
            "--grind" => {
                i += 1;
                let raw = args.get(i).ok_or("--grind requires a value")?;
                cfg.grind_bits = raw
                    .parse()
                    .map_err(|_| format!("invalid grind bits '{raw}'"))?;
            }
            "--policy" => {
                i += 1;
                let raw = args.get(i).ok_or("--policy requires a value")?;
                cfg.policy = match raw.to_ascii_lowercase().as_str() {
                    "release128" | "128" => AdmissionPolicy::Release128,
                    "release100" | "100" => AdmissionPolicy::Release100,
                    "experimental" | "exp" => AdmissionPolicy::Experimental,
                    _ => return Err(format!("unknown policy '{raw}'")),
                };
            }
            "--warmup" => {
                i += 1;
                let raw = args.get(i).ok_or("--warmup requires a value")?;
                cfg.warmup = raw.parse().map_err(|_| format!("invalid warmup '{raw}'"))?;
            }
            "--runs" => {
                i += 1;
                let raw = args.get(i).ok_or("--runs requires a value")?;
                let n: usize = raw.parse().map_err(|_| format!("invalid runs '{raw}'"))?;
                if n == 0 {
                    return Err("--runs must be >= 1".into());
                }
                cfg.runs = n;
            }
            "--cpu-only" => {
                cfg.run_cpu = true;
                cfg.run_gpu = false;
            }
            "--gpu-only" => {
                cfg.run_cpu = false;
                cfg.run_gpu = true;
            }
            "--skip-verify" => {
                cfg.verify = false;
            }
            "--json" => {
                cfg.json = true;
            }
            other => return Err(format!("unknown argument '{other}' (use --help)")),
        }
        i += 1;
    }
    Ok(cfg)
}

/// Realistic RV32IM benchmark workload exercising ALU (`Add`, `Xor`, `Addi`), RV32M (`Mul`),
/// and RAM offline memory checking (`Lw`, `Sw`).
///
/// Iteration count is supplied via `init_regs[4]` so arbitrary power-of-two `num_cycles >= 32`
/// can be benchmarked without 12-bit immediate overflow:
/// - Setup: 5 cycles (`0x00..=0x10`)
/// - Loop body: 8 cycles/iter (`0x14..=0x30`)
/// - Exit branch + Halt: 2 cycles (`0x14`, `0x34`)
/// Total active cycles = `8 * iters + 7`; setting `iters = (num_cycles / 8) - 1` uses
/// `num_cycles - 1` active cycles and halts cleanly on the final cycle.
fn rv32im_workload_program() -> Program {
    Program::new(vec![
        Instr::Lui { rd: 1, imm: 0x1000 },          // 0x00: x1 = 0x1000 (RAM base)
        Instr::Addi { rd: 2, rs1: 0, imm: 1 },      // 0x04: x2 = acc_a = 1
        Instr::Addi { rd: 3, rs1: 0, imm: 3 },      // 0x08: x3 = acc_b = 3
        Instr::Addi { rd: 5, rs1: 0, imm: 7 },      // 0x0c: x5 = mul_k = 7
        Instr::Sw { rs1: 1, rs2: 2, offset: 0 },    // 0x10: ram[0x1000] = x2
        // loop (0x14):
        Instr::Beq { rs1: 4, rs2: 0, offset: 32 },  // 0x14: if x4 == 0 -> 0x34 (Halt)
        Instr::Lw { rd: 6, rs1: 1, offset: 0 },     // 0x18: x6 = ram[0x1000]
        Instr::Mul { rd: 7, rs1: 2, rs2: 5 },       // 0x1c: x7 = x2 * 7 (RV32M)
        Instr::Add { rd: 2, rs1: 6, rs2: 3 },       // 0x20: x2 = x6 + x3
        Instr::Xor { rd: 3, rs1: 3, rs2: 7 },       // 0x24: x3 ^= x7 (GF(2) bitwise)
        Instr::Sw { rs1: 1, rs2: 2, offset: 0 },    // 0x28: ram[0x1000] = x2
        Instr::Addi { rd: 4, rs1: 4, imm: -1 },     // 0x2c: x4 -= 1
        Instr::Jal { rd: 0, offset: -28 },          // 0x30: -> 0x14
        Instr::Halt,                                // 0x34
    ])
    .expect("valid RV32IM benchmark program")
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn median_timings(samples: &[BitzVmTimings]) -> BitzVmTimings {
    let pick = |f: fn(&BitzVmTimings) -> f64| -> f64 {
        let mut v: Vec<f64> = samples.iter().map(f).collect();
        median(&mut v)
    };
    BitzVmTimings {
        fill_witness_ms: pick(|t| t.fill_witness_ms),
        build_r1cs_ms: pick(|t| t.build_r1cs_ms),
        cm1_bitify_pack_ms: pick(|t| t.cm1_bitify_pack_ms),
        cm1_commit_ms: pick(|t| t.cm1_commit_ms),
        r1cs_zerocheck_ms: pick(|t| t.r1cs_zerocheck_ms),
        bitwise_zerocheck_ms: pick(|t| t.bitwise_zerocheck_ms),
        cm2_build_pack_ms: pick(|t| t.cm2_build_pack_ms),
        cm2_commit_ms: pick(|t| t.cm2_commit_ms),
        cm2_claims_ms: pick(|t| t.cm2_claims_ms),
        cm2_open_ms: pick(|t| t.cm2_open_ms),
        ring_switch_if_ms: pick(|t| t.ring_switch_if_ms),
        cm1_gkr_ms: pick(|t| t.cm1_gkr_ms),
        cm1_open_ms: pick(|t| t.cm1_open_ms),
        total_ms: pick(|t| t.total_ms),
    }
}

fn assert_proofs_bit_exact(cpu: &BitzVmProof, gpu: &BitzVmProof) {
    assert_eq!(
        gpu.cm1_proof.pcs.proof.initial_ligero_cm.root.root,
        cpu.cm1_proof.pcs.proof.initial_ligero_cm.root.root,
        "cm1 root mismatch between CPU and WebGPU"
    );
    assert_eq!(
        gpu.cm1_proof.pcs.grind_nonces, cpu.cm1_proof.pcs.grind_nonces,
        "cm1 grind nonces mismatch"
    );
    assert_eq!(
        gpu.cm1_proof.pcs.proof.sumcheck_transcript.transcript,
        cpu.cm1_proof.pcs.proof.sumcheck_transcript.transcript,
        "cm1 sumcheck transcript mismatch"
    );
    assert_eq!(
        gpu.cm2_proof.proof.initial_ligero_cm.root.root,
        cpu.cm2_proof.proof.initial_ligero_cm.root.root,
        "cm2 root mismatch between CPU and WebGPU"
    );
    assert_eq!(
        gpu.cm2_proof.grind_nonces, cpu.cm2_proof.grind_nonces,
        "cm2 grind nonces mismatch"
    );
    assert_eq!(
        gpu.cm2_proof.proof.sumcheck_transcript.transcript,
        cpu.cm2_proof.proof.sumcheck_transcript.transcript,
        "cm2 sumcheck transcript mismatch"
    );
    assert_eq!(
        gpu.if_col_claims, cpu.if_col_claims,
        "interface column claims mismatch"
    );
}

struct SizeSummary {
    num_cycles: usize,
    log1: u32,
    log2: u32,
    queries: u32,
    proof_kib: f64,
    cpu: Option<BitzVmTimings>,
    gpu: Option<BitzVmTimings>,
    verify_ms: Option<f64>,
    bit_exact: Option<bool>,
}

fn fmt_opt_ms(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:>10.2}"),
        None => format!("{:>10}", "-"),
    }
}

fn fmt_speedup(cpu: Option<f64>, gpu: Option<f64>) -> String {
    match (cpu, gpu) {
        (Some(c), Some(g)) if g > 0.0 => format!("{:>8.2}x", c / g),
        _ => format!("{:>9}", "-"),
    }
}

fn fmt_share(part: Option<f64>, total: Option<f64>) -> String {
    match (part, total) {
        (Some(p), Some(t)) if t > 0.0 => format!("{:>6.1}%", 100.0 * p / t),
        _ => format!("{:>7}", "-"),
    }
}

fn print_phase_table(s: &SizeSummary, log_inv_rate: usize, grind_bits: u32) {
    println!(
        "\n=== RV32IM zkVM: num_cycles={} (log1={}, log2={}, rate=1/{}, Q={}, grind={}b) ===",
        s.num_cycles,
        s.log1,
        s.log2,
        1usize << log_inv_rate,
        s.queries,
        grind_bits
    );
    println!(
        "{:<30} {:>10} {:>10} {:>9} {:>7}  {}",
        "Phase", "CPU (ms)", "GPU (ms)", "Speedup", "Share", "Exec"
    );
    println!("{}", "-".repeat(76));

    let rows: [(&str, fn(&BitzVmTimings) -> f64, &str); 13] = [
        ("fill_witness", |t| t.fill_witness_ms, "CPU"),
        ("build_r1cs", |t| t.build_r1cs_ms, "CPU"),
        ("cm1: bitify + pack", |t| t.cm1_bitify_pack_ms, "CPU"),
        ("cm1: commit (RS + Merkle)", |t| t.cm1_commit_ms, "GPU"),
        ("r1cs zerocheck (2 primes)", |t| t.r1cs_zerocheck_ms, "CPU"),
        ("bitwise zerocheck", |t| t.bitwise_zerocheck_ms, "CPU"),
        ("cm2: build + pack", |t| t.cm2_build_pack_ms, "CPU"),
        ("cm2: commit (RS + Merkle)", |t| t.cm2_commit_ms, "GPU"),
        ("cm2: claims (fac + gp + if)", |t| t.cm2_claims_ms, "CPU"),
        ("cm2: open (fold + sumcheck)", |t| t.cm2_open_ms, "GPU"),
        ("ring-switch if claims", |t| t.ring_switch_if_ms, "CPU"),
        ("cm1: GKR (2 primes)", |t| t.cm1_gkr_ms, "GPU"),
        ("cm1: open (fold + sumcheck)", |t| t.cm1_open_ms, "GPU"),
    ];

    let share_base = s
        .gpu
        .map(|t| t.total_ms)
        .or_else(|| s.cpu.map(|t| t.total_ms));

    for (label, getter, exec) in rows {
        let c = s.cpu.as_ref().map(getter);
        let g = s.gpu.as_ref().map(getter);
        let ref_val = g.or(c);
        println!(
            "{:<30} {} {} {} {}  [{}]",
            label,
            fmt_opt_ms(c),
            fmt_opt_ms(g),
            fmt_speedup(c, g),
            fmt_share(ref_val, share_base),
            exec
        );
    }

    println!("{}", "-".repeat(76));
    let c_tot = s.cpu.map(|t| t.total_ms);
    let g_tot = s.gpu.map(|t| t.total_ms);
    let c_gpu_part = s.cpu.map(|t| t.gpu_accelerated_ms());
    let g_gpu_part = s.gpu.map(|t| t.gpu_accelerated_ms());
    let c_cpu_part = s.cpu.map(|t| t.cpu_only_ms());
    let g_cpu_part = s.gpu.map(|t| t.cpu_only_ms());

    println!(
        "{:<30} {} {} {} {:>7}",
        "TOTAL prove",
        fmt_opt_ms(c_tot),
        fmt_opt_ms(g_tot),
        fmt_speedup(c_tot, g_tot),
        "100.0%"
    );
    println!(
        "{:<30} {} {} {} {}",
        "  - GPU-accelerated phases",
        fmt_opt_ms(c_gpu_part),
        fmt_opt_ms(g_gpu_part),
        fmt_speedup(c_gpu_part, g_gpu_part),
        fmt_share(g_gpu_part.or(c_gpu_part), share_base),
    );
    println!(
        "{:<30} {} {} {} {}",
        "  - CPU-only phases",
        fmt_opt_ms(c_cpu_part),
        fmt_opt_ms(g_cpu_part),
        fmt_speedup(c_cpu_part, g_cpu_part),
        fmt_share(g_cpu_part.or(c_cpu_part), share_base),
    );

    let verify_str = match s.verify_ms {
        Some(v) => format!("{v:.2} ms"),
        None => "skipped".to_string(),
    };
    let exact_str = match s.bit_exact {
        Some(true) => "OK",
        Some(false) => "MISMATCH",
        None => "n/a",
    };
    println!(
        "Verify (CPU): {verify_str} | Proof size: {:.1} KiB | Bit-exact CPU==GPU: {exact_str}",
        s.proof_kib
    );
}

fn print_summary_table(summaries: &[SizeSummary]) {
    println!("\n=== Summary ===");
    println!(
        "{:<8} {:>10} {:>10} {:>10} {:>9} {:>9} {:>10} {:>10}",
        "Cycles", "CPU (ms)", "GPU (ms)", "Total x", "GPU-ph x", "Verify", "Size KiB", "GPU cyc/s"
    );
    println!("{}", "-".repeat(84));
    for s in summaries {
        let c_tot = s.cpu.map(|t| t.total_ms);
        let g_tot = s.gpu.map(|t| t.total_ms);
        let c_gp = s.cpu.map(|t| t.gpu_accelerated_ms());
        let g_gp = s.gpu.map(|t| t.gpu_accelerated_ms());
        let ver = match s.verify_ms {
            Some(v) => format!("{v:>7.2}ms"),
            None => format!("{:>9}", "-"),
        };
        let cyc_s = match g_tot.or(c_tot) {
            Some(ms) if ms > 0.0 => format!("{:>10.1}", (s.num_cycles as f64) * 1000.0 / ms),
            _ => format!("{:>10}", "-"),
        };
        println!(
            "{:<8} {} {} {} {} {} {:>10.1} {}",
            s.num_cycles,
            fmt_opt_ms(c_tot),
            fmt_opt_ms(g_tot),
            fmt_speedup(c_tot, g_tot),
            fmt_speedup(c_gp, g_gp),
            ver,
            s.proof_kib,
            cyc_s
        );
    }
}

fn print_json(adapter: &str, backend: &str, cfg: &BenchConfig, summaries: &[SizeSummary]) {
    println!("\n=== JSON ===");
    println!("{{");
    println!("  \"adapter\": {:?},", adapter);
    println!("  \"backend\": {:?},", backend);
    println!("  \"log_inv_rate\": {},", cfg.log_inv_rate);
    println!("  \"grind_bits\": {},", cfg.grind_bits);
    println!("  \"runs\": {},", cfg.runs);
    println!("  \"results\": [");
    for (idx, s) in summaries.iter().enumerate() {
        let comma = if idx + 1 < summaries.len() { "," } else { "" };
        println!("    {{");
        println!("      \"num_cycles\": {},", s.num_cycles);
        println!("      \"log1\": {},", s.log1);
        println!("      \"log2\": {},", s.log2);
        println!("      \"queries\": {},", s.queries);
        println!("      \"proof_kib\": {:.2},", s.proof_kib);
        if let Some(v) = s.verify_ms {
            println!("      \"verify_ms\": {:.3},", v);
        }
        if let Some(t) = s.cpu {
            println!(
                "      \"cpu\": {{\"total_ms\": {:.3}, \"gpu_phases_ms\": {:.3}, \"cpu_phases_ms\": {:.3}, \"cm1_commit_ms\": {:.3}, \"cm2_commit_ms\": {:.3}, \"cm2_open_ms\": {:.3}, \"cm1_gkr_ms\": {:.3}, \"cm1_open_ms\": {:.3}}},",
                t.total_ms,
                t.gpu_accelerated_ms(),
                t.cpu_only_ms(),
                t.cm1_commit_ms,
                t.cm2_commit_ms,
                t.cm2_open_ms,
                t.cm1_gkr_ms,
                t.cm1_open_ms
            );
        }
        if let Some(t) = s.gpu {
            println!(
                "      \"gpu\": {{\"total_ms\": {:.3}, \"gpu_phases_ms\": {:.3}, \"cpu_phases_ms\": {:.3}, \"cm1_commit_ms\": {:.3}, \"cm2_commit_ms\": {:.3}, \"cm2_open_ms\": {:.3}, \"cm1_gkr_ms\": {:.3}, \"cm1_open_ms\": {:.3}}}",
                t.total_ms,
                t.gpu_accelerated_ms(),
                t.cpu_only_ms(),
                t.cm1_commit_ms,
                t.cm2_commit_ms,
                t.cm2_open_ms,
                t.cm1_gkr_ms,
                t.cm1_open_ms
            );
        } else {
            println!("      \"gpu\": null");
        }
        println!("    }}{comma}");
    }
    println!("  ]");
    println!("}}");
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            std::process::exit(2);
        }
    };

    #[cfg(feature = "parallel")]
    let cpu_threads = rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    let cpu_threads = 1usize;

    let gpu_pcs = if cfg.run_gpu {
        let t_init = Instant::now();
        let pcs = WebGpuBitzPcs::new().expect("WebGPU adapter required (use --cpu-only to skip GPU)");
        let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
        let caps = &pcs.device().capabilities;
        println!(
            "Hardware: CPU={} threads | GPU=\"{}\" ({}) | max_buf={} MiB | max_bind={} MiB | wg_x={} | init={:.1} ms",
            cpu_threads,
            caps.adapter_name,
            caps.backend,
            caps.max_buffer_size / (1024 * 1024),
            caps.max_storage_buffer_binding_size / (1024 * 1024),
            caps.max_compute_workgroup_size_x,
            init_ms
        );
        Some(pcs)
    } else {
        println!("Hardware: CPU={} threads | GPU=disabled (--cpu-only)", cpu_threads);
        None
    };

    let program = rv32im_workload_program();
    let mut summaries = Vec::with_capacity(cfg.cycles.len());

    for &num_cycles in &cfg.cycles {
        let iters = (num_cycles / 8) - 1;
        let mut init_regs = [0u32; 32];
        init_regs[4] = iters as u32;
        let (stmt, _trace) = simulate(
            &program,
            num_cycles,
            init_regs,
            vec![(0x1000, 0)],
            0,
            &[],
            u32::MAX,
        )
        .expect("simulate RV32IM benchmark workload");

        let mut cpu_proof_last: Option<BitzVmProof> = None;
        let mut gpu_proof_last: Option<BitzVmProof> = None;

        let cpu_timings = if cfg.run_cpu {
            for _ in 0..cfg.warmup {
                let _ = prove_vm_bitz_with_rate_profiled(
                    &program,
                    &stmt,
                    cfg.policy,
                    cfg.grind_bits,
                    cfg.log_inv_rate,
                )
                .expect("CPU warmup prove failed");
            }
            let mut samples = Vec::with_capacity(cfg.runs);
            for _ in 0..cfg.runs {
                let (proof, t) = prove_vm_bitz_with_rate_profiled(
                    &program,
                    &stmt,
                    cfg.policy,
                    cfg.grind_bits,
                    cfg.log_inv_rate,
                )
                .expect("CPU prove failed");
                cpu_proof_last = Some(proof);
                samples.push(t);
            }
            Some(median_timings(&samples))
        } else {
            None
        };

        let gpu_timings = if let Some(pcs) = gpu_pcs.as_ref() {
            for _ in 0..cfg.warmup {
                let _ = prove_vm_bitz_with_rate_webgpu_profiled(
                    pcs,
                    &program,
                    &stmt,
                    cfg.policy,
                    cfg.grind_bits,
                    cfg.log_inv_rate,
                )
                .expect("WebGPU warmup prove failed");
            }
            let mut samples = Vec::with_capacity(cfg.runs);
            for _ in 0..cfg.runs {
                let (proof, t) = prove_vm_bitz_with_rate_webgpu_profiled(
                    pcs,
                    &program,
                    &stmt,
                    cfg.policy,
                    cfg.grind_bits,
                    cfg.log_inv_rate,
                )
                .expect("WebGPU prove failed");
                gpu_proof_last = Some(proof);
                samples.push(t);
            }
            Some(median_timings(&samples))
        } else {
            None
        };

        let bit_exact = match (cpu_proof_last.as_ref(), gpu_proof_last.as_ref()) {
            (Some(c), Some(g)) => {
                assert_proofs_bit_exact(c, g);
                Some(true)
            }
            _ => None,
        };

        let ref_proof = gpu_proof_last
            .as_ref()
            .or(cpu_proof_last.as_ref())
            .expect("at least one backend must run");

        let verify_ms = if cfg.verify {
            let t0 = Instant::now();
            verify_vm_bitz(&program, &stmt, ref_proof, cfg.policy)
                .expect("verify_vm_bitz failed on benchmark proof");
            Some(t0.elapsed().as_secs_f64() * 1e3)
        } else {
            None
        };

        let summary = SizeSummary {
            num_cycles,
            log1: ref_proof.log1,
            log2: ref_proof.log2,
            queries: ref_proof.queries,
            proof_kib: ref_proof.approx_byte_size() as f64 / 1024.0,
            cpu: cpu_timings,
            gpu: gpu_timings,
            verify_ms,
            bit_exact,
        };
        print_phase_table(&summary, cfg.log_inv_rate, cfg.grind_bits);
        summaries.push(summary);
    }

    print_summary_table(&summaries);

    if cfg.json {
        let (adapter, backend) = match gpu_pcs.as_ref() {
            Some(pcs) => (
                pcs.device().capabilities.adapter_name.as_str(),
                pcs.device().capabilities.backend.as_str(),
            ),
            None => ("disabled", "cpu"),
        };
        print_json(adapter, backend, &cfg, &summaries);
    }
}
