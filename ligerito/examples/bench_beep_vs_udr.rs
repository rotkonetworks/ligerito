use std::marker::PhantomData;
use std::time::Instant;

use ligerito::{
    analyze_beep, beep_config_16, beep_config_16_verifier, beep_config_20, beep_config_20_verifier,
    beep_config_24, beep_config_24_verifier, hardcoded_config_16, hardcoded_config_16_verifier,
    hardcoded_config_20, hardcoded_config_20_verifier, hardcoded_config_24,
    hardcoded_config_24_verifier, prove, prove_beep, verify, verify_beep, BeepProverConfig,
    BeepVerifierConfig, ProverConfig, VerifierConfig,
};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryElem32 as T};

fn run_pair(
    label: &str,
    udr_cfg: ProverConfig<T, F>,
    udr_vcfg: VerifierConfig,
    beep_cfg: BeepProverConfig<T, F>,
    beep_vcfg: BeepVerifierConfig,
) {
    let n = 1usize << udr_vcfg.poly_log_size();
    let poly: Vec<T> = (0..n)
        .map(|i| T::from((i as u32).wrapping_mul(0x9e37_79b1)))
        .collect();

    // Warmup
    let p_u = prove(&udr_cfg, &poly).unwrap();
    assert!(verify(&udr_vcfg, &p_u).unwrap());
    let p_b = prove_beep(&beep_cfg, &poly).unwrap();
    assert!(verify_beep(&beep_vcfg, &p_b).unwrap());

    let t0 = Instant::now();
    let p_u = prove(&udr_cfg, &poly).unwrap();
    let udr_p_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    assert!(verify(&udr_vcfg, &p_u).unwrap());
    let udr_v_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let p_b = prove_beep(&beep_cfg, &poly).unwrap();
    let beep_p_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let t3 = Instant::now();
    assert!(verify_beep(&beep_vcfg, &p_b).unwrap());
    let beep_v_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let rep = analyze_beep(&beep_vcfg);
    let u_sz = p_u.size_of();
    let b_sz = p_b.size_of();
    let delta_pct = ((b_sz as f64 / u_sz as f64) - 1.0) * 100.0;
    println!(
        "{label}: UDR  prove={udr_p_ms:.2}ms verify={udr_v_ms:.3}ms size={:.2} KiB ({u_sz} B)",
        u_sz as f64 / 1024.0
    );
    println!(
        "{label}: BEEP prove={beep_p_ms:.2}ms verify={beep_v_ms:.3}ms size={:.2} KiB ({b_sz} B, {delta_pct:+.1}%) [min_q={:.1}b, min_fold={:.1}b, affine={:.1}b]",
        b_sz as f64 / 1024.0,
        rep.min_query_bits,
        rep.min_beep_fold_bits,
        rep.affine_beep_fold_bits,
    );
}

fn main() {
    run_pair(
        "2^16",
        hardcoded_config_16(PhantomData, PhantomData),
        hardcoded_config_16_verifier(),
        beep_config_16(),
        beep_config_16_verifier(),
    );
    run_pair(
        "2^20",
        hardcoded_config_20(PhantomData, PhantomData),
        hardcoded_config_20_verifier(),
        beep_config_20(),
        beep_config_20_verifier(),
    );
    run_pair(
        "2^24",
        hardcoded_config_24(PhantomData, PhantomData),
        hardcoded_config_24_verifier(),
        beep_config_24(),
        beep_config_24_verifier(),
    );
}
