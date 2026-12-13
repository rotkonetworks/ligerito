//! Single-core benchmark for `ligerito-veil`:
//! 1. KeyGen / Sign / Verify latency, allocations, and proof sizes (all 4 profiles)
//! 2. GF(2^128) SIMD tier comparison (AVX-512 VPCLMULQDQ vs AVX2 vs SSE vs portable)
//! 3. BLAKE3 SIMD tier comparison (16-way AVX-512 vs 8-way AVX2 vs scalar)
//! 4. Full VEIL Zero-Knowledge Simulator benchmark (single-use + 4-use Multi4Udr128)

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use ligerito_binary_fields::BinaryElem128;
use ligerito_veil::{
    Blake3Xof, KeyPair, LchZkCodeEquiv, MultiProverRand, Profile, ProverRand, ProverScratch,
    SimRand, VerifierRand, VerifierScratch, blake3, build_multi_equiv, multi_real_to_sim,
    multi_sim_to_real, multi_sim_view, real_to_sim, sample_disjoint_multi_verifiers, sim_to_real,
    sim_view, simulate_signature_rom, verify_view, verify_with_programmed_challenges,
    verify_with_scratch,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_alloc() {
    ALLOC_COUNT.store(0, Relaxed);
    ALLOC_BYTES.store(0, Relaxed);
}

fn read_alloc() -> (usize, usize) {
    (ALLOC_COUNT.load(Relaxed), ALLOC_BYTES.load(Relaxed))
}

/// VEIL v2 (BLAKE3-preimage circuit) profile, same methodology as upstream's `bench` binary
/// (median of `iters` sign / verify with reused scratch, allocation counts per call).
fn bench_v2_profile(profile: ligerito_veil::v2::protocol::Profile, iters: usize) {
    use ligerito_veil::v2::protocol::{KeyPair, ProverScratch, VerifierScratch, verify_with_scratch};
    let p = profile.params();
    let t0 = Instant::now();
    let kp = KeyPair::generate(profile, &[0x42u8; 32]);
    let kg_us = t0.elapsed().as_secs_f64() * 1e6;
    let mut ps = ProverScratch::new(profile);
    let mut vs = VerifierScratch::new(profile);
    let msg = b"stateless unbounded unconditionally-zk blake3 preimage signature";
    let warm = kp.sign_with_scratch(msg, &[0x01u8; 32], &mut ps);
    assert!(verify_with_scratch(&kp.pk, msg, &warm, &mut vs));

    let (mut sign_ms, mut ver_ms) = (Vec::with_capacity(iters), Vec::with_capacity(iters));
    let (mut sign_allocs, mut ver_allocs) = (0usize, 0usize);
    let mut last = warm;
    for i in 0..iters {
        let seed = [(i as u8).wrapping_add(0x10); 32];
        reset_alloc();
        let t = Instant::now();
        let sig = kp.sign_with_scratch(msg, &seed, &mut ps);
        sign_ms.push(t.elapsed().as_secs_f64() * 1e3);
        sign_allocs += read_alloc().0;
        reset_alloc();
        let t = Instant::now();
        assert!(verify_with_scratch(&kp.pk, msg, &sig, &mut vs));
        ver_ms.push(t.elapsed().as_secs_f64() * 1e3);
        ver_allocs += read_alloc().0;
        last = sig;
    }
    sign_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ver_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let sb = last.size_breakdown();
    println!(
        "  {:<14} N = {}, k_pad = {}, q = {}: KeyGen {:5.2} us | Sign {:6.2} ms ({:.0} allocs) | Verify {:5.2} ms ({:.0} allocs) | {} B",
        profile.name(),
        p.domain_size(),
        p.k_pad,
        p.num_queries,
        kg_us,
        sign_ms[iters / 2],
        sign_allocs as f64 / iters as f64,
        ver_ms[iters / 2],
        ver_allocs as f64 / iters as f64,
        sb.total_bytes,
    );
}

fn main() {
    println!("=== Ligerito-VEIL Single-Core SIMD Benchmark ===");
    println!(
        "arch = {}, field_simd = {}, blake3_simd = {}",
        std::env::consts::ARCH,
        ligerito_binary_fields::simd::active_backend_name(),
        blake3::active_backend_name(),
    );
    println!();
    println!(
        "{:<13} {:>7} {:>9} {:>9} {:>9} {:>11} {:>10} {:>8}",
        "Profile", "Proof B", "KeyGen", "Sign", "Verify", "Sign allocs", "Ver allocs", "MaxUses"
    );
    println!("{}", "-".repeat(86));

    let msg = b"VEIL-Ligerito single-core mobile benchmark message";
    let iters = 25usize;

    for profile in Profile::ALL {
        let ntt = profile.build_ntt();
        let mut ps = ProverScratch::new(profile);
        let mut vs = VerifierScratch::new(profile);

        let kp = KeyPair::generate(profile, &ntt, [0x01u8; 32]);
        let sig = kp.sign_with_scratch(&ntt, msg, [0x02u8; 32], &mut ps);
        assert!(verify_with_scratch(&kp.pk, &ntt, msg, &sig, &mut vs));

        let mut best_kg = u128::MAX;
        for i in 0..iters {
            let mut seed = [0u8; 32];
            seed[0] = i as u8;
            let t0 = Instant::now();
            let _kp = KeyPair::generate(profile, &ntt, seed);
            best_kg = best_kg.min(t0.elapsed().as_nanos());
        }

        let mut best_sign = u128::MAX;
        let mut last_sig = sig;
        let mut sign_allocs = (0, 0);
        for i in 0..iters {
            let mut seed = [0u8; 32];
            seed[0] = (i + 10) as u8;
            reset_alloc();
            let t0 = Instant::now();
            last_sig = kp.sign_with_scratch(&ntt, msg, seed, &mut ps);
            let dt = t0.elapsed().as_nanos();
            if i == 0 {
                sign_allocs = read_alloc();
            }
            best_sign = best_sign.min(dt);
        }

        let mut best_ver = u128::MAX;
        let mut ver_allocs = (0, 0);
        for i in 0..iters {
            reset_alloc();
            let t0 = Instant::now();
            let ok = verify_with_scratch(&kp.pk, &ntt, msg, &last_sig, &mut vs);
            let dt = t0.elapsed().as_nanos();
            assert!(ok);
            if i == 0 {
                ver_allocs = read_alloc();
            }
            best_ver = best_ver.min(dt);
        }

        let bd = last_sig.size_breakdown();
        println!(
            "{:<13} {:>7} {:>7.3}ms {:>7.3}ms {:>7.3}ms {:>4} ({:>5}B) {:>4} ({:>4}B) {:>8}",
            profile.name(),
            bd.total_bytes,
            best_kg as f64 / 1e6,
            best_sign as f64 / 1e6,
            best_ver as f64 / 1e6,
            sign_allocs.0,
            sign_allocs.1,
            ver_allocs.0,
            ver_allocs.1,
            profile.params().max_uses,
        );
    }

    // -----------------------------------------------------------------------
    // GF(2^128) NTT Butterfly SIMD Tier Microbenchmark
    // -----------------------------------------------------------------------
    println!();
    println!("=== GF(2^128) Butterfly SIMD Tier Comparison (4096 pairs, best of 500) ===");
    {
        let n = 4096usize;
        let mut xof = Blake3Xof::from_seed(&[0x55u8; 32], 99);
        let u0: Vec<BinaryElem128> = (0..n).map(|_| xof.next_f128()).collect();
        let w0: Vec<BinaryElem128> = (0..n).map(|_| xof.next_f128()).collect();
        let lam = xof.next_f128();

        let bench_bf = |name: &str, f: fn(&mut [BinaryElem128], &mut [BinaryElem128], BinaryElem128)| {
            let mut u = u0.clone();
            let mut w = w0.clone();
            let mut best = u128::MAX;
            for _ in 0..500 {
                let t0 = Instant::now();
                f(&mut u, &mut w, lam);
                best = best.min(t0.elapsed().as_nanos());
            }
            std::hint::black_box((&u, &w));
            println!(
                "  {:<26}: {:>7.2} us ({:.2} ns/elem)",
                name,
                best as f64 / 1e3,
                best as f64 / n as f64
            );
        };

        bench_bf("portable (windowed)", |u, w, l| {
            use ligerito_binary_fields::simd::BinarySimd;
            ligerito_binary_fields::simd::Portable.fft_butterfly_gf128(u, w, l);
        });

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        {
            use ligerito_binary_fields::simd::{
                BinarySimd, NativeX86Sse, NativeX86V3, NativeX86V4,
            };
            if NativeX86Sse::new().is_some() {
                bench_bf("SSE PCLMULQDQ (1-wide)", |u, w, l| {
                    NativeX86Sse::new().unwrap().fft_butterfly_gf128(u, w, l);
                });
            }
            if NativeX86V3::new().is_some() {
                bench_bf("AVX2 VPCLMULQDQ (2-wide)", |u, w, l| {
                    NativeX86V3::new().unwrap().fft_butterfly_gf128(u, w, l);
                });
            }
            if NativeX86V4::new().is_some() {
                bench_bf("AVX-512 VPCLMULQDQ (4-wide)", |u, w, l| {
                    NativeX86V4::new().unwrap().fft_butterfly_gf128(u, w, l);
                });
            }
        }

        #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
        {
            use ligerito_binary_fields::simd::{BinarySimd, NativeNeon};
            if NativeNeon::new().is_some() {
                bench_bf("NEON PMULL (aarch64)", |u, w, l| {
                    NativeNeon::new().unwrap().fft_butterfly_gf128(u, w, l);
                });
            }
        }
    }

    // -----------------------------------------------------------------------
    // BLAKE3 Compression SIMD Tier Microbenchmark (1024 compressions)
    // -----------------------------------------------------------------------
    println!();
    println!("=== BLAKE3 Compression SIMD Tier Comparison (1024 blocks, best of 200) ===");
    {
        let mut xof = Blake3Xof::from_seed(&[0x33u8; 32], 100);
        let mut blocks = [[0u32; 16]; 16];
        let mut counters = [0u64; 16];
        for lane in 0..16 {
            counters[lane] = lane as u64;
            for w in 0..16 {
                blocks[lane][w] = xof.next_u64() as u32;
            }
        }
        let mut out16 = [[0u8; 32]; 16];

        let mut best_scalar = u128::MAX;
        for _ in 0..200 {
            let t0 = Instant::now();
            for _ in 0..64 {
                for j in 0..16 {
                    let st = blake3::compress(&blake3::BLAKE3_IV, &blocks[j], counters[j], 64, blake3::FLAG_PARENT);
                    out16[j] = blake3::le_bytes_from_words_8(&[st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]]);
                }
            }
            best_scalar = best_scalar.min(t0.elapsed().as_nanos());
        }
        std::hint::black_box(&out16);
        println!(
            "  {:<26}: {:>7.2} us ({:.2} ns/hash)",
            "scalar (1-way)",
            best_scalar as f64 / 1e3,
            best_scalar as f64 / 1024.0
        );

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        if let Some(tok) = blake3::Blake3X86Avx2::new() {
            let b8: &[[u32; 16]; 8] = blocks[0..8].try_into().unwrap();
            let c8: &[u64; 8] = counters[0..8].try_into().unwrap();
            let mut out8 = [[0u8; 32]; 8];
            let mut best = u128::MAX;
            for _ in 0..200 {
                let t0 = Instant::now();
                for _ in 0..128 {
                    tok.compress8_cv(
                        &blake3::BLAKE3_IV,
                        b8,
                        c8,
                        64,
                        blake3::FLAG_PARENT,
                        &mut out8,
                    );
                }
                best = best.min(t0.elapsed().as_nanos());
            }
            std::hint::black_box(&out8);
            println!(
                "  {:<26}: {:>7.2} us ({:.2} ns/hash, {:.2}x vs scalar)",
                "AVX2 (8-way)",
                best as f64 / 1e3,
                best as f64 / 1024.0,
                best_scalar as f64 / best as f64
            );
        }

        #[cfg(all(feature = "hardware-accel", target_arch = "x86_64"))]
        if let Some(tok) = blake3::Blake3X86Avx512::new() {
            let mut best = u128::MAX;
            for _ in 0..200 {
                let t0 = Instant::now();
                for _ in 0..64 {
                    tok.compress16_cv(
                        &blake3::BLAKE3_IV,
                        &blocks,
                        &counters,
                        64,
                        blake3::FLAG_PARENT,
                        &mut out16,
                    );
                }
                best = best.min(t0.elapsed().as_nanos());
            }
            std::hint::black_box(&out16);
            println!(
                "  {:<26}: {:>7.2} us ({:.2} ns/hash, {:.2}x vs scalar)",
                "AVX-512F (16-way)",
                best as f64 / 1e3,
                best as f64 / 1024.0,
                best_scalar as f64 / best as f64
            );
        }

        #[cfg(all(feature = "hardware-accel", target_arch = "aarch64"))]
        if let Some(tok) = blake3::Blake3Neon::new() {
            let b8: &[[u32; 16]; 8] = blocks[0..8].try_into().unwrap();
            let c8: &[u64; 8] = counters[0..8].try_into().unwrap();
            let mut out8 = [[0u8; 32]; 8];
            let mut best = u128::MAX;
            for _ in 0..200 {
                let t0 = Instant::now();
                for _ in 0..128 {
                    tok.compress8_cv(
                        &blake3::BLAKE3_IV,
                        b8,
                        c8,
                        64,
                        blake3::FLAG_PARENT,
                        &mut out8,
                    );
                }
                best = best.min(t0.elapsed().as_nanos());
            }
            std::hint::black_box(&out8);
            println!(
                "  {:<26}: {:>7.2} us ({:.2} ns/hash, {:.2}x vs scalar)",
                "NEON (8-way)",
                best as f64 / 1e3,
                best as f64 / 1024.0,
                best_scalar as f64 / best as f64
            );
        }
    }

    // -----------------------------------------------------------------------
    // Full VEIL Zero-Knowledge Simulator Benchmark
    // -----------------------------------------------------------------------
    println!();
    println!("=== Executable VEIL Zero-Knowledge Simulator Benchmark ===");
    let secret = [
        BinaryElem128::from_value(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210),
        BinaryElem128::from_value(0xdead_beef_cafe_babe_1337_c0de_4242_9999),
    ];
    for profile in Profile::ALL {
        let p = profile.params();
        let ntt = profile.build_ntt();
        let v_r = VerifierRand::sample_distinct(&p, &[0x11u8; 32]);

        let t0 = Instant::now();
        let equiv = LchZkCodeEquiv::from_queries_and_ood(&ntt, &p, &v_r.queries, &v_r.ood_points)
            .unwrap();
        let dt_inv = t0.elapsed();

        let p_r = ProverRand::sample(&p, &[0x22u8; 32]);
        let sim_r = SimRand::sample(&p, v_r.queries.len(), &[0x33u8; 32]);

        let t1 = Instant::now();
        let sv = sim_view(&ntt, &p, &v_r, &sim_r);
        let dt_sim_view = t1.elapsed();
        assert!(verify_view(&ntt, &p, &sv));

        let t2 = Instant::now();
        let s_img = real_to_sim(&equiv, &ntt, &p, &secret, &v_r, &p_r);
        let p_rec = sim_to_real(&equiv, &ntt, &p, &secret, &v_r, &s_img);
        let dt_bij = t2.elapsed();
        assert_eq!(p_rec, p_r);

        let t3 = Instant::now();
        let rom_sig = simulate_signature_rom(profile, &ntt, &v_r, [0x44u8; 32]);
        let dt_rom = t3.elapsed();
        assert!(verify_with_programmed_challenges(
            &rom_sig.pk,
            &ntt,
            &rom_sig.sig,
            &rom_sig.challenges
        ));

        println!(
            "  {:<13} (m={:>3}/k={:>3}): equiv_inv={:>6.2}ms  sim_view={:>6.3}ms  bijection={:>6.3}ms  rom_sim={:>6.3}ms",
            profile.name(),
            equiv.num_points(),
            p.pad_len(),
            dt_inv.as_secs_f64() * 1e3,
            dt_sim_view.as_secs_f64() * 1e3,
            dt_bij.as_secs_f64() * 1e3,
            dt_rom.as_secs_f64() * 1e3,
        );
    }

    // 4-use Multi4Udr128 joint simulator benchmark (492x492 matrix over GF(2^128)!)
    {
        let p = Profile::Multi4Udr128.params();
        let ntt = Profile::Multi4Udr128.build_ntt();
        let v_rs = sample_disjoint_multi_verifiers(&p, 4, &[0x55u8; 32]);
        let t0 = Instant::now();
        let equiv = build_multi_equiv(&ntt, &p, &v_rs).unwrap();
        let dt_inv = t0.elapsed();

        let p_r = MultiProverRand::sample(&p, 4, &[0x66u8; 32]);
        let t1 = Instant::now();
        let s_img = multi_real_to_sim(&equiv, &ntt, &p, &secret, &v_rs, &p_r);
        let p_rec = multi_sim_to_real(&equiv, &ntt, &p, &secret, &v_rs, &s_img);
        let dt_bij = t1.elapsed();
        assert_eq!(p_rec, p_r);

        let t2 = Instant::now();
        let svs = multi_sim_view(&ntt, &p, &v_rs, &s_img);
        let dt_views = t2.elapsed();
        for v in &svs {
            assert!(verify_view(&ntt, &p, v));
        }

        println!(
            "  Multi4 (4×123=492/510): equiv_inv={:>6.2}ms  4x_sim_view={:>6.3}ms  4x_bijection={:>6.3}ms",
            dt_inv.as_secs_f64() * 1e3,
            dt_views.as_secs_f64() * 1e3,
            dt_bij.as_secs_f64() * 1e3,
        );
    }

    println!();
    println!("=== VEIL v2: BLAKE3-preimage circuit signatures (median, reused scratch) ===");
    bench_v2_profile(ligerito_veil::v2::protocol::Profile::SecureUdr128, 25);
    bench_v2_profile(ligerito_veil::v2::protocol::Profile::CompactUdr128, 15);
    {
        use ligerito_veil::v2::protocol::{KeyPair, Profile, ProverScratch, VerifierScratch};
        use ligerito_veil::v2::simulator::{simulate_signature, verify_view};
        use ligerito_veil::v2::transcript::ProgrammedTranscript;
        let p = Profile::SecureUdr128;
        let params = p.params();
        let pk = KeyPair::generate(p, &[0x42u8; 32]).pk;
        let mut ps = ProverScratch::new(p);
        let mut vs = VerifierScratch::new(p);
        let (mut sim_ms, mut ver_ms) = (Vec::new(), Vec::new());
        for i in 0..15u8 {
            let mut ch = ProgrammedTranscript::random(params.log_domain, params.num_queries, &[i; 32]);
            let t = Instant::now();
            let view = simulate_signature(&pk, b"sim", &[i ^ 0x80; 32], &mut ch, &mut ps);
            sim_ms.push(t.elapsed().as_secs_f64() * 1e3);
            ch.rewind();
            let t = Instant::now();
            assert!(verify_view(&pk, b"sim", &view, &mut ch, &mut vs));
            ver_ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        sim_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ver_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "  v2 simulator (SecureUdr128, no sk, programmed challenges): simulate {:.2} ms | verify_view {:.2} ms",
            sim_ms[7], ver_ms[7]
        );
    }
}
