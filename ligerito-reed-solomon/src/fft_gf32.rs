// Specialized SIMD FFT for BinaryElem32
use ligerito_binary_fields::{BinaryElem32, BinaryFieldElement};

/// L1 cache-blocking threshold for GF(2^32) elements (4096 * 4B = 16 KiB).
const L1_BLOCK_ELEMS_GF32: usize = 4096;

/// Fused 2-stage additive FFT butterfly for 4 GF(2^32) elements at heap index `base_idx`.
#[inline(always)]
fn fft_butterfly_4_gf32(
    v: &mut [BinaryElem32],
    twiddles: &[BinaryElem32],
    base_idx: usize,
) {
    let t0 = twiddles[base_idx - 1];
    let tw_bottom = &twiddles[2 * base_idx - 1..2 * base_idx + 1];
    let t1 = tw_bottom[0];
    let t2 = tw_bottom[1];

    let mut v0 = v[0];
    let mut v1 = v[1];
    let mut v2 = v[2];
    let mut v3 = v[3];

    v0 = v0.add(&t0.mul(&v2));
    v2 = v2.add(&v0);
    v1 = v1.add(&t0.mul(&v3));
    v3 = v3.add(&v1);

    v0 = v0.add(&t1.mul(&v1));
    v1 = v1.add(&v0);
    v2 = v2.add(&t2.mul(&v3));
    v3 = v3.add(&v2);

    v[0] = v0;
    v[1] = v1;
    v[2] = v2;
    v[3] = v3;
}

/// Fused bottom 2 stages (`chunk_len == 4` and `2`) across a power-of-two GF(2^32) block.
#[inline(always)]
fn fft_bottom_stages_gf32(
    v: &mut [BinaryElem32],
    twiddles: &[BinaryElem32],
    base_idx: usize,
    log_n: usize,
) {
    let n = v.len();
    let num_quads = n >> 2;
    let s_quad = log_n - 2;
    let tw_quad_start = (base_idx << s_quad) - 1;
    let tw_pair_start = (base_idx << (s_quad + 1)) - 1;
    let tw_quad = &twiddles[tw_quad_start..tw_quad_start + num_quads];
    let tw_pair = &twiddles[tw_pair_start..tw_pair_start + (num_quads << 1)];

    for ((chunk, &t0), pair_tw) in v
        .chunks_exact_mut(4)
        .zip(tw_quad.iter())
        .zip(tw_pair.chunks_exact(2))
    {
        let t1 = pair_tw[0];
        let t2 = pair_tw[1];

        let mut v0 = chunk[0];
        let mut v1 = chunk[1];
        let mut v2 = chunk[2];
        let mut v3 = chunk[3];

        v0 = v0.add(&t0.mul(&v2));
        v2 = v2.add(&v0);
        v1 = v1.add(&t0.mul(&v3));
        v3 = v3.add(&v1);

        v0 = v0.add(&t1.mul(&v1));
        v1 = v1.add(&v0);
        v2 = v2.add(&t2.mul(&v3));
        v3 = v3.add(&v2);

        chunk[0] = v0;
        chunk[1] = v1;
        chunk[2] = v2;
        chunk[3] = v3;
    }
}

/// FFT butterfly using SIMD for GF(2^32)
#[cfg(any(not(feature = "hardware-accel"), feature = "parallel"))]
#[inline(always)]
fn fft_mul_simd(v: &mut [BinaryElem32], lambda: BinaryElem32) {
    let (u, w) = v.split_at_mut(v.len() / 2);
    // implementation chosen at compile time (no per-call feature detection)
    ligerito_binary_fields::simd::fft_butterfly_gf32_fast(u, w, lambda);
}

#[cfg(feature = "hardware-accel")]
struct FftSubtreeGf32<'a> {
    v: &'a mut [BinaryElem32],
    twiddles: &'a [BinaryElem32],
    idx: usize,
}

#[cfg(feature = "hardware-accel")]
impl<S: ligerito_binary_fields::simd::BinarySimd> ligerito_binary_fields::simd::Operation<S>
    for FftSubtreeGf32<'_>
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        #[inline(always)]
        fn go<S: ligerito_binary_fields::simd::BinarySimd>(
            simd: S,
            v: &mut [BinaryElem32],
            twiddles: &[BinaryElem32],
            idx: usize,
        ) {
            let len = v.len();
            if len <= 1 {
                return;
            }
            if len == 2 {
                let lambda = twiddles[idx - 1];
                let u0 = v[0].add(&lambda.mul(&v[1]));
                v[0] = u0;
                v[1] = v[1].add(&u0);
                return;
            }
            if len == 4 {
                fft_butterfly_4_gf32(v, twiddles, idx);
                return;
            }
            if len <= L1_BLOCK_ELEMS_GF32 && len.is_power_of_two() {
                let log_n = len.trailing_zeros() as usize;
                for s in 0..log_n - 2 {
                    let groups = 1usize << s;
                    let chunk_len = len >> s;
                    let half = chunk_len >> 1;
                    let tw_start = (idx << s) - 1;
                    let tw_stage = &twiddles[tw_start..tw_start + groups];

                    for (chunk, &lambda) in v.chunks_exact_mut(chunk_len).zip(tw_stage.iter()) {
                        let (u, w) = chunk.split_at_mut(half);
                        simd.fft_butterfly_gf32(u, w, lambda);
                    }
                }
                fft_bottom_stages_gf32(v, twiddles, idx, log_n);
                return;
            }
            let mid = len / 2;
            let (u, w) = v.split_at_mut(mid);
            simd.fft_butterfly_gf32(u, w, twiddles[idx - 1]);
            go(simd, u, twiddles, 2 * idx);
            go(simd, w, twiddles, 2 * idx + 1);
        }
        go(simd, self.v, self.twiddles, self.idx);
    }
}

/// Monomorphic recursive FFT for GF(2^32) with SIMD.
/// Enters the active SIMD target-feature scope ONCE for the entire sequential subtree.
fn fft_twiddles_gf32(v: &mut [BinaryElem32], twiddles: &[BinaryElem32], idx: usize) {
    let len = v.len();
    if len <= 1 {
        return;
    }

    #[cfg(feature = "hardware-accel")]
    {
        ligerito_binary_fields::simd::dispatch(FftSubtreeGf32 { v, twiddles, idx });
        return;
    }

    #[cfg(not(feature = "hardware-accel"))]
    {
        if len == 2 {
            let lambda = twiddles[idx - 1];
            let u0 = v[0].add(&lambda.mul(&v[1]));
            v[0] = u0;
            v[1] = v[1].add(&u0);
            return;
        }
        if len == 4 {
            fft_butterfly_4_gf32(v, twiddles, idx);
            return;
        }
        if len <= L1_BLOCK_ELEMS_GF32 && len.is_power_of_two() {
            let log_n = len.trailing_zeros() as usize;
            for s in 0..log_n - 2 {
                let groups = 1usize << s;
                let chunk_len = len >> s;
                let tw_start = (idx << s) - 1;
                let tw_stage = &twiddles[tw_start..tw_start + groups];

                for (chunk, &lambda) in v.chunks_exact_mut(chunk_len).zip(tw_stage.iter()) {
                    fft_mul_simd(chunk, lambda);
                }
            }
            fft_bottom_stages_gf32(v, twiddles, idx, log_n);
            return;
        }
        fft_mul_simd(v, twiddles[idx - 1]);

        let mid = len / 2;
        let (u, w) = v.split_at_mut(mid);

        fft_twiddles_gf32(u, twiddles, 2 * idx);
        fft_twiddles_gf32(w, twiddles, 2 * idx + 1);
    }
}

/// Parallel monomorphic FFT for GF(2^32) with SIMD
#[cfg(feature = "parallel")]
fn fft_twiddles_gf32_parallel(
    v: &mut [BinaryElem32],
    twiddles: &[BinaryElem32],
    idx: usize,
    thread_depth: usize,
) {
    const MIN_PARALLEL_SIZE: usize = 16384; // Reduce task spawning overhead

    let len = v.len();
    if len <= 1 {
        return;
    }

    fft_mul_simd(v, twiddles[idx - 1]);

    let mid = len / 2;
    let (u, w) = v.split_at_mut(mid);

    if thread_depth > 0 && len >= MIN_PARALLEL_SIZE {
        rayon::join(
            || fft_twiddles_gf32_parallel(u, twiddles, 2 * idx, thread_depth - 1),
            || fft_twiddles_gf32_parallel(w, twiddles, 2 * idx + 1, thread_depth - 1),
        );
    } else {
        fft_twiddles_gf32(u, twiddles, 2 * idx);
        fft_twiddles_gf32(w, twiddles, 2 * idx + 1);
    }
}

/// Public API: optimized FFT for GF(2^32)
pub fn fft_gf32(v: &mut [BinaryElem32], twiddles: &[BinaryElem32], parallel: bool) {
    if v.len() <= 1 {
        return;
    }

    #[cfg(feature = "parallel")]
    {
        if parallel {
            let thread_count = rayon::current_num_threads();
            // Limit depth to reduce task overhead - only create ~2x threads worth of tasks
            let thread_depth = thread_count.max(1).next_power_of_two().trailing_zeros() as usize;
            fft_twiddles_gf32_parallel(v, twiddles, 1, thread_depth);
        } else {
            fft_twiddles_gf32(v, twiddles, 1);
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = parallel; // Suppress unused variable warning
        fft_twiddles_gf32(v, twiddles, 1);
    }
}

/// Public API: optimized IFFT for GF(2^32)
pub fn ifft_gf32(v: &mut [BinaryElem32], twiddles: &[BinaryElem32]) {
    let n = v.len();
    if n <= 1 {
        return;
    }

    // Reverse order
    let shift = usize::BITS - n.trailing_zeros();
    for i in 1..n {
        let rev_i = i.reverse_bits() >> shift;
        if i < rev_i {
            v.swap(i, rev_i);
        }
    }

    fft_gf32(v, twiddles, false);
}
