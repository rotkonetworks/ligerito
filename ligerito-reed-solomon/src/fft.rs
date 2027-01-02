// reed-solomon/src/fft.rs
//! Binary field FFT implementation for Reed-Solomon encoding.
//! Based on recursive subspace polynomial evaluation over GF(2^m).
//! Ported from Julia reference in BinaryReedSolomon/src/binaryfft.jl.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use ligerito_binary_fields::BinaryFieldElement;

/// Compute next s value: s_i(x) = s_{i-1}(x) * (s_{i-1}(x) + s_{i-1}(v_{i-1}))
#[inline(always)]
fn next_s<F: BinaryFieldElement>(s_prev: F, s_prev_at_root: F) -> F {
    s_prev.mul(&s_prev.add(&s_prev_at_root))
}

/// Layer 0 initialization: Fill layer with beta + F::from_bits(i << 1) for i=0..2^{k-1}-1
/// Returns s_prev_at_root = F::one()
fn layer_0<F: BinaryFieldElement>(layer: &mut [F], beta: F, k: usize) -> F {
    let len = 1 << (k - 1);
    for (i, slot) in layer[..len].iter_mut().enumerate() {
        *slot = beta.add(&F::from_bits((i as u64) << 1));
    }
    F::one()
}

/// Layer i update: Compute next s values in-place (halves effective layer), return s_at_root
fn layer_i<F: BinaryFieldElement>(layer: &mut [F], layer_len: usize, s_prev_at_root: F) -> F {
    let s_at_root = next_s(layer[1].add(&layer[0]), s_prev_at_root);
    for i in 0..layer_len {
        let s_prev = layer[2 * i];
        layer[i] = next_s(s_prev, s_prev_at_root);
    }
    s_at_root
}

/// Compute twiddle factors for binary FFT
pub fn compute_twiddles<F: BinaryFieldElement>(log_n: usize, beta: F) -> Vec<F> {
    if log_n == 0 {
        return Vec::new();
    }

    let n = 1 << log_n;
    // Allocate exact output length (n - 1) without the dummy [0] slot to avoid
    // a second Vec allocation and copy at the end.
    let mut twiddles = vec![F::zero(); n - 1];

    let mut write_at = 1 << (log_n - 1);
    let mut layer = vec![F::zero(); write_at];

    let mut s_prev_at_root = layer_0(&mut layer, beta, log_n);
    twiddles[write_at - 1..write_at - 1 + layer.len()].copy_from_slice(&layer);

    for _ in 1..log_n {
        write_at >>= 1;
        let layer_len = write_at;
        s_prev_at_root = layer_i(&mut layer, layer_len, s_prev_at_root);

        let s_inv = s_prev_at_root.inv();
        for (dst, src) in twiddles[write_at - 1..write_at - 1 + layer_len]
            .iter_mut()
            .zip(&layer[..layer_len])
        {
            *dst = s_inv.mul(src);
        }
    }

    twiddles
}

/// FFT butterfly in-place: u' = u + λ*w; w' = w + u' (char 2: + = add)
fn fft_mul<F: BinaryFieldElement + 'static>(v: &mut [F], lambda: F) {
    let (u, w) = v.split_at_mut(v.len() / 2);

    // Runtime-dispatched pluggable SIMD for BinaryElem32 and BinaryElem128
    // across x86_64 (AVX-512 / AVX2 / PCLMULQDQ), aarch64 (NEON+PMULL), and wasm32 (SIMD128).
    #[cfg(feature = "hardware-accel")]
    {
        use core::any::TypeId;
        use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

        if TypeId::of::<F>() == TypeId::of::<BinaryElem32>() {
            let u_ref = unsafe { core::mem::transmute::<&mut [F], &mut [BinaryElem32]>(u) };
            let w_ref = unsafe { core::mem::transmute::<&mut [F], &mut [BinaryElem32]>(w) };
            let lambda_ref = unsafe { core::mem::transmute::<&F, &BinaryElem32>(&lambda) };

            ligerito_binary_fields::simd::fft_butterfly_gf32_fast(u_ref, w_ref, *lambda_ref);
            return;
        }
        if TypeId::of::<F>() == TypeId::of::<BinaryElem128>() {
            let u_ref = unsafe { core::mem::transmute::<&mut [F], &mut [BinaryElem128]>(u) };
            let w_ref = unsafe { core::mem::transmute::<&mut [F], &mut [BinaryElem128]>(w) };
            let lambda_ref = unsafe { core::mem::transmute::<&F, &BinaryElem128>(&lambda) };

            ligerito_binary_fields::simd::fft_butterfly_gf128_fast(u_ref, w_ref, *lambda_ref);
            return;
        }
    }

    // scalar fallback for other types or when hardware-accel is disabled
    for (u_i, w_i) in u.iter_mut().zip(w.iter_mut()) {
        let lambda_w = lambda.mul(w_i);
        *u_i = u_i.add(&lambda_w);
        *w_i = w_i.add(u_i);
    }
}

#[cfg(feature = "hardware-accel")]
struct FftSubtreeGf32<'a> {
    v: &'a mut [ligerito_binary_fields::BinaryElem32],
    twiddles: &'a [ligerito_binary_fields::BinaryElem32],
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
            v: &mut [ligerito_binary_fields::BinaryElem32],
            twiddles: &[ligerito_binary_fields::BinaryElem32],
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
            let mid = len / 2;
            let (u, w) = v.split_at_mut(mid);
            simd.fft_butterfly_gf32(u, w, twiddles[idx - 1]);
            go(simd, u, twiddles, 2 * idx);
            go(simd, w, twiddles, 2 * idx + 1);
        }
        go(simd, self.v, self.twiddles, self.idx);
    }
}

#[cfg(feature = "hardware-accel")]
struct FftSubtreeGf128<'a> {
    v: &'a mut [ligerito_binary_fields::BinaryElem128],
    twiddles: &'a [ligerito_binary_fields::BinaryElem128],
    idx: usize,
}

#[cfg(feature = "hardware-accel")]
impl<S: ligerito_binary_fields::simd::BinarySimd> ligerito_binary_fields::simd::Operation<S>
    for FftSubtreeGf128<'_>
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        #[inline(always)]
        fn go<S: ligerito_binary_fields::simd::BinarySimd>(
            simd: S,
            v: &mut [ligerito_binary_fields::BinaryElem128],
            twiddles: &[ligerito_binary_fields::BinaryElem128],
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
            let mid = len / 2;
            let (u, w) = v.split_at_mut(mid);
            simd.fft_butterfly_gf128(u, w, twiddles[idx - 1]);
            go(simd, u, twiddles, 2 * idx);
            go(simd, w, twiddles, 2 * idx + 1);
        }
        go(simd, self.v, self.twiddles, self.idx);
    }
}

/// In-place recursive FFT step with twiddles, idx starts at 1.
/// Enters the active SIMD target-feature scope ONCE for the entire sequential subtree.
fn fft_twiddles<F: BinaryFieldElement + 'static>(v: &mut [F], twiddles: &[F], idx: usize) {
    let len = v.len();
    if len <= 1 {
        return;
    }

    #[cfg(feature = "hardware-accel")]
    {
        use core::any::TypeId;
        use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

        if TypeId::of::<F>() == TypeId::of::<BinaryElem32>() {
            let v_ref = unsafe { core::mem::transmute::<&mut [F], &mut [BinaryElem32]>(v) };
            let tw_ref = unsafe { core::mem::transmute::<&[F], &[BinaryElem32]>(twiddles) };
            ligerito_binary_fields::simd::dispatch(FftSubtreeGf32 {
                v: v_ref,
                twiddles: tw_ref,
                idx,
            });
            return;
        }
        if TypeId::of::<F>() == TypeId::of::<BinaryElem128>() {
            let v_ref = unsafe { core::mem::transmute::<&mut [F], &mut [BinaryElem128]>(v) };
            let tw_ref = unsafe { core::mem::transmute::<&[F], &[BinaryElem128]>(twiddles) };
            ligerito_binary_fields::simd::dispatch(FftSubtreeGf128 {
                v: v_ref,
                twiddles: tw_ref,
                idx,
            });
            return;
        }
    }

    if len == 2 {
        let lambda = twiddles[idx - 1];
        let u0 = v[0].add(&lambda.mul(&v[1]));
        v[0] = u0;
        v[1] = v[1].add(&u0);
        return;
    }

    fft_mul(v, twiddles[idx - 1]); // Adjust for 0-based

    let mid = len / 2;
    let (u, w) = v.split_at_mut(mid);

    fft_twiddles(u, twiddles, 2 * idx);
    fft_twiddles(w, twiddles, 2 * idx + 1);
}

/// Parallel in-place recursive FFT step with twiddles, idx starts at 1
#[cfg(feature = "parallel")]
fn fft_twiddles_parallel<F: BinaryFieldElement + Send + Sync + 'static>(
    v: &mut [F],
    twiddles: &[F],
    idx: usize,
    thread_depth: usize,
) {
    const MIN_PARALLEL_SIZE: usize = 128; // reduce threshold for more parallelism

    let len = v.len();
    if len <= 1 {
        return;
    }

    fft_mul(v, twiddles[idx - 1]);

    let mid = len / 2;
    let (u, w) = v.split_at_mut(mid);

    // Parallelize if we have depth remaining AND the chunks are large enough
    if thread_depth > 0 && len >= MIN_PARALLEL_SIZE {
        rayon::join(
            || fft_twiddles_parallel(u, twiddles, 2 * idx, thread_depth - 1),
            || fft_twiddles_parallel(w, twiddles, 2 * idx + 1, thread_depth - 1),
        );
    } else {
        fft_twiddles(u, twiddles, 2 * idx);
        fft_twiddles(w, twiddles, 2 * idx + 1);
    }
}

/// In-place FFT over binary field
#[cfg(feature = "parallel")]
pub fn fft<F: BinaryFieldElement + Send + Sync + 'static>(
    v: &mut [F],
    twiddles: &[F],
    parallel: bool,
) {
    if v.len() <= 1 {
        return;
    }

    if parallel {
        // Be more aggressive with parallelization depth
        // Use 2x the number of threads to saturate cores better
        let thread_count = rayon::current_num_threads();
        let thread_depth = (thread_count * 2).ilog2() as usize;
        fft_twiddles_parallel(v, twiddles, 1, thread_depth);
    } else {
        fft_twiddles(v, twiddles, 1);
    }
}

/// In-place FFT over binary field (no_std version without parallel support)
#[cfg(not(feature = "parallel"))]
pub fn fft<F: BinaryFieldElement + 'static>(v: &mut [F], twiddles: &[F], parallel: bool) {
    if v.len() <= 1 {
        return;
    }

    let _ = parallel; // Suppress unused variable warning
    fft_twiddles(v, twiddles, 1);
}

/// IFFT butterfly in-place: hi += lo; lo += λ*hi (char 2)
fn ifft_mul<F: BinaryFieldElement>(v: &mut [F], lambda: F) {
    let (lo, hi) = v.split_at_mut(v.len() / 2);

    for (lo_i, hi_i) in lo.iter_mut().zip(hi.iter_mut()) {
        *hi_i = hi_i.add(lo_i);
        let lambda_hi = lambda.mul(hi_i);
        *lo_i = lo_i.add(&lambda_hi);
    }
}

/// In-place recursive IFFT step with twiddles, idx starts at 1
fn ifft_twiddles<F: BinaryFieldElement>(v: &mut [F], twiddles: &[F], idx: usize) {
    let len = v.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        let lambda = twiddles[idx - 1];
        let hi0 = v[1].add(&v[0]);
        v[1] = hi0;
        v[0] = v[0].add(&lambda.mul(&hi0));
        return;
    }

    let mid = len / 2;
    let (lo, hi) = v.split_at_mut(mid);

    ifft_twiddles(lo, twiddles, 2 * idx);
    ifft_twiddles(hi, twiddles, 2 * idx + 1);

    ifft_mul(v, twiddles[idx - 1]);
}

/// In-place IFFT over binary field
pub fn ifft<F: BinaryFieldElement>(v: &mut [F], twiddles: &[F]) {
    if v.len() <= 1 {
        return;
    }

    ifft_twiddles(v, twiddles, 1);
}
