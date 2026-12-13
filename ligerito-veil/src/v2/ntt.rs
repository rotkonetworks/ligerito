//! LCH Additive NTT over GF(2^128) and VEIL k-ZK Reed-Solomon encoding.
//!
//! Derived from Succinct Labs' Flock (`crates/flock-core/src/ntt/additive_ntt_f128.rs`).
//!
//! ## VEIL k-ZK Code Layout
//! For message length `K = P + k` (power of 2) and codeword length `N = K * 2^log_inv_rate`:
//! - Padding `p ∈ F^k` occupies LCH novel-basis coefficients `0..k` (degrees `< k`).
//! - Secret prefix `s ∈ F^P` occupies LCH novel-basis coefficients `k..K` (degrees `k..K-1`).
//!
//! Because `{X_0, ..., X_{k-1}}` spans all of `F[z]_{< k}`, evaluating on any `k` distinct
//! points of the evaluation subspace `D` (or any `k` distinct points of `F`, including OOD
//! points) induces a bijection `F^k -> F^k` on the padding `p`. Hence the code is an exact
//! VEIL `k`-zero-knowledge MDS code with minimum relative distance `Δ = (N - K + 1) / N`.

use alloc::vec;
use alloc::vec::Vec;

use super::field::F128;

/// Precomputed LCH Additive NTT tables for a fixed domain size `N = 2^log_n`.
///
/// Stores flat per-layer twiddles so the hot encoding loop does zero `span_get`
/// computations and zero heap allocations.
#[derive(Clone, Debug)]
pub struct AdditiveNtt {
    log_n: usize,
    /// Precomputed inverses `1 / (Ŵ_i(β_{i+1}) · (Ŵ_i(β_{i+1}) + 1))` for OOD evaluation (zero invs at runtime).
    w_hat_inv_den: Vec<F128>,
    /// Flat per-layer twiddle arrays: `layer_twiddles[l]` has length `2^l`.
    layer_twiddles: Vec<Vec<F128>>,
    /// The same transform over `BinaryElem128` with runtime-dispatched VPCLMULQDQ / PCLMULQDQ
    /// butterflies (`crate::ntt`); identical twiddles, so outputs are bit-identical.
    #[cfg(all(feature = "hardware-accel", target_endian = "little"))]
    simd: crate::ntt::AdditiveNtt,
}

impl AdditiveNtt {
    /// Construct the standard LCH Additive NTT over `D = span_F2{1, x, ..., x^(log_n-1)}`.
    pub fn standard(log_n: usize) -> Self {
        assert!(log_n <= 64, "standard NTT requires log_n <= 64");
        let mut basis = Vec::with_capacity(log_n);
        for i in 0..log_n {
            basis.push(F128::new(1u64 << i, 0));
        }
        let evals = generate_evals(&basis);

        let mut w_hat_inv_den = Vec::with_capacity(log_n.saturating_sub(1));
        for i in 0..log_n.saturating_sub(1) {
            let bi1 = evals[i][1];
            let den = bi1 * (bi1 + F128::ONE);
            w_hat_inv_den.push(den.inv());
        }

        // Precompute flat twiddles for every layer l ∈ [0, log_n).
        let mut layer_twiddles = Vec::with_capacity(log_n);
        for l in 0..log_n {
            let num_blocks = 1usize << l;
            let v = &evals[log_n - l - 1];
            let mut tw = vec![F128::ZERO; num_blocks];
            // Gray/recursive span generation: tw[b | (1 << bit)] = tw[b] + v[1 + bit].
            for bit in 0..l {
                let step = 1usize << bit;
                let basis_val = v[1 + bit];
                for b in 0..step {
                    tw[b | step] = tw[b] + basis_val;
                }
            }
            layer_twiddles.push(tw);
        }

        Self {
            log_n,
            w_hat_inv_den,
            layer_twiddles,
            #[cfg(all(feature = "hardware-accel", target_endian = "little"))]
            simd: crate::ntt::AdditiveNtt::standard(log_n),
        }
    }

    #[inline]
    pub fn log_domain_size(&self) -> usize {
        self.log_n
    }

    #[inline]
    pub fn domain_size(&self) -> usize {
        1usize << self.log_n
    }

    /// Forward LCH Additive NTT in place on `data` (length `2^log_n`), starting from `start_layer`.
    #[inline]
    pub fn forward_from_layer(&self, data: &mut [F128], start_layer: usize) {
        #[cfg(all(feature = "hardware-accel", target_endian = "little"))]
        {
            debug_assert_eq!(data.len(), 1usize << self.log_n);
            self.simd
                .forward_from_layer(super::field::as_elem128_mut(data), start_layer);
        }
        #[cfg(not(all(feature = "hardware-accel", target_endian = "little")))]
        self.forward_from_layer_scalar(data, start_layer);
    }

    /// Portable reference for [`Self::forward_from_layer`].
    pub fn forward_from_layer_scalar(&self, data: &mut [F128], start_layer: usize) {
        let n = 1usize << self.log_n;
        debug_assert_eq!(data.len(), n);
        debug_assert!(start_layer <= self.log_n);

        for l in start_layer..self.log_n {
            let half = 1usize << (self.log_n - l - 1);
            let block_size = half << 1;
            let twiddles = &self.layer_twiddles[l];

            // Block 0 always has twiddle == 0: pure XOR butterfly, zero multiplications!
            {
                let (top, bot) = data[..block_size].split_at_mut(half);
                for i in 0..half {
                    bot[i] += top[i];
                }
            }

            // Blocks 1..2^l.
            for (b, &tw) in twiddles.iter().enumerate().skip(1) {
                let offset = b * block_size;
                let (top, bot) = data[offset..offset + block_size].split_at_mut(half);
                for i in 0..half {
                    let u = top[i] + bot[i] * tw;
                    top[i] = u;
                    bot[i] += u;
                }
            }
        }
    }

    /// Reed-Solomon encode `msg` (length `K = 2^log_k`) into `out` (length `N = 2^log_n`).
    ///
    /// Uses Flock's replicate-fill trick: the first `log_inv_rate = log_n - log_k` layers
    /// on a zero-padded input are pure copies, so we replicate `msg` `2^log_inv_rate` times
    /// and start the NTT at layer `log_inv_rate`. Zero heap allocations.
    #[inline]
    pub fn rs_encode(&self, msg: &[F128], out: &mut [F128]) {
        let k = msg.len();
        let n = out.len();
        debug_assert!(k.is_power_of_two());
        debug_assert_eq!(n, 1usize << self.log_n);
        debug_assert!(k <= n);

        let log_k = k.trailing_zeros() as usize;
        let log_inv_rate = self.log_n - log_k;

        // Replicate `msg` into each `k`-sized chunk of `out`.
        for chunk in out.chunks_exact_mut(k) {
            chunk.copy_from_slice(msg);
        }

        // Run only the remaining `log_k` butterfly layers.
        self.forward_from_layer(out, log_inv_rate);
    }

    /// Reed-Solomon encode `msg` of *arbitrary* length `K <= N` into `out` (length `N = 2^log_n`).
    ///
    /// Zero-pads `msg` up to `k_pow2 = K.next_power_of_two()`, replicates into `out`,
    /// and runs only the remaining `log_k_pow2` NTT layers. Zero heap allocations.
    #[inline]
    pub fn rs_encode_arbitrary(&self, msg: &[F128], out: &mut [F128]) {
        let k = msg.len();
        let n = out.len();
        debug_assert!(k > 0 && k <= n);
        debug_assert_eq!(n, 1usize << self.log_n);

        let k_pow2 = k.next_power_of_two();
        let log_k = k_pow2.trailing_zeros() as usize;
        let log_inv_rate = self.log_n - log_k;

        for chunk in out.chunks_exact_mut(k_pow2) {
            chunk[..k].copy_from_slice(msg);
            for slot in &mut chunk[k..] {
                *slot = F128::ZERO;
            }
        }

        self.forward_from_layer(out, log_inv_rate);
    }

    /// Inverse LCH Additive NTT in place on `data` (length `2^log_n`).
    ///
    /// Exact inverse of `forward_from_layer(data, 0)`: runs the butterfly layers in reverse
    /// order using the identical precomputed twiddles.
    #[inline]
    pub fn inverse(&self, data: &mut [F128]) {
        let n = 1usize << self.log_n;
        debug_assert_eq!(data.len(), n);

        for l in (0..self.log_n).rev() {
            let half = 1usize << (self.log_n - l - 1);
            let block_size = half << 1;
            let twiddles = &self.layer_twiddles[l];

            // Block 0: twiddle == 0 -> inverse of (bot += top) is (bot += top).
            {
                let (top, bot) = data[..block_size].split_at_mut(half);
                for i in 0..half {
                    bot[i] += top[i];
                }
            }

            // Blocks 1..2^l: inverse of (u = top + bot*tw; top = u; bot += u) is
            // (bot += top; top += bot*tw).
            for (b, &tw) in twiddles.iter().enumerate().skip(1) {
                let offset = b * block_size;
                let (top, bot) = data[offset..offset + block_size].split_at_mut(half);
                for i in 0..half {
                    let b_orig = bot[i] + top[i];
                    bot[i] = b_orig;
                    top[i] += b_orig * tw;
                }
            }
        }
    }

    /// Evaluate the LCH novel-basis polynomial `P(z) = Σ_{j=0}^{K-1} coeffs[j] · X_j(z)`
    /// at an arbitrary field point `z ∈ GF(2^128)` for any `1 <= K <= 2048` (not required
    /// to be a power of 2). Zero heap allocations.
    pub fn eval_lch_poly(&self, coeffs: &[F128], z: F128) -> F128 {
        let k = coeffs.len();
        if k == 0 {
            return F128::ZERO;
        }
        let k_pow2 = k.next_power_of_two();
        debug_assert!(k_pow2 <= 2048 && k_pow2 <= (1usize << self.log_n));
        let log_k = k_pow2.trailing_zeros() as usize;

        // Compute normalized subspace polynomial evaluations Ŵ_0(z), ..., Ŵ_{log_k-1}(z).
        let mut w_hat = [F128::ZERO; 16];
        debug_assert!(log_k <= 16);
        if log_k > 0 {
            w_hat[0] = z; // β_0 = 1, so Ŵ_0(z) = z.
            for i in 0..(log_k - 1) {
                let wi = w_hat[i];
                let num = wi * (wi + F128::ONE);
                w_hat[i + 1] = num * self.w_hat_inv_den[i];
            }
        }

        // Fold coefficients top-down using the binary tree structure X_{j + 2^b}(z) = Ŵ_b(z) · X_j(z).
        let mut fold = [F128::ZERO; 2048];
        fold[..k].copy_from_slice(coeffs);

        let mut len = k_pow2;
        for b in (0..log_k).rev() {
            let half = len >> 1;
            let w = w_hat[b];
            for i in 0..half {
                fold[i] = fold[i] + fold[i + half] * w;
            }
            len = half;
        }
        fold[0]
    }
}

/// Compute normalized subspace-polynomial evaluation table `evals[i][j] = Ŵ_i(β_{i+j})`.
fn generate_evals(basis: &[F128]) -> Vec<Vec<F128>> {
    let l = basis.len();
    let mut evals: Vec<Vec<F128>> = Vec::with_capacity(l);
    evals.push(basis.to_vec());

    for i in 1..l {
        let prev = &evals[i - 1];
        let mut row = Vec::with_capacity(l - i);
        for k in 1..prev.len() {
            row.push(prev[k] * (prev[k] + prev[0]));
        }
        evals.push(row);
    }

    for row in evals.iter_mut() {
        let inv = row[0].inv();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    evals
}

/// Assemble the VEIL `k`-ZK LCH coefficient vector from `prefix` (len `P`) and `padding` (len `k`):
/// padding in low-degree slots `0..k`, prefix in high-degree slots `k..k+P`.
#[inline(always)]
pub fn pack_zk_coeffs(prefix: &[F128], padding: &[F128], out: &mut [F128]) {
    let k = padding.len();
    let p = prefix.len();
    debug_assert_eq!(out.len(), k + p);
    out[..k].copy_from_slice(padding);
    out[k..].copy_from_slice(prefix);
}
