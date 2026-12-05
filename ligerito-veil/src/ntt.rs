//! LCH Additive NTT over `ligerito_binary_fields::BinaryElem128` (GF(2^128) GHASH)
//! with AVX-512 / AVX2 / SSE VPCLMULQDQ butterfly acceleration and VEIL k-ZK code packing.

use alloc::vec;
use alloc::vec::Vec;

use ligerito_binary_fields::simd::{BinarySimd, Operation, dispatch};
use ligerito_binary_fields::{BinaryElem128, BinaryFieldElement};

/// Alias for our GF(2^128) field element backed directly by `ligerito-binary-fields`.
pub type F128 = BinaryElem128;

#[inline(always)]
pub const fn f128_from_lo_hi(lo: u64, hi: u64) -> F128 {
    BinaryElem128::from_value((lo as u128) | ((hi as u128) << 64))
}

#[inline(always)]
pub fn f128_to_le_bytes(v: F128) -> [u8; 16] {
    v.poly().value().to_le_bytes()
}

#[inline(always)]
pub fn f128_from_le_bytes(bytes: [u8; 16]) -> F128 {
    BinaryElem128::from_value(u128::from_le_bytes(bytes))
}

/// Precomputed LCH Additive NTT tables for a fixed domain size `N = 2^log_n`.
#[derive(Clone, Debug)]
pub struct AdditiveNtt {
    log_n: usize,
    /// Precomputed inverses `1 / (Ŵ_i(β_{i+1}) · (Ŵ_i(β_{i+1}) + 1))` for OOD evaluation.
    w_hat_inv_den: Vec<F128>,
    /// Flat per-layer twiddle arrays: `layer_twiddles[l]` has length `2^l`.
    layer_twiddles: Vec<Vec<F128>>,
}

impl AdditiveNtt {
    /// Construct the standard LCH Additive NTT over `D = span_F2{1, x, ..., x^(log_n-1)}`.
    pub fn standard(log_n: usize) -> Self {
        assert!(log_n <= 64, "standard NTT requires log_n <= 64");
        let mut basis = Vec::with_capacity(log_n);
        for i in 0..log_n {
            basis.push(BinaryElem128::from_value(1u128 << i));
        }
        let evals = generate_evals(&basis);

        let mut w_hat_inv_den = Vec::with_capacity(log_n.saturating_sub(1));
        for i in 0..log_n.saturating_sub(1) {
            let bi1 = evals[i][1];
            let den = bi1.mul(&bi1.add(&BinaryElem128::one()));
            w_hat_inv_den.push(den.inv());
        }

        let mut layer_twiddles = Vec::with_capacity(log_n);
        for l in 0..log_n {
            let num_blocks = 1usize << l;
            let v = &evals[log_n - l - 1];
            let mut tw = vec![BinaryElem128::zero(); num_blocks];
            for bit in 0..l {
                let step = 1usize << bit;
                let basis_val = v[1 + bit];
                for b in 0..step {
                    tw[b | step] = tw[b].add(&basis_val);
                }
            }
            layer_twiddles.push(tw);
        }

        Self {
            log_n,
            w_hat_inv_den,
            layer_twiddles,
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
    /// Enters the active SIMD target-feature scope ONCE at the outer boundary via [`dispatch`],
    /// so every layer — including `half == 2` and `half == 1` — runs with zero per-block dispatch.
    #[inline]
    pub fn forward_from_layer(&self, data: &mut [F128], start_layer: usize) {
        let n = 1usize << self.log_n;
        debug_assert_eq!(data.len(), n);
        debug_assert!(start_layer <= self.log_n);

        struct LchForwardOp<'a> {
            log_n: usize,
            start_layer: usize,
            layer_twiddles: &'a [Vec<F128>],
            data: &'a mut [F128],
        }

        impl<S: BinarySimd> Operation<S> for LchForwardOp<'_> {
            type Output = ();

            #[inline(always)]
            fn portable(self, simd: S) {
                for l in self.start_layer..self.log_n {
                    let half = 1usize << (self.log_n - l - 1);
                    let twiddles = &self.layer_twiddles[l];

                    if half == 1 {
                        simd.fft_layer_gf128_half1(self.data, twiddles);
                    } else if half == 2 {
                        simd.fft_layer_gf128_half2(self.data, twiddles);
                    } else {
                        let block_size = half << 1;
                        // Block 0 always has twiddle == 0: pure vectorized XOR!
                        {
                            let (top, bot) = self.data[..block_size].split_at_mut(half);
                            simd.fft_butterfly_gf128_zero(top, bot);
                        }
                        for (b, &tw) in twiddles.iter().enumerate().skip(1) {
                            let offset = b * block_size;
                            let (top, bot) =
                                self.data[offset..offset + block_size].split_at_mut(half);
                            simd.fft_butterfly_gf128(top, bot, tw);
                        }
                    }
                }
            }
        }

        dispatch(LchForwardOp {
            log_n: self.log_n,
            start_layer,
            layer_twiddles: &self.layer_twiddles,
            data,
        });
    }

    /// Reed-Solomon encode `msg` (length `K = 2^log_k`) into `out` (length `N = 2^log_n`).
    /// Uses replicate-fill + `log_k` SIMD LCH butterfly layers with zero heap allocations.
    #[inline]
    pub fn rs_encode(&self, msg: &[F128], out: &mut [F128]) {
        let k = msg.len();
        let n = out.len();
        debug_assert!(k.is_power_of_two());
        debug_assert_eq!(n, 1usize << self.log_n);
        debug_assert!(k <= n);

        let log_k = k.trailing_zeros() as usize;
        let log_inv_rate = self.log_n - log_k;

        for chunk in out.chunks_exact_mut(k) {
            chunk.copy_from_slice(msg);
        }

        self.forward_from_layer(out, log_inv_rate);
    }

    /// Compute the normalized subspace polynomial evaluations `[Ŵ_0(z), ..., Ŵ_{log_k-1}(z)]`.
    #[inline]
    pub fn eval_w_hat(&self, log_k: usize, z: F128, out: &mut [F128]) {
        debug_assert!(out.len() >= log_k);
        if log_k == 0 {
            return;
        }
        out[0] = z;
        let one = BinaryElem128::one();
        for i in 0..(log_k - 1) {
            let wi = out[i];
            let num = wi.mul(&wi.add(&one));
            out[i + 1] = num.mul(&self.w_hat_inv_den[i]);
        }
    }

    /// Evaluate all LCH novel-basis polynomials `[X_0(z), X_1(z), ..., X_{count-1}(z)]` at `z`.
    /// Used by the constructive VEIL ZK simulator (`LchZkCodeEquiv`).
    pub fn eval_lch_basis(&self, count: usize, z: F128, out: &mut [F128]) {
        debug_assert!(out.len() >= count);
        if count == 0 {
            return;
        }
        let log_k = (count.next_power_of_two()).trailing_zeros() as usize;
        let mut w_hat = [BinaryElem128::zero(); 16];
        debug_assert!(log_k <= 16);
        self.eval_w_hat(log_k, z, &mut w_hat);

        out[0] = BinaryElem128::one();
        let mut filled = 1usize;
        for b in 0..log_k {
            let w = w_hat[b];
            let take = filled.min(count - filled);
            for i in 0..take {
                out[filled + i] = out[i].mul(&w);
            }
            filled += take;
            if filled >= count {
                break;
            }
        }
    }

    /// Evaluate the LCH novel-basis polynomial `P(z) = Σ_{j=0}^{K-1} coeffs[j] · X_j(z)`
    /// at an arbitrary field point `z ∈ GF(2^128)` (including OOD points `z ∉ D`).
    pub fn eval_lch_poly(&self, coeffs: &[F128], z: F128) -> F128 {
        let k = coeffs.len();
        debug_assert!(k.is_power_of_two() && k <= (1usize << self.log_n));
        let log_k = k.trailing_zeros() as usize;

        let mut w_hat = [BinaryElem128::zero(); 16];
        debug_assert!(log_k <= 16);
        self.eval_w_hat(log_k, z, &mut w_hat);

        let mut fold = [BinaryElem128::zero(); 1024];
        debug_assert!(k <= 1024);
        fold[..k].copy_from_slice(coeffs);

        let mut len = k;
        for b in (0..log_k).rev() {
            let half = len >> 1;
            let w = w_hat[b];
            for i in 0..half {
                fold[i] = fold[i].add(&fold[i + half].mul(&w));
            }
            len = half;
        }
        fold[0]
    }
}

fn generate_evals(basis: &[F128]) -> Vec<Vec<F128>> {
    let l = basis.len();
    let mut evals: Vec<Vec<F128>> = Vec::with_capacity(l);
    evals.push(basis.to_vec());

    for i in 1..l {
        let prev = &evals[i - 1];
        let mut row = Vec::with_capacity(l - i);
        for k in 1..prev.len() {
            row.push(prev[k].mul(&prev[k].add(&prev[0])));
        }
        evals.push(row);
    }

    for row in evals.iter_mut() {
        let inv = row[0].inv();
        for v in row.iter_mut() {
            *v = v.mul(&inv);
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
