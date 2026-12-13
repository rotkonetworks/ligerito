//! VEIL Multiplicative k-ZK Reed-Solomon Code (`C_had`) and Product Code (`C★`).
//!
//! Implements the exact code abstraction required by VEIL `ZkHadamard` (Lemma 3.6) and
//! `ZkR1CSEval` (Lemma 3.9) (Dalal-Hemo-Rabinovich-Rothblum, ePrint 2026/683):
//!
//! - Evaluation domain `D = { ω_j = F128::new(j, 0) : j ∈ 0..N }` (`N = 2^log_n`).
//! - Systematic message points outside `D`: `α_i = F128::new(N + i, 0)` for `i ∈ 0..4`.
//! - Vanishing polynomial `Z_A(z) = ∏_{i=0}^3 (z + α_i)` (degree 4, nonzero everywhere on `D`).
//! - Lagrange basis `L_i(z) = (∏_{m ≠ i} (z + α_m)) / 6` (since `∏_{m ≠ i} (α_i + α_m) = 1·2·3 = 6`
//!   in `GF(2^128)` for every `i ∈ 0..4`).
//! - Multiplicative `k`-ZK code `C_had : F^{4 + k} -> F^N`:
//!     `C_had(v, R)[j] = Σ_{i=0}^3 v[i]·L_i(ω_j) + Z_A(ω_j)·P_R(ω_j)`
//!   where `P_R(z) = Σ_{m=0}^{k-1} R[m]·X_m(z)` has degree `< k`.
//!   - `deg(P_{v,R}) < 4 + k`, so `C_had` is a linear `[N, 4+k]` MDS RS code.
//!   - `P_{v,R}(α_i) = v[i]` for `i ∈ 0..4`.
//!   - On any `q ≤ k` distinct points of `D`, `Z_A(ω_j) ≠ 0`, so `R ↦ (Z_A(ω_j) P_R(ω_j))`
//!     is an exact bijection `F^k -> F^q`, giving perfect `k`-ZK!
//! - Product code `C★ = RS[D, K_star]` (`K_star = 2*(4 + k) - 1`), with reduction function
//!     `D(Φ) = [Φ(α_0), Φ(α_1), Φ(α_2), Φ(α_3)]`.
//!   For any `c_a = C_had(a, R_a)`, `c_b = C_had(b, R_b)`, `c_c = C_had(c, R_c)`,
//!   `(c_a ∘ c_b + c_c)` is a codeword of `C★` whose LCH coefficients `H ∈ F^{K_star}` satisfy
//!   `D(H)[i] = a[i]·b[i] + c[i]` for all `i ∈ 0..4`.

use alloc::vec;
use alloc::vec::Vec;

use super::field::F128;
use super::ntt::AdditiveNtt;

/// Number of Hadamard rows (`m' = 2` quadratic gates + `2` VEIL padding rows = `4`).
pub const HAD_N: usize = 4;

/// `∏_{m ≠ i} (α_i + α_m) = 1 · x · (x + 1) = x^2 + x = 6` in `GF(2^128)` for `α_i = N + i`.
const LAGRANGE_DEN: F128 = F128::new(6, 0);

/// Precomputed tables for `C_had` and `C★` over domain `D` of size `N = 2^log_n`.
#[derive(Clone, Debug)]
pub struct HadamardCode {
    pub log_n: usize,
    pub n: usize,
    pub alphas: [F128; HAD_N],
    pub den_inv: F128,
    /// Precomputed `Z_A(ω_j)` for `j ∈ 0..N`.
    pub z_a_eval: Vec<F128>,
    /// Precomputed `L_i(ω_j)` for `i ∈ 0..4`, `j ∈ 0..N`.
    pub lagrange_eval: [Vec<F128>; HAD_N],
    /// 512-point LCH NTT (`log = 9`) for exact inverse recovery of `K_star <= 512` LCH coeffs.
    pub ntt_512: AdditiveNtt,
}

impl HadamardCode {
    /// Precompute tables for domain size `N = 2^log_n` (requires `log_n >= 9`).
    pub fn new(log_n: usize) -> Self {
        assert!(log_n >= 9 && log_n <= 16);
        let n = 1usize << log_n;
        let alphas = [
            F128::new(n as u64, 0),
            F128::new((n + 1) as u64, 0),
            F128::new((n + 2) as u64, 0),
            F128::new((n + 3) as u64, 0),
        ];
        let den_inv = LAGRANGE_DEN.inv();

        let mut z_a_eval = vec![F128::ZERO; n];
        let mut lagrange_eval = [
            vec![F128::ZERO; n],
            vec![F128::ZERO; n],
            vec![F128::ZERO; n],
            vec![F128::ZERO; n],
        ];

        for j in 0..n {
            let z = F128::new(j as u64, 0);
            let d0 = z + alphas[0];
            let d1 = z + alphas[1];
            let d2 = z + alphas[2];
            let d3 = z + alphas[3];
            z_a_eval[j] = (d0 * d1) * (d2 * d3);
            lagrange_eval[0][j] = (d1 * d2) * d3 * den_inv;
            lagrange_eval[1][j] = (d0 * d2) * d3 * den_inv;
            lagrange_eval[2][j] = (d0 * d1) * d3 * den_inv;
            lagrange_eval[3][j] = (d0 * d1) * d2 * den_inv;
        }

        Self {
            log_n,
            n,
            alphas,
            den_inv,
            z_a_eval,
            lagrange_eval,
            ntt_512: AdditiveNtt::standard(9),
        }
    }

    /// Encode `(v, pad)` under `C_had` into `out` (length `N`), zero heap allocations.
    pub fn encode_had(&self, ntt: &AdditiveNtt, v: &[F128; HAD_N], pad: &[F128], out: &mut [F128]) {
        debug_assert_eq!(out.len(), self.n);
        ntt.rs_encode_arbitrary(pad, out);
        let l0 = &self.lagrange_eval[0];
        let l1 = &self.lagrange_eval[1];
        let l2 = &self.lagrange_eval[2];
        let l3 = &self.lagrange_eval[3];
        let za = &self.z_a_eval;
        let (v0, v1, v2, v3) = (v[0], v[1], v[2], v[3]);
        for j in 0..self.n {
            out[j] = v0 * l0[j] + v1 * l1[j] + v2 * l2[j] + v3 * l3[j] + za[j] * out[j];
        }
    }

    /// Evaluate `C_had(v, pad)[j]` at a single domain index `j ∈ 0..N` (verifier query check).
    #[inline]
    pub fn eval_had_at(&self, ntt: &AdditiveNtt, v: &[F128; HAD_N], pad: &[F128], j: usize) -> F128 {
        let z = F128::new(j as u64, 0);
        let p_r = ntt.eval_lch_poly(pad, z);
        v[0] * self.lagrange_eval[0][j]
            + v[1] * self.lagrange_eval[1][j]
            + v[2] * self.lagrange_eval[2][j]
            + v[3] * self.lagrange_eval[3][j]
            + self.z_a_eval[j] * p_r
    }

    /// [`Self::eval_had_at`] given `p_r = rs_encode_arbitrary(pad)[j]` (already encoded over `D`).
    #[inline]
    pub fn eval_had_at_encoded(&self, v: &[F128; HAD_N], p_r: F128, j: usize) -> F128 {
        v[0] * self.lagrange_eval[0][j]
            + v[1] * self.lagrange_eval[1][j]
            + v[2] * self.lagrange_eval[2][j]
            + v[3] * self.lagrange_eval[3][j]
            + self.z_a_eval[j] * p_r
    }

    /// Compute the exact LCH coefficients `H ∈ F^{k_star}` of the product-code polynomial
    /// `P_a(z)·P_b(z) + P_c(z)` from the first `512` evaluations of `(c_a ∘ c_b + c_c)`.
    pub fn hadamard_residual_coeffs(
        &self,
        c_a: &[F128],
        c_b: &[F128],
        c_c: &[F128],
        k_star: usize,
        out_coeffs: &mut [F128],
    ) {
        debug_assert!(k_star <= 512);
        debug_assert_eq!(out_coeffs.len(), k_star);
        let mut buf = [F128::ZERO; 512];
        for j in 0..512 {
            buf[j] = c_a[j] * c_b[j] + c_c[j];
        }
        self.ntt_512.inverse(&mut buf);
        #[cfg(debug_assertions)]
        for &tail in &buf[k_star..] {
            debug_assert!(tail.is_zero(), "product polynomial degree exceeded k_star");
        }
        out_coeffs.copy_from_slice(&buf[..k_star]);
    }

    /// Reduction function `D(Φ) = [Φ(α_0), Φ(α_1), Φ(α_2), Φ(α_3)]` for `Φ ∈ F^{k_star}`.
    #[inline]
    pub fn reduce_star(&self, ntt: &AdditiveNtt, phi: &[F128]) -> [F128; HAD_N] {
        [
            ntt.eval_lch_poly(phi, self.alphas[0]),
            ntt.eval_lch_poly(phi, self.alphas[1]),
            ntt.eval_lch_poly(phi, self.alphas[2]),
            ntt.eval_lch_poly(phi, self.alphas[3]),
        ]
    }
}
