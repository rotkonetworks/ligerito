//! Complete Executable VEIL Zero-Knowledge Simulator (Single-Use, T-Use Multi-Signature,
//! Constructive `ZkCodeEquiv` LCH Bijection, and Programmable-ROM Full Signature Simulator).
//!
//! 1-to-1 executable Rust counterpart of `lean/VeilLigerito/ZeroKnowledge.lean` (Theorems 3A & 3B)
//! and `lean/VeilLigerito/ZkCode.lean` (`ZkCodeEquiv`).
//!
//! ## Constructive VEIL `k`-ZK Bijection (`LchZkCodeEquiv`)
//! Given any `m <= k` distinct evaluation points `z_0, ..., z_{m-1} ∈ GF(2^128)` (domain points
//! `D[j]` and/or out-of-domain points `α ∉ D`):
//! - Split padding `p ∈ F^k` into `p_lo = p[0..m]` and `resid = p[m..k]`.
//! - Since `{X_0, ..., X_{m-1}}` spans all of `F[z]_{<m}`, the `m × m` LCH evaluation matrix
//!   `A[t][j] = X_j(z_t)` is ALWAYS invertible over `GF(2^128)`.
//! - `to_eval_and_resid(p) = (eval(0^P || p, z), p[m..k])`.
//! - `from_eval_and_resid(y, resid) = (A⁻¹ · (y + eval(0^P || (0^m || resid), z))) || resid`.
//!
//! This gives a concrete, computable bijection `ProverRand ↔ SimRand` certifying exact
//! information-theoretic zero-knowledge for ALL 4 profiles (`Udr128`, `FastUdr128`, `Slim128`,
//! and 4-use `Multi4Udr128`).

use alloc::vec;
use alloc::vec::Vec;

use ligerito_binary_fields::{BinaryElem128, BinaryFieldElement};

use crate::blake3::{Blake3Xof, Hash, hash_pk_leaf, hash_sig_leaf};
use crate::merkle::{build_pk_tree, build_sig_tree, open_multi, verify_multi};
use crate::ntt::{AdditiveNtt, F128, f128_to_le_bytes, pack_zk_coeffs};
use crate::protocol::{PREFIX_LEN, Params, Profile, PublicKey, Signature};

/// Constructive VEIL `k`-ZK code bijection `F^k ↔ F^m × F^{k - m}` for any `m <= k` distinct
/// evaluation points `z_0, ..., z_{m-1} ∈ GF(2^128)` (domain indices and/or OOD points).
///
/// Mirrors `ZkCodeEquiv` in `lean/VeilLigerito/ZkCode.lean`.
#[derive(Clone, Debug)]
pub struct LchZkCodeEquiv {
    pad_len: usize,
    prefix_len: usize,
    points: Vec<F128>,
    /// Row-major `m × m` inverse of `A[t][j] = X_j(points[t])` (`0 <= t, j < m`).
    a_inv: Vec<F128>,
}

impl LchZkCodeEquiv {
    /// Construct the exact bijection for `m <= pad_len` distinct field points `points`.
    /// Returns `None` if `points.len() > pad_len` or if any two points coincide (singular matrix).
    pub fn from_points(
        ntt: &AdditiveNtt,
        pad_len: usize,
        prefix_len: usize,
        points: &[F128],
    ) -> Option<Self> {
        let m = points.len();
        if m > pad_len {
            return None;
        }
        if m == 0 {
            return Some(Self {
                pad_len,
                prefix_len,
                points: Vec::new(),
                a_inv: Vec::new(),
            });
        }

        // Augmented matrix `[A | I]` stored as `m` rows of length `2 * m`.
        let stride = 2 * m;
        let mut aug = vec![F128::zero(); m * stride];
        for t in 0..m {
            let row = &mut aug[t * stride..t * stride + stride];
            ntt.eval_lch_basis(m, points[t], &mut row[..m]);
            row[m + t] = F128::one();
        }

        // Gauss-Jordan elimination over GF(2^128) inside a single SIMD target-feature scope.
        struct GaussJordanOp<'a> {
            m: usize,
            stride: usize,
            aug: &'a mut [F128],
        }

        impl<S: ligerito_binary_fields::simd::BinarySimd>
            ligerito_binary_fields::simd::Operation<S> for GaussJordanOp<'_>
        {
            type Output = bool;

            #[inline(always)]
            fn portable(self, simd: S) -> bool {
                let m = self.m;
                let stride = self.stride;
                let aug = self.aug;
                let mut piv_buf = vec![F128::zero(); stride];

                for col in 0..m {
                    // Find non-zero pivot at or below `col`.
                    let mut piv_row = None;
                    for r in col..m {
                        if aug[r * stride + col] != F128::zero() {
                            piv_row = Some(r);
                            break;
                        }
                    }
                    let Some(piv) = piv_row else {
                        return false;
                    };
                    if piv != col {
                        for j in col..stride {
                            aug.swap(col * stride + j, piv * stride + j);
                        }
                    }

                    // Normalize pivot row so `aug[col][col] = 1`.
                    let piv_val = aug[col * stride + col];
                    if piv_val != F128::one() {
                        let inv = piv_val.inv();
                        let row = &mut aug[col * stride..col * stride + stride];
                        for j in col..stride {
                            row[j] = simd.mul_gf128(row[j], inv);
                        }
                    }

                    // Eliminate `col` from every other row using vectorized `axpy_gf128`.
                    let rem = stride - col;
                    piv_buf[..rem].copy_from_slice(&aug[col * stride + col..col * stride + stride]);
                    let piv_slice = &piv_buf[..rem];
                    for r in 0..m {
                        if r == col {
                            continue;
                        }
                        let factor = aug[r * stride + col];
                        if factor != F128::zero() {
                            let dst = &mut aug[r * stride + col..r * stride + stride];
                            simd.axpy_gf128(dst, piv_slice, factor);
                        }
                    }
                }
                true
            }
        }

        if !ligerito_binary_fields::simd::dispatch(GaussJordanOp {
            m,
            stride,
            aug: &mut aug,
        }) {
            return None;
        }

        let mut a_inv = vec![F128::zero(); m * m];
        for r in 0..m {
            a_inv[r * m..(r + 1) * m]
                .copy_from_slice(&aug[r * stride + m..r * stride + 2 * m]);
        }

        Some(Self {
            pad_len,
            prefix_len,
            points: points.to_vec(),
            a_inv,
        })
    }

    /// Construct from distinct domain query indices `queries` plus optional OOD points `ood_points`.
    pub fn from_queries_and_ood(
        ntt: &AdditiveNtt,
        params: &Params,
        queries: &[usize],
        ood_points: &[F128],
    ) -> Option<Self> {
        let mut pts = Vec::with_capacity(queries.len() + ood_points.len());
        for &j in queries {
            pts.push(BinaryElem128::from_value(j as u128));
        }
        pts.extend_from_slice(ood_points);
        Self::from_points(ntt, params.pad_len(), params.prefix_len, &pts)
    }

    #[inline]
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    #[inline]
    pub fn pad_len(&self) -> usize {
        self.pad_len
    }

    #[inline]
    pub fn resid_len(&self) -> usize {
        self.pad_len - self.points.len()
    }

    /// Forward bijection `p ∈ F^k -> (y ∈ F^m, resid ∈ F^{k - m})` where
    /// `y[t] = P_{0^P || p}(points[t])` and `resid = p[m..k]`.
    pub fn to_eval_and_resid(&self, ntt: &AdditiveNtt, pad: &[F128]) -> (Vec<F128>, Vec<F128>) {
        debug_assert_eq!(pad.len(), self.pad_len);
        let m = self.points.len();
        let k_tot = self.pad_len + self.prefix_len;

        let mut w = vec![F128::zero(); k_tot];
        w[..self.pad_len].copy_from_slice(pad);

        let mut y = Vec::with_capacity(m);
        for &z in &self.points {
            y.push(ntt.eval_lch_poly(&w, z));
        }
        let resid = pad[m..self.pad_len].to_vec();
        (y, resid)
    }

    /// Inverse bijection `(y ∈ F^m, resid ∈ F^{k - m}) -> p ∈ F^k` such that
    /// `P_{0^P || p}(points[t]) = y[t]` and `p[m..k] = resid`.
    pub fn from_eval_and_resid(&self, ntt: &AdditiveNtt, y: &[F128], resid: &[F128]) -> Vec<F128> {
        let m = self.points.len();
        debug_assert_eq!(y.len(), m);
        debug_assert_eq!(resid.len(), self.pad_len - m);
        let k_tot = self.pad_len + self.prefix_len;

        // Evaluate the high-degree residual `w_hi = [0^m, resid, 0^P]` at each point.
        let mut w_hi = vec![F128::zero(); k_tot];
        w_hi[m..self.pad_len].copy_from_slice(resid);

        let mut rhs = Vec::with_capacity(m);
        for (t, &z) in self.points.iter().enumerate() {
            let hi_val = ntt.eval_lch_poly(&w_hi, z);
            rhs.push(y[t].add(&hi_val));
        }

        // Solve `p_lo = A⁻¹ · rhs`.
        let mut pad = vec![F128::zero(); self.pad_len];
        for r in 0..m {
            let mut acc = F128::zero();
            let row = &self.a_inv[r * m..(r + 1) * m];
            for c in 0..m {
                acc = acc.add(&row[c].mul(&rhs[c]));
            }
            pad[r] = acc;
        }
        pad[m..self.pad_len].copy_from_slice(resid);
        pad
    }
}

// ===========================================================================
// Single-Use VEIL Simulator (mirrors `ZeroKnowledge.lean` Theorem 3A)
// ===========================================================================

/// Honest prover randomness for one key + one signature (`Protocol.ProverRand`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProverRand {
    pub p_pk: Vec<F128>,
    pub p_rev: Vec<F128>,
    pub r_mask: Vec<F128>,
}

impl ProverRand {
    pub fn sample(params: &Params, seed: &Hash) -> Self {
        let mut xof = Blake3Xof::from_seed(seed, 0x5052_4F56_524E_4401);
        let p_pk = (0..params.pad_len()).map(|_| xof.next_f128()).collect();
        let p_rev = (0..params.pad_len()).map(|_| xof.next_f128()).collect();
        let r_mask = (0..params.k_total()).map(|_| xof.next_f128()).collect();
        Self { p_pk, p_rev, r_mask }
    }
}

/// Verifier challenges (`Protocol.VerifierRand`), supporting optional OOD points (`Slim128`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifierRand {
    pub rho1: F128,
    pub rho2: F128,
    /// Strictly distinct query indices in `[0, N)`.
    pub queries: Vec<usize>,
    /// Optional out-of-domain points `α ∉ D` (length `params.ood_samples`).
    pub ood_points: Vec<F128>,
}

impl VerifierRand {
    /// Sample uniform distinct query indices, `(rho1, rho2)`, and optional OOD points.
    pub fn sample_distinct(params: &Params, seed: &Hash) -> Self {
        let mut xof = Blake3Xof::from_seed(seed, 0x5645_5249_524E_4401);
        let rho1 = xof.next_f128();
        let rho2 = xof.next_f128();

        let mask = (params.code_len() - 1) as u16;
        let mut queries = Vec::with_capacity(params.num_queries);
        while queries.len() < params.num_queries {
            let idx = (xof.next_u16() & mask) as usize;
            if !queries.contains(&idx) {
                queries.push(idx);
            }
        }
        queries.sort_unstable();

        let domain_bound = 1u128 << params.log_n();
        let mut ood_points = Vec::with_capacity(params.ood_samples);
        while ood_points.len() < params.ood_samples {
            let pt = xof.next_f128();
            if pt.poly().value() >= domain_bound && !ood_points.contains(&pt) {
                ood_points.push(pt);
            }
        }

        Self {
            rho1,
            rho2,
            queries,
            ood_points,
        }
    }
}

/// Complete verifier view (`Protocol.VerifierView`) in one protocol execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifierView {
    pub rho1: F128,
    pub rho2: F128,
    pub queries: Vec<usize>,
    pub ood_points: Vec<F128>,
    /// `(e_pk, e_rev, e_mask)` per OOD point (`3 * ood_points.len()` elements).
    pub ood_evals: Vec<F128>,
    pub delta_tail: Vec<F128>,
    pub x_comb: Vec<F128>,
    pub opened_pk: Vec<F128>,
    pub opened_rev: Vec<F128>,
    pub opened_mask: Vec<F128>,
}

/// Witness-independent simulator randomness (`ZeroKnowledge.SimRand`).
/// Exact cardinality matches `ProverRand`:
/// `|y_pk| + |ood_pk| + |resid| + |delta_sim| + |x_sim| = m + (k - m) + k + (k + P) = 3k + P`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimRand {
    pub y_pk: Vec<F128>,
    pub ood_pk: Vec<F128>,
    pub resid: Vec<F128>,
    pub delta_sim: Vec<F128>,
    pub x_sim: Vec<F128>,
}

impl SimRand {
    pub fn sample(params: &Params, num_queries: usize, seed: &Hash) -> Self {
        let m = num_queries + params.ood_samples;
        assert!(m <= params.pad_len(), "VEIL k-ZK budget exceeded: {m} > {}", params.pad_len());
        let mut xof = Blake3Xof::from_seed(seed, 0x5349_4D52_4E44_0001);
        let y_pk = (0..num_queries).map(|_| xof.next_f128()).collect();
        let ood_pk = (0..params.ood_samples).map(|_| xof.next_f128()).collect();
        let resid = (0..(params.pad_len() - m)).map(|_| xof.next_f128()).collect();
        let delta_sim = (0..params.pad_len()).map(|_| xof.next_f128()).collect();
        let x_sim = (0..params.k_total()).map(|_| xof.next_f128()).collect();
        Self {
            y_pk,
            ood_pk,
            resid,
            delta_sim,
            x_sim,
        }
    }
}

/// Honest execution view (`Protocol.realView`).
pub fn real_view(
    ntt: &AdditiveNtt,
    params: &Params,
    secret_prefix: &[F128; PREFIX_LEN],
    p_r: &ProverRand,
    v_r: &VerifierRand,
) -> VerifierView {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();
    let n = params.code_len();

    let mut w_pk = vec![F128::zero(); k_tot];
    let mut w_rev = vec![F128::zero(); k_tot];
    pack_zk_coeffs(secret_prefix, &p_r.p_pk, &mut w_pk);
    pack_zk_coeffs(secret_prefix, &p_r.p_rev, &mut w_rev);

    let mut c_pk = vec![F128::zero(); n];
    let mut c_rev = vec![F128::zero(); n];
    let mut c_mask = vec![F128::zero(); n];
    ntt.rs_encode(&w_pk, &mut c_pk);
    ntt.rs_encode(&w_rev, &mut c_rev);
    ntt.rs_encode(&p_r.r_mask, &mut c_mask);

    let delta_tail: Vec<F128> = (0..pad_len).map(|i| p_r.p_pk[i].add(&p_r.p_rev[i])).collect();
    let x_comb: Vec<F128> = (0..k_tot)
        .map(|i| {
            v_r.rho1
                .mul(&w_pk[i])
                .add(&v_r.rho2.mul(&w_rev[i]))
                .add(&p_r.r_mask[i])
        })
        .collect();

    let mut ood_evals = Vec::with_capacity(v_r.ood_points.len() * 3);
    for &alpha in &v_r.ood_points {
        ood_evals.push(ntt.eval_lch_poly(&w_pk, alpha));
        ood_evals.push(ntt.eval_lch_poly(&w_rev, alpha));
        ood_evals.push(ntt.eval_lch_poly(&p_r.r_mask, alpha));
    }

    let opened_pk = v_r.queries.iter().map(|&j| c_pk[j]).collect();
    let opened_rev = v_r.queries.iter().map(|&j| c_rev[j]).collect();
    let opened_mask = v_r.queries.iter().map(|&j| c_mask[j]).collect();

    VerifierView {
        rho1: v_r.rho1,
        rho2: v_r.rho2,
        queries: v_r.queries.clone(),
        ood_points: v_r.ood_points.clone(),
        ood_evals,
        delta_tail,
        x_comb,
        opened_pk,
        opened_rev,
        opened_mask,
    }
}

/// **Witness-Independent VEIL Simulator (`ZeroKnowledge.simView`)**.
/// NEVER sees the secret prefix `s`! Reconstructs `opened_rev`, `opened_mask`, and OOD
/// evaluations using the exact algebraic verifier equations.
pub fn sim_view(
    ntt: &AdditiveNtt,
    params: &Params,
    v_r: &VerifierRand,
    sim_r: &SimRand,
) -> VerifierView {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();
    let n = params.code_len();

    let mut delta_coeffs = vec![F128::zero(); k_tot];
    delta_coeffs[..pad_len].copy_from_slice(&sim_r.delta_sim);

    let mut c_delta = vec![F128::zero(); n];
    let mut c_x = vec![F128::zero(); n];
    ntt.rs_encode(&delta_coeffs, &mut c_delta);
    ntt.rs_encode(&sim_r.x_sim, &mut c_x);

    let mut ood_evals = Vec::with_capacity(v_r.ood_points.len() * 3);
    for (t, &alpha) in v_r.ood_points.iter().enumerate() {
        let e_pk = sim_r.ood_pk[t];
        let p_delta = ntt.eval_lch_poly(&delta_coeffs, alpha);
        let e_rev = e_pk.add(&p_delta);
        let p_x = ntt.eval_lch_poly(&sim_r.x_sim, alpha);
        let e_mask = p_x.add(&v_r.rho1.mul(&e_pk)).add(&v_r.rho2.mul(&e_rev));
        ood_evals.push(e_pk);
        ood_evals.push(e_rev);
        ood_evals.push(e_mask);
    }

    let mut opened_rev = Vec::with_capacity(v_r.queries.len());
    let mut opened_mask = Vec::with_capacity(v_r.queries.len());
    for (t, &j) in v_r.queries.iter().enumerate() {
        let c_pk = sim_r.y_pk[t];
        let c_rev = c_pk.add(&c_delta[j]);
        let c_mask = c_x[j].add(&v_r.rho1.mul(&c_pk)).add(&v_r.rho2.mul(&c_rev));
        opened_rev.push(c_rev);
        opened_mask.push(c_mask);
    }

    VerifierView {
        rho1: v_r.rho1,
        rho2: v_r.rho2,
        queries: v_r.queries.clone(),
        ood_points: v_r.ood_points.clone(),
        ood_evals,
        delta_tail: sim_r.delta_sim.clone(),
        x_comb: sim_r.x_sim.clone(),
        opened_pk: sim_r.y_pk.clone(),
        opened_rev,
        opened_mask,
    }
}

/// Verifier acceptance predicate on a [`VerifierView`] (`Protocol.verifierAccepts` + OOD checks).
pub fn verify_view(ntt: &AdditiveNtt, params: &Params, v: &VerifierView) -> bool {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();
    let n = params.code_len();

    if v.delta_tail.len() != pad_len
        || v.x_comb.len() != k_tot
        || v.opened_pk.len() != v.queries.len()
        || v.opened_rev.len() != v.queries.len()
        || v.opened_mask.len() != v.queries.len()
        || v.ood_evals.len() != v.ood_points.len() * 3
    {
        return false;
    }

    let mut delta_coeffs = vec![F128::zero(); k_tot];
    delta_coeffs[..pad_len].copy_from_slice(&v.delta_tail);

    for (t, &alpha) in v.ood_points.iter().enumerate() {
        let e_pk = v.ood_evals[3 * t];
        let e_rev = v.ood_evals[3 * t + 1];
        let e_mask = v.ood_evals[3 * t + 2];
        if e_pk.add(&e_rev) != ntt.eval_lch_poly(&delta_coeffs, alpha) {
            return false;
        }
        if v.rho1.mul(&e_pk).add(&v.rho2.mul(&e_rev)).add(&e_mask)
            != ntt.eval_lch_poly(&v.x_comb, alpha)
        {
            return false;
        }
    }

    let mut c_delta = vec![F128::zero(); n];
    let mut c_x = vec![F128::zero(); n];
    ntt.rs_encode(&delta_coeffs, &mut c_delta);
    ntt.rs_encode(&v.x_comb, &mut c_x);

    for (t, &j) in v.queries.iter().enumerate() {
        let c_pk = v.opened_pk[t];
        let c_rev_rec = c_pk.add(&c_delta[j]);
        let c_mask_rec = c_x[j].add(&v.rho1.mul(&c_pk)).add(&v.rho2.mul(&c_rev_rec));
        if c_rev_rec != v.opened_rev[t] || c_mask_rec != v.opened_mask[t] {
            return false;
        }
    }
    true
}

/// Forward map of the exact single-use VEIL ZK bijection: `ProverRand -> SimRand`
/// (`ZeroKnowledge.realToSim`).
pub fn real_to_sim(
    equiv: &LchZkCodeEquiv,
    ntt: &AdditiveNtt,
    params: &Params,
    secret_prefix: &[F128; PREFIX_LEN],
    v_r: &VerifierRand,
    p_r: &ProverRand,
) -> SimRand {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();
    let q = v_r.queries.len();

    let (eval_pad, resid) = equiv.to_eval_and_resid(ntt, &p_r.p_pk);

    // Shift by secret prefix polynomial `P_{s || 0^k}` evaluated at each point.
    let mut w_s0 = vec![F128::zero(); k_tot];
    w_s0[pad_len..k_tot].copy_from_slice(secret_prefix);

    let mut y_pk = Vec::with_capacity(q);
    for (t, &j) in v_r.queries.iter().enumerate() {
        let shift = ntt.eval_lch_poly(&w_s0, BinaryElem128::from_value(j as u128));
        y_pk.push(shift.add(&eval_pad[t]));
    }
    let mut ood_pk = Vec::with_capacity(v_r.ood_points.len());
    for (t, &alpha) in v_r.ood_points.iter().enumerate() {
        let shift = ntt.eval_lch_poly(&w_s0, alpha);
        ood_pk.push(shift.add(&eval_pad[q + t]));
    }

    let mut w_pk = vec![F128::zero(); k_tot];
    let mut w_rev = vec![F128::zero(); k_tot];
    pack_zk_coeffs(secret_prefix, &p_r.p_pk, &mut w_pk);
    pack_zk_coeffs(secret_prefix, &p_r.p_rev, &mut w_rev);

    let delta_sim: Vec<F128> = (0..pad_len).map(|i| p_r.p_pk[i].add(&p_r.p_rev[i])).collect();
    let x_sim: Vec<F128> = (0..k_tot)
        .map(|i| {
            v_r.rho1
                .mul(&w_pk[i])
                .add(&v_r.rho2.mul(&w_rev[i]))
                .add(&p_r.r_mask[i])
        })
        .collect();

    SimRand {
        y_pk,
        ood_pk,
        resid,
        delta_sim,
        x_sim,
    }
}

/// Inverse map of the exact single-use VEIL ZK bijection: `SimRand -> ProverRand`
/// (`ZeroKnowledge.simToReal`).
pub fn sim_to_real(
    equiv: &LchZkCodeEquiv,
    ntt: &AdditiveNtt,
    params: &Params,
    secret_prefix: &[F128; PREFIX_LEN],
    v_r: &VerifierRand,
    sim_r: &SimRand,
) -> ProverRand {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();
    let q = v_r.queries.len();

    let mut w_s0 = vec![F128::zero(); k_tot];
    w_s0[pad_len..k_tot].copy_from_slice(secret_prefix);

    let mut target = Vec::with_capacity(q + v_r.ood_points.len());
    for (t, &j) in v_r.queries.iter().enumerate() {
        let shift = ntt.eval_lch_poly(&w_s0, BinaryElem128::from_value(j as u128));
        target.push(shift.add(&sim_r.y_pk[t]));
    }
    for (t, &alpha) in v_r.ood_points.iter().enumerate() {
        let shift = ntt.eval_lch_poly(&w_s0, alpha);
        target.push(shift.add(&sim_r.ood_pk[t]));
    }

    let p_pk = equiv.from_eval_and_resid(ntt, &target, &sim_r.resid);
    let p_rev: Vec<F128> = (0..pad_len)
        .map(|i| p_pk[i].add(&sim_r.delta_sim[i]))
        .collect();

    let mut w_pk = vec![F128::zero(); k_tot];
    let mut w_rev = vec![F128::zero(); k_tot];
    pack_zk_coeffs(secret_prefix, &p_pk, &mut w_pk);
    pack_zk_coeffs(secret_prefix, &p_rev, &mut w_rev);

    let r_mask: Vec<F128> = (0..k_tot)
        .map(|i| {
            v_r.rho1
                .mul(&w_pk[i])
                .add(&v_r.rho2.mul(&w_rev[i]))
                .add(&sim_r.x_sim[i])
        })
        .collect();

    ProverRand {
        p_pk,
        p_rev,
        r_mask,
    }
}

// ===========================================================================
// T-Use Multi-Signature VEIL Simulator (mirrors `ZeroKnowledge.lean` Theorem 3B)
// Applies directly to `Multi4Udr128` (`4 * 123 = 492 <= 510 = k`).
// ===========================================================================

/// Prover randomness for `T` sequential signatures sharing ONE public key `p_pk ∈ F^k`
/// (`ZeroKnowledge.MultiProverRand`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiProverRand {
    pub p_pk: Vec<F128>,
    pub p_rev: Vec<Vec<F128>>,
    pub r_mask: Vec<Vec<F128>>,
}

impl MultiProverRand {
    pub fn sample(params: &Params, num_uses: usize, seed: &Hash) -> Self {
        let mut xof = Blake3Xof::from_seed(seed, 0x4D55_4C54_4950_0001);
        let p_pk = (0..params.pad_len()).map(|_| xof.next_f128()).collect();
        let mut p_rev = Vec::with_capacity(num_uses);
        let mut r_mask = Vec::with_capacity(num_uses);
        for _ in 0..num_uses {
            p_rev.push((0..params.pad_len()).map(|_| xof.next_f128()).collect());
            r_mask.push((0..params.k_total()).map(|_| xof.next_f128()).collect());
        }
        Self { p_pk, p_rev, r_mask }
    }
}

/// Witness-independent joint simulator randomness for `T` signatures (`ZeroKnowledge.MultiSimRand`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiSimRand {
    /// Flattened opened `c_pk` values across all `T` signatures (length `Σ_i |queries_i|`).
    pub y_pk: Vec<F128>,
    pub resid: Vec<F128>,
    pub delta_sim: Vec<Vec<F128>>,
    pub x_sim: Vec<Vec<F128>>,
}

impl MultiSimRand {
    pub fn sample(params: &Params, query_counts: &[usize], seed: &Hash) -> Self {
        let total_q: usize = query_counts.iter().sum();
        assert!(
            total_q <= params.pad_len(),
            "T-use VEIL k-ZK budget exceeded: {total_q} > {}",
            params.pad_len()
        );
        let mut xof = Blake3Xof::from_seed(seed, 0x4D55_4C54_4953_0001);
        let y_pk = (0..total_q).map(|_| xof.next_f128()).collect();
        let resid = (0..(params.pad_len() - total_q))
            .map(|_| xof.next_f128())
            .collect();
        let mut delta_sim = Vec::with_capacity(query_counts.len());
        let mut x_sim = Vec::with_capacity(query_counts.len());
        for _ in query_counts {
            delta_sim.push((0..params.pad_len()).map(|_| xof.next_f128()).collect());
            x_sim.push((0..params.k_total()).map(|_| xof.next_f128()).collect());
        }
        Self {
            y_pk,
            resid,
            delta_sim,
            x_sim,
        }
    }
}

/// Build the joint `LchZkCodeEquiv` across `T` signatures whose query sets are pairwise disjoint
/// (`Σ_i |queries_i| <= k`).
pub fn build_multi_equiv(
    ntt: &AdditiveNtt,
    params: &Params,
    v_rs: &[VerifierRand],
) -> Option<LchZkCodeEquiv> {
    let mut flat_pts = Vec::new();
    for v_r in v_rs {
        for &j in &v_r.queries {
            flat_pts.push(BinaryElem128::from_value(j as u128));
        }
    }
    LchZkCodeEquiv::from_points(ntt, params.pad_len(), params.prefix_len, &flat_pts)
}

/// Sample `T` verifier challenge tuples with pairwise-disjoint query indices (so all `T * q`
/// queried points are distinct, satisfying `hinj` in Theorem 3B).
pub fn sample_disjoint_multi_verifiers(
    params: &Params,
    num_uses: usize,
    seed: &Hash,
) -> Vec<VerifierRand> {
    let mut xof = Blake3Xof::from_seed(seed, 0x4D55_4C54_4956_0001);
    let mask = (params.code_len() - 1) as u16;
    let mut used = vec![false; params.code_len()];
    let mut out = Vec::with_capacity(num_uses);
    for _ in 0..num_uses {
        let rho1 = xof.next_f128();
        let rho2 = xof.next_f128();
        let mut queries = Vec::with_capacity(params.num_queries);
        while queries.len() < params.num_queries {
            let idx = (xof.next_u16() & mask) as usize;
            if !used[idx] {
                used[idx] = true;
                queries.push(idx);
            }
        }
        queries.sort_unstable();
        out.push(VerifierRand {
            rho1,
            rho2,
            queries,
            ood_points: Vec::new(),
        });
    }
    out
}

/// Joint honest execution across `T` signatures sharing ONE public key `p_pk`.
pub fn multi_real_view(
    ntt: &AdditiveNtt,
    params: &Params,
    secret_prefix: &[F128; PREFIX_LEN],
    p_r: &MultiProverRand,
    v_rs: &[VerifierRand],
) -> Vec<VerifierView> {
    v_rs.iter()
        .enumerate()
        .map(|(i, v_r)| {
            let single = ProverRand {
                p_pk: p_r.p_pk.clone(),
                p_rev: p_r.p_rev[i].clone(),
                r_mask: p_r.r_mask[i].clone(),
            };
            real_view(ntt, params, secret_prefix, &single, v_r)
        })
        .collect()
}

/// **Joint Witness-Independent Simulator for `T` Signatures (`ZeroKnowledge.multiSimView`)**.
pub fn multi_sim_view(
    ntt: &AdditiveNtt,
    params: &Params,
    v_rs: &[VerifierRand],
    sim_r: &MultiSimRand,
) -> Vec<VerifierView> {
    let mut offset = 0usize;
    v_rs.iter()
        .enumerate()
        .map(|(i, v_r)| {
            let q = v_r.queries.len();
            let y_i = sim_r.y_pk[offset..offset + q].to_vec();
            offset += q;
            let single_sim = SimRand {
                y_pk: y_i,
                ood_pk: Vec::new(),
                resid: Vec::new(),
                delta_sim: sim_r.delta_sim[i].clone(),
                x_sim: sim_r.x_sim[i].clone(),
            };
            sim_view(ntt, params, v_r, &single_sim)
        })
        .collect()
}

/// Forward map of the `T`-use VEIL ZK bijection (`ZeroKnowledge.multiRealToSim`).
pub fn multi_real_to_sim(
    equiv: &LchZkCodeEquiv,
    ntt: &AdditiveNtt,
    params: &Params,
    secret_prefix: &[F128; PREFIX_LEN],
    v_rs: &[VerifierRand],
    p_r: &MultiProverRand,
) -> MultiSimRand {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();
    let (eval_pad, resid) = equiv.to_eval_and_resid(ntt, &p_r.p_pk);

    let mut w_s0 = vec![F128::zero(); k_tot];
    w_s0[pad_len..k_tot].copy_from_slice(secret_prefix);

    let mut y_pk = Vec::with_capacity(eval_pad.len());
    let mut flat_idx = 0usize;
    for v_r in v_rs {
        for &j in &v_r.queries {
            let shift = ntt.eval_lch_poly(&w_s0, BinaryElem128::from_value(j as u128));
            y_pk.push(shift.add(&eval_pad[flat_idx]));
            flat_idx += 1;
        }
    }

    let mut w_pk = vec![F128::zero(); k_tot];
    pack_zk_coeffs(secret_prefix, &p_r.p_pk, &mut w_pk);

    let mut delta_sim = Vec::with_capacity(v_rs.len());
    let mut x_sim = Vec::with_capacity(v_rs.len());
    let mut w_rev = vec![F128::zero(); k_tot];
    for (i, v_r) in v_rs.iter().enumerate() {
        pack_zk_coeffs(secret_prefix, &p_r.p_rev[i], &mut w_rev);
        delta_sim.push(
            (0..pad_len)
                .map(|m| p_r.p_pk[m].add(&p_r.p_rev[i][m]))
                .collect(),
        );
        x_sim.push(
            (0..k_tot)
                .map(|m| {
                    v_r.rho1
                        .mul(&w_pk[m])
                        .add(&v_r.rho2.mul(&w_rev[m]))
                        .add(&p_r.r_mask[i][m])
                })
                .collect(),
        );
    }

    MultiSimRand {
        y_pk,
        resid,
        delta_sim,
        x_sim,
    }
}

/// Inverse map of the `T`-use VEIL ZK bijection (`ZeroKnowledge.multiSimToReal`).
pub fn multi_sim_to_real(
    equiv: &LchZkCodeEquiv,
    ntt: &AdditiveNtt,
    params: &Params,
    secret_prefix: &[F128; PREFIX_LEN],
    v_rs: &[VerifierRand],
    sim_r: &MultiSimRand,
) -> MultiProverRand {
    let k_tot = params.k_total();
    let pad_len = params.pad_len();

    let mut w_s0 = vec![F128::zero(); k_tot];
    w_s0[pad_len..k_tot].copy_from_slice(secret_prefix);

    let mut target = Vec::with_capacity(sim_r.y_pk.len());
    let mut flat_idx = 0usize;
    for v_r in v_rs {
        for &j in &v_r.queries {
            let shift = ntt.eval_lch_poly(&w_s0, BinaryElem128::from_value(j as u128));
            target.push(shift.add(&sim_r.y_pk[flat_idx]));
            flat_idx += 1;
        }
    }

    let p_pk = equiv.from_eval_and_resid(ntt, &target, &sim_r.resid);
    let mut w_pk = vec![F128::zero(); k_tot];
    pack_zk_coeffs(secret_prefix, &p_pk, &mut w_pk);

    let mut p_rev = Vec::with_capacity(v_rs.len());
    let mut r_mask = Vec::with_capacity(v_rs.len());
    let mut w_rev = vec![F128::zero(); k_tot];
    for (i, v_r) in v_rs.iter().enumerate() {
        let rev_i: Vec<F128> = (0..pad_len)
            .map(|m| p_pk[m].add(&sim_r.delta_sim[i][m]))
            .collect();
        pack_zk_coeffs(secret_prefix, &rev_i, &mut w_rev);
        let mask_i: Vec<F128> = (0..k_tot)
            .map(|m| {
                v_r.rho1
                    .mul(&w_pk[m])
                    .add(&v_r.rho2.mul(&w_rev[m]))
                    .add(&sim_r.x_sim[i][m])
            })
            .collect();
        p_rev.push(rev_i);
        r_mask.push(mask_i);
    }

    MultiProverRand {
        p_pk,
        p_rev,
        r_mask,
    }
}

// ===========================================================================
// Programmable-ROM Full Merkle Signature Simulator (bridges to `VerifierImpl.lean`)
// ===========================================================================

/// Complete witness-independent simulated `(PublicKey, Signature)` together with its
/// programmed ROM challenges `(rho1, rho2, queries, ood_points)`.
#[derive(Clone, Debug)]
pub struct SimulatedRomSignature {
    pub pk: PublicKey,
    pub sig: Signature,
    pub challenges: VerifierRand,
}

/// Produce a full Merkle-authenticated `(PublicKey, Signature)` WITHOUT knowing any secret prefix `s`!
///
/// Places the simulated opened leaves `(y_pk, opened_rev, opened_mask)` at `challenges.queries`
/// inside uniform random Merkle commitment tables (indistinguishable from real hidden leaves under
/// `k`-ZK + ROM hiding) and emits real deduplicated `open_multi` proofs for both trees.
pub fn simulate_signature_rom(
    profile: Profile,
    ntt: &AdditiveNtt,
    challenges: &VerifierRand,
    sim_seed: Hash,
) -> SimulatedRomSignature {
    let p = profile.params();
    let n = p.code_len();

    let sim_r = SimRand::sample(&p, challenges.queries.len(), &sim_seed);
    let view = sim_view(ntt, &p, challenges, &sim_r);

    // Populate dummy unopened table entries uniformly, then implant the simulated openings.
    let mut xof = Blake3Xof::from_seed(&sim_seed, 0x524F_4D44_554D_0001);
    let mut c_pk: Vec<F128> = (0..n).map(|_| xof.next_f128()).collect();
    let mut c_rev: Vec<F128> = (0..n).map(|_| xof.next_f128()).collect();
    let mut c_mask: Vec<F128> = (0..n).map(|_| xof.next_f128()).collect();

    for (pos, &j) in challenges.queries.iter().enumerate() {
        c_pk[j] = view.opened_pk[pos];
        c_rev[j] = view.opened_rev[pos];
        c_mask[j] = view.opened_mask[pos];
    }

    let mut pk_tree = vec![[0u8; 32]; 2 * n - 1];
    let mut sig_tree = vec![[0u8; 32]; 2 * n - 1];
    let pk_root = build_pk_tree(&c_pk, &mut pk_tree);
    let sig_root = build_sig_tree(&c_rev, &c_mask, &mut sig_tree);

    let mut pk_siblings = Vec::new();
    let mut sig_siblings = Vec::new();
    let mut cur = Vec::new();
    let mut next = Vec::new();
    open_multi(&pk_tree, n, &challenges.queries, &mut pk_siblings, &mut cur, &mut next);
    open_multi(&sig_tree, n, &challenges.queries, &mut sig_siblings, &mut cur, &mut next);

    SimulatedRomSignature {
        pk: PublicKey {
            profile,
            root: pk_root,
        },
        sig: Signature {
            profile,
            sig_root,
            ood_evals: view.ood_evals,
            fold_pow_nonce: 0,
            delta_tail: view.delta_tail,
            x_comb: view.x_comb,
            query_pow_nonce: 0,
            pk_leaves: view.opened_pk,
            pk_siblings,
            sig_siblings,
        },
        challenges: challenges.clone(),
    }
}

/// Concrete verifier under explicit (programmed ROM) challenges — exact Rust counterpart of
/// `VerifierImpl.verifyImpl` in `lean/VeilLigerito/VerifierImpl.lean`.
pub fn verify_with_programmed_challenges(
    pk: &PublicKey,
    ntt: &AdditiveNtt,
    sig: &Signature,
    challenges: &VerifierRand,
) -> bool {
    if sig.profile != pk.profile || sig.sig_root == pk.root {
        return false;
    }
    let p = pk.profile.params();
    let k_tot = p.k_total();
    let pad_len = p.pad_len();
    let n = p.code_len();

    if sig.delta_tail.len() != pad_len
        || sig.x_comb.len() != k_tot
        || sig.pk_leaves.len() != challenges.queries.len()
        || sig.ood_evals.len() != challenges.ood_points.len() * 3
    {
        return false;
    }

    let mut delta_coeffs = vec![F128::zero(); k_tot];
    delta_coeffs[..pad_len].copy_from_slice(&sig.delta_tail);

    for (t, &alpha) in challenges.ood_points.iter().enumerate() {
        let e_pk = sig.ood_evals[3 * t];
        let e_rev = sig.ood_evals[3 * t + 1];
        let e_mask = sig.ood_evals[3 * t + 2];
        if e_pk.add(&e_rev) != ntt.eval_lch_poly(&delta_coeffs, alpha) {
            return false;
        }
        if challenges
            .rho1
            .mul(&e_pk)
            .add(&challenges.rho2.mul(&e_rev))
            .add(&e_mask)
            != ntt.eval_lch_poly(&sig.x_comb, alpha)
        {
            return false;
        }
    }

    let mut c_delta = vec![F128::zero(); n];
    let mut c_x = vec![F128::zero(); n];
    ntt.rs_encode(&delta_coeffs, &mut c_delta);
    ntt.rs_encode(&sig.x_comb, &mut c_x);

    let mut pk_hashes = Vec::with_capacity(challenges.queries.len());
    let mut sig_hashes = Vec::with_capacity(challenges.queries.len());
    for (pos, &j) in challenges.queries.iter().enumerate() {
        let c_pk = sig.pk_leaves[pos];
        let c_rev = c_pk.add(&c_delta[j]);
        let c_mask = c_x[j]
            .add(&challenges.rho1.mul(&c_pk))
            .add(&challenges.rho2.mul(&c_rev));
        pk_hashes.push(hash_pk_leaf(j as u64, &f128_to_le_bytes(c_pk)));
        sig_hashes.push(hash_sig_leaf(
            j as u64,
            &f128_to_le_bytes(c_rev),
            &f128_to_le_bytes(c_mask),
        ));
    }

    let (mut ci, mut ch, mut ni, mut nh) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    verify_multi(
        &pk.root,
        n,
        &challenges.queries,
        &pk_hashes,
        &sig.pk_siblings,
        &mut ci,
        &mut ch,
        &mut ni,
        &mut nh,
    ) && verify_multi(
        &sig.sig_root,
        n,
        &challenges.queries,
        &sig_hashes,
        &sig.sig_siblings,
        &mut ci,
        &mut ch,
        &mut ni,
        &mut nh,
    )
}
