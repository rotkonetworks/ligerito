//! Sumcheck-based evaluation proofs for Ligerito polynomial commitments.
//!
//! Proves P(z_k) = v_k for specific positions z_k in the committed polynomial.
//! Uses a batched sumcheck: Σ_{x∈{0,1}^n} P(x) · Q(x) = Σ_k α_k · v_k
//! where Q(x) = Σ_k α_k · eq(z_k, x).
//!
//! After n sumcheck rounds, the claim reduces to P(r) · Q(r) at a random
//! point r. The verifier computes Q(r) and extracts P(r).
//!
//! `prove_with_evaluations` / `verify_with_evaluations` bind the claims to the
//! commitment: the first `initial_k` rounds of this sumcheck (over the column
//! variables) supply the Ligerito challenges `ρ_0`, and the residual claim
//! `Σ_x' P(ρ_0, x')·Q(ρ_0, x')` is glued into the main Ligerito sumcheck.
//!
//! The standalone `eval_sumcheck_prove` / `eval_sumcheck_verify` below run all
//! `n` rounds and return an unbound `P(r)`; on their own they prove nothing
//! about a commitment.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use binary_fields::BinaryFieldElement;

/// A single evaluation claim: the polynomial at position `index` equals `value`.
/// `index` is an integer whose binary representation gives the boolean evaluation point.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvalClaim<T: BinaryFieldElement> {
    pub index: usize,
    pub value: T,
}

/// Representation of a [`LinearClaim`]'s weight vector so structured claims
/// (`ring_switch` outer products and `GF(2^128)`-over-`GF(2^32)` basis expansions)
/// never materialize millions of explicit `(index, weight)` pairs on the verifier.
#[derive(Clone, Debug)]
pub enum LinearClaimForm<U: BinaryFieldElement> {
    /// Explicit sparse list of `(index, weight)` pairs.
    Sparse(Vec<(usize, U)>),
    /// Outer product: `W[i * col_w.len() + k] = row_w[i] * col_w[k]`.
    OuterProduct {
        row_w: Vec<U>,
        col_w: Vec<U>,
        logical_len: usize,
    },
    /// Basis-expanded sparse elements: `W[4 * elem_idx + d] = coeff * basis[d]`.
    Elem4Sparse {
        elems: Vec<(usize, U)>,
        basis: [U; 4],
    },
    /// Basis-expanded outer product:
    /// `W[4 * (base_elem + s * col_w.len() + t) + d] = row_w[s] * col_w[t] * basis[d]`.
    Elem4Outer {
        base_elem: usize,
        row_w: Vec<U>,
        col_w: Vec<U>,
        basis: [U; 4],
        logical_len: usize,
    },
}

/// A general linear / multilinear evaluation claim over extension field `U`:
/// proves `Σ_{(index, weight)} weight · P[index] == value`.
///
/// Subsumes point evaluations, sparse linear claims, and structured factored/basis-expanded
/// claims with identical Fiat-Shamir transcripts to their expanded sparse form.
#[derive(Clone, Debug)]
pub struct LinearClaim<U: BinaryFieldElement> {
    pub form: LinearClaimForm<U>,
    pub value: U,
}

impl<U: BinaryFieldElement> LinearClaim<U> {
    /// Construct an explicit sparse linear claim.
    pub fn sparse(weights: Vec<(usize, U)>, value: U) -> Self {
        Self {
            form: LinearClaimForm::Sparse(weights),
            value,
        }
    }

    /// Construct a factored outer-product linear claim `W[i * cols + k] = row_w[i] * col_w[k]`.
    pub fn outer_product(row_w: Vec<U>, col_w: Vec<U>, value: U) -> Self {
        let rw_nnz = row_w.iter().filter(|&&x| x != U::zero()).count();
        let cw_nnz = col_w.iter().filter(|&&x| x != U::zero()).count();
        Self {
            form: LinearClaimForm::OuterProduct {
                row_w,
                col_w,
                logical_len: rw_nnz * cw_nnz,
            },
            value,
        }
    }

    /// Construct a basis-expanded sparse element claim `W[4 * elem + d] = coeff * basis[d]`.
    /// Callers must pass only entries with `coeff != 0` (preserving duplicates if any)
    /// so `logical_len() == elems.len() * 4` matches the expanded sparse form identically.
    pub fn elem4_sparse(elems: Vec<(usize, U)>, basis: [U; 4], value: U) -> Self {
        Self {
            form: LinearClaimForm::Elem4Sparse { elems, basis },
            value,
        }
    }

    /// Construct a basis-expanded outer-product claim
    /// `W[4 * (base_elem + s * cols + t) + d] = row_w[s] * col_w[t] * basis[d]`.
    pub fn elem4_outer(
        base_elem: usize,
        row_w: Vec<U>,
        col_w: Vec<U>,
        basis: [U; 4],
        value: U,
    ) -> Self {
        let rw_nnz = row_w.iter().filter(|&&x| x != U::zero()).count();
        let cw_nnz = col_w.iter().filter(|&&x| x != U::zero()).count();
        let b_nnz = basis.iter().filter(|&&x| x != U::zero()).count();
        Self {
            form: LinearClaimForm::Elem4Outer {
                base_elem,
                row_w,
                col_w,
                basis,
                logical_len: rw_nnz * cw_nnz * b_nnz,
            },
            value,
        }
    }

    /// Exact logical weight count matching the fully materialized sparse representation
    /// (absorbed into Fiat-Shamir for zero-change transcript compatibility).
    pub fn logical_len(&self) -> usize {
        match &self.form {
            LinearClaimForm::Sparse(w) => w.len(),
            LinearClaimForm::OuterProduct { logical_len, .. } => *logical_len,
            LinearClaimForm::Elem4Sparse { elems, basis } => {
                let b_nnz = basis.iter().filter(|&&x| x != U::zero()).count();
                elems.len() * b_nnz
            }
            LinearClaimForm::Elem4Outer { logical_len, .. } => *logical_len,
        }
    }

    /// Returns `true` iff every non-zero index referenced by this claim is `< poly_len`.
    pub fn check_bounds(&self, poly_len: usize) -> bool {
        match &self.form {
            LinearClaimForm::Sparse(w) => w.iter().all(|&(idx, _)| idx < poly_len),
            LinearClaimForm::OuterProduct { row_w, col_w, .. } => {
                let cols = col_w.len();
                if cols == 0 || !col_w.iter().any(|&x| x != U::zero()) {
                    return true;
                }
                row_w
                    .iter()
                    .enumerate()
                    .filter(|(_, &rw)| rw != U::zero())
                    .all(|(i, _)| {
                        i.checked_mul(cols)
                            .and_then(|b| b.checked_add(cols))
                            .map(|end| end <= poly_len)
                            .unwrap_or(false)
                    })
            }
            LinearClaimForm::Elem4Sparse { elems, .. } => elems.iter().all(|&(e, _)| {
                e.checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .map(|end| end <= poly_len)
                    .unwrap_or(false)
            }),
            LinearClaimForm::Elem4Outer {
                base_elem,
                row_w,
                col_w,
                ..
            } => {
                if row_w.is_empty() || col_w.is_empty() {
                    return true;
                }
                let span = match row_w.len().checked_mul(col_w.len()) {
                    Some(s) => s,
                    None => return false,
                };
                base_elem
                    .checked_add(span)
                    .and_then(|e| e.checked_mul(4))
                    .map(|end| end <= poly_len)
                    .unwrap_or(false)
            }
        }
    }

    /// Visit every non-zero `(index, weight)` pair represented by this claim (used by provers).
    pub fn for_each_weight(&self, mut f: impl FnMut(usize, U)) {
        match &self.form {
            LinearClaimForm::Sparse(w) => {
                for &(idx, wt) in w {
                    if wt != U::zero() {
                        f(idx, wt);
                    }
                }
            }
            LinearClaimForm::OuterProduct { row_w, col_w, .. } => {
                let cols = col_w.len();
                for (i, &rw) in row_w.iter().enumerate() {
                    if rw == U::zero() {
                        continue;
                    }
                    let base = i * cols;
                    for (k, &cw) in col_w.iter().enumerate() {
                        if cw != U::zero() {
                            f(base + k, rw.mul(&cw));
                        }
                    }
                }
            }
            LinearClaimForm::Elem4Sparse { elems, basis } => {
                let mut nz_basis = [(0usize, U::zero()); 4];
                let mut nz_len = 0usize;
                for d in 0..4 {
                    if basis[d] != U::zero() {
                        nz_basis[nz_len] = (d, basis[d]);
                        nz_len += 1;
                    }
                }
                if nz_len == 0 {
                    return;
                }
                let nz_b = &nz_basis[..nz_len];
                for &(e, coeff) in elems {
                    if coeff == U::zero() {
                        continue;
                    }
                    let base = e * 4;
                    for &(d, b) in nz_b {
                        f(base + d, coeff.mul(&b));
                    }
                }
            }
            LinearClaimForm::Elem4Outer {
                base_elem,
                row_w,
                col_w,
                basis,
                ..
            } => {
                let mut nz_basis = [(0usize, U::zero()); 4];
                let mut nz_len = 0usize;
                for d in 0..4 {
                    if basis[d] != U::zero() {
                        nz_basis[nz_len] = (d, basis[d]);
                        nz_len += 1;
                    }
                }
                if nz_len == 0 {
                    return;
                }
                let nz_b = &nz_basis[..nz_len];
                let cols = col_w.len();
                for (s, &rw) in row_w.iter().enumerate() {
                    if rw == U::zero() {
                        continue;
                    }
                    let row_base = base_elem + s * cols;
                    for (t, &cw) in col_w.iter().enumerate() {
                        if cw == U::zero() {
                            continue;
                        }
                        let coeff = rw.mul(&cw);
                        let base = (row_base + t) * 4;
                        for &(d, b) in nz_b {
                            f(base + d, coeff.mul(&b));
                        }
                    }
                }
            }
        }
    }
}

/// Bind linear evaluation claims into the Fiat-Shamir transcript before sampling batching `alphas`.
pub(crate) fn absorb_linear_claims<U: BinaryFieldElement>(
    fs: &mut impl crate::transcript::Transcript,
    claims: &[LinearClaim<U>],
) {
    fs.absorb_bytes(
        b"ligerito-v1-linear-claims",
        &(claims.len() as u64).to_le_bytes(),
    );
    for c in claims {
        fs.absorb_bytes(
            b"ligerito-v1-linear-claim-len",
            &(c.logical_len() as u64).to_le_bytes(),
        );
        fs.absorb_elem(c.value);
    }
}

/// Round data from the evaluation sumcheck (degree-2 univariate).
/// g(X) = s0 + (s0+s1+s2)·X + s2·X²
/// where s0 = g(0), s1 = g(1), s2 = coefficient of X².
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct EvalSumcheckRound<U: BinaryFieldElement> {
    pub s0: U,
    pub s1: U,
    pub s2: U,
}

impl<U: BinaryFieldElement> EvalSumcheckRound<U> {
    /// Evaluate the degree-2 polynomial at point r.
    /// g(r) = s0 + (s0+s1+s2)·r + s2·r²
    pub fn evaluate(&self, r: U) -> U {
        let b = self.s0.add(&self.s1).add(&self.s2);
        self.s0.add(&b.mul(&r)).add(&self.s2.mul(&r.mul(&r)))
    }
}

/// Bind the evaluation claims into the transcript (always called, so a proof
/// without claims cannot be replayed as one with claims or vice versa).
pub(crate) fn absorb_claims<T: BinaryFieldElement>(
    fs: &mut impl crate::transcript::Transcript,
    claims: &[EvalClaim<T>],
) {
    fs.absorb_bytes(b"ligerito-v1-claims", &(claims.len() as u64).to_le_bytes());
    for c in claims {
        fs.absorb_bytes(b"ligerito-v1-claim-index", &(c.index as u64).to_le_bytes());
        fs.absorb_elem(c.value);
    }
}

/// Compute the batched eq table: Q[j] = Σ_k α_k · eq(z_k, j)
/// where j ranges over [0, N) and z_k is the binary representation of claim indices.
///
/// Over the boolean hypercube `{0,1}^n`, `eq(z_k, j) = 1` iff `j == z_k` and `0` otherwise,
/// so `Q` is simply the sparse sum of `α_k` at each `claim.index` in O(|claims|) field ops.
pub fn compute_batched_eq<T, U>(claims: &[EvalClaim<T>], alphas: &[U], n: usize) -> Vec<U>
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    let size = 1usize << n;
    let mut q = vec![U::zero(); size];
    for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
        q[claim.index] = q[claim.index].add(&alpha);
    }
    q
}

/// Run the evaluation sumcheck prover.
///
/// Proves Σ_{x∈{0,1}^n} P(x)·Q(x) = target
/// where Q = Σ_k α_k · eq(z_k, x) and target = Σ_k α_k · v_k.
///
/// Returns (round_data, challenges, folded_P) where:
/// - round_data: sumcheck round coefficients for the verifier
/// - challenges: r_1,...,r_n produced by Fiat-Shamir
/// - folded_P: the fully-folded scalar P(r_1,...,r_n)
pub fn eval_sumcheck_prove<T, U>(
    poly: &[T],
    claims: &[EvalClaim<T>],
    alphas: &[U],
    n: usize,
    fs: &mut impl crate::transcript::Transcript,
) -> (Vec<EvalSumcheckRound<U>>, Vec<U>, U)
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    let mut p: Vec<U> = Vec::with_capacity(poly.len());
    p.extend(poly.iter().map(|&x| U::from(x)));
    let mut q = compute_batched_eq::<T, U>(claims, alphas, n);

    let mut rounds = Vec::with_capacity(n);
    let mut challenges = Vec::with_capacity(n);

    for _round in 0..n {
        let half = p.len() / 2;

        // Compute round coefficients without per-element bounds checks
        let mut s0 = U::zero();
        let mut s1 = U::zero();
        let mut s2 = U::zero();

        for (pc, qc) in p.chunks_exact(2).zip(q.chunks_exact(2)) {
            let q0 = qc[0];
            let q1 = qc[1];
            if q0 == U::zero() && q1 == U::zero() {
                continue;
            }
            let p0 = pc[0];
            let p1 = pc[1];

            // s0 = Σ P_even · Q_even (x_i = 0)
            if q0 != U::zero() {
                s0 = s0.add(&p0.mul(&q0));
            }
            // s1 = Σ P_odd · Q_odd (x_i = 1)
            if q1 != U::zero() {
                s1 = s1.add(&p1.mul(&q1));
            }
            // s2 = Σ (P_odd + P_even)(Q_odd + Q_even) = coeff of X²
            if q0 != q1 && p0 != p1 {
                let dp = p1.add(&p0);
                let dq = q1.add(&q0);
                s2 = s2.add(&dp.mul(&dq));
            }
        }

        let round = EvalSumcheckRound { s0, s1, s2 };

        // Absorb round data into transcript
        fs.absorb_elem(s0);
        fs.absorb_elem(s1);
        fs.absorb_elem(s2);

        // Get challenge
        let r: U = fs.get_challenge();

        // Fold P and Q in-place (j <= 2*j for all j >= 0, so writes never alias unread pairs)
        for j in 0..half {
            let idx = 2 * j;
            let p0 = p[idx];
            let p1 = p[idx + 1];
            let q0 = q[idx];
            let q1 = q[idx + 1];
            // p_new[j] = p[2j] + r·(p[2j+1] + p[2j])
            p[j] = if p0 == p1 {
                p0
            } else {
                p0.add(&r.mul(&p1.add(&p0)))
            };
            q[j] = if q0 == q1 {
                q0
            } else {
                q0.add(&r.mul(&q1.add(&q0)))
            };
        }
        p.truncate(half);
        q.truncate(half);

        rounds.push(round);
        challenges.push(r);
    }

    debug_assert_eq!(p.len(), 1);
    (rounds, challenges, p[0])
}

/// Verify the evaluation sumcheck.
///
/// Checks that the round coefficients are consistent, then derives
/// P(r) from the final claim and the verifier-computable Q(r).
///
/// Returns (challenges, claimed_p_at_r) if verification passes.
pub fn eval_sumcheck_verify<T, U>(
    rounds: &[EvalSumcheckRound<U>],
    claims: &[EvalClaim<T>],
    alphas: &[U],
    target: U,
    n: usize,
    fs: &mut impl crate::transcript::Transcript,
) -> Option<(Vec<U>, U)>
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    if rounds.len() != n {
        return None;
    }

    let mut claimed_sum = target;
    let mut challenges = Vec::with_capacity(n);

    for round in rounds {
        // Check: s0 + s1 = claimed_sum
        if round.s0.add(&round.s1) != claimed_sum {
            return None;
        }

        // Absorb and get challenge (must match prover's transcript)
        fs.absorb_elem(round.s0);
        fs.absorb_elem(round.s1);
        fs.absorb_elem(round.s2);
        let r: U = fs.get_challenge();

        // Next claimed sum = g(r)
        claimed_sum = round.evaluate(r);
        challenges.push(r);
    }

    // After n rounds: claimed_sum = P(r) · Q(r)
    // Compute Q(r) = Σ_k α_k · eq(z_k, r)
    let q_at_r = compute_eq_at_r(claims, alphas, &challenges);

    if q_at_r == U::zero() {
        // Degenerate case: cannot derive P(r)
        return None;
    }

    // P(r) = claimed_sum / Q(r)
    // In binary fields, division = multiply by inverse
    let q_inv = q_at_r.inv();
    let p_at_r = claimed_sum.mul(&q_inv);

    Some((challenges, p_at_r))
}

/// Compute Q(r) = Σ_k α_k · eq(z_k, r) where r = (r_1,...,r_n).
///
/// eq(z, r) = Π_i (z_i·r_i + (1+z_i)(1+r_i))
fn compute_eq_at_r<T, U>(claims: &[EvalClaim<T>], alphas: &[U], challenges: &[U]) -> U
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    let n = challenges.len();
    let mut result = U::zero();

    for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
        let z = claim.index;
        let mut eq_val = U::one();

        for i in 0..n {
            let r_i = challenges[i];
            let z_bit = (z >> i) & 1;

            let factor = if z_bit == 1 {
                // eq_bit(1, r_i) = r_i
                r_i
            } else {
                // eq_bit(0, r_i) = 1 + r_i
                U::one().add(&r_i)
            };
            eq_val = eq_val.mul(&factor);
        }

        result = result.add(&alpha.mul(&eq_val));
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

    #[test]
    fn test_eq_table_single_claim() {
        // eq(z=0, x) should be 1 at x=0, 0 elsewhere (for n=1)
        let claims = vec![EvalClaim {
            index: 0,
            value: BinaryElem32::one(),
        }];
        let alphas = vec![BinaryElem128::one()];
        let q = compute_batched_eq::<BinaryElem32, BinaryElem128>(&claims, &alphas, 1);
        assert_eq!(q[0], BinaryElem128::one()); // eq(0, 0) = 1
        assert_eq!(q[1], BinaryElem128::zero()); // eq(0, 1) = 0
    }

    #[test]
    fn test_eq_table_identity() {
        // eq(z=3, x) for n=2: should be 1 at x=3, 0 elsewhere
        let claims = vec![EvalClaim {
            index: 3,
            value: BinaryElem32::one(),
        }];
        let alphas = vec![BinaryElem128::one()];
        let q = compute_batched_eq::<BinaryElem32, BinaryElem128>(&claims, &alphas, 2);
        assert_eq!(q[0], BinaryElem128::zero());
        assert_eq!(q[1], BinaryElem128::zero());
        assert_eq!(q[2], BinaryElem128::zero());
        assert_eq!(q[3], BinaryElem128::one());
    }

    #[test]
    fn test_eval_sumcheck_single_claim() {
        use crate::transcript::FiatShamir;

        // Polynomial P of size 4 (n=2): P = [10, 20, 30, 40]
        let poly = vec![
            BinaryElem32::from(10u32),
            BinaryElem32::from(20u32),
            BinaryElem32::from(30u32),
            BinaryElem32::from(40u32),
        ];

        // Claim: P(index=2) = 30
        let claims = vec![EvalClaim {
            index: 2,
            value: BinaryElem32::from(30u32),
        }];

        let alphas = vec![BinaryElem128::one()];
        let target = BinaryElem128::from(BinaryElem32::from(30u32));

        // Prover
        let mut prover_fs = FiatShamir::new_sha256(42);
        let (rounds, _challenges, _p_final) = eval_sumcheck_prove::<BinaryElem32, BinaryElem128>(
            &poly,
            &claims,
            &alphas,
            2,
            &mut prover_fs,
        );

        // Verifier
        let mut verifier_fs = FiatShamir::new_sha256(42);
        let result = eval_sumcheck_verify::<BinaryElem32, BinaryElem128>(
            &rounds,
            &claims,
            &alphas,
            target,
            2,
            &mut verifier_fs,
        );

        assert!(result.is_some(), "eval sumcheck should verify");
    }

    #[test]
    fn test_eval_sumcheck_wrong_claim_fails() {
        use crate::transcript::FiatShamir;

        let poly = vec![
            BinaryElem32::from(10u32),
            BinaryElem32::from(20u32),
            BinaryElem32::from(30u32),
            BinaryElem32::from(40u32),
        ];

        // Wrong claim: P(2) = 99 (actual is 30)
        let claims = vec![EvalClaim {
            index: 2,
            value: BinaryElem32::from(99u32),
        }];

        let alphas = vec![BinaryElem128::one()];
        // Target based on wrong claim
        let target = BinaryElem128::from(BinaryElem32::from(99u32));

        let mut prover_fs = FiatShamir::new_sha256(42);
        // Prover uses actual polynomial but claims wrong value
        // The sumcheck coefficients will be computed from the actual polynomial
        // but target won't match
        let (rounds, _, _) = eval_sumcheck_prove::<BinaryElem32, BinaryElem128>(
            &poly,
            &claims,
            &alphas,
            2,
            &mut prover_fs,
        );

        let mut verifier_fs = FiatShamir::new_sha256(42);
        let result = eval_sumcheck_verify::<BinaryElem32, BinaryElem128>(
            &rounds,
            &claims,
            &alphas,
            target,
            2,
            &mut verifier_fs,
        );

        // The sumcheck should fail because the claimed target doesn't match
        // the actual sum Σ P(x)·Q(x) = P(2) = 30 ≠ 99
        // First round check: s0 + s1 should equal target = 99, but actual sum = 30
        assert!(result.is_none(), "wrong claim should fail verification");
    }
}
