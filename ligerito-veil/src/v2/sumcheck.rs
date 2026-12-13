//! Bare-metal multilinear Zerocheck (degree 3) and Lincheck (degree 2) over GF(2^128).
//!
//! Designed for VEIL `ZkIntermediateCompilation` (ePrint 2026/683, Lemma 4.3):
//! - Prover generates exact round polynomials `g_k = (g_{k,0}, g_{k,2}, g_{k,3})` (Zerocheck)
//!   and `h_k = (h_{k,0}, h_{k,2})` (Lincheck), immediately masks each round with its
//!   pre-committed hiding vector `h_mask`, and absorbs ONLY the masked messages into Fiat-Shamir.
//! - Verifier never sees the unmasked round polynomials; instead, `unroll_deg3_linear_weights`
//!   and `unroll_deg2_linear_weights` express `claim_14` as an exact affine functional of the
//!   masked/unmasked round coefficients for the tiny `ZkR1CSEval` check circuit.

use super::field::F128;

/// Build the full `eq(point, x)` table of length `2^point.len()` with bit `0` = `point[0]`
/// (LSB-first indexing: `eq[idx] = ∏_{k=0}^{n-1} eq(point[k], (idx >> k) & 1)`).
///
/// Writes into caller-provided `out` (zero heap allocations).
pub fn build_eq_table(point: &[F128], out: &mut [F128]) {
    let n = point.len();
    debug_assert_eq!(out.len(), 1usize << n);
    out[0] = F128::ONE;
    for k in 0..n {
        let step = 1usize << k;
        let rk = point[k];
        let one_plus_rk = F128::ONE + rk;
        // Iterate backwards so we update in place without overwriting unread entries.
        for i in (0..step).rev() {
            let v = out[i];
            out[i + step] = v * rk;
            out[i] = v * one_plus_rk;
        }
    }
}

/// Evaluate `eq(a, b) = ∏_k ((1 + a_k)(1 + b_k) + a_k b_k) = ∏_k (1 + a_k + b_k)` in GF(2^128).
#[inline]
pub fn eval_eq(a: &[F128], b: &[F128]) -> F128 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = F128::ONE;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        // In char 2: (1 + a)(1 + b) + a*b = 1 + a + b + a*b + a*b = 1 + a + b.
        acc *= F128::ONE + ai + bi;
    }
    acc
}

/// Fold an array `buf[..2*half]` in place along its LSB variable by challenge `r`:
/// `buf[i] <- buf[2i] + r * (buf[2i] + buf[2i + 1])`.
#[inline]
pub fn fold_lsb_in_place(buf: &mut [F128], half: usize, r: F128) {
    debug_assert!(buf.len() >= 2 * half);
    for i in 0..half {
        let lo = buf[2 * i];
        let hi = buf[2 * i + 1];
        buf[i] = lo + (lo + hi) * r;
    }
}

/// Compute one Zerocheck degree-3 round polynomial `(g0, g2, g3)` on active slices of length
/// `2 * half` for the polynomial:
/// `E(X) · (A(X) B(X) + C(X) + γ · Z(X) (Z(X) + 1))`.
///
/// Because `g(0) + g(1) = g1 + g2 + g3 = claim`, `g1` is omitted and reconstructed linearly.
#[inline]
pub fn zerocheck_round_poly(
    eq: &[F128],
    a: &[F128],
    b: &[F128],
    c: &[F128],
    z: &[F128],
    half: usize,
    gamma: F128,
) -> [F128; 3] {
    let mut g0 = F128::ZERO;
    let mut g2 = F128::ZERO;
    let mut g3 = F128::ZERO;

    for i in 0..half {
        let i0 = 2 * i;
        let i1 = i0 + 1;

        let e0 = eq[i0];
        let de = e0 + eq[i1];

        let a0 = a[i0];
        let da = a0 + a[i1];

        let b0 = b[i0];
        let db = b0 + b[i1];

        let c0 = c[i0];
        let dc = c0 + c[i1];

        let z0 = z[i0];
        let dz = z0 + z[i1];

        // In GF(2^128): Z(X)(Z(X) + 1) = (z0^2 + z0) + dz·X + dz^2·X^2.
        let z0_sq = z0 * z0;
        let dz_sq = dz * dz;

        let q0 = a0 * b0 + c0 + gamma * (z0_sq + z0);
        let q1 = a0 * db + da * b0 + dc + gamma * dz;
        let q2 = da * db + gamma * dz_sq;

        g0 += e0 * q0;
        g2 += e0 * q2 + de * q1;
        g3 += de * q2;
    }

    [g0, g2, g3]
}

/// Compute one Lincheck degree-2 round polynomial `(h0, h2)` on active slices of length
/// `2 * half` for `Q(X) · Z(X)`.
#[inline]
pub fn lincheck_round_poly(q: &[F128], z: &[F128], half: usize) -> [F128; 2] {
    let mut h0 = F128::ZERO;
    let mut h2 = F128::ZERO;

    for i in 0..half {
        let i0 = 2 * i;
        let i1 = i0 + 1;
        let q0 = q[i0];
        let dq = q0 + q[i1];
        let z0 = z[i0];
        let dz = z0 + z[i1];
        h0 += q0 * z0;
        h2 += dq * dz;
    }

    [h0, h2]
}

/// Unroll the terminal Zerocheck claim `claim_n` (with `claim_0 = 0`) as an exact linear
/// combination of the `3 * n` round coefficients `[g_{0,0}, g_{0,2}, g_{0,3}, ...]`:
///
/// `claim_n = Σ_{k=0}^{n-1} (w[3k]·g_{k,0} + w[3k+1]·g_{k,2} + w[3k+2]·g_{k,3})`.
pub fn unroll_deg3_weights(challenges: &[F128], weights_out: &mut [F128]) {
    let n = challenges.len();
    debug_assert_eq!(weights_out.len(), 3 * n);

    let mut suffix = F128::ONE;
    for k in (0..n).rev() {
        let r = challenges[k];
        let r2 = r * r;
        let r3 = r2 * r;
        weights_out[3 * k] = suffix;
        weights_out[3 * k + 1] = suffix * (r + r2);
        weights_out[3 * k + 2] = suffix * (r + r3);
        suffix *= r;
    }
}

/// Unroll the terminal Lincheck claim `claim_n` (starting from `claim_0`) as:
///
/// `claim_n = total_prod · claim_0 + Σ_{k=0}^{n-1} (w[2k]·h_{k,0} + w[2k+1]·h_{k,2})`.
///
/// Returns `total_prod = ∏_{k=0}^{n-1} challenges[k]`.
pub fn unroll_deg2_weights(challenges: &[F128], weights_out: &mut [F128]) -> F128 {
    let n = challenges.len();
    debug_assert_eq!(weights_out.len(), 2 * n);

    let mut suffix = F128::ONE;
    for k in (0..n).rev() {
        let r = challenges[k];
        let r2 = r * r;
        weights_out[2 * k] = suffix;
        weights_out[2 * k + 1] = suffix * (r + r2);
        suffix *= r;
    }
    suffix
}
