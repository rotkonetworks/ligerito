#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use binary_fields::BinaryFieldElement;

/// Partially evaluate a multilinear polynomial directly into `out`,
/// fusing the first fold to avoid cloning the full source polynomial.
#[inline]
fn partial_eval_multilinear_into<F: BinaryFieldElement>(
    poly: &[F],
    evals: &[F],
    out: &mut Vec<F>,
) {
    if evals.is_empty() {
        out.clear();
        out.extend_from_slice(poly);
        return;
    }

    let zero = F::zero();
    let e0 = evals[0];
    let mut n = poly.len() / 2;
    out.clear();
    if out.capacity() < n {
        out.reserve(n);
    }
    if e0 == zero {
        for i in 0..n {
            out.push(poly[2 * i]);
        }
    } else {
        for i in 0..n {
            let p0 = poly[2 * i];
            let p1 = poly[2 * i + 1];
            out.push(if p0 == p1 {
                p0
            } else {
                p0.add(&e0.mul(&p1.add(&p0)))
            });
        }
    }

    for &e in &evals[1..] {
        n /= 2;
        if e == zero {
            for i in 0..n {
                out[i] = out[2 * i];
            }
        } else {
            for i in 0..n {
                let p0 = out[2 * i];
                let p1 = out[2 * i + 1];
                out[i] = if p0 == p1 {
                    p0
                } else {
                    p0.add(&e.mul(&p1.add(&p0)))
                };
            }
        }
    }

    out.truncate(n);
}

/// Error type for sumcheck verifier operations
#[derive(Debug, Clone, PartialEq)]
pub enum SumcheckError {
    /// Transcript exhausted before verification complete
    TranscriptExhausted,
    /// Sumcheck coefficient sum doesn't match expected value
    SumMismatch,
    /// Claim verification failed during introduce_new
    ClaimMismatch,
    /// Missing running polynomial during glue operation
    NoRunningPoly,
    /// Missing polynomial to glue
    NoPolyToGlue,
    /// Basis polynomial didn't fully evaluate
    IncompleteEvaluation,
    /// Basis polynomial length mismatch during partial evaluation
    LengthMismatch,
}

/// linear polynomial structure for binary field sumcheck
/// represents f(x) = c + b*x
#[derive(Debug, Clone)]
pub struct LinearPoly<F: BinaryFieldElement> {
    b: F, // coefficient of x
    c: F, // constant term
}

impl<F: BinaryFieldElement> LinearPoly<F> {
    #[inline]
    pub fn new(b: F, c: F) -> Self {
        Self { b, c }
    }

    /// evaluate linear polynomial at point r: c + b*r
    #[inline]
    pub fn eval(&self, r: F) -> F {
        self.c.add(&self.b.mul(&r))
    }
}

/// quadratic polynomial structure (kept for completeness but not used in binary sumcheck)
#[derive(Debug, Clone)]
pub struct QuadraticPoly<F: BinaryFieldElement> {
    a: F,
    b: F,
    c: F,
}

impl<F: BinaryFieldElement> QuadraticPoly<F> {
    pub fn new(a: F, b: F, c: F) -> Self {
        Self { a, b, c }
    }

    /// evaluate quadratic at point r: a*r^2 + b*r + c
    pub fn eval_quadratic(&self, r: F) -> F {
        self.a.mul(&r).mul(&r).add(&self.b.mul(&r)).add(&self.c)
    }
}

/// create linear polynomial from two evaluations
/// for binary field sumcheck: g(x) = s0 + (s0 + s2)*x
/// where s0 = g(0) and s2 = g(1)
#[inline]
pub fn linear_from_evals<F: BinaryFieldElement>(s0: F, s2: F) -> LinearPoly<F> {
    // g(x) = s0 + (s0 + s2)*x
    // this gives g(0) = s0 and g(1) = s0 + (s0+s2) = s2 (in binary field)
    LinearPoly::new(s0.add(&s2), s0)
}

/// create quadratic polynomial from three evaluations
/// given: f(0) = at0, f(1) = at1, f(x) = atx (default x=3)
/// compute unique degree-2 polynomial through these points
pub fn quadratic_from_evals<F: BinaryFieldElement>(at0: F, at1: F, atx: F) -> QuadraticPoly<F> {
    // default x = 3
    let x = F::from_bits(3);

    // standard lagrange interpolation for quadratic
    // numerator = atx + at0 + x*(at1 + at0)
    let numerator = atx.add(&at0).add(&x.mul(&at1.add(&at0)));

    // denominator = x^2 + x
    let denominator = x.mul(&x).add(&x);

    // a = numerator / denominator
    let a = numerator.mul(&denominator.inv());

    // b = at1 + at0 + a
    let b = at1.add(&at0).add(&a);

    QuadraticPoly { a, b, c: at0 }
}

/// fold two linear polynomials with separation challenge
/// result = p1 + alpha * p2
#[inline]
pub fn fold_linear<F: BinaryFieldElement>(
    p1: LinearPoly<F>,
    p2: LinearPoly<F>,
    alpha: F,
) -> LinearPoly<F> {
    LinearPoly::new(p1.b.add(&alpha.mul(&p2.b)), p1.c.add(&alpha.mul(&p2.c)))
}

/// fold two quadratic polynomials with separation challenge
/// result = p1 + alpha * p2
pub fn fold_quadratic<F: BinaryFieldElement>(
    p1: QuadraticPoly<F>,
    p2: QuadraticPoly<F>,
    alpha: F,
) -> QuadraticPoly<F> {
    QuadraticPoly::new(
        p1.a.add(&alpha.mul(&p2.a)),
        p1.b.add(&alpha.mul(&p2.b)),
        p1.c.add(&alpha.mul(&p2.c)),
    )
}

/// stateful sumcheck verifier instance
/// maintains basis polynomials, challenges, and running state throughout verification
pub struct SumcheckVerifierInstance<F: BinaryFieldElement> {
    /// basis polynomials being tracked
    basis_polys: Vec<Vec<F>>,
    /// separation challenges for gluing
    separation_challenges: Vec<F>,
    /// current sum claim (public so verifier can absorb it)
    pub sum: F,
    /// full sumcheck transcript
    transcript: Vec<(F, F, F)>,
    /// random challenges received so far
    ris: Vec<F>,
    /// current position in transcript
    tr_reader: usize,
    /// current running polynomial (linear for binary field sumcheck)
    running_poly: Option<LinearPoly<F>>,
    /// polynomial to be glued next
    to_glue: Option<LinearPoly<F>>,
}

impl<F: BinaryFieldElement> SumcheckVerifierInstance<F> {
    /// create new verifier instance with first basis polynomial and initial sum
    /// the first fold() call will read the first transcript entry
    pub fn new(b1: Vec<F>, h1: F, transcript: Vec<(F, F, F)>) -> Self {
        let ris_cap = transcript.len();
        Self {
            basis_polys: vec![b1],
            separation_challenges: vec![F::one()],
            sum: h1,
            transcript,
            ris: Vec::with_capacity(ris_cap),
            tr_reader: 0,
            running_poly: None,
            to_glue: None,
        }
    }

    /// read next transcript entry
    #[inline]
    fn read_tr(&mut self) -> Result<(F, F, F), SumcheckError> {
        if self.tr_reader >= self.transcript.len() {
            return Err(SumcheckError::TranscriptExhausted);
        }
        let (g0, g1, g2) = self.transcript[self.tr_reader];
        self.tr_reader += 1;
        Ok((g0, g1, g2))
    }

    /// fold the sumcheck with random challenge r
    #[inline]
    pub fn fold(&mut self, r: F) -> Result<(F, F, F), SumcheckError> {
        // read transcript entry for this round
        let (s0, s_total, s2) = self.read_tr()?;

        // verify the coefficients match current sum claim
        if s_total != self.sum {
            return Err(SumcheckError::SumMismatch);
        }

        // construct linear polynomial from the coefficients
        let poly = linear_from_evals(s0, s2);

        // evaluate at the challenge point to get new sum
        self.sum = poly.eval(r);

        // update running polynomial for next round
        self.running_poly = Some(poly);

        // store the challenge
        self.ris.push(r);

        Ok((s0, s_total, s2))
    }

    /// introduce new basis polynomial to be glued
    pub fn introduce_new(&mut self, bi: Vec<F>, h: F) -> Result<(F, F, F), SumcheckError> {
        let (s0, s_total, s2) = self.read_tr()?;

        // verify the new polynomial's claim
        if s_total != h {
            return Err(SumcheckError::ClaimMismatch);
        }

        self.basis_polys.push(bi);

        // construct linear polynomial from evaluations
        self.to_glue = Some(linear_from_evals(s0, s2));

        Ok((s0, s_total, s2))
    }

    /// glue the pending polynomial with separation challenge alpha
    #[inline]
    pub fn glue(&mut self, alpha: F) -> Result<(), SumcheckError> {
        if self.running_poly.is_none() {
            return Err(SumcheckError::NoRunningPoly);
        }
        if self.to_glue.is_none() {
            return Err(SumcheckError::NoPolyToGlue);
        }

        self.separation_challenges.push(alpha);

        let running = self.running_poly.take().unwrap();
        let to_glue = self.to_glue.take().unwrap();

        self.running_poly = Some(fold_linear(running, to_glue, alpha));
        Ok(())
    }

    /// evaluate basis polynomials at the current point (after all folds)
    /// this is used for the final check
    fn evaluate_basis_polys(&mut self, r: F) -> Result<F, SumcheckError> {
        self.ris.push(r);

        let max_len = self
            .basis_polys
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        let mut scratch = Vec::with_capacity(max_len / 2);

        // evaluate first basis polynomial at all ris
        partial_eval_multilinear_into(&self.basis_polys[0], &self.ris, &mut scratch);

        if scratch.len() != 1 {
            return Err(SumcheckError::IncompleteEvaluation);
        }
        let mut b_eval = scratch[0];

        // evaluate other basis polynomials reusing `scratch`
        let zero = F::zero();
        let num_rs = self.ris.len();
        for i in 1..self.basis_polys.len() {
            let alpha = self.separation_challenges[i];
            if alpha == zero {
                continue;
            }
            let bi = &self.basis_polys[i];
            let n = bi.len().ilog2() as usize;

            // take the last n evaluation points for this basis polynomial
            let eval_pts = if num_rs >= n {
                &self.ris[num_rs - n..]
            } else {
                &self.ris[..]
            };

            let bi_eval = if eval_pts.is_empty() && bi.len() == 1 {
                bi[0]
            } else {
                partial_eval_multilinear_into(bi, eval_pts, &mut scratch);
                if scratch.len() != 1 {
                    return Err(SumcheckError::IncompleteEvaluation);
                }
                scratch[0]
            };

            // add scaled contribution
            b_eval = b_eval.add(&alpha.mul(&bi_eval));
        }

        Ok(b_eval)
    }

    /// final verification check: f(r) * basis(r) == sum
    pub fn verify(&mut self, r: F, f_eval: F) -> Result<bool, SumcheckError> {
        let Some(running_poly) = self.running_poly.as_ref() else {
            return Ok(false);
        };

        self.sum = running_poly.eval(r);

        let basis_evals = self.evaluate_basis_polys(r)?;

        Ok(f_eval.mul(&basis_evals) == self.sum)
    }

    /// evaluate basis polynomials partially (keeping k variables unevaluated)
    /// returns a vector of length 2^k
    fn evaluate_basis_polys_partially(&mut self, r: F, k: usize) -> Result<Vec<F>, SumcheckError> {
        self.ris.push(r);

        // evaluate first basis polynomial directly into `acc` without cloning b0
        let b0_cap = if self.ris.is_empty() {
            self.basis_polys[0].len()
        } else {
            self.basis_polys[0].len() / 2
        };
        let mut acc = Vec::with_capacity(b0_cap);
        partial_eval_multilinear_into(&self.basis_polys[0], &self.ris, &mut acc);

        let zero = F::zero();
        let num_rs = self.ris.len();
        let max_other_len = self.basis_polys[1..]
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        let mut bi_scratch = Vec::with_capacity(max_other_len / 2);

        // evaluate and accumulate other basis polynomials reusing `bi_scratch`
        for i in 1..self.basis_polys.len() {
            let bi = &self.basis_polys[i];
            let n = bi.len().ilog2() as usize;

            // take the last (n - k) evaluation points for this basis polynomial
            // this leaves k variables unevaluated
            let eval_len = n.saturating_sub(k).min(num_rs);
            let alpha = self.separation_challenges[i];

            if alpha == zero {
                if acc.len() != (bi.len() >> eval_len) {
                    return Err(SumcheckError::LengthMismatch);
                }
                continue;
            }

            if eval_len == 0 {
                if acc.len() != bi.len() {
                    return Err(SumcheckError::LengthMismatch);
                }
                for (a, &b) in acc.iter_mut().zip(bi.iter()) {
                    *a = a.add(&alpha.mul(&b));
                }
            } else {
                let eval_pts = &self.ris[num_rs - eval_len..];
                partial_eval_multilinear_into(bi, eval_pts, &mut bi_scratch);
                if acc.len() != bi_scratch.len() {
                    return Err(SumcheckError::LengthMismatch);
                }
                for (a, &b) in acc.iter_mut().zip(bi_scratch.iter()) {
                    *a = a.add(&alpha.mul(&b));
                }
            }
        }

        Ok(acc)
    }

    /// Final partial verification check: `sum(f_partial_eval\[i\] * basis_evals\[i\]) == sum`
    /// note: in current protocol, verify_ligero provides sufficient verification
    /// this function is kept for completeness but may not be necessary
    pub fn verify_partial(&mut self, r: F, f_partial_eval: &[F]) -> Result<bool, SumcheckError> {
        let k = f_partial_eval.len().ilog2() as usize;

        let Some(running_poly) = self.running_poly.as_ref() else {
            return Ok(false);
        };

        // evaluate running polynomial at r
        self.sum = running_poly.eval(r);

        // evaluate basis polynomials partially
        let basis_evals = self.evaluate_basis_polys_partially(r, k)?;

        // check lengths match
        if f_partial_eval.len() != basis_evals.len() {
            return Ok(false);
        }

        // compute dot product: sum(f[i] * basis[i])
        let dot_product = f_partial_eval
            .iter()
            .zip(basis_evals.iter())
            .fold(F::zero(), |acc, (&f_i, &b_i)| acc.add(&f_i.mul(&b_i)));

        Ok(dot_product == self.sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ligerito_binary_fields::BinaryElem128;

    #[test]
    fn test_quadratic_eval() {
        // test f(x) = x^2 + 2x + 3 in binary field
        let poly = QuadraticPoly::new(
            BinaryElem128::one(),
            BinaryElem128::from(2),
            BinaryElem128::from(3),
        );

        let val_at_0 = poly.eval_quadratic(BinaryElem128::zero());
        assert_eq!(val_at_0, BinaryElem128::from(3));
    }

    #[test]
    fn test_quadratic_from_evals() {
        // create quadratic from three points
        let at0 = BinaryElem128::from(1);
        let at1 = BinaryElem128::from(2);
        let at3 = BinaryElem128::from(4);

        let poly = quadratic_from_evals(at0, at1, at3);

        // verify it passes through the points
        assert_eq!(poly.eval_quadratic(BinaryElem128::zero()), at0);
        assert_eq!(poly.eval_quadratic(BinaryElem128::one()), at1);
        assert_eq!(poly.eval_quadratic(BinaryElem128::from(3)), at3);
    }

    #[test]
    fn test_fold_quadratic() {
        let p1 = QuadraticPoly::new(
            BinaryElem128::one(),
            BinaryElem128::from(2),
            BinaryElem128::from(3),
        );
        let p2 = QuadraticPoly::new(
            BinaryElem128::from(4),
            BinaryElem128::from(5),
            BinaryElem128::from(6),
        );
        let alpha = BinaryElem128::from(7);

        let folded = fold_quadratic(p1.clone(), p2.clone(), alpha);

        // check that folded(x) = p1(x) + alpha * p2(x)
        let x = BinaryElem128::from(11);
        let expected = p1.eval_quadratic(x).add(&alpha.mul(&p2.eval_quadratic(x)));
        let actual = folded.eval_quadratic(x);
        assert_eq!(actual, expected);
    }
}
