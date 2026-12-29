//! BitZ-SNARK for SIMD-batched integer R1CS constraints over `Z` with free `B`-bit range bounds.
//!
//! Proves across `M` parallel lanes (`M` power of two >= 32, e.g. `M` rollup transitions):
//!   `(A · f_{*, c}) ∘ (B · f_{*, c}) = C · f_{*, c}   in Z   for all c in 0..M`
//! where every witness entry `f[r, c] in [0, 2^B - 1]`.
//!
//! Protocol:
//! 1. Project integer constraints onto a Fiat-Shamir random prime `q` (fingerprinting).
//! 2. Run a degree-3 zerocheck sumcheck over `F_q` binding lane variable `r_c` (`log2(M)` rounds)
//!    and constraint variable `r_row` (`log2(num_constraints)` rounds).
//! 3. Batch the three final evaluations `(a_val, b_val, c_val)` with `eta in F_q` into one
//!    tensor-decomposed linear claim `v1 ⊗ v2` where `v1 = (A^T + eta B^T + eta^2 C^T) eq(r_row)`
//!    and `v2 = eq(r_c)`.
//! 4. Open that single claim via [`BitzPcs`] over **Ligerito** (`AdmissionPolicy::Release128`).

use ligerito::AdmissionPolicy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pcs::{BitzError, BitzPcs, BitzTensorIpProof};
use crate::prime::{i128_to_mod, mod_add, mod_inv, mod_mul, mod_sub, sample_prime_below};

/// Sparse row constraint over the `rows_f` witness variables of one SIMD lane:
/// `(sum a_i * f[i]) * (sum b_j * f[j]) = sum c_k * f[k]`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct R1csRow {
    pub a: Vec<(usize, i128)>,
    pub b: Vec<(usize, i128)>,
    pub c: Vec<(usize, i128)>,
}

/// SIMD-batched integer R1CS instance (padded to power-of-two constraint count).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntegerR1cs {
    pub rows_f: usize,
    pub num_lanes: usize,
    pub bits_per_elem: usize,
    pub rows: Vec<R1csRow>,
}

/// Complete BitZ-SNARK proof for an [`IntegerR1cs`] instance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntegerR1csProof {
    pub q: u64,
    /// Degree-3 zerocheck round polynomials evaluated at `[0, 1, 2, 3]` over `F_q`.
    pub rounds: Vec<[u64; 4]>,
    pub a_val: u64,
    pub b_val: u64,
    pub c_val: u64,
    pub pcs_proof: BitzTensorIpProof,
}

impl IntegerR1csProof {
    pub fn byte_size(&self) -> usize {
        32 + self.rounds.len() * 32 + 24 + self.pcs_proof.byte_size()
    }
}

struct PrimeFs {
    state: [u8; 32],
}

impl PrimeFs {
    fn new(context: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(b"ligerito-bitz-snark-fs-v1");
        h.update(context);
        Self {
            state: h.finalize().into(),
        }
    }

    fn absorb(&mut self, label: &[u8], data: &[u8]) {
        let mut h = Sha256::new();
        h.update(self.state);
        h.update(label);
        h.update(data);
        self.state = h.finalize().into();
    }

    fn challenge_u64(&mut self, q: u64) -> u64 {
        let mut h = Sha256::new();
        h.update(b"chal");
        h.update(self.state);
        let d: [u8; 32] = h.finalize().into();
        self.state = d;
        u64::from_le_bytes(d[0..8].try_into().unwrap()) % q
    }
}

fn eq_table_q(r: &[u64], q: u64) -> Vec<u64> {
    let mut t = vec![1u64];
    for &rj in r {
        let one_m = mod_sub(1, rj, q);
        let half = t.len();
        let mut next = vec![0u64; half * 2];
        for (i, &v) in t.iter().enumerate() {
            next[i] = mod_mul(v, one_m, q);
            next[half + i] = mod_mul(v, rj, q);
        }
        t = next;
    }
    t
}

fn eq_eval_q(x: &[u64], y: &[u64], q: u64) -> u64 {
    let mut acc = 1u64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let t1 = mod_mul(xi, yi, q);
        let t2 = mod_mul(mod_sub(1, xi, q), mod_sub(1, yi, q), q);
        acc = mod_mul(acc, mod_add(t1, t2, q), q);
    }
    acc
}

fn interp_deg3_q(evals: &[u64; 4], r: u64, q: u64) -> u64 {
    let pts = [0u64, 1, 2, 3];
    let mut out = 0u64;
    for i in 0..4 {
        let mut num = 1u64;
        let mut den = 1u64;
        for j in 0..4 {
            if i != j {
                num = mod_mul(num, mod_sub(r, pts[j], q), q);
                den = mod_mul(den, mod_sub(pts[i], pts[j], q), q);
            }
        }
        let inv = mod_inv(den, q).expect("distinct interpolation points");
        out = mod_add(out, mod_mul(evals[i], mod_mul(num, inv, q), q), q);
    }
    out
}

fn fold_q(arr: &[u64], r: u64, q: u64) -> Vec<u64> {
    let half = arr.len() / 2;
    let one_m = mod_sub(1, r, q);
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        out.push(mod_add(
            mod_mul(arr[2 * i], one_m, q),
            mod_mul(arr[2 * i + 1], r, q),
            q,
        ));
    }
    out
}

fn eval_lc(lc: &[(usize, i128)], lane_f: impl Fn(usize) -> u64, q: u64) -> u64 {
    let mut acc = 0u64;
    for &(var, coeff) in lc {
        let c = i128_to_mod(coeff, q);
        acc = mod_add(acc, mod_mul(c, lane_f(var), q), q);
    }
    acc
}

impl IntegerR1cs {
    pub fn padded_constraints(&self) -> usize {
        self.rows.len().max(1).next_power_of_two()
    }

    /// Prove satisfaction of all `(A*f) ∘ (B*f) = C*f` constraints across all lanes over `Z`
    /// with free `bits_per_elem` witness bounds, closing over Ligerito (`policy`).
    pub fn prove(
        &self,
        f: &[u64],
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<IntegerR1csProof, BitzError> {
        let l2 = self.num_lanes;
        if f.len() != self.rows_f * l2 {
            return Err(BitzError::InvalidParams("f.len() != rows_f * num_lanes".into()));
        }
        if l2 < 32 || !l2.is_power_of_two() {
            return Err(BitzError::InvalidParams("num_lanes must be power of two >= 32".into()));
        }

        let m_c = self.padded_constraints();
        let log_c = m_c.trailing_zeros() as usize;
        let log_l = l2.trailing_zeros() as usize;
        let l1 = (self.rows_f * self.bits_per_elem).next_power_of_two();

        let mut fs = PrimeFs::new(context);
        fs.absorb(
            b"shape",
            &[
                self.rows_f as u8,
                (self.rows_f >> 8) as u8,
                log_l as u8,
                log_c as u8,
                self.bits_per_elem as u8,
            ],
        );
        // Sample fingerprinting prime q < min(2^62, (2^128 - 1) / l1).
        let max_q = (u128::MAX / (l1 as u128)).min(1u128 << 62) as u64;
        let q = sample_prime_below(&fs.state, max_q);
        fs.absorb(b"prime-q", &q.to_le_bytes());

        // Evaluate Az, Bz, Cz tables of size m_c * l2 (index: r * l2 + c, so lane `c` is LSB).
        let mut az = vec![0u64; m_c * l2];
        let mut bz = vec![0u64; m_c * l2];
        let mut cz = vec![0u64; m_c * l2];
        for (r, row) in self.rows.iter().enumerate() {
            for c in 0..l2 {
                let a = eval_lc(&row.a, |v| f[v * l2 + c] % q, q);
                let b = eval_lc(&row.b, |v| f[v * l2 + c] % q, q);
                let cv = eval_lc(&row.c, |v| f[v * l2 + c] % q, q);
                if mod_mul(a, b, q) != cv {
                    return Err(BitzError::InvalidParams(format!(
                        "constraint {r} unsatisfied in lane {c}"
                    )));
                }
                az[r * l2 + c] = a;
                bz[r * l2 + c] = b;
                cz[r * l2 + c] = cv;
            }
        }

        let n_vars = log_l + log_c;
        let tau: Vec<u64> = (0..n_vars).map(|_| fs.challenge_u64(q)).collect();
        let mut eq = eq_table_q(&tau, q);
        let mut claim = 0u64;
        let mut rounds = Vec::with_capacity(n_vars);
        let mut r_pts = Vec::with_capacity(n_vars);

        for _ in 0..n_vars {
            let half = eq.len() / 2;
            let mut evals = [0u64; 4];
            for i in 0..half {
                let a0 = az[2 * i];
                let a1 = az[2 * i + 1];
                let b0 = bz[2 * i];
                let b1 = bz[2 * i + 1];
                let c0 = cz[2 * i];
                let c1 = cz[2 * i + 1];
                let e0 = eq[2 * i];
                let e1 = eq[2 * i + 1];

                let da = mod_sub(a1, a0, q);
                let db = mod_sub(b1, b0, q);
                let dc = mod_sub(c1, c0, q);
                let de = mod_sub(e1, e0, q);

                let (mut a, mut b, mut c, mut e) = (a0, b0, c0, e0);
                for x in 0..4 {
                    let term = mod_mul(e, mod_sub(mod_mul(a, b, q), c, q), q);
                    evals[x] = mod_add(evals[x], term, q);
                    a = mod_add(a, da, q);
                    b = mod_add(b, db, q);
                    c = mod_add(c, dc, q);
                    e = mod_add(e, de, q);
                }
            }
            debug_assert_eq!(mod_add(evals[0], evals[1], q), claim);
            for &ev in &evals {
                fs.absorb(b"sc-round", &ev.to_le_bytes());
            }
            let rj = fs.challenge_u64(q);
            claim = interp_deg3_q(&evals, rj, q);
            rounds.push(evals);
            r_pts.push(rj);

            az = fold_q(&az, rj, q);
            bz = fold_q(&bz, rj, q);
            cz = fold_q(&cz, rj, q);
            eq = fold_q(&eq, rj, q);
        }

        let a_val = az[0];
        let b_val = bz[0];
        let c_val = cz[0];
        fs.absorb(b"a-val", &a_val.to_le_bytes());
        fs.absorb(b"b-val", &b_val.to_le_bytes());
        fs.absorb(b"c-val", &c_val.to_le_bytes());
        let eta = fs.challenge_u64(q);
        let eta2 = mod_mul(eta, eta, q);

        // Compute tensor-factorized linear claim v1 ⊗ v2 matching (A^T + eta B^T + eta^2 C^T) eq(r_row) ⊗ eq(r_lane).
        let r_lane = &r_pts[0..log_l];
        let r_row = &r_pts[log_l..];
        let eq_row = eq_table_q(r_row, q);
        let eq_lane = eq_table_q(r_lane, q);

        let mut v1 = vec![0u64; self.rows_f];
        for (r, row) in self.rows.iter().enumerate() {
            let er = eq_row[r];
            for &(var, coeff) in &row.a {
                let c = i128_to_mod(coeff, q);
                v1[var] = mod_add(v1[var], mod_mul(c, er, q), q);
            }
            for &(var, coeff) in &row.b {
                let c = mod_mul(i128_to_mod(coeff, q), eta, q);
                v1[var] = mod_add(v1[var], mod_mul(c, er, q), q);
            }
            for &(var, coeff) in &row.c {
                let c = mod_mul(i128_to_mod(coeff, q), eta2, q);
                v1[var] = mod_add(v1[var], mod_mul(c, er, q), q);
            }
        }
        let mu = mod_add(
            a_val,
            mod_add(mod_mul(eta, b_val, q), mod_mul(eta2, c_val, q), q),
            q,
        );

        let pcs_proof = BitzPcs::prove_tensor_ip(
            f,
            self.rows_f,
            l2,
            self.bits_per_elem,
            &v1,
            &eq_lane,
            q,
            mu,
            &fs.state,
            policy,
            grind_bits,
        )?;

        Ok(IntegerR1csProof {
            q,
            rounds,
            a_val,
            b_val,
            c_val,
            pcs_proof,
        })
    }

    /// Verify an [`IntegerR1csProof`] under `policy`.
    pub fn verify(
        &self,
        proof: &IntegerR1csProof,
        context: &[u8],
        policy: AdmissionPolicy,
    ) -> Result<bool, BitzError> {
        let l2 = self.num_lanes;
        if l2 < 32 || !l2.is_power_of_two() {
            return Ok(false);
        }
        let m_c = self.padded_constraints();
        let log_c = m_c.trailing_zeros() as usize;
        let log_l = l2.trailing_zeros() as usize;
        let l1 = (self.rows_f * self.bits_per_elem).next_power_of_two();
        let n_vars = log_l + log_c;
        if proof.rounds.len() != n_vars {
            return Ok(false);
        }

        let mut fs = PrimeFs::new(context);
        fs.absorb(
            b"shape",
            &[
                self.rows_f as u8,
                (self.rows_f >> 8) as u8,
                log_l as u8,
                log_c as u8,
                self.bits_per_elem as u8,
            ],
        );
        let max_q = (u128::MAX / (l1 as u128)).min(1u128 << 62) as u64;
        let q = sample_prime_below(&fs.state, max_q);
        if proof.q != q {
            return Ok(false);
        }
        fs.absorb(b"prime-q", &q.to_le_bytes());

        let tau: Vec<u64> = (0..n_vars).map(|_| fs.challenge_u64(q)).collect();
        let mut claim = 0u64;
        let mut r_pts = Vec::with_capacity(n_vars);
        for evals in &proof.rounds {
            if mod_add(evals[0], evals[1], q) != claim {
                return Ok(false);
            }
            for &ev in evals {
                fs.absorb(b"sc-round", &ev.to_le_bytes());
            }
            let rj = fs.challenge_u64(q);
            claim = interp_deg3_q(evals, rj, q);
            r_pts.push(rj);
        }

        let expected = mod_mul(
            eq_eval_q(&tau, &r_pts, q),
            mod_sub(mod_mul(proof.a_val, proof.b_val, q), proof.c_val, q),
            q,
        );
        if expected != claim {
            return Ok(false);
        }

        fs.absorb(b"a-val", &proof.a_val.to_le_bytes());
        fs.absorb(b"b-val", &proof.b_val.to_le_bytes());
        fs.absorb(b"c-val", &proof.c_val.to_le_bytes());
        let eta = fs.challenge_u64(q);
        let eta2 = mod_mul(eta, eta, q);

        let r_lane = &r_pts[0..log_l];
        let r_row = &r_pts[log_l..];
        let eq_row = eq_table_q(r_row, q);
        let eq_lane = eq_table_q(r_lane, q);

        let mut v1 = vec![0u64; self.rows_f];
        for (r, row) in self.rows.iter().enumerate() {
            let er = eq_row[r];
            for &(var, coeff) in &row.a {
                let c = i128_to_mod(coeff, q);
                v1[var] = mod_add(v1[var], mod_mul(c, er, q), q);
            }
            for &(var, coeff) in &row.b {
                let c = mod_mul(i128_to_mod(coeff, q), eta, q);
                v1[var] = mod_add(v1[var], mod_mul(c, er, q), q);
            }
            for &(var, coeff) in &row.c {
                let c = mod_mul(i128_to_mod(coeff, q), eta2, q);
                v1[var] = mod_add(v1[var], mod_mul(c, er, q), q);
            }
        }
        let mu = mod_add(
            proof.a_val,
            mod_add(
                mod_mul(eta, proof.b_val, q),
                mod_mul(eta2, proof.c_val, q),
                q,
            ),
            q,
        );

        BitzPcs::verify_tensor_ip(&proof.pcs_proof, &v1, &eq_lane, q, mu, &fs.state, policy)
    }
}
