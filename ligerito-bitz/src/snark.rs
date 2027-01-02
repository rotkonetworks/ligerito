//! Sound BitZ-SNARK for SIMD-batched integer R1CS constraints over `Z` with free `B`-bit bounds.
//!
//! Security fixes from adversarial audit (`C1`, `C2`, `C4`):
//! 1. **Commit-before-`q` (`C1`):** Commits `Pack32(bits(f))` with Ligerito **FIRST** and absorbs
//!    the Merkle `root` into Fiat-Shamir **strictly before** sampling fingerprinting primes!
//! 2. **Dual-prime ~110-bit soundness (`C2`):** Samples **two distinct** ~61-62 bit primes `(q1, q2)`
//!    post-commit and executes two independent degree-3 zerochecks + BitZ GKR/ring-switch openings
//!    inside **1 single `GrindedLigeritoProof`** (~110-bit joint fingerprinting & zerocheck soundness).
//! 3. **Hardcoded constants & public bindings (`C4`):** Each [`R1csRow`] supports public constants
//!    `(const_a, const_b, const_c)` (never trusting a witness variable as `1`), and
//!    [`IntegerR1cs::public_bindings`] binds `(var, per_lane_values)` directly inside the zerocheck!

use ligerito::{AdmissionPolicy, Transcript};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pcs::{BitzError, BitzMultiClaimProof, BitzPcs, PostCommitClaim};
use crate::prime::{i128_to_mod, mod_add, mod_inv, mod_mul, mod_sub, sample_prime_below, FastMod64};

/// Sparse row constraint over the `rows_f` witness variables of one SIMD lane:
/// `(const_a + sum a_i * f[i]) * (const_b + sum b_j * f[j]) = (const_c + sum c_k * f[k])`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct R1csRow {
    pub const_a: i128,
    pub a: Vec<(usize, i128)>,
    pub const_b: i128,
    pub b: Vec<(usize, i128)>,
    pub const_c: i128,
    pub c: Vec<(usize, i128)>,
}

/// Public per-lane binding asserting `f[var, c] == values[c]` for every lane `c in 0..num_lanes`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PublicBinding {
    pub var: usize,
    pub values: Vec<u64>,
}

/// SIMD-batched integer R1CS instance (padded to power-of-two constraint count).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntegerR1cs {
    pub rows_f: usize,
    pub num_lanes: usize,
    pub bits_per_elem: usize,
    pub rows: Vec<R1csRow>,
    /// Public per-lane input/output bindings enforced inside the zerocheck.
    #[serde(default)]
    pub public_bindings: Vec<PublicBinding>,
}

/// Proof for one independent fingerprinting prime `q` inside [`IntegerR1csProof`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZerocheckSubProof {
    pub q: u64,
    pub rounds: Vec<[u64; 4]>,
    pub a_val: u64,
    pub b_val: u64,
    pub c_val: u64,
}

/// Complete dual-prime commit-before-`q` BitZ-SNARK proof backed by **1** `GrindedLigeritoProof`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntegerR1csProof {
    pub sub_proofs: [ZerocheckSubProof; 2],
    pub pcs_proof: BitzMultiClaimProof,
}

impl IntegerR1csProof {
    pub fn byte_size(&self) -> usize {
        let zc: usize = self
            .sub_proofs
            .iter()
            .map(|sp| 32 + sp.rounds.len() * 32)
            .sum();
        zc + self.pcs_proof.byte_size()
    }
}

pub struct PrimeFs {
    pub state: [u8; 32],
}

impl PrimeFs {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Self { state: seed }
    }

    pub fn absorb(&mut self, label: &[u8], data: &[u8]) {
        let mut h = Sha256::new();
        h.update(self.state);
        h.update(label);
        h.update(data);
        self.state = h.finalize().into();
    }

    pub fn challenge_u64(&mut self, q: u64) -> u64 {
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

fn fold_q_into(src: &[u64], dst: &mut [u64], half: usize, one_m: u64, r: u64, fm: &FastMod64) {
    #[cfg(feature = "parallel")]
    if half >= 2048 {
        dst[..half]
            .par_iter_mut()
            .zip(src[..2 * half].par_chunks_exact(2))
            .for_each(|(out, p)| {
                *out = fm.add(fm.mul(p[0], one_m), fm.mul(p[1], r));
            });
        return;
    }
    for i in 0..half {
        dst[i] = fm.add(fm.mul(src[2 * i], one_m), fm.mul(src[2 * i + 1], r));
    }
}

#[inline]
fn eval_lc_fast(
    const_mod: u64,
    lc: &[(usize, u64)],
    lane_f: impl Fn(usize) -> u64,
    fm: &FastMod64,
) -> u64 {
    let q = fm.q;
    let q128 = q as u128;
    let mut acc = const_mod as u128;
    for &(var, c) in lc {
        let fv = lane_f(var);
        let fv_mod = if fv < q { fv } else { fv % q };
        let prod = (c as u128) * (fv_mod as u128);
        let (sum, ov) = acc.overflowing_add(prod);
        if ov {
            acc = (acc % q128) + (prod % q128);
        } else {
            acc = sum;
        }
    }
    fm.reduce_u128(acc)
}

fn mle_slice_q(vals: &[u64], eq_lane: &[u64], q: u64) -> u64 {
    let mut acc = 0u64;
    for (&v, &e) in vals.iter().zip(eq_lane.iter()) {
        acc = mod_add(acc, mod_mul(v % q, e, q), q);
    }
    acc
}

impl IntegerR1cs {
    pub fn total_constraints(&self) -> usize {
        self.rows.len() + self.public_bindings.len()
    }

    pub fn padded_constraints(&self) -> usize {
        self.total_constraints().max(1).next_power_of_two()
    }

    pub fn instance_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"bitz-r1cs-instance-v2");
        h.update((self.rows_f as u64).to_le_bytes());
        h.update((self.num_lanes as u64).to_le_bytes());
        h.update((self.bits_per_elem as u64).to_le_bytes());
        h.update((self.rows.len() as u64).to_le_bytes());
        for row in &self.rows {
            h.update(row.const_a.to_le_bytes());
            h.update((row.a.len() as u64).to_le_bytes());
            for &(v, c) in &row.a {
                h.update((v as u64).to_le_bytes());
                h.update(c.to_le_bytes());
            }
            h.update(row.const_b.to_le_bytes());
            h.update((row.b.len() as u64).to_le_bytes());
            for &(v, c) in &row.b {
                h.update((v as u64).to_le_bytes());
                h.update(c.to_le_bytes());
            }
            h.update(row.const_c.to_le_bytes());
            h.update((row.c.len() as u64).to_le_bytes());
            for &(v, c) in &row.c {
                h.update((v as u64).to_le_bytes());
                h.update(c.to_le_bytes());
            }
        }
        h.update((self.public_bindings.len() as u64).to_le_bytes());
        for pb in &self.public_bindings {
            h.update((pb.var as u64).to_le_bytes());
            h.update((pb.values.len() as u64).to_le_bytes());
            for &val in &pb.values {
                h.update(val.to_le_bytes());
            }
        }
        h.finalize().into()
    }

    pub fn derive_dual_primes(
        &self,
        root: &[u8; 32],
        context: &[u8],
        instance_digest: &[u8; 32],
        l1: usize,
    ) -> (u64, u64) {
        let max_q = (u128::MAX / (l1 as u128)).min(1u128 << 62) as u64;
        let mut h1 = Sha256::new();
        h1.update(b"ligerito-bitz-dual-prime-q1-v3");
        h1.update(root);
        h1.update(context);
        h1.update(instance_digest);
        let q1 = sample_prime_below(&h1.finalize().into(), max_q);

        let mut h2 = Sha256::new();
        h2.update(b"ligerito-bitz-dual-prime-q2-v3");
        h2.update(root);
        h2.update(context);
        h2.update(instance_digest);
        h2.update(q1.to_le_bytes());
        let mut q2 = sample_prime_below(&h2.finalize().into(), max_q);
        let mut bump = 1u64;
        while q2 == q1 {
            let mut hb = Sha256::new();
            hb.update(b"ligerito-bitz-dual-prime-retry");
            hb.update(root);
            hb.update(context);
            hb.update(instance_digest);
            hb.update(bump.to_le_bytes());
            q2 = sample_prime_below(&hb.finalize().into(), max_q);
            bump += 1;
        }
        (q1, q2)
    }

    fn build_linear_claim(
        &self,
        q: u64,
        eta: u64,
        r_lane: &[u64],
        r_row: &[u64],
        a_val: u64,
        b_val: u64,
        c_val: u64,
    ) -> PostCommitClaim {
        let eta2 = mod_mul(eta, eta, q);
        let eq_row = eq_table_q(r_row, q);
        let eq_lane = eq_table_q(r_lane, q);

        let mut v1 = vec![0u64; self.rows_f];
        let mut const_a_eval = 0u64;
        let mut const_b_eval = 0u64;
        let mut const_c_eval = 0u64;

        for (r, row) in self.rows.iter().enumerate() {
            let er = eq_row[r];
            const_a_eval = mod_add(const_a_eval, mod_mul(i128_to_mod(row.const_a, q), er, q), q);
            const_b_eval = mod_add(const_b_eval, mod_mul(i128_to_mod(row.const_b, q), er, q), q);
            const_c_eval = mod_add(const_c_eval, mod_mul(i128_to_mod(row.const_c, q), er, q), q);
            for &(var, coeff) in &row.a {
                v1[var] = mod_add(v1[var], mod_mul(i128_to_mod(coeff, q), er, q), q);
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
        // Public bindings encode constraint `1 * f[var, c] = values[c]`:
        // row index = self.rows.len() + k.
        for (k, pb) in self.public_bindings.iter().enumerate() {
            let er = eq_row[self.rows.len() + k];
            const_a_eval = mod_add(const_a_eval, er, q); // const_a = 1
            let pub_eval = mle_slice_q(&pb.values, &eq_lane, q);
            const_c_eval = mod_add(const_c_eval, mod_mul(pub_eval, er, q), q);
            v1[pb.var] = mod_add(v1[pb.var], mod_mul(eta, er, q), q);
        }

        // Subtract public constant contributions from (a_val, b_val, c_val) before opening `f`.
        let a_lin = mod_sub(a_val, const_a_eval, q);
        let b_lin = mod_sub(b_val, const_b_eval, q);
        let c_lin = mod_sub(c_val, const_c_eval, q);
        let mu = mod_add(
            a_lin,
            mod_add(mod_mul(eta, b_lin, q), mod_mul(eta2, c_lin, q), q),
            q,
        );
        PostCommitClaim {
            q,
            v1,
            v2: eq_lane,
            mu,
        }
    }

    pub fn prove_one_prime(
        &self,
        f: &[u64],
        q: u64,
        fs: &mut PrimeFs,
    ) -> Result<(ZerocheckSubProof, PostCommitClaim), BitzError> {
        let l2 = self.num_lanes;
        let m_c = self.padded_constraints();
        let log_c = m_c.trailing_zeros() as usize;
        let log_l = l2.trailing_zeros() as usize;

        let fm = FastMod64::new(q);
        let mut az = vec![0u64; m_c * l2];
        let mut bz = vec![0u64; m_c * l2];
        let mut cz = vec![0u64; m_c * l2];

        let num_rows = self.rows.len();
        let eval_row = |((r, row), (az_r, (bz_r, cz_r))): (
            (usize, &R1csRow),
            (&mut [u64], (&mut [u64], &mut [u64])),
        )|
         -> Result<(), BitzError> {
            for &(var, _) in row.a.iter().chain(row.b.iter()).chain(row.c.iter()) {
                if var >= self.rows_f {
                    return Err(BitzError::InvalidParams(format!(
                        "row {r} variable index {var} out of bounds for rows_f={}",
                        self.rows_f
                    )));
                }
            }
            let ca = i128_to_mod(row.const_a, q);
            let cb = i128_to_mod(row.const_b, q);
            let cc = i128_to_mod(row.const_c, q);
            let la: Vec<(usize, u64)> = row.a.iter().map(|&(v, k)| (v, i128_to_mod(k, q))).collect();
            let lb: Vec<(usize, u64)> = row.b.iter().map(|&(v, k)| (v, i128_to_mod(k, q))).collect();
            let lc: Vec<(usize, u64)> = row.c.iter().map(|&(v, k)| (v, i128_to_mod(k, q))).collect();
            for c in 0..l2 {
                let a = eval_lc_fast(ca, &la, |v| f[v * l2 + c], &fm);
                let b = eval_lc_fast(cb, &lb, |v| f[v * l2 + c], &fm);
                let cv = eval_lc_fast(cc, &lc, |v| f[v * l2 + c], &fm);
                if fm.mul(a, b) != cv {
                    return Err(BitzError::InvalidParams(format!(
                        "constraint {r} unsatisfied in lane {c} (mod {q})"
                    )));
                }
                az_r[c] = a;
                bz_r[c] = b;
                cz_r[c] = cv;
            }
            Ok(())
        };
        #[cfg(feature = "parallel")]
        if num_rows >= 8 {
            self.rows
                .par_iter()
                .enumerate()
                .zip(
                    az[..num_rows * l2]
                        .par_chunks_mut(l2)
                        .zip(bz[..num_rows * l2].par_chunks_mut(l2).zip(cz[..num_rows * l2].par_chunks_mut(l2))),
                )
                .try_for_each(eval_row)?;
        } else {
            self.rows
                .iter()
                .enumerate()
                .zip(
                    az[..num_rows * l2]
                        .chunks_mut(l2)
                        .zip(bz[..num_rows * l2].chunks_mut(l2).zip(cz[..num_rows * l2].chunks_mut(l2))),
                )
                .try_for_each(eval_row)?;
        }
        #[cfg(not(feature = "parallel"))]
        self.rows
            .iter()
            .enumerate()
            .zip(
                az[..num_rows * l2]
                    .chunks_mut(l2)
                    .zip(bz[..num_rows * l2].chunks_mut(l2).zip(cz[..num_rows * l2].chunks_mut(l2))),
            )
            .try_for_each(eval_row)?;

        for (k, pb) in self.public_bindings.iter().enumerate() {
            if pb.values.len() != l2 || pb.var >= self.rows_f {
                return Err(BitzError::InvalidParams("invalid public binding".into()));
            }
            let r = num_rows + k;
            for c in 0..l2 {
                let got = fm.reduce_u64(f[pb.var * l2 + c]);
                let exp = fm.reduce_u64(pb.values[c]);
                if got != exp {
                    return Err(BitzError::InvalidParams(format!(
                        "public binding var {} unsatisfied in lane {c}: got {got}, expected {exp}",
                        pb.var
                    )));
                }
                az[r * l2 + c] = 1;
                bz[r * l2 + c] = got;
                cz[r * l2 + c] = exp;
            }
        }

        fs.absorb(b"prime-q", &q.to_le_bytes());
        let n_vars = log_l + log_c;
        let tau: Vec<u64> = (0..n_vars).map(|_| fs.challenge_u64(q)).collect();
        let mut eq = eq_table_q(&tau, q);
        let mut claim = 0u64;
        let mut rounds = Vec::with_capacity(n_vars);
        let mut r_pts = Vec::with_capacity(n_vars);

        let active_c = num_rows + self.public_bindings.len();
        let mut active_len = active_c * l2;
        let max_half = eq.len() / 2;
        let mut az_next = vec![0u64; max_half];
        let mut bz_next = vec![0u64; max_half];
        let mut cz_next = vec![0u64; max_half];
        let mut eq_next = vec![0u64; max_half];
        let mut cur_len = eq.len();

        for round in 0..n_vars {
            let half = cur_len / 2;
            if round >= log_l && (active_len & 1) == 1 && active_len < cur_len {
                az[active_len] = 0;
                bz[active_len] = 0;
                cz[active_len] = 0;
            }
            let active_pairs = active_len.div_ceil(2);

            let evals = if round == 0 {
                // On round 0, az[i] * bz[i] == cz[i] for every i, so P_i(X) = da * db * X * (X - 1):
                // P(0) = 0, P(1) = 0, P(2) = 2 * da * db, P(3) = 6 * da * db.
                let eval_pair0 = |i: usize| -> [u64; 2] {
                    let a0 = az[2 * i];
                    let a1 = az[2 * i + 1];
                    let da = fm.sub(a1, a0);
                    if da == 0 {
                        return [0, 0];
                    }
                    let b0 = bz[2 * i];
                    let b1 = bz[2 * i + 1];
                    let db = fm.sub(b1, b0);
                    if db == 0 {
                        return [0, 0];
                    }
                    let d = fm.mul(da, db);
                    let e0 = eq[2 * i];
                    let e1 = eq[2 * i + 1];
                    let de = fm.sub(e1, e0);
                    let e2 = fm.add(e1, de);
                    let e3 = fm.add(e2, de);
                    [fm.mul(e2, d), fm.mul(e3, d)]
                };
                #[cfg(feature = "parallel")]
                let acc2 = if active_pairs >= 1024 {
                    (0..active_pairs).into_par_iter().map(eval_pair0).reduce(
                        || [0u64; 2],
                        |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1])],
                    )
                } else {
                    (0..active_pairs).map(eval_pair0).fold(
                        [0u64; 2],
                        |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1])],
                    )
                };
                #[cfg(not(feature = "parallel"))]
                let acc2 = (0..active_pairs).map(eval_pair0).fold(
                    [0u64; 2],
                    |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1])],
                );
                [0u64, 0u64, mod_mul(2, acc2[0], q), mod_mul(6, acc2[1], q)]
            } else {
                let eval_pair = |i: usize| -> [u64; 3] {
                    let a0 = az[2 * i];
                    let a1 = az[2 * i + 1];
                    let b0 = bz[2 * i];
                    let b1 = bz[2 * i + 1];
                    let c0 = cz[2 * i];
                    let c1 = cz[2 * i + 1];
                    let e0 = eq[2 * i];
                    let e1 = eq[2 * i + 1];
                    let da = fm.sub(a1, a0);
                    let db = fm.sub(b1, b0);
                    let dc = fm.sub(c1, c0);
                    let de = fm.sub(e1, e0);
                    let t0 = fm.mul(e0, fm.sub(fm.mul(a0, b0), c0));
                    let a2 = fm.add(a1, da);
                    let b2 = fm.add(b1, db);
                    let c2 = fm.add(c1, dc);
                    let e2 = fm.add(e1, de);
                    let t2 = fm.mul(e2, fm.sub(fm.mul(a2, b2), c2));
                    let a3 = fm.add(a2, da);
                    let b3 = fm.add(b2, db);
                    let c3 = fm.add(c2, dc);
                    let e3 = fm.add(e2, de);
                    let t3 = fm.mul(e3, fm.sub(fm.mul(a3, b3), c3));
                    [t0, t2, t3]
                };
                #[cfg(feature = "parallel")]
                let acc3 = if active_pairs >= 1024 {
                    (0..active_pairs).into_par_iter().map(eval_pair).reduce(
                        || [0u64; 3],
                        |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                    )
                } else {
                    (0..active_pairs).map(eval_pair).fold(
                        [0u64; 3],
                        |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                    )
                };
                #[cfg(not(feature = "parallel"))]
                let acc3 = (0..active_pairs).map(eval_pair).fold(
                    [0u64; 3],
                    |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                );
                [acc3[0], fm.sub(claim, acc3[0]), acc3[1], acc3[2]]
            };

            debug_assert_eq!(fm.add(evals[0], evals[1]), claim);
            for &ev in &evals {
                fs.absorb(b"sc-round", &ev.to_le_bytes());
            }
            let rj = fs.challenge_u64(q);
            claim = interp_deg3_q(&evals, rj, q);
            rounds.push(evals);
            r_pts.push(rj);

            let one_m = fm.sub(1, rj);
            fold_q_into(&az, &mut az_next, active_pairs, one_m, rj, &fm);
            fold_q_into(&bz, &mut bz_next, active_pairs, one_m, rj, &fm);
            fold_q_into(&cz, &mut cz_next, active_pairs, one_m, rj, &fm);
            fold_q_into(&eq, &mut eq_next, half, one_m, rj, &fm);
            std::mem::swap(&mut az, &mut az_next);
            std::mem::swap(&mut bz, &mut bz_next);
            std::mem::swap(&mut cz, &mut cz_next);
            std::mem::swap(&mut eq, &mut eq_next);
            cur_len = half;
            active_len = active_pairs;
        }

        let a_val = az[0];
        let b_val = bz[0];
        let c_val = cz[0];
        fs.absorb(b"a-val", &a_val.to_le_bytes());
        fs.absorb(b"b-val", &b_val.to_le_bytes());
        fs.absorb(b"c-val", &c_val.to_le_bytes());
        let eta = fs.challenge_u64(q);
        let lin = self.build_linear_claim(
            q,
            eta,
            &r_pts[0..log_l],
            &r_pts[log_l..],
            a_val,
            b_val,
            c_val,
        );
        Ok((
            ZerocheckSubProof {
                q,
                rounds,
                a_val,
                b_val,
                c_val,
            },
            lin,
        ))
    }

    pub fn verify_one_prime(
        &self,
        sp: &ZerocheckSubProof,
        expected_q: u64,
        fs: &mut PrimeFs,
    ) -> Option<PostCommitClaim> {
        let l2 = self.num_lanes;
        let m_c = self.padded_constraints();
        let log_c = m_c.trailing_zeros() as usize;
        let log_l = l2.trailing_zeros() as usize;
        let n_vars = log_l + log_c;
        if sp.q != expected_q || sp.rounds.len() != n_vars {
            return None;
        }
        if sp.a_val >= expected_q || sp.b_val >= expected_q || sp.c_val >= expected_q {
            return None;
        }
        fs.absorb(b"prime-q", &expected_q.to_le_bytes());
        let tau: Vec<u64> = (0..n_vars).map(|_| fs.challenge_u64(expected_q)).collect();
        let mut claim = 0u64;
        let mut r_pts = Vec::with_capacity(n_vars);
        for evals in &sp.rounds {
            if evals.iter().any(|&ev| ev >= expected_q) {
                return None;
            }
            if mod_add(evals[0], evals[1], expected_q) != claim {
                return None;
            }
            for &ev in evals {
                fs.absorb(b"sc-round", &ev.to_le_bytes());
            }
            let rj = fs.challenge_u64(expected_q);
            claim = interp_deg3_q(evals, rj, expected_q);
            r_pts.push(rj);
        }
        let expected = mod_mul(
            eq_eval_q(&tau, &r_pts, expected_q),
            mod_sub(mod_mul(sp.a_val, sp.b_val, expected_q), sp.c_val, expected_q),
            expected_q,
        );
        if expected != claim {
            return None;
        }
        fs.absorb(b"a-val", &sp.a_val.to_le_bytes());
        fs.absorb(b"b-val", &sp.b_val.to_le_bytes());
        fs.absorb(b"c-val", &sp.c_val.to_le_bytes());
        let eta = fs.challenge_u64(expected_q);
        Some(self.build_linear_claim(
            expected_q,
            eta,
            &r_pts[0..log_l],
            &r_pts[log_l..],
            sp.a_val,
            sp.b_val,
            sp.c_val,
        ))
    }

    /// Prove satisfaction over `Z` by committing `f` via Ligerito **FIRST**, then sampling
    /// two distinct fingerprinting primes `(q1, q2)` strictly post-commit (~110-bit joint soundness).
    pub fn prove(
        &self,
        f: &[u64],
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<IntegerR1csProof, BitzError> {
        if self.rows_f == 0 || self.bits_per_elem == 0 || self.bits_per_elem > 63 {
            return Err(BitzError::InvalidParams(
                "rows_f must be > 0 and bits_per_elem in 1..=63".into(),
            ));
        }
        let l1 = self
            .rows_f
            .checked_mul(self.bits_per_elem)
            .and_then(|n| n.checked_next_power_of_two())
            .ok_or_else(|| BitzError::InvalidParams("rows_f * bits_per_elem overflow".into()))?;
        let (pcs_proof, sub_proofs) = BitzPcs::prove_post_commit_claims(
            f,
            self.rows_f,
            self.num_lanes,
            self.bits_per_elem,
            context,
            policy,
            grind_bits,
            |lig_fs, root| {
                let inst_digest = self.instance_digest();
                lig_fs.absorb_bytes(b"bitz-r1cs-instance", &inst_digest);
                let mut fs = PrimeFs::from_seed(*root);
                fs.absorb(b"ctx", context);
                fs.absorb(b"instance", &inst_digest);
                let (q1, q2) = self.derive_dual_primes(root, context, &inst_digest, l1);
                let (sp1, cl1) = self.prove_one_prime(f, q1, &mut fs)?;
                let (sp2, cl2) = self.prove_one_prime(f, q2, &mut fs)?;
                // Bind prime-field transcript state into Ligerito's Fiat-Shamir before ring-switch!
                lig_fs.absorb_bytes(b"bitz-r1cs-dual-fs", &fs.state);
                Ok((vec![cl1, cl2], [sp1, sp2]))
            },
        )?;
        Ok(IntegerR1csProof {
            sub_proofs,
            pcs_proof,
        })
    }

    /// Async WebGPU equivalent of [`Self::prove`] using a shared [`crate::WebGpuBitzPcs`].
    #[cfg(feature = "webgpu")]
    pub async fn prove_webgpu_async(
        &self,
        pcs: &crate::WebGpuBitzPcs,
        f: &[u64],
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<IntegerR1csProof, BitzError> {
        if self.rows_f == 0 || self.bits_per_elem == 0 || self.bits_per_elem > 63 {
            return Err(BitzError::InvalidParams(
                "rows_f must be > 0 and bits_per_elem in 1..=63".into(),
            ));
        }
        let l1 = self
            .rows_f
            .checked_mul(self.bits_per_elem)
            .and_then(|n| n.checked_next_power_of_two())
            .ok_or_else(|| BitzError::InvalidParams("rows_f * bits_per_elem overflow".into()))?;
        let (pcs_proof, sub_proofs) = pcs
            .prove_post_commit_claims_async(
                f,
                self.rows_f,
                self.num_lanes,
                self.bits_per_elem,
                context,
                policy,
                grind_bits,
                |lig_fs, root| {
                    let inst_digest = self.instance_digest();
                    lig_fs.absorb_bytes(b"bitz-r1cs-instance", &inst_digest);
                    let mut fs = PrimeFs::from_seed(*root);
                    fs.absorb(b"ctx", context);
                    fs.absorb(b"instance", &inst_digest);
                    let (q1, q2) = self.derive_dual_primes(root, context, &inst_digest, l1);
                    let (sp1, cl1) = self.prove_one_prime(f, q1, &mut fs)?;
                    let (sp2, cl2) = self.prove_one_prime(f, q2, &mut fs)?;
                    lig_fs.absorb_bytes(b"bitz-r1cs-dual-fs", &fs.state);
                    Ok((vec![cl1, cl2], [sp1, sp2]))
                },
            )
            .await?;
        Ok(IntegerR1csProof {
            sub_proofs,
            pcs_proof,
        })
    }

    /// Synchronous native wrapper around [`Self::prove_webgpu_async`].
    #[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
    pub fn prove_webgpu(
        &self,
        pcs: &crate::WebGpuBitzPcs,
        f: &[u64],
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<IntegerR1csProof, BitzError> {
        pollster::block_on(self.prove_webgpu_async(pcs, f, context, policy, grind_bits))
    }

    /// Verify a dual-prime commit-before-`q` [`IntegerR1csProof`] under `policy`.
    pub fn verify(
        &self,
        proof: &IntegerR1csProof,
        context: &[u8],
        policy: AdmissionPolicy,
    ) -> Result<bool, BitzError> {
        if proof.sub_proofs[0].q == proof.sub_proofs[1].q {
            return Ok(false);
        }
        if proof.pcs_proof.bits_per_elem != self.bits_per_elem
            || proof.pcs_proof.rows_f != self.rows_f
            || proof.pcs_proof.l2 != self.num_lanes
        {
            return Ok(false);
        }
        for (r, row) in self.rows.iter().enumerate() {
            for &(var, _) in row.a.iter().chain(row.b.iter()).chain(row.c.iter()) {
                if var >= self.rows_f {
                    return Err(BitzError::InvalidParams(format!(
                        "row {r} variable index {var} out of bounds for rows_f={}",
                        self.rows_f
                    )));
                }
            }
        }
        for pb in &self.public_bindings {
            if pb.var >= self.rows_f || pb.values.len() != self.num_lanes {
                return Err(BitzError::InvalidParams(
                    "public_binding out of bounds for instance shape".into(),
                ));
            }
        }
        if self.rows_f == 0 || self.bits_per_elem == 0 || self.bits_per_elem > 63 {
            return Err(BitzError::InvalidParams(
                "rows_f must be > 0 and bits_per_elem in 1..=63".into(),
            ));
        }
        let l1 = self
            .rows_f
            .checked_mul(self.bits_per_elem)
            .and_then(|n| n.checked_next_power_of_two())
            .ok_or_else(|| BitzError::InvalidParams("rows_f * bits_per_elem overflow".into()))?;
        BitzPcs::verify_post_commit_claims(
            &proof.pcs_proof,
            self.rows_f,
            self.num_lanes,
            self.bits_per_elem,
            context,
            policy,
            |lig_fs, root| {
                let inst_digest = self.instance_digest();
                lig_fs.absorb_bytes(b"bitz-r1cs-instance", &inst_digest);
                let mut fs = PrimeFs::from_seed(*root);
                fs.absorb(b"ctx", context);
                fs.absorb(b"instance", &inst_digest);
                let (q1, q2) = self.derive_dual_primes(root, context, &inst_digest, l1);
                let cl1 = self.verify_one_prime(&proof.sub_proofs[0], q1, &mut fs)?;
                let cl2 = self.verify_one_prime(&proof.sub_proofs[1], q2, &mut fs)?;
                lig_fs.absorb_bytes(b"bitz-r1cs-dual-fs", &fs.state);
                Some(vec![cl1, cl2])
            },
        )
    }
}
