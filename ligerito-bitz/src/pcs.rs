//! BitZ-PCS over Ligerito (`GF(2^32)` packed commitment, `GF(2^128)` verifier).
//!
//! Commits to a matrix `f` of `rows_f x l2` unsigned `B`-bit integers (`f[r, c] in [0, 2^B - 1]`)
//! by bit-decomposing every integer into `B` rows over `{0, 1}`, padding rows to `l1 = 2^{r1}`,
//! packing columns (`l2 = 2^{r2} >= 32`) into `BinaryElem32`, and committing via `ligerito`.
//!
//! Proves any tensor-decomposed modular linear claim:
//!   `<f, v1 ⊗ v2> ≡ mu  (mod q)`
//! with **free `B`-bit range checks** guaranteed by the bit-width commitment.

use ligerito::{
    admit, prove_grinded_with_post_commit_linear_claims, prover_config_narrow_r8,
    queries_for_bits_udr_grinded, verifier_config_narrow_r8,
    verify_grinded_with_post_commit_linear_claims, AdmissionPolicy, FiatShamir,
    GrindedLigeritoProof, Transcript,
};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryElem32 as T};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gkr::{
    absorb_f, challenge, generator, pow_u128, prove_batched_grand_product,
    verify_batched_grand_product, GkrGrandProductProof,
};
use crate::prime::{mod_add, mod_mul};
use crate::ring_switch::{pack_bits_matrix, ring_switch_claim};

pub const DEFAULT_GRIND_BITS: u32 = 12;
const MIN_LIGERITO_LOG: u32 = 16;
const LOG_INV_RATE: usize = 3; // narrow_r8

#[derive(Debug, Error)]
pub enum BitzError {
    #[error("invalid parameters: {0}")]
    InvalidParams(String),
    #[error("witness value {value} exceeds {bits}-bit range bound")]
    RangeViolation { value: u64, bits: usize },
    #[error("ligerito PCS error: {0}")]
    PcsError(String),
    #[error("verification failed: {0}")]
    VerifyFailed(String),
}

/// Complete BitZ-PCS opening proof backed by a single `GrindedLigeritoProof`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BitzTensorIpProof {
    pub bits_per_elem: usize,
    pub rows_f: usize,
    pub r1: usize,
    pub r2: usize,
    pub log_poly: u32,
    pub queries: u32,
    pub grind_bits: u32,
    /// Per-column integer lifts `mu_j = sum_i u1[i] * bits[i, j]` in `Z`.
    pub col_mu: Vec<u128>,
    pub gkr: GkrGrandProductProof,
    pub pcs: GrindedLigeritoProof<T, F>,
}

impl BitzTensorIpProof {
    pub fn byte_size(&self) -> usize {
        64 + self.col_mu.len() * 16 + self.pcs.size_of() + self.gkr.col_claims.len() * 16
    }
}

/// Compute `r1` (log2 of bit rows, padded to power of two) and `log_poly` (for Ligerito narrow_r8).
pub fn select_layout(rows_f: usize, bits_per_elem: usize, l2: usize) -> Result<(usize, u32), BitzError> {
    if rows_f == 0 || bits_per_elem == 0 || bits_per_elem > 63 {
        return Err(BitzError::InvalidParams("rows_f must be > 0 and bits_per_elem in 1..=63".into()));
    }
    if l2 < 32 || !l2.is_power_of_two() {
        return Err(BitzError::InvalidParams("l2 must be a power of two >= 32".into()));
    }
    let raw_rows = rows_f
        .checked_mul(bits_per_elem)
        .ok_or_else(|| BitzError::InvalidParams("row count overflow".into()))?;
    let l1 = raw_rows.next_power_of_two();
    let r1 = l1.trailing_zeros() as usize;
    let cols_packed = l2 / 32;
    let used = l1
        .checked_mul(cols_packed)
        .ok_or_else(|| BitzError::InvalidParams("poly len overflow".into()))?;
    let log_poly = used.next_power_of_two().trailing_zeros().max(MIN_LIGERITO_LOG);
    if log_poly > 26 {
        return Err(BitzError::InvalidParams(format!("log_poly {log_poly} exceeds max 26")));
    }
    Ok((r1, log_poly))
}

/// Expand `f` (`rows_f x l2` unsigned `bits_per_elem`-bit integers) into an `l1 x l2` bit matrix.
pub fn bitify_matrix(
    f: &[u64],
    rows_f: usize,
    l2: usize,
    bits_per_elem: usize,
    l1: usize,
) -> Result<Vec<u8>, BitzError> {
    if f.len() != rows_f * l2 {
        return Err(BitzError::InvalidParams("f.len() != rows_f * l2".into()));
    }
    let limit = 1u64 << bits_per_elem;
    let mut bits = vec![0u8; l1 * l2];
    for r in 0..rows_f {
        for c in 0..l2 {
            let v = f[r * l2 + c];
            if v >= limit {
                return Err(BitzError::RangeViolation {
                    value: v,
                    bits: bits_per_elem,
                });
            }
            for b in 0..bits_per_elem {
                bits[(r * bits_per_elem + b) * l2 + c] = ((v >> b) & 1) as u8;
            }
        }
    }
    Ok(bits)
}

/// Expand `v1` (length `rows_f`) into bit-weighted row weights `u1` (length `l1`) mod `q`:
/// `u1[r * bits_per_elem + b] = (v1[r] * 2^b) mod q`, padded with zeros.
pub fn expand_u1(v1: &[u64], bits_per_elem: usize, l1: usize, q: u64) -> Vec<u64> {
    let mut u1 = vec![0u64; l1];
    for (r, &vr) in v1.iter().enumerate() {
        let mut p2 = 1u64 % q;
        for b in 0..bits_per_elem {
            u1[r * bits_per_elem + b] = mod_mul(vr % q, p2, q);
            p2 = mod_add(p2, p2, q);
        }
    }
    u1
}

fn select_queries(policy: AdmissionPolicy, grind_bits: u32) -> Result<usize, BitzError> {
    let target = match policy {
        AdmissionPolicy::Release128 => 128.0,
        AdmissionPolicy::Release100 => 101.0,
        AdmissionPolicy::Experimental => 80.0,
    };
    let q = queries_for_bits_udr_grinded(LOG_INV_RATE, target, grind_bits)
        .ok_or_else(|| BitzError::InvalidParams("cannot satisfy security target with grind_bits".into()))?;
    Ok(q.max(1))
}

fn validate_prime_no_overflow(q: u64, l1: usize) -> Result<(), BitzError> {
    if q < 2 {
        return Err(BitzError::InvalidParams("prime q must be >= 2".into()));
    }
    // Need `(q - 1) * l1 < 2^128 - 1` so `g^{mu_j}` is injective on `[0, (q - 1) * l1]`.
    let max_sum = ((q - 1) as u128).checked_mul(l1 as u128);
    if max_sum.map_or(true, |m| m >= u128::MAX) {
        return Err(BitzError::InvalidParams(
            "prime q * l1 overflows GF(2^128)* order".into(),
        ));
    }
    Ok(())
}

/// BitZ polynomial commitment prover/verifier backed by Ligerito over `GF(2^128)`.
pub struct BitzPcs;

impl BitzPcs {
    /// Prove `<f, v1 ⊗ v2> ≡ mu (mod q)` for `f in [0, 2^bits_per_elem - 1]^{rows_f * l2}`.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_tensor_ip(
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        v1: &[u64],
        v2: &[u64],
        q: u64,
        mu: u64,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
    ) -> Result<BitzTensorIpProof, BitzError> {
        if v1.len() != rows_f || v2.len() != l2 {
            return Err(BitzError::InvalidParams("v1/v2 dimension mismatch".into()));
        }
        let (r1, log_poly) = select_layout(rows_f, bits_per_elem, l2)?;
        let l1 = 1usize << r1;
        let r2 = l2.trailing_zeros() as usize;
        validate_prime_no_overflow(q, l1)?;

        let bits = bitify_matrix(f, rows_f, l2, bits_per_elem, l1)?;
        let poly = pack_bits_matrix(&bits, l1, l2, 1usize << log_poly);

        let queries = select_queries(policy, grind_bits)?;
        let pcfg = prover_config_narrow_r8::<T, F>(log_poly, queries);

        let mut fs = FiatShamir::new_sha256(0);
        fs.absorb_bytes(b"ligerito-bitz-pcs-v1", context);
        fs.absorb_bytes(b"bitz-shape", &[
            bits_per_elem as u8,
            r1 as u8,
            r2 as u8,
            log_poly as u8,
        ]);
        fs.absorb_bytes(b"bitz-q-mu", &{
            let mut buf = Vec::with_capacity(16);
            buf.extend_from_slice(&q.to_le_bytes());
            buf.extend_from_slice(&(mu % q).to_le_bytes());
            buf
        });

        let u1 = expand_u1(v1, bits_per_elem, l1, q);
        let g = generator();
        let y: Vec<F> = u1.iter().map(|&ui| pow_u128(g, ui as u128)).collect();

        // Precompute integer column sums `mu_j = sum_i u1[i] * bits[i, j]`.
        let mut col_mu = Vec::with_capacity(l2);
        let mut check_mu = 0u64;
        for j in 0..l2 {
            let mut s = 0u128;
            for i in 0..l1 {
                if bits[i * l2 + j] & 1 == 1 {
                    s += u1[i] as u128;
                }
            }
            col_mu.push(s);
            let s_mod = (s % (q as u128)) as u64;
            check_mu = mod_add(check_mu, mod_mul(s_mod, v2[j] % q, q), q);
        }
        if check_mu != mu % q {
            return Err(BitzError::InvalidParams(format!(
                "honest claim mismatch: computed {check_mu} != mu {}",
                mu % q
            )));
        }
        let g_mu: Vec<F> = col_mu.iter().map(|&m| pow_u128(g, m)).collect();

        let (pcs, (gkr, _red)) = prove_grinded_with_post_commit_linear_claims(
            &pcfg,
            &poly,
            fs,
            grind_bits,
            |fs, root| {
                fs.absorb_bytes(b"bitz-root", root);
                // Absorb published column lifts `mu_j` before GKR challenges.
                let mut mu_buf = Vec::with_capacity(col_mu.len() * 16);
                for &m in &col_mu {
                    mu_buf.extend_from_slice(&m.to_le_bytes());
                }
                fs.absorb_bytes(b"bitz-col-mu", &mu_buf);

                let (gkr_proof, red) =
                    prove_batched_grand_product(&bits, &y, &g_mu, r1, r2, fs);

                // Ring-switch challenges sampled strictly after `col_claims` are absorbed.
                let alpha = challenge(fs);
                let gamma = challenge(fs);
                let claim = ring_switch_claim(&red.z, &red.col_claims, l1, l2, alpha, gamma);
                absorb_f(fs, b"bitz-rs-val", &[claim.value]);
                Ok((vec![claim], (gkr_proof, red)))
            },
        )
        .map_err(|e| BitzError::PcsError(format!("{e:?}")))?;

        Ok(BitzTensorIpProof {
            bits_per_elem,
            rows_f,
            r1,
            r2,
            log_poly,
            queries: queries as u32,
            grind_bits,
            col_mu,
            gkr,
            pcs,
        })
    }

    /// Verify a [`BitzTensorIpProof`] against public `(v1, v2, q, mu)` under `policy`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_tensor_ip(
        proof: &BitzTensorIpProof,
        v1: &[u64],
        v2: &[u64],
        q: u64,
        mu: u64,
        context: &[u8],
        policy: AdmissionPolicy,
    ) -> Result<bool, BitzError> {
        let l2 = v2.len();
        if v1.len() != proof.rows_f {
            return Ok(false);
        }
        let Ok((expected_r1, expected_log)) = select_layout(proof.rows_f, proof.bits_per_elem, l2)
        else {
            return Ok(false);
        };
        if proof.r1 != expected_r1
            || proof.r2 != (l2.trailing_zeros() as usize)
            || proof.log_poly != expected_log
            || proof.col_mu.len() != l2
            || proof.pcs.grind_bits != proof.grind_bits
        {
            return Ok(false);
        }
        let l1 = 1usize << proof.r1;
        if validate_prime_no_overflow(q, l1).is_err() {
            return Ok(false);
        }

        // BitZ Step 4 verifier checks: range bound on every `mu_j` and outer inner product mod `q`.
        let max_col_mu = ((q - 1) as u128) * (l1 as u128);
        let mut outer = 0u64;
        for (j, &mj) in proof.col_mu.iter().enumerate() {
            if mj > max_col_mu {
                return Ok(false);
            }
            let mj_mod = (mj % (q as u128)) as u64;
            outer = mod_add(outer, mod_mul(mj_mod, v2[j] % q, q), q);
        }
        if outer != mu % q {
            return Ok(false);
        }

        let vcfg = verifier_config_narrow_r8(proof.log_poly, proof.queries as usize);
        if admit(&vcfg, proof.grind_bits, policy).is_err() {
            return Ok(false);
        }

        let mut fs = FiatShamir::new_sha256(0);
        fs.absorb_bytes(b"ligerito-bitz-pcs-v1", context);
        fs.absorb_bytes(b"bitz-shape", &[
            proof.bits_per_elem as u8,
            proof.r1 as u8,
            proof.r2 as u8,
            proof.log_poly as u8,
        ]);
        fs.absorb_bytes(b"bitz-q-mu", &{
            let mut buf = Vec::with_capacity(16);
            buf.extend_from_slice(&q.to_le_bytes());
            buf.extend_from_slice(&(mu % q).to_le_bytes());
            buf
        });

        let u1 = expand_u1(v1, proof.bits_per_elem, l1, q);
        let g = generator();
        let y: Vec<F> = u1.iter().map(|&ui| pow_u128(g, ui as u128)).collect();
        let g_mu: Vec<F> = proof.col_mu.iter().map(|&m| pow_u128(g, m)).collect();

        let ok = verify_grinded_with_post_commit_linear_claims(
            &vcfg,
            &proof.pcs,
            fs,
            policy,
            |fs, root| {
                fs.absorb_bytes(b"bitz-root", root);
                let mut mu_buf = Vec::with_capacity(proof.col_mu.len() * 16);
                for &m in &proof.col_mu {
                    mu_buf.extend_from_slice(&m.to_le_bytes());
                }
                fs.absorb_bytes(b"bitz-col-mu", &mu_buf);

                let red = verify_batched_grand_product(&proof.gkr, &y, &g_mu, fs)?;
                let alpha = challenge(fs);
                let gamma = challenge(fs);
                let claim = ring_switch_claim(&red.z, &red.col_claims, l1, l2, alpha, gamma);
                absorb_f(fs, b"bitz-rs-val", &[claim.value]);
                Some(vec![claim])
            },
        );
        Ok(matches!(ok, Ok(true)))
    }
}

/// Evaluate a polynomial `poly[0..N]` in `R_q` at `alpha mod q`.
pub fn eval_poly_mod(poly: &[u64], alpha: u64, q: u64) -> u64 {
    let mut acc = 0u64;
    let mut p = 1u64 % q;
    for &c in poly {
        acc = mod_add(acc, mod_mul(c % q, p, q), q);
        p = mod_mul(p, alpha, q);
    }
    acc
}

/// Negacyclic product `a(X) * b(X) mod (q, X^N + 1)` (used by PQ lattice examples/tests).
pub fn negacyclic_mul_mod(a: &[u64], b: &[u64], q: u64) -> Vec<u64> {
    let n = a.len();
    assert_eq!(n, b.len());
    let mut out = vec![0u64; n];
    for i in 0..n {
        for j in 0..n {
            let prod = mod_mul(a[i] % q, b[j] % q, q);
            if i + j < n {
                out[i + j] = mod_add(out[i + j], prod, q);
            } else {
                let idx = i + j - n;
                out[idx] = if out[idx] >= prod {
                    out[idx] - prod
                } else {
                    q - (prod - out[idx])
                };
            }
        }
    }
    out
}
