//! BitZ-PCS over Ligerito (`GF(2^32)` packed commitment, `GF(2^128)` verifier).
//!
//! Commits to a matrix `f` of `rows_f x l2` unsigned `B`-bit integers (`f[r, c] in [0, 2^B - 1]`)
//! by bit-decomposing every integer into `B` rows over `{0, 1}`, padding rows to `l1 = 2^{r1}`,
//! packing columns (`l2 = 2^{r2} >= 32`) into `BinaryElem32`, and committing via `ligerito`.
//!
//! Supports BOTH:
//! - Single tensor-IP opening ([`BitzPcs::prove_tensor_ip`]) with `(v1, v2)` bound into Fiat-Shamir
//!   and strict `is_prime_u64(q)` enforcement.
//! - **Post-commit multi-claim openings** ([`BitzPcs::prove_post_commit_claims`]) where the prover
//!   commits to `Pack32(bits(f))` **FIRST**, absorbs the Merkle `root`, and ONLY THEN samples
//!   fingerprinting primes `(q1, q2)` or NTT roots `alpha_i` inside the callback — closing all `k`
//!   claims in **1 single `GrindedLigeritoProof`**!

use ligerito::{
    admit, prove_grinded_with_post_commit_linear_claims, prover_config_narrow_with_rate,
    queries_for_bits_udr_grinded, verifier_config_narrow_with_rate,
    verify_grinded_with_post_commit_linear_claims, AdmissionPolicy, FiatShamir,
    GrindedLigeritoProof, LinearClaim, Transcript,
};
use ligerito_binary_fields::{BinaryElem128 as F, BinaryElem32 as T, BinaryFieldElement};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gkr::{
    build_nibbles_16, challenge, pow_g, prove_batched_grand_product_with_nibbles,
    verify_batched_grand_product, GkrGrandProductProof,
};
use crate::prime::{is_prime_u64, FastMod64};
use crate::ring_switch::{pack_bits_matrix, ring_switch_claim, val};

pub const DEFAULT_GRIND_BITS: u32 = 12;
const MIN_LIGERITO_LOG: u32 = 16;
pub(crate) const LOG_INV_RATE: usize = 3; // narrow_r8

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

/// One modular tensor-IP claim `<f, v1 ⊗ v2> ≡ mu (mod q)` generated strictly AFTER commitment.
#[derive(Clone, Debug)]
pub struct PostCommitClaim {
    pub q: u64,
    pub v1: Vec<u64>,
    pub v2: Vec<u64>,
    pub mu: u64,
}

/// Proof data for one opened tensor-IP claim inside a [`BitzMultiClaimProof`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BitzClaimOpening {
    /// Per-column integer lifts `mu_j = sum_i u1[i] * bits[i, j]` in `Z`.
    pub col_mu: Vec<u128>,
    pub gkr: GkrGrandProductProof,
}

/// Complete BitZ-PCS multi-claim opening proof backed by **1** `GrindedLigeritoProof`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BitzMultiClaimProof {
    pub bits_per_elem: usize,
    pub rows_f: usize,
    pub l2: usize,
    pub r1: usize,
    pub r2: usize,
    pub log_poly: u32,
    pub log_inv_rate: u8,
    pub queries: u32,
    pub grind_bits: u32,
    pub openings: Vec<BitzClaimOpening>,
    pub pcs: GrindedLigeritoProof<T, F>,
}

/// Structured per-phase wall-clock timing breakdown (milliseconds) for BitZ-PCS proving.
///
/// On `wasm32` targets where `std::time::Instant` is unavailable, all fields report `0.0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BitzPcsTimings {
    pub bitify_pack_ms: f64,
    pub commit_ms: f64,
    pub make_claims_ms: f64,
    pub gkr_and_ring_switch_ms: f64,
    pub ligerito_open_ms: f64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(crate) struct Timer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    #[inline]
    pub(crate) fn now() -> Self {
        Self(std::time::Instant::now())
    }
    #[inline]
    pub(crate) fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1e3
    }
}

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub(crate) struct Timer;

#[cfg(target_arch = "wasm32")]
impl Timer {
    #[inline]
    pub(crate) fn now() -> Self {
        Self
    }
    #[inline]
    pub(crate) fn elapsed_ms(&self) -> f64 {
        0.0
    }
}

/// Optional per-phase wall-clock timing (`--features profile`, native only); compiles to nothing otherwise.
#[cfg(all(feature = "profile", not(target_arch = "wasm32")))]
pub(crate) mod prof {
    use std::time::Instant;
    pub struct Phase(Instant, &'static str);
    pub fn start(name: &'static str) -> Phase {
        Phase(Instant::now(), name)
    }
    impl Drop for Phase {
        fn drop(&mut self) {
            eprintln!("[profile]   pcs: {:<26} {:>9.1} ms", self.1, self.0.elapsed().as_secs_f64() * 1e3);
        }
    }
}
#[cfg(not(all(feature = "profile", not(target_arch = "wasm32"))))]
pub(crate) mod prof {
    pub struct Phase;
    #[inline(always)]
    pub fn start(_: &'static str) -> Phase {
        Phase
    }
}

impl BitzMultiClaimProof {
    pub fn byte_size(&self) -> usize {
        let mut s = 64 + self.pcs.size_of();
        for op in &self.openings {
            s += op.col_mu.len() * 16 + op.gkr.col_claims.len() * 16;
            for lp in &op.gkr.layers {
                s += lp.rounds.len() * 32 + 32;
            }
        }
        s
    }
}

/// Complete BitZ-PCS single-claim opening proof backed by 1 `GrindedLigeritoProof`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BitzTensorIpProof {
    pub bits_per_elem: usize,
    pub rows_f: usize,
    pub r1: usize,
    pub r2: usize,
    pub log_poly: u32,
    pub log_inv_rate: u8,
    pub queries: u32,
    pub grind_bits: u32,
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
    let l1 = raw_rows
        .checked_next_power_of_two()
        .ok_or_else(|| BitzError::InvalidParams("row count power-of-two overflow".into()))?;
    let r1 = l1.trailing_zeros() as usize;
    let cols_packed = l2 / 32;
    let used = l1
        .checked_mul(cols_packed)
        .ok_or_else(|| BitzError::InvalidParams("poly len overflow".into()))?;
    let log_poly = used
        .checked_next_power_of_two()
        .ok_or_else(|| BitzError::InvalidParams("poly len power-of-two overflow".into()))?
        .trailing_zeros()
        .max(MIN_LIGERITO_LOG);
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
    if rows_f == 0 || l2 == 0 {
        return Ok(vec![0u8; l1 * l2]);
    }
    if bits_per_elem == 0 {
        if let Some(&v) = f.iter().find(|&&v| v >= 1) {
            return Err(BitzError::RangeViolation { value: v, bits: 0 });
        }
        return Ok(vec![0u8; l1 * l2]);
    }
    let limit = 1u64 << bits_per_elem;
    let mut bits = vec![0u8; l1 * l2];
    let chunk_size = bits_per_elem * l2;
    let fill_row = |(src, dst): (&[u64], &mut [u8])| -> Result<(), BitzError> {
        let mut or_all = 0u64;
        for &v in src {
            or_all |= v;
        }
        if or_all >= limit {
            for &v in src {
                if v >= limit {
                    return Err(BitzError::RangeViolation {
                        value: v,
                        bits: bits_per_elem,
                    });
                }
            }
        }
        const TILE: usize = 256;
        let mut byte_buf = [0u8; TILE];
        let num_bytes = (bits_per_elem + 7) / 8;
        let mut c0 = 0;
        while c0 < l2 {
            let len = (l2 - c0).min(TILE);
            let src_tile = &src[c0..c0 + len];
            for byte_idx in 0..num_bytes {
                let shift = byte_idx * 8;
                for (b_out, &v) in byte_buf[..len].iter_mut().zip(src_tile) {
                    *b_out = (v >> shift) as u8;
                }
                let bits_in_byte = (bits_per_elem - shift).min(8);
                for k in 0..bits_in_byte {
                    let plane_start = (shift + k) * l2 + c0;
                    let dst_slice = &mut dst[plane_start..plane_start + len];
                    for (out, &byte) in dst_slice.iter_mut().zip(&byte_buf[..len]) {
                        *out = (byte >> k) & 1;
                    }
                }
            }
            c0 += len;
        }
        Ok(())
    };
    #[cfg(feature = "parallel")]
    if rows_f * l2 >= 4096 {
        f.par_chunks_exact(l2)
            .zip(bits[..rows_f * chunk_size].par_chunks_exact_mut(chunk_size))
            .try_for_each(fill_row)?;
        return Ok(bits);
    }
    for pair in f
        .chunks_exact(l2)
        .zip(bits[..rows_f * chunk_size].chunks_exact_mut(chunk_size))
    {
        fill_row(pair)?;
    }
    Ok(bits)
}

/// Expand `v1` (length `rows_f`) into bit-weighted row weights `u1` (length `l1`) mod `q`:
/// `u1[r * bits_per_elem + b] = (v1[r] * 2^b) mod q`, padded with zeros.
pub fn expand_u1(v1: &[u64], bits_per_elem: usize, l1: usize, q: u64) -> Vec<u64> {
    let mut u1 = vec![0u64; l1];
    if bits_per_elem == 0 || v1.is_empty() {
        return u1;
    }
    let active = v1.len() * bits_per_elem;
    let q128 = q as u128;
    for (&vr, dst) in v1
        .iter()
        .zip(u1[..active].chunks_exact_mut(bits_per_elem))
    {
        let mut u = if vr < q { vr } else { vr % q };
        dst[0] = u;
        for slot in &mut dst[1..bits_per_elem] {
            let doubled = (u as u128) << 1;
            u = if doubled >= q128 {
                (doubled - q128) as u64
            } else {
                doubled as u64
            };
            *slot = u;
        }
    }
    u1
}

/// Fill caller-provided `y` buffer with `y[i] = g^{u1[i]}` (length `l1`),
/// reusing existing capacity across claims.
fn fill_y_from_v1(v1: &[u64], bits_per_elem: usize, l1: usize, q: u64, y: &mut Vec<F>) {
    if bits_per_elem == 0 || v1.is_empty() {
        if y.len() != l1 {
            y.clear();
            y.resize(l1, F::one());
        } else {
            y.fill(F::one());
        }
        return;
    }
    let active = v1.len() * bits_per_elem;
    if y.len() != l1 {
        y.clear();
        y.resize(l1, F::one());
    } else {
        y[active..l1].fill(F::one());
    }
    let q128 = q as u128;
    // Exact because `ord(g) = 2^128 - 1 = u128::MAX`, so `g^{u128::MAX - q} = g^{-q}`.
    let g_neg_q = pow_g(u128::MAX - q128);

    let fill_row = |(&vr, dst): (&u64, &mut [F])| {
        let mut u = if vr < q { vr } else { vr % q };
        if u == 0 {
            dst.fill(F::one());
            return;
        }
        let mut cur_y = pow_g(u as u128);
        dst[0] = cur_y;
        for slot in &mut dst[1..bits_per_elem] {
            let doubled = (u as u128) << 1;
            if doubled >= q128 {
                u = (doubled - q128) as u64;
                cur_y = cur_y.square().mul(&g_neg_q);
            } else {
                u = doubled as u64;
                cur_y = cur_y.square();
            }
            *slot = cur_y;
        }
    };

    #[cfg(feature = "parallel")]
    if v1.len() >= 64 {
        v1.par_iter()
            .zip(y[..active].par_chunks_exact_mut(bits_per_elem))
            .for_each(fill_row);
        return;
    }
    for pair in v1.iter().zip(y[..active].chunks_exact_mut(bits_per_elem)) {
        fill_row(pair);
    }
}

/// Expand `v1` (length `rows_f`) directly into `y[i] = g^{u1[i]}` (length `l1`),
/// computing `pow_g` only once per element of `v1` and advancing bit planes via
/// squaring (with one multiply by `g^{-q}` on wrap modulo `q`).
///
/// Trailing rows `v1.len() * bits_per_elem .. l1` stay `F::one()` (`g^0`).
pub fn expand_y_from_v1(v1: &[u64], bits_per_elem: usize, l1: usize, q: u64) -> Vec<F> {
    let mut y = Vec::with_capacity(l1);
    fill_y_from_v1(v1, bits_per_elem, l1, q, &mut y);
    y
}

/// Fill caller-provided `(u1, y)` buffers of length `l1` in a single pass,
/// reusing existing capacity across claims.
fn fill_u1_and_y_from_v1(
    v1: &[u64],
    bits_per_elem: usize,
    l1: usize,
    q: u64,
    u1: &mut Vec<u64>,
    y: &mut Vec<F>,
) {
    if bits_per_elem == 0 || v1.is_empty() {
        if u1.len() != l1 {
            u1.clear();
            u1.resize(l1, 0);
        } else {
            u1.fill(0);
        }
        if y.len() != l1 {
            y.clear();
            y.resize(l1, F::one());
        } else {
            y.fill(F::one());
        }
        return;
    }
    let active = v1.len() * bits_per_elem;
    if u1.len() != l1 {
        u1.clear();
        u1.resize(l1, 0);
    } else {
        u1[active..l1].fill(0);
    }
    if y.len() != l1 {
        y.clear();
        y.resize(l1, F::one());
    } else {
        y[active..l1].fill(F::one());
    }
    let q128 = q as u128;
    // Exact because `ord(g) = 2^128 - 1 = u128::MAX`, so `g^{u128::MAX - q} = g^{-q}`.
    let g_neg_q = pow_g(u128::MAX - q128);

    let fill_row = |(&vr, (dst_u, dst_y)): (&u64, (&mut [u64], &mut [F]))| {
        let mut u = if vr < q { vr } else { vr % q };
        if u == 0 {
            dst_u.fill(0);
            dst_y.fill(F::one());
            return;
        }
        let mut cur_y = pow_g(u as u128);
        dst_u[0] = u;
        dst_y[0] = cur_y;
        for (slot_u, slot_y) in dst_u[1..bits_per_elem]
            .iter_mut()
            .zip(&mut dst_y[1..bits_per_elem])
        {
            let doubled = (u as u128) << 1;
            if doubled >= q128 {
                u = (doubled - q128) as u64;
                cur_y = cur_y.square().mul(&g_neg_q);
            } else {
                u = doubled as u64;
                cur_y = cur_y.square();
            }
            *slot_u = u;
            *slot_y = cur_y;
        }
    };

    #[cfg(feature = "parallel")]
    if v1.len() >= 64 {
        v1.par_iter()
            .zip(
                u1[..active]
                    .par_chunks_exact_mut(bits_per_elem)
                    .zip(y[..active].par_chunks_exact_mut(bits_per_elem)),
            )
            .for_each(fill_row);
        return;
    }
    for pair in v1.iter().zip(
        u1[..active]
            .chunks_exact_mut(bits_per_elem)
            .zip(y[..active].chunks_exact_mut(bits_per_elem)),
    ) {
        fill_row(pair);
    }
}

/// Expand `v1` (length `rows_f`) into both `(u1, y)` of length `l1` in a single pass,
/// where `u1[r * bits_per_elem + b] = (v1[r] * 2^b) mod q` and `y[i] = g^{u1[i]}`.
///
/// Trailing rows `v1.len() * bits_per_elem .. l1` stay `0` in `u1` and `F::one()` in `y`.
pub fn expand_u1_and_y_from_v1(
    v1: &[u64],
    bits_per_elem: usize,
    l1: usize,
    q: u64,
) -> (Vec<u64>, Vec<F>) {
    let mut u1 = Vec::with_capacity(l1);
    let mut y = Vec::with_capacity(l1);
    fill_u1_and_y_from_v1(v1, bits_per_elem, l1, q, &mut u1, &mut y);
    (u1, y)
}

fn effective_grind_bits(policy: AdmissionPolicy, grind_bits: u32) -> u32 {
    match policy {
        AdmissionPolicy::Release128 => grind_bits / 2,
        AdmissionPolicy::Release100 | AdmissionPolicy::Experimental => grind_bits,
    }
}

pub(crate) fn select_queries_for_rate(
    policy: AdmissionPolicy,
    grind_bits: u32,
    log_inv_rate: usize,
) -> Result<usize, BitzError> {
    if !(1..=4).contains(&log_inv_rate) {
        return Err(BitzError::InvalidParams(format!(
            "log_inv_rate {log_inv_rate} must be in 1..=4"
        )));
    }
    let target = match policy {
        AdmissionPolicy::Release128 => 128.0,
        AdmissionPolicy::Release100 => 101.0,
        AdmissionPolicy::Experimental => 80.0,
    };
    let eff_grind = effective_grind_bits(policy, grind_bits);
    let q = queries_for_bits_udr_grinded(log_inv_rate, target, eff_grind)
        .ok_or_else(|| BitzError::InvalidParams("cannot satisfy security target with grind_bits".into()))?;
    Ok(q.max(1))
}

#[cfg(test)]
fn select_queries(policy: AdmissionPolicy, grind_bits: u32) -> Result<usize, BitzError> {
    select_queries_for_rate(policy, grind_bits, LOG_INV_RATE)
}

pub(crate) fn validate_prime_no_overflow(q: u64, l1: usize) -> Result<(), BitzError> {
    if !is_prime_u64(q) {
        return Err(BitzError::InvalidParams(format!("modulus q={q} must be prime")));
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

fn absorb_claim_params_with_buf(
    fs: &mut FiatShamir,
    q: u64,
    mu: u64,
    v1: &[u64],
    v2: &[u64],
    buf: &mut Vec<u8>,
) {
    let needed = 16 + (v1.len() + v2.len()) * 8;
    buf.clear();
    if buf.capacity() < needed {
        buf.reserve(needed - buf.capacity());
    }
    buf.extend_from_slice(&q.to_le_bytes());
    let mu_r = if mu < q { mu } else { mu % q };
    buf.extend_from_slice(&mu_r.to_le_bytes());
    for &x in v1 {
        let xr = if x < q { x } else { x % q };
        buf.extend_from_slice(&xr.to_le_bytes());
    }
    for &x in v2 {
        let xr = if x < q { x } else { x % q };
        buf.extend_from_slice(&xr.to_le_bytes());
    }
    fs.absorb_bytes(b"bitz-claim-params", buf);
}

#[cfg(feature = "webgpu")]
pub(crate) fn absorb_claim_params(fs: &mut FiatShamir, q: u64, mu: u64, v1: &[u64], v2: &[u64]) {
    let mut buf = Vec::with_capacity(16 + (v1.len() + v2.len()) * 8);
    absorb_claim_params_with_buf(fs, q, mu, v1, v2, &mut buf);
}

/// BitZ polynomial commitment prover/verifier backed by Ligerito over `GF(2^128)`.
pub struct BitzPcs;

impl BitzPcs {
    /// Commit to `f` (`rows_f x l2` `B`-bit integers) via Ligerito **FIRST** using a configurable
    /// code rate `2^-log_inv_rate` (`log_inv_rate in 1..=4`), absorb the Merkle `root`, invoke
    /// `make_claims(bits, fs, root)`, and close all claims in **1 single `GrindedLigeritoProof`**.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_hybrid_claims_with_rate<S, A>(
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        log_inv_rate: usize,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        let (proof, aux, _) = Self::prove_post_commit_hybrid_claims_with_rate_timed(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            log_inv_rate,
            make_claims,
        )?;
        Ok((proof, aux))
    }

    /// Like [`Self::prove_post_commit_hybrid_claims_with_rate`], also returning structured
    /// per-phase wall-clock timings ([`BitzPcsTimings`]).
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_hybrid_claims_with_rate_timed<S, A>(
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        log_inv_rate: usize,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A, BitzPcsTimings), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        if !(1..=4).contains(&log_inv_rate) {
            return Err(BitzError::InvalidParams(format!(
                "log_inv_rate {log_inv_rate} must be in 1..=4"
            )));
        }
        let (r1, log_poly) = select_layout(rows_f, bits_per_elem, l2)?;
        let l1 = 1usize << r1;
        let r2 = l2.trailing_zeros() as usize;

        let t_bitify_pack = Timer::now();
        let p = prof::start("bitify");
        let bits = bitify_matrix(f, rows_f, l2, bits_per_elem, l1)?;
        drop(p);
        let p = prof::start("pack bits");
        let poly = pack_bits_matrix(&bits, l1, l2, 1usize << log_poly);
        drop(p);
        let bitify_pack_ms = t_bitify_pack.elapsed_ms();

        let queries = select_queries_for_rate(policy, grind_bits, log_inv_rate)?;
        let vcfg = verifier_config_narrow_with_rate(log_poly, log_inv_rate, queries);
        admit(&vcfg, grind_bits, policy)
            .map_err(|e| BitzError::InvalidParams(format!("cm1 rejected by policy: {e:?}")))?;
        let pcfg = prover_config_narrow_with_rate::<T, F>(log_poly, log_inv_rate, queries);

        let mut fs = FiatShamir::new_sha256(0);
        fs.absorb_bytes(b"ligerito-bitz-post-commit-v2", context);
        let mut shape = [0u8; 13];
        shape[0] = bits_per_elem as u8;
        shape[1] = r1 as u8;
        shape[2] = r2 as u8;
        shape[3] = log_poly as u8;
        shape[4] = log_inv_rate as u8;
        shape[5..13].copy_from_slice(&(rows_f as u64).to_le_bytes());
        fs.absorb_bytes(b"bitz-shape", &shape);

        let _p_core = prof::start("ligerito prove (commit+sumcheck+open+claims)");
        let t_commit = Timer::now();
        let (pcs, (openings, aux, commit_ms, make_claims_ms, gkr_and_ring_switch_ms, t_open_start)) =
            prove_grinded_with_post_commit_linear_claims(
                &pcfg,
                &poly,
                fs,
                grind_bits,
                |fs, root| {
                    let commit_ms = t_commit.elapsed_ms();
                    fs.absorb_bytes(b"bitz-root", root);
                    let t_mc = Timer::now();
                    let p_mc = prof::start("make_claims (caller closure)");
                    let (claims, extra_claims, aux) = make_claims(&bits, fs, root)
                        .map_err(|e| ligerito::LigeritoError::InvalidConfig(format!("make_claims: {e}")))?;
                    drop(p_mc);
                    let make_claims_ms = t_mc.elapsed_ms();
                    if claims.is_empty() && extra_claims.is_empty() {
                        return Err(ligerito::LigeritoError::InvalidProof);
                    }
                    let t_gkr = Timer::now();

                let nib16 = if !claims.is_empty() && l1 >= 16 && r1 >= 4 {
                    let _p = prof::start("claim: build_nibbles_16");
                    Some(build_nibbles_16(&bits, l1, l2))
                } else {
                    None
                };

                let mut lin_claims: Vec<LinearClaim<F>> =
                    Vec::with_capacity(claims.len() + extra_claims.len());
                let mut openings: Vec<BitzClaimOpening> = Vec::with_capacity(claims.len());
                let mut mu_buf = Vec::with_capacity(if claims.is_empty() { 0 } else { l2 * 16 });
                let mut g_mu_buf: Vec<F> = Vec::with_capacity(if claims.is_empty() { 0 } else { l2 });
                let mut u1_buf: Vec<u64> = Vec::with_capacity(if claims.is_empty() { 0 } else { l1 });
                let mut y_buf: Vec<F> = Vec::with_capacity(if claims.is_empty() { 0 } else { l1 });
                let mut claim_params_buf: Vec<u8> = Vec::with_capacity(if claims.is_empty() {
                    0
                } else {
                    16 + (rows_f + l2) * 8
                });
                let active_rows = rows_f * bits_per_elem;

                for cl in &claims {
                    if cl.v1.len() != rows_f || cl.v2.len() != l2 {
                        return Err(ligerito::LigeritoError::InvalidProof);
                    }
                    if validate_prime_no_overflow(cl.q, l1).is_err() {
                        return Err(ligerito::LigeritoError::InvalidProof);
                    }
                    absorb_claim_params_with_buf(
                        fs,
                        cl.q,
                        cl.mu,
                        &cl.v1,
                        &cl.v2,
                        &mut claim_params_buf,
                    );

                    let p = prof::start("claim: expand_u1_and_y");
                    fill_u1_and_y_from_v1(&cl.v1, bits_per_elem, l1, cl.q, &mut u1_buf, &mut y_buf);
                    drop(p);

                    let fm = FastMod64::new(cl.q);
                    let mut col_mu = vec![0u128; l2];
                    g_mu_buf.resize(l2, F::zero());
                    mu_buf.resize(l2 * 16, 0);

                    let p = prof::start("claim: col_mu fold");
                    #[cfg(feature = "parallel")]
                    let check_mu = if l2 >= 128 && active_rows * l2 >= 8192 {
                        // Column-chunked fused path: zero per-thread Vec<u128> allocations and zero
                        // reduction Vecs. Each worker folds a cache-friendly column slab directly
                        // into `col_mu`, then immediately computes `check_mu`, `g_mu`, and
                        // serialized `mu_buf` while the slab is still hot in L1.
                        let chunk_cols = 64usize;
                        let check_mu = col_mu
                            .par_chunks_mut(chunk_cols)
                            .zip(g_mu_buf.par_chunks_mut(chunk_cols))
                            .zip(mu_buf.par_chunks_mut(chunk_cols * 16))
                            .zip(cl.v2.par_chunks(chunk_cols))
                            .enumerate()
                            .map(|(chunk_idx, (((mu_chunk, g_chunk), bytes_chunk), v2_chunk))| {
                                let c0 = chunk_idx * chunk_cols;
                                let cw = mu_chunk.len();
                                for (&ui, row_full) in u1_buf[..active_rows]
                                    .iter()
                                    .zip(bits[..active_rows * l2].chunks_exact(l2))
                                {
                                    if ui != 0 {
                                        let row = &row_full[c0..c0 + cw];
                                        for (a, &b) in mu_chunk.iter_mut().zip(row) {
                                            let mask = 0u64.wrapping_sub((b & 1) as u64);
                                            *a += (ui & mask) as u128;
                                        }
                                    }
                                }
                                let mut local_check = 0u64;
                                for (((&m, g_out), byte_out), &v2j) in mu_chunk
                                    .iter()
                                    .zip(g_chunk.iter_mut())
                                    .zip(bytes_chunk.chunks_exact_mut(16))
                                    .zip(v2_chunk.iter())
                                {
                                    let s_mod = fm.reduce_u128(m);
                                    local_check =
                                        fm.add(local_check, fm.mul(s_mod, fm.reduce_u64(v2j)));
                                    *g_out = pow_g(m);
                                    byte_out.copy_from_slice(&m.to_le_bytes());
                                }
                                local_check
                            })
                            .reduce(|| 0u64, |a, b| fm.add(a, b));
                        drop(p);
                        check_mu
                    } else {
                        if active_rows * l2 >= 8192 {
                            col_mu = (0..active_rows)
                                .into_par_iter()
                                .fold(
                                    || vec![0u128; l2],
                                    |mut acc, i| {
                                        let ui = u1_buf[i];
                                        if ui != 0 {
                                            let row = &bits[i * l2..(i + 1) * l2];
                                            for (a, &b) in acc.iter_mut().zip(row) {
                                                let mask = 0u64.wrapping_sub((b & 1) as u64);
                                                *a += (ui & mask) as u128;
                                            }
                                        }
                                        acc
                                    },
                                )
                                .reduce(
                                    || vec![0u128; l2],
                                    |mut a, b| {
                                        for (dst, src) in a.iter_mut().zip(b) {
                                            *dst += src;
                                        }
                                        a
                                    },
                                );
                        } else {
                            for (&ui, row) in u1_buf[..active_rows]
                                .iter()
                                .zip(bits[..active_rows * l2].chunks_exact(l2))
                            {
                                if ui != 0 {
                                    for (a, &b) in col_mu.iter_mut().zip(row) {
                                        let mask = 0u64.wrapping_sub((b & 1) as u64);
                                        *a += (ui & mask) as u128;
                                    }
                                }
                            }
                        }
                        drop(p);
                        let _p_g = prof::start("claim: check_mu + pow_g(col_mu)");
                        let mut local_check = 0u64;
                        for (((&m, g_out), byte_out), &v2j) in col_mu
                            .iter()
                            .zip(g_mu_buf.iter_mut())
                            .zip(mu_buf.chunks_exact_mut(16))
                            .zip(cl.v2.iter())
                        {
                            let s_mod = fm.reduce_u128(m);
                            local_check = fm.add(local_check, fm.mul(s_mod, fm.reduce_u64(v2j)));
                            *g_out = pow_g(m);
                            byte_out.copy_from_slice(&m.to_le_bytes());
                        }
                        local_check
                    };
                    #[cfg(not(feature = "parallel"))]
                    let check_mu = {
                        for (&ui, row) in u1_buf[..active_rows]
                            .iter()
                            .zip(bits[..active_rows * l2].chunks_exact(l2))
                        {
                            if ui != 0 {
                                for (a, &b) in col_mu.iter_mut().zip(row) {
                                    let mask = 0u64.wrapping_sub((b & 1) as u64);
                                    *a += (ui & mask) as u128;
                                }
                            }
                        }
                        drop(p);
                        let _p_g = prof::start("claim: check_mu + pow_g(col_mu)");
                        let mut local_check = 0u64;
                        for (((&m, g_out), byte_out), &v2j) in col_mu
                            .iter()
                            .zip(g_mu_buf.iter_mut())
                            .zip(mu_buf.chunks_exact_mut(16))
                            .zip(cl.v2.iter())
                        {
                            let s_mod = fm.reduce_u128(m);
                            local_check = fm.add(local_check, fm.mul(s_mod, fm.reduce_u64(v2j)));
                            *g_out = pow_g(m);
                            byte_out.copy_from_slice(&m.to_le_bytes());
                        }
                        local_check
                    };

                    if check_mu != fm.reduce_u64(cl.mu) {
                        return Err(ligerito::LigeritoError::InvalidProof);
                    }
                    fs.absorb_bytes(b"bitz-col-mu", &mu_buf);

                    let p = prof::start("claim: batched grand product (gkr)");
                    let (gkr_proof, red) = prove_batched_grand_product_with_nibbles(
                        &bits,
                        &y_buf,
                        &g_mu_buf,
                        r1,
                        r2,
                        nib16.as_deref(),
                        fs,
                    );

                    drop(p);
                    let p = prof::start("claim: ring_switch_claim");
                    let alpha = challenge(fs);
                    let gamma = challenge(fs);
                    let lin = ring_switch_claim(&red.z, &red.col_claims, l1, l2, alpha, gamma);
                    drop(p);
                    fs.absorb_bytes(b"bitz-rs-val", &val(lin.value).to_le_bytes());
                    lin_claims.push(lin);
                    openings.push(BitzClaimOpening {
                        col_mu,
                        gkr: gkr_proof,
                    });
                }
                lin_claims.extend(extra_claims);
                let gkr_and_ring_switch_ms = t_gkr.elapsed_ms();
                let t_open_start = Timer::now();

                Ok((
                    lin_claims,
                    (openings, aux, commit_ms, make_claims_ms, gkr_and_ring_switch_ms, t_open_start),
                ))
            },
        )
        .map_err(|e| BitzError::PcsError(format!("{e:?}")))?;

        let ligerito_open_ms = t_open_start.elapsed_ms();
        let timings = BitzPcsTimings {
            bitify_pack_ms,
            commit_ms,
            make_claims_ms,
            gkr_and_ring_switch_ms,
            ligerito_open_ms,
        };

        Ok((
            BitzMultiClaimProof {
                bits_per_elem,
                rows_f,
                l2,
                r1,
                r2,
                log_poly,
                log_inv_rate: log_inv_rate as u8,
                queries: queries as u32,
                grind_bits,
                openings,
                pcs,
            },
            aux,
            timings,
        ))
    }

    /// Commit to `f` (`rows_f x l2` `B`-bit integers) via Ligerito (rate `1/8`) **FIRST**,
    /// absorb the Merkle `root`, invoke `make_claims(bits, fs, root)`, and close all claims in
    /// **1 single `GrindedLigeritoProof`**.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_hybrid_claims<S, A>(
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(
            &[u8],
            &mut FiatShamir,
            &[u8; 32],
        ) -> Result<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>, A), BitzError>,
    {
        Self::prove_post_commit_hybrid_claims_with_rate(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            LOG_INV_RATE,
            make_claims,
        )
    }

    /// Commit to `f` (`rows_f x l2` `B`-bit integers) via Ligerito **FIRST**, absorb the Merkle
    /// `root` into Fiat-Shamir, invoke `make_claims(fs, root)` to sample fingerprinting primes
    /// `(q_1, ..., q_k)` or evaluation points `alpha_i` **strictly post-commit**, and open all `k`
    /// resulting claims in **1 single `GrindedLigeritoProof`**.
    #[allow(clippy::too_many_arguments)]
    pub fn prove_post_commit_claims<S, A>(
        f: &[u64],
        rows_f: usize,
        l2: usize,
        bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        grind_bits: u32,
        make_claims: S,
    ) -> Result<(BitzMultiClaimProof, A), BitzError>
    where
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> Result<(Vec<PostCommitClaim>, A), BitzError>,
    {
        Self::prove_post_commit_hybrid_claims(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            |_bits, fs, root| {
                let (claims, aux) = make_claims(fs, root)?;
                Ok((claims, Vec::new(), aux))
            },
        )
    }

    /// Verify a hybrid [`BitzMultiClaimProof`] with explicit `expected_log_inv_rate` (`1..=4`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_post_commit_hybrid_claims_with_rate<S>(
        proof: &BitzMultiClaimProof,
        expected_rows_f: usize,
        expected_l2: usize,
        expected_bits_per_elem: usize,
        expected_log_inv_rate: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        recover_claims: S,
    ) -> Result<bool, BitzError>
    where
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> Option<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>)>,
    {
        if !(1..=4).contains(&expected_log_inv_rate)
            || proof.log_inv_rate as usize != expected_log_inv_rate
            || proof.rows_f != expected_rows_f
            || proof.l2 != expected_l2
            || proof.bits_per_elem != expected_bits_per_elem
        {
            return Ok(false);
        }
        let Ok((expected_r1, expected_log)) =
            select_layout(proof.rows_f, proof.bits_per_elem, proof.l2)
        else {
            return Ok(false);
        };
        if proof.r1 != expected_r1
            || proof.r2 != (proof.l2.trailing_zeros() as usize)
            || proof.log_poly != expected_log
            || proof.pcs.grind_bits != proof.grind_bits
        {
            return Ok(false);
        }
        let l1 = 1usize << proof.r1;
        let vcfg = verifier_config_narrow_with_rate(
            proof.log_poly,
            expected_log_inv_rate,
            proof.queries as usize,
        );
        if admit(&vcfg, proof.grind_bits, policy).is_err() {
            return Ok(false);
        }

        let mut fs = FiatShamir::new_sha256(0);
        fs.absorb_bytes(b"ligerito-bitz-post-commit-v2", context);
        let mut shape = [0u8; 13];
        shape[0] = proof.bits_per_elem as u8;
        shape[1] = proof.r1 as u8;
        shape[2] = proof.r2 as u8;
        shape[3] = proof.log_poly as u8;
        shape[4] = proof.log_inv_rate;
        shape[5..13].copy_from_slice(&(proof.rows_f as u64).to_le_bytes());
        fs.absorb_bytes(b"bitz-shape", &shape);

        let ok = verify_grinded_with_post_commit_linear_claims(
            &vcfg,
            &proof.pcs,
            fs,
            policy,
            |fs, root| {
                fs.absorb_bytes(b"bitz-root", root);
                let (claims, extra_claims) = recover_claims(fs, root)?;
                if claims.len() != proof.openings.len()
                    || (claims.is_empty() && extra_claims.is_empty())
                {
                    return None;
                }
                let mut lin_claims = Vec::with_capacity(claims.len() + extra_claims.len());
                let mut mu_buf =
                    Vec::with_capacity(if claims.is_empty() { 0 } else { proof.l2 * 16 });
                let mut g_mu_buf: Vec<F> =
                    Vec::with_capacity(if claims.is_empty() { 0 } else { proof.l2 });
                let mut y_buf: Vec<F> =
                    Vec::with_capacity(if claims.is_empty() { 0 } else { l1 });
                let mut claim_params_buf: Vec<u8> = Vec::with_capacity(if claims.is_empty() {
                    0
                } else {
                    16 + (proof.rows_f + proof.l2) * 8
                });
                for (cl, op) in claims.iter().zip(&proof.openings) {
                    if cl.v1.len() != proof.rows_f
                        || cl.v2.len() != proof.l2
                        || op.col_mu.len() != proof.l2
                        || op.gkr.r1 != proof.r1
                        || op.gkr.r2 != proof.r2
                        || validate_prime_no_overflow(cl.q, l1).is_err()
                    {
                        return None;
                    }
                    let fm = FastMod64::new(cl.q);
                    let max_col_mu = ((cl.q - 1) as u128) * (l1 as u128);
                    mu_buf.resize(proof.l2 * 16, 0);
                    g_mu_buf.resize(proof.l2, F::zero());
                    #[cfg(feature = "parallel")]
                    let outer: u64 = if proof.l2 >= 128 {
                        const VERIFY_CHUNK: usize = 64;
                        op.col_mu
                            .par_chunks(VERIFY_CHUNK)
                            .zip(cl.v2.par_chunks(VERIFY_CHUNK))
                            .zip(g_mu_buf.par_chunks_mut(VERIFY_CHUNK))
                            .zip(mu_buf.par_chunks_mut(VERIFY_CHUNK * 16))
                            .try_fold(
                                || 0u64,
                                |mut local_outer, (((mu_c, v2_c), g_c), bytes_c)| {
                                    for (((&mj, &v2j), g_out), byte_out) in mu_c
                                        .iter()
                                        .zip(v2_c.iter())
                                        .zip(g_c.iter_mut())
                                        .zip(bytes_c.chunks_exact_mut(16))
                                    {
                                        if mj > max_col_mu {
                                            return None;
                                        }
                                        let mj_mod = fm.reduce_u128(mj);
                                        local_outer = fm.add(
                                            local_outer,
                                            fm.mul(mj_mod, fm.reduce_u64(v2j)),
                                        );
                                        *g_out = pow_g(mj);
                                        byte_out.copy_from_slice(&mj.to_le_bytes());
                                    }
                                    Some(local_outer)
                                },
                            )
                            .try_reduce(|| 0u64, |a, b| Some(fm.add(a, b)))?
                    } else {
                        let mut local_outer = 0u64;
                        for (((&mj, &v2j), g_out), byte_out) in op
                            .col_mu
                            .iter()
                            .zip(cl.v2.iter())
                            .zip(g_mu_buf.iter_mut())
                            .zip(mu_buf.chunks_exact_mut(16))
                        {
                            if mj > max_col_mu {
                                return None;
                            }
                            let mj_mod = fm.reduce_u128(mj);
                            local_outer =
                                fm.add(local_outer, fm.mul(mj_mod, fm.reduce_u64(v2j)));
                            *g_out = pow_g(mj);
                            byte_out.copy_from_slice(&mj.to_le_bytes());
                        }
                        local_outer
                    };
                    #[cfg(not(feature = "parallel"))]
                    let outer: u64 = {
                        let mut local_outer = 0u64;
                        for (((&mj, &v2j), g_out), byte_out) in op
                            .col_mu
                            .iter()
                            .zip(cl.v2.iter())
                            .zip(g_mu_buf.iter_mut())
                            .zip(mu_buf.chunks_exact_mut(16))
                        {
                            if mj > max_col_mu {
                                return None;
                            }
                            let mj_mod = fm.reduce_u128(mj);
                            local_outer =
                                fm.add(local_outer, fm.mul(mj_mod, fm.reduce_u64(v2j)));
                            *g_out = pow_g(mj);
                            byte_out.copy_from_slice(&mj.to_le_bytes());
                        }
                        local_outer
                    };
                    if outer != fm.reduce_u64(cl.mu) {
                        return None;
                    }
                    absorb_claim_params_with_buf(
                        fs,
                        cl.q,
                        cl.mu,
                        &cl.v1,
                        &cl.v2,
                        &mut claim_params_buf,
                    );

                    fill_y_from_v1(&cl.v1, proof.bits_per_elem, l1, cl.q, &mut y_buf);

                    fs.absorb_bytes(b"bitz-col-mu", &mu_buf);
                    let red = verify_batched_grand_product(&op.gkr, &y_buf, &g_mu_buf, fs)?;
                    let alpha = challenge(fs);
                    let gamma = challenge(fs);
                    let lin = ring_switch_claim(&red.z, &red.col_claims, l1, proof.l2, alpha, gamma);
                    fs.absorb_bytes(b"bitz-rs-val", &val(lin.value).to_le_bytes());
                    lin_claims.push(lin);
                }
                lin_claims.extend(extra_claims);
                Some(lin_claims)
            },
        );
        Ok(matches!(ok, Ok(true)))
    }

    /// Verify a hybrid [`BitzMultiClaimProof`] carrying both BitZ GKR tensor-IP openings and
    /// direct `GF(2^128)` [`LinearClaim`]s over the same `Pack32(bits(f))` commitment (rate `1/8`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_post_commit_hybrid_claims<S>(
        proof: &BitzMultiClaimProof,
        expected_rows_f: usize,
        expected_l2: usize,
        expected_bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        recover_claims: S,
    ) -> Result<bool, BitzError>
    where
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> Option<(Vec<PostCommitClaim>, Vec<LinearClaim<F>>)>,
    {
        Self::verify_post_commit_hybrid_claims_with_rate(
            proof,
            expected_rows_f,
            expected_l2,
            expected_bits_per_elem,
            LOG_INV_RATE,
            context,
            policy,
            recover_claims,
        )
    }

    /// Verify a [`BitzMultiClaimProof`] whose claim parameters are derived strictly post-commit.
    /// Callers MUST supply the expected witness shape `(expected_rows_f, expected_l2, expected_bits_per_elem)`
    /// so committed bit-width range checks cannot be relaxed by an untrusted proof header.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_post_commit_claims<S>(
        proof: &BitzMultiClaimProof,
        expected_rows_f: usize,
        expected_l2: usize,
        expected_bits_per_elem: usize,
        context: &[u8],
        policy: AdmissionPolicy,
        recover_claims: S,
    ) -> Result<bool, BitzError>
    where
        S: FnOnce(&mut FiatShamir, &[u8; 32]) -> Option<Vec<PostCommitClaim>>,
    {
        Self::verify_post_commit_hybrid_claims(
            proof,
            expected_rows_f,
            expected_l2,
            expected_bits_per_elem,
            context,
            policy,
            |fs, root| recover_claims(fs, root).map(|c| (c, Vec::new())),
        )
    }

    /// Prove a standalone tensor-IP claim `<f, v1 ⊗ v2> ≡ mu (mod q)` with `(v1, v2)` bound into
    /// Fiat-Shamir and `is_prime_u64(q)` strictly enforced.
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
        let (r1, _log_poly) = select_layout(rows_f, bits_per_elem, l2)?;
        let l1 = 1usize << r1;
        validate_prime_no_overflow(q, l1)?;
        let (multi, ()) = Self::prove_post_commit_claims(
            f,
            rows_f,
            l2,
            bits_per_elem,
            context,
            policy,
            grind_bits,
            |_fs, _root| {
                Ok((
                    vec![PostCommitClaim {
                        q,
                        v1: v1.to_vec(),
                        v2: v2.to_vec(),
                        mu,
                    }],
                    (),
                ))
            },
        )?;
        let op = multi.openings.into_iter().next().unwrap();
        Ok(BitzTensorIpProof {
            bits_per_elem: multi.bits_per_elem,
            rows_f: multi.rows_f,
            r1: multi.r1,
            r2: multi.r2,
            log_poly: multi.log_poly,
            log_inv_rate: multi.log_inv_rate,
            queries: multi.queries,
            grind_bits: multi.grind_bits,
            col_mu: op.col_mu,
            gkr: op.gkr,
            pcs: multi.pcs,
        })
    }

    /// Verify a standalone [`BitzTensorIpProof`] with `(v1, v2)` and expected bit-width bound into Fiat-Shamir.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_tensor_ip(
        proof: &BitzTensorIpProof,
        expected_bits_per_elem: usize,
        v1: &[u64],
        v2: &[u64],
        q: u64,
        mu: u64,
        context: &[u8],
        policy: AdmissionPolicy,
    ) -> Result<bool, BitzError> {
        let multi = BitzMultiClaimProof {
            bits_per_elem: proof.bits_per_elem,
            rows_f: proof.rows_f,
            l2: v2.len(),
            r1: proof.r1,
            r2: proof.r2,
            log_poly: proof.log_poly,
            log_inv_rate: proof.log_inv_rate,
            queries: proof.queries,
            grind_bits: proof.grind_bits,
            openings: vec![BitzClaimOpening {
                col_mu: proof.col_mu.clone(),
                gkr: proof.gkr.clone(),
            }],
            pcs: proof.pcs.clone(),
        };
        Self::verify_post_commit_claims(
            &multi,
            v1.len(),
            v2.len(),
            expected_bits_per_elem,
            context,
            policy,
            |_fs, _root| {
                Some(vec![PostCommitClaim {
                    q,
                    v1: v1.to_vec(),
                    v2: v2.to_vec(),
                    mu,
                }])
            },
        )
    }
}

/// Evaluate a polynomial `poly[0..N]` in `R_q` at `alpha mod q`.
pub fn eval_poly_mod(poly: &[u64], alpha: u64, q: u64) -> u64 {
    if q <= 1 {
        return 0;
    }
    let fm = FastMod64::new(q);
    let alpha_r = fm.reduce_u64(alpha);
    let mut acc = 0u64;
    for &c in poly.iter().rev() {
        acc = fm.add(fm.mul(acc, alpha_r), fm.reduce_u64(c));
    }
    acc
}

/// Negacyclic product `a(X) * b(X) mod (q, X^N + 1)` (used by PQ lattice examples/tests).
pub fn negacyclic_mul_mod(a: &[u64], b: &[u64], q: u64) -> Vec<u64> {
    let n = a.len();
    assert_eq!(n, b.len());
    if n == 0 || q <= 1 {
        return vec![0u64; n];
    }
    let fm = FastMod64::new(q);
    let mut out = vec![0u64; n];
    for (i, &ai_raw) in a.iter().enumerate() {
        let ai = fm.reduce_u64(ai_raw);
        if ai == 0 {
            continue;
        }
        let split = n - i;
        for (dst, &bj_raw) in out[i..].iter_mut().zip(&b[..split]) {
            let prod = fm.mul(ai, fm.reduce_u64(bj_raw));
            *dst = fm.add(*dst, prod);
        }
        for (dst, &bj_raw) in out[..i].iter_mut().zip(&b[split..]) {
            let prod = fm.mul(ai, fm.reduce_u64(bj_raw));
            *dst = fm.sub(*dst, prod);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release128_halves_grind_bits_for_queries_and_admission() {
        let q_halved = select_queries(AdmissionPolicy::Release128, 12).expect("q_halved");
        let q_unhalved =
            queries_for_bits_udr_grinded(LOG_INV_RATE, 128.0, 12).expect("q_unhalved");
        assert!(
            q_halved > q_unhalved,
            "Release128 must halve grind_bits (got q_halved={q_halved}, q_unhalved={q_unhalved})"
        );
        let vcfg_bad = verifier_config_narrow_with_rate(14, LOG_INV_RATE, q_unhalved);
        assert!(admit(&vcfg_bad, 12, AdmissionPolicy::Release128).is_err());
        let vcfg_ok = verifier_config_narrow_with_rate(14, LOG_INV_RATE, q_halved);
        assert!(admit(&vcfg_ok, 12, AdmissionPolicy::Release128).is_ok());
    }

    #[test]
    fn expand_y_from_v1_matches_expand_u1_and_pow_g() {
        let primes = [
            17u64,
            crate::prime::sample_prime_below(&[0x42u8; 32], 1u64 << 61),
            18_446_744_073_709_551_557u64, // 2^64 - 59
        ];
        // Test both sequential (< 64) and parallel (>= 64) paths with trailing padding rows.
        for &(rows_f, bits_per_elem) in &[(7usize, 32usize), (80usize, 16usize)] {
            let l1 = (rows_f * bits_per_elem).next_power_of_two() * 2;
            for &q in &primes {
                let mut v1 = Vec::with_capacity(rows_f);
                let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ q;
                for r in 0..rows_f {
                    let val = match r {
                        0 => 0,
                        1 => 1,
                        2 => q - 1,
                        3 => q,
                        4 => q.saturating_add(1),
                        5 => u64::MAX,
                        _ => {
                            s ^= s << 13;
                            s ^= s >> 7;
                            s ^= s << 17;
                            s
                        }
                    };
                    v1.push(val);
                }

                let expected_u1 = expand_u1(&v1, bits_per_elem, l1, q);
                let expected_y: Vec<F> = expected_u1.iter().map(|&u| pow_g(u as u128)).collect();

                let fast_y = expand_y_from_v1(&v1, bits_per_elem, l1, q);
                assert_eq!(fast_y, expected_y);

                let (fast_u1, fast_y2) = expand_u1_and_y_from_v1(&v1, bits_per_elem, l1, q);
                assert_eq!(fast_u1, expected_u1);
                assert_eq!(fast_y2, expected_y);
            }
        }
    }

    #[test]
    fn bitify_matrix_matches_scalar_reference_and_range_checks() {
        let mut s = 0x1234_5678_9abc_def0u64;
        // Cover both sequential (< 4096) and parallel (>= 4096) paths, non-byte-aligned bit widths,
        // non-tile-aligned l2, and zero-padded trailing rows.
        for &(rows_f, l2, bits_per_elem) in &[
            (3usize, 32usize, 1usize),
            (5, 64, 7),
            (7, 300, 13),
            (16, 512, 32),
            (4, 1024, 63),
        ] {
            let l1 = (rows_f * bits_per_elem).next_power_of_two() + 4;
            let mask = (1u64 << bits_per_elem) - 1;
            let mut f = Vec::with_capacity(rows_f * l2);
            for i in 0..rows_f * l2 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let v = match i {
                    0 => 0,
                    1 => 1,
                    2 => mask,
                    _ => s & mask,
                };
                f.push(v);
            }

            let got = bitify_matrix(&f, rows_f, l2, bits_per_elem, l1).expect("bitify_matrix");
            let mut expected = vec![0u8; l1 * l2];
            for r in 0..rows_f {
                for c in 0..l2 {
                    let v = f[r * l2 + c];
                    for b in 0..bits_per_elem {
                        expected[(r * bits_per_elem + b) * l2 + c] = ((v >> b) & 1) as u8;
                    }
                }
            }
            assert_eq!(got, expected, "mismatch for ({rows_f}, {l2}, {bits_per_elem})");

            // Range violation detection.
            let mut bad = f.clone();
            bad[rows_f * l2 - 1] = 1u64 << bits_per_elem;
            assert!(matches!(
                bitify_matrix(&bad, rows_f, l2, bits_per_elem, l1),
                Err(BitzError::RangeViolation { value, bits })
                    if value == (1u64 << bits_per_elem) && bits == bits_per_elem
            ));
        }
    }
}
