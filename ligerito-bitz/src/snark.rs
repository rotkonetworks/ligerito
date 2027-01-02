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
use crate::prime::{i128_to_mod, mod_inv, mod_mul, sample_prime_below, FastMod64};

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

fn eq_table_q_fast(r: &[u64], fm: &FastMod64) -> Vec<u64> {
    let n = 1usize << r.len();
    let mut t = vec![0u64; n];
    t[0] = 1;
    let mut cur = 1usize;
    for &rj_raw in r {
        let rj = fm.reduce_u64(rj_raw);
        let (lo, hi) = t[..2 * cur].split_at_mut(cur);
        for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
            let v = *l;
            let vr = fm.mul(v, rj);
            *l = fm.sub(v, vr);
            *h = vr;
        }
        cur *= 2;
    }
    t
}

fn eq_eval_q_fast(x: &[u64], y: &[u64], fm: &FastMod64) -> u64 {
    let mut acc = 1u64;
    for (&xi_raw, &yi_raw) in x.iter().zip(y.iter()) {
        let xi = fm.reduce_u64(xi_raw);
        let yi = fm.reduce_u64(yi_raw);
        let t1 = fm.mul(xi, yi);
        let t2 = fm.mul(fm.sub(1, xi), fm.sub(1, yi));
        acc = fm.mul(acc, fm.add(t1, t2));
    }
    acc
}

/// Precompute Lagrange denominators' inverses for interpolation points `[0, 1, 2, 3]` mod `q`:
/// `[-6, 2, -2, 6]^-1 mod q`, using a single `mod_inv` call instead of 4 per round.
fn precompute_deg3_invs(q: u64) -> [u64; 4] {
    let inv6 = mod_inv(6, q).expect("distinct interpolation points");
    let inv2 = mod_mul(3, inv6, q);
    let neg_inv6 = if inv6 == 0 { 0 } else { q - inv6 };
    let neg_inv2 = if inv2 == 0 { 0 } else { q - inv2 };
    [neg_inv6, inv2, neg_inv2, inv6]
}

#[inline(always)]
fn interp_deg3_q_with_invs(evals: &[u64; 4], r: u64, fm: &FastMod64, invs: &[u64; 4]) -> u64 {
    let r0 = fm.reduce_u64(r);
    let r1 = fm.sub(r0, 1 % fm.q);
    let r2 = fm.sub(r0, 2 % fm.q);
    let r3 = fm.sub(r0, 3 % fm.q);

    let r01 = fm.mul(r0, r1);
    let r23 = fm.mul(r2, r3);

    let l0 = fm.mul(fm.mul(r1, r23), invs[0]);
    let l1 = fm.mul(fm.mul(r0, r23), invs[1]);
    let l2 = fm.mul(fm.mul(r01, r3), invs[2]);
    let l3 = fm.mul(fm.mul(r01, r2), invs[3]);

    let s0 = fm.add(fm.mul(evals[0], l0), fm.mul(evals[1], l1));
    let s1 = fm.add(fm.mul(evals[2], l2), fm.mul(evals[3], l3));
    fm.add(s0, s1)
}

#[inline(always)]
fn fold_pair(a: u64, b: u64, r: u64, fm: &FastMod64) -> u64 {
    if a == b {
        a
    } else {
        fm.add(a, fm.mul(fm.sub(b, a), r))
    }
}

fn fold_q_into(src: &[u64], dst: &mut [u64], half: usize, r: u64, fm: &FastMod64) {
    #[cfg(feature = "parallel")]
    if half >= 2048 {
        dst[..half]
            .par_iter_mut()
            .zip(src[..2 * half].par_chunks_exact(2))
            .for_each(|(out, p)| {
                *out = fold_pair(p[0], p[1], r, fm);
            });
        return;
    }
    for (out, p) in dst[..half].iter_mut().zip(src[..2 * half].chunks_exact(2)) {
        *out = fold_pair(p[0], p[1], r, fm);
    }
}

#[inline(always)]
fn acc_mul_u128(acc: &mut u128, a: u64, b: u64, fm: &FastMod64) {
    let prod = (a as u128) * (b as u128);
    let (sum, ov) = acc.overflowing_add(prod);
    *acc = if ov {
        (fm.reduce_u128(*acc) as u128) + prod
    } else {
        sum
    };
}

#[inline(always)]
fn eval_poly_pair(
    a0: u64,
    a1: u64,
    b0: u64,
    b1: u64,
    c0: u64,
    c1: u64,
    fm: &FastMod64,
) -> [u64; 3] {
    let da = fm.sub(a1, a0);
    let db = fm.sub(b1, b0);
    let dc = fm.sub(c1, c0);
    if da == 0 && db == 0 {
        let ab = fm.mul(a0, b0);
        let p0 = fm.sub(ab, c0);
        if dc == 0 {
            [p0, p0, p0]
        } else {
            let c2 = fm.add(c1, dc);
            let c3 = fm.add(c2, dc);
            [p0, fm.sub(ab, c2), fm.sub(ab, c3)]
        }
    } else {
        let p0 = fm.sub(fm.mul(a0, b0), c0);
        let a2 = fm.add(a1, da);
        let b2 = fm.add(b1, db);
        let c2 = fm.add(c1, dc);
        let p2 = fm.sub(fm.mul(a2, b2), c2);
        let a3 = fm.add(a2, da);
        let b3 = fm.add(b2, db);
        let c3 = fm.add(c2, dc);
        let p3 = fm.sub(fm.mul(a3, b3), c3);
        [p0, p2, p3]
    }
}

#[derive(Clone, Copy)]
enum LcKind {
    Const,
    Pos1(usize),
    Neg1(usize),
    Gen1(usize, u64),
    Pos2(usize, usize),
    Pos1Neg1(usize, usize),
    Neg2(usize, usize),
    Pos1Gen1(usize, usize, u64),
    Neg1Gen1(usize, usize, u64),
    Gen2(usize, u64, usize, u64),
    UnitOnly,
    General,
}

/// Pre-compiled sparse linear combination for a single R1CS row, reused across all SIMD lanes.
/// Separates `+1` and `-1` (i.e. `q - 1`) unit terms from general coefficients and pre-selects
/// loop-free fast paths for 0-, 1-, and 2-term LCs.
struct CompiledLc {
    const_mod: u64,
    pos_unit: Vec<usize>,
    neg_unit: Vec<usize>,
    general: Vec<(usize, u64)>,
    kind: LcKind,
}

#[inline(always)]
fn i128_to_mod_fast(v: i128, q: u64) -> u64 {
    if v == 0 {
        0
    } else if v == 1 {
        1
    } else if v == -1 {
        q - 1
    } else if v > 0 && v < q as i128 {
        v as u64
    } else if v < 0 && v > -(q as i128) {
        q - ((-v) as u64)
    } else {
        i128_to_mod(v, q)
    }
}

impl CompiledLc {
    fn new() -> Self {
        Self {
            const_mod: 0,
            pos_unit: Vec::new(),
            neg_unit: Vec::new(),
            general: Vec::new(),
            kind: LcKind::Const,
        }
    }

    fn compile(&mut self, const_raw: i128, terms: &[(usize, i128)], l2: usize, q: u64) {
        self.const_mod = i128_to_mod_fast(const_raw, q);
        self.pos_unit.clear();
        self.neg_unit.clear();
        self.general.clear();
        let neg_one = q - 1;
        for &(v, k) in terms {
            let km = i128_to_mod_fast(k, q);
            if km == 0 {
                continue;
            }
            let base = v * l2;
            if km == 1 {
                self.pos_unit.push(base);
            } else if km == neg_one {
                self.neg_unit.push(base);
            } else {
                self.general.push((base, km));
            }
        }
        self.kind = match (
            self.pos_unit.as_slice(),
            self.neg_unit.as_slice(),
            self.general.as_slice(),
        ) {
            ([], [], []) => LcKind::Const,
            ([b0], [], []) => LcKind::Pos1(*b0),
            ([], [b0], []) => LcKind::Neg1(*b0),
            ([], [], [(b0, k0)]) => LcKind::Gen1(*b0, *k0),
            ([b0, b1], [], []) => LcKind::Pos2(*b0, *b1),
            ([bp], [bn], []) => LcKind::Pos1Neg1(*bp, *bn),
            ([], [b0, b1], []) => LcKind::Neg2(*b0, *b1),
            ([bp], [], [(bg, kg)]) => LcKind::Pos1Gen1(*bp, *bg, *kg),
            ([], [bn], [(bg, kg)]) => LcKind::Neg1Gen1(*bn, *bg, *kg),
            ([], [], [(b0, k0), (b1, k1)]) => LcKind::Gen2(*b0, *k0, *b1, *k1),
            (_, _, []) => LcKind::UnitOnly,
            _ => LcKind::General,
        };
    }

    #[inline(always)]
    fn eval(&self, f: &[u64], c: usize, fm: &FastMod64) -> u64 {
        match self.kind {
            LcKind::Const => self.const_mod,
            LcKind::Pos1(b0) => {
                let v0 = fm.reduce_u64(f[b0 + c]);
                if self.const_mod == 0 {
                    v0
                } else {
                    fm.add(self.const_mod, v0)
                }
            }
            LcKind::Neg1(b0) => {
                let v0 = fm.reduce_u64(f[b0 + c]);
                fm.sub(self.const_mod, v0)
            }
            LcKind::Gen1(b0, k0) => {
                let v0 = fm.reduce_u64(f[b0 + c]);
                let p0 = fm.mul(k0, v0);
                if self.const_mod == 0 {
                    p0
                } else {
                    fm.add(self.const_mod, p0)
                }
            }
            LcKind::Pos2(b0, b1) => {
                let v0 = fm.reduce_u64(f[b0 + c]);
                let v1 = fm.reduce_u64(f[b1 + c]);
                let s = fm.add(v0, v1);
                if self.const_mod == 0 {
                    s
                } else {
                    fm.add(self.const_mod, s)
                }
            }
            LcKind::Pos1Neg1(bp, bn) => {
                let vp = fm.reduce_u64(f[bp + c]);
                let vn = fm.reduce_u64(f[bn + c]);
                if self.const_mod == 0 {
                    fm.sub(vp, vn)
                } else {
                    fm.sub(fm.add(self.const_mod, vp), vn)
                }
            }
            LcKind::Neg2(b0, b1) => {
                let v0 = fm.reduce_u64(f[b0 + c]);
                let v1 = fm.reduce_u64(f[b1 + c]);
                fm.sub(fm.sub(self.const_mod, v0), v1)
            }
            LcKind::Pos1Gen1(bp, bg, kg) => {
                let vp = fm.reduce_u64(f[bp + c]);
                let vg = fm.reduce_u64(f[bg + c]);
                let s = fm.add(vp, fm.mul(kg, vg));
                if self.const_mod == 0 {
                    s
                } else {
                    fm.add(self.const_mod, s)
                }
            }
            LcKind::Neg1Gen1(bn, bg, kg) => {
                let vn = fm.reduce_u64(f[bn + c]);
                let vg = fm.reduce_u64(f[bg + c]);
                let s = fm.sub(fm.mul(kg, vg), vn);
                if self.const_mod == 0 {
                    s
                } else {
                    fm.add(self.const_mod, s)
                }
            }
            LcKind::Gen2(b0, k0, b1, k1) => {
                let v0 = fm.reduce_u64(f[b0 + c]);
                let v1 = fm.reduce_u64(f[b1 + c]);
                if fm.q <= (1u64 << 62) {
                    let acc = (self.const_mod as u128)
                        + (k0 as u128) * (v0 as u128)
                        + (k1 as u128) * (v1 as u128);
                    fm.reduce_u128(acc)
                } else {
                    let s = fm.add(fm.mul(k0, v0), fm.mul(k1, v1));
                    if self.const_mod == 0 {
                        s
                    } else {
                        fm.add(self.const_mod, s)
                    }
                }
            }
            LcKind::UnitOnly => {
                let mut pos_acc = self.const_mod as u128;
                for &base in &self.pos_unit {
                    pos_acc += fm.reduce_u64(f[base + c]) as u128;
                }
                let pos = fm.reduce_u128(pos_acc);
                if self.neg_unit.is_empty() {
                    pos
                } else {
                    let mut neg_acc = 0u128;
                    for &base in &self.neg_unit {
                        neg_acc += fm.reduce_u64(f[base + c]) as u128;
                    }
                    fm.sub(pos, fm.reduce_u128(neg_acc))
                }
            }
            LcKind::General => {
                let mut acc = self.const_mod as u128;
                for &base in &self.pos_unit {
                    acc += fm.reduce_u64(f[base + c]) as u128;
                }
                if fm.q <= (1u64 << 62) {
                    if self.pos_unit.len() > 1024 {
                        acc = fm.reduce_u128(acc) as u128;
                    }
                    // For q <= 2^62, each product is < 2^124, so up to 15 products plus
                    // <= 1025 terms < 2^62 cannot overflow u128 (< 16 * 2^124 = 2^128).
                    if self.general.len() <= 15 {
                        for &(base, coeff) in &self.general {
                            let fv = fm.reduce_u64(f[base + c]);
                            acc += (coeff as u128) * (fv as u128);
                        }
                    } else {
                        for chunk in self.general.chunks(15) {
                            for &(base, coeff) in chunk {
                                let fv = fm.reduce_u64(f[base + c]);
                                acc += (coeff as u128) * (fv as u128);
                            }
                            acc = fm.reduce_u128(acc) as u128;
                        }
                    }
                } else {
                    for &(base, coeff) in &self.general {
                        let fv = fm.reduce_u64(f[base + c]);
                        acc_mul_u128(&mut acc, coeff, fv, fm);
                    }
                }
                let pos = fm.reduce_u128(acc);
                if self.neg_unit.is_empty() {
                    pos
                } else {
                    let mut neg_acc = 0u128;
                    for &base in &self.neg_unit {
                        neg_acc += fm.reduce_u64(f[base + c]) as u128;
                    }
                    fm.sub(pos, fm.reduce_u128(neg_acc))
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fuse_lane_row(
    az_i: &[u64],
    bz_i: &[u64],
    cz_i: &[u64],
    az_o: &mut [u64],
    bz_o: &mut [u64],
    cz_o: &mut [u64],
    er: u64,
    prev_r: u64,
    eq_lane: &[u64],
    e2_lane: &[u64],
    e3_lane: &[u64],
    fm: &FastMod64,
) -> [u64; 3] {
    let cur_l = az_o.len();
    if er == 0 {
        for (((ao, bo), co), ((ap, bp), cp)) in az_o
            .iter_mut()
            .zip(bz_o.iter_mut())
            .zip(cz_o.iter_mut())
            .zip(
                az_i.chunks_exact(2)
                    .zip(bz_i.chunks_exact(2))
                    .zip(cz_i.chunks_exact(2)),
            )
        {
            *ao = fold_pair(ap[0], ap[1], prev_r, fm);
            *bo = fold_pair(bp[0], bp[1], prev_r, fm);
            *co = fold_pair(cp[0], cp[1], prev_r, fm);
        }
        return [0u64; 3];
    }
    let half_l = cur_l / 2;
    let mut s0 = 0u128;
    let mut s2 = 0u128;
    let mut s3 = 0u128;
    for (((ao, bo), co), (((((ap, bp), cp), el), &e2), &e3)) in az_o
        .chunks_exact_mut(2)
        .zip(bz_o.chunks_exact_mut(2))
        .zip(cz_o.chunks_exact_mut(2))
        .zip(
            az_i.chunks_exact(4)
                .zip(bz_i.chunks_exact(4))
                .zip(cz_i.chunks_exact(4))
                .zip(eq_lane[..cur_l].chunks_exact(2))
                .zip(e2_lane[..half_l].iter())
                .zip(e3_lane[..half_l].iter()),
        )
    {
        let a0 = fold_pair(ap[0], ap[1], prev_r, fm);
        let a1 = fold_pair(ap[2], ap[3], prev_r, fm);
        let b0 = fold_pair(bp[0], bp[1], prev_r, fm);
        let b1 = fold_pair(bp[2], bp[3], prev_r, fm);
        let c0 = fold_pair(cp[0], cp[1], prev_r, fm);
        let c1 = fold_pair(cp[2], cp[3], prev_r, fm);
        ao[0] = a0;
        ao[1] = a1;
        bo[0] = b0;
        bo[1] = b1;
        co[0] = c0;
        co[1] = c1;
        let [p0, p2, p3] = eval_poly_pair(a0, a1, b0, b1, c0, c1, fm);
        if p0 != 0 {
            acc_mul_u128(&mut s0, el[0], p0, fm);
        }
        if p2 != 0 {
            acc_mul_u128(&mut s2, e2, p2, fm);
        }
        if p3 != 0 {
            acc_mul_u128(&mut s3, e3, p3, fm);
        }
    }
    [
        fm.mul(er, fm.reduce_u128(s0)),
        fm.mul(er, fm.reduce_u128(s2)),
        fm.mul(er, fm.reduce_u128(s3)),
    ]
}

fn mle_slice_q_fast(vals: &[u64], eq_lane: &[u64], fm: &FastMod64) -> u64 {
    let mut acc = 0u128;
    for (&v, &e) in vals.iter().zip(eq_lane.iter()) {
        acc_mul_u128(&mut acc, fm.reduce_u64(v), e, fm);
    }
    fm.reduce_u128(acc)
}

#[inline]
fn ensure_len_no_zero(v: &mut Vec<u64>, len: usize) {
    if v.len() < len {
        v.resize(len, 0);
    }
}

/// Reusable scratch buffers shared across the two independent fingerprinting primes in dual-prime proving.
#[derive(Default)]
struct ZerocheckScratch {
    az: Vec<u64>,
    bz: Vec<u64>,
    cz: Vec<u64>,
    az_next: Vec<u64>,
    bz_next: Vec<u64>,
    cz_next: Vec<u64>,
    eq_lane_next: Vec<u64>,
    eq_row_next: Vec<u64>,
    e2_lane: Vec<u64>,
    e3_lane: Vec<u64>,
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
        let fm = FastMod64::new(q);
        let eta_r = fm.reduce_u64(eta);
        let eta2 = fm.mul(eta_r, eta_r);
        #[cfg(feature = "parallel")]
        let (eq_row, eq_lane) = if r_row.len() + r_lane.len() >= 12 {
            rayon::join(
                || eq_table_q_fast(r_row, &fm),
                || eq_table_q_fast(r_lane, &fm),
            )
        } else {
            (eq_table_q_fast(r_row, &fm), eq_table_q_fast(r_lane, &fm))
        };
        #[cfg(not(feature = "parallel"))]
        let (eq_row, eq_lane) = (eq_table_q_fast(r_row, &fm), eq_table_q_fast(r_lane, &fm));

        let mut v1 = vec![0u64; self.rows_f];
        let mut const_a_eval = 0u64;
        let mut const_b_eval = 0u64;
        let mut const_c_eval = 0u64;

        for (row, &er) in self.rows.iter().zip(eq_row.iter()) {
            if er == 0 {
                continue;
            }
            if row.const_a != 0 {
                const_a_eval = fm.add(const_a_eval, fm.mul(i128_to_mod_fast(row.const_a, q), er));
            }
            if row.const_b != 0 {
                const_b_eval = fm.add(const_b_eval, fm.mul(i128_to_mod_fast(row.const_b, q), er));
            }
            if row.const_c != 0 {
                const_c_eval = fm.add(const_c_eval, fm.mul(i128_to_mod_fast(row.const_c, q), er));
            }
            for &(var, coeff) in &row.a {
                v1[var] = fm.add(v1[var], fm.mul(i128_to_mod_fast(coeff, q), er));
            }
            if !row.b.is_empty() {
                let er_eta = fm.mul(er, eta_r);
                for &(var, coeff) in &row.b {
                    v1[var] = fm.add(v1[var], fm.mul(i128_to_mod_fast(coeff, q), er_eta));
                }
            }
            if !row.c.is_empty() {
                let er_eta2 = fm.mul(er, eta2);
                for &(var, coeff) in &row.c {
                    v1[var] = fm.add(v1[var], fm.mul(i128_to_mod_fast(coeff, q), er_eta2));
                }
            }
        }
        // Public bindings encode constraint `1 * f[var, c] = values[c]`:
        // row index = self.rows.len() + k.
        for (pb, &er) in self
            .public_bindings
            .iter()
            .zip(&eq_row[self.rows.len()..])
        {
            if er == 0 {
                continue;
            }
            const_a_eval = fm.add(const_a_eval, er); // const_a = 1
            let pub_eval = mle_slice_q_fast(&pb.values, &eq_lane, &fm);
            const_c_eval = fm.add(const_c_eval, fm.mul(pub_eval, er));
            v1[pb.var] = fm.add(v1[pb.var], fm.mul(eta_r, er));
        }

        // Subtract public constant contributions from (a_val, b_val, c_val) before opening `f`.
        let a_lin = fm.sub(fm.reduce_u64(a_val), const_a_eval);
        let b_lin = fm.sub(fm.reduce_u64(b_val), const_b_eval);
        let c_lin = fm.sub(fm.reduce_u64(c_val), const_c_eval);
        let mu = fm.add(a_lin, fm.add(fm.mul(eta_r, b_lin), fm.mul(eta2, c_lin)));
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
        let mut scratch = ZerocheckScratch::default();
        self.prove_one_prime_with_scratch(f, q, fs, &mut scratch)
    }

    fn prove_one_prime_with_scratch(
        &self,
        f: &[u64],
        q: u64,
        fs: &mut PrimeFs,
        scratch: &mut ZerocheckScratch,
    ) -> Result<(ZerocheckSubProof, PostCommitClaim), BitzError> {
        let l2 = self.num_lanes;
        let m_c = self.padded_constraints();
        let log_c = m_c.trailing_zeros() as usize;
        let log_l = l2.trailing_zeros() as usize;
        let n_vars = log_l + log_c;

        let fm = FastMod64::new(q);
        let invs = precompute_deg3_invs(q);
        let num_rows = self.rows.len();
        let active_c = num_rows + self.public_bindings.len();
        let total_len = m_c * l2;
        let init_len = (active_c * l2 + 1).min(total_len).max(1);
        let next_len = ((active_c * l2).div_ceil(2) + 1).min(total_len).max(1);

        let mut az = std::mem::take(&mut scratch.az);
        let mut bz = std::mem::take(&mut scratch.bz);
        let mut cz = std::mem::take(&mut scratch.cz);
        ensure_len_no_zero(&mut az, init_len);
        ensure_len_no_zero(&mut bz, init_len);
        ensure_len_no_zero(&mut cz, init_len);
        let active_total = active_c * l2;
        if init_len > active_total {
            az[active_total] = 0;
            bz[active_total] = 0;
            cz[active_total] = 0;
        }

        // Sample `tau` from a local transcript copy so `fs` stays unmodified if witness checks fail.
        // Factored eq table: `eq(r, c) = eq_row[r] * eq_lane[c]` (LSBs = lane `c`, MSBs = row `r`).
        let mut fs_local = PrimeFs { state: fs.state };
        fs_local.absorb(b"prime-q", &q.to_le_bytes());
        let tau: Vec<u64> = (0..n_vars).map(|_| fs_local.challenge_u64(q)).collect();
        #[cfg(feature = "parallel")]
        let (mut eq_lane, mut eq_row) = if n_vars >= 12 {
            rayon::join(
                || eq_table_q_fast(&tau[..log_l], &fm),
                || eq_table_q_fast(&tau[log_l..], &fm),
            )
        } else {
            (
                eq_table_q_fast(&tau[..log_l], &fm),
                eq_table_q_fast(&tau[log_l..], &fm),
            )
        };
        #[cfg(not(feature = "parallel"))]
        let (mut eq_lane, mut eq_row) = (
            eq_table_q_fast(&tau[..log_l], &fm),
            eq_table_q_fast(&tau[log_l..], &fm),
        );

        let mut e2_lane = std::mem::take(&mut scratch.e2_lane);
        let mut e3_lane = std::mem::take(&mut scratch.e3_lane);
        ensure_len_no_zero(&mut e2_lane, l2 / 2);
        ensure_len_no_zero(&mut e3_lane, l2 / 2);
        if log_l > 0 {
            for (ep, (e2_out, e3_out)) in eq_lane
                .chunks_exact(2)
                .zip(e2_lane.iter_mut().zip(e3_lane.iter_mut()))
            {
                let e0 = ep[0];
                let e1 = ep[1];
                let de = fm.sub(e1, e0);
                let e2 = fm.add(e1, de);
                *e2_out = e2;
                *e3_out = fm.add(e2, de);
            }
        }

        // Fuse R1CS row evaluation with round-0 lane-pair accumulation (when `log_l > 0`) while
        // `a0, a1, b0, b1` are hot in registers, avoiding a second pass over `az`/`bz`.
        let eval_row = |((r, row), (az_r, (bz_r, cz_r))): (
            (usize, &R1csRow),
            (&mut [u64], (&mut [u64], &mut [u64])),
        ),
                        la: &mut CompiledLc,
                        lb: &mut CompiledLc,
                        lc: &mut CompiledLc|
         -> Result<[u64; 2], BitzError> {
            for &(var, _) in row.a.iter().chain(row.b.iter()).chain(row.c.iter()) {
                if var >= self.rows_f {
                    return Err(BitzError::InvalidParams(format!(
                        "row {r} variable index {var} out of bounds for rows_f={}",
                        self.rows_f
                    )));
                }
            }
            la.compile(row.const_a, &row.a, l2, q);
            lb.compile(row.const_b, &row.b, l2, q);
            lc.compile(row.const_c, &row.c, l2, q);
            if log_l > 0 {
                let er = eq_row[r];
                let mut s2 = 0u128;
                let mut s3 = 0u128;
                let half_l = l2 / 2;
                for (p, (((az_p, bz_p), cz_p), (&e2, &e3))) in az_r
                    .chunks_exact_mut(2)
                    .zip(bz_r.chunks_exact_mut(2))
                    .zip(cz_r.chunks_exact_mut(2))
                    .zip(e2_lane[..half_l].iter().zip(&e3_lane[..half_l]))
                    .enumerate()
                {
                    let c0 = 2 * p;
                    let c1 = c0 + 1;
                    let a0 = la.eval(f, c0, &fm);
                    let b0 = lb.eval(f, c0, &fm);
                    let cv0 = lc.eval(f, c0, &fm);
                    if fm.mul(a0, b0) != cv0 {
                        return Err(BitzError::InvalidParams(format!(
                            "constraint {r} unsatisfied in lane {c0} (mod {q})"
                        )));
                    }
                    az_p[0] = a0;
                    bz_p[0] = b0;
                    cz_p[0] = cv0;

                    let a1 = la.eval(f, c1, &fm);
                    let b1 = lb.eval(f, c1, &fm);
                    let cv1 = lc.eval(f, c1, &fm);
                    if fm.mul(a1, b1) != cv1 {
                        return Err(BitzError::InvalidParams(format!(
                            "constraint {r} unsatisfied in lane {c1} (mod {q})"
                        )));
                    }
                    az_p[1] = a1;
                    bz_p[1] = b1;
                    cz_p[1] = cv1;

                    let da = fm.sub(a1, a0);
                    if da != 0 {
                        let db = fm.sub(b1, b0);
                        if db != 0 {
                            let d = fm.mul(da, db);
                            acc_mul_u128(&mut s2, e2, d, &fm);
                            acc_mul_u128(&mut s3, e3, d, &fm);
                        }
                    }
                }
                Ok([
                    fm.mul(er, fm.reduce_u128(s2)),
                    fm.mul(er, fm.reduce_u128(s3)),
                ])
            } else {
                for c in 0..l2 {
                    let a = la.eval(f, c, &fm);
                    let b = lb.eval(f, c, &fm);
                    let cv = lc.eval(f, c, &fm);
                    if fm.mul(a, b) != cv {
                        return Err(BitzError::InvalidParams(format!(
                            "constraint {r} unsatisfied in lane {c} (mod {q})"
                        )));
                    }
                    az_r[c] = a;
                    bz_r[c] = b;
                    cz_r[c] = cv;
                }
                Ok([0u64, 0u64])
            }
        };

        #[cfg(feature = "parallel")]
        let round0_acc2 = if num_rows >= 8 {
            self.rows
                .par_iter()
                .enumerate()
                .zip(
                    az[..num_rows * l2]
                        .par_chunks_mut(l2)
                        .zip(bz[..num_rows * l2].par_chunks_mut(l2).zip(cz[..num_rows * l2].par_chunks_mut(l2))),
                )
                .try_fold(
                    || {
                        (
                            [0u64; 2],
                            CompiledLc::new(),
                            CompiledLc::new(),
                            CompiledLc::new(),
                        )
                    },
                    |(mut acc, mut la, mut lb, mut lc), item| -> Result<_, BitzError> {
                        let r_acc = eval_row(item, &mut la, &mut lb, &mut lc)?;
                        acc[0] = fm.add(acc[0], r_acc[0]);
                        acc[1] = fm.add(acc[1], r_acc[1]);
                        Ok((acc, la, lb, lc))
                    },
                )
                .map(|res| res.map(|(acc, _, _, _)| acc))
                .try_reduce(
                    || [0u64; 2],
                    |x, y| Ok([fm.add(x[0], y[0]), fm.add(x[1], y[1])]),
                )?
        } else {
            let mut acc = [0u64; 2];
            let mut la = CompiledLc::new();
            let mut lb = CompiledLc::new();
            let mut lc = CompiledLc::new();
            for item in self.rows.iter().enumerate().zip(
                az[..num_rows * l2]
                    .chunks_mut(l2)
                    .zip(bz[..num_rows * l2].chunks_mut(l2).zip(cz[..num_rows * l2].chunks_mut(l2))),
            ) {
                let r_acc = eval_row(item, &mut la, &mut lb, &mut lc)?;
                acc[0] = fm.add(acc[0], r_acc[0]);
                acc[1] = fm.add(acc[1], r_acc[1]);
            }
            acc
        };
        #[cfg(not(feature = "parallel"))]
        let round0_acc2 = {
            let mut acc = [0u64; 2];
            let mut la = CompiledLc::new();
            let mut lb = CompiledLc::new();
            let mut lc = CompiledLc::new();
            for item in self.rows.iter().enumerate().zip(
                az[..num_rows * l2]
                    .chunks_mut(l2)
                    .zip(bz[..num_rows * l2].chunks_mut(l2).zip(cz[..num_rows * l2].chunks_mut(l2))),
            ) {
                let r_acc = eval_row(item, &mut la, &mut lb, &mut lc)?;
                acc[0] = fm.add(acc[0], r_acc[0]);
                acc[1] = fm.add(acc[1], r_acc[1]);
            }
            acc
        };

        // Public bindings have `az[r * l2 + c] == 1` across every lane, so `da == 0` on round 0
        // whenever `log_l > 0` (contributing `[0, 0]` to `round0_acc2`).
        for (k, pb) in self.public_bindings.iter().enumerate() {
            if pb.values.len() != l2 || pb.var >= self.rows_f {
                return Err(BitzError::InvalidParams("invalid public binding".into()));
            }
            let r = num_rows + k;
            let row_start = r * l2;
            let f_start = pb.var * l2;
            for (c, (((az_o, bz_o), cz_o), (&fv, &pv))) in az[row_start..row_start + l2]
                .iter_mut()
                .zip(&mut bz[row_start..row_start + l2])
                .zip(&mut cz[row_start..row_start + l2])
                .zip(f[f_start..f_start + l2].iter().zip(&pb.values))
                .enumerate()
            {
                let got = fm.reduce_u64(fv);
                let exp = fm.reduce_u64(pv);
                if got != exp {
                    return Err(BitzError::InvalidParams(format!(
                        "public binding var {} unsatisfied in lane {c}: got {got}, expected {exp}",
                        pb.var
                    )));
                }
                *az_o = 1;
                *bz_o = got;
                *cz_o = exp;
            }
        }

        fs.state = fs_local.state;
        let mut claim = 0u64;
        let mut rounds = Vec::with_capacity(n_vars);
        let mut r_pts = Vec::with_capacity(n_vars);

        let mut active_len = active_c * l2;
        let mut az_next = std::mem::take(&mut scratch.az_next);
        let mut bz_next = std::mem::take(&mut scratch.bz_next);
        let mut cz_next = std::mem::take(&mut scratch.cz_next);
        let mut eq_lane_next = std::mem::take(&mut scratch.eq_lane_next);
        let mut eq_row_next = std::mem::take(&mut scratch.eq_row_next);
        ensure_len_no_zero(&mut az_next, next_len);
        ensure_len_no_zero(&mut bz_next, next_len);
        ensure_len_no_zero(&mut cz_next, next_len);
        ensure_len_no_zero(&mut eq_lane_next, l2 / 2);
        ensure_len_no_zero(&mut eq_row_next, m_c / 2);
        let mut cur_len = total_len;
        let mut prev_r = 0u64;

        for round in 0..n_vars {
            let half = cur_len / 2;
            let active_pairs = active_len.div_ceil(2);

            let evals = if round < log_l {
                if round == 0 {
                    // On round 0, az[i] * bz[i] == cz[i] for every i, so P_i(X) = da * db * X * (X - 1):
                    // P(0) = 0, P(1) = 0, P(2) = 2 * da * db, P(3) = 6 * da * db.
                    [
                        0u64,
                        0u64,
                        mod_mul(2, round0_acc2[0], q),
                        mod_mul(6, round0_acc2[1], q),
                    ]
                } else {
                    // Fuse round `round - 1`'s fold (`prev_r`) with round `round`'s evaluation in one pass.
                    let cur_l = l2 >> round;
                    let half_l = cur_l / 2;
                    let prev_l = cur_l * 2;
                    for (ep, (e2_out, e3_out)) in eq_lane[..cur_l]
                        .chunks_exact(2)
                        .zip(e2_lane[..half_l].iter_mut().zip(e3_lane[..half_l].iter_mut()))
                    {
                        let e0 = ep[0];
                        let e1 = ep[1];
                        let de = fm.sub(e1, e0);
                        let e2 = fm.add(e1, de);
                        *e2_out = e2;
                        *e3_out = fm.add(e2, de);
                    }
                    let total_out = active_c * cur_l;
                    let total_in = active_c * prev_l;
                    #[cfg(feature = "parallel")]
                    let acc3 = if active_c >= 8 && active_pairs >= 1024 {
                        az_next[..total_out]
                            .par_chunks_exact_mut(cur_l)
                            .zip(bz_next[..total_out].par_chunks_exact_mut(cur_l))
                            .zip(cz_next[..total_out].par_chunks_exact_mut(cur_l))
                            .zip(
                                az[..total_in]
                                    .par_chunks_exact(prev_l)
                                    .zip(bz[..total_in].par_chunks_exact(prev_l))
                                    .zip(cz[..total_in].par_chunks_exact(prev_l))
                                    .zip(eq_row[..active_c].par_iter()),
                            )
                            .map(|(((az_o, bz_o), cz_o), (((az_i, bz_i), cz_i), &er))| {
                                fuse_lane_row(
                                    az_i, bz_i, cz_i, az_o, bz_o, cz_o, er, prev_r, &eq_lane,
                                    &e2_lane, &e3_lane, &fm,
                                )
                            })
                            .reduce(
                                || [0u64; 3],
                                |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                            )
                    } else if active_pairs >= 1024 {
                        let mut acc = [0u64; 3];
                        for r in 0..active_c {
                            let er = eq_row[r];
                            let in_base = r * prev_l;
                            let out_base = r * cur_l;
                            let az_i = &az[in_base..in_base + prev_l];
                            let bz_i = &bz[in_base..in_base + prev_l];
                            let cz_i = &cz[in_base..in_base + prev_l];
                            let az_o = &mut az_next[out_base..out_base + cur_l];
                            let bz_o = &mut bz_next[out_base..out_base + cur_l];
                            let cz_o = &mut cz_next[out_base..out_base + cur_l];
                            if er == 0 {
                                az_o.par_iter_mut()
                                    .zip(bz_o.par_iter_mut())
                                    .zip(cz_o.par_iter_mut())
                                    .zip(
                                        az_i.par_chunks_exact(2)
                                            .zip(bz_i.par_chunks_exact(2))
                                            .zip(cz_i.par_chunks_exact(2)),
                                    )
                                    .for_each(|(((ao, bo), co), ((ap, bp), cp))| {
                                        *ao = fold_pair(ap[0], ap[1], prev_r, &fm);
                                        *bo = fold_pair(bp[0], bp[1], prev_r, &fm);
                                        *co = fold_pair(cp[0], cp[1], prev_r, &fm);
                                    });
                                continue;
                            }
                            let row_acc = az_o
                                .par_chunks_exact_mut(2)
                                .zip(bz_o.par_chunks_exact_mut(2))
                                .zip(cz_o.par_chunks_exact_mut(2))
                                .zip(
                                    az_i.par_chunks_exact(4)
                                        .zip(bz_i.par_chunks_exact(4))
                                        .zip(cz_i.par_chunks_exact(4))
                                        .zip(eq_lane[..cur_l].par_chunks_exact(2))
                                        .zip(e2_lane[..half_l].par_iter())
                                        .zip(e3_lane[..half_l].par_iter()),
                                )
                                .fold(
                                    || [0u128; 3],
                                    |mut s, (((ao, bo), co), (((((ap, bp), cp), el), &e2), &e3))| {
                                        let a0 = fold_pair(ap[0], ap[1], prev_r, &fm);
                                        let a1 = fold_pair(ap[2], ap[3], prev_r, &fm);
                                        let b0 = fold_pair(bp[0], bp[1], prev_r, &fm);
                                        let b1 = fold_pair(bp[2], bp[3], prev_r, &fm);
                                        let c0 = fold_pair(cp[0], cp[1], prev_r, &fm);
                                        let c1 = fold_pair(cp[2], cp[3], prev_r, &fm);
                                        ao[0] = a0;
                                        ao[1] = a1;
                                        bo[0] = b0;
                                        bo[1] = b1;
                                        co[0] = c0;
                                        co[1] = c1;
                                        let [p0, p2, p3] =
                                            eval_poly_pair(a0, a1, b0, b1, c0, c1, &fm);
                                        if p0 != 0 {
                                            acc_mul_u128(&mut s[0], el[0], p0, &fm);
                                        }
                                        if p2 != 0 {
                                            acc_mul_u128(&mut s[1], e2, p2, &fm);
                                        }
                                        if p3 != 0 {
                                            acc_mul_u128(&mut s[2], e3, p3, &fm);
                                        }
                                        s
                                    },
                                )
                                .map(|s| {
                                    [
                                        fm.reduce_u128(s[0]),
                                        fm.reduce_u128(s[1]),
                                        fm.reduce_u128(s[2]),
                                    ]
                                })
                                .reduce(
                                    || [0u64; 3],
                                    |x, y| {
                                        [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])]
                                    },
                                );
                            acc[0] = fm.add(acc[0], fm.mul(er, row_acc[0]));
                            acc[1] = fm.add(acc[1], fm.mul(er, row_acc[1]));
                            acc[2] = fm.add(acc[2], fm.mul(er, row_acc[2]));
                        }
                        acc
                    } else {
                        az_next[..total_out]
                            .chunks_exact_mut(cur_l)
                            .zip(bz_next[..total_out].chunks_exact_mut(cur_l))
                            .zip(cz_next[..total_out].chunks_exact_mut(cur_l))
                            .zip(
                                az[..total_in]
                                    .chunks_exact(prev_l)
                                    .zip(bz[..total_in].chunks_exact(prev_l))
                                    .zip(cz[..total_in].chunks_exact(prev_l))
                                    .zip(eq_row[..active_c].iter()),
                            )
                            .map(|(((az_o, bz_o), cz_o), (((az_i, bz_i), cz_i), &er))| {
                                fuse_lane_row(
                                    az_i, bz_i, cz_i, az_o, bz_o, cz_o, er, prev_r, &eq_lane,
                                    &e2_lane, &e3_lane, &fm,
                                )
                            })
                            .fold(
                                [0u64; 3],
                                |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                            )
                    };
                    #[cfg(not(feature = "parallel"))]
                    let acc3 = az_next[..total_out]
                        .chunks_exact_mut(cur_l)
                        .zip(bz_next[..total_out].chunks_exact_mut(cur_l))
                        .zip(cz_next[..total_out].chunks_exact_mut(cur_l))
                        .zip(
                            az[..total_in]
                                .chunks_exact(prev_l)
                                .zip(bz[..total_in].chunks_exact(prev_l))
                                .zip(cz[..total_in].chunks_exact(prev_l))
                                .zip(eq_row[..active_c].iter()),
                        )
                        .map(|(((az_o, bz_o), cz_o), (((az_i, bz_i), cz_i), &er))| {
                            fuse_lane_row(
                                az_i, bz_i, cz_i, az_o, bz_o, cz_o, er, prev_r, &eq_lane, &e2_lane,
                                &e3_lane, &fm,
                            )
                        })
                        .fold(
                            [0u64; 3],
                            |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                        );
                    std::mem::swap(&mut az, &mut az_next);
                    std::mem::swap(&mut bz, &mut bz_next);
                    std::mem::swap(&mut cz, &mut cz_next);
                    [acc3[0], fm.sub(claim, acc3[0]), acc3[1], acc3[2]]
                }
            } else if round == 0 {
                // Only reachable when `log_l == 0` (`l2 == 1`).
                if (active_len & 1) == 1 && active_len < cur_len {
                    az[active_len] = 0;
                    bz[active_len] = 0;
                    cz[active_len] = 0;
                }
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
                    let e0 = eq_row[2 * i];
                    let e1 = eq_row[2 * i + 1];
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
                // Fuse round `round - 1`'s fold (`prev_r`) with round `round`'s row evaluation.
                let full_pairs = active_len / 2;
                let seq_fuse_row_pairs = |az_in: &[u64],
                                          bz_in: &[u64],
                                          cz_in: &[u64],
                                          az_out: &mut [u64],
                                          bz_out: &mut [u64],
                                          cz_out: &mut [u64]|
                 -> [u64; 3] {
                    let mut s0 = 0u128;
                    let mut s2 = 0u128;
                    let mut s3 = 0u128;
                    for (((ao, bo), co), (((ap, bp), cp), ep)) in az_out[..2 * full_pairs]
                        .chunks_exact_mut(2)
                        .zip(bz_out[..2 * full_pairs].chunks_exact_mut(2))
                        .zip(cz_out[..2 * full_pairs].chunks_exact_mut(2))
                        .zip(
                            az_in[..4 * full_pairs]
                                .chunks_exact(4)
                                .zip(bz_in[..4 * full_pairs].chunks_exact(4))
                                .zip(cz_in[..4 * full_pairs].chunks_exact(4))
                                .zip(eq_row[..2 * full_pairs].chunks_exact(2)),
                        )
                    {
                        let a0 = fold_pair(ap[0], ap[1], prev_r, &fm);
                        let a1 = fold_pair(ap[2], ap[3], prev_r, &fm);
                        let b0 = fold_pair(bp[0], bp[1], prev_r, &fm);
                        let b1 = fold_pair(bp[2], bp[3], prev_r, &fm);
                        let c0 = fold_pair(cp[0], cp[1], prev_r, &fm);
                        let c1 = fold_pair(cp[2], cp[3], prev_r, &fm);
                        ao[0] = a0;
                        ao[1] = a1;
                        bo[0] = b0;
                        bo[1] = b1;
                        co[0] = c0;
                        co[1] = c1;
                        let e0 = ep[0];
                        let e1 = ep[1];
                        let de = fm.sub(e1, e0);
                        let e2 = fm.add(e1, de);
                        let e3 = fm.add(e2, de);
                        let [p0, p2, p3] = eval_poly_pair(a0, a1, b0, b1, c0, c1, &fm);
                        if p0 != 0 {
                            acc_mul_u128(&mut s0, e0, p0, &fm);
                        }
                        if p2 != 0 {
                            acc_mul_u128(&mut s2, e2, p2, &fm);
                        }
                        if p3 != 0 {
                            acc_mul_u128(&mut s3, e3, p3, &fm);
                        }
                    }
                    [fm.reduce_u128(s0), fm.reduce_u128(s2), fm.reduce_u128(s3)]
                };
                #[cfg(feature = "parallel")]
                let mut acc3 = if full_pairs >= 1024 {
                    az_next[..2 * full_pairs]
                        .par_chunks_exact_mut(2)
                        .zip(bz_next[..2 * full_pairs].par_chunks_exact_mut(2))
                        .zip(cz_next[..2 * full_pairs].par_chunks_exact_mut(2))
                        .zip(
                            az[..4 * full_pairs]
                                .par_chunks_exact(4)
                                .zip(bz[..4 * full_pairs].par_chunks_exact(4))
                                .zip(cz[..4 * full_pairs].par_chunks_exact(4))
                                .zip(eq_row[..2 * full_pairs].par_chunks_exact(2)),
                        )
                        .fold(
                            || [0u128; 3],
                            |mut s, (((ao, bo), co), (((ap, bp), cp), ep))| {
                                let a0 = fold_pair(ap[0], ap[1], prev_r, &fm);
                                let a1 = fold_pair(ap[2], ap[3], prev_r, &fm);
                                let b0 = fold_pair(bp[0], bp[1], prev_r, &fm);
                                let b1 = fold_pair(bp[2], bp[3], prev_r, &fm);
                                let c0 = fold_pair(cp[0], cp[1], prev_r, &fm);
                                let c1 = fold_pair(cp[2], cp[3], prev_r, &fm);
                                ao[0] = a0;
                                ao[1] = a1;
                                bo[0] = b0;
                                bo[1] = b1;
                                co[0] = c0;
                                co[1] = c1;
                                let e0 = ep[0];
                                let e1 = ep[1];
                                let de = fm.sub(e1, e0);
                                let e2 = fm.add(e1, de);
                                let e3 = fm.add(e2, de);
                                let [p0, p2, p3] = eval_poly_pair(a0, a1, b0, b1, c0, c1, &fm);
                                if p0 != 0 {
                                    acc_mul_u128(&mut s[0], e0, p0, &fm);
                                }
                                if p2 != 0 {
                                    acc_mul_u128(&mut s[1], e2, p2, &fm);
                                }
                                if p3 != 0 {
                                    acc_mul_u128(&mut s[2], e3, p3, &fm);
                                }
                                s
                            },
                        )
                        .map(|s| {
                            [
                                fm.reduce_u128(s[0]),
                                fm.reduce_u128(s[1]),
                                fm.reduce_u128(s[2]),
                            ]
                        })
                        .reduce(
                            || [0u64; 3],
                            |x, y| [fm.add(x[0], y[0]), fm.add(x[1], y[1]), fm.add(x[2], y[2])],
                        )
                } else {
                    seq_fuse_row_pairs(&az, &bz, &cz, &mut az_next, &mut bz_next, &mut cz_next)
                };
                #[cfg(not(feature = "parallel"))]
                let mut acc3 =
                    seq_fuse_row_pairs(&az, &bz, &cz, &mut az_next, &mut bz_next, &mut cz_next);

                if (active_len & 1) == 1 && active_len < cur_len {
                    let j = 2 * full_pairs;
                    let k = 4 * full_pairs;
                    let a0 = fold_pair(az[k], az[k + 1], prev_r, &fm);
                    let b0 = fold_pair(bz[k], bz[k + 1], prev_r, &fm);
                    let c0 = fold_pair(cz[k], cz[k + 1], prev_r, &fm);
                    az_next[j] = a0;
                    az_next[j + 1] = 0;
                    bz_next[j] = b0;
                    bz_next[j + 1] = 0;
                    cz_next[j] = c0;
                    cz_next[j + 1] = 0;
                    let e0 = eq_row[j];
                    let e1 = eq_row[j + 1];
                    let de = fm.sub(e1, e0);
                    let e2 = fm.add(e1, de);
                    let e3 = fm.add(e2, de);
                    let [p0, p2, p3] = eval_poly_pair(a0, 0, b0, 0, c0, 0, &fm);
                    if p0 != 0 {
                        acc3[0] = fm.add(acc3[0], fm.mul(e0, p0));
                    }
                    if p2 != 0 {
                        acc3[1] = fm.add(acc3[1], fm.mul(e2, p2));
                    }
                    if p3 != 0 {
                        acc3[2] = fm.add(acc3[2], fm.mul(e3, p3));
                    }
                }
                std::mem::swap(&mut az, &mut az_next);
                std::mem::swap(&mut bz, &mut bz_next);
                std::mem::swap(&mut cz, &mut cz_next);
                [acc3[0], fm.sub(claim, acc3[0]), acc3[1], acc3[2]]
            };

            debug_assert_eq!(fm.add(evals[0], evals[1]), claim);
            for &ev in &evals {
                fs.absorb(b"sc-round", &ev.to_le_bytes());
            }
            let rj = fs.challenge_u64(q);
            claim = interp_deg3_q_with_invs(&evals, rj, &fm, &invs);
            rounds.push(evals);
            r_pts.push(rj);
            prev_r = rj;

            if round + 1 < n_vars {
                if round < log_l {
                    let half_l = (l2 >> round) / 2;
                    fold_q_into(&eq_lane, &mut eq_lane_next, half_l, rj, &fm);
                    std::mem::swap(&mut eq_lane, &mut eq_lane_next);
                    if round + 1 == log_l {
                        let scale = eq_lane[0];
                        if scale != 1 {
                            for v in &mut eq_row {
                                *v = fm.mul(*v, scale);
                            }
                        }
                    }
                } else {
                    fold_q_into(&eq_row, &mut eq_row_next, half, rj, &fm);
                    std::mem::swap(&mut eq_row, &mut eq_row_next);
                }
            }
            cur_len = half;
            active_len = active_pairs;
        }

        let (a_val, b_val, c_val) = if n_vars == 0 {
            (az[0], bz[0], cz[0])
        } else if active_len == 0 {
            (0, 0, 0)
        } else {
            (
                fold_pair(az[0], az[1], prev_r, &fm),
                fold_pair(bz[0], bz[1], prev_r, &fm),
                fold_pair(cz[0], cz[1], prev_r, &fm),
            )
        };
        scratch.az = az;
        scratch.bz = bz;
        scratch.cz = cz;
        scratch.az_next = az_next;
        scratch.bz_next = bz_next;
        scratch.cz_next = cz_next;
        scratch.eq_lane_next = eq_lane_next;
        scratch.eq_row_next = eq_row_next;
        scratch.e2_lane = e2_lane;
        scratch.e3_lane = e3_lane;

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
        let fm = FastMod64::new(expected_q);
        let invs = precompute_deg3_invs(expected_q);
        fs.absorb(b"prime-q", &expected_q.to_le_bytes());
        let tau: Vec<u64> = (0..n_vars).map(|_| fs.challenge_u64(expected_q)).collect();
        let mut claim = 0u64;
        let mut r_pts = Vec::with_capacity(n_vars);
        for evals in &sp.rounds {
            if evals.iter().any(|&ev| ev >= expected_q) {
                return None;
            }
            if fm.add(evals[0], evals[1]) != claim {
                return None;
            }
            for &ev in evals {
                fs.absorb(b"sc-round", &ev.to_le_bytes());
            }
            let rj = fs.challenge_u64(expected_q);
            claim = interp_deg3_q_with_invs(evals, rj, &fm, &invs);
            r_pts.push(rj);
        }
        let expected = fm.mul(
            eq_eval_q_fast(&tau, &r_pts, &fm),
            fm.sub(fm.mul(sp.a_val, sp.b_val), sp.c_val),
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
                let mut scratch = ZerocheckScratch::default();
                let (sp1, cl1) = self.prove_one_prime_with_scratch(f, q1, &mut fs, &mut scratch)?;
                let (sp2, cl2) = self.prove_one_prime_with_scratch(f, q2, &mut fs, &mut scratch)?;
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
                    let mut scratch = ZerocheckScratch::default();
                    let (sp1, cl1) =
                        self.prove_one_prime_with_scratch(f, q1, &mut fs, &mut scratch)?;
                    let (sp2, cl2) =
                        self.prove_one_prime_with_scratch(f, q2, &mut fs, &mut scratch)?;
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
