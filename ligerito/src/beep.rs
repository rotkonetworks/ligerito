//! BEEP (Better Elimination of Pretenders) + variable-rate recursive Ligerito PCS.
//!
//! Combines two orthogonal upgrades from recent IOPP literature without altering the
//! existing UDR [`crate::ProverConfig`] / [`crate::FinalizedLigeritoProof`] API:
//!
//! 1. **Johnson-radius soundness via multi-sample OOD (DEEP) checks**: reduces level-0
//!    rate-`1/4` queries from `148` (UDR, `δ = 37.5%`) to `100` (Johnson, `δ = 50%`)
//!    at 100-bit round-by-round soundness (or `128` at 128-bit).
//! 2. **Decreasing rate schedule across recursive folds** (`1/4 → 1/8 → 1/16 → 1/32`):
//!    because folded messages shrink by `16x–64x` per step, widening the code rate on
//!    smaller levels costs negligible prover time while cutting per-level queries from
//!    `100 → 67 → 50 → 40`.

#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};

use binary_fields::BinaryFieldElement;
use merkle_tree::{BatchedMerkleProof, MerkleRoot};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    data_structures::RecursiveLigeroCommitment,
    sumcheck_polys::{
        eval_round_poly, fold_lsb_in_place, inner_product, product_round_coeffs,
        tensorized_dot_product,
    },
    transcript::{FiatShamir, Transcript},
    utils::{eq_table_lsb, eval_sk_at_vks, evaluate_scaled_basis_inplace, partial_eval_lift},
    LigeritoError, Result,
};

#[cfg(all(feature = "prover", feature = "parallel"))]
use crate::sumcheck_polys::induce_sumcheck_poly_parallel_fast as induce_sumcheck_poly_auto;
#[cfg(all(feature = "prover", not(feature = "parallel")))]
use crate::sumcheck_polys::induce_sumcheck_poly as induce_sumcheck_poly_auto;

#[cfg(feature = "prover")]
use crate::ligero::ligero_commit;
#[cfg(feature = "prover")]
use reed_solomon::{reed_solomon, ReedSolomon};

/// Per-level verifier parameters for variable-rate BEEP-Ligerito.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BeepVerifierConfig {
    pub recursive_steps: usize,
    pub initial_dim: usize,
    pub log_dims: Vec<usize>,
    pub initial_k: usize,
    pub ks: Vec<usize>,
    /// `log2(1 / ρ_t)` for each commitment level `t in 0..=recursive_steps`.
    pub log_inv_rates: Vec<usize>,
    /// Number of opened rows `Q_t` for each commitment level `t in 0..=recursive_steps`.
    pub level_queries: Vec<usize>,
    /// Number of multilinear OOD (DEEP) sample points `m` drawn per commitment level.
    /// Typically `2` for RS codes using MCA, or `4` code-agnostic.
    pub ood_samples: usize,
}

impl BeepVerifierConfig {
    pub fn poly_log_size(&self) -> usize {
        self.initial_dim + self.initial_k
    }

    pub fn num_levels(&self) -> usize {
        self.recursive_steps + 1
    }

    pub fn dim_at(&self, level: usize) -> usize {
        if level == 0 {
            self.initial_dim
        } else {
            self.log_dims[level - 1]
        }
    }

    pub fn k_at(&self, level: usize) -> usize {
        if level == 0 {
            self.initial_k
        } else {
            self.ks[level - 1]
        }
    }

    pub fn is_shape_valid(&self) -> bool {
        let levels = self.num_levels();
        self.recursive_steps >= 1
            && self.ood_samples >= 1
            && self.log_dims.len() == self.recursive_steps
            && self.ks.len() == self.recursive_steps
            && self.log_inv_rates.len() == levels
            && self.level_queries.len() == levels
            && self
                .log_inv_rates
                .iter()
                .all(|&r| r >= 1 && r <= 8)
            && self.level_queries.iter().all(|&q| q >= 1)
            && (0..self.recursive_steps).all(|i| {
                let prev = if i == 0 {
                    self.initial_dim
                } else {
                    self.log_dims[i - 1]
                };
                prev == self.log_dims[i] + self.ks[i]
            })
            && (0..levels).all(|t| self.dim_at(t) + self.log_inv_rates[t] < usize::BITS as usize)
    }

    pub(crate) fn absorb_into(&self, fs: &mut impl Transcript) {
        let mut header = Vec::with_capacity(4 * (5 + 4 * self.recursive_steps));
        for v in [
            self.initial_dim,
            self.initial_k,
            self.recursive_steps,
            self.ood_samples,
        ]
        .into_iter()
        .chain(self.log_dims.iter().copied())
        .chain(self.ks.iter().copied())
        .chain(self.log_inv_rates.iter().copied())
        .chain(self.level_queries.iter().copied())
        {
            header.extend_from_slice(&(v as u32).to_le_bytes());
        }
        fs.absorb_bytes(b"ligerito-beep-v1-config", &header);
    }
}

/// Per-level round-by-round soundness summary under BEEP (Theorem 1.2 / 4.7).
#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct BeepLevelSecurity {
    pub level: usize,
    pub log_inv_rate: usize,
    pub queries: usize,
    pub query_bits: f64,
    /// Scalar BEEP folding error `-log2((δ·n + 1) / |F|)` (`F = GF(2^128)`).
    pub beep_fold_bits: f64,
    /// Affine BEEP folding error `-log2(2 / |F|) = 127.0` bits (`F = GF(2^128)`).
    pub affine_beep_fold_bits: f64,
}

#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct BeepSecurityReport {
    pub levels: Vec<BeepLevelSecurity>,
    pub ood_samples: usize,
    /// Worst-case (minimum) Johnson query soundness across levels.
    pub min_query_bits: f64,
    /// Worst-case (minimum) scalar BEEP folding soundness across levels.
    pub min_beep_fold_bits: f64,
    /// Affine BEEP folding soundness (`127.0` bits in `GF(2^128)`).
    pub affine_beep_fold_bits: f64,
}

/// Audit a [`BeepVerifierConfig`] under Johnson-radius BEEP round-by-round soundness.
#[cfg(feature = "std")]
pub fn analyze_beep(config: &BeepVerifierConfig) -> BeepSecurityReport {
    let field_bits = 128.0f64;
    let mut levels = Vec::with_capacity(config.num_levels());
    let mut min_q = f64::INFINITY;
    let mut min_fold = f64::INFINITY;
    for t in 0..config.num_levels() {
        let r = config.log_inv_rates[t];
        let q = config.level_queries[t];
        let rho = (-(r as f64)).exp2();
        let delta = 1.0 - rho.sqrt();
        let n = (1u64 << (config.dim_at(t) + r)) as f64;
        let query_bits = if q as f64 >= n {
            f64::INFINITY
        } else {
            q as f64 * (r as f64 / 2.0)
        };
        let beep_fold_bits = field_bits - (delta * n + 1.0).log2();
        let affine_beep_fold_bits = field_bits - 1.0;
        if query_bits < min_q {
            min_q = query_bits;
        }
        if beep_fold_bits < min_fold {
            min_fold = beep_fold_bits;
        }
        levels.push(BeepLevelSecurity {
            level: t,
            log_inv_rate: r,
            queries: q,
            query_bits,
            beep_fold_bits,
            affine_beep_fold_bits,
        });
    }
    BeepSecurityReport {
        levels,
        ood_samples: config.ood_samples,
        min_query_bits: min_q,
        min_beep_fold_bits: min_fold,
        affine_beep_fold_bits: field_bits - 1.0,
    }
}

/// Prover configuration for variable-rate BEEP-Ligerito.
#[cfg(feature = "prover")]
pub struct BeepProverConfig<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub verifier: BeepVerifierConfig,
    pub initial_reed_solomon: ReedSolomon<T>,
    pub reed_solomon_codes: Vec<ReedSolomon<U>>,
}

#[cfg(feature = "prover")]
impl<T: BinaryFieldElement, U: BinaryFieldElement> BeepProverConfig<T, U> {
    pub fn from_verifier_config(verifier: BeepVerifierConfig) -> Result<Self> {
        if !verifier.is_shape_valid() {
            #[cfg(feature = "std")]
            return Err(LigeritoError::InvalidConfig(
                "invalid BeepVerifierConfig".into(),
            ));
            #[cfg(not(feature = "std"))]
            return Err(LigeritoError::InvalidConfig);
        }
        let m0 = 1usize << verifier.initial_dim;
        let b0 = m0 << verifier.log_inv_rates[0];
        let initial_reed_solomon = reed_solomon::<T>(m0, b0);
        let reed_solomon_codes = (0..verifier.recursive_steps)
            .map(|i| {
                let m = 1usize << verifier.log_dims[i];
                let b = m << verifier.log_inv_rates[i + 1];
                reed_solomon::<U>(m, b)
            })
            .collect();
        Ok(Self {
            verifier,
            initial_reed_solomon,
            reed_solomon_codes,
        })
    }
}

/// Build a Johnson-bound variable-rate [`BeepVerifierConfig`] for `target_bits` soundness.
#[cfg(feature = "std")]
pub fn beep_verifier_config_with_rates(
    initial_dim: usize,
    initial_k: usize,
    log_dims_ks: &[(usize, usize)],
    log_inv_rates: Vec<usize>,
    target_bits: f64,
    ood_samples: usize,
) -> BeepVerifierConfig {
    let level_queries: Vec<usize> = log_inv_rates
        .iter()
        .map(|&r| {
            crate::security::queries_for_bits_johnson(r, target_bits)
                .expect("valid log_inv_rate")
        })
        .collect();
    BeepVerifierConfig {
        recursive_steps: log_dims_ks.len(),
        initial_dim,
        log_dims: log_dims_ks.iter().map(|&(d, _)| d).collect(),
        initial_k,
        ks: log_dims_ks.iter().map(|&(_, k)| k).collect(),
        log_inv_rates,
        level_queries,
        ood_samples,
    }
}

/// Variable-rate 100-bit BEEP-Ligerito verifier config for `2^16` (`1/4 → 1/8`, `Q = [100, 67]`).
#[cfg(feature = "std")]
pub fn beep_config_16_verifier() -> BeepVerifierConfig {
    beep_verifier_config_with_rates(12, 4, &[(8, 4)], vec![2, 3], 100.0, 2)
}

/// Variable-rate 100-bit BEEP-Ligerito verifier config for `2^20` (`1/4 → 1/8`, `Q = [100, 67]`).
#[cfg(feature = "std")]
pub fn beep_config_20_verifier() -> BeepVerifierConfig {
    beep_verifier_config_with_rates(14, 6, &[(10, 4)], vec![2, 3], 100.0, 2)
}

/// Variable-rate 100-bit BEEP-Ligerito verifier config for `2^24` (`1/4 → 1/8 → 1/16`, `Q = [100, 67, 50]`).
#[cfg(feature = "std")]
pub fn beep_config_24_verifier() -> BeepVerifierConfig {
    beep_verifier_config_with_rates(18, 6, &[(14, 4), (10, 4)], vec![2, 3, 4], 100.0, 2)
}

/// Variable-rate 100-bit BEEP-Ligerito prover config for `2^16`.
#[cfg(all(feature = "std", feature = "prover"))]
pub fn beep_config_16<T: BinaryFieldElement, U: BinaryFieldElement>() -> BeepProverConfig<T, U> {
    BeepProverConfig::from_verifier_config(beep_config_16_verifier()).unwrap()
}

/// Variable-rate 100-bit BEEP-Ligerito prover config for `2^20`.
#[cfg(all(feature = "std", feature = "prover"))]
pub fn beep_config_20<T: BinaryFieldElement, U: BinaryFieldElement>() -> BeepProverConfig<T, U> {
    BeepProverConfig::from_verifier_config(beep_config_20_verifier()).unwrap()
}

/// Variable-rate 100-bit BEEP-Ligerito prover config for `2^24`.
#[cfg(all(feature = "std", feature = "prover"))]
pub fn beep_config_24<T: BinaryFieldElement, U: BinaryFieldElement>() -> BeepProverConfig<T, U> {
    BeepProverConfig::from_verifier_config(beep_config_24_verifier()).unwrap()
}

/// One level's opened rows, Merkle proof, and per-column OOD (DEEP) evaluations.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BeepLevelOpening<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub commitment: RecursiveLigeroCommitment,
    /// `ood_samples × 2^{k_t}` evaluations `MLE[col_c](z_{t, s})` in the extension field `U`.
    pub ood_evals: Vec<Vec<U>>,
    pub opened_rows: Vec<Vec<T>>,
    pub merkle_proof: BatchedMerkleProof,
}

/// Complete variable-rate BEEP-Ligerito proof.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BeepProof<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub initial_opening: BeepLevelOpening<T, U>,
    pub recursive_openings: Vec<BeepLevelOpening<U, U>>,
    pub sumcheck_transcript: Vec<(U, U, U)>,
    pub yr: Vec<U>,
}

impl<T: BinaryFieldElement, U: BinaryFieldElement> BeepProof<T, U> {
    pub fn size_of(&self) -> usize {
        let mut sz = self.initial_opening.commitment.size_of()
            + self.initial_opening.merkle_proof.size_of();
        for row in &self.initial_opening.opened_rows {
            sz += row.len() * core::mem::size_of::<T>();
        }
        for oe in &self.initial_opening.ood_evals {
            sz += oe.len() * core::mem::size_of::<U>();
        }
        for ro in &self.recursive_openings {
            sz += ro.commitment.size_of() + ro.merkle_proof.size_of();
            for row in &ro.opened_rows {
                sz += row.len() * core::mem::size_of::<U>();
            }
            for oe in &ro.ood_evals {
                sz += oe.len() * core::mem::size_of::<U>();
            }
        }
        sz += self.sumcheck_transcript.len() * 3 * core::mem::size_of::<U>();
        sz += self.yr.len() * core::mem::size_of::<U>();
        sz
    }
}

/// Evaluate `eq(a, b)` in `O(len)`.
#[inline]
fn eq_eval<U: BinaryFieldElement>(a: &[U], b: &[U]) -> U {
    debug_assert_eq!(a.len(), b.len());
    let one = U::one();
    let mut acc = one;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = acc.mul(&one.add(&x).add(&y));
    }
    acc
}

/// `s_j(x)` for `j < k` (matches `utils::evaluate_scaled_basis_inplace`).
fn subspace_evals<F: BinaryFieldElement>(x: F, k: usize, sks_vks: &[F]) -> Vec<F> {
    let mut s = Vec::with_capacity(k);
    if k > 0 {
        s.push(x);
        for j in 1..k {
            let p = s[j - 1];
            s.push(p.mul(&p).add(&sks_vks[j - 1].mul(&p)));
        }
    }
    s
}

/// `⟨y, ⊗_j (1, a_j)⟩` with `a_0` on the lsb of the index.
fn tensor_inner<U: BinaryFieldElement>(y: &[U], a: &[U]) -> U {
    debug_assert_eq!(y.len(), 1 << a.len());
    let mut cur: Vec<U> = y.chunks_exact(2).map(|p| p[0].add(&a[0].mul(&p[1]))).collect();
    for &aj in &a[1..] {
        cur = cur.chunks_exact(2).map(|p| p[0].add(&aj.mul(&p[1]))).collect();
    }
    cur[0]
}

/// Compute `ood_samples` × `2^k` row-wise MLE evaluations for a row-major `2^m × 2^k` matrix.
#[cfg(feature = "prover")]
fn compute_ood_evals<T, U>(poly: &[T], m_log: usize, k_log: usize, zs: &[Vec<U>]) -> Vec<Vec<U>>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + From<T> + Send + Sync,
{
    let n_cols = 1usize << k_log;
    let n_rows = 1usize << m_log;
    debug_assert_eq!(poly.len(), n_rows * n_cols);
    let eval_one = |z: &Vec<U>| {
        let eq = eq_table_lsb(z);
        #[cfg(feature = "parallel")]
        if n_rows >= 256 {
            use rayon::prelude::*;
            let num_chunks = rayon::current_num_threads().max(1).min(n_rows);
            let chunk_rows = (n_rows + num_chunks - 1) / num_chunks;
            return (0..num_chunks)
                .into_par_iter()
                .map(|ci| {
                    let r_start = ci * chunk_rows;
                    let r_end = (r_start + chunk_rows).min(n_rows);
                    let mut cols_eval = vec![U::zero(); n_cols];
                    for r in r_start..r_end {
                        let er = eq[r];
                        let row = &poly[r * n_cols..(r + 1) * n_cols];
                        for c in 0..n_cols {
                            cols_eval[c] = cols_eval[c].add(&U::from(row[c]).mul(&er));
                        }
                    }
                    cols_eval
                })
                .reduce(
                    || vec![U::zero(); n_cols],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x = x.add(y);
                        }
                        a
                    },
                );
        }
        let mut cols_eval = vec![U::zero(); n_cols];
        for r in 0..n_rows {
            let er = eq[r];
            let row = &poly[r * n_cols..(r + 1) * n_cols];
            for c in 0..n_cols {
                cols_eval[c] = cols_eval[c].add(&U::from(row[c]).mul(&er));
            }
        }
        cols_eval
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        zs.par_iter().map(eval_one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        zs.iter().map(eval_one).collect()
    }
}

/// Prove a polynomial commitment under variable-rate BEEP-Ligerito (default BLAKE3 transcript).
#[cfg(feature = "prover")]
pub fn prove_beep<T, U>(config: &BeepProverConfig<T, U>, poly: &[T]) -> Result<BeepProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    let mut fs = FiatShamir::new_blake3();
    prove_beep_with_transcript(config, poly, &mut fs)
}

#[cfg(feature = "prover")]
pub fn prove_beep_with_transcript<T, U, F>(
    config: &BeepProverConfig<T, U>,
    poly: &[T],
    fs: &mut F,
) -> Result<BeepProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    F: Transcript,
{
    let vc = &config.verifier;
    if !vc.is_shape_valid() || poly.len() != 1usize << vc.poly_log_size() {
        return Err(LigeritoError::InvalidProof);
    }
    vc.absorb_into(fs);

    // Level 0 commit.
    let m0 = 1usize << vc.initial_dim;
    let k0 = 1usize << vc.initial_k;
    let wtns_0 = ligero_commit(poly, m0, k0, &config.initial_reed_solomon);
    let cm_0 = RecursiveLigeroCommitment {
        root: wtns_0.tree.get_root(),
    };
    fs.absorb_root(&cm_0.root);

    // Level 0 OOD (DEEP) sample points & per-column evaluations.
    let z0: Vec<Vec<U>> = (0..vc.ood_samples)
        .map(|_| (0..vc.initial_dim).map(|_| fs.get_challenge::<U>()).collect())
        .collect();
    let ood_evals_0 = compute_ood_evals(poly, vc.initial_dim, vc.initial_k, &z0);
    for oe in &ood_evals_0 {
        fs.absorb_elems(oe);
    }

    // Bind initial_k column variables.
    let rho_0: Vec<U> = (0..vc.initial_k).map(|_| fs.get_challenge::<U>()).collect();
    let eq_rho_0 = eq_table_lsb(&rho_0);
    let ood_targets_0: Vec<U> = ood_evals_0
        .iter()
        .map(|oe| inner_product(oe, &eq_rho_0))
        .collect();
    let mut v = partial_eval_lift(poly, &rho_0);

    // Commit v_1 with level-1 rate.
    let wtns_1 = ligero_commit(
        &v,
        1usize << vc.log_dims[0],
        1usize << vc.ks[0],
        &config.reed_solomon_codes[0],
    );
    let cm_1 = RecursiveLigeroCommitment {
        root: wtns_1.tree.get_root(),
    };
    fs.absorb_root(&cm_1.root);

    // Level 1 OOD sample points & per-column evaluations.
    let mut cur_z: Vec<Vec<U>> = (0..vc.ood_samples)
        .map(|_| (0..vc.log_dims[0]).map(|_| fs.get_challenge::<U>()).collect())
        .collect();
    let mut cur_ood_evals = compute_ood_evals(&v, vc.log_dims[0], vc.ks[0], &cur_z);
    for oe in &cur_ood_evals {
        fs.absorb_elems(oe);
    }

    // Open level-0 rows & induce first sumcheck constraint.
    let queries_0 = fs.get_distinct_queries(wtns_0.num_rows(), vc.level_queries[0]);
    let alpha_0 = fs.get_challenge::<U>();
    let opened_rows_0: Vec<Vec<T>> = queries_0.iter().map(|&q| wtns_0.row(q)).collect();
    let sks_vks_0: Vec<T> = eval_sk_at_vks(m0);
    let (mut basis, s_0) = induce_sumcheck_poly_auto(
        vc.initial_dim,
        &sks_vks_0,
        &opened_rows_0,
        &rho_0,
        &queries_0,
        alpha_0,
    );
    fs.absorb_elem(s_0);
    let merkle_0 = wtns_0.tree.prove(&queries_0);

    // Glue level-0 OOD claims `<v_1, eq(z0[s])> = ood_targets_0[s]` into the running basis.
    let mut running_sum = s_0;
    for (zs, &target) in z0.iter().zip(ood_targets_0.iter()) {
        let beta = fs.get_challenge::<U>();
        let eq_z = eq_table_lsb(zs);
        for (bi, &ei) in basis.iter_mut().zip(eq_z.iter()) {
            *bi = bi.add(&beta.mul(&ei));
        }
        running_sum = running_sum.add(&beta.mul(&target));
    }
    let _ = running_sum;

    let mut recursive_openings = Vec::with_capacity(vc.recursive_steps);
    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;
    let mut cm_prev = cm_1;

    for i in 0..vc.recursive_steps {
        // Product sumcheck folding the k_i column variables of v_{i+1}.
        let mut rs = Vec::with_capacity(vc.ks[i]);
        for _ in 0..vc.ks[i] {
            let coeffs = product_round_coeffs(&v, &basis);
            fs.absorb_elem(coeffs.0);
            fs.absorb_elem(coeffs.1);
            fs.absorb_elem(coeffs.2);
            let r = fs.get_challenge::<U>();
            fold_lsb_in_place(&mut v, r);
            fold_lsb_in_place(&mut basis, r);
            sumcheck_transcript.push(coeffs);
            rs.push(r);
        }

        let eq_rs = eq_table_lsb(&rs);
        let cur_ood_targets: Vec<U> = cur_ood_evals
            .iter()
            .map(|oe| inner_product(oe, &eq_rs))
            .collect();

        let rows = wtns_prev.num_rows();
        if i == vc.recursive_steps - 1 {
            fs.absorb_elems(&v);
            let queries = fs.get_distinct_queries(rows, vc.level_queries[i + 1]);
            let opened_rows: Vec<Vec<U>> = queries.iter().map(|&q| wtns_prev.row(q)).collect();
            let merkle_proof = wtns_prev.tree.prove(&queries);
            recursive_openings.push(BeepLevelOpening {
                commitment: cm_prev,
                ood_evals: cur_ood_evals,
                opened_rows,
                merkle_proof,
            });
            return Ok(BeepProof {
                initial_opening: BeepLevelOpening {
                    commitment: cm_0,
                    ood_evals: ood_evals_0,
                    opened_rows: opened_rows_0,
                    merkle_proof: merkle_0,
                },
                recursive_openings,
                sumcheck_transcript,
                yr: v,
            });
        }

        // Commit next level v_{i+2} with level-(i+2) rate.
        let next_m = 1usize << vc.log_dims[i + 1];
        let next_k = 1usize << vc.ks[i + 1];
        let wtns_next = ligero_commit(&v, next_m, next_k, &config.reed_solomon_codes[i + 1]);
        let cm_next = RecursiveLigeroCommitment {
            root: wtns_next.tree.get_root(),
        };
        fs.absorb_root(&cm_next.root);

        let next_z: Vec<Vec<U>> = (0..vc.ood_samples)
            .map(|_| {
                (0..vc.log_dims[i + 1])
                    .map(|_| fs.get_challenge::<U>())
                    .collect()
            })
            .collect();
        let next_ood_evals = compute_ood_evals(&v, vc.log_dims[i + 1], vc.ks[i + 1], &next_z);
        for oe in &next_ood_evals {
            fs.absorb_elems(oe);
        }

        // Open level-(i+1) rows & glue into running basis alongside level-(i+1) OOD claims.
        let queries = fs.get_distinct_queries(rows, vc.level_queries[i + 1]);
        let alpha = fs.get_challenge::<U>();
        let opened_rows: Vec<Vec<U>> = queries.iter().map(|&q| wtns_prev.row(q)).collect();
        let sks_vks: Vec<U> = eval_sk_at_vks(1usize << vc.log_dims[i]);
        let (b_new, s_new) = induce_sumcheck_poly_auto(
            vc.log_dims[i],
            &sks_vks,
            &opened_rows,
            &rs,
            &queries,
            alpha,
        );
        fs.absorb_elem(s_new);
        let merkle_proof = wtns_prev.tree.prove(&queries);

        let beta_row = fs.get_challenge::<U>();
        for (bi, &ni) in basis.iter_mut().zip(b_new.iter()) {
            *bi = bi.add(&beta_row.mul(&ni));
        }
        for (zs, &_target) in cur_z.iter().zip(cur_ood_targets.iter()) {
            let beta = fs.get_challenge::<U>();
            let eq_z = eq_table_lsb(zs);
            for (bi, &ei) in basis.iter_mut().zip(eq_z.iter()) {
                *bi = bi.add(&beta.mul(&ei));
            }
        }

        recursive_openings.push(BeepLevelOpening {
            commitment: cm_prev,
            ood_evals: cur_ood_evals,
            opened_rows,
            merkle_proof,
        });
        wtns_prev = wtns_next;
        cm_prev = cm_next;
        cur_z = next_z;
        cur_ood_evals = next_ood_evals;
    }
    Err(LigeritoError::InvalidProof)
}

/// Evaluate `Σ_k α^k · G[q_k](r_all)` for a single Ligero level in `O(Q · log m)`.
fn eval_generator_batch<T, U>(
    sks_vks: &[T],
    queries: &[usize],
    alpha: U,
    r_all: &[U],
    m_len: usize,
) -> U
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    let mut sks_x = vec![T::zero(); sks_vks.len()];
    let mut g_row = vec![U::zero(); m_len];
    let mut apow = U::one();
    let eq_r = eq_table_lsb(r_all);
    let mut acc = U::zero();
    for &q in queries {
        let qf = T::from_bits(q as u64);
        evaluate_scaled_basis_inplace(&mut sks_x, &mut g_row, sks_vks, qf, apow);
        acc = acc.add(&inner_product(&g_row, &eq_r));
        apow = apow.mul(&alpha);
    }
    acc
}

/// Verify a [`BeepProof`] under variable-rate BEEP-Ligerito (default BLAKE3 transcript).
pub fn verify_beep<T, U>(config: &BeepVerifierConfig, proof: &BeepProof<T, U>) -> Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T>,
{
    let mut fs = FiatShamir::new_blake3();
    verify_beep_with_transcript(config, proof, &mut fs)
}

pub fn verify_beep_with_transcript<T, U, F>(
    config: &BeepVerifierConfig,
    proof: &BeepProof<T, U>,
    fs: &mut F,
) -> Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T>,
    F: Transcript,
{
    if !config.is_shape_valid() || proof.recursive_openings.len() != config.recursive_steps {
        return Ok(false);
    }
    config.absorb_into(fs);

    // Check level 0 shape.
    let m0 = 1usize << config.initial_dim;
    let k0 = 1usize << config.initial_k;
    let op0 = &proof.initial_opening;
    if op0.ood_evals.len() != config.ood_samples
        || op0.ood_evals.iter().any(|oe| oe.len() != k0)
        || op0.opened_rows.len() != config.level_queries[0]
        || op0.opened_rows.iter().any(|r| r.len() != k0)
    {
        return Ok(false);
    }
    fs.absorb_root(&op0.commitment.root);
    let z0: Vec<Vec<U>> = (0..config.ood_samples)
        .map(|_| (0..config.initial_dim).map(|_| fs.get_challenge::<U>()).collect())
        .collect();
    for oe in &op0.ood_evals {
        fs.absorb_elems(oe);
    }
    let rho_0: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge::<U>()).collect();
    let eq_rho_0 = eq_table_lsb(&rho_0);
    let ood_targets_0: Vec<U> = op0
        .ood_evals
        .iter()
        .map(|oe| inner_product(oe, &eq_rho_0))
        .collect();

    // Level 1 commitment & OOD.
    let ro0 = &proof.recursive_openings[0];
    let k1 = 1usize << config.ks[0];
    if ro0.ood_evals.len() != config.ood_samples || ro0.ood_evals.iter().any(|oe| oe.len() != k1) {
        return Ok(false);
    }
    fs.absorb_root(&ro0.commitment.root);
    let mut cur_z: Vec<Vec<U>> = (0..config.ood_samples)
        .map(|_| {
            (0..config.log_dims[0])
                .map(|_| fs.get_challenge::<U>())
                .collect()
        })
        .collect();
    for oe in &ro0.ood_evals {
        fs.absorb_elems(oe);
    }

    // Verify level 0 Merkle opening.
    let n0 = m0 << config.log_inv_rates[0];
    let queries_0 = fs.get_distinct_queries(n0, config.level_queries[0]);
    let alpha_0 = fs.get_challenge::<U>();
    let leaf_hashes_0: Vec<_> = op0
        .opened_rows
        .iter()
        .map(|r| crate::ligero::hash_row(r))
        .collect();
    let merkle_depth_0 = n0.trailing_zeros() as usize;
    if !merkle_tree::verify(
        &op0.commitment.root,
        &op0.merkle_proof,
        merkle_depth_0,
        &leaf_hashes_0,
        &queries_0,
    ) {
        return Ok(false);
    }
    let apows_0 = crate::sumcheck_polys::precompute_alpha_powers(alpha_0, queries_0.len());
    let s_0 = op0
        .opened_rows
        .iter()
        .zip(apows_0.iter())
        .fold(U::zero(), |acc, (row, ap)| {
            acc.add(&tensorized_dot_product(row, &rho_0).mul(ap))
        });
    fs.absorb_elem(s_0);

    let mut running_sum = s_0;
    let mut level_claims: Vec<(usize, Vec<usize>, U, U)> = Vec::with_capacity(config.recursive_steps);
    let mut ood_claims: Vec<(Vec<U>, U, U)> = Vec::new();
    // level 0 row claim has weight 1
    level_claims.push((0, queries_0, alpha_0, U::one()));
    for (zs, &target) in z0.iter().zip(ood_targets_0.iter()) {
        let beta = fs.get_challenge::<U>();
        running_sum = running_sum.add(&beta.mul(&target));
        ood_claims.push((zs.clone(), beta, U::one()));
    }
    let _ = &ood_claims;

    let mut sc_offset = 0usize;
    let mut all_rs: Vec<Vec<U>> = Vec::with_capacity(config.recursive_steps);
    let mut sum_history: Vec<(usize, usize, Vec<usize>, U, U)> = Vec::new();
    // Track exact fold-time basis weights: each claim starts at level `i` with `k_sum = dim_at(i)`.
    let mut row_entries: Vec<(usize, Vec<usize>, U, U)> = vec![(0, level_claims[0].1.clone(), alpha_0, U::one())];
    let mut ood_entries: Vec<(Vec<U>, U)> = ood_claims
        .iter()
        .map(|(z, b, _)| (z.clone(), *b))
        .collect();
    let _ = &mut sum_history;

    for i in 0..config.recursive_steps {
        let k_i = config.ks[i];
        if sc_offset + k_i > proof.sumcheck_transcript.len() {
            return Ok(false);
        }
        let mut rs = Vec::with_capacity(k_i);
        for _ in 0..k_i {
            let coeffs = proof.sumcheck_transcript[sc_offset];
            sc_offset += 1;
            if coeffs.0.add(&coeffs.1) != running_sum {
                return Ok(false);
            }
            fs.absorb_elem(coeffs.0);
            fs.absorb_elem(coeffs.1);
            fs.absorb_elem(coeffs.2);
            let r = fs.get_challenge::<U>();
            running_sum = eval_round_poly(coeffs, r);
            rs.push(r);
        }

        let ro = &proof.recursive_openings[i];
        let m_i = 1usize << config.log_dims[i];
        let n_i = m_i << config.log_inv_rates[i + 1];
        if ro.opened_rows.len() != config.level_queries[i + 1]
            || ro.opened_rows.iter().any(|r| r.len() != (1usize << config.ks[i]))
        {
            return Ok(false);
        }

        let eq_rs = eq_table_lsb(&rs);
        let cur_ood_targets: Vec<U> = ro
            .ood_evals
            .iter()
            .map(|oe| inner_product(oe, &eq_rs))
            .collect();

        if i == config.recursive_steps - 1 {
            // Final level checks!
            if proof.yr.len() != m_i {
                return Ok(false);
            }
            fs.absorb_elems(&proof.yr);
            let queries = fs.get_distinct_queries(n_i, config.level_queries[i + 1]);
            let leaf_hashes: Vec<_> = ro
                .opened_rows
                .iter()
                .map(|r| crate::ligero::hash_row(r))
                .collect();
            if !merkle_tree::verify(
                &ro.commitment.root,
                &ro.merkle_proof,
                n_i.trailing_zeros() as usize,
                &leaf_hashes,
                &queries,
            ) {
                return Ok(false);
            }

            // 1. Check every opened row of the final commitment matches `Enc(yr)[q]`.
            let sks_vks_last: Vec<U> = eval_sk_at_vks(m_i);
            let log_m_i = config.log_dims[i];
            for (&q, row) in queries.iter().zip(ro.opened_rows.iter()) {
                let a = subspace_evals(U::from_bits(q as u64), log_m_i, &sks_vks_last);
                let enc_q = tensor_inner(&proof.yr, &a);
                let dot_q = tensorized_dot_product(row, &rs);
                if enc_q != dot_q {
                    return Ok(false);
                }
            }

            // 2. Check the final OOD (DEEP) evaluations directly against `yr`!
            for (zs, &target) in cur_z.iter().zip(cur_ood_targets.iter()) {
                let eq_z = eq_table_lsb(zs);
                if inner_product(&proof.yr, &eq_z) != target {
                    return Ok(false);
                }
            }

            // 3. Factored O(#queries · |yr|) basis evaluation — avoids materializing length-m_0 vectors!
            all_rs.push(rs);
            let one = U::one();
            let mut actual = U::zero();

            for (entered_lvl, q_vec, alpha_lvl, weight) in &row_entries {
                let log_m_entered = config.dim_at(*entered_lvl);
                let m_entered = 1usize << log_m_entered;
                let mut suffix_rs = Vec::new();
                for r_slice in &all_rs[*entered_lvl..] {
                    suffix_rs.extend_from_slice(r_slice);
                }
                let suf_len = suffix_rs.len();
                debug_assert_eq!(m_entered >> suf_len, m_i);

                let apows = crate::sumcheck_polys::precompute_alpha_powers(*alpha_lvl, q_vec.len());
                let eval_rows = || -> U {
                    if *entered_lvl == 0 {
                        let sks_t: Vec<T> = eval_sk_at_vks(m_entered);
                        let term = |(&q, &ap): (&usize, &U)| {
                            let a_t = subspace_evals(T::from_bits(q as u64), log_m_entered, &sks_t);
                            let mut c = weight.mul(&ap);
                            for j in 0..suf_len {
                                let aj = U::from(a_t[j]);
                                c = c.mul(&one.add(&suffix_rs[j].mul(&aj.add(&one))));
                            }
                            let a_hi: Vec<U> = a_t[suf_len..].iter().copied().map(U::from).collect();
                            c.mul(&tensor_inner(&proof.yr, &a_hi))
                        };
                        #[cfg(feature = "parallel")]
                        {
                            use rayon::prelude::*;
                            q_vec.par_iter().zip(apows.par_iter()).map(term).reduce(U::zero, |x, y| x.add(&y))
                        }
                        #[cfg(not(feature = "parallel"))]
                        {
                            q_vec.iter().zip(apows.iter()).map(term).fold(U::zero(), |x, y| x.add(&y))
                        }
                    } else {
                        let sks_u: Vec<U> = eval_sk_at_vks(m_entered);
                        let term = |(&q, &ap): (&usize, &U)| {
                            let a_u = subspace_evals(U::from_bits(q as u64), log_m_entered, &sks_u);
                            let mut c = weight.mul(&ap);
                            for j in 0..suf_len {
                                c = c.mul(&one.add(&suffix_rs[j].mul(&a_u[j].add(&one))));
                            }
                            c.mul(&tensor_inner(&proof.yr, &a_u[suf_len..]))
                        };
                        #[cfg(feature = "parallel")]
                        {
                            use rayon::prelude::*;
                            q_vec.par_iter().zip(apows.par_iter()).map(term).reduce(U::zero, |x, y| x.add(&y))
                        }
                        #[cfg(not(feature = "parallel"))]
                        {
                            q_vec.iter().zip(apows.iter()).map(term).fold(U::zero(), |x, y| x.add(&y))
                        }
                    }
                };
                actual = actual.add(&eval_rows());
            }

            // Fold each previously glued OOD `eq(z, ·)` claim down to `m_i` in O(m_i) using eq splitting!
            let mut ood_basis = vec![U::zero(); m_i];
            for (z_full, beta) in &ood_entries {
                let z_len = z_full.len();
                let suf_len = z_len - config.log_dims[i];
                let mut suffix_rs = Vec::with_capacity(suf_len);
                let start_lvl = {
                    let mut found = 0usize;
                    for lvl in 0..=i {
                        if config.dim_at(lvl) == z_len {
                            found = lvl;
                            break;
                        }
                    }
                    found
                };
                for r_slice in &all_rs[start_lvl..] {
                    suffix_rs.extend_from_slice(r_slice);
                }
                let low_factor = eq_eval(&z_full[..suf_len], &suffix_rs);
                let eq_hi = eq_table_lsb(&z_full[suf_len..]);
                let scale = beta.mul(&low_factor);
                for (bf, &eh) in ood_basis.iter_mut().zip(eq_hi.iter()) {
                    *bf = bf.add(&scale.mul(&eh));
                }
            }
            actual = actual.add(&inner_product(&proof.yr, &ood_basis));
            let _ = eval_generator_batch::<T, U>;
            return Ok(actual == running_sum && sc_offset == proof.sumcheck_transcript.len());
        }

        // Intermediate level commit + OOD + row opening + glue.
        let next_ro = &proof.recursive_openings[i + 1];
        let next_k = 1usize << config.ks[i + 1];
        if next_ro.ood_evals.len() != config.ood_samples
            || next_ro.ood_evals.iter().any(|oe| oe.len() != next_k)
        {
            return Ok(false);
        }
        fs.absorb_root(&next_ro.commitment.root);
        let next_z: Vec<Vec<U>> = (0..config.ood_samples)
            .map(|_| {
                (0..config.log_dims[i + 1])
                    .map(|_| fs.get_challenge::<U>())
                    .collect()
            })
            .collect();
        for oe in &next_ro.ood_evals {
            fs.absorb_elems(oe);
        }

        let queries = fs.get_distinct_queries(n_i, config.level_queries[i + 1]);
        let alpha = fs.get_challenge::<U>();
        let leaf_hashes: Vec<_> = ro
            .opened_rows
            .iter()
            .map(|r| crate::ligero::hash_row(r))
            .collect();
        if !merkle_tree::verify(
            &ro.commitment.root,
            &ro.merkle_proof,
            n_i.trailing_zeros() as usize,
            &leaf_hashes,
            &queries,
        ) {
            return Ok(false);
        }
        let apows = crate::sumcheck_polys::precompute_alpha_powers(alpha, queries.len());
        let s_new = ro
            .opened_rows
            .iter()
            .zip(apows.iter())
            .fold(U::zero(), |acc, (row, ap)| {
                acc.add(&tensorized_dot_product(row, &rs).mul(ap))
            });
        fs.absorb_elem(s_new);

        let beta_row = fs.get_challenge::<U>();
        running_sum = running_sum.add(&beta_row.mul(&s_new));
        row_entries.push((i + 1, queries, alpha, beta_row));

        for (zs, &target) in cur_z.iter().zip(cur_ood_targets.iter()) {
            let beta = fs.get_challenge::<U>();
            running_sum = running_sum.add(&beta.mul(&target));
            ood_entries.push((zs.clone(), beta));
        }

        all_rs.push(rs);
        cur_z = next_z;
    }
    Ok(false)
}

#[cfg(all(test, feature = "std", feature = "prover"))]
mod tests {
    use super::*;
    use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

    #[test]
    fn beep_variable_rate_roundtrip_and_forgery_rejection() {
        for (cfg, vcfg) in [
            (
                beep_config_16::<BinaryElem32, BinaryElem128>(),
                beep_config_16_verifier(),
            ),
            (
                beep_config_20::<BinaryElem32, BinaryElem128>(),
                beep_config_20_verifier(),
            ),
        ] {
            let report = analyze_beep(&vcfg);
            assert!(report.min_query_bits >= 100.0, "query bits {}", report.min_query_bits);
            assert!(report.min_beep_fold_bits >= 100.0, "fold bits {}", report.min_beep_fold_bits);
            assert_eq!(report.affine_beep_fold_bits, 127.0);

            let n = 1usize << vcfg.poly_log_size();
            let poly: Vec<BinaryElem32> = (0..n)
                .map(|i| BinaryElem32::from((i as u32).wrapping_mul(0x9e37_79b1)))
                .collect();
            let proof = prove_beep(&cfg, &poly).expect("prove beep");
            assert!(verify_beep(&vcfg, &proof).expect("verify beep"));

            // Negative test 1: tamper an OOD evaluation.
            let mut bad_ood = proof.clone();
            bad_ood.initial_opening.ood_evals[0][0] =
                bad_ood.initial_opening.ood_evals[0][0].add(&BinaryElem128::one());
            assert!(!verify_beep(&vcfg, &bad_ood).unwrap());

            // Negative test 2: tamper final yr.
            let mut bad_yr = proof.clone();
            bad_yr.yr[0] = bad_yr.yr[0].add(&BinaryElem128::one());
            assert!(!verify_beep(&vcfg, &bad_yr).unwrap());

            // Negative test 3: tamper opened row.
            let mut bad_row = proof.clone();
            bad_row.initial_opening.opened_rows[0][0] =
                bad_row.initial_opening.opened_rows[0][0].add(&BinaryElem32::one());
            assert!(!verify_beep(&vcfg, &bad_row).unwrap());

            // Negative test 4: tamper sumcheck coefficient.
            let mut bad_sc = proof.clone();
            bad_sc.sumcheck_transcript[0].0 =
                bad_sc.sumcheck_transcript[0].0.add(&BinaryElem128::one());
            assert!(!verify_beep(&vcfg, &bad_sc).unwrap());
        }
    }
}
