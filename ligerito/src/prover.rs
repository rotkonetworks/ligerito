use crate::{
    data_structures::finalize,
    eval_proof::{
        absorb_claims, absorb_linear_claims, compute_batched_eq, EvalClaim, EvalSumcheckRound,
        LinearClaim,
    },
    ligero::ligero_commit,
    sumcheck_polys::{fold_lsb_in_place, product_round_coeffs},
    transcript::{FiatShamir, Transcript, QUERY_GRIND_DOMAIN},
    utils::{eval_sk_at_vks, partial_eval_lift},
    FinalLigeroProof, FinalizedLigeritoProof, GrindedLigeritoProof, LigeritoProof, ProverConfig,
    RecursiveLigeroCommitment, RecursiveLigeroProof, SumcheckTranscript,
};
use binary_fields::BinaryFieldElement;

#[cfg(feature = "parallel")]
use crate::sumcheck_polys::induce_sumcheck_poly_parallel_fast as induce_sumcheck_poly_auto;
#[cfg(not(feature = "parallel"))]
use crate::sumcheck_polys::induce_sumcheck_poly as induce_sumcheck_poly_auto;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// One sumcheck round on `Σ_x f(x)·g(x)`: absorb the round message, draw the
/// challenge, bind the lsb variable of both tables.
/// Optional per-stage wall-clock timing (`--features profile`, native only); compiles to nothing otherwise.
#[cfg(all(feature = "profile", not(target_arch = "wasm32")))]
mod prof {
    use std::time::Instant;
    pub struct Phase(Instant, &'static str);
    pub fn start(name: &'static str) -> Phase {
        Phase(Instant::now(), name)
    }
    impl Drop for Phase {
        fn drop(&mut self) {
            eprintln!("[profile]     lig: {:<34} {:>9.1} ms", self.1, self.0.elapsed().as_secs_f64() * 1e3);
        }
    }
}
#[cfg(not(all(feature = "profile", not(target_arch = "wasm32"))))]
mod prof {
    pub struct Phase;
    #[inline(always)]
    pub fn start(_: &'static str) -> Phase {
        Phase
    }
}

fn product_sumcheck_round<U: BinaryFieldElement>(
    f: &mut Vec<U>,
    g: &mut Vec<U>,
    fs: &mut impl Transcript,
) -> ((U, U, U), U) {
    let coeffs = product_round_coeffs(f, g);
    fs.absorb_elem(coeffs.0);
    fs.absorb_elem(coeffs.1);
    fs.absorb_elem(coeffs.2);
    let r = fs.get_challenge::<U>();
    fold_lsb_in_place(f, r);
    fold_lsb_in_place(g, r);
    (coeffs, r)
}

/// The Ligerito prover.
///
/// Message vectors `v_0 = poly, v_1, …` are committed as row-contiguous
/// matrices (`ligero::poly2mat`), so binding the column variables of `v_t`
/// to `ρ` is `partial_eval_multilinear(v_t, ρ)` (lsb-first). Each round:
///
/// 1. queries `Q` on the previous commitment reduce the Ligero row checks to
///    `⟨v_{t+1}, b⟩ = s` (`induce_sumcheck_poly`), glued into the running claim
///    `⟨v_{t+1}, B⟩ = sum` with a random `β`;
/// 2. a product sumcheck on `⟨v_{t+1}, B⟩` produces the challenges `ρ_{t+1}`
///    that fold `v_{t+1}` into `v_{t+2}`, the next committed message.
///
/// The last folded message is sent in the clear as `yr`; the verifier checks
/// it against the final commitment's opened rows and against the claim.
///
/// With evaluation claims `P(z_k) = v_k`, the first `initial_k` challenges come
/// from a product sumcheck on `Σ_x P(x)·Q(x)` (`Q = Σ α_k eq(z_k, ·)`) instead
/// of the transcript directly, and its residual claim is glued in as well.
fn prove_inner<T, U, F, S>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    fs: &mut F,
    select_claims: S,
) -> crate::Result<(FinalizedLigeritoProof<T, U>, Vec<EvalClaim<T>>)>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    F: Transcript,
    S: FnOnce(&mut F) -> Vec<EvalClaim<T>>,
{
    config.validate()?;
    let vcfg = config.verifier_config();
    if poly.len() != 1 << vcfg.poly_log_size() {
        return Err(crate::LigeritoError::InvalidProof);
    }

    vcfg.absorb_into(fs);
    let wtns_0 = ligero_commit(
        poly,
        config.initial_dims.0,
        config.initial_dims.1,
        &config.initial_reed_solomon,
    );
    let cm_0 = RecursiveLigeroCommitment {
        root: wtns_0.tree.get_root(),
    };
    fs.absorb_root(&cm_0.root);
    let claims = select_claims(fs);
    if claims.iter().any(|c| c.index >= poly.len()) {
        return Err(crate::LigeritoError::InvalidProof);
    }
    absorb_claims(fs, &claims);

    let mut proof = LigeritoProof::<T, U>::new();
    proof.initial_ligero_cm = Some(cm_0);

    // Bind the initial_k column variables of v_0.
    let mut eval_rounds = Vec::new();
    let (mut v, rho_0, eval_residual): (Vec<U>, Vec<U>, _) = if claims.is_empty() {
        let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
        (partial_eval_lift(poly, &rho), rho, None)
    } else {
        // Sparse active-row sumcheck: Q is supported ONLY on rows containing at least one claim,
        // so the first `initial_k` lsb folds never touch any inactive row. Bit-identical to the
        // dense sumcheck while avoiding lifting/folding the full 2^n polynomial in U.
        let alphas: Vec<U> = (0..claims.len()).map(|_| fs.get_challenge()).collect();
        let k = config.initial_k;
        let row_width = 1usize << k;
        let col_mask = row_width - 1;

        let mut active_rows: Vec<(usize, Vec<U>, Vec<U>)> = Vec::new();
        for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
            let row_idx = claim.index >> k;
            let col_idx = claim.index & col_mask;
            if let Some(entry) = active_rows.iter_mut().find(|(r, _, _)| *r == row_idx) {
                entry.2[col_idx] = entry.2[col_idx].add(&alpha);
            } else {
                let start = row_idx << k;
                let v_row: Vec<U> = poly[start..start + row_width]
                    .iter()
                    .map(|&x| U::from(x))
                    .collect();
                let mut q_row = vec![U::zero(); row_width];
                q_row[col_idx] = alpha;
                active_rows.push((row_idx, v_row, q_row));
            }
        }

        let mut rho = Vec::with_capacity(k);
        for _ in 0..k {
            #[cfg(feature = "parallel")]
            let (s0, s1, s2) = if active_rows.len() >= 16 {
                active_rows
                    .par_iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .reduce(
                        || (U::zero(), U::zero(), U::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                    )
            } else {
                active_rows
                    .iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                        (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                    })
            };
            #[cfg(not(feature = "parallel"))]
            let (s0, s1, s2) = active_rows
                .iter()
                .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                    (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                });
            fs.absorb_elem(s0);
            fs.absorb_elem(s1);
            fs.absorb_elem(s2);
            let r = fs.get_challenge::<U>();
            eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
            rho.push(r);
            #[cfg(feature = "parallel")]
            if active_rows.len() >= 16 {
                active_rows.par_iter_mut().for_each(|(_, v_row, q_row)| {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                });
            } else {
                for (_, v_row, q_row) in &mut active_rows {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (_, v_row, q_row) in &mut active_rows {
                fold_lsb_in_place(v_row, r);
                fold_lsb_in_place(q_row, r);
            }
        }

        let mut q_residual = vec![U::zero(); poly.len() >> k];
        for (row_idx, _, q_row) in active_rows {
            q_residual[row_idx] = q_row[0];
        }
        let v = partial_eval_lift(poly, &rho);
        (v, rho, Some(q_residual))
    };

    // v_1 = v_0(ρ_0, ·)
    let wtns_1 = ligero_commit(
        &v,
        config.dims[0].0,
        config.dims[0].1,
        &config.reed_solomon_codes[0],
    );
    let cm_1 = RecursiveLigeroCommitment {
        root: wtns_1.tree.get_root(),
    };
    proof.recursive_commitments.push(cm_1.clone());
    fs.absorb_root(&cm_1.root);

    let queries = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
    let alpha = fs.get_challenge::<U>();
    let opened_rows: Vec<Vec<T>> = queries.iter().map(|&q| wtns_0.row(q)).collect();
    let sks_vks: Vec<T> = eval_sk_at_vks(config.initial_dims.0);
    let (b_0, s_0) = induce_sumcheck_poly_auto(
        vcfg.initial_dim,
        &sks_vks,
        &opened_rows,
        &rho_0,
        &queries,
        alpha,
    );
    fs.absorb_elem(s_0);
    proof.initial_ligero_proof = Some(RecursiveLigeroProof {
        opened_rows,
        merkle_proof: wtns_0.tree.prove(&queries),
    });

    let mut basis = match eval_residual {
        None => b_0,
        Some(q) => {
            let beta = fs.get_challenge::<U>();
            q.iter().zip(&b_0).map(|(qi, bi)| qi.add(&beta.mul(bi))).collect()
        }
    };

    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;

    for i in 0..config.recursive_steps {
        let mut rs = Vec::with_capacity(config.ks[i]);
        for _ in 0..config.ks[i] {
            let (coeffs, r) = product_sumcheck_round(&mut v, &mut basis, fs);
            sumcheck_transcript.push(coeffs);
            rs.push(r);
        }

        let rows = wtns_prev.num_rows();

        if i == config.recursive_steps - 1 {
            fs.absorb_elems(&v);
            let queries = fs.get_distinct_queries(rows, config.num_queries);
            proof.final_ligero_proof = Some(FinalLigeroProof {
                yr: v,
                opened_rows: queries.iter().map(|&q| wtns_prev.row(q)).collect(),
                merkle_proof: wtns_prev.tree.prove(&queries),
            });
            proof.sumcheck_transcript = Some(SumcheckTranscript {
                transcript: sumcheck_transcript,
            });
            let mut proof = finalize(proof)?;
            proof.eval_rounds = eval_rounds;
            return Ok((proof, claims));
        }

        let wtns_next = ligero_commit(
            &v,
            config.dims[i + 1].0,
            config.dims[i + 1].1,
            &config.reed_solomon_codes[i + 1],
        );
        let cm_next = RecursiveLigeroCommitment {
            root: wtns_next.tree.get_root(),
        };
        proof.recursive_commitments.push(cm_next.clone());
        fs.absorb_root(&cm_next.root);

        let queries = fs.get_distinct_queries(rows, config.num_queries);
        let alpha = fs.get_challenge::<U>();
        let opened_rows: Vec<Vec<U>> = queries.iter().map(|&q| wtns_prev.row(q)).collect();
        let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
        let (b, s) = induce_sumcheck_poly_auto(
            vcfg.log_dims[i],
            &sks_vks,
            &opened_rows,
            &rs,
            &queries,
            alpha,
        );
        fs.absorb_elem(s);
        proof.recursive_proofs.push(RecursiveLigeroProof {
            opened_rows,
            merkle_proof: wtns_prev.tree.prove(&queries),
        });

        let beta = fs.get_challenge::<U>();
        basis = basis.iter().zip(&b).map(|(x, y)| x.add(&beta.mul(y))).collect();
        wtns_prev = wtns_next;
    }

    unreachable!("recursive_steps >= 1 is enforced by validate()")
}

/// Prove with a caller-supplied transcript (no evaluation claims).
pub fn prove_with_transcript<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    mut fs: impl Transcript,
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    prove_inner(config, poly, &mut fs, |_| Vec::new()).map(|(p, _)| p)
}

/// Prove the commitment together with evaluation claims `P(z_k) = v_k`.
///
/// The claims are bound to the committed polynomial: verify with
/// `verify_with_evaluations` using the same claims.
pub fn prove_with_evaluations<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    claims: &[EvalClaim<T>],
    mut fs: impl Transcript,
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    prove_inner(config, poly, &mut fs, |_| claims.to_vec()).map(|(p, _)| p)
}

/// Prove the commitment and open evaluation claims at indices chosen **after** the initial
/// polynomial commitment root is absorbed into the Fiat-Shamir transcript.
///
/// Verify with `verify_with_post_commit_claims` using the same `select_indices` closure.
pub fn prove_with_post_commit_claims<T, U, F, S>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    mut fs: F,
    select_indices: S,
) -> crate::Result<(FinalizedLigeritoProof<T, U>, Vec<EvalClaim<T>>)>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    F: Transcript,
    S: FnOnce(&mut F) -> Vec<usize>,
{
    prove_inner(config, poly, &mut fs, |tr| {
        select_indices(tr)
            .into_iter()
            .map(|index| EvalClaim {
                index,
                value: if index < poly.len() { poly[index] } else { T::zero() },
            })
            .collect()
    })
}

/// Prove the commitment and open arbitrary post-commit linear / multilinear claims
/// `Σ_{(idx, w)} w · P[idx] == value` whose weights and values are derived **after**
/// `cm_0.root` is absorbed into `fs` (enabling commit-then-sumcheck-then-open R1CS binding!).
pub fn prove_with_post_commit_linear_claims<T, U, F, S, R>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    mut fs: F,
    select_claims: S,
) -> crate::Result<(FinalizedLigeritoProof<T, U>, R)>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    F: Transcript,
    S: FnOnce(&mut F, &[u8; 32]) -> crate::Result<(Vec<LinearClaim<U>>, R)>,
{
    config.validate()?;
    let vcfg = config.verifier_config();
    if poly.len() != 1 << vcfg.poly_log_size() {
        return Err(crate::LigeritoError::InvalidProof);
    }

    vcfg.absorb_into(&mut fs);
    let wtns_0 = ligero_commit(
        poly,
        config.initial_dims.0,
        config.initial_dims.1,
        &config.initial_reed_solomon,
    );
    let cm_0_root = wtns_0.tree.get_root();
    let cm_0 = RecursiveLigeroCommitment {
        root: cm_0_root.clone(),
    };
    fs.absorb_root(&cm_0.root);
    let root_bytes = cm_0_root.root.unwrap_or([0u8; 32]);
    let (claims, aux) = select_claims(&mut fs, &root_bytes)?;
    if claims
        .iter()
        .any(|c| c.weights.iter().any(|(idx, _)| *idx >= poly.len()))
    {
        return Err(crate::LigeritoError::InvalidProof);
    }
    absorb_linear_claims(&mut fs, &claims);

    let mut proof = LigeritoProof::<T, U>::new();
    proof.initial_ligero_cm = Some(cm_0);

    let mut eval_rounds = Vec::new();
    let (mut v, rho_0, eval_residual): (Vec<U>, Vec<U>, _) = if claims.is_empty() {
        let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
        (partial_eval_lift(poly, &rho), rho, None)
    } else {
        let alphas: Vec<U> = (0..claims.len()).map(|_| fs.get_challenge()).collect();
        let k = config.initial_k;
        let row_width = 1usize << k;
        let col_mask = row_width - 1;
        let num_rows = poly.len() >> k;

        let mut row_slot: Vec<Option<usize>> = vec![None; num_rows];
        let mut active_rows: Vec<(usize, Vec<U>, Vec<U>)> = Vec::new();
        for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
            for &(idx, w) in &claim.weights {
                if w == U::zero() {
                    continue;
                }
                let contrib = alpha.mul(&w);
                let row_idx = idx >> k;
                let col_idx = idx & col_mask;
                if let Some(pos) = row_slot[row_idx] {
                    active_rows[pos].2[col_idx] = active_rows[pos].2[col_idx].add(&contrib);
                } else {
                    let start = row_idx << k;
                    let v_row: Vec<U> = poly[start..start + row_width]
                        .iter()
                        .map(|&x| U::from(x))
                        .collect();
                    let mut q_row = vec![U::zero(); row_width];
                    q_row[col_idx] = contrib;
                    row_slot[row_idx] = Some(active_rows.len());
                    active_rows.push((row_idx, v_row, q_row));
                }
            }
        }

        let mut rho = Vec::with_capacity(k);
        for _ in 0..k {
            #[cfg(feature = "parallel")]
            let (s0, s1, s2) = if active_rows.len() >= 16 {
                active_rows
                    .par_iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .reduce(
                        || (U::zero(), U::zero(), U::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                    )
            } else {
                active_rows
                    .iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                        (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                    })
            };
            #[cfg(not(feature = "parallel"))]
            let (s0, s1, s2) = active_rows
                .iter()
                .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                    (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                });
            fs.absorb_elem(s0);
            fs.absorb_elem(s1);
            fs.absorb_elem(s2);
            let r = fs.get_challenge::<U>();
            eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
            rho.push(r);
            #[cfg(feature = "parallel")]
            if active_rows.len() >= 16 {
                active_rows.par_iter_mut().for_each(|(_, v_row, q_row)| {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                });
            } else {
                for (_, v_row, q_row) in &mut active_rows {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (_, v_row, q_row) in &mut active_rows {
                fold_lsb_in_place(v_row, r);
                fold_lsb_in_place(q_row, r);
            }
        }

        let mut q_residual = vec![U::zero(); num_rows];
        for (row_idx, _, q_row) in active_rows {
            q_residual[row_idx] = q_row[0];
        }
        let v = partial_eval_lift(poly, &rho);
        (v, rho, Some(q_residual))
    };

    let wtns_1 = ligero_commit(
        &v,
        config.dims[0].0,
        config.dims[0].1,
        &config.reed_solomon_codes[0],
    );
    let cm_1 = RecursiveLigeroCommitment {
        root: wtns_1.tree.get_root(),
    };
    proof.recursive_commitments.push(cm_1.clone());
    fs.absorb_root(&cm_1.root);

    let queries = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
    let alpha = fs.get_challenge::<U>();
    let opened_rows: Vec<Vec<T>> = queries.iter().map(|&q| wtns_0.row(q)).collect();
    let sks_vks: Vec<T> = eval_sk_at_vks(config.initial_dims.0);
    let (b_0, s_0) = induce_sumcheck_poly_auto(
        vcfg.initial_dim,
        &sks_vks,
        &opened_rows,
        &rho_0,
        &queries,
        alpha,
    );
    fs.absorb_elem(s_0);
    proof.initial_ligero_proof = Some(RecursiveLigeroProof {
        opened_rows,
        merkle_proof: wtns_0.tree.prove(&queries),
    });

    let mut basis = match eval_residual {
        None => b_0,
        Some(q) => {
            let beta = fs.get_challenge::<U>();
            q.iter()
                .zip(&b_0)
                .map(|(qi, bi)| qi.add(&beta.mul(bi)))
                .collect()
        }
    };

    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;

    for i in 0..config.recursive_steps {
        let mut rs = Vec::with_capacity(config.ks[i]);
        for _ in 0..config.ks[i] {
            let (coeffs, r) = product_sumcheck_round(&mut v, &mut basis, &mut fs);
            sumcheck_transcript.push(coeffs);
            rs.push(r);
        }

        let rows = wtns_prev.num_rows();

        if i == config.recursive_steps - 1 {
            fs.absorb_elems(&v);
            let queries = fs.get_distinct_queries(rows, config.num_queries);
            proof.final_ligero_proof = Some(FinalLigeroProof {
                yr: v,
                opened_rows: queries.iter().map(|&q| wtns_prev.row(q)).collect(),
                merkle_proof: wtns_prev.tree.prove(&queries),
            });
            proof.sumcheck_transcript = Some(SumcheckTranscript {
                transcript: sumcheck_transcript,
            });
            let mut proof = finalize(proof)?;
            proof.eval_rounds = eval_rounds;
            return Ok((proof, aux));
        }

        let wtns_next = ligero_commit(
            &v,
            config.dims[i + 1].0,
            config.dims[i + 1].1,
            &config.reed_solomon_codes[i + 1],
        );
        let cm_next = RecursiveLigeroCommitment {
            root: wtns_next.tree.get_root(),
        };
        proof.recursive_commitments.push(cm_next.clone());
        fs.absorb_root(&cm_next.root);

        let queries = fs.get_distinct_queries(rows, config.num_queries);
        let alpha = fs.get_challenge::<U>();
        let opened_rows: Vec<Vec<U>> = queries.iter().map(|&q| wtns_prev.row(q)).collect();
        let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
        let (b, s) = induce_sumcheck_poly_auto(
            vcfg.log_dims[i],
            &sks_vks,
            &opened_rows,
            &rs,
            &queries,
            alpha,
        );
        fs.absorb_elem(s);
        proof.recursive_proofs.push(RecursiveLigeroProof {
            opened_rows,
            merkle_proof: wtns_prev.tree.prove(&queries),
        });

        let beta = fs.get_challenge::<U>();
        basis = basis
            .iter()
            .zip(&b)
            .map(|(x, y)| x.add(&beta.mul(y)))
            .collect();
        wtns_prev = wtns_next;
    }

    unreachable!("recursive_steps >= 1 is enforced by validate()")
}

fn prove_linear_claims_inner<T, U, S, R>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    mut fs: FiatShamir,
    grind_bits: u32,
    use_eval_claim_domain: bool,
    select_claims: S,
) -> crate::Result<(FinalizedLigeritoProof<T, U>, Vec<u64>, R)>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    S: FnOnce(&mut FiatShamir, &[u8; 32]) -> crate::Result<(Vec<LinearClaim<U>>, R)>,
{
    config.validate_with_grind(grind_bits)?;
    let vcfg = config.verifier_config();
    if poly.len() != 1 << vcfg.poly_log_size() {
        return Err(crate::LigeritoError::InvalidProof);
    }

    vcfg.absorb_into(&mut fs);
    let p = prof::start("commit L0 (RS encode + merkle)");
    let wtns_0 = ligero_commit(
        poly,
        config.initial_dims.0,
        config.initial_dims.1,
        &config.initial_reed_solomon,
    );
    drop(p);
    let cm_0_root = wtns_0.tree.get_root();
    let cm_0 = RecursiveLigeroCommitment {
        root: cm_0_root.clone(),
    };
    fs.absorb_root(&cm_0.root);
    let root_bytes = cm_0_root.root.unwrap_or([0u8; 32]);
    let p = prof::start("select_claims (caller)");
    let (claims, aux) = select_claims(&mut fs, &root_bytes)?;
    drop(p);
    if claims
        .iter()
        .any(|c| c.weights.iter().any(|(idx, _)| *idx >= poly.len()))
    {
        return Err(crate::LigeritoError::InvalidProof);
    }
    if use_eval_claim_domain && claims.is_empty() {
        absorb_claims::<T>(&mut fs, &[]);
    } else {
        absorb_linear_claims(&mut fs, &claims);
    }

    let mut proof = LigeritoProof::<T, U>::new();
    proof.initial_ligero_cm = Some(cm_0);
    let mut grind_nonces = Vec::with_capacity(config.recursive_steps + 1);

    let mut eval_rounds = Vec::new();
    let (mut v, rho_0, eval_residual): (Vec<U>, Vec<U>, _) = if claims.is_empty() {
        let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
        (partial_eval_lift(poly, &rho), rho, None)
    } else {
        let _p_init = prof::start("initial sumcheck rounds+lift");
        let alphas: Vec<U> = (0..claims.len()).map(|_| fs.get_challenge()).collect();
        let k = config.initial_k;
        let row_width = 1usize << k;
        let col_mask = row_width - 1;
        let num_rows = poly.len() >> k;

        let mut row_slot: Vec<Option<usize>> = vec![None; num_rows];
        let mut active_rows: Vec<(usize, Vec<U>, Vec<U>)> = Vec::new();
        for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
            for &(idx, w) in &claim.weights {
                if w == U::zero() {
                    continue;
                }
                let contrib = alpha.mul(&w);
                let row_idx = idx >> k;
                let col_idx = idx & col_mask;
                if let Some(pos) = row_slot[row_idx] {
                    active_rows[pos].2[col_idx] = active_rows[pos].2[col_idx].add(&contrib);
                } else {
                    let start = row_idx << k;
                    let v_row: Vec<U> = poly[start..start + row_width]
                        .iter()
                        .map(|&x| U::from(x))
                        .collect();
                    let mut q_row = vec![U::zero(); row_width];
                    q_row[col_idx] = contrib;
                    row_slot[row_idx] = Some(active_rows.len());
                    active_rows.push((row_idx, v_row, q_row));
                }
            }
        }

        let mut rho = Vec::with_capacity(k);
        for _ in 0..k {
            #[cfg(feature = "parallel")]
            let (s0, s1, s2) = if active_rows.len() >= 16 {
                active_rows
                    .par_iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .reduce(
                        || (U::zero(), U::zero(), U::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                    )
            } else {
                active_rows
                    .iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                    .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                        (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                    })
            };
            #[cfg(not(feature = "parallel"))]
            let (s0, s1, s2) = active_rows
                .iter()
                .map(|(_, v_row, q_row)| product_round_coeffs(v_row, q_row))
                .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                    (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                });
            fs.absorb_elem(s0);
            fs.absorb_elem(s1);
            fs.absorb_elem(s2);
            let r = fs.get_challenge::<U>();
            eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
            rho.push(r);
            #[cfg(feature = "parallel")]
            if active_rows.len() >= 16 {
                active_rows.par_iter_mut().for_each(|(_, v_row, q_row)| {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                });
            } else {
                for (_, v_row, q_row) in &mut active_rows {
                    fold_lsb_in_place(v_row, r);
                    fold_lsb_in_place(q_row, r);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (_, v_row, q_row) in &mut active_rows {
                fold_lsb_in_place(v_row, r);
                fold_lsb_in_place(q_row, r);
            }
        }

        let mut q_residual = vec![U::zero(); num_rows];
        for (row_idx, _, q_row) in active_rows {
            q_residual[row_idx] = q_row[0];
        }
        let v = partial_eval_lift(poly, &rho);
        (v, rho, Some(q_residual))
    };

    let p = prof::start("commit L1 (RS encode + merkle)");
    let wtns_1 = ligero_commit(
        &v,
        config.dims[0].0,
        config.dims[0].1,
        &config.reed_solomon_codes[0],
    );
    drop(p);
    let cm_1 = RecursiveLigeroCommitment {
        root: wtns_1.tree.get_root(),
    };
    proof.recursive_commitments.push(cm_1.clone());
    fs.absorb_root(&cm_1.root);

    if grind_bits > 0 {
        grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
    }
    let queries = fs.get_distinct_queries(wtns_0.num_rows(), config.num_queries);
    let alpha = fs.get_challenge::<U>();
    let opened_rows: Vec<Vec<T>> = queries.iter().map(|&q| wtns_0.row(q)).collect();
    let p = prof::start("induce sumcheck poly L0");
    let sks_vks: Vec<T> = eval_sk_at_vks(config.initial_dims.0);
    let (b_0, s_0) = induce_sumcheck_poly_auto(
        vcfg.initial_dim,
        &sks_vks,
        &opened_rows,
        &rho_0,
        &queries,
        alpha,
    );
    drop(p);
    fs.absorb_elem(s_0);
    let p = prof::start("merkle open L0");
    proof.initial_ligero_proof = Some(RecursiveLigeroProof {
        opened_rows,
        merkle_proof: wtns_0.tree.prove(&queries),
    });
    drop(p);

    let mut basis = match eval_residual {
        None => b_0,
        Some(q) => {
            let beta = fs.get_challenge::<U>();
            q.iter()
                .zip(&b_0)
                .map(|(qi, bi)| qi.add(&beta.mul(bi)))
                .collect()
        }
    };

    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;

    for i in 0..config.recursive_steps {
        let mut rs = Vec::with_capacity(config.ks[i]);
        let p = prof::start("recursive sumcheck rounds");
        for _ in 0..config.ks[i] {
            let (coeffs, r) = product_sumcheck_round(&mut v, &mut basis, &mut fs);
            sumcheck_transcript.push(coeffs);
            rs.push(r);
        }
        drop(p);

        let rows = wtns_prev.num_rows();

        if i == config.recursive_steps - 1 {
            fs.absorb_elems(&v);
            if grind_bits > 0 {
                grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
            }
            let queries = fs.get_distinct_queries(rows, config.num_queries);
            proof.final_ligero_proof = Some(FinalLigeroProof {
                yr: v,
                opened_rows: queries.iter().map(|&q| wtns_prev.row(q)).collect(),
                merkle_proof: wtns_prev.tree.prove(&queries),
            });
            proof.sumcheck_transcript = Some(SumcheckTranscript {
                transcript: sumcheck_transcript,
            });
            let mut proof = finalize(proof)?;
            proof.eval_rounds = eval_rounds;
            return Ok((proof, grind_nonces, aux));
        }

        let p = prof::start("commit Lk (RS encode + merkle)");
        let wtns_next = ligero_commit(
            &v,
            config.dims[i + 1].0,
            config.dims[i + 1].1,
            &config.reed_solomon_codes[i + 1],
        );
        drop(p);
        let cm_next = RecursiveLigeroCommitment {
            root: wtns_next.tree.get_root(),
        };
        proof.recursive_commitments.push(cm_next.clone());
        fs.absorb_root(&cm_next.root);

        if grind_bits > 0 {
            grind_nonces.push(fs.grind(QUERY_GRIND_DOMAIN, grind_bits));
        }
        let queries = fs.get_distinct_queries(rows, config.num_queries);
        let alpha = fs.get_challenge::<U>();
        let opened_rows: Vec<Vec<U>> = queries.iter().map(|&q| wtns_prev.row(q)).collect();
        let sks_vks: Vec<U> = eval_sk_at_vks(config.dims[i].0);
        let (b, s) = induce_sumcheck_poly_auto(
            vcfg.log_dims[i],
            &sks_vks,
            &opened_rows,
            &rs,
            &queries,
            alpha,
        );
        fs.absorb_elem(s);
        proof.recursive_proofs.push(RecursiveLigeroProof {
            opened_rows,
            merkle_proof: wtns_prev.tree.prove(&queries),
        });

        let beta = fs.get_challenge::<U>();
        basis = basis
            .iter()
            .zip(&b)
            .map(|(x, y)| x.add(&beta.mul(y)))
            .collect();
        wtns_prev = wtns_next;
    }

    unreachable!("recursive_steps >= 1 is enforced by validate()")
}

/// Prove a polynomial commitment with per-phase Fiat-Shamir proof-of-work grinding
/// (`grind_bits` trailing zero bits per query phase) using the default BLAKE3 transcript.
pub fn prove_grinded<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    grind_bits: u32,
) -> crate::Result<GrindedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    let (proof, grind_nonces, _) = prove_linear_claims_inner(
        config,
        poly,
        FiatShamir::new_blake3(),
        grind_bits,
        true,
        |_, _| Ok((Vec::new(), ())),
    )?;
    Ok(GrindedLigeritoProof {
        grind_bits,
        grind_nonces,
        proof,
    })
}

/// Prove a polynomial commitment with post-commit linear claims AND per-phase Fiat-Shamir grinding.
pub fn prove_grinded_with_post_commit_linear_claims<T, U, S, R>(
    config: &ProverConfig<T, U>,
    poly: &[T],
    fs: FiatShamir,
    grind_bits: u32,
    select_claims: S,
) -> crate::Result<(GrindedLigeritoProof<T, U>, R)>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    S: FnOnce(&mut FiatShamir, &[u8; 32]) -> crate::Result<(Vec<LinearClaim<U>>, R)>,
{
    let (proof, grind_nonces, aux) =
        prove_linear_claims_inner(config, poly, fs, grind_bits, false, select_claims)?;
    Ok((
        GrindedLigeritoProof {
            grind_bits,
            grind_nonces,
            proof,
        },
        aux,
    ))
}

/// Main prover function using default bare-metal BLAKE3 sponge transcript
pub fn prove<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    prove_blake3(config, poly)
}

/// Prover using the bare-metal BLAKE3 sponge transcript (default; verify with `verify` / `verify_blake3`)
pub fn prove_blake3<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    let fs = FiatShamir::new_blake3();
    prove_with_transcript(config, poly, fs)
}

/// Prover using the SHA-256 transcript (verify with `verify_sha256`)
pub fn prove_sha256<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    let fs = FiatShamir::new_sha256(1234);
    prove_with_transcript(config, poly, fs)
}

/// Prover function using BLAKE2b transcript (for Substrate runtime compatibility)
///
/// Proofs generated with this function must be verified using `verify_blake2b()`
/// or `verify_complete_blake2b()`.
#[cfg(feature = "transcript-blake2b")]
pub fn prove_blake2b<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    let fs = FiatShamir::new_blake2b();
    prove_with_transcript(config, poly, fs)
}

/// Same as `prove` (kept for API compatibility).
pub fn prove_debug<T, U>(
    config: &ProverConfig<T, U>,
    poly: &[T],
) -> crate::Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    prove(config, poly)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configs::hardcoded_config_12;
    use ligerito_binary_fields::{BinaryElem128, BinaryElem32};
    use std::marker::PhantomData;

    #[test]
    fn test_product_sumcheck_round() {
        use crate::sumcheck_polys::{eval_round_poly, inner_product};
        type U = BinaryElem128;
        let mut f: Vec<U> = (0..8).map(|i| U::from_bits(3 * i + 1)).collect();
        let mut g: Vec<U> = (0..8).map(|i| U::from_bits(5 * i + 2)).collect();
        let claim = inner_product(&f, &g);
        let mut fs = FiatShamir::new_sha256(0);
        let ((s0, s1, s2), r) = product_sumcheck_round(&mut f, &mut g, &mut fs);
        assert_eq!(s0.add(&s1), claim);
        assert_eq!(eval_round_poly((s0, s1, s2), r), inner_product(&f, &g));
    }

    #[test]
    fn test_simple_prove() {
        let config = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);

        // Test with all ones polynomial
        let poly = vec![BinaryElem32::one(); 1 << 12];

        // This should not panic
        let proof = prove(&config, &poly);
        assert!(proof.is_ok(), "Simple proof generation should succeed");
    }

    #[test]
    fn test_sumcheck_consistency_in_prover() {
        let config = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);

        let poly = vec![BinaryElem32::zero(); 1 << 12];
        let proof = prove(&config, &poly);
        assert!(proof.is_ok(), "Zero polynomial proof should succeed");

        let mut poly = vec![BinaryElem32::zero(); 1 << 12];
        poly[0] = BinaryElem32::one();
        poly[1] = BinaryElem32::from(2);
        let proof = prove(&config, &poly);
        assert!(proof.is_ok(), "Simple pattern proof should succeed");
    }

    #[test]
    fn test_prove_with_evaluations() {
        use crate::eval_proof::EvalClaim;

        let config = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = crate::hardcoded_config_12_verifier();

        // polynomial with known values
        let mut poly = vec![BinaryElem32::zero(); 1 << 12];
        poly[0] = BinaryElem32::from(42);
        poly[7] = BinaryElem32::from(99);
        poly[100] = BinaryElem32::from(255);

        // claim: P(0) = 42, P(7) = 99, P(100) = 255
        let claims = vec![
            EvalClaim {
                index: 0,
                value: BinaryElem32::from(42),
            },
            EvalClaim {
                index: 7,
                value: BinaryElem32::from(99),
            },
            EvalClaim {
                index: 100,
                value: BinaryElem32::from(255),
            },
        ];

        // prove
        let fs = FiatShamir::new_sha256(0);
        let proof = prove_with_evaluations(&config, &poly, &claims, fs);
        assert!(proof.is_ok(), "prove_with_evaluations should succeed");
        let proof = proof.unwrap();
        assert_eq!(
            proof.eval_rounds.len(),
            verifier_config.initial_k,
            "eval sumcheck runs over the initial_k column variables"
        );

        // verify
        let fs = FiatShamir::new_sha256(0);
        let result = crate::verifier::verify_with_evaluations::<BinaryElem32, BinaryElem128>(
            &verifier_config,
            &proof,
            &claims,
            fs,
        );
        assert!(result.unwrap(), "honest evaluation proof should verify");
    }

    #[test]
    fn test_prove_with_evaluations_wrong_claim_fails() {
        use crate::eval_proof::EvalClaim;

        let config = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = crate::hardcoded_config_12_verifier();

        let mut poly = vec![BinaryElem32::zero(); 1 << 12];
        poly[5] = BinaryElem32::from(77);

        // wrong claim: P(5) = 88 (actual is 77)
        let claims = vec![EvalClaim {
            index: 5,
            value: BinaryElem32::from(88),
        }];

        // prove (prover uses actual polynomial, eval sumcheck computes from actual values)
        let fs = FiatShamir::new_sha256(0);
        let proof = prove_with_evaluations(&config, &poly, &claims, fs).unwrap();

        // verify with wrong claim — eval sumcheck should fail
        let fs = FiatShamir::new_sha256(0);
        let result = crate::verifier::verify_with_evaluations::<BinaryElem32, BinaryElem128>(
            &verifier_config,
            &proof,
            &claims,
            fs,
        )
        .unwrap();

        // target (α·88) ≠ actual sum (α·77)
        assert!(!result, "wrong eval claim should fail verification");
    }
}
