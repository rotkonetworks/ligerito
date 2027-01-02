use crate::{
    data_structures::finalize,
    eval_proof::{
        absorb_claims, absorb_linear_claims, compute_batched_eq, EvalClaim, EvalSumcheckRound,
        LinearClaim, LinearClaimForm,
    },
    ligero::ligero_commit,
    sumcheck_polys::{fold_lsb_into_fast, product_round_coeffs_fast},
    transcript::{FiatShamir, Transcript, QUERY_GRIND_DOMAIN},
    utils::{eval_sk_at_vks, partial_eval_lift},
    FinalLigeroProof, FinalizedLigeritoProof, GrindedLigeritoProof, LigeritoProof, ProverConfig,
    RecursiveLigeroCommitment, RecursiveLigeroProof, SumcheckTranscript,
};
use binary_fields::{BinaryElem128, BinaryFieldElement, BinaryPoly128, BinaryPoly256};
use core::any::TypeId;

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

#[cfg(test)]
fn product_sumcheck_round<U: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static>(
    f: &mut Vec<U>,
    g: &mut Vec<U>,
    fs: &mut impl Transcript,
) -> ((U, U, U), U) {
    let coeffs = product_round_coeffs_fast(f, g);
    fs.absorb_elem(coeffs.0);
    fs.absorb_elem(coeffs.1);
    fs.absorb_elem(coeffs.2);
    let r = fs.get_challenge::<U>();
    fold_lsb_in_place_skip_eq(f, r);
    fold_lsb_in_place_skip_eq(g, r);
    (coeffs, r)
}

fn product_sumcheck_round_buffered<
    U: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
>(
    f: &mut Vec<U>,
    g: &mut Vec<U>,
    f_scratch: &mut Vec<U>,
    g_scratch: &mut Vec<U>,
    fs: &mut impl Transcript,
) -> ((U, U, U), U) {
    let coeffs = product_round_coeffs_fast(f, g);
    fs.absorb_elem(coeffs.0);
    fs.absorb_elem(coeffs.1);
    fs.absorb_elem(coeffs.2);
    let r = fs.get_challenge::<U>();
    if f.len() >= 8192 {
        fold_lsb_into_fast(f, f_scratch, r);
        core::mem::swap(f, f_scratch);
        fold_lsb_into_fast(g, g_scratch, r);
        core::mem::swap(g, g_scratch);
    } else {
        fold_lsb_in_place_skip_eq(f, r);
        fold_lsb_in_place_skip_eq(g, r);
    }
    (coeffs, r)
}

#[inline(always)]
fn u_to_gf128<U: bytemuck::Pod>(x: U) -> BinaryElem128 {
    *bytemuck::from_bytes::<BinaryElem128>(bytemuck::bytes_of(&x))
}

#[inline(always)]
fn gf128_to_u<U: bytemuck::Pod>(x: BinaryElem128) -> U {
    *bytemuck::from_bytes::<U>(bytemuck::bytes_of(&x))
}

/// Unreduced 256-bit accumulator for GF(2^128) product sumcheck rounds.
///
/// Accumulates `carryless_mul_128_full` outputs as raw `(hi, lo)` `u128` XOR pairs
/// and reduces modulo `x^128 + x^7 + x^2 + x + 1` once after all pairs (and threads)
/// have been XOR-reduced.
#[derive(Copy, Clone, Default)]
struct SumcheckAcc256 {
    s0_hi: u128,
    s0_lo: u128,
    s1_hi: u128,
    s1_lo: u128,
    s2_hi: u128,
    s2_lo: u128,
}

impl SumcheckAcc256 {
    #[inline(always)]
    fn add_s0(&mut self, a: BinaryPoly128, b: BinaryPoly128) {
        let (hi, lo) = binary_fields::simd::carryless_mul_128_full(a, b).split();
        self.s0_hi ^= hi.value();
        self.s0_lo ^= lo.value();
    }

    #[inline(always)]
    fn add_s1(&mut self, a: BinaryPoly128, b: BinaryPoly128) {
        let (hi, lo) = binary_fields::simd::carryless_mul_128_full(a, b).split();
        self.s1_hi ^= hi.value();
        self.s1_lo ^= lo.value();
    }

    #[inline(always)]
    fn add_s2(&mut self, a: BinaryPoly128, b: BinaryPoly128) {
        let (hi, lo) = binary_fields::simd::carryless_mul_128_full(a, b).split();
        self.s2_hi ^= hi.value();
        self.s2_lo ^= lo.value();
    }

    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn merge(self, other: Self) -> Self {
        Self {
            s0_hi: self.s0_hi ^ other.s0_hi,
            s0_lo: self.s0_lo ^ other.s0_lo,
            s1_hi: self.s1_hi ^ other.s1_hi,
            s1_lo: self.s1_lo ^ other.s1_lo,
            s2_hi: self.s2_hi ^ other.s2_hi,
            s2_lo: self.s2_lo ^ other.s2_lo,
        }
    }

    #[inline(always)]
    fn reduce<U: bytemuck::Pod>(self) -> (U, U, U) {
        let s0 = BinaryElem128::from_poly(binary_fields::simd::reduce_gf128(
            BinaryPoly256::from_parts(self.s0_hi, self.s0_lo),
        ));
        let s1 = BinaryElem128::from_poly(binary_fields::simd::reduce_gf128(
            BinaryPoly256::from_parts(self.s1_hi, self.s1_lo),
        ));
        let s2 = BinaryElem128::from_poly(binary_fields::simd::reduce_gf128(
            BinaryPoly256::from_parts(self.s2_hi, self.s2_lo),
        ));
        (gf128_to_u(s0), gf128_to_u(s1), gf128_to_u(s2))
    }
}

#[inline]
fn fold_lsb_in_place_skip_eq<U: BinaryFieldElement>(poly: &mut Vec<U>, r: U) {
    let half = poly.len() / 2;
    for i in 0..half {
        let p0 = poly[2 * i];
        let p1 = poly[2 * i + 1];
        poly[i] = if p0 == p1 {
            p0
        } else {
            p0.add(&r.mul(&p1.add(&p0)))
        };
    }
    poly.truncate(half);
}

#[cfg(feature = "hardware-accel")]
struct AxpyOuterChunk<'a> {
    q_chunk: &'a mut [BinaryElem128],
    row_w_chunk: &'a [BinaryElem128],
    col_vec: &'a [BinaryElem128],
}

#[cfg(feature = "hardware-accel")]
impl<S: binary_fields::simd::BinarySimd> binary_fields::simd::Operation<S> for AxpyOuterChunk<'_> {
    type Output = ();
    #[inline(always)]
    fn portable(self, simd: S) {
        let stride = self.col_vec.len();
        for (q_row, &rw) in self
            .q_chunk
            .chunks_exact_mut(stride)
            .zip(self.row_w_chunk.iter())
        {
            if rw != BinaryElem128::zero() {
                simd.axpy_gf128(q_row, self.col_vec, rw);
            }
        }
    }
}

#[inline]
fn axpy_outer_chunk_gf128(
    q_chunk: &mut [BinaryElem128],
    row_w_chunk: &[BinaryElem128],
    col_vec: &[BinaryElem128],
) {
    if !row_w_chunk.iter().any(|&rw| rw != BinaryElem128::zero()) {
        return;
    }
    #[cfg(feature = "hardware-accel")]
    {
        binary_fields::simd::dispatch(AxpyOuterChunk {
            q_chunk,
            row_w_chunk,
            col_vec,
        });
    }
    #[cfg(not(feature = "hardware-accel"))]
    {
        let stride = col_vec.len();
        for (q_row, &rw) in q_chunk.chunks_exact_mut(stride).zip(row_w_chunk.iter()) {
            if rw != BinaryElem128::zero() {
                binary_fields::axpy_gf128(q_row, col_vec, rw);
            }
        }
    }
}

/// Batched GF(2^128) outer-product accumulation `q[r, :] ^= row_w[r] * col_vec[:]`.
/// Dispatches SIMD target features once per thread chunk rather than once per row.
#[inline]
fn axpy_outer_rows_gf128(
    q_slice: &mut [BinaryElem128],
    row_w: &[BinaryElem128],
    col_vec: &[BinaryElem128],
) {
    let stride = col_vec.len();
    debug_assert_eq!(q_slice.len(), row_w.len() * stride);
    #[cfg(feature = "parallel")]
    if row_w.len() >= 8 && row_w.len().saturating_mul(stride) >= 4096 {
        let num_threads = rayon::current_num_threads().max(1);
        let rows_per_chunk = (row_w.len() / (num_threads * 4)).max(1);
        q_slice
            .par_chunks_mut(rows_per_chunk * stride)
            .zip(row_w.par_chunks(rows_per_chunk))
            .for_each(|(q_chunk, rw_chunk)| axpy_outer_chunk_gf128(q_chunk, rw_chunk, col_vec));
        return;
    }
    axpy_outer_chunk_gf128(q_slice, row_w, col_vec);
}

#[inline]
fn sparse_outer_rows<U: BinaryFieldElement + Send + Sync>(
    q_slice: &mut [U],
    row_w: &[U],
    stride: usize,
    nz_cols: &[(usize, U)],
) {
    let fill_chunk = |(q_chunk, rw_chunk): (&mut [U], &[U])| {
        for (q_row, &rw) in q_chunk.chunks_exact_mut(stride).zip(rw_chunk.iter()) {
            if rw == U::zero() {
                continue;
            }
            for &(c, cs) in nz_cols {
                q_row[c] = q_row[c].add(&rw.mul(&cs));
            }
        }
    };
    #[cfg(feature = "parallel")]
    if row_w.len() >= 8 && row_w.len().saturating_mul(stride) >= 4096 {
        let num_threads = rayon::current_num_threads().max(1);
        let rows_per_chunk = (row_w.len() / (num_threads * 4)).max(1);
        q_slice
            .par_chunks_mut(rows_per_chunk * stride)
            .zip(row_w.par_chunks(rows_per_chunk))
            .for_each(fill_chunk);
        return;
    }
    fill_chunk((q_slice, row_w));
}

/// Fused initial linear-claim sumcheck + `partial_eval_lift` over the first `k` lsb variables.
///
/// Materializes the batched claim weight vector `Q` directly into a flat buffer by
/// `LinearClaimForm` variant, runs round 0 directly from `poly: &[T]` lifted in registers,
/// and folds `poly` alongside `Q` across all `k` rounds so the returned `v_cur` is already
/// `partial_eval_lift(poly, &rho)` with zero redundant lift pass.
pub(crate) fn eval_claims_sumcheck_and_lift<T, U>(
    poly: &[T],
    k: usize,
    claims: &[LinearClaim<U>],
    fs: &mut impl Transcript,
) -> (Vec<U>, Vec<EvalSumcheckRound<U>>, Vec<U>, Vec<U>)
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
{
    let is_gf128 = TypeId::of::<U>() == TypeId::of::<BinaryElem128>();
    let alphas: Vec<U> = (0..claims.len()).map(|_| fs.get_challenge()).collect();
    let mut q_mat = vec![U::zero(); poly.len()];

    for (claim, &alpha) in claims.iter().zip(alphas.iter()) {
        if alpha == U::zero() {
            continue;
        }
        match &claim.form {
            LinearClaimForm::OuterProduct { row_w, col_w, .. } => {
                let cols = col_w.len();
                if cols == 0 || row_w.is_empty() || !row_w.iter().any(|&r| r != U::zero()) {
                    continue;
                }
                let nnz = col_w.iter().filter(|&&c| c != U::zero()).count();
                if nnz == 0 {
                    continue;
                }
                let num_rows = row_w.len().min(q_mat.len() / cols);
                let q_slice = &mut q_mat[..num_rows * cols];
                let row_w = &row_w[..num_rows];
                if is_gf128 && nnz * 2 >= cols {
                    let col_scaled_buf: Vec<U>;
                    let col_slice: &[U] = if alpha == U::one() {
                        col_w
                    } else {
                        col_scaled_buf = col_w
                            .iter()
                            .map(|cw| {
                                if *cw == U::zero() {
                                    U::zero()
                                } else {
                                    alpha.mul(cw)
                                }
                            })
                            .collect();
                        &col_scaled_buf
                    };
                    axpy_outer_rows_gf128(
                        bytemuck::cast_slice_mut(q_slice),
                        bytemuck::cast_slice(row_w),
                        bytemuck::cast_slice(col_slice),
                    );
                } else {
                    let mut nz_cols = Vec::with_capacity(nnz);
                    if alpha == U::one() {
                        for (c, &cw) in col_w.iter().enumerate() {
                            if cw != U::zero() {
                                nz_cols.push((c, cw));
                            }
                        }
                    } else {
                        for (c, &cw) in col_w.iter().enumerate() {
                            if cw != U::zero() {
                                nz_cols.push((c, alpha.mul(&cw)));
                            }
                        }
                    }
                    sparse_outer_rows(q_slice, row_w, cols, &nz_cols);
                }
            }
            LinearClaimForm::Elem4Outer {
                base_elem,
                row_w,
                col_w,
                basis,
                ..
            } => {
                let cols = col_w.len();
                if cols == 0 || row_w.is_empty() || !row_w.iter().any(|&r| r != U::zero()) {
                    continue;
                }
                let basis_a: [U; 4] = if alpha == U::one() {
                    *basis
                } else {
                    [
                        if basis[0] == U::zero() {
                            U::zero()
                        } else {
                            alpha.mul(&basis[0])
                        },
                        if basis[1] == U::zero() {
                            U::zero()
                        } else {
                            alpha.mul(&basis[1])
                        },
                        if basis[2] == U::zero() {
                            U::zero()
                        } else {
                            alpha.mul(&basis[2])
                        },
                        if basis[3] == U::zero() {
                            U::zero()
                        } else {
                            alpha.mul(&basis[3])
                        },
                    ]
                };
                let nz_basis = basis_a.iter().filter(|&&b| b != U::zero()).count();
                if nz_basis == 0 {
                    continue;
                }
                let nz_col_w = col_w.iter().filter(|&&cw| cw != U::zero()).count();
                if nz_col_w == 0 {
                    continue;
                }
                let row_stride = cols * 4;
                let start = base_elem * 4;
                let end = start + row_w.len() * row_stride;
                let nnz = nz_col_w * nz_basis;

                if is_gf128 && nnz * 2 >= row_stride {
                    let mut col_expanded = vec![U::zero(); row_stride];
                    for (t, &cw) in col_w.iter().enumerate() {
                        if cw == U::zero() {
                            continue;
                        }
                        let base = t * 4;
                        for d in 0..4 {
                            if basis_a[d] != U::zero() {
                                col_expanded[base + d] = cw.mul(&basis_a[d]);
                            }
                        }
                    }
                    axpy_outer_rows_gf128(
                        bytemuck::cast_slice_mut(&mut q_mat[start..end]),
                        bytemuck::cast_slice(row_w),
                        bytemuck::cast_slice(&col_expanded),
                    );
                } else {
                    let mut nz_cols = Vec::with_capacity(nnz);
                    for (t, &cw) in col_w.iter().enumerate() {
                        if cw == U::zero() {
                            continue;
                        }
                        let base = t * 4;
                        for d in 0..4 {
                            if basis_a[d] != U::zero() {
                                nz_cols.push((base + d, cw.mul(&basis_a[d])));
                            }
                        }
                    }
                    sparse_outer_rows(&mut q_mat[start..end], row_w, row_stride, &nz_cols);
                }
            }
            LinearClaimForm::Elem4Sparse { elems, basis } => {
                let basis_a: [U; 4] = [
                    if basis[0] == U::zero() {
                        U::zero()
                    } else {
                        alpha.mul(&basis[0])
                    },
                    if basis[1] == U::zero() {
                        U::zero()
                    } else {
                        alpha.mul(&basis[1])
                    },
                    if basis[2] == U::zero() {
                        U::zero()
                    } else {
                        alpha.mul(&basis[2])
                    },
                    if basis[3] == U::zero() {
                        U::zero()
                    } else {
                        alpha.mul(&basis[3])
                    },
                ];
                let mut nz_basis = [(0usize, U::zero()); 4];
                let mut nz_len = 0usize;
                for d in 0..4 {
                    if basis_a[d] != U::zero() {
                        nz_basis[nz_len] = (d, basis_a[d]);
                        nz_len += 1;
                    }
                }
                if nz_len == 0 {
                    continue;
                }
                let nz_b = &nz_basis[..nz_len];
                for &(elem_idx, coeff) in elems {
                    if coeff == U::zero() {
                        continue;
                    }
                    let base = elem_idx * 4;
                    for &(d, b) in nz_b {
                        q_mat[base + d] = q_mat[base + d].add(&coeff.mul(&b));
                    }
                }
            }
            LinearClaimForm::Sparse(weights) => {
                for &(idx, w) in weights {
                    if w != U::zero() {
                        q_mat[idx] = q_mat[idx].add(&alpha.mul(&w));
                    }
                }
            }
        }
    }

    if k == 0 {
        #[cfg(feature = "parallel")]
        let v_lifted: Vec<U> = poly.par_iter().map(|&x| U::from(x)).collect();
        #[cfg(not(feature = "parallel"))]
        let v_lifted: Vec<U> = poly.iter().map(|&x| U::from(x)).collect();
        return (Vec::new(), Vec::new(), v_lifted, q_mat);
    }

    let mut rho = Vec::with_capacity(k);
    let mut eval_rounds = Vec::with_capacity(k);

    // Round 0: fused directly from `poly: &[T]` lifted in registers and `q_mat`.
    let (s0, s1, s2) = if is_gf128 {
        let q_mat_128: &[BinaryElem128] = bytemuck::cast_slice(&q_mat);
        let round0_pair_gf128 = |mut acc: SumcheckAcc256, (vp, qp): (&[T], &[BinaryElem128])| {
            let q0 = qp[0].poly();
            let q1 = qp[1].poly();
            let q0v = q0.value();
            let q1v = q1.value();
            if (q0v | q1v) == 0 {
                return acc;
            }
            let v0 = u_to_gf128(U::from(vp[0])).poly();
            let v1 = u_to_gf128(U::from(vp[1])).poly();
            let v0v = v0.value();
            let v1v = v1.value();
            if q0v == q1v {
                if v0v != 0 {
                    acc.add_s0(v0, q0);
                }
                if v1v != 0 {
                    acc.add_s1(v1, q1);
                }
            } else {
                if q0v != 0 && v0v != 0 {
                    acc.add_s0(v0, q0);
                }
                if q1v != 0 && v1v != 0 {
                    acc.add_s1(v1, q1);
                }
                let dv = v1v ^ v0v;
                if dv != 0 {
                    acc.add_s2(BinaryPoly128::new(dv), BinaryPoly128::new(q1v ^ q0v));
                }
            }
            acc
        };
        #[cfg(feature = "parallel")]
        let acc = if poly.len() >= 4096 {
            poly.par_chunks_exact(2)
                .zip(q_mat_128.par_chunks_exact(2))
                .fold(SumcheckAcc256::default, round0_pair_gf128)
                .reduce(SumcheckAcc256::default, SumcheckAcc256::merge)
        } else {
            poly.chunks_exact(2)
                .zip(q_mat_128.chunks_exact(2))
                .fold(SumcheckAcc256::default(), round0_pair_gf128)
        };
        #[cfg(not(feature = "parallel"))]
        let acc = poly
            .chunks_exact(2)
            .zip(q_mat_128.chunks_exact(2))
            .fold(SumcheckAcc256::default(), round0_pair_gf128);
        acc.reduce::<U>()
    } else {
        let round0_pair = |acc: (U, U, U), (vp, qp): (&[T], &[U])| {
            let q0 = qp[0];
            let q1 = qp[1];
            if q0 == U::zero() && q1 == U::zero() {
                return acc;
            }
            let v0 = U::from(vp[0]);
            let v1 = U::from(vp[1]);
            let s0 = if q0 != U::zero() {
                acc.0.add(&v0.mul(&q0))
            } else {
                acc.0
            };
            let s1 = if q1 != U::zero() {
                acc.1.add(&v1.mul(&q1))
            } else {
                acc.1
            };
            let s2 = if q0 == q1 {
                acc.2
            } else {
                acc.2.add(&v1.add(&v0).mul(&q1.add(&q0)))
            };
            (s0, s1, s2)
        };
        #[cfg(feature = "parallel")]
        let res = if poly.len() >= 4096 {
            poly.par_chunks_exact(2)
                .zip(q_mat.par_chunks_exact(2))
                .fold(|| (U::zero(), U::zero(), U::zero()), round0_pair)
                .reduce(
                    || (U::zero(), U::zero(), U::zero()),
                    |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                )
        } else {
            poly.chunks_exact(2)
                .zip(q_mat.chunks_exact(2))
                .fold((U::zero(), U::zero(), U::zero()), round0_pair)
        };
        #[cfg(not(feature = "parallel"))]
        let res = poly
            .chunks_exact(2)
            .zip(q_mat.chunks_exact(2))
            .fold((U::zero(), U::zero(), U::zero()), round0_pair);
        res
    };

    fs.absorb_elem(s0);
    fs.absorb_elem(s1);
    fs.absorb_elem(s2);
    let r0 = fs.get_challenge::<U>();
    eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
    rho.push(r0);

    let fold_v0 = |vp: &[T]| {
        if vp[0] == vp[1] {
            U::from(vp[0])
        } else {
            let v0 = U::from(vp[0]);
            let v1 = U::from(vp[1]);
            v0.add(&r0.mul(&v1.add(&v0)))
        }
    };
    let fold_q0 = |qp: &[U]| {
        let p0 = qp[0];
        let p1 = qp[1];
        if p0 == p1 {
            p0
        } else {
            p0.add(&r0.mul(&p1.add(&p0)))
        }
    };
    #[cfg(feature = "parallel")]
    let (mut v_cur, mut q_cur): (Vec<U>, Vec<U>) = if poly.len() >= 4096 {
        let half0 = poly.len() / 2;
        let mut vc = vec![U::zero(); half0];
        let mut qc = vec![U::zero(); half0];
        const CHUNK: usize = 2048;
        rayon::join(
            || {
                vc.par_chunks_mut(CHUNK)
                    .zip(poly.par_chunks(CHUNK * 2))
                    .for_each(|(out, src)| {
                        for (dst, vp) in out.iter_mut().zip(src.chunks_exact(2)) {
                            *dst = fold_v0(vp);
                        }
                    });
            },
            || {
                qc.par_chunks_mut(CHUNK)
                    .zip(q_mat.par_chunks(CHUNK * 2))
                    .for_each(|(out, src)| {
                        for (dst, qp) in out.iter_mut().zip(src.chunks_exact(2)) {
                            *dst = fold_q0(qp);
                        }
                    });
            },
        );
        (vc, qc)
    } else {
        (
            poly.chunks_exact(2).map(fold_v0).collect(),
            q_mat.chunks_exact(2).map(fold_q0).collect(),
        )
    };
    #[cfg(not(feature = "parallel"))]
    let (mut v_cur, mut q_cur): (Vec<U>, Vec<U>) = (
        poly.chunks_exact(2).map(fold_v0).collect(),
        q_mat.chunks_exact(2).map(fold_q0).collect(),
    );
    drop(q_mat);

    #[cfg(feature = "parallel")]
    let (mut v_next, mut q_next): (Vec<U>, Vec<U>) = if k > 1 && v_cur.len() >= 8192 {
        let half = v_cur.len() / 2;
        (vec![U::zero(); half], vec![U::zero(); half])
    } else {
        (Vec::new(), Vec::new())
    };

    for _ in 1..k {
        let (s0, s1, s2) = if is_gf128 {
            let v_128: &[BinaryElem128] = bytemuck::cast_slice(&v_cur);
            let q_128: &[BinaryElem128] = bytemuck::cast_slice(&q_cur);
            let round_pair_gf128 =
                |mut acc: SumcheckAcc256, (vp, qp): (&[BinaryElem128], &[BinaryElem128])| {
                    let q0 = qp[0].poly();
                    let q1 = qp[1].poly();
                    let q0v = q0.value();
                    let q1v = q1.value();
                    if (q0v | q1v) == 0 {
                        return acc;
                    }
                    let v0 = vp[0].poly();
                    let v1 = vp[1].poly();
                    let v0v = v0.value();
                    let v1v = v1.value();
                    if q0v == q1v {
                        if v0v != 0 {
                            acc.add_s0(v0, q0);
                        }
                        if v1v != 0 {
                            acc.add_s1(v1, q1);
                        }
                    } else {
                        if q0v != 0 && v0v != 0 {
                            acc.add_s0(v0, q0);
                        }
                        if q1v != 0 && v1v != 0 {
                            acc.add_s1(v1, q1);
                        }
                        let dv = v1v ^ v0v;
                        if dv != 0 {
                            acc.add_s2(BinaryPoly128::new(dv), BinaryPoly128::new(q1v ^ q0v));
                        }
                    }
                    acc
                };
            #[cfg(feature = "parallel")]
            let acc = if v_cur.len() >= 4096 {
                v_128
                    .par_chunks_exact(2)
                    .zip(q_128.par_chunks_exact(2))
                    .fold(SumcheckAcc256::default, round_pair_gf128)
                    .reduce(SumcheckAcc256::default, SumcheckAcc256::merge)
            } else {
                v_128
                    .chunks_exact(2)
                    .zip(q_128.chunks_exact(2))
                    .fold(SumcheckAcc256::default(), round_pair_gf128)
            };
            #[cfg(not(feature = "parallel"))]
            let acc = v_128
                .chunks_exact(2)
                .zip(q_128.chunks_exact(2))
                .fold(SumcheckAcc256::default(), round_pair_gf128);
            acc.reduce::<U>()
        } else {
            let round_pair = |acc: (U, U, U), (vp, qp): (&[U], &[U])| {
                let q0 = qp[0];
                let q1 = qp[1];
                if q0 == U::zero() && q1 == U::zero() {
                    return acc;
                }
                let v0 = vp[0];
                let v1 = vp[1];
                let s0 = if q0 != U::zero() {
                    acc.0.add(&v0.mul(&q0))
                } else {
                    acc.0
                };
                let s1 = if q1 != U::zero() {
                    acc.1.add(&v1.mul(&q1))
                } else {
                    acc.1
                };
                let s2 = if q0 == q1 {
                    acc.2
                } else {
                    acc.2.add(&v1.add(&v0).mul(&q1.add(&q0)))
                };
                (s0, s1, s2)
            };
            #[cfg(feature = "parallel")]
            let res = if v_cur.len() >= 4096 {
                v_cur
                    .par_chunks_exact(2)
                    .zip(q_cur.par_chunks_exact(2))
                    .fold(|| (U::zero(), U::zero(), U::zero()), round_pair)
                    .reduce(
                        || (U::zero(), U::zero(), U::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                    )
            } else {
                v_cur
                    .chunks_exact(2)
                    .zip(q_cur.chunks_exact(2))
                    .fold((U::zero(), U::zero(), U::zero()), round_pair)
            };
            #[cfg(not(feature = "parallel"))]
            let res = v_cur
                .chunks_exact(2)
                .zip(q_cur.chunks_exact(2))
                .fold((U::zero(), U::zero(), U::zero()), round_pair);
            res
        };

        fs.absorb_elem(s0);
        fs.absorb_elem(s1);
        fs.absorb_elem(s2);
        let r = fs.get_challenge::<U>();
        eval_rounds.push(EvalSumcheckRound { s0, s1, s2 });
        rho.push(r);

        #[cfg(feature = "parallel")]
        if v_cur.len() >= 8192 {
            rayon::join(
                || fold_lsb_into_fast(&v_cur, &mut v_next, r),
                || fold_lsb_into_fast(&q_cur, &mut q_next, r),
            );
            core::mem::swap(&mut v_cur, &mut v_next);
            core::mem::swap(&mut q_cur, &mut q_next);
        } else {
            fold_lsb_in_place_skip_eq(&mut v_cur, r);
            fold_lsb_in_place_skip_eq(&mut q_cur, r);
        }
        #[cfg(not(feature = "parallel"))]
        {
            fold_lsb_in_place_skip_eq(&mut v_cur, r);
            fold_lsb_in_place_skip_eq(&mut q_cur, r);
        }
    }

    (rho, eval_rounds, v_cur, q_cur)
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
                    .map(|(_, v_row, q_row)| product_round_coeffs_fast(v_row, q_row))
                    .reduce(
                        || (U::zero(), U::zero(), U::zero()),
                        |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
                    )
            } else {
                active_rows
                    .iter()
                    .map(|(_, v_row, q_row)| product_round_coeffs_fast(v_row, q_row))
                    .fold((U::zero(), U::zero(), U::zero()), |a, b| {
                        (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2))
                    })
            };
            #[cfg(not(feature = "parallel"))]
            let (s0, s1, s2) = active_rows
                .iter()
                .map(|(_, v_row, q_row)| product_round_coeffs_fast(v_row, q_row))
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
                    fold_lsb_in_place_skip_eq(v_row, r);
                    fold_lsb_in_place_skip_eq(q_row, r);
                });
            } else {
                for (_, v_row, q_row) in &mut active_rows {
                    fold_lsb_in_place_skip_eq(v_row, r);
                    fold_lsb_in_place_skip_eq(q_row, r);
                }
            }
            #[cfg(not(feature = "parallel"))]
            for (_, v_row, q_row) in &mut active_rows {
                fold_lsb_in_place_skip_eq(v_row, r);
                fold_lsb_in_place_skip_eq(q_row, r);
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
        Some(mut q) => {
            let beta = fs.get_challenge::<U>();
            for (qi, bi) in q.iter_mut().zip(&b_0) {
                *qi = qi.add(&beta.mul(bi));
            }
            q
        }
    };

    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;
    let mut v_scratch = Vec::new();
    let mut basis_scratch = Vec::new();
    let mut rs = Vec::new();

    for i in 0..config.recursive_steps {
        rs.clear();
        rs.reserve(config.ks[i].saturating_sub(rs.capacity()));
        for _ in 0..config.ks[i] {
            let (coeffs, r) = product_sumcheck_round_buffered(
                &mut v,
                &mut basis,
                &mut v_scratch,
                &mut basis_scratch,
                fs,
            );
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
        for (x, y) in basis.iter_mut().zip(&b) {
            *x = x.add(&beta.mul(y));
        }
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
    if claims.iter().any(|c| !c.check_bounds(poly.len())) {
        return Err(crate::LigeritoError::InvalidProof);
    }
    absorb_linear_claims(&mut fs, &claims);

    let mut proof = LigeritoProof::<T, U>::new();
    proof.initial_ligero_cm = Some(cm_0);

    let (mut v, rho_0, eval_rounds, eval_residual): (Vec<U>, Vec<U>, Vec<EvalSumcheckRound<U>>, _) =
        if claims.is_empty() {
            let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
            (partial_eval_lift(poly, &rho), rho, Vec::new(), None)
        } else {
            let (rho, rounds, v, q_residual) =
                eval_claims_sumcheck_and_lift(poly, config.initial_k, &claims, &mut fs);
            (v, rho, rounds, Some(q_residual))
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
        Some(mut q) => {
            let beta = fs.get_challenge::<U>();
            for (qi, bi) in q.iter_mut().zip(&b_0) {
                *qi = qi.add(&beta.mul(bi));
            }
            q
        }
    };

    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;
    let mut v_scratch = Vec::new();
    let mut basis_scratch = Vec::new();
    let mut rs = Vec::new();

    for i in 0..config.recursive_steps {
        rs.clear();
        rs.reserve(config.ks[i].saturating_sub(rs.capacity()));
        for _ in 0..config.ks[i] {
            let (coeffs, r) = product_sumcheck_round_buffered(
                &mut v,
                &mut basis,
                &mut v_scratch,
                &mut basis_scratch,
                &mut fs,
            );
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
        for (x, y) in basis.iter_mut().zip(&b) {
            *x = x.add(&beta.mul(y));
        }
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
    if claims.iter().any(|c| !c.check_bounds(poly.len())) {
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

    let (mut v, rho_0, eval_rounds, eval_residual): (Vec<U>, Vec<U>, Vec<EvalSumcheckRound<U>>, _) =
        if claims.is_empty() {
            let rho: Vec<U> = (0..config.initial_k).map(|_| fs.get_challenge()).collect();
            (partial_eval_lift(poly, &rho), rho, Vec::new(), None)
        } else {
            let _p_init = prof::start("initial sumcheck rounds+lift");
            let (rho, rounds, v, q_residual) =
                eval_claims_sumcheck_and_lift(poly, config.initial_k, &claims, &mut fs);
            (v, rho, rounds, Some(q_residual))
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
        Some(mut q) => {
            let beta = fs.get_challenge::<U>();
            for (qi, bi) in q.iter_mut().zip(&b_0) {
                *qi = qi.add(&beta.mul(bi));
            }
            q
        }
    };

    let mut sumcheck_transcript = Vec::new();
    let mut wtns_prev = wtns_1;
    let mut v_scratch = Vec::new();
    let mut basis_scratch = Vec::new();
    let mut rs = Vec::new();

    for i in 0..config.recursive_steps {
        rs.clear();
        rs.reserve(config.ks[i].saturating_sub(rs.capacity()));
        let p = prof::start("recursive sumcheck rounds");
        for _ in 0..config.ks[i] {
            let (coeffs, r) = product_sumcheck_round_buffered(
                &mut v,
                &mut basis,
                &mut v_scratch,
                &mut basis_scratch,
                &mut fs,
            );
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
        for (x, y) in basis.iter_mut().zip(&b) {
            *x = x.add(&beta.mul(y));
        }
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
