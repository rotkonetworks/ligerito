#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::any::TypeId;

use crate::utils::evaluate_scaled_basis_inplace;
use binary_fields::{
    simd::{carryless_mul_128_full, reduce_gf128},
    BinaryElem128, BinaryFieldElement, BinaryPoly128, BinaryPoly256,
};

/// `⟨row, eq(challenges, ·)⟩`, binding the lsb of the column index first.
///
/// Equals `partial_eval_multilinear(row, challenges)[0]`, which is how the
/// prover folds the committed polynomial (see `ligero::poly2mat`).
pub fn tensorized_dot_product<T, U>(row: &[T], challenges: &[U]) -> U
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    assert_eq!(row.len(), 1 << challenges.len(), "row length must be 2^k");

    let mut current: Vec<U> = row.iter().map(|&x| U::from(x)).collect();
    for &r in challenges {
        let half = current.len() / 2;
        for i in 0..half {
            let (lo, hi) = (current[2 * i], current[2 * i + 1]);
            current[i] = lo.add(&r.mul(&hi.add(&lo)));
        }
        current.truncate(half);
    }
    current[0]
}

/// Round message of the product sumcheck `Σ_x f(x)·g(x)` on the lsb variable:
/// `(g(0), g(1), coefficient of X²)` of the univariate round polynomial.
pub fn product_round_coeffs<F: BinaryFieldElement>(f: &[F], g: &[F]) -> (F, F, F) {
    debug_assert_eq!(f.len(), g.len());
    let (mut s0, mut s1, mut s2) = (F::zero(), F::zero(), F::zero());
    for (fp, gp) in f.chunks_exact(2).zip(g.chunks_exact(2)) {
        s0 = s0.add(&fp[0].mul(&gp[0]));
        s1 = s1.add(&fp[1].mul(&gp[1]));
        s2 = s2.add(&fp[1].add(&fp[0]).mul(&gp[1].add(&gp[0])));
    }
    (s0, s1, s2)
}

#[derive(Copy, Clone, Default)]
struct ProductAcc256 {
    s0_hi: u128,
    s0_lo: u128,
    s1_hi: u128,
    s1_lo: u128,
    s2_hi: u128,
    s2_lo: u128,
}

impl ProductAcc256 {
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
    fn reduce<F: bytemuck::Pod>(self) -> (F, F, F) {
        let s0 = BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(
            self.s0_hi, self.s0_lo,
        )));
        let s1 = BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(
            self.s1_hi, self.s1_lo,
        )));
        let s2 = BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(
            self.s2_hi, self.s2_lo,
        )));
        (
            *bytemuck::from_bytes::<F>(bytemuck::bytes_of(&s0)),
            *bytemuck::from_bytes::<F>(bytemuck::bytes_of(&s1)),
            *bytemuck::from_bytes::<F>(bytemuck::bytes_of(&s2)),
        )
    }
}

#[inline]
fn product_round_coeffs_gf128_chunk(f: &[BinaryElem128], g: &[BinaryElem128]) -> ProductAcc256 {
    let mut acc = ProductAcc256::default();
    for (fp, gp) in f.chunks_exact(2).zip(g.chunks_exact(2)) {
        let g0 = gp[0].poly().value();
        let g1 = gp[1].poly().value();
        if g0 == 0 && g1 == 0 {
            continue;
        }
        let f0 = fp[0].poly().value();
        let f1 = fp[1].poly().value();
        if f0 != 0 && g0 != 0 {
            let (hi, lo) =
                carryless_mul_128_full(BinaryPoly128::new(f0), BinaryPoly128::new(g0)).split();
            acc.s0_hi ^= hi.value();
            acc.s0_lo ^= lo.value();
        }
        if f1 != 0 && g1 != 0 {
            let (hi, lo) =
                carryless_mul_128_full(BinaryPoly128::new(f1), BinaryPoly128::new(g1)).split();
            acc.s1_hi ^= hi.value();
            acc.s1_lo ^= lo.value();
        }
        let df = f0 ^ f1;
        let dg = g0 ^ g1;
        if df != 0 && dg != 0 {
            let (hi, lo) =
                carryless_mul_128_full(BinaryPoly128::new(df), BinaryPoly128::new(dg)).split();
            acc.s2_hi ^= hi.value();
            acc.s2_lo ^= lo.value();
        }
    }
    acc
}

#[inline]
fn product_round_coeffs_generic_chunk<F: BinaryFieldElement>(f: &[F], g: &[F]) -> (F, F, F) {
    let zero = F::zero();
    let (mut s0, mut s1, mut s2) = (zero, zero, zero);
    for (fp, gp) in f.chunks_exact(2).zip(g.chunks_exact(2)) {
        let g0 = gp[0];
        let g1 = gp[1];
        if g0 == zero && g1 == zero {
            continue;
        }
        let f0 = fp[0];
        let f1 = fp[1];
        if f0 != zero && g0 != zero {
            s0 = s0.add(&f0.mul(&g0));
        }
        if f1 != zero && g1 != zero {
            s1 = s1.add(&f1.mul(&g1));
        }
        if f0 != f1 && g0 != g1 {
            s2 = s2.add(&f1.add(&f0).mul(&g1.add(&g0)));
        }
    }
    (s0, s1, s2)
}

/// Fast product sumcheck round message with deferred GF(2^128) reduction,
/// zero/equal pair skipping, and rayon parallelism for vectors of length >= 4096.
#[allow(dead_code)]
pub(crate) fn product_round_coeffs_fast<F>(f: &[F], g: &[F]) -> (F, F, F)
where
    F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
{
    debug_assert_eq!(f.len(), g.len());
    let n = f.len() & !1;

    if TypeId::of::<F>() == TypeId::of::<BinaryElem128>() {
        let f128: &[BinaryElem128] = bytemuck::cast_slice(&f[..n]);
        let g128: &[BinaryElem128] = bytemuck::cast_slice(&g[..n]);

        #[cfg(feature = "parallel")]
        let acc = if f.len() >= 4096 {
            use rayon::prelude::*;
            const CHUNK_ELEMS: usize = 2048;
            f128.par_chunks(CHUNK_ELEMS)
                .zip(g128.par_chunks(CHUNK_ELEMS))
                .map(|(fc, gc)| product_round_coeffs_gf128_chunk(fc, gc))
                .reduce(ProductAcc256::default, ProductAcc256::merge)
        } else {
            product_round_coeffs_gf128_chunk(f128, g128)
        };

        #[cfg(not(feature = "parallel"))]
        let acc = product_round_coeffs_gf128_chunk(f128, g128);

        return acc.reduce();
    }

    #[cfg(feature = "parallel")]
    if f.len() >= 4096 {
        use rayon::prelude::*;
        const CHUNK_ELEMS: usize = 2048;
        return f[..n]
            .par_chunks(CHUNK_ELEMS)
            .zip(g[..n].par_chunks(CHUNK_ELEMS))
            .map(|(fc, gc)| product_round_coeffs_generic_chunk(fc, gc))
            .reduce(
                || (F::zero(), F::zero(), F::zero()),
                |a, b| (a.0.add(&b.0), a.1.add(&b.1), a.2.add(&b.2)),
            );
    }

    product_round_coeffs_generic_chunk(&f[..n], &g[..n])
}

/// Evaluate a round polynomial given as `(g(0), g(1), X² coefficient)` at `r`.
pub fn eval_round_poly<F: BinaryFieldElement>(coeffs: (F, F, F), r: F) -> F {
    let (s0, s1, s2) = coeffs;
    // g(X) = s0 + (s0 + s1 + s2)·X + s2·X²   (char 2)
    let lin = s0.add(&s1).add(&s2);
    s0.add(&lin.mul(&r)).add(&s2.mul(&r.mul(&r)))
}

/// Bind the lsb variable of a multilinear table to `r`.
pub fn fold_lsb<F: BinaryFieldElement>(poly: &[F], r: F) -> Vec<F> {
    poly.chunks_exact(2)
        .map(|p| p[0].add(&r.mul(&p[1].add(&p[0]))))
        .collect()
}

/// Bind the lsb variable of a multilinear table to `r` in place, avoiding allocation.
pub fn fold_lsb_in_place<F: BinaryFieldElement>(poly: &mut Vec<F>, r: F) {
    let half = poly.len() / 2;
    for i in 0..half {
        let p0 = poly[2 * i];
        let p1 = poly[2 * i + 1];
        poly[i] = p0.add(&r.mul(&p1.add(&p0)));
    }
    poly.truncate(half);
}

/// Bind the lsb variable of a multilinear table to `r`, writing into `dst`
/// (reusing its capacity), skipping equal pairs, and parallelizing when `half >= 4096`.
#[allow(dead_code)]
pub(crate) fn fold_lsb_into_fast<F: BinaryFieldElement + Send + Sync>(
    src: &[F],
    dst: &mut Vec<F>,
    r: F,
) {
    let half = src.len() / 2;
    if dst.len() < half {
        dst.resize(half, F::zero());
    } else {
        dst.truncate(half);
    }

    #[cfg(feature = "parallel")]
    if half >= 4096 {
        use rayon::prelude::*;
        const CHUNK: usize = 2048;
        dst.par_chunks_mut(CHUNK)
            .zip(src[..half * 2].par_chunks(CHUNK * 2))
            .for_each(|(out_chunk, src_chunk)| {
                for (out, p) in out_chunk.iter_mut().zip(src_chunk.chunks_exact(2)) {
                    let p0 = p[0];
                    let p1 = p[1];
                    *out = if p0 == p1 {
                        p0
                    } else {
                        p0.add(&r.mul(&p1.add(&p0)))
                    };
                }
            });
        return;
    }

    for (out, p) in dst.iter_mut().zip(src.chunks_exact(2)) {
        let p0 = p[0];
        let p1 = p[1];
        *out = if p0 == p1 {
            p0
        } else {
            p0.add(&r.mul(&p1.add(&p0)))
        };
    }
}

/// `Σ_i a[i]·b[i]`
pub fn inner_product<F: BinaryFieldElement>(a: &[F], b: &[F]) -> F {
    a.iter()
        .zip(b)
        .fold(F::zero(), |acc, (x, y)| acc.add(&x.mul(y)))
}

/// precompute powers of alpha to avoid repeated multiplications
pub fn precompute_alpha_powers<F: BinaryFieldElement>(alpha: F, n: usize) -> Vec<F> {
    let mut alpha_pows = vec![F::zero(); n];
    if n > 0 {
        alpha_pows[0] = F::one();
        for i in 1..n {
            alpha_pows[i] = alpha_pows[i - 1].mul(&alpha);
        }
    }
    alpha_pows
}

/// Batch the Ligero row checks at `sorted_queries` into one inner-product claim
/// (paper section 6.2).
///
/// Returns `(basis, enforced_sum)` with `basis = Σ_k α^k · G[q_k]` (generator
/// rows of the length-`2^n` message code) and
/// `enforced_sum = Σ_k α^k · ⟨row_k, eq(v_challenges)⟩`. For an honest
/// commitment, `⟨partial_eval(v, v_challenges), basis⟩ = enforced_sum`.
pub fn induce_sumcheck_poly<T, U>(
    n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[U],
    sorted_queries: &[usize],
    alpha: U,
) -> (Vec<U>, U)
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    let mut basis_poly = vec![U::zero(); 1 << n];
    let mut enforced_sum = U::zero();
    let alpha_pows = precompute_alpha_powers(alpha, opened_rows.len());

    // reuse allocations across iterations
    let mut local_sks_x = vec![T::zero(); sks_vks.len()];
    let mut local_basis = vec![U::zero(); 1 << n];

    for (i, (row, &query)) in opened_rows.iter().zip(sorted_queries.iter()).enumerate() {
        let dot = tensorized_dot_product(row, v_challenges);
        let contribution = dot.mul(&alpha_pows[i]);
        enforced_sum = enforced_sum.add(&contribution);

        let qf = T::from_bits(query as u64);

        // compute scaled basis (clears buffers internally)
        evaluate_scaled_basis_inplace(
            &mut local_sks_x,
            &mut local_basis,
            sks_vks,
            qf,
            alpha_pows[i],
        );

        for (j, &val) in local_basis.iter().enumerate() {
            basis_poly[j] = basis_poly[j].add(&val);
        }
    }

    (basis_poly, enforced_sum)
}

/// parallel version using thread-local accumulators (julia-style chunked parallelism)
/// divides work into contiguous chunks, one per thread, to avoid locking overhead
#[cfg(feature = "parallel")]
pub fn induce_sumcheck_poly_parallel<T, U>(
    n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[U],
    sorted_queries: &[usize],
    alpha: U,
) -> (Vec<U>, U)
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T>,
{
    use rayon::prelude::*;

    assert_eq!(opened_rows.len(), sorted_queries.len());
    let basis_size = 1usize << n;
    let alpha_pows = precompute_alpha_powers(alpha, opened_rows.len());

    let enforced_sum = opened_rows
        .par_iter()
        .zip(alpha_pows.par_iter())
        .map(|(row, &a)| tensorized_dot_product(row, v_challenges).mul(&a))
        .reduce(U::zero, |x, y| x.add(&y));

    // Row k of the batched basis is α^k · ⊗_j (1, s_j(ω_{q_k})). Split the
    // index into (hi, lo) with `split` low bits: entry = prefix_k[lo] ·
    // suffix_k[hi]. Prefixes stay in cache while each output block of
    // 2^split entries is accumulated.
    // keep ≥ 4 output blocks per thread, prefixes ≤ 2^12 entries
    let par_bits = (4 * rayon::current_num_threads()).next_power_of_two().trailing_zeros() as usize;
    let split = n.saturating_sub(par_bits).min(12);
    let tensor = |a: &[U], scale: U| {
        let mut t = vec![U::zero(); 1 << a.len()];
        t[0] = scale;
        for (j, &aj) in a.iter().enumerate() {
            let half = 1 << j;
            for i in 0..half {
                t[half + i] = t[i].mul(&aj);
            }
        }
        t
    };
    let (prefixes, suffixes): (Vec<Vec<U>>, Vec<Vec<U>>) = sorted_queries
        .par_iter()
        .zip(alpha_pows.par_iter())
        .map(|(&q, &a)| {
            let mut sks_x = vec![T::zero(); n.max(1)];
            if n > 0 {
                sks_x[0] = T::from_bits(q as u64);
                for j in 1..n {
                    let p = sks_x[j - 1];
                    sks_x[j] = p.mul(&p).add(&sks_vks[j - 1].mul(&p));
                }
            }
            let sks: Vec<U> = sks_x[..n].iter().map(|&x| U::from(x)).collect();
            (tensor(&sks[..split], a), tensor(&sks[split..], U::one()))
        })
        .unzip();

    let mut basis_poly = vec![U::zero(); basis_size];
    basis_poly
        .par_chunks_mut(1 << split)
        .enumerate()
        .for_each(|(hi, block)| {
            for (pre, suf) in prefixes.iter().zip(&suffixes) {
                let s = suf[hi];
                for (b, &p) in block.iter_mut().zip(pre) {
                    *b = b.add(&p.mul(&s));
                }
            }
        });

    (basis_poly, enforced_sum)
}

/// Internal fast path for `induce_sumcheck_poly_parallel` with `U: 'static` so
/// GF(2^128) accumulation runs all `Q` `axpy_gf128` calls inside a single SIMD
/// target-feature dispatch per output block.
#[cfg(feature = "parallel")]
pub(crate) fn induce_sumcheck_poly_parallel_fast<T, U>(
    n: usize,
    sks_vks: &[T],
    opened_rows: &[Vec<T>],
    v_challenges: &[U],
    sorted_queries: &[usize],
    alpha: U,
) -> (Vec<U>, U)
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    use rayon::prelude::*;

    assert_eq!(opened_rows.len(), sorted_queries.len());
    let basis_size = 1usize << n;
    let alpha_pows = precompute_alpha_powers(alpha, opened_rows.len());

    let enforced_sum = opened_rows
        .par_iter()
        .zip(alpha_pows.par_iter())
        .map(|(row, &a)| tensorized_dot_product(row, v_challenges).mul(&a))
        .reduce(U::zero, |x, y| x.add(&y));

    let par_bits = (4 * rayon::current_num_threads()).next_power_of_two().trailing_zeros() as usize;
    let split = n.saturating_sub(par_bits).min(12);
    let tensor = |a: &[U], scale: U| {
        let mut t = vec![U::zero(); 1 << a.len()];
        t[0] = scale;
        for (j, &aj) in a.iter().enumerate() {
            let half = 1 << j;
            for i in 0..half {
                t[half + i] = t[i].mul(&aj);
            }
        }
        t
    };
    let (prefixes, suffixes): (Vec<Vec<U>>, Vec<Vec<U>>) = sorted_queries
        .par_iter()
        .zip(alpha_pows.par_iter())
        .map(|(&q, &a)| {
            let mut sks_x = vec![T::zero(); n.max(1)];
            if n > 0 {
                sks_x[0] = T::from_bits(q as u64);
                for j in 1..n {
                    let p = sks_x[j - 1];
                    sks_x[j] = p.mul(&p).add(&sks_vks[j - 1].mul(&p));
                }
            }
            let sks: Vec<U> = sks_x[..n].iter().map(|&x| U::from(x)).collect();
            (tensor(&sks[..split], a), tensor(&sks[split..], U::one()))
        })
        .unzip();

    let mut basis_poly = vec![U::zero(); basis_size];
    #[cfg(feature = "hardware-accel")]
    {
        use binary_fields::{
            simd::{dispatch, BinarySimd, Operation},
            BinaryElem128,
        };
        use core::any::TypeId;

        if TypeId::of::<U>() == TypeId::of::<BinaryElem128>() {
            struct AxpyBlock<'a> {
                block: &'a mut [BinaryElem128],
                prefixes: &'a [Vec<BinaryElem128>],
                suffixes: &'a [Vec<BinaryElem128>],
                hi: usize,
            }
            impl<S: BinarySimd> Operation<S> for AxpyBlock<'_> {
                type Output = ();
                #[inline(always)]
                fn portable(self, simd: S) {
                    for (pre, suf) in self.prefixes.iter().zip(self.suffixes) {
                        simd.axpy_gf128(self.block, pre, suf[self.hi]);
                    }
                }
            }

            let basis_128: &mut [BinaryElem128] =
                unsafe { core::mem::transmute(basis_poly.as_mut_slice()) };
            let pre_128: &[Vec<BinaryElem128>] =
                unsafe { core::mem::transmute(prefixes.as_slice()) };
            let suf_128: &[Vec<BinaryElem128>] =
                unsafe { core::mem::transmute(suffixes.as_slice()) };
            basis_128
                .par_chunks_mut(1 << split)
                .enumerate()
                .for_each(|(hi, block)| {
                    dispatch(AxpyBlock {
                        block,
                        prefixes: pre_128,
                        suffixes: suf_128,
                        hi,
                    });
                });
            return (basis_poly, enforced_sum);
        }
    }

    basis_poly
        .par_chunks_mut(1 << split)
        .enumerate()
        .for_each(|(hi, block)| {
            for (pre, suf) in prefixes.iter().zip(&suffixes) {
                let s = suf[hi];
                for (b, &p) in block.iter_mut().zip(pre) {
                    *b = b.add(&p.mul(&s));
                }
            }
        });

    (basis_poly, enforced_sum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::eval_sk_at_vks;
    use ligerito_binary_fields::{BinaryElem128, BinaryElem32};

    #[test]
    fn test_alpha_powers() {
        let alpha = BinaryElem128::from(5);
        let powers = precompute_alpha_powers(alpha, 4);

        assert_eq!(powers[0], BinaryElem128::one());
        assert_eq!(powers[1], alpha);
        assert_eq!(powers[2], alpha.mul(&alpha));
        assert_eq!(powers[3], alpha.mul(&alpha).mul(&alpha));
    }

    #[test]
    fn test_tensorized_dot_matches_partial_eval() {
        let row: Vec<BinaryElem32> = (0..16).map(|i| BinaryElem32::from(i * 7 + 1)).collect();
        let rs: Vec<BinaryElem128> = (0..4).map(|i| BinaryElem128::from(0x1234 + i)).collect();
        let mut lifted: Vec<BinaryElem128> = row.iter().map(|&x| x.into()).collect();
        crate::utils::partial_eval_multilinear(&mut lifted, &rs);
        assert_eq!(tensorized_dot_product(&row, &rs), lifted[0]);
    }

    /// The Ligero identity the verifier relies on: for an honest commitment of
    /// `v` laid out as an `m × n` matrix, every encoded row `q ∈ [0, 4m)`
    /// satisfies `⟨row_q, eq(ρ)⟩ = Enc(partial_eval(v, ρ))[q]`, so the induced
    /// basis gives `⟨partial_eval(v, ρ), basis⟩ = enforced_sum`.
    #[cfg(feature = "prover")]
    #[test]
    fn test_induced_basis_matches_committed_rows() {
        fn check<T>(m: usize, n: usize)
        where
            T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
            BinaryElem128: From<T>,
        {
            type U = BinaryElem128;
            let log_m = m.trailing_zeros() as usize;
            let log_n = n.trailing_zeros() as usize;
            let v: Vec<T> = (0..m * n)
                .map(|i| T::from_bits((i as u64).wrapping_mul(0x9E37_79B9) ^ 0x5A5A))
                .collect();
            let rs = reed_solomon::reed_solomon::<T>(m, 4 * m);
            let w = crate::ligero::ligero_commit(&v, m, n, &rs);

            let rho: Vec<U> = (0..log_n).map(|i| U::from_bits(0xABCD_0000 + i as u64)).collect();
            let mut y: Vec<U> = v.iter().map(|&x| U::from(x)).collect();
            crate::utils::partial_eval_multilinear(&mut y, &rho);

            // all queries, including q >= m
            let queries: Vec<usize> = (0..4 * m).collect();
            let rows: Vec<Vec<T>> = queries.iter().map(|&q| w.row(q)).collect();
            let sks_vks: Vec<T> = eval_sk_at_vks(m);
            let alpha = U::from_bits(0x1357_9BDF);
            let (basis, sum) = induce_sumcheck_poly(log_m, &sks_vks, &rows, &rho, &queries, alpha);
            assert_eq!(inner_product(&y, &basis), sum);

            // and per row, with no batching
            let mut sks_x = vec![T::zero(); sks_vks.len()];
            let mut g = vec![U::zero(); m];
            for (&q, row) in queries.iter().zip(&rows) {
                crate::utils::evaluate_scaled_basis_inplace(
                    &mut sks_x,
                    &mut g,
                    &sks_vks,
                    T::from_bits(q as u64),
                    U::one(),
                );
                assert_eq!(tensorized_dot_product(row, &rho), inner_product(&y, &g), "q={q}");
            }
        }
        check::<BinaryElem32>(64, 16);
        check::<BinaryElem128>(32, 4);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_vs_sequential() {
        // Test that parallel and sequential versions produce identical results
        let n = 12; // 2^12 = 4096 elements
        let sks_vks: Vec<BinaryElem32> = eval_sk_at_vks(1 << n);

        // Create realistic test data
        let num_queries = 148;
        let v_challenges = vec![
            BinaryElem128::from(0x1234567890abcdef),
            BinaryElem128::from(0xfedcba0987654321),
        ];

        let queries: Vec<usize> = (0..num_queries).map(|i| (i * 113) % (1 << n)).collect();
        let opened_rows: Vec<Vec<BinaryElem32>> = (0..num_queries)
            .map(|i| {
                (0..4)
                    .map(|j| BinaryElem32::from((i * j + 1) as u32))
                    .collect()
            })
            .collect();

        let alpha = BinaryElem128::from(0x9ABC);

        // Run sequential version
        let (seq_basis, seq_sum) =
            induce_sumcheck_poly(n, &sks_vks, &opened_rows, &v_challenges, &queries, alpha);

        // Run parallel version
        let (par_basis, par_sum) = induce_sumcheck_poly_parallel(
            n,
            &sks_vks,
            &opened_rows,
            &v_challenges,
            &queries,
            alpha,
        );

        // Compare enforced sums
        assert_eq!(
            par_sum, seq_sum,
            "Parallel and sequential enforced sums differ"
        );

        // Compare basis polynomials element by element
        for (i, (&par_val, &seq_val)) in par_basis.iter().zip(seq_basis.iter()).enumerate() {
            if par_val != seq_val {
                println!(
                    "Mismatch at index {}: parallel={:?}, sequential={:?}",
                    i, par_val, seq_val
                );
            }
        }

        assert_eq!(
            par_basis, seq_basis,
            "Parallel and sequential basis polynomials differ"
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_sumcheck_parallel_consistency() {
        let n = 2; // 2^2 = 4 elements
        let sks_vks: Vec<BinaryElem32> = eval_sk_at_vks(1 << n);

        // 1 challenge -> Lagrange basis length = 2^1 = 2
        let v_challenges = vec![BinaryElem128::from(0xABCD)];

        let queries = vec![0, 1, 3];
        // each row must have length 2 to match Lagrange basis
        let opened_rows = vec![
            vec![BinaryElem32::from(7), BinaryElem32::from(9)],
            vec![BinaryElem32::from(11), BinaryElem32::from(13)],
            vec![BinaryElem32::from(15), BinaryElem32::from(17)],
        ];

        let alpha = BinaryElem128::from(0x1337);

        // Sequential version
        let (basis_seq, sum_seq) =
            induce_sumcheck_poly(n, &sks_vks, &opened_rows, &v_challenges, &queries, alpha);

        // Parallel version
        let (basis_par, sum_par) = induce_sumcheck_poly_parallel(
            n,
            &sks_vks,
            &opened_rows,
            &v_challenges,
            &queries,
            alpha,
        );

        // Results should be identical
        assert_eq!(
            sum_seq, sum_par,
            "Sequential and parallel sums should match"
        );
        assert_eq!(
            basis_seq, basis_par,
            "Sequential and parallel basis polynomials should match"
        );
    }

    #[test]
    fn test_empty_inputs() {
        let n = 2;
        let sks_vks: Vec<BinaryElem32> = eval_sk_at_vks(1 << n);
        let v_challenges = vec![BinaryElem128::from(1)];
        let queries: Vec<usize> = vec![];
        let opened_rows: Vec<Vec<BinaryElem32>> = vec![];
        let alpha = BinaryElem128::from(42);

        let (basis_poly, enforced_sum) =
            induce_sumcheck_poly(n, &sks_vks, &opened_rows, &v_challenges, &queries, alpha);

        // With no inputs, everything should be zero
        assert_eq!(enforced_sum, BinaryElem128::zero());
        assert!(basis_poly.iter().all(|&x| x == BinaryElem128::zero()));
    }

    /// Exercise the prefix/suffix split (n > 12) of the parallel version.
    #[cfg(feature = "parallel")]
    #[test]
    fn test_parallel_split_matches_sequential() {
        let n = 15;
        let sks_vks: Vec<BinaryElem32> = eval_sk_at_vks(1 << n);
        let v_challenges: Vec<BinaryElem128> =
            (0..3).map(|i| BinaryElem128::from_bits(0x77 + i)).collect();
        let queries: Vec<usize> = (0..40).map(|i| i * 4093 % (4 << n)).collect();
        let rows: Vec<Vec<BinaryElem32>> = (0..40)
            .map(|i| (0..8).map(|j| BinaryElem32::from((i * 8 + j) as u32 * 2654435761)).collect())
            .collect();
        let alpha = BinaryElem128::from_bits(0xDEAD_BEEF);
        let seq = induce_sumcheck_poly(n, &sks_vks, &rows, &v_challenges, &queries, alpha);
        let par = induce_sumcheck_poly_parallel(n, &sks_vks, &rows, &v_challenges, &queries, alpha);
        assert_eq!(seq, par);
    }

    #[test]
    fn test_product_round_coeffs_fast_matches_reference() {
        for &len in &[0usize, 2, 64, 4096, 16384] {
            let f128: Vec<BinaryElem128> = (0..len)
                .map(|i| {
                    if i % 7 == 0 {
                        BinaryElem128::zero()
                    } else if i % 11 == 1 && i > 0 {
                        BinaryElem128::from_bits(((i - 1) as u64).wrapping_mul(0x9E37_79B9))
                    } else {
                        BinaryElem128::from_bits((i as u64).wrapping_mul(0x9E37_79B9) ^ 0xA5A5)
                    }
                })
                .collect();
            let g128: Vec<BinaryElem128> = (0..len)
                .map(|i| {
                    if i % 6 < 2 {
                        BinaryElem128::zero()
                    } else if i % 13 == 1 && i > 0 {
                        BinaryElem128::from_bits(((i - 1) as u64).wrapping_mul(0xBF58_476D))
                    } else {
                        BinaryElem128::from_bits((i as u64).wrapping_mul(0xBF58_476D) ^ 0x5A5A)
                    }
                })
                .collect();
            assert_eq!(
                product_round_coeffs_fast(&f128, &g128),
                product_round_coeffs(&f128, &g128),
                "gf128 mismatch at len={len}"
            );

            let f32: Vec<BinaryElem32> = (0..len)
                .map(|i| {
                    if i % 5 == 0 {
                        BinaryElem32::zero()
                    } else {
                        BinaryElem32::from((i as u32).wrapping_mul(2654435761))
                    }
                })
                .collect();
            let g32: Vec<BinaryElem32> = (0..len)
                .map(|i| {
                    if i % 4 < 2 {
                        BinaryElem32::zero()
                    } else {
                        BinaryElem32::from((i as u32).wrapping_mul(2246822519))
                    }
                })
                .collect();
            assert_eq!(
                product_round_coeffs_fast(&f32, &g32),
                product_round_coeffs(&f32, &g32),
                "gf32 mismatch at len={len}"
            );
        }
    }

    #[test]
    fn test_fold_lsb_into_fast_matches_in_place() {
        let r = BinaryElem128::from_bits(0xDEAD_BEEF_CAFE_BABE);
        let mut dst = Vec::new();
        for &len in &[16384usize, 8192, 4096, 64, 2] {
            let src: Vec<BinaryElem128> = (0..len)
                .map(|i| {
                    if i % 8 < 2 {
                        BinaryElem128::from_bits(0x1234)
                    } else {
                        BinaryElem128::from_bits((i as u64).wrapping_mul(0x9E37_79B9) ^ 0x3333)
                    }
                })
                .collect();
            let mut expected = src.clone();
            fold_lsb_in_place(&mut expected, r);
            fold_lsb_into_fast(&src, &mut dst, r);
            assert_eq!(dst, expected, "fold mismatch at len={len}");
        }
    }
}
