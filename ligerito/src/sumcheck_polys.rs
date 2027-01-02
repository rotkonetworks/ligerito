#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::any::TypeId;

use crate::utils::evaluate_scaled_basis_inplace;
use binary_fields::{
    simd::{carryless_mul_128_full, reduce_gf128},
    BinaryElem128, BinaryFieldElement, BinaryPoly128, BinaryPoly256,
};

#[inline]
fn dot_with_eq_generic<T, U>(row: &[T], eq: &[U]) -> U
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T>,
{
    assert_eq!(row.len(), eq.len(), "row length must be 2^k");
    let zero_t = T::zero();
    let zero_u = U::zero();
    let mut acc = zero_u;
    for (&x, &e) in row.iter().zip(eq.iter()) {
        if x != zero_t && e != zero_u {
            acc = acc.add(&U::from(x).mul(&e));
        }
    }
    acc
}

/// `⟨row, eq⟩` without allocating, using deferred GF(2^128) reduction when `U = BinaryElem128`.
#[allow(dead_code)]
#[inline]
pub(crate) fn tensorized_dot_product_with_eq<T, U>(row: &[T], eq: &[U]) -> U
where
    T: BinaryFieldElement,
    U: BinaryFieldElement + From<T> + 'static,
{
    assert_eq!(row.len(), eq.len(), "row length must be 2^k");
    if TypeId::of::<U>() == TypeId::of::<BinaryElem128>() {
        // SAFETY: `TypeId` check proves `U` is `BinaryElem128`.
        let eq128: &[BinaryElem128] =
            unsafe { core::slice::from_raw_parts(eq.as_ptr() as *const BinaryElem128, eq.len()) };
        let zero_t = T::zero();
        let mut acc_hi = 0u128;
        let mut acc_lo = 0u128;
        for (&x, &e) in row.iter().zip(eq128.iter()) {
            let ev = e.poly().value();
            if x != zero_t && ev != 0 {
                let xu: U = U::from(x);
                // SAFETY: `TypeId` check proves `U` is `BinaryElem128`.
                let x128: BinaryElem128 = unsafe { core::mem::transmute_copy(&xu) };
                let (hi, lo) =
                    carryless_mul_128_full(x128.poly(), BinaryPoly128::new(ev)).split();
                acc_hi ^= hi.value();
                acc_lo ^= lo.value();
            }
        }
        let reduced = BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(
            acc_hi, acc_lo,
        )));
        // SAFETY: `TypeId` check proves `U` is `BinaryElem128`.
        return unsafe { core::mem::transmute_copy(&reduced) };
    }
    dot_with_eq_generic(row, eq)
}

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

    if challenges.len() <= 8 {
        let mut eq = [U::zero(); 256];
        eq[0] = U::one();
        for (j, &r) in challenges.iter().enumerate() {
            let half = 1 << j;
            let one_r = U::one().add(&r);
            let (lo, hi) = eq.split_at_mut(half);
            for (lo_i, hi_i) in lo.iter_mut().zip(hi[..half].iter_mut()) {
                let v = *lo_i;
                *hi_i = v.mul(&r);
                *lo_i = v.mul(&one_r);
            }
        }
        return dot_with_eq_generic(row, &eq[..row.len()]);
    }

    let eq = crate::utils::eq_table_lsb(challenges);
    dot_with_eq_generic(row, &eq)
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

#[inline(always)]
fn product_round_coeffs_gf128_pair(
    acc: &mut ProductAcc256,
    f0: u128,
    f1: u128,
    g0: u128,
    g1: u128,
) {
    if (g0 | g1) == 0 || (f0 | f1) == 0 {
        return;
    }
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

#[inline]
fn product_round_coeffs_gf128_chunk(f: &[BinaryElem128], g: &[BinaryElem128]) -> ProductAcc256 {
    let mut acc_a = ProductAcc256::default();
    let mut acc_b = ProductAcc256::default();
    let f_quads = f.chunks_exact(4);
    let g_quads = g.chunks_exact(4);
    let f_rem = f_quads.remainder();
    let g_rem = g_quads.remainder();
    for (fq, gq) in f_quads.zip(g_quads) {
        product_round_coeffs_gf128_pair(
            &mut acc_a,
            fq[0].poly().value(),
            fq[1].poly().value(),
            gq[0].poly().value(),
            gq[1].poly().value(),
        );
        product_round_coeffs_gf128_pair(
            &mut acc_b,
            fq[2].poly().value(),
            fq[3].poly().value(),
            gq[2].poly().value(),
            gq[3].poly().value(),
        );
    }
    for (fp, gp) in f_rem.chunks_exact(2).zip(g_rem.chunks_exact(2)) {
        product_round_coeffs_gf128_pair(
            &mut acc_a,
            fp[0].poly().value(),
            fp[1].poly().value(),
            gp[0].poly().value(),
            gp[1].poly().value(),
        );
    }
    acc_a.merge(acc_b)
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
        poly[i] = if p0 == p1 {
            p0
        } else {
            p0.add(&r.mul(&p1.add(&p0)))
        };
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
    if opened_rows.is_empty() {
        return (basis_poly, enforced_sum);
    }

    let mut stack_eq = [U::zero(); 256];
    let heap_eq: Vec<U>;
    let eq: &[U] = if v_challenges.len() <= 8 {
        stack_eq[0] = U::one();
        for (j, &r) in v_challenges.iter().enumerate() {
            let half = 1 << j;
            let one_r = U::one().add(&r);
            let (lo, hi) = stack_eq.split_at_mut(half);
            for (lo_i, hi_i) in lo.iter_mut().zip(hi[..half].iter_mut()) {
                let v = *lo_i;
                *hi_i = v.mul(&r);
                *lo_i = v.mul(&one_r);
            }
        }
        &stack_eq[..(1usize << v_challenges.len())]
    } else {
        heap_eq = crate::utils::eq_table_lsb(v_challenges);
        &heap_eq
    };

    // reuse scratch buffers across iterations; write query 0 directly into basis_poly
    let mut local_sks_x = vec![T::zero(); sks_vks.len()];
    let mut local_basis = if opened_rows.len() > 1 {
        vec![U::zero(); 1 << n]
    } else {
        Vec::new()
    };
    let mut cur_alpha = U::one();

    for (i, (row, &query)) in opened_rows.iter().zip(sorted_queries.iter()).enumerate() {
        let dot = dot_with_eq_generic(row, eq);
        let contribution = dot.mul(&cur_alpha);
        enforced_sum = enforced_sum.add(&contribution);

        let qf = T::from_bits(query as u64);

        if i == 0 {
            evaluate_scaled_basis_inplace(
                &mut local_sks_x,
                &mut basis_poly,
                sks_vks,
                qf,
                cur_alpha,
            );
        } else {
            evaluate_scaled_basis_inplace(
                &mut local_sks_x,
                &mut local_basis,
                sks_vks,
                qf,
                cur_alpha,
            );
            for (dst, &val) in basis_poly.iter_mut().zip(local_basis.iter()) {
                *dst = dst.add(&val);
            }
        }
        cur_alpha = cur_alpha.mul(&alpha);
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

    let eq = crate::utils::eq_table_lsb(v_challenges);
    let enforced_sum = opened_rows
        .par_iter()
        .zip(alpha_pows.par_iter())
        .map(|(row, &a)| dot_with_eq_generic(row, &eq).mul(&a))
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
        fill_tensor(&mut t, a, scale);
        t
    };
    let (prefixes, suffixes): (Vec<Vec<U>>, Vec<Vec<U>>) = sorted_queries
        .par_iter()
        .zip(alpha_pows.par_iter())
        .map(|(&q, &a)| {
            let mut sks = [U::zero(); 64];
            if n > 0 {
                let mut s_prev = T::from_bits(q as u64);
                sks[0] = U::from(s_prev);
                for j in 1..n {
                    let s_next = s_prev.mul(&s_prev).add(&sks_vks[j - 1].mul(&s_prev));
                    sks[j] = U::from(s_next);
                    s_prev = s_next;
                }
            }
            (tensor(&sks[..split], a), tensor(&sks[split..n], U::one()))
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

#[cfg(feature = "parallel")]
#[inline]
fn fill_tensor<U: BinaryFieldElement>(out: &mut [U], a: &[U], scale: U) {
    out[0] = scale;
    for (j, &aj) in a.iter().enumerate() {
        let half = 1 << j;
        let (lo, hi) = out.split_at_mut(half);
        for (lo_i, hi_i) in lo.iter().zip(hi[..half].iter_mut()) {
            *hi_i = lo_i.mul(&aj);
        }
    }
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
    let q_count = opened_rows.len();
    if q_count == 0 {
        return (vec![U::zero(); basis_size], U::zero());
    }

    let alpha_pows = precompute_alpha_powers(alpha, q_count);
    let eq = crate::utils::eq_table_lsb(v_challenges);
    let is_gf128 = TypeId::of::<U>() == TypeId::of::<BinaryElem128>();

    let enforced_sum = if is_gf128 {
        let (sum_hi, sum_lo) = opened_rows
            .par_iter()
            .zip(alpha_pows.par_iter())
            .fold(
                || (0u128, 0u128),
                |(acc_hi, acc_lo), (row, &a)| {
                    let dot = tensorized_dot_product_with_eq(row, &eq);
                    // SAFETY: `TypeId` check proves `U` is `BinaryElem128`.
                    let dot128: BinaryElem128 = unsafe { core::mem::transmute_copy(&dot) };
                    let a128: BinaryElem128 = unsafe { core::mem::transmute_copy(&a) };
                    let dv = dot128.poly().value();
                    let av = a128.poly().value();
                    if dv == 0 || av == 0 {
                        (acc_hi, acc_lo)
                    } else {
                        let (hi, lo) = carryless_mul_128_full(
                            BinaryPoly128::new(dv),
                            BinaryPoly128::new(av),
                        )
                        .split();
                        (acc_hi ^ hi.value(), acc_lo ^ lo.value())
                    }
                },
            )
            .reduce(|| (0u128, 0u128), |(h1, l1), (h2, l2)| (h1 ^ h2, l1 ^ l2));
        let reduced = BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(
            sum_hi, sum_lo,
        )));
        // SAFETY: `TypeId` check proves `U` is `BinaryElem128`.
        unsafe { core::mem::transmute_copy(&reduced) }
    } else {
        opened_rows
            .par_iter()
            .zip(alpha_pows.par_iter())
            .map(|(row, &a)| tensorized_dot_product_with_eq(row, &eq).mul(&a))
            .reduce(U::zero, |x, y| x.add(&y))
    };

    let par_bits = (4 * rayon::current_num_threads())
        .next_power_of_two()
        .trailing_zeros() as usize;
    let split = n.saturating_sub(par_bits).min(12);
    let pre_len = 1usize << split;
    let suf_len = 1usize << (n - split);

    let mut prefixes = vec![U::zero(); q_count * pre_len];
    let mut suffixes_flat = vec![U::zero(); q_count * suf_len];
    prefixes
        .par_chunks_exact_mut(pre_len)
        .zip(suffixes_flat.par_chunks_exact_mut(suf_len))
        .zip(sorted_queries.par_iter())
        .zip(alpha_pows.par_iter())
        .for_each(|(((pre_out, suf_out), &q), &a)| {
            let mut sks = [U::zero(); 64];
            if n > 0 {
                let mut s_prev = T::from_bits(q as u64);
                sks[0] = U::from(s_prev);
                for j in 1..n {
                    let s_next = s_prev.mul(&s_prev).add(&sks_vks[j - 1].mul(&s_prev));
                    sks[j] = U::from(s_next);
                    s_prev = s_next;
                }
            }
            fill_tensor(pre_out, &sks[..split], a);
            fill_tensor(suf_out, &sks[split..n], U::one());
        });

    let mut suffixes_t = vec![U::zero(); suf_len * q_count];
    suffixes_t
        .par_chunks_exact_mut(q_count)
        .enumerate()
        .for_each(|(hi, dst)| {
            for k in 0..q_count {
                dst[k] = suffixes_flat[k * suf_len + hi];
            }
        });
    drop(suffixes_flat);

    let mut basis_poly = vec![U::zero(); basis_size];
    if is_gf128 {
        // SAFETY: `TypeId` check proves `U` is `BinaryElem128`.
        let basis_128: &mut [BinaryElem128] = unsafe {
            core::slice::from_raw_parts_mut(
                basis_poly.as_mut_ptr() as *mut BinaryElem128,
                basis_poly.len(),
            )
        };
        let pre_128: &[BinaryElem128] = unsafe {
            core::slice::from_raw_parts(prefixes.as_ptr() as *const BinaryElem128, prefixes.len())
        };
        let suf_128: &[BinaryElem128] = unsafe {
            core::slice::from_raw_parts(
                suffixes_t.as_ptr() as *const BinaryElem128,
                suffixes_t.len(),
            )
        };

        #[cfg(feature = "hardware-accel")]
        {
            use binary_fields::simd::{dispatch, BinarySimd, Operation};

            struct AxpyBlock<'a> {
                block: &'a mut [BinaryElem128],
                prefixes: &'a [BinaryElem128],
                suf_row: &'a [BinaryElem128],
                pre_len: usize,
            }
            impl<S: BinarySimd> Operation<S> for AxpyBlock<'_> {
                type Output = ();
                #[inline(always)]
                fn portable(self, simd: S) {
                    for (pre, &s) in self
                        .prefixes
                        .chunks_exact(self.pre_len)
                        .zip(self.suf_row.iter())
                    {
                        if s != BinaryElem128::zero() {
                            simd.axpy_gf128(self.block, pre, s);
                        }
                    }
                }
            }

            basis_128
                .par_chunks_mut(pre_len)
                .zip(suf_128.par_chunks_exact(q_count))
                .for_each(|(block, suf_row)| {
                    dispatch(AxpyBlock {
                        block,
                        prefixes: pre_128,
                        suf_row,
                        pre_len,
                    });
                });
        }

        #[cfg(not(feature = "hardware-accel"))]
        {
            basis_128
                .par_chunks_mut(pre_len)
                .zip(suf_128.par_chunks_exact(q_count))
                .for_each(|(block, suf_row)| {
                    for (pre, &s) in pre_128.chunks_exact(pre_len).zip(suf_row.iter()) {
                        if s != BinaryElem128::zero() {
                            binary_fields::axpy_gf128(block, pre, s);
                        }
                    }
                });
        }

        return (basis_poly, enforced_sum);
    }

    basis_poly
        .par_chunks_mut(pre_len)
        .zip(suffixes_t.par_chunks_exact(q_count))
        .for_each(|(block, suf_row)| {
            for (pre, &s) in prefixes.chunks_exact(pre_len).zip(suf_row.iter()) {
                if s == U::zero() {
                    continue;
                }
                for (b, &p) in block.iter_mut().zip(pre.iter()) {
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

    #[test]
    fn test_tensorized_dot_with_eq_matches_reference() {
        for &len in &[1usize, 2, 16, 64] {
            let k = len.trailing_zeros() as usize;
            let rs: Vec<BinaryElem128> = (0..k)
                .map(|i| BinaryElem128::from_bits(0x1234_5678_9ABC_0000 ^ (i as u64).wrapping_mul(0x9E37_79B9)))
                .collect();
            let eq = crate::utils::eq_table_lsb(&rs);

            let row32: Vec<BinaryElem32> = (0..len)
                .map(|i| {
                    if i % 5 == 0 && len > 1 {
                        BinaryElem32::zero()
                    } else {
                        BinaryElem32::from((i as u32).wrapping_mul(2654435761) ^ 0x5A5A)
                    }
                })
                .collect();
            let mut lifted32: Vec<BinaryElem128> = row32.iter().map(|&x| x.into()).collect();
            crate::utils::partial_eval_multilinear(&mut lifted32, &rs);
            assert_eq!(
                tensorized_dot_product_with_eq(&row32, &eq),
                lifted32[0],
                "BinaryElem32 mismatch at len={len}"
            );
            assert_eq!(
                tensorized_dot_product(&row32, &rs),
                lifted32[0],
                "tensorized_dot_product BinaryElem32 mismatch at len={len}"
            );

            let row128: Vec<BinaryElem128> = (0..len)
                .map(|i| {
                    if i % 7 == 0 && len > 1 {
                        BinaryElem128::zero()
                    } else {
                        BinaryElem128::from_bits(
                            (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0xA5A5,
                        )
                    }
                })
                .collect();
            let mut lifted128 = row128.clone();
            crate::utils::partial_eval_multilinear(&mut lifted128, &rs);
            assert_eq!(
                tensorized_dot_product_with_eq(&row128, &eq),
                lifted128[0],
                "BinaryElem128 mismatch at len={len}"
            );
            assert_eq!(
                tensorized_dot_product(&row128, &rs),
                lifted128[0],
                "tensorized_dot_product BinaryElem128 mismatch at len={len}"
            );
        }
    }
}
