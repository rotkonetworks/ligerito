#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::any::Any;

use crate::{
    eval_proof::{absorb_claims, absorb_linear_claims, EvalClaim, LinearClaim, LinearClaimForm},
    sumcheck_polys::eval_round_poly,
    transcript::{FiatShamir, Transcript, QUERY_GRIND_DOMAIN},
    utils::{eval_sk_at_vks, hash_row},
    FinalizedLigeritoProof, VerifierConfig,
};
use binary_fields::{
    simd::{carryless_mul_128_full, reduce_gf128},
    BinaryElem128, BinaryFieldElement, BinaryPoly128, BinaryPoly256,
};
use merkle_tree::{BatchedMerkleProof, Hash, MerkleRoot};

#[inline(always)]
fn u_to_gf128<U: 'static>(x: U) -> BinaryElem128 {
    *(&x as &dyn Any)
        .downcast_ref::<BinaryElem128>()
        .expect("u_to_gf128 called with non-BinaryElem128")
}

#[inline(always)]
fn gf128_to_u<U: Copy + 'static>(x: BinaryElem128) -> U {
    *(&x as &dyn Any)
        .downcast_ref::<U>()
        .expect("gf128_to_u called with non-BinaryElem128")
}

#[inline(always)]
fn as_gf128_slice<U: 'static>(v: &Vec<U>) -> Option<&[BinaryElem128]> {
    (v as &dyn Any)
        .downcast_ref::<Vec<BinaryElem128>>()
        .map(Vec::as_slice)
}

#[inline(always)]
fn as_gf128_mut_slice<U: 'static>(v: &mut Vec<U>) -> Option<&mut [BinaryElem128]> {
    (v as &mut dyn Any)
        .downcast_mut::<Vec<BinaryElem128>>()
        .map(Vec::as_mut_slice)
}

/// Unreduced 256-bit GF(2^128) dot product `⟨a, b⟩` with a single final `reduce_gf128`.
#[inline]
fn dot_gf128_unreduced(a: &[BinaryElem128], b: &[BinaryElem128]) -> BinaryElem128 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc_hi = 0u128;
    let mut acc_lo = 0u128;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xv = x.poly().value();
        if xv == 0 {
            continue;
        }
        let yv = y.poly().value();
        if yv == 0 {
            continue;
        }
        let (hi, lo) =
            carryless_mul_128_full(BinaryPoly128::new(xv), BinaryPoly128::new(yv)).split();
        acc_hi ^= hi.value();
        acc_lo ^= lo.value();
    }
    BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(acc_hi, acc_lo)))
}

/// `⟨row, eq⟩` where `eq = eq_table_lsb(challenges)`.
/// Uses deferred GF(2^128) reduction (`BinaryPoly256`) when `U == BinaryElem128`,
/// with zero per-row heap allocations.
#[inline]
fn dot_row_with_eq<F, U>(row: &[F], eq: &[U], eq128: Option<&[BinaryElem128]>) -> U
where
    F: BinaryFieldElement,
    U: BinaryFieldElement + From<F> + 'static,
{
    debug_assert_eq!(row.len(), eq.len());
    if let Some(eq128) = eq128 {
        let zero_f = F::zero();
        let mut acc_hi = 0u128;
        let mut acc_lo = 0u128;
        for (&x, &y) in row.iter().zip(eq128.iter()) {
            if x == zero_f {
                continue;
            }
            let yv = y.poly().value();
            if yv == 0 {
                continue;
            }
            let xv = u_to_gf128(U::from(x)).poly().value();
            let (hi, lo) =
                carryless_mul_128_full(BinaryPoly128::new(xv), BinaryPoly128::new(yv)).split();
            acc_hi ^= hi.value();
            acc_lo ^= lo.value();
        }
        return gf128_to_u(BinaryElem128::from_poly(reduce_gf128(
            BinaryPoly256::from_parts(acc_hi, acc_lo),
        )));
    }
    let zero_f = F::zero();
    let zero_u = U::zero();
    let mut acc = zero_u;
    for (&x, &y) in row.iter().zip(eq.iter()) {
        if x != zero_f && y != zero_u {
            acc = acc.add(&U::from(x).mul(&y));
        }
    }
    acc
}

/// Write `dst[i] = scalar * src[i]` using `axpy_gf128` when `U == BinaryElem128`.
#[inline]
fn scale_into<U: BinaryFieldElement + 'static>(src: &Vec<U>, scalar: U, dst: &mut Vec<U>) {
    dst.clear();
    if scalar == U::one() {
        dst.extend_from_slice(src);
        return;
    }
    dst.resize(src.len(), U::zero());
    if scalar == U::zero() {
        return;
    }
    if let (Some(src128), Some(dst128)) = (as_gf128_slice(src), as_gf128_mut_slice(dst)) {
        binary_fields::axpy_gf128(dst128, src128, u_to_gf128(scalar));
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        if s != U::zero() {
            *d = scalar.mul(&s);
        }
    }
}

/// Accumulate `entries: &[(idx, weight)]` into `acc[idx >> shift] += weight * eq_scaled[idx & mask]`
/// using a 1-row unreduced `BinaryPoly256` run accumulator to defer `reduce_gf128`.
#[inline]
fn accumulate_sparse_gf128(
    acc: &mut [BinaryElem128],
    entries: &[(usize, BinaryElem128)],
    eq_scaled: &[BinaryElem128],
    shift: usize,
    mask: usize,
) {
    let mut cur_row = usize::MAX;
    let mut acc_hi = 0u128;
    let mut acc_lo = 0u128;
    for &(idx, w) in entries {
        let wv = w.poly().value();
        if wv == 0 {
            continue;
        }
        let ev = eq_scaled[idx & mask].poly().value();
        if ev == 0 {
            continue;
        }
        let row_idx = idx >> shift;
        if row_idx != cur_row {
            if cur_row != usize::MAX && (acc_hi != 0 || acc_lo != 0) {
                let reduced = BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(
                    acc_hi, acc_lo,
                )));
                acc[cur_row] = acc[cur_row].add(&reduced);
            }
            cur_row = row_idx;
            acc_hi = 0;
            acc_lo = 0;
        }
        let (hi, lo) =
            carryless_mul_128_full(BinaryPoly128::new(wv), BinaryPoly128::new(ev)).split();
        acc_hi ^= hi.value();
        acc_lo ^= lo.value();
    }
    if cur_row != usize::MAX && (acc_hi != 0 || acc_lo != 0) {
        let reduced =
            BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(acc_hi, acc_lo)));
        acc[cur_row] = acc[cur_row].add(&reduced);
    }
}

/// Accumulate sparse `(idx, weight)` entries into `row_acc[idx >> shift] += weight * eq_scaled[idx & mask]`.
fn accumulate_sparse_entries<U: BinaryFieldElement + Send + Sync + 'static>(
    row_acc: &mut Vec<U>,
    entries: &Vec<(usize, U)>,
    eq_scaled: &Vec<U>,
    shift: usize,
    mask: usize,
) {
    #[cfg(feature = "parallel")]
    let num_rows = row_acc.len();
    if let (Some(acc128), Some(entries128), Some(eq128)) = (
        as_gf128_mut_slice(row_acc),
        (entries as &dyn Any)
            .downcast_ref::<Vec<(usize, BinaryElem128)>>()
            .map(Vec::as_slice),
        as_gf128_slice(eq_scaled),
    ) {
        #[cfg(feature = "parallel")]
        if entries128.len() >= 16_384 {
            use rayon::prelude::*;
            let local_acc = entries128
                .par_chunks(16_384)
                .fold(
                    || vec![BinaryElem128::zero(); num_rows],
                    |mut acc, chunk| {
                        accumulate_sparse_gf128(&mut acc, chunk, eq128, shift, mask);
                        acc
                    },
                )
                .reduce(
                    || vec![BinaryElem128::zero(); num_rows],
                    |mut a_acc, b_acc| {
                        for (dst, src) in a_acc.iter_mut().zip(b_acc.iter()) {
                            *dst = dst.add(src);
                        }
                        a_acc
                    },
                );
            for (dst, src) in acc128.iter_mut().zip(local_acc.iter()) {
                *dst = dst.add(src);
            }
            return;
        }
        accumulate_sparse_gf128(acc128, entries128, eq128, shift, mask);
        return;
    }

    #[cfg(feature = "parallel")]
    if entries.len() >= 16_384 {
        use rayon::prelude::*;
        let local_acc = entries
            .par_chunks(16_384)
            .fold(
                || vec![U::zero(); num_rows],
                |mut acc, chunk| {
                    for &(idx, w) in chunk {
                        if w == U::zero() {
                            continue;
                        }
                        let row_idx = idx >> shift;
                        acc[row_idx] = acc[row_idx].add(&w.mul(&eq_scaled[idx & mask]));
                    }
                    acc
                },
            )
            .reduce(
                || vec![U::zero(); num_rows],
                |mut a_acc, b_acc| {
                    for (dst, src) in a_acc.iter_mut().zip(b_acc.iter()) {
                        *dst = dst.add(src);
                    }
                    a_acc
                },
            );
        for (dst, src) in row_acc.iter_mut().zip(local_acc.iter()) {
            *dst = dst.add(src);
        }
        return;
    }

    for &(idx, w) in entries {
        if w == U::zero() {
            continue;
        }
        let row_idx = idx >> shift;
        row_acc[row_idx] = row_acc[row_idx].add(&w.mul(&eq_scaled[idx & mask]));
    }
}

/// Fill `out[e] = Σ_{d=0..4} (a * basis[d]) * eq_col_lsb[4*e + d]` reusing `out`'s allocation,
/// with unreduced `BinaryPoly256` per element when `U == BinaryElem128`.
/// Returns `false` if all `a * basis[d]` entries are zero.
#[inline]
fn fill_eq_elem_scaled<U: BinaryFieldElement + 'static>(
    eq_col_lsb: &Vec<U>,
    a: U,
    basis: &[U; 4],
    elem_width: usize,
    out: &mut Vec<U>,
) -> bool {
    let zero = U::zero();
    let basis_a = [
        if basis[0] == zero { zero } else { a.mul(&basis[0]) },
        if basis[1] == zero { zero } else { a.mul(&basis[1]) },
        if basis[2] == zero { zero } else { a.mul(&basis[2]) },
        if basis[3] == zero { zero } else { a.mul(&basis[3]) },
    ];
    if basis_a.iter().all(|&b| b == zero) {
        return false;
    }
    out.clear();
    out.resize(elem_width, zero);
    if let (Some(eq128), Some(out128)) = (as_gf128_slice(eq_col_lsb), as_gf128_mut_slice(out)) {
        let b128 = [
            u_to_gf128(basis_a[0]).poly().value(),
            u_to_gf128(basis_a[1]).poly().value(),
            u_to_gf128(basis_a[2]).poly().value(),
            u_to_gf128(basis_a[3]).poly().value(),
        ];
        for e in 0..elem_width {
            let base = 4 * e;
            let mut acc_hi = 0u128;
            let mut acc_lo = 0u128;
            for d in 0..4 {
                let bv = b128[d];
                if bv == 0 {
                    continue;
                }
                let ev = eq128[base + d].poly().value();
                if ev == 0 {
                    continue;
                }
                let (hi, lo) =
                    carryless_mul_128_full(BinaryPoly128::new(bv), BinaryPoly128::new(ev)).split();
                acc_hi ^= hi.value();
                acc_lo ^= lo.value();
            }
            out128[e] =
                BinaryElem128::from_poly(reduce_gf128(BinaryPoly256::from_parts(acc_hi, acc_lo)));
        }
        return true;
    }
    for e in 0..elem_width {
        let base = 4 * e;
        let mut acc = zero;
        for d in 0..4 {
            if basis_a[d] != zero {
                acc = acc.add(&basis_a[d].mul(&eq_col_lsb[base + d]));
            }
        }
        out[e] = acc;
    }
    true
}

/// Accumulate `row_acc[base_row + i * blocks + b] += row_w[i] * ⟨col_w[b*width..(b+1)*width], eq[..width]⟩`
/// reusing `dot_scratch` and using unreduced `BinaryPoly256` + `axpy_gf128` for GF(2^128).
fn accumulate_outer_wide<U: BinaryFieldElement + 'static>(
    row_acc: &mut Vec<U>,
    base_row: usize,
    row_w: &Vec<U>,
    col_w: &Vec<U>,
    eq: &Vec<U>,
    width: usize,
    dot_scratch: &mut Vec<U>,
) {
    let blocks = col_w.len() / width;
    dot_scratch.clear();
    dot_scratch.resize(blocks, U::zero());

    if let (Some(col128), Some(eq128), Some(row128), Some(acc128), Some(dot128)) = (
        as_gf128_slice(col_w),
        as_gf128_slice(eq),
        as_gf128_slice(row_w),
        as_gf128_mut_slice(row_acc),
        as_gf128_mut_slice(dot_scratch),
    ) {
        let eq_slice = &eq128[..width];
        for b in 0..blocks {
            let off = b * width;
            dot128[b] = dot_gf128_unreduced(&col128[off..off + width], eq_slice);
        }
        let zero = BinaryElem128::zero();
        for (i, &rw) in row128.iter().enumerate() {
            if rw == zero {
                continue;
            }
            let dst_row = base_row + i * blocks;
            binary_fields::axpy_gf128(
                &mut acc128[dst_row..dst_row + blocks],
                &dot128[..blocks],
                rw,
            );
        }
        return;
    }

    let zero = U::zero();
    for b in 0..blocks {
        let mut d = zero;
        let off = b * width;
        for (&cw, &ev) in col_w[off..off + width].iter().zip(&eq[..width]) {
            d = d.add(&cw.mul(&ev));
        }
        dot_scratch[b] = d;
    }
    for (i, &rw) in row_w.iter().enumerate() {
        if rw == zero {
            continue;
        }
        let dst_row = base_row + i * blocks;
        for (dst, &sd) in row_acc[dst_row..dst_row + blocks]
            .iter_mut()
            .zip(&dot_scratch[..blocks])
        {
            *dst = dst.add(&rw.mul(&sd));
        }
    }
}

/// Accumulate `row_acc[base_row + i / rpl] += row_w[i] * ⟨col_w[..cols], eq[(i % rpl)*cols ..]⟩`
/// reusing `dot_scratch` and using unreduced `BinaryPoly256` for GF(2^128).
fn accumulate_outer_narrow<U: BinaryFieldElement + 'static>(
    row_acc: &mut Vec<U>,
    base_row: usize,
    row_w: &Vec<U>,
    col_w: &Vec<U>,
    eq: &Vec<U>,
    width: usize,
    dot_scratch: &mut Vec<U>,
) {
    let cols = col_w.len();
    let rpl = width / cols;
    dot_scratch.clear();
    dot_scratch.resize(rpl, U::zero());

    if let (Some(col128), Some(eq128), Some(row128), Some(acc128), Some(dot128)) = (
        as_gf128_slice(col_w),
        as_gf128_slice(eq),
        as_gf128_slice(row_w),
        as_gf128_mut_slice(row_acc),
        as_gf128_mut_slice(dot_scratch),
    ) {
        for r in 0..rpl {
            let off = r * cols;
            dot128[r] = dot_gf128_unreduced(col128, &eq128[off..off + cols]);
        }
        for (chunk_idx, chunk) in row128.chunks(rpl).enumerate() {
            let d = dot_gf128_unreduced(chunk, &dot128[..chunk.len()]);
            if d != BinaryElem128::zero() {
                let dst_row = base_row + chunk_idx;
                acc128[dst_row] = acc128[dst_row].add(&d);
            }
        }
        return;
    }

    let zero = U::zero();
    for r in 0..rpl {
        let mut d = zero;
        let off = r * cols;
        for (&cw, &ev) in col_w.iter().zip(&eq[off..off + cols]) {
            d = d.add(&cw.mul(&ev));
        }
        dot_scratch[r] = d;
    }
    for (i, &rw) in row_w.iter().enumerate() {
        if rw == zero {
            continue;
        }
        let dst_row = base_row + i / rpl;
        let sd = dot_scratch[i % rpl];
        row_acc[dst_row] = row_acc[dst_row].add(&rw.mul(&sd));
    }
}

/// `s_j(x)` for `j < k` (see `utils::evaluate_scaled_basis_inplace`), writing into `out`.
#[cfg(not(feature = "prover"))]
fn subspace_evals_into<F: BinaryFieldElement>(x: F, k: usize, sks_vks: &[F], out: &mut Vec<F>) {
    out.clear();
    if k > 0 {
        if out.capacity() < k {
            out.reserve(k);
        }
        let mut p = x;
        out.push(p);
        for j in 1..k {
            p = p.mul(&p).add(&sks_vks[j - 1].mul(&p));
            out.push(p);
        }
    }
}

/// Fill `out` with `eq(rho, c)` for all `c in [0, 2^|rho|)` (lsb order), reusing `out`.
#[inline]
fn fill_eq_table_lsb<U: BinaryFieldElement + 'static>(rho: &[U], out: &mut Vec<U>) {
    let n = 1usize << rho.len();
    out.clear();
    out.resize(n, U::zero());
    let zero = U::zero();
    if let Some(out128) = as_gf128_mut_slice(out) {
        let zero128 = BinaryElem128::zero();
        out128[0] = BinaryElem128::one();
        for (j, &r_u) in rho.iter().enumerate() {
            let r = u_to_gf128(r_u);
            if r == zero128 {
                continue;
            }
            let half = 1usize << j;
            let (lo, hi) = out128[..2 * half].split_at_mut(half);
            if half >= 4 {
                // `hi` is zero-initialized from `resize`, so `axpy` computes `hi[i] = r * lo[i]`.
                binary_fields::axpy_gf128(hi, lo, r);
                binary_fields::fft_butterfly_gf128_zero(hi, lo);
            } else {
                for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
                    let base = *l;
                    if base != zero128 {
                        let prod = base.mul(&r);
                        *h = prod;
                        *l = base.add(&prod);
                    }
                }
            }
        }
        return;
    }
    out[0] = U::one();
    for (j, &r) in rho.iter().enumerate() {
        if r == zero {
            continue;
        }
        let half = 1usize << j;
        let (lo, hi) = out[..2 * half].split_at_mut(half);
        for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
            let base = *l;
            if base != zero {
                let prod = base.mul(&r);
                *h = prod;
                *l = base.add(&prod);
            }
        }
    }
}

/// Fill `out` with `[1, alpha, alpha^2, ..., alpha^(n-1)]`, reusing `out`.
#[inline]
fn fill_alpha_powers<U: BinaryFieldElement>(alpha: U, n: usize, out: &mut Vec<U>) {
    out.clear();
    if out.capacity() < n {
        out.reserve(n);
    }
    if n > 0 {
        let mut cur = U::one();
        out.push(cur);
        for _ in 1..n {
            cur = cur.mul(&alpha);
            out.push(cur);
        }
    }
}

/// Write `s_j(x)` for `j < k`, lifted directly into `U`, into `out` (length `k`).
#[inline]
fn subspace_evals_lifted_into<F, U>(x: F, k: usize, sks_vks: &[F], out: &mut [U])
where
    F: BinaryFieldElement,
    U: BinaryFieldElement + From<F>,
{
    debug_assert_eq!(out.len(), k);
    if k > 0 {
        let mut p = x;
        out[0] = U::from(p);
        for j in 1..k {
            p = p.mul(&p).add(&sks_vks[j - 1].mul(&p));
            out[j] = U::from(p);
        }
    }
}

/// `⟨y, ⊗_j (1, a_j)⟩` with `a_0` on the lsb of the index.
/// Folds MSB-to-LSB with contiguous SIMD `axpy_gf128` when `U == BinaryElem128`,
/// reusing `scratch` to avoid per-call heap allocations.
fn tensor_inner_gf128_with_scratch(
    y: &[BinaryElem128],
    a: &[BinaryElem128],
    scratch: &mut Vec<BinaryElem128>,
) -> BinaryElem128 {
    debug_assert_eq!(y.len(), 1 << a.len());
    let Some((&a_last, a_rest)) = a.split_last() else {
        return y[0];
    };
    let zero = BinaryElem128::zero();
    let half = y.len() / 2;
    if half == 1 {
        return if a_last == zero || y[1] == zero {
            y[0]
        } else {
            y[0].add(&a_last.mul(&y[1]))
        };
    }
    scratch.clear();
    scratch.extend_from_slice(&y[..half]);
    if a_last != zero {
        if half >= 4 {
            binary_fields::axpy_gf128(&mut scratch[..half], &y[half..], a_last);
        } else {
            for (l, &h) in scratch[..half].iter_mut().zip(&y[half..]) {
                if h != zero {
                    *l = l.add(&a_last.mul(&h));
                }
            }
        }
    }
    let mut len = half;
    for &aj in a_rest.iter().rev() {
        let next = len / 2;
        if aj != zero {
            let (lo, hi) = scratch[..len].split_at_mut(next);
            if next >= 4 {
                binary_fields::axpy_gf128(lo, &hi[..next], aj);
            } else {
                for (l, &h) in lo.iter_mut().zip(&hi[..next]) {
                    if h != zero {
                        *l = l.add(&aj.mul(&h));
                    }
                }
            }
        }
        len = next;
    }
    scratch[0]
}

#[inline(always)]
fn slice_as_gf128<U: 'static>(s: &[U]) -> Option<&[BinaryElem128]> {
    if core::any::TypeId::of::<U>() == core::any::TypeId::of::<BinaryElem128>() {
        // SAFETY: `TypeId` check guarantees `U` is `BinaryElem128` with identical layout and lifetime.
        Some(unsafe { core::slice::from_raw_parts(s.as_ptr() as *const BinaryElem128, s.len()) })
    } else {
        None
    }
}

/// `⟨y, ⊗_j (1, a_j)⟩` with `a_0` on the lsb of the index.
/// Reuses `scratch` to avoid per-call heap allocations.
fn tensor_inner_with_scratch<U: BinaryFieldElement + 'static>(
    y: &[U],
    a: &[U],
    scratch: &mut Vec<U>,
) -> U {
    debug_assert_eq!(y.len(), 1 << a.len());
    if let (Some(y128), Some(a128)) = (slice_as_gf128(y), slice_as_gf128(a)) {
        if let Some(scratch_vec) = (scratch as &mut dyn Any).downcast_mut::<Vec<BinaryElem128>>() {
            return gf128_to_u(tensor_inner_gf128_with_scratch(y128, a128, scratch_vec));
        }
    }
    if a.is_empty() {
        return y[0];
    }
    let half = y.len() / 2;
    let a0 = a[0];
    let zero = U::zero();
    if half == 1 {
        return if a0 == zero || y[1] == zero {
            y[0]
        } else {
            y[0].add(&a0.mul(&y[1]))
        };
    }
    scratch.clear();
    if scratch.capacity() < half {
        scratch.reserve(half);
    }
    if a0 == zero {
        for p in y.chunks_exact(2) {
            scratch.push(p[0]);
        }
    } else {
        for p in y.chunks_exact(2) {
            let v1 = p[1];
            scratch.push(if v1 == zero {
                p[0]
            } else {
                p[0].add(&a0.mul(&v1))
            });
        }
    }
    let mut len = half;
    for &aj in &a[1..] {
        let next = len / 2;
        if aj == zero {
            for i in 0..next {
                scratch[i] = scratch[2 * i];
            }
        } else {
            for i in 0..next {
                let v0 = scratch[2 * i];
                let v1 = scratch[2 * i + 1];
                scratch[i] = if v1 == zero {
                    v0
                } else {
                    v0.add(&aj.mul(&v1))
                };
            }
        }
        len = next;
    }
    scratch[0]
}

/// Check every opened row of the final commitment against `yr`:
/// `⟨row_q, eq(rs)⟩ == Enc(yr)[q] == ⟨yr, ⊗_j (1, s_j(ω_q))⟩`.
fn verify_final_rows<U>(
    yr: &[U],
    opened_rows: &[Vec<U>],
    queries: &[usize],
    eq_rs: &Vec<U>,
    log_dim: usize,
    log_rows: usize,
    sks_vks_u: &[U],
) -> bool
where
    U: BinaryFieldElement + Send + Sync + 'static,
{
    let eq128 = as_gf128_slice(eq_rs);

    #[cfg(feature = "prover")]
    {
        let _ = (log_dim, sks_vks_u);
        let mut encoded_yr = vec![U::zero(); 1usize << log_rows];
        encoded_yr[..yr.len()].copy_from_slice(yr);
        let rs_code = reed_solomon::reed_solomon::<U>(yr.len(), encoded_yr.len());
        reed_solomon::encode_non_systematic_with_parallel(
            &rs_code,
            &mut encoded_yr,
            cfg!(feature = "parallel"),
        );
        let row_ok = |(&q, row): (&usize, &Vec<U>)| {
            dot_row_with_eq(row, eq_rs, eq128) == encoded_yr[q]
        };
        #[cfg(feature = "parallel")]
        if opened_rows.len() >= 16 {
            use rayon::prelude::*;
            return queries.par_iter().zip(opened_rows.par_iter()).all(row_ok);
        }
        queries.iter().zip(opened_rows).all(row_ok)
    }

    #[cfg(not(feature = "prover"))]
    {
        let _ = log_rows;
        let scratch_cap = yr.len() / 2;
        #[cfg(feature = "parallel")]
        if opened_rows.len() >= 16 {
            use rayon::prelude::*;
            return queries
                .par_iter()
                .zip(opened_rows.par_iter())
                .try_for_each_init(
                    || (Vec::with_capacity(log_dim), Vec::with_capacity(scratch_cap)),
                    |(a_buf, fold_buf), (&q, row)| {
                        subspace_evals_into(U::from_bits(q as u64), log_dim, sks_vks_u, a_buf);
                        if dot_row_with_eq(row, eq_rs, eq128)
                            == tensor_inner_with_scratch(yr, a_buf, fold_buf)
                        {
                            Ok(())
                        } else {
                            Err(())
                        }
                    },
                )
                .is_ok();
        }
        let mut a_buf = Vec::with_capacity(log_dim);
        let mut fold_buf = Vec::with_capacity(scratch_cap);
        queries.iter().zip(opened_rows).all(|(&q, row)| {
            subspace_evals_into(U::from_bits(q as u64), log_dim, sks_vks_u, &mut a_buf);
            dot_row_with_eq(row, eq_rs, eq128)
                == tensor_inner_with_scratch(yr, &a_buf, &mut fold_buf)
        })
    }
}

/// The verifier's running batched basis `B`, kept factored instead of as a
/// length-`m` vector: a sum of scaled generator rows `c · ⊗_{j≥off}(1, a_j)`
/// plus a sparse part from evaluation claims.
///
/// All `a_j` evaluations are stored contiguously in `a_slab` to eliminate
/// per-query heap allocations and improve cache locality during folding/inner.
///
/// Binding the lsb variable of `c · (1, a_off) ⊗ rest` to `r` gives
/// `c · (1 + r·(a_off + 1)) · rest`, so each fold is O(#terms) and the final
/// `⟨yr, B⟩` is O(#terms · |yr|), independent of the initial message length.
struct FactoredBasis<U> {
    a_slab: Vec<U>,
    /// `(coeff, slab_start, slab_end)` — `fold` advances `slab_start`.
    rows: Vec<(U, usize, usize)>,
    sparse: Vec<(usize, U)>,
}

impl<U: BinaryFieldElement> FactoredBasis<U> {
    fn with_capacity(row_cap: usize, a_cap: usize) -> Self {
        Self {
            a_slab: Vec::with_capacity(a_cap),
            rows: Vec::with_capacity(row_cap),
            sparse: Vec::new(),
        }
    }

    /// Add `scale · Σ_k α^k · G[q_k]` for a code with message length `2^log_m`
    /// over field `F`, using precomputed `sks_vks`, `eq_rs = eq_table_lsb(rs)`,
    /// and reusable `alpha_pows` buffer, and return `Σ_k α^k · ⟨row_k, eq(rs)⟩`
    /// (the claim it enforces on the next message).
    fn add_queries_with_eq_and_sks<F>(
        &mut self,
        log_m: usize,
        sks_vks: &[F],
        rows: &[Vec<F>],
        queries: &[usize],
        eq_rs: &Vec<U>,
        alpha: U,
        scale: U,
        alpha_pows: &mut Vec<U>,
    ) -> U
    where
        F: BinaryFieldElement + Sync,
        U: From<F> + Send + Sync + 'static,
    {
        let n = queries.len();
        fill_alpha_powers(alpha, n, alpha_pows);
        let eq128 = as_gf128_slice(eq_rs);
        let base = self.a_slab.len();
        self.rows.reserve(n);

        #[cfg(feature = "parallel")]
        if n >= 16 {
            use rayon::prelude::*;
            let sum = if log_m > 0 {
                let total_a = n * log_m;
                self.a_slab.resize(base + total_a, U::zero());
                rows.par_iter()
                    .zip(queries.par_iter())
                    .zip(alpha_pows.par_iter())
                    .zip(self.a_slab[base..base + total_a].par_chunks_exact_mut(log_m))
                    .map(|(((row, &q), &ak), a_slot)| {
                        subspace_evals_lifted_into(F::from_bits(q as u64), log_m, sks_vks, a_slot);
                        ak.mul(&dot_row_with_eq(row, eq_rs, eq128))
                    })
                    .reduce(U::zero, |a, b| a.add(&b))
            } else {
                rows.par_iter()
                    .zip(alpha_pows.par_iter())
                    .map(|(row, &ak)| ak.mul(&dot_row_with_eq(row, eq_rs, eq128)))
                    .reduce(U::zero, |a, b| a.add(&b))
            };
            let scale_is_one = scale == U::one();
            for (k, &ak) in alpha_pows.iter().enumerate() {
                let start = base + k * log_m;
                let coeff = if scale_is_one { ak } else { scale.mul(&ak) };
                self.rows.push((coeff, start, start + log_m));
            }
            return sum;
        }

        self.a_slab.resize(base + n * log_m, U::zero());
        let scale_is_one = scale == U::one();
        let mut sum = U::zero();
        let mut off = base;
        for ((row, &q), &ak) in rows.iter().zip(queries).zip(alpha_pows.iter()) {
            let dot = ak.mul(&dot_row_with_eq(row, eq_rs, eq128));
            let end = off + log_m;
            subspace_evals_lifted_into(
                F::from_bits(q as u64),
                log_m,
                sks_vks,
                &mut self.a_slab[off..end],
            );
            sum = sum.add(&dot);
            let coeff = if scale_is_one { ak } else { scale.mul(&ak) };
            self.rows.push((coeff, off, end));
            off = end;
        }
        sum
    }

    #[inline]
    fn fold(&mut self, r: U) {
        let zero = U::zero();
        let one_r = U::one().add(&r);
        let a_slab = &self.a_slab;
        if r == zero {
            for (_, start, _end) in &mut self.rows {
                *start += 1;
            }
        } else {
            for (c, start, _end) in &mut self.rows {
                if *c != zero {
                    // `1 + r * (a + 1) == (1 + r) + r * a` in characteristic 2.
                    *c = c.mul(&one_r.add(&r.mul(&a_slab[*start])));
                }
                *start += 1;
            }
        }
        // `sparse` is maintained in non-decreasing index order, so after `i >>= 1`
        // equal indices are always adjacent and can be coalesced in O(n).
        let mut out_len = 0usize;
        for idx in 0..self.sparse.len() {
            let (i, w) = self.sparse[idx];
            if w == zero {
                continue;
            }
            let next_i = i >> 1;
            let next_w = w.mul(&if i & 1 == 1 { r } else { one_r });
            if out_len > 0 && self.sparse[out_len - 1].0 == next_i {
                let prev = self.sparse[out_len - 1].1;
                self.sparse[out_len - 1].1 = prev.add(&next_w);
            } else {
                self.sparse[out_len] = (next_i, next_w);
                out_len += 1;
            }
        }
        self.sparse.truncate(out_len);
    }

    #[inline]
    fn scale(&mut self, beta: U) {
        if beta == U::one() {
            return;
        }
        if beta == U::zero() {
            for (c, _, _) in &mut self.rows {
                *c = beta;
            }
            self.sparse.clear();
            return;
        }
        for (c, _, _) in &mut self.rows {
            *c = c.mul(&beta);
        }
        for (_, w) in &mut self.sparse {
            *w = w.mul(&beta);
        }
    }

    fn inner(&self, y: &[U]) -> U
    where
        U: Send + Sync + 'static,
    {
        let scratch_cap = y.len() / 2;
        let a_slab = &self.a_slab;
        let zero = U::zero();
        #[cfg(feature = "parallel")]
        let rows = if self.rows.len() >= 16 {
            use rayon::prelude::*;
            self.rows
                .par_iter()
                .fold(
                    || (zero, Vec::with_capacity(scratch_cap)),
                    |(acc, mut scratch), (c, start, end)| {
                        let term = if *c == zero {
                            zero
                        } else {
                            c.mul(&tensor_inner_with_scratch(
                                y,
                                &a_slab[*start..*end],
                                &mut scratch,
                            ))
                        };
                        (acc.add(&term), scratch)
                    },
                )
                .map(|(acc, _)| acc)
                .reduce(U::zero, |x, z| x.add(&z))
        } else {
            let mut scratch = Vec::with_capacity(scratch_cap);
            self.rows.iter().fold(zero, |acc, (c, start, end)| {
                if *c == zero {
                    acc
                } else {
                    acc.add(&c.mul(&tensor_inner_with_scratch(
                        y,
                        &a_slab[*start..*end],
                        &mut scratch,
                    )))
                }
            })
        };
        #[cfg(not(feature = "parallel"))]
        let rows = {
            let mut scratch = Vec::with_capacity(scratch_cap);
            self.rows.iter().fold(zero, |acc, (c, start, end)| {
                if *c == zero {
                    acc
                } else {
                    acc.add(&c.mul(&tensor_inner_with_scratch(
                        y,
                        &a_slab[*start..*end],
                        &mut scratch,
                    )))
                }
            })
        };
        if let (Some(y128), Some(sparse128)) = (
            slice_as_gf128(y),
            (&self.sparse as &dyn Any).downcast_ref::<Vec<(usize, BinaryElem128)>>(),
        ) {
            let mut acc_hi = 0u128;
            let mut acc_lo = 0u128;
            for &(i, w) in sparse128 {
                let wv = w.poly().value();
                if wv == 0 {
                    continue;
                }
                let yv = y128[i].poly().value();
                if yv == 0 {
                    continue;
                }
                let (hi, lo) =
                    carryless_mul_128_full(BinaryPoly128::new(wv), BinaryPoly128::new(yv)).split();
                acc_hi ^= hi.value();
                acc_lo ^= lo.value();
            }
            let sparse_sum: U = gf128_to_u(BinaryElem128::from_poly(reduce_gf128(
                BinaryPoly256::from_parts(acc_hi, acc_lo),
            )));
            return rows.add(&sparse_sum);
        }
        self.sparse.iter().fold(rows, |acc, &(i, w)| {
            if w == zero || y[i] == zero {
                acc
            } else {
                acc.add(&w.mul(&y[i]))
            }
        })
    }
}

/// Verify a Ligerito proof using the default bare-metal BLAKE3 sponge transcript
pub fn verify<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    verify_blake3(config, proof)
}

/// Verify a Ligerito proof using the bare-metal BLAKE3 sponge transcript (default)
pub fn verify_blake3<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    let fs = FiatShamir::new_blake3();
    verify_with_transcript(config, proof, fs)
}

/// Queries for one round, optionally verifying a Fiat-Shamir grinding nonce first,
/// then checking shape and Merkle membership. Reuses `hashed_buf` across rounds.
///
/// Returns `None` if the grinding nonce fails, or if the opened rows do not have
/// the expected count and width or do not open `root` at the transcript-chosen positions.
fn open_round_grinded<F: BinaryFieldElement + Sync>(
    fs: &mut impl Transcript,
    config: &VerifierConfig,
    root: &MerkleRoot,
    merkle_proof: &BatchedMerkleProof,
    opened_rows: &[Vec<F>],
    log_rows: usize,
    row_len: usize,
    grind: Option<(u32, u64)>,
    hashed_buf: &mut Vec<Hash>,
) -> Option<Vec<usize>> {
    if let Some((bits, nonce)) = grind {
        if bits > 0 && !fs.verify_grind(QUERY_GRIND_DOMAIN, bits, nonce) {
            return None;
        }
    }
    let rows = 1usize << log_rows;
    let queries = fs.get_distinct_queries(rows, config.num_queries);
    if queries.len() != config.num_queries.min(rows)
        || opened_rows.len() != queries.len()
        || opened_rows.iter().any(|r| r.len() != row_len)
    {
        return None;
    }
    hashed_buf.clear();
    #[cfg(feature = "parallel")]
    if opened_rows.len() >= 16 {
        use rayon::prelude::*;
        opened_rows
            .par_iter()
            .map(|row| hash_row(row))
            .collect_into_vec(hashed_buf);
    } else {
        hashed_buf.extend(opened_rows.iter().map(|row| hash_row(row)));
    }
    #[cfg(not(feature = "parallel"))]
    hashed_buf.extend(opened_rows.iter().map(|row| hash_row(row)));
    ligerito_merkle::verify(root, merkle_proof, log_rows, hashed_buf, &queries).then_some(queries)
}

fn open_round<F: BinaryFieldElement + Sync>(
    fs: &mut impl Transcript,
    config: &VerifierConfig,
    root: &MerkleRoot,
    merkle_proof: &BatchedMerkleProof,
    opened_rows: &[Vec<F>],
    log_rows: usize,
    row_len: usize,
    hashed_buf: &mut Vec<Hash>,
) -> Option<Vec<usize>> {
    open_round_grinded(
        fs,
        config,
        root,
        merkle_proof,
        opened_rows,
        log_rows,
        row_len,
        None,
        hashed_buf,
    )
}

/// The Ligerito verifier; mirrors `prover::prove_inner` step for step.
///
/// Checks, in order: config and proof shapes; Merkle openings of every round;
/// each sumcheck round against the running claim; and at the end both
/// `claim == ⟨yr, B⟩` (B = folded, glued batched generator rows, computed
/// here from the opened rows) and, per final query, the Ligero row check
/// `⟨row_q, eq(ρ)⟩ == Enc(yr)[q]`.
fn verify_inner<T, U, F, S>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    fs: &mut F,
    select_claims: S,
) -> crate::Result<Option<Vec<EvalClaim<T>>>>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
    F: Transcript,
    S: FnOnce(&mut F) -> Option<Vec<EvalClaim<T>>>,
{
    if !config.is_well_formed() {
        return Err(crate::LigeritoError::InvalidProof);
    }
    let steps = config.recursive_steps;
    let last = steps - 1;
    let n_total = config.poly_log_size();
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.sumcheck_transcript.transcript.len() != config.ks.iter().sum::<usize>()
        || proof.final_ligero_proof.yr.len() != 1 << config.log_dims[last]
    {
        return Ok(None);
    }

    config.absorb_into(fs);
    fs.absorb_root(&proof.initial_ligero_cm.root);
    let Some(claims) = select_claims(fs) else {
        return Ok(None);
    };
    let expected_eval_rounds = if claims.is_empty() { 0 } else { config.initial_k };
    if proof.eval_rounds.len() != expected_eval_rounds
        || claims.iter().any(|c| c.index >> n_total != 0)
    {
        return Ok(None);
    }
    absorb_claims(fs, &claims);

    // Initial challenges ρ_0, from the eval sumcheck when there are claims.
    let mut sum = U::zero();
    let mut eval_alphas = Vec::new();
    let mut rho_0 = Vec::with_capacity(config.initial_k);
    if claims.is_empty() {
        for _ in 0..config.initial_k {
            rho_0.push(fs.get_challenge::<U>());
        }
    } else {
        eval_alphas = (0..claims.len()).map(|_| fs.get_challenge::<U>()).collect();
        for (c, &a) in claims.iter().zip(&eval_alphas) {
            sum = sum.add(&a.mul(&U::from(c.value)));
        }
        for round in &proof.eval_rounds {
            if round.s0.add(&round.s1) != sum {
                return Ok(None);
            }
            fs.absorb_elem(round.s0);
            fs.absorb_elem(round.s1);
            fs.absorb_elem(round.s2);
            let r = fs.get_challenge::<U>();
            sum = eval_round_poly((round.s0, round.s1, round.s2), r);
            rho_0.push(r);
        }
    }

    fs.absorb_root(&proof.recursive_commitments[0].root);

    let mut hashed_buf: Vec<Hash> = Vec::with_capacity(config.num_queries);
    let mut alpha_pows_buf: Vec<U> = Vec::with_capacity(config.num_queries);
    let max_k = config.ks.iter().copied().max().unwrap_or(0);
    let mut rs = Vec::with_capacity(max_k);
    let mut eq_buf: Vec<U> = Vec::with_capacity(1usize << max_k.max(config.initial_k));

    let initial = &proof.initial_ligero_proof;
    let Some(queries) = open_round(
        fs,
        config,
        &proof.initial_ligero_cm.root,
        &initial.merkle_proof,
        &initial.opened_rows,
        config.initial_dim + config.log_inv_rate,
        1 << config.initial_k,
        &mut hashed_buf,
    ) else {
        return Ok(None);
    };
    let alpha = fs.get_challenge::<U>();
    let total_a_cap = config
        .num_queries
        .saturating_mul(config.initial_dim + config.log_dims[..last].iter().sum::<usize>());
    let mut basis = FactoredBasis::with_capacity(
        config.num_queries.saturating_mul(steps),
        total_a_cap,
    );
    fill_eq_table_lsb(&rho_0, &mut eq_buf);
    let sks_vks_t: Vec<T> = eval_sk_at_vks(1 << config.initial_dim);
    let s_0 = basis.add_queries_with_eq_and_sks::<T>(
        config.initial_dim,
        &sks_vks_t,
        &initial.opened_rows,
        &queries,
        &eq_buf,
        alpha,
        U::one(),
        &mut alpha_pows_buf,
    );
    fs.absorb_elem(s_0);

    if claims.is_empty() {
        sum = s_0;
    } else {
        // Q(ρ_0, ·): claim k sits at z_k >> initial_k with weight
        // α_k · eq(z_k mod 2^initial_k, ρ_0); glue b_0 in with β
        let beta = fs.get_challenge::<U>();
        basis.scale(beta);
        let col_mask = (1usize << config.initial_k) - 1;
        for (c, &a) in claims.iter().zip(&eval_alphas) {
            let w = a.mul(&eq_buf[c.index & col_mask]);
            basis.sparse.push((c.index >> config.initial_k, w));
        }
        sum = sum.add(&beta.mul(&s_0));
    }

    let max_rec_log_dim = if cfg!(feature = "prover") {
        config.log_dims[..last].iter().copied().max()
    } else {
        config.log_dims.iter().copied().max()
    };
    let sks_vks_u: Vec<U> = match max_rec_log_dim {
        Some(d) => eval_sk_at_vks(1 << d),
        None => Vec::new(),
    };

    let mut rounds = proof.sumcheck_transcript.transcript.iter();

    for i in 0..steps {
        rs.clear();
        for _ in 0..config.ks[i] {
            let Some(&coeffs) = rounds.next() else {
                return Ok(None);
            };
            if coeffs.0.add(&coeffs.1) != sum {
                return Ok(None);
            }
            fs.absorb_elem(coeffs.0);
            fs.absorb_elem(coeffs.1);
            fs.absorb_elem(coeffs.2);
            let r = fs.get_challenge::<U>();
            sum = eval_round_poly(coeffs, r);
            basis.fold(r);
            rs.push(r);
        }

        let root = &proof.recursive_commitments[i].root;
        let log_rows = config.log_dims[i] + config.log_inv_rate;
        if i == last {
            let fin = &proof.final_ligero_proof;
            fs.absorb_elems(&fin.yr);
            let Some(queries) = open_round(
                fs,
                config,
                root,
                &fin.merkle_proof,
                &fin.opened_rows,
                log_rows,
                1 << config.ks[i],
                &mut hashed_buf,
            ) else {
                return Ok(None);
            };

            // the sumcheck chain must end in the claimed folded message
            if basis.inner(&fin.yr) != sum {
                return Ok(None);
            }

            // every opened row of the final commitment must agree with yr:
            // ⟨row_q, eq(rs)⟩ = Enc(yr)[q] = ⟨yr, ⊗_j (1, s_j(ω_q))⟩
            fill_eq_table_lsb(&rs, &mut eq_buf);
            if !verify_final_rows(
                &fin.yr,
                &fin.opened_rows,
                &queries,
                &eq_buf,
                config.log_dims[i],
                log_rows,
                &sks_vks_u,
            ) {
                return Ok(None);
            }
            return Ok(Some(claims));
        }

        fs.absorb_root(&proof.recursive_commitments[i + 1].root);
        let ligero_proof = &proof.recursive_proofs[i];
        let Some(queries) = open_round(
            fs,
            config,
            root,
            &ligero_proof.merkle_proof,
            &ligero_proof.opened_rows,
            log_rows,
            1 << config.ks[i],
            &mut hashed_buf,
        ) else {
            return Ok(None);
        };
        let alpha = fs.get_challenge::<U>();
        // β is drawn after s is absorbed, so add the rows unscaled and fix up
        let start = basis.rows.len();
        fill_eq_table_lsb(&rs, &mut eq_buf);
        let s = basis.add_queries_with_eq_and_sks::<U>(
            config.log_dims[i],
            &sks_vks_u,
            &ligero_proof.opened_rows,
            &queries,
            &eq_buf,
            alpha,
            U::one(),
            &mut alpha_pows_buf,
        );
        fs.absorb_elem(s);
        let beta = fs.get_challenge::<U>();
        sum = sum.add(&beta.mul(&s));
        for (c, _, _) in &mut basis.rows[start..] {
            *c = c.mul(&beta);
        }
    }

    unreachable!("the final round returns")
}

/// Verify with custom transcript implementation
pub fn verify_with_transcript<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    mut fs: impl Transcript,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    verify_inner(config, proof, &mut fs, |_| Some(Vec::new())).map(|r| r.is_some())
}

/// Verify a proof from `prove_with_evaluations`: the commitment opens to a
/// polynomial with `P(z_k) = v_k` for every claim.
pub fn verify_with_evaluations<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    claims: &[EvalClaim<T>],
    mut fs: impl Transcript,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    if claims.is_empty() {
        return Err(crate::LigeritoError::InvalidProof);
    }
    verify_inner(config, proof, &mut fs, |_| Some(claims.to_vec())).map(|r| r.is_some())
}

/// Verify a proof from `prove_with_post_commit_claims`: draws the post-commit challenge indices
/// from `fs` right after absorbing `proof.initial_ligero_cm.root`, pairs them with `opened_values`,
/// verifies the Ligerito opening, and returns `Ok(Some(claims))` iff valid.
pub fn verify_with_post_commit_claims<T, U, F, S>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    opened_values: &[T],
    mut fs: F,
    select_indices: S,
) -> crate::Result<Option<Vec<EvalClaim<T>>>>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
    F: Transcript,
    S: FnOnce(&mut F) -> Vec<usize>,
{
    verify_inner(config, proof, &mut fs, |tr| {
        let indices = select_indices(tr);
        if indices.len() != opened_values.len() {
            return None;
        }
        Some(
            indices
                .into_iter()
                .zip(opened_values.iter().copied())
                .map(|(index, value)| EvalClaim { index, value })
                .collect(),
        )
    })
}

/// Verify a proof from `prove_with_post_commit_linear_claims` (or its grinded counterpart):
/// derives post-commit linear claims `Σ_{(idx, w)} w · P[idx] == value` right after absorbing
/// `proof.initial_ligero_cm.root`, verifies optional per-phase grinding nonces, the glued
/// evaluation sumcheck, and the full Ligerito opening.
fn verify_linear_claims_inner<T, U, F, S>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    mut fs: F,
    grind: Option<(u32, &[u64])>,
    use_eval_claim_domain: bool,
    select_claims: S,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
    F: Transcript,
    S: FnOnce(&mut F, &[u8; 32]) -> Option<Vec<LinearClaim<U>>>,
{
    let grind_bits = grind.map(|(b, _)| b).unwrap_or(0);
    if !config.is_well_formed_with_grind(grind_bits) {
        return Err(crate::LigeritoError::InvalidProof);
    }
    let steps = config.recursive_steps;
    let last = steps - 1;
    let n_total = config.poly_log_size();
    let poly_len = 1usize << n_total;
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.sumcheck_transcript.transcript.len() != config.ks.iter().sum::<usize>()
        || proof.final_ligero_proof.yr.len() != 1 << config.log_dims[last]
    {
        return Ok(false);
    }
    let mut nonce_iter = match grind {
        Some((bits, nonces)) if bits > 0 => {
            if nonces.len() != steps + 1 {
                return Ok(false);
            }
            Some((bits, nonces.iter().copied()))
        }
        Some((_, nonces)) => {
            if !nonces.is_empty() {
                return Ok(false);
            }
            None
        }
        None => None,
    };
    let next_grind = |iter: &mut Option<(u32, core::iter::Copied<core::slice::Iter<'_, u64>>)>| {
        iter.as_mut().and_then(|(b, it)| it.next().map(|n| (*b, n)))
    };

    config.absorb_into(&mut fs);
    fs.absorb_root(&proof.initial_ligero_cm.root);
    let root_bytes = proof.initial_ligero_cm.root.root.unwrap_or([0u8; 32]);
    let Some(claims) = select_claims(&mut fs, &root_bytes) else {
        return Ok(false);
    };
    let expected_eval_rounds = if claims.is_empty() { 0 } else { config.initial_k };
    if proof.eval_rounds.len() != expected_eval_rounds
        || claims.iter().any(|c| !c.check_bounds(poly_len))
    {
        return Ok(false);
    }
    if use_eval_claim_domain && claims.is_empty() {
        absorb_claims::<T>(&mut fs, &[]);
    } else {
        absorb_linear_claims(&mut fs, &claims);
    }

    let mut sum = U::zero();
    let mut eval_alphas = Vec::new();
    let mut rho_0 = Vec::with_capacity(config.initial_k);
    if claims.is_empty() {
        for _ in 0..config.initial_k {
            rho_0.push(fs.get_challenge::<U>());
        }
    } else {
        eval_alphas = (0..claims.len()).map(|_| fs.get_challenge::<U>()).collect();
        for (c, &a) in claims.iter().zip(&eval_alphas) {
            sum = sum.add(&a.mul(&c.value));
        }
        for round in &proof.eval_rounds {
            if round.s0.add(&round.s1) != sum {
                return Ok(false);
            }
            fs.absorb_elem(round.s0);
            fs.absorb_elem(round.s1);
            fs.absorb_elem(round.s2);
            let r = fs.get_challenge::<U>();
            sum = eval_round_poly((round.s0, round.s1, round.s2), r);
            rho_0.push(r);
        }
    }

    fs.absorb_root(&proof.recursive_commitments[0].root);

    let mut hashed_buf: Vec<Hash> = Vec::with_capacity(config.num_queries);
    let mut alpha_pows_buf: Vec<U> = Vec::with_capacity(config.num_queries);
    let max_k = config.ks.iter().copied().max().unwrap_or(0);
    let mut rs = Vec::with_capacity(max_k);
    let mut eq_buf: Vec<U> = Vec::with_capacity(1usize << max_k.max(config.initial_k));

    let initial = &proof.initial_ligero_proof;
    let g0 = next_grind(&mut nonce_iter);
    let Some(queries) = open_round_grinded(
        &mut fs,
        config,
        &proof.initial_ligero_cm.root,
        &initial.merkle_proof,
        &initial.opened_rows,
        config.initial_dim + config.log_inv_rate,
        1 << config.initial_k,
        g0,
        &mut hashed_buf,
    ) else {
        return Ok(false);
    };
    let alpha = fs.get_challenge::<U>();
    let total_a_cap = config
        .num_queries
        .saturating_mul(config.initial_dim + config.log_dims[..last].iter().sum::<usize>());
    let mut basis = FactoredBasis::with_capacity(
        config.num_queries.saturating_mul(steps),
        total_a_cap,
    );
    fill_eq_table_lsb(&rho_0, &mut eq_buf);
    let sks_vks_t: Vec<T> = eval_sk_at_vks(1 << config.initial_dim);
    let s_0 = basis.add_queries_with_eq_and_sks::<T>(
        config.initial_dim,
        &sks_vks_t,
        &initial.opened_rows,
        &queries,
        &eq_buf,
        alpha,
        U::one(),
        &mut alpha_pows_buf,
    );
    fs.absorb_elem(s_0);

    if claims.is_empty() {
        sum = s_0;
    } else {
        let beta = fs.get_challenge::<U>();
        basis.scale(beta);

        let k = config.initial_k;
        let row_width = 1usize << k;
        let col_mask = row_width - 1;
        let num_rows = poly_len >> k;
        let mut row_acc = vec![U::zero(); num_rows];
        let mut eq_col_scaled = Vec::new();
        let mut eq_elem_scaled = Vec::new();
        let mut dot_scratch = Vec::new();
        for (c, &a) in claims.iter().zip(&eval_alphas) {
            if a == U::zero() || c.logical_len() == 0 {
                continue;
            }
            match &c.form {
                LinearClaimForm::Sparse(weights) => {
                    scale_into(&eq_buf, a, &mut eq_col_scaled);
                    accumulate_sparse_entries(&mut row_acc, weights, &eq_col_scaled, k, col_mask);
                }
                LinearClaimForm::OuterProduct { row_w, col_w, .. } => {
                    scale_into(&eq_buf, a, &mut eq_col_scaled);
                    let cols = col_w.len();
                    if cols >= row_width && cols % row_width == 0 {
                        accumulate_outer_wide(
                            &mut row_acc,
                            0,
                            row_w,
                            col_w,
                            &eq_col_scaled,
                            row_width,
                            &mut dot_scratch,
                        );
                    } else if cols > 0 && row_width > cols && row_width % cols == 0 {
                        accumulate_outer_narrow(
                            &mut row_acc,
                            0,
                            row_w,
                            col_w,
                            &eq_col_scaled,
                            row_width,
                            &mut dot_scratch,
                        );
                    } else {
                        for (i, &rw) in row_w.iter().enumerate() {
                            if rw == U::zero() {
                                continue;
                            }
                            let base = i * cols;
                            for (col, &cw) in col_w.iter().enumerate() {
                                if cw == U::zero() {
                                    continue;
                                }
                                let idx = base + col;
                                let row_idx = idx >> k;
                                row_acc[row_idx] = row_acc[row_idx]
                                    .add(&rw.mul(&cw).mul(&eq_col_scaled[idx & col_mask]));
                            }
                        }
                    }
                }
                LinearClaimForm::Elem4Sparse { elems, basis } => {
                    if row_width >= 4 && (row_width & 3) == 0 {
                        let elem_width = row_width / 4;
                        let elem_mask = elem_width - 1;
                        let ek = k - 2;
                        if !fill_eq_elem_scaled(&eq_buf, a, basis, elem_width, &mut eq_elem_scaled)
                        {
                            continue;
                        }
                        accumulate_sparse_entries(
                            &mut row_acc,
                            elems,
                            &eq_elem_scaled,
                            ek,
                            elem_mask,
                        );
                    } else {
                        scale_into(&eq_buf, a, &mut eq_col_scaled);
                        c.for_each_weight(|idx, w| {
                            let row_idx = idx >> k;
                            row_acc[row_idx] =
                                row_acc[row_idx].add(&w.mul(&eq_col_scaled[idx & col_mask]));
                        });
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
                    if row_width >= 4 && (row_width & 3) == 0 && cols > 0 {
                        let elem_width = row_width / 4;
                        let elem_mask = elem_width - 1;
                        let ek = k - 2;
                        if !fill_eq_elem_scaled(&eq_buf, a, basis, elem_width, &mut eq_elem_scaled)
                        {
                            continue;
                        }
                        if base_elem % elem_width == 0
                            && cols >= elem_width
                            && cols % elem_width == 0
                        {
                            accumulate_outer_wide(
                                &mut row_acc,
                                base_elem / elem_width,
                                row_w,
                                col_w,
                                &eq_elem_scaled,
                                elem_width,
                                &mut dot_scratch,
                            );
                        } else if base_elem % elem_width == 0
                            && elem_width > cols
                            && elem_width % cols == 0
                        {
                            accumulate_outer_narrow(
                                &mut row_acc,
                                base_elem / elem_width,
                                row_w,
                                col_w,
                                &eq_elem_scaled,
                                elem_width,
                                &mut dot_scratch,
                            );
                        } else {
                            for (s, &rw) in row_w.iter().enumerate() {
                                if rw == U::zero() {
                                    continue;
                                }
                                let row_base = base_elem + s * cols;
                                for (t, &cw) in col_w.iter().enumerate() {
                                    if cw == U::zero() {
                                        continue;
                                    }
                                    let elem_idx = row_base + t;
                                    let row_idx = elem_idx >> ek;
                                    row_acc[row_idx] = row_acc[row_idx]
                                        .add(&rw.mul(&cw).mul(&eq_elem_scaled[elem_idx & elem_mask]));
                                }
                            }
                        }
                    } else {
                        scale_into(&eq_buf, a, &mut eq_col_scaled);
                        c.for_each_weight(|idx, w| {
                            let row_idx = idx >> k;
                            row_acc[row_idx] =
                                row_acc[row_idx].add(&w.mul(&eq_col_scaled[idx & col_mask]));
                        });
                    }
                }
            }
        }
        for (row_idx, w) in row_acc.into_iter().enumerate() {
            if w != U::zero() {
                basis.sparse.push((row_idx, w));
            }
        }
        sum = sum.add(&beta.mul(&s_0));
    }

    let max_rec_log_dim = if cfg!(feature = "prover") {
        config.log_dims[..last].iter().copied().max()
    } else {
        config.log_dims.iter().copied().max()
    };
    let sks_vks_u: Vec<U> = match max_rec_log_dim {
        Some(d) => eval_sk_at_vks(1 << d),
        None => Vec::new(),
    };

    let mut rounds = proof.sumcheck_transcript.transcript.iter();

    for i in 0..steps {
        rs.clear();
        for _ in 0..config.ks[i] {
            let Some(&coeffs) = rounds.next() else {
                return Ok(false);
            };
            if coeffs.0.add(&coeffs.1) != sum {
                return Ok(false);
            }
            fs.absorb_elem(coeffs.0);
            fs.absorb_elem(coeffs.1);
            fs.absorb_elem(coeffs.2);
            let r = fs.get_challenge::<U>();
            sum = eval_round_poly(coeffs, r);
            basis.fold(r);
            rs.push(r);
        }

        let root = &proof.recursive_commitments[i].root;
        let log_rows = config.log_dims[i] + config.log_inv_rate;
        if i == last {
            let fin = &proof.final_ligero_proof;
            fs.absorb_elems(&fin.yr);
            let gf = next_grind(&mut nonce_iter);
            let Some(queries) = open_round_grinded(
                &mut fs,
                config,
                root,
                &fin.merkle_proof,
                &fin.opened_rows,
                log_rows,
                1 << config.ks[i],
                gf,
                &mut hashed_buf,
            ) else {
                return Ok(false);
            };
            if basis.inner(&fin.yr) != sum {
                return Ok(false);
            }
            fill_eq_table_lsb(&rs, &mut eq_buf);
            return Ok(verify_final_rows(
                &fin.yr,
                &fin.opened_rows,
                &queries,
                &eq_buf,
                config.log_dims[i],
                log_rows,
                &sks_vks_u,
            ));
        }

        fs.absorb_root(&proof.recursive_commitments[i + 1].root);
        let ligero_proof = &proof.recursive_proofs[i];
        let gi = next_grind(&mut nonce_iter);
        let Some(queries) = open_round_grinded(
            &mut fs,
            config,
            root,
            &ligero_proof.merkle_proof,
            &ligero_proof.opened_rows,
            log_rows,
            1 << config.ks[i],
            gi,
            &mut hashed_buf,
        ) else {
            return Ok(false);
        };
        let alpha = fs.get_challenge::<U>();
        let start = basis.rows.len();
        fill_eq_table_lsb(&rs, &mut eq_buf);
        let s = basis.add_queries_with_eq_and_sks::<U>(
            config.log_dims[i],
            &sks_vks_u,
            &ligero_proof.opened_rows,
            &queries,
            &eq_buf,
            alpha,
            U::one(),
            &mut alpha_pows_buf,
        );
        fs.absorb_elem(s);
        let beta = fs.get_challenge::<U>();
        sum = sum.add(&beta.mul(&s));
        for (c, _, _) in &mut basis.rows[start..] {
            *c = c.mul(&beta);
        }
    }

    unreachable!("the final round returns")
}

/// Verify a proof from `prove_with_post_commit_linear_claims`: derives post-commit linear
/// claims `Σ_{(idx, w)} w · P[idx] == value` right after absorbing `proof.initial_ligero_cm.root`,
/// verifies the glued evaluation sumcheck + full Ligerito opening, and returns `Ok(true)` iff valid.
pub fn verify_with_post_commit_linear_claims<T, U, F, S>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    fs: F,
    select_claims: S,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
    F: Transcript,
    S: FnOnce(&mut F, &[u8; 32]) -> Option<Vec<LinearClaim<U>>>,
{
    verify_linear_claims_inner(config, proof, fs, None, false, select_claims)
}

/// Verify a [`crate::GrindedLigeritoProof`] against an [`crate::security::AdmissionPolicy`].
#[cfg(feature = "std")]
pub fn verify_grinded<T, U>(
    config: &VerifierConfig,
    proof: &crate::GrindedLigeritoProof<T, U>,
    policy: crate::security::AdmissionPolicy,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    crate::security::admit(config, proof.grind_bits, policy).map_err(|_| {
        crate::LigeritoError::InvalidConfig("config rejected by admission policy".into())
    })?;
    verify_linear_claims_inner(
        config,
        &proof.proof,
        FiatShamir::new_blake3(),
        Some((proof.grind_bits, &proof.grind_nonces)),
        true,
        |_, _| Some(Vec::new()),
    )
}

/// Verify a [`crate::GrindedLigeritoProof`] with post-commit linear claims against an
/// [`crate::security::AdmissionPolicy`].
#[cfg(feature = "std")]
pub fn verify_grinded_with_post_commit_linear_claims<T, U, F, S>(
    config: &VerifierConfig,
    proof: &crate::GrindedLigeritoProof<T, U>,
    fs: F,
    policy: crate::security::AdmissionPolicy,
    select_claims: S,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
    F: Transcript,
    S: FnOnce(&mut F, &[u8; 32]) -> Option<Vec<LinearClaim<U>>>,
{
    crate::security::admit(config, proof.grind_bits, policy)
        .map_err(|_| crate::LigeritoError::InvalidConfig("config rejected by admission policy".into()))?;
    verify_linear_claims_inner(
        config,
        &proof.proof,
        fs,
        Some((proof.grind_bits, &proof.grind_nonces)),
        false,
        select_claims,
    )
}

/// Deterministic upper bound (in bytes) on a postcard-serialized [`FinalizedLigeritoProof`]
/// for `config` (used by [`verify_bytes_admitted`] to reject oversized/OOM payloads before decode).
pub fn max_proof_bytes_for_config<T, U>(config: &VerifierConfig) -> usize {
    let t_bytes = core::mem::size_of::<T>();
    let u_bytes = core::mem::size_of::<U>();
    let q = config.num_queries;
    let hash_bytes = 32usize;

    let init_log_rows = config.initial_dim + config.log_inv_rate;
    let init_row_bytes = (1usize << config.initial_k).saturating_mul(t_bytes);
    let mut total = hash_bytes
        .saturating_add(q.saturating_mul(init_row_bytes))
        .saturating_add(q.saturating_mul(init_log_rows).saturating_mul(hash_bytes));

    for i in 0..config.recursive_steps {
        let log_rows = config.log_dims[i].saturating_add(config.log_inv_rate);
        let row_bytes = (1usize << config.ks[i]).saturating_mul(u_bytes);
        total = total
            .saturating_add(hash_bytes)
            .saturating_add(q.saturating_mul(row_bytes))
            .saturating_add(q.saturating_mul(log_rows).saturating_mul(hash_bytes));
        if i == config.recursive_steps - 1 {
            total = total.saturating_add((1usize << config.log_dims[i]).saturating_mul(u_bytes));
        }
    }

    let sc_rounds: usize = config.ks.iter().sum::<usize>().saturating_add(config.initial_k);
    total = total.saturating_add(sc_rounds.saturating_mul(3).saturating_mul(u_bytes));
    total.saturating_add(total / 2).saturating_add(4096)
}

/// SHA256-based verification for compatibility
pub fn verify_sha256<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    let fs = FiatShamir::new_sha256(1234);
    verify_with_transcript(config, proof, fs)
}

/// Same as `verify` (kept for API compatibility).
pub fn verify_debug<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    verify(config, proof)
}

/// Same as `verify_with_transcript` (kept for API compatibility).
pub fn verify_complete_with_transcript<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
    fs: impl Transcript,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    verify_with_transcript(config, proof, fs)
}

/// complete verifier with default bare-metal BLAKE3 sponge transcript
pub fn verify_complete<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    verify_complete_blake3(config, proof)
}

/// complete verifier with the bare-metal BLAKE3 sponge transcript (default)
pub fn verify_complete_blake3<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    let fs = FiatShamir::new_blake3();
    verify_complete_with_transcript(config, proof, fs)
}

/// complete verifier with the SHA-256 transcript
pub fn verify_complete_sha256<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    let fs = FiatShamir::new_sha256(1234);
    verify_complete_with_transcript(config, proof, fs)
}

/// complete verifier with BLAKE2b transcript (optimized for Substrate runtimes)
///
/// Uses `sp_io::hashing::blake2_256` in no_std for efficient host function calls.
/// Proofs must be generated with `prove_blake2b()` to be compatible.
#[cfg(feature = "transcript-blake2b")]
pub fn verify_blake2b<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    let fs = FiatShamir::new_blake2b();
    verify_with_transcript(config, proof, fs)
}

/// complete verifier with BLAKE2b transcript
#[cfg(feature = "transcript-blake2b")]
pub fn verify_complete_blake2b<T, U>(
    config: &VerifierConfig,
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
{
    let fs = FiatShamir::new_blake2b();
    verify_complete_with_transcript(config, proof, fs)
}

// ============================================================================
// bytes-based verification (no_std, no atomics, no SCALE codec)
// ============================================================================

/// Verify a proof from serialized bytes using postcard (no_std serde format).
///
/// This function handles deserialization internally, avoiding the need for
/// parity-scale-codec (which requires Arc/atomics). Suitable for on-chain
/// verification on targets like riscv32em (PolkaVM/JAM).
///
/// The proof bytes must be serialized with `postcard::to_allocvec()` by the prover.
/// Public outputs bytes are absorbed into the transcript before verification.
///
/// Returns Ok(true) if the proof is valid, Ok(false) if invalid, Err on deserialize failure.
#[cfg(feature = "postcard-serde")]
pub fn verify_bytes<T, U>(
    config: &VerifierConfig,
    proof_bytes: &[u8],
    public_outputs_bytes: &[u8],
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync + serde::de::DeserializeOwned,
    U: BinaryFieldElement + Send + Sync + From<T> + serde::de::DeserializeOwned + 'static,
{
    let proof: FinalizedLigeritoProof<T, U> =
        postcard::from_bytes(proof_bytes).map_err(|_| crate::LigeritoError::InvalidProof)?;

    let mut fs = FiatShamir::new_blake3();
    fs.absorb_bytes(b"public_outputs", public_outputs_bytes);

    verify_with_transcript(config, &proof, fs)
}

/// Hardened byte verifier modeled on Binary Jolt's admission + bounded decoding discipline:
/// 1. Validates `config` against `policy` BEFORE reading any proof bytes.
/// 2. Rejects oversized/OOM payloads exceeding [`max_proof_bytes_for_config`] BEFORE deserializing.
/// 3. Validates exact vector shapes (`opened_rows`, `merkle_proof.siblings`, `yr`, `sumcheck_transcript`)
///    before running cryptographic checks.
#[cfg(all(feature = "std", feature = "postcard-serde"))]
pub fn verify_bytes_admitted<T, U>(
    config: &VerifierConfig,
    proof_bytes: &[u8],
    public_outputs_bytes: &[u8],
    policy: crate::security::AdmissionPolicy,
) -> crate::Result<bool>
where
    T: BinaryFieldElement + Send + Sync + serde::de::DeserializeOwned,
    U: BinaryFieldElement + Send + Sync + From<T> + serde::de::DeserializeOwned + 'static,
{
    crate::security::admit(config, 0, policy).map_err(|_| {
        crate::LigeritoError::InvalidConfig("config rejected by admission policy".into())
    })?;
    if proof_bytes.len() > max_proof_bytes_for_config::<T, U>(config) {
        return Err(crate::LigeritoError::InvalidProof);
    }
    let proof: FinalizedLigeritoProof<T, U> =
        postcard::from_bytes(proof_bytes).map_err(|_| crate::LigeritoError::InvalidProof)?;

    let steps = config.recursive_steps;
    if proof.recursive_commitments.len() != steps
        || proof.recursive_proofs.len() != steps - 1
        || proof.sumcheck_transcript.transcript.len() != config.ks.iter().sum::<usize>()
        || proof.final_ligero_proof.yr.len() != 1 << config.log_dims[steps - 1]
    {
        return Ok(false);
    }
    let init_rows = 1usize << (config.initial_dim + config.log_inv_rate);
    let init_q = config.num_queries.min(init_rows);
    let init_max_siblings = init_q.saturating_mul(config.initial_dim + config.log_inv_rate);
    if proof.initial_ligero_proof.opened_rows.len() != init_q
        || proof.initial_ligero_proof.merkle_proof.siblings.len() > init_max_siblings
        || proof
            .initial_ligero_proof
            .opened_rows
            .iter()
            .any(|r| r.len() != 1 << config.initial_k)
    {
        return Ok(false);
    }
    for i in 0..steps - 1 {
        let log_rows = config.log_dims[i] + config.log_inv_rate;
        let q = config.num_queries.min(1usize << log_rows);
        let max_sib = q.saturating_mul(log_rows);
        if proof.recursive_proofs[i].opened_rows.len() != q
            || proof.recursive_proofs[i].merkle_proof.siblings.len() > max_sib
            || proof.recursive_proofs[i]
                .opened_rows
                .iter()
                .any(|r| r.len() != 1 << config.ks[i])
        {
            return Ok(false);
        }
    }
    let last_log_rows = config.log_dims[steps - 1] + config.log_inv_rate;
    let last_q = config.num_queries.min(1usize << last_log_rows);
    let last_max_sib = last_q.saturating_mul(last_log_rows);
    if proof.final_ligero_proof.opened_rows.len() != last_q
        || proof.final_ligero_proof.merkle_proof.siblings.len() > last_max_sib
        || proof
            .final_ligero_proof
            .opened_rows
            .iter()
            .any(|r| r.len() != 1 << config.ks[steps - 1])
    {
        return Ok(false);
    }

    let mut fs = FiatShamir::new_blake3();
    if !public_outputs_bytes.is_empty() {
        fs.absorb_bytes(b"public_outputs", public_outputs_bytes);
    }
    verify_with_transcript(config, &proof, fs)
}

/// Serialize a proof to bytes using postcard (for prover side).
///
/// The resulting bytes can be verified with `verify_bytes()`.
#[cfg(feature = "postcard-serde")]
pub fn proof_to_bytes<T, U>(
    proof: &FinalizedLigeritoProof<T, U>,
) -> crate::Result<Vec<u8>>
where
    T: BinaryFieldElement + Send + Sync + serde::Serialize,
    U: BinaryFieldElement + Send + Sync + serde::Serialize,
{
    postcard::to_allocvec(proof).map_err(|_| crate::LigeritoError::InvalidProof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configs::{hardcoded_config_12, hardcoded_config_12_verifier};
    use crate::prover::prove;
    use ligerito_binary_fields::{BinaryElem128, BinaryElem32};
    use std::marker::PhantomData;

    #[test]
    fn test_verify_simple_proof() {
        let prover_config =
            hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = hardcoded_config_12_verifier();

        // Test with simple polynomial
        let poly = vec![BinaryElem32::one(); 1 << 12];

        let proof = prove(&prover_config, &poly).expect("Proof generation failed");
        let result = verify(&verifier_config, &proof).expect("Verification failed");

        assert!(result, "Verification should succeed for valid proof");
    }

    #[test]
    fn test_verify_zero_polynomial() {
        let prover_config =
            hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = hardcoded_config_12_verifier();

        // Test with zero polynomial
        let poly = vec![BinaryElem32::zero(); 1 << 12];

        let proof = prove(&prover_config, &poly).expect("Proof generation failed");
        let result = verify(&verifier_config, &proof).expect("Verification failed");

        assert!(result, "Verification should succeed for zero polynomial");
    }

    #[test]
    fn test_verify_with_sha256() {
        let prover_config =
            hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = hardcoded_config_12_verifier();

        // Test with patterned polynomial
        let mut poly = vec![BinaryElem32::zero(); 1 << 12];
        poly[0] = BinaryElem32::one();
        poly[1] = BinaryElem32::from(2);

        let proof = crate::prover::prove_sha256(&prover_config, &poly)
            .expect("SHA256 proof generation failed");
        let result = verify_sha256(&verifier_config, &proof).expect("SHA256 verification failed");

        assert!(result, "SHA256 verification should succeed");
    }

    #[test]
    fn test_debug_verification() {
        let prover_config =
            hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = hardcoded_config_12_verifier();

        // Use a non-constant polynomial to avoid degenerate case
        let poly: Vec<BinaryElem32> = (0..(1 << 12))
            .map(|i| BinaryElem32::from((i * 7 + 13) as u32)) // Some pattern to ensure diversity
            .collect();

        let proof = prove(&prover_config, &poly).expect("Proof generation failed");
        let result = verify_debug(&verifier_config, &proof).expect("Debug verification failed");

        assert!(result, "Debug verification should succeed");
    }

    #[test]
    #[cfg(feature = "transcript-blake2b")]
    fn test_blake2b_transcript_compatibility() {
        use crate::prover::prove_blake2b;

        let prover_config =
            hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = hardcoded_config_12_verifier();

        // Test with patterned polynomial
        let poly: Vec<BinaryElem32> = (0..(1 << 12))
            .map(|i| BinaryElem32::from((i * 7 + 13) as u32))
            .collect();

        // Prove with Blake2b
        let proof = prove_blake2b(&prover_config, &poly).expect("Blake2b proof generation failed");

        // Verify with Blake2b
        let result = verify_blake2b(&verifier_config, &proof).expect("Blake2b verification failed");

        assert!(
            result,
            "Blake2b verification should succeed for valid proof"
        );

        // Also test complete verifier
        let proof2 = prove_blake2b(&prover_config, &poly).expect("Blake2b proof generation failed");
        let result2 = verify_complete_blake2b(&verifier_config, &proof2)
            .expect("Blake2b complete verification failed");

        assert!(result2, "Blake2b complete verification should succeed");
    }

    #[test]
    #[cfg(feature = "transcript-blake2b")]
    fn test_sha256_transcript_compatibility() {
        // This test verifies that SHA256 proofs cannot be verified with Blake2b
        // (and vice versa) - they are NOT compatible
        use crate::prover::prove_sha256;

        let prover_config =
            hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let verifier_config = hardcoded_config_12_verifier();

        let poly: Vec<BinaryElem32> = (0..(1 << 12))
            .map(|i| BinaryElem32::from((i * 7 + 13) as u32))
            .collect();

        // Prove with SHA256
        let sha_proof =
            prove_sha256(&prover_config, &poly).expect("SHA256 proof generation failed");

        // Trying to verify SHA256 proof with Blake2b should fail
        let result = verify_blake2b(&verifier_config, &sha_proof)
            .expect("Verification call should not panic");

        assert!(
            !result,
            "SHA256 proof should NOT verify with Blake2b transcript"
        );
    }

    /// Commit uniformly random (non-codeword) matrices and follow the
    /// transcript exactly, patching every round message so `g(0) + g(1)`
    /// matches the running claim. This forgery verified before the fix.
    #[test]
    fn test_random_matrix_forgery_rejected() {
        use crate::data_structures::{finalize, RecursiveLigeroWitness};
        use crate::sumcheck_polys::{fold_lsb, induce_sumcheck_poly, product_round_coeffs};
        use crate::{
            FinalLigeroProof, LigeritoProof, RecursiveLigeroCommitment, RecursiveLigeroProof,
            SumcheckTranscript,
        };
        type T = BinaryElem32;
        type U = BinaryElem128;

        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        fn garbage<F: BinaryFieldElement + bytemuck::Pod + Send + Sync>(
            rows: usize,
            cols: usize,
            rnd: &mut impl FnMut() -> u64,
        ) -> RecursiveLigeroWitness<F> {
            let data: Vec<F> = (0..rows * cols).map(|_| F::from_bits(rnd())).collect();
            RecursiveLigeroWitness::from_columns(data, cols)
        }

        let pc = hardcoded_config_12(PhantomData::<T>, PhantomData::<U>);
        let vc = hardcoded_config_12_verifier();
        let mut fs = FiatShamir::new_sha256(0);

        vc.absorb_into(&mut fs);
        let w0 = garbage::<T>(pc.initial_dims.0 * 4, pc.initial_dims.1, &mut rnd);
        let cm0 = RecursiveLigeroCommitment { root: w0.tree.get_root() };
        fs.absorb_root(&cm0.root);
        absorb_claims::<T>(&mut fs, &[]);
        let rho0: Vec<U> = (0..vc.initial_k).map(|_| fs.get_challenge()).collect();

        let w1 = garbage::<U>(pc.dims[0].0 * 4, pc.dims[0].1, &mut rnd);
        let cm1 = RecursiveLigeroCommitment { root: w1.tree.get_root() };
        fs.absorb_root(&cm1.root);

        let queries = fs.get_distinct_queries(w0.num_rows(), vc.num_queries);
        let alpha = fs.get_challenge::<U>();
        let rows: Vec<Vec<T>> = queries.iter().map(|&q| w0.row(q)).collect();
        let sks: Vec<T> = eval_sk_at_vks(1 << vc.initial_dim);
        let (mut basis, mut sum) =
            induce_sumcheck_poly(vc.initial_dim, &sks, &rows, &rho0, &queries, alpha);
        fs.absorb_elem(sum);

        // the forger's message: anything of the right length
        let mut v: Vec<U> = (0..1 << vc.initial_dim).map(|_| U::from_bits(rnd())).collect();
        let mut transcript = vec![];
        for _ in 0..vc.ks[0] {
            let (s0, _, s2) = product_round_coeffs(&v, &basis);
            let c = (s0, s0.add(&sum), s2); // force g(0) + g(1) = sum
            fs.absorb_elem(c.0);
            fs.absorb_elem(c.1);
            fs.absorb_elem(c.2);
            let r = fs.get_challenge::<U>();
            sum = eval_round_poly(c, r);
            v = fold_lsb(&v, r);
            basis = fold_lsb(&basis, r);
            transcript.push(c);
        }
        fs.absorb_elems(&v);
        let fq = fs.get_distinct_queries(w1.num_rows(), vc.num_queries);

        let mut proof = LigeritoProof::<T, U>::new();
        proof.initial_ligero_cm = Some(cm0);
        proof.initial_ligero_proof = Some(RecursiveLigeroProof {
            opened_rows: rows,
            merkle_proof: w0.tree.prove(&queries),
        });
        proof.recursive_commitments.push(cm1);
        proof.final_ligero_proof = Some(FinalLigeroProof {
            yr: v,
            opened_rows: fq.iter().map(|&q| w1.row(q)).collect(),
            merkle_proof: w1.tree.prove(&fq),
        });
        proof.sumcheck_transcript = Some(SumcheckTranscript { transcript });
        let proof = finalize(proof).unwrap();

        assert!(!verify_with_transcript(&vc, &proof, FiatShamir::new_sha256(0)).unwrap());
    }

    #[test]
    fn test_grind_zero_matches_legacy_proof() {
        let pcfg = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let vcfg = hardcoded_config_12_verifier();
        let poly: Vec<BinaryElem32> = (0..(1 << 12)).map(|i| BinaryElem32::from(i)).collect();

        let legacy = prove(&pcfg, &poly).expect("legacy prove");
        let grinded = crate::prover::prove_grinded(&pcfg, &poly, 0).expect("grind0 prove");

        assert_eq!(grinded.grind_bits, 0);
        assert!(grinded.grind_nonces.is_empty());
        assert_eq!(
            legacy.initial_ligero_cm.root.root,
            grinded.proof.initial_ligero_cm.root.root
        );
        assert_eq!(legacy.final_ligero_proof.yr, grinded.proof.final_ligero_proof.yr);
        assert_eq!(
            legacy.sumcheck_transcript.transcript,
            grinded.proof.sumcheck_transcript.transcript
        );
        assert!(verify_grinded(&vcfg, &grinded, crate::security::AdmissionPolicy::Release100).unwrap());
    }

    #[test]
    fn test_grind_12_and_16_release128_and_tamper_rejection() {
        use crate::autosizer::{prover_config_narrow_r8, verifier_config_narrow_r8};
        use crate::security::{admit, queries_for_bits_udr, queries_for_bits_udr_grinded, AdmissionPolicy};

        let poly: Vec<BinaryElem32> = (0..(1 << 16)).map(|i| BinaryElem32::from(i * 3 + 1)).collect();

        // Baseline: ungrinded 128-bit UDR at rate 1/8
        let q0 = queries_for_bits_udr(3, 128.0).unwrap();
        let pcfg0 = prover_config_narrow_r8::<BinaryElem32, BinaryElem128>(16, q0);
        let vcfg0 = verifier_config_narrow_r8(16, q0);
        let rep0 = admit(&vcfg0, 0, AdmissionPolicy::Release128).expect("ungrinded Release128");
        let g0 = crate::prover::prove_grinded(&pcfg0, &poly, 0).expect("prove0");
        assert!(verify_grinded(&vcfg0, &g0, AdmissionPolicy::Release128).unwrap());
        let size0 = g0.size_of();

        // 12-bit grind (Grover-halved to 6 bits credit under Release128)
        let q12 = queries_for_bits_udr_grinded(3, 128.0, 6).unwrap();
        let pcfg12 = prover_config_narrow_r8::<BinaryElem32, BinaryElem128>(16, q12);
        let vcfg12 = verifier_config_narrow_r8(16, q12);
        let rep12 = admit(&vcfg12, 12, AdmissionPolicy::Release128).expect("grind12 Release128");
        let g12 = crate::prover::prove_grinded(&pcfg12, &poly, 12).expect("prove12");
        assert!(verify_grinded(&vcfg12, &g12, AdmissionPolicy::Release128).unwrap());
        let size12 = g12.size_of();

        // 16-bit grind (Grover-halved to 8 bits credit under Release128)
        let q16 = queries_for_bits_udr_grinded(3, 128.0, 8).unwrap();
        let pcfg16 = prover_config_narrow_r8::<BinaryElem32, BinaryElem128>(16, q16);
        let vcfg16 = verifier_config_narrow_r8(16, q16);
        let rep16 = admit(&vcfg16, 16, AdmissionPolicy::Release128).expect("grind16 Release128");
        let g16 = crate::prover::prove_grinded(&pcfg16, &poly, 16).expect("prove16");
        assert!(verify_grinded(&vcfg16, &g16, AdmissionPolicy::Release128).unwrap());
        let size16 = g16.size_of();

        // Unhalved 12-bit query count MUST be rejected under Release128 due to Grover halving!
        let q12_unhalved = queries_for_bits_udr_grinded(3, 128.0, 12).unwrap();
        let vcfg12_unhalved = verifier_config_narrow_r8(16, q12_unhalved);
        assert!(admit(&vcfg12_unhalved, 12, AdmissionPolicy::Release128).is_err());

        assert!(q16 < q12 && q12 < q0, "expected q16={q16} < q12={q12} < q0={q0}");
        assert!(size16 < size12 && size12 < size0);

        std::println!(
            "Rate 1/8 (log 16) Release128:\n  grind=0  Q={q0}  query={:.2}b total={:.2}b avg={:.3}b  size={size0} B\n  grind=12 Q={q12} query={:.2}b total={:.2}b avg={:.3}b  size={size12} B ({:.1}% saved)\n  grind=16 Q={q16} query={:.2}b total={:.2}b avg={:.3}b  size={size16} B ({:.1}% saved)",
            rep0.levels[0].query_bits,
            rep0.total_bits(),
            rep0.average_case_bits(),
            rep12.levels[0].query_bits,
            rep12.total_bits(),
            rep12.average_case_bits(),
            100.0 * (1.0 - size12 as f64 / size0 as f64),
            rep16.levels[0].query_bits,
            rep16.total_bits(),
            rep16.average_case_bits(),
            100.0 * (1.0 - size16 as f64 / size0 as f64),
        );

        // Tampered nonce MUST fail verification!
        let mut tampered = g12.clone();
        tampered.grind_nonces[0] ^= 1;
        assert!(!verify_grinded(&vcfg12, &tampered, AdmissionPolicy::Release128).unwrap());

        // Missing nonce MUST fail verification!
        let mut truncated = g12.clone();
        truncated.grind_nonces.pop();
        assert!(!verify_grinded(&vcfg12, &truncated, AdmissionPolicy::Release128).unwrap());

        // Ungrinded reduced-query config MUST be rejected by Release128!
        assert!(admit(&vcfg16, 0, AdmissionPolicy::Release128).is_err());
    }

    #[test]
    fn test_narrow_r16_and_terminal_r32_release128_sizes() {
        use crate::autosizer::{
            prover_config_narrow_r16, prover_config_narrow_r8, prover_config_terminal_r32,
            verifier_config_narrow_r16, verifier_config_narrow_r8, verifier_config_terminal_r32,
        };
        use crate::security::{admit, queries_for_bits_udr_grinded, AdmissionPolicy};

        let poly: Vec<BinaryElem32> = (0..(1 << 16)).map(|i| BinaryElem32::from(i * 7 + 11)).collect();

        let q8_12 = queries_for_bits_udr_grinded(3, 128.0, 6).unwrap();
        let g8_12 = crate::prover::prove_grinded(
            &prover_config_narrow_r8::<BinaryElem32, BinaryElem128>(16, q8_12),
            &poly,
            12,
        )
        .expect("prove r8 g12");
        let v8_12 = verifier_config_narrow_r8(16, q8_12);
        assert!(verify_grinded(&v8_12, &g8_12, AdmissionPolicy::Release128).unwrap());

        let q16_12 = queries_for_bits_udr_grinded(4, 128.0, 6).unwrap();
        let g16_12 = crate::prover::prove_grinded(
            &prover_config_narrow_r16::<BinaryElem32, BinaryElem128>(16, q16_12),
            &poly,
            12,
        )
        .expect("prove r16 g12");
        let v16_12 = verifier_config_narrow_r16(16, q16_12);
        assert!(verify_grinded(&v16_12, &g16_12, AdmissionPolicy::Release128).unwrap());

        let q16_16 = queries_for_bits_udr_grinded(4, 128.0, 8).unwrap();
        let g16_16 = crate::prover::prove_grinded(
            &prover_config_narrow_r16::<BinaryElem32, BinaryElem128>(16, q16_16),
            &poly,
            16,
        )
        .expect("prove r16 g16");
        let v16_16 = verifier_config_narrow_r16(16, q16_16);
        assert!(verify_grinded(&v16_16, &g16_16, AdmissionPolicy::Release128).unwrap());

        let q32_16 = queries_for_bits_udr_grinded(5, 128.0, 8).unwrap();
        let g32_16 = crate::prover::prove_grinded(
            &prover_config_terminal_r32::<BinaryElem32, BinaryElem128>(16, q32_16),
            &poly,
            16,
        )
        .expect("prove r32 g16");
        let v32_16 = verifier_config_terminal_r32(16, q32_16);
        assert!(verify_grinded(&v32_16, &g32_16, AdmissionPolicy::Release128).unwrap());

        // Cross-rate verifier mismatch must reject.
        assert!(!verify_grinded(&v8_12, &g16_12, AdmissionPolicy::Release128).unwrap());
        // Reduced query config without grinding must fail admission.
        assert!(admit(&v32_16, 0, AdmissionPolicy::Release128).is_err());

        std::println!(
            "log 16 Release128:\n  narrow_r8    grind=12 Q={q8_12}  size={} B\n  narrow_r16   grind=12 Q={q16_12} size={} B\n  narrow_r16   grind=16 Q={q16_16} size={} B\n  terminal_r32 grind=16 Q={q32_16} size={} B",
            g8_12.size_of(),
            g16_12.size_of(),
            g16_16.size_of(),
            g32_16.size_of(),
        );
    }

    #[cfg(feature = "postcard-serde")]
    #[test]
    fn test_verify_bytes_admitted_bounds_and_policy() {
        use crate::security::AdmissionPolicy;
        let pcfg = hardcoded_config_12(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let vcfg = hardcoded_config_12_verifier();
        let poly = vec![BinaryElem32::from(7u32); 1 << 12];
        let proof = prove(&pcfg, &poly).expect("prove");
        let bytes = proof_to_bytes(&proof).expect("encode");

        // Valid under Release100
        assert!(
            verify_bytes_admitted::<BinaryElem32, BinaryElem128>(
                &vcfg,
                &bytes,
                b"",
                AdmissionPolicy::Release100
            )
            .unwrap()
        );
        // 100-bit config MUST be rejected under Release128!
        assert!(
            verify_bytes_admitted::<BinaryElem32, BinaryElem128>(
                &vcfg,
                &bytes,
                b"",
                AdmissionPolicy::Release128
            )
            .is_err()
        );
        // Oversized payload MUST be rejected before decoding!
        let cap = max_proof_bytes_for_config::<BinaryElem32, BinaryElem128>(&vcfg);
        assert!(bytes.len() <= cap);
        let huge = vec![0u8; cap + 1];
        assert!(
            verify_bytes_admitted::<BinaryElem32, BinaryElem128>(
                &vcfg,
                &huge,
                b"",
                AdmissionPolicy::Release100
            )
            .is_err()
        );
    }
}
