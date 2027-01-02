// reed-solomon/src/encode.rs
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::{fft, short_from_long_twiddles, ReedSolomon};
use ligerito_binary_fields::BinaryFieldElement;

/// Fill `short_twiddles` from `long_twiddles`, reusing its allocation.
/// Bit-exact with `crate::short_from_long_twiddles`.
#[inline]
fn fill_short_from_long_twiddles<F: BinaryFieldElement>(
    long_twiddles: &[F],
    log_n: usize,
    log_k: usize,
    short_twiddles: &mut Vec<F>,
) {
    let k = 1usize << log_k;
    short_twiddles.clear();
    if k <= 1 {
        return;
    }
    short_twiddles.resize(k - 1, F::zero());

    let mut jump = 1usize << (log_n - log_k);
    if jump > 0 && jump <= long_twiddles.len() {
        short_twiddles[0] = long_twiddles[jump - 1];
    }

    let mut idx = 1usize;
    for i in 1..log_k {
        jump <<= 1;
        let take = 1usize << i;
        let src_start = jump - 1;
        if src_start < long_twiddles.len() && idx < short_twiddles.len() {
            let count = take
                .min(long_twiddles.len() - src_start)
                .min(short_twiddles.len() - idx);
            short_twiddles[idx..idx + count]
                .copy_from_slice(&long_twiddles[src_start..src_start + count]);
        }
        idx += take;
    }
}

#[cfg(feature = "std")]
thread_local! {
    static SHORT_TWIDDLES_GF16: core::cell::RefCell<Vec<ligerito_binary_fields::BinaryElem16>> =
        core::cell::RefCell::new(Vec::new());
    static SHORT_TWIDDLES_GF32: core::cell::RefCell<Vec<ligerito_binary_fields::BinaryElem32>> =
        core::cell::RefCell::new(Vec::new());
    static SHORT_TWIDDLES_GF128: core::cell::RefCell<Vec<ligerito_binary_fields::BinaryElem128>> =
        core::cell::RefCell::new(Vec::new());
}

/// Encode a message using Reed-Solomon
pub fn encode<F: BinaryFieldElement + 'static>(rs: &ReedSolomon<F>, message: &[F]) -> Vec<F> {
    let mut encoded = Vec::with_capacity(rs.block_length());
    encoded.extend_from_slice(message);
    encoded.resize(rs.block_length(), F::zero());

    encode_in_place(rs, &mut encoded);
    encoded
}

/// Encode in-place (systematic encoding)
pub fn encode_in_place<F: BinaryFieldElement + 'static>(rs: &ReedSolomon<F>, data: &mut [F]) {
    encode_in_place_with_parallel(rs, data, true)
}

/// Encode in-place with configurable parallelization
pub fn encode_in_place_with_parallel<F: BinaryFieldElement + 'static>(
    rs: &ReedSolomon<F>,
    data: &mut [F],
    parallel: bool,
) {
    use core::any::TypeId;
    use ligerito_binary_fields::BinaryElem32;

    // Fast path for BinaryElem32 using SIMD
    if TypeId::of::<F>() == TypeId::of::<BinaryElem32>() {
        let data_gf32 = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut BinaryElem32, data.len())
        };
        let twiddles_gf32 = unsafe {
            core::slice::from_raw_parts(
                rs.twiddles.as_ptr() as *const BinaryElem32,
                rs.twiddles.len(),
            )
        };

        let message_len = rs.message_length();
        #[cfg(feature = "std")]
        SHORT_TWIDDLES_GF32.with(|buf| {
            let mut short_twiddles = buf.borrow_mut();
            fill_short_from_long_twiddles(
                twiddles_gf32,
                rs.log_block_length,
                rs.log_message_length,
                &mut short_twiddles,
            );
            crate::fft_gf32::ifft_gf32(&mut data_gf32[..message_len], &short_twiddles);
        });
        #[cfg(not(feature = "std"))]
        {
            let short_twiddles = short_from_long_twiddles(
                twiddles_gf32,
                rs.log_block_length,
                rs.log_message_length,
            );
            crate::fft_gf32::ifft_gf32(&mut data_gf32[..message_len], &short_twiddles);
        }
        crate::fft_gf32::fft_gf32(data_gf32, twiddles_gf32, parallel);
        return;
    }

    // Generic fallback (reuse thread-local scratch buffers for GF16/GF128 under std)
    let message_len = rs.message_length();
    #[cfg(feature = "std")]
    {
        use ligerito_binary_fields::{BinaryElem128, BinaryElem16};

        if TypeId::of::<F>() == TypeId::of::<BinaryElem16>() {
            let data_gf16 = unsafe {
                core::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut BinaryElem16, data.len())
            };
            let twiddles_gf16 = unsafe {
                core::slice::from_raw_parts(
                    rs.twiddles.as_ptr() as *const BinaryElem16,
                    rs.twiddles.len(),
                )
            };
            SHORT_TWIDDLES_GF16.with(|buf| {
                let mut short_twiddles = buf.borrow_mut();
                fill_short_from_long_twiddles(
                    twiddles_gf16,
                    rs.log_block_length,
                    rs.log_message_length,
                    &mut short_twiddles,
                );
                fft::ifft(&mut data_gf16[..message_len], &short_twiddles);
            });
            fft::fft(data_gf16, twiddles_gf16, parallel);
            return;
        }
        if TypeId::of::<F>() == TypeId::of::<BinaryElem128>() {
            let data_gf128 = unsafe {
                core::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut BinaryElem128, data.len())
            };
            let twiddles_gf128 = unsafe {
                core::slice::from_raw_parts(
                    rs.twiddles.as_ptr() as *const BinaryElem128,
                    rs.twiddles.len(),
                )
            };
            SHORT_TWIDDLES_GF128.with(|buf| {
                let mut short_twiddles = buf.borrow_mut();
                fill_short_from_long_twiddles(
                    twiddles_gf128,
                    rs.log_block_length,
                    rs.log_message_length,
                    &mut short_twiddles,
                );
                fft::ifft(&mut data_gf128[..message_len], &short_twiddles);
            });
            fft::fft(data_gf128, twiddles_gf128, parallel);
            return;
        }
    }

    let short_twiddles =
        short_from_long_twiddles(&rs.twiddles, rs.log_block_length, rs.log_message_length);
    fft::ifft(&mut data[..message_len], &short_twiddles);
    fft::fft(data, &rs.twiddles, parallel);
}

/// Non-systematic encoding for Ligero
///
/// `data[..message_length]` holds coefficients in the (unnormalised) novel
/// polynomial basis `X_i(x) = Π_{j : bit j of i} s_j(x)`; on return `data[q]`
/// is the evaluation at the domain point `from_bits(q)`.
pub fn encode_non_systematic<F: BinaryFieldElement + 'static>(rs: &ReedSolomon<F>, data: &mut [F]) {
    encode_non_systematic_with_parallel(rs, data, true)
}

/// Non-systematic encoding with configurable parallelization
pub fn encode_non_systematic_with_parallel<F: BinaryFieldElement + 'static>(
    rs: &ReedSolomon<F>,
    data: &mut [F],
    parallel: bool,
) {
    use core::any::TypeId;
    use ligerito_binary_fields::BinaryElem32;

    assert_eq!(data.len(), rs.block_length());

    // Scale by pi polynomials before FFT
    let message_len = rs.message_length();
    for (d, p) in data[..message_len]
        .iter_mut()
        .zip(&rs.pis[..message_len])
    {
        *d = d.mul(p);
    }

    // Fast path for BinaryElem32 using SIMD
    if TypeId::of::<F>() == TypeId::of::<BinaryElem32>() {
        let data_gf32 = unsafe {
            core::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut BinaryElem32, data.len())
        };
        let twiddles_gf32 = unsafe {
            core::slice::from_raw_parts(
                rs.twiddles.as_ptr() as *const BinaryElem32,
                rs.twiddles.len(),
            )
        };
        crate::fft_gf32::fft_gf32(data_gf32, twiddles_gf32, parallel);
        return;
    }

    // Generic fallback
    fft::fft(data, &rs.twiddles, parallel);
}
