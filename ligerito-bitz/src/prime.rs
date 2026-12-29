//! Prime-field arithmetic (`q < 2^63`) and deterministic Fiat-Shamir prime sampling
//! for BitZ fingerprinting (`S = Z` or cyclotomic ring -> `F_q`).

use sha2::{Digest, Sha256};

#[inline]
pub fn mod_add(a: u64, b: u64, q: u64) -> u64 {
    debug_assert!(q >= 2);
    let s = ((a % q) as u128) + ((b % q) as u128);
    (if s >= q as u128 { s - q as u128 } else { s }) as u64
}

#[inline]
pub fn mod_sub(a: u64, b: u64, q: u64) -> u64 {
    debug_assert!(q >= 2);
    let a = a % q;
    let b = b % q;
    if a >= b {
        a - b
    } else {
        q - (b - a)
    }
}

#[inline]
pub fn mod_mul(a: u64, b: u64, q: u64) -> u64 {
    (((a as u128) * (b as u128)) % (q as u128)) as u64
}

pub fn mod_pow(mut base: u64, mut exp: u64, q: u64) -> u64 {
    let mut acc = 1u64 % q;
    base %= q;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mod_mul(acc, base, q);
        }
        base = mod_mul(base, base, q);
        exp >>= 1;
    }
    acc
}

pub fn mod_inv(a: u64, q: u64) -> Option<u64> {
    if a % q == 0 || q < 2 {
        return None;
    }
    Some(mod_pow(a, q - 2, q))
}

/// Signed integer reduced canonically into `[0, q)`.
#[inline]
pub fn i128_to_mod(x: i128, q: u64) -> u64 {
    let q128 = q as i128;
    let r = x % q128;
    (if r < 0 { r + q128 } else { r }) as u64
}

/// Deterministic Miller-Rabin primality test exact for all `u64` values.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d & 1 == 0 {
        d >>= 1;
        s += 1;
    }
    'outer: for &a in &SMALL {
        if a >= n {
            continue;
        }
        let mut x = mod_pow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mod_mul(x, x, n);
            if x == n - 1 {
                continue 'outer;
            }
        }
        return false;
    }
    true
}

/// Deterministically sample a prime `q` from `seed` with `q <= max_q`, preferring `[2^61, min(2^62, max_q)]`.
/// Guarantees `q * l1 < 2^128 - 1` whenever `max_q < (u128::MAX / l1)` (for `l1 <= 2^65`).
pub fn sample_prime_below(seed: &[u8; 32], max_q: u64) -> u64 {
    let upper = max_q.min(1u64 << 62);
    let lower = if upper >= (1u64 << 62) {
        1u64 << 61
    } else if upper > (1u64 << 59) {
        1u64 << 58
    } else {
        (upper / 2).max(101)
    };
    let span = upper.saturating_sub(lower).max(1);
    for ctr in 0u64..100_000 {
        let mut h = Sha256::new();
        h.update(b"ligerito-bitz-prime-v1");
        h.update(seed);
        h.update(ctr.to_le_bytes());
        let d = h.finalize();
        let raw = u64::from_le_bytes(d[0..8].try_into().unwrap());
        let mut cand = lower + (raw % span);
        cand |= 1;
        if cand <= upper && is_prime_u64(cand) {
            return cand;
        }
    }
    panic!("failed to sample prime in [{lower}, {upper}]");
}
