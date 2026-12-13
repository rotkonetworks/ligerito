//! Bare-metal BLAKE3 Fiat-Shamir Challenger with 8-way NEON PoW grinding.
//!
//! Zero external dependencies, `#![no_std]` compatible, zero heap allocations.

use super::blake3::{
    BLAKE3_IV, Blake3Xof, FLAG_CHUNK_END, FLAG_CHUNK_START, FLAG_DERIVE_KEY_MATERIAL, compress,
    pow_hash_u64_be, words_from_le_bytes_64,
};
use super::field::F128;

/// Stateful BLAKE3-sponge Fiat-Shamir transcript challenger.
#[derive(Clone, Debug)]
pub struct FsChallenger {
    cv: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    block_counter: u64,
    squeeze_counter: u64,
}

impl FsChallenger {
    /// Initialize a new challenger with an explicit domain-separation label.
    pub fn new(domain_label: &[u8]) -> Self {
        let mut ch = Self {
            cv: BLAKE3_IV,
            buf: [0u8; 64],
            buf_len: 0,
            block_counter: 0,
            squeeze_counter: 0,
        };
        ch.observe_u64(domain_label.len() as u64);
        ch.observe_bytes(domain_label);
        ch
    }

    /// Compress the current buffer into `self.cv` (used on flush or full block).
    #[inline]
    fn compress_block(&mut self, len: usize, extra_flags: u32) {
        for b in &mut self.buf[len..] {
            *b = 0;
        }
        let words = words_from_le_bytes_64(&self.buf);
        let flags = if self.block_counter == 0 {
            FLAG_CHUNK_START | extra_flags
        } else {
            extra_flags
        };
        let st = compress(&self.cv, &words, self.block_counter, len as u32, flags);
        self.cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
        self.block_counter += 1;
        self.buf_len = 0;
    }

    /// Absorb arbitrary bytes into the Fiat-Shamir transcript.
    #[inline]
    pub fn observe_bytes(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            let space = 64 - self.buf_len;
            let take = space.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                self.compress_block(64, 0);
            }
        }
    }

    #[inline]
    pub fn observe_u8(&mut self, v: u8) {
        self.observe_bytes(&[v]);
    }

    #[inline]
    pub fn observe_u64(&mut self, v: u64) {
        self.observe_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn observe_f128(&mut self, v: F128) {
        self.observe_bytes(&v.to_le_bytes());
    }

    #[inline]
    pub fn observe_f128_slice(&mut self, values: &[F128]) {
        for &v in values {
            self.observe_f128(v);
        }
    }

    /// Snapshot the current transcript state into a finalized 32-byte chaining value
    /// (without discarding future absorption capability, and advancing `squeeze_counter`
    /// so consecutive squeezes without intermediate absorbs are domain-separated).
    fn ratchet_cv(&mut self) -> [u32; 8] {
        // Flush any buffered bytes and fold in a domain-separated ratchet block.
        let mut block = [0u32; 16];
        let mut tmp_buf = [0u8; 64];
        tmp_buf[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        let words = words_from_le_bytes_64(&tmp_buf);
        let st = compress(
            &self.cv,
            &words,
            self.block_counter,
            self.buf_len as u32,
            FLAG_CHUNK_END,
        );
        self.cv = [st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]];
        self.buf_len = 0;
        self.block_counter += 1;

        block[0] = self.squeeze_counter as u32;
        block[1] = (self.squeeze_counter >> 32) as u32;
        self.squeeze_counter += 1;
        let out = compress(
            &self.cv,
            &block,
            0,
            8,
            FLAG_CHUNK_START | FLAG_CHUNK_END | FLAG_DERIVE_KEY_MATERIAL,
        );
        [
            out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
        ]
    }

    /// Squeeze a fresh BLAKE3 XOF bound to all messages observed so far.
    #[inline]
    pub fn squeeze_xof(&mut self) -> Blake3Xof {
        let cv = self.ratchet_cv();
        Blake3Xof::from_cv(cv)
    }

    /// Sample one uniform `F128` challenge.
    #[inline]
    pub fn sample_f128(&mut self) -> F128 {
        self.squeeze_xof().next_f128()
    }

    /// Sample `n` uniform `F128` challenges into `out`.
    #[inline]
    pub fn sample_f128_into(&mut self, out: &mut [F128]) {
        let mut xof = self.squeeze_xof();
        for slot in out.iter_mut() {
            *slot = xof.next_f128();
        }
    }

    /// Sample `out.len()` i.i.d. uniform query indices in `[0, 2^log_domain)`.
    /// Zero rejection bias because `2^log_domain` divides `2^16` (all profiles have `log_domain <= 16`).
    #[inline]
    pub fn sample_queries(&mut self, log_domain: usize, out: &mut [usize]) {
        debug_assert!(log_domain > 0 && log_domain <= 16);
        let mask = (1u16 << log_domain) - 1;
        let mut xof = self.squeeze_xof();
        for slot in out.iter_mut() {
            *slot = (xof.next_u16() & mask) as usize;
        }
    }

    /// Sample `out.len()` uniform out-of-domain points in `GF(2^128) \ D`,
    /// where `D = { F128::new(x, 0) : x < 2^log_domain }`.
    pub fn sample_ood_points(&mut self, log_domain: usize, out: &mut [F128]) {
        let domain_bound = 1u64 << log_domain;
        let mut xof = self.squeeze_xof();
        for slot in out.iter_mut() {
            loop {
                let candidate = xof.next_f128();
                if candidate.hi != 0 || candidate.lo >= domain_bound {
                    *slot = candidate;
                    break;
                }
            }
        }
    }

    /// Prover-side PoW grinding: finds a `u64` nonce whose BLAKE3 PoW hash has at least `bits`
    /// leading zero bits, then absorbs the nonce into the transcript.
    pub fn grind_pow(&mut self, bits: u32) -> u64 {
        if bits == 0 {
            self.observe_u64(0);
            return 0;
        }
        debug_assert!(bits <= 32);
        let target = 1u64 << (64 - bits);
        let state_cv = self.ratchet_cv();

        // Smallest passing nonce, same as the 8-way loop below; the shared kernel searches
        // 16 nonces per AVX-512 batch (8 on AVX2 / NEON).
        #[cfg(feature = "hardware-accel")]
        let nonce = crate::blake3::grind_pow_search(&state_cv, bits, target);
        #[cfg(not(feature = "hardware-accel"))]
        let nonce = {
            let mut base = 0u64;
            loop {
                if let Some(found) = super::blake3::pow_check8(&state_cv, base, target) {
                    break found;
                }
                base = base.wrapping_add(8);
            }
        };
        self.observe_u64(nonce);
        nonce
    }

    /// Verifier-side mirror of `grind_pow`: checks that `nonce` satisfies `bits` leading zeros
    /// against the current transcript state, and absorbs `nonce`.
    pub fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        if bits == 0 {
            self.observe_u64(nonce);
            return nonce == 0;
        }
        debug_assert!(bits <= 32);
        let target = 1u64 << (64 - bits);
        let state_cv = self.ratchet_cv();
        let ok = pow_hash_u64_be(&state_cv, nonce) < target;
        self.observe_u64(nonce);
        ok
    }
}

// ===========================================================================
// Transcript abstraction (added in this repository)
// ===========================================================================

/// Everything the v2 prover and verifier ask of a transcript.
///
/// [`FsChallenger`] is the Fiat-Shamir instantiation used by `sign` / `verify`. The simulator
/// works in the interactive (public-coin) model instead, where the verifier's challenges are
/// fixed in advance: [`ProgrammedTranscript`] plays them back and ignores what is observed.
pub trait Transcript {
    fn observe_bytes(&mut self, data: &[u8]);
    fn observe_u8(&mut self, v: u8) {
        self.observe_bytes(&[v]);
    }
    fn observe_u64(&mut self, v: u64) {
        self.observe_bytes(&v.to_le_bytes());
    }
    fn observe_f128(&mut self, v: F128) {
        self.observe_bytes(&v.to_le_bytes());
    }
    fn observe_f128_slice(&mut self, values: &[F128]) {
        for &v in values {
            self.observe_f128(v);
        }
    }
    fn sample_f128(&mut self) -> F128;
    fn sample_f128_into(&mut self, out: &mut [F128]);
    /// The `ZkHadamard` evaluation functional `ℓ_× = (l0, l1, k, l)` satisfying VEIL Lemma 3.9's
    /// bijection preconditions `k != 0`, `l != 0`, `k + l != 0` (i.e. `k != l` in characteristic 2).
    fn sample_ell_times(&mut self) -> [F128; 4];
    fn sample_queries(&mut self, log_domain: usize, out: &mut [usize]);
    fn grind_pow(&mut self, bits: u32) -> u64;
    fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool;
}

impl Transcript for FsChallenger {
    fn observe_bytes(&mut self, data: &[u8]) {
        FsChallenger::observe_bytes(self, data);
    }
    fn sample_f128(&mut self) -> F128 {
        FsChallenger::sample_f128(self)
    }
    fn sample_f128_into(&mut self, out: &mut [F128]) {
        FsChallenger::sample_f128_into(self, out);
    }
    fn sample_ell_times(&mut self) -> [F128; 4] {
        // Upstream's sampling: one XOF squeeze, rejection for `k != 0` and `l ∉ {0, k}`.
        let mut xof = self.squeeze_xof();
        let l0 = xof.next_f128();
        let l1 = xof.next_f128();
        let k_l = loop {
            let cand = xof.next_f128();
            if !cand.is_zero() {
                break cand;
            }
        };
        let l_l = loop {
            let cand = xof.next_f128();
            if !cand.is_zero() && cand != k_l {
                break cand;
            }
        };
        [l0, l1, k_l, l_l]
    }
    fn sample_queries(&mut self, log_domain: usize, out: &mut [usize]) {
        FsChallenger::sample_queries(self, log_domain, out);
    }
    fn grind_pow(&mut self, bits: u32) -> u64 {
        FsChallenger::grind_pow(self, bits)
    }
    fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        FsChallenger::verify_pow(self, nonce, bits)
    }
}

/// Challenges for one interactive execution, in the order the protocol draws them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Challenges {
    pub field: alloc::vec::Vec<F128>,
    pub queries: alloc::vec::Vec<usize>,
}

/// Plays back a fixed [`Challenges`] list. Observations are ignored and proof-of-work is
/// skipped (nonce 0, always accepted): neither exists in the interactive model.
///
/// Running out of challenges is a protocol-shape bug and panics.
#[derive(Clone, Debug)]
pub struct ProgrammedTranscript {
    challenges: Challenges,
    field_pos: usize,
    query_pos: usize,
}

impl ProgrammedTranscript {
    pub fn new(challenges: Challenges) -> Self {
        Self { challenges, field_pos: 0, query_pos: 0 }
    }

    /// Fresh uniform challenges from `seed` (enough for either profile).
    ///
    /// `ℓ_×`'s last two entries are nonzero and distinct with overwhelming probability; the
    /// constructor resamples the (astronomically unlikely) bad cases so playback never fails.
    pub fn random(log_domain: usize, num_queries: usize, seed: &[u8; 32]) -> Self {
        let mut xof = Blake3Xof::from_seed(seed, 0x5349_4D43_4841_4C32);
        let field = (0..FIELD_CHALLENGES).map(|_| xof.next_f128()).collect();
        let mask = (1usize << log_domain) - 1;
        let queries = (0..num_queries).map(|_| xof.next_u16() as usize & mask).collect();
        let mut t = Self::new(Challenges { field, queries });
        let (k, l) = (ELL_TIMES_POS + 2, ELL_TIMES_POS + 3);
        while t.challenges.field[k].is_zero() {
            t.challenges.field[k] = xof.next_f128();
        }
        while t.challenges.field[l].is_zero() || t.challenges.field[l] == t.challenges.field[k] {
            t.challenges.field[l] = xof.next_f128();
        }
        t
    }

    /// Restart playback from the first challenge (e.g. to hand the same list to the verifier).
    pub fn rewind(&mut self) {
        self.field_pos = 0;
        self.query_pos = 0;
    }

    pub fn challenges(&self) -> &Challenges {
        &self.challenges
    }

    fn next(&mut self) -> F128 {
        let v = self.challenges.field[self.field_pos];
        self.field_pos += 1;
        v
    }
}

/// Field challenges drawn by one v2 execution: `τ` (14), `γ`, zerocheck rounds (14), `β`, `η`,
/// lincheck rounds (14), `ρ_wit` (16), `ℓ_×` (4), `ρ_2`, `u_had` (4), `ρ_dot`, `σ_1`, `ρ_had` (3).
pub const FIELD_CHALLENGES: usize = 14 + 1 + 14 + 2 + 14 + 16 + 4 + 1 + 4 + 1 + 1 + 3;
/// Position of `ℓ_×` in the field challenge list.
pub const ELL_TIMES_POS: usize = 14 + 1 + 14 + 2 + 14 + 16;

impl Transcript for ProgrammedTranscript {
    fn observe_bytes(&mut self, _data: &[u8]) {}
    fn sample_f128(&mut self) -> F128 {
        self.next()
    }
    fn sample_f128_into(&mut self, out: &mut [F128]) {
        for slot in out.iter_mut() {
            *slot = self.next();
        }
    }
    fn sample_ell_times(&mut self) -> [F128; 4] {
        [self.next(), self.next(), self.next(), self.next()]
    }
    fn sample_queries(&mut self, _log_domain: usize, out: &mut [usize]) {
        for slot in out.iter_mut() {
            *slot = self.challenges.queries[self.query_pos];
            self.query_pos += 1;
        }
    }
    fn grind_pow(&mut self, _bits: u32) -> u64 {
        0
    }
    fn verify_pow(&mut self, _nonce: u64, _bits: u32) -> bool {
        true
    }
}

/// Wraps [`FsChallenger`] and records every challenge it hands out, so a Fiat-Shamir run can be
/// replayed through [`ProgrammedTranscript`].
#[derive(Clone, Debug)]
pub struct RecordingTranscript {
    pub inner: FsChallenger,
    pub recorded: Challenges,
}

impl RecordingTranscript {
    pub fn new(inner: FsChallenger) -> Self {
        Self { inner, recorded: Challenges::default() }
    }
}

impl Transcript for RecordingTranscript {
    fn observe_bytes(&mut self, data: &[u8]) {
        self.inner.observe_bytes(data);
    }
    fn sample_f128(&mut self) -> F128 {
        let v = self.inner.sample_f128();
        self.recorded.field.push(v);
        v
    }
    fn sample_f128_into(&mut self, out: &mut [F128]) {
        self.inner.sample_f128_into(out);
        self.recorded.field.extend_from_slice(out);
    }
    fn sample_ell_times(&mut self) -> [F128; 4] {
        let v = Transcript::sample_ell_times(&mut self.inner);
        self.recorded.field.extend_from_slice(&v);
        v
    }
    fn sample_queries(&mut self, log_domain: usize, out: &mut [usize]) {
        self.inner.sample_queries(log_domain, out);
        self.recorded.queries.extend_from_slice(out);
    }
    fn grind_pow(&mut self, bits: u32) -> u64 {
        self.inner.grind_pow(bits)
    }
    fn verify_pow(&mut self, nonce: u64, bits: u32) -> bool {
        self.inner.verify_pow(nonce, bits)
    }
}
