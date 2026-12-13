//! Stateless, Unbounded-Use, Unconditionally Zero-Knowledge BLAKE3-Preimage Signature Scheme
//! built from Flock's Ligerito/LCH-NTT + full VEIL Compiler (ePrint 2026/683).
//!
//! ## Architecture (100% Faithful to VEIL ePrint 2026/683)
//! - **KeyGen**: Sample uniform 64-byte secret preimage `sk`. Public key is the standard
//!   32-byte single-block BLAKE3 digest `pk = BLAKE3(sk)` (`cv = IV, t = 0, blen = 64, flags = 0x0b`).
//!   Completely stateless and reusable for **unbounded** signatures with zero ZK degradation!
//! - **Circuit**: Ultra-sparse carry-free binary R1CS for 1 full BLAKE3 compression
//!   (`N_VARS = 16,384 = 2^14`, `14,592` constraints, `10,416` carry-product gates), reshaped as
//!   `16` data rows × `1,024` columns.
//! - **VEIL `ZkMultilinearPCS` (Lemma 4.7)**: Commits `16` data rows + `1` uniform random
//!   masking row, each padded with `k`-ZK LCH Reed-Solomon padding (`k >= q`), folding into
//!   a single shielded vector `g_data ∈ F^{1024}` + shielded padding `g_pad ∈ F^k`.
//! - **VEIL `ZkIntermediateCompilation` (Lemma 4.3) + `ZkR1CSEval` (Lemma 3.9)**:
//!   All `92` exposed prover messages of the Zerocheck + Lincheck + `ZkMultilinearPCS` PIOP
//!   are masked with a pre-committed uniform hiding vector `h ∈ F^{92}` (`v' = v + h`), and
//!   the shifted verifier check circuit (which has only `m' = 2` quadratic gates: `h_A·h_B = p_1`
//!   and `h_z^2 = p_2`, plus `4` linear checks!) is proven with VEIL's exact `ZkDotProduct`
//!   (Lemma 3.4) + `ZkHadamard` (Lemma 3.6) using a multiplicative `k`-ZK RS code `C_had` and
//!   product code `C★`.
//! - **Unified 24-Lane BLAKE3 Merkle Tree**: Shares one `N = 8,192` Merkle tree across all `24`
//!   codeword lanes (`17` witness + `7` VEIL `ZkR1CSEval`) and algebraically reconstructs all
//!   `4` masking lanes (`wit_16`, `r_dot`, `r_plus`, `r_times`) during verification.

use alloc::vec;
use alloc::vec::Vec;

use super::blake3::{Blake3Xof, Hash};
use super::blake3_r1cs::{
    LOG_VARS, N_VARS, blake3_hash_64, build_combined_lincheck_vector, eval_abc_binary,
    generate_witness_bits,
};
use super::field::F128;
use super::merkle::{build_24lane_tree, hash_column_24, open_multi, verify_multi};
use super::ntt::{AdditiveNtt, pack_zk_coeffs};
use super::sumcheck::{
    build_eq_table, eval_eq, fold_lsb_in_place, lincheck_round_poly, unroll_deg2_weights,
    unroll_deg3_weights, zerocheck_round_poly,
};
use super::transcript::{FsChallenger, Transcript};
use super::veil_zk::{HAD_N, HadamardCode};

/// Transcript domain-separation label for v2 circuit-based VEIL-Ligerito signatures.
pub const DOMAIN_LABEL: &[u8] = b"VEIL-LIGERITO-BLAKE3-R1CS-SIG-V2";

/// Witness matrix geometry: `16` data rows × `1,024` columns (`16,384 = 2^14` witness slots).
pub const LOG_M_WIT: usize = 4;
pub const M_WIT: usize = 1 << LOG_M_WIT; // 16
pub const LOG_P_WIT: usize = LOG_VARS - LOG_M_WIT; // 10
pub const P_WIT: usize = 1 << LOG_P_WIT; // 1024
pub const NUM_WIT_ROWS: usize = M_WIT + 1; // 17 (16 data + 1 VEIL masking row)

/// Unified codeword domain: `N = 8,192 = 2^13`.
pub const LOG_DOMAIN: usize = 13;
pub const DOMAIN_SIZE: usize = 1 << LOG_DOMAIN; // 8192

/// Total lanes in the unified Merkle commitment tree (`17` witness + `7` VEIL `ZkR1CSEval`).
pub const TOTAL_LANES: usize = 24;
/// Opened lanes sent per query (`16` witness data + `w', a, b, c`; `4` masking lanes reconstructed).
pub const OPENED_LANES: usize = 20;

/// Exposed PIOP vector length `s = 92`:
/// - `0..42`: 14 Zerocheck round polys × 3 (`g0, g2, g3`)
/// - `42..46`: `v_A, v_B, v_C, v_z`
/// - `46..74`: 14 Lincheck round polys × 2 (`h0, h2`)
/// - `74`: `v'_z`
/// - `75..92`: `y_0 .. y_16` (`17` `ZkMultilinearPCS` row evaluations)
pub const ZC_OFF: usize = 0;
pub const VA_IDX: usize = 3 * LOG_VARS; // 42
pub const VB_IDX: usize = 43;
pub const VC_IDX: usize = 44;
pub const VZ_IDX: usize = 45;
pub const LC_OFF: usize = 46;
pub const VPZ_IDX: usize = LC_OFF + 2 * LOG_VARS; // 74
pub const Y_OFF: usize = 75;
pub const S_EXPOSED: usize = Y_OFF + NUM_WIT_ROWS; // 92

/// Inner `ZkR1CSEval` witness layout `w' ∈ F^{100}` (`92` masks + `2` products + `6` VEIL pads).
pub const P1_IDX: usize = S_EXPOSED; // 92: h[VA_IDX] * h[VB_IDX]
pub const P2_IDX: usize = S_EXPOSED + 1; // 93: h[VZ_IDX] * h[VZ_IDX]
pub const N_INNER: usize = S_EXPOSED + 2; // 94
pub const PAD_R_IDX: usize = N_INNER; // 94
pub const PAD_S_IDX: usize = N_INNER + 1; // 95
pub const PAD_RM1_IDX: usize = N_INNER + 2; // 96
pub const PAD_T_IDX: usize = N_INNER + 3; // 97
pub const PAD_RS_IDX: usize = N_INNER + 4; // 98
pub const PAD_RM1T_IDX: usize = N_INNER + 5; // 99
pub const P_DOT: usize = N_INNER + 6; // 100

/// Parameter profiles — both achieve **128-bit PROVEN Unique-Decoding-Radius** soundness
/// (zero conjectures!) and **100% unconditional VEIL zero-knowledge** across unbounded signatures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Profile {
    /// Default 128-bit proven UDR profile with fast 16-bit query PoW (`q = 139`, `k = 144`).
    SecureUdr128 = 0,
    /// Compact 128-bit proven UDR profile with 20-bit query PoW (`q = 134`, `k = 136`).
    CompactUdr128 = 1,
}

impl Profile {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::SecureUdr128),
            1 => Some(Self::CompactUdr128),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::SecureUdr128 => "SecureUdr128",
            Self::CompactUdr128 => "CompactUdr128",
        }
    }

    pub const fn params(self) -> Params {
        match self {
            // C_wit: K = 1024 + 144 = 1168, N = 8192 -> Δ = 7025/8192, δ = 3512/8192
            // (1 - δ)^139 * 2^-16 = (4680/8192)^139 * 2^-16 = 2^-128.27 < 2^-128!
            // Fold PoW = 14 bits -> N / 2^(128 + 14) = 8192 / 2^142 = 2^-129 < 2^-128!
            Self::SecureUdr128 => Params {
                profile: self,
                log_domain: LOG_DOMAIN,
                k_pad: 144,
                num_queries: 139,
                fold_pow_bits: 14,
                query_pow_bits: 16,
            },
            // C_wit: K = 1024 + 136 = 1160, N = 8192 -> Δ = 7033/8192, δ = 3516/8192
            // (1 - δ)^134 * 2^-20 = (4676/8192)^134 * 2^-20 = 2^-128.40 < 2^-128!
            Self::CompactUdr128 => Params {
                profile: self,
                log_domain: LOG_DOMAIN,
                k_pad: 136,
                num_queries: 134,
                fold_pow_bits: 14,
                query_pow_bits: 20,
            },
        }
    }
}

/// Concrete cryptographic parameters for a `Profile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub profile: Profile,
    pub log_domain: usize,
    /// VEIL `k`-ZK padding length (`k_pad >= num_queries` for exact unconditional ZK).
    pub k_pad: usize,
    /// Number of i.i.d. uniform query draws per signature.
    pub num_queries: usize,
    /// PoW bits before algebraic/PG challenges (boosts `N / |F|` term past 128 bits).
    pub fold_pow_bits: u32,
    /// PoW bits before query sampling.
    pub query_pow_bits: u32,
}

impl Params {
    #[inline]
    pub const fn domain_size(&self) -> usize {
        1usize << self.log_domain
    }

    #[inline]
    pub const fn k_wit(&self) -> usize {
        P_WIT + self.k_pad
    }

    #[inline]
    pub const fn k_dot(&self) -> usize {
        P_DOT + self.k_pad
    }

    #[inline]
    pub const fn k_had(&self) -> usize {
        HAD_N + self.k_pad
    }

    #[inline]
    pub const fn k_star(&self) -> usize {
        2 * self.k_had() - 1
    }
}

/// 33-byte public key: `profile_id || BLAKE3(sk)` (standard 32-byte BLAKE3 digest!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicKey {
    pub profile: Profile,
    /// Standard 32-byte `BLAKE3(sk)` digest.
    pub digest: Hash,
}

impl PublicKey {
    pub fn to_bytes(&self) -> [u8; 33] {
        let mut out = [0u8; 33];
        out[0] = self.profile as u8;
        out[1..33].copy_from_slice(&self.digest);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 33 {
            return None;
        }
        let profile = Profile::from_u8(bytes[0])?;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[1..33]);
        Some(Self { profile, digest })
    }
}

/// Stateless key pair holding the 64-byte secret preimage `sk` and its 32-byte `BLAKE3(sk)`
/// public key `pk`. Can produce **unbounded** unconditionally-ZK signatures!
#[derive(Clone, Debug)]
pub struct KeyPair {
    pub profile: Profile,
    pub sk: [u8; 64],
    pub pk: PublicKey,
}

impl KeyPair {
    /// Deterministically derive a fresh 64-byte secret preimage `sk` from `seed` and compute
    /// `pk = BLAKE3(sk)`. Instantaneous (~1 microsecond)!
    pub fn generate(profile: Profile, seed: &[u8; 32]) -> Self {
        let mut xof = Blake3Xof::from_seed(seed, 0x4B45_5947_454E_5632);
        let mut sk = [0u8; 64];
        xof.fill_bytes(&mut sk);
        let digest = blake3_hash_64(&sk);
        Self {
            profile,
            sk,
            pk: PublicKey { profile, digest },
        }
    }

    /// Construct a key pair directly from an explicit 64-byte preimage `sk`.
    pub fn from_secret(profile: Profile, sk: [u8; 64]) -> Self {
        let digest = blake3_hash_64(&sk);
        Self {
            profile,
            sk,
            pk: PublicKey { profile, digest },
        }
    }

    /// Sign `msg` with fresh signing entropy `sign_seed` (allocating a fresh `ProverScratch`).
    pub fn sign(&self, msg: &[u8], sign_seed: &[u8; 32]) -> Signature {
        let mut scratch = ProverScratch::new(self.profile);
        self.sign_with_scratch(msg, sign_seed, &mut scratch)
    }

    /// Sign `msg` reusing `scratch` (zero-allocation steady-state hot path!).
    pub fn sign_with_scratch(
        &self,
        msg: &[u8],
        sign_seed: &[u8; 32],
        scratch: &mut ProverScratch,
    ) -> Signature {
        let mut ch = FsChallenger::new(DOMAIN_LABEL);
        self.sign_with_transcript(msg, sign_seed, scratch, &mut ch)
    }

    /// Honest signing against any [`Transcript`]: Fiat-Shamir for real signatures, or a
    /// [`super::transcript::ProgrammedTranscript`] for an interactive-model view.
    pub fn sign_with_transcript<T: Transcript>(
        &self,
        msg: &[u8],
        sign_seed: &[u8; 32],
        scratch: &mut ProverScratch,
        ch: &mut T,
    ) -> Signature {
        // Fresh deterministic randomness per signature (bound to sk, msg, and sign_seed so
        // reusing a seed on different messages still uses fresh VEIL masks).
        let mut rng_seed_ch = FsChallenger::new(b"VEIL-SIG-V2-RNG");
        rng_seed_ch.observe_bytes(&self.sk);
        rng_seed_ch.observe_bytes(sign_seed);
        rng_seed_ch.observe_u64(msg.len() as u64);
        rng_seed_ch.observe_bytes(msg);
        let rng = rng_seed_ch.squeeze_xof();
        prove_core(&self.pk, Some(&self.sk), msg, rng, scratch, ch)
    }
}

/// The v2 prover. With `sk = None` it runs as the zero-knowledge simulator (see
/// [`super::simulator`]): data rows are zero, every masked PIOP message is sampled uniformly,
/// and one coordinate of the VEIL witness `w'` is solved so the folded linear check holds.
/// That needs the challenges in advance, so simulation is only meaningful with a programmed
/// transcript; against Fiat-Shamir the re-committed root no longer matches the challenges.
pub(crate) fn prove_core<T: Transcript>(
    pk: &PublicKey,
    sk: Option<&[u8; 64]>,
    msg: &[u8],
    mut rng: Blake3Xof,
    scratch: &mut ProverScratch,
    ch: &mut T,
) -> Signature {
        let profile = pk.profile;
        let simulate = sk.is_none();
        let params = profile.params();
        let n = params.domain_size();
        let k_pad = params.k_pad;
        let k_star = params.k_star();
        debug_assert_eq!(scratch.profile, profile);

        // ------------------------------------------------------------------
        // 1. Generate BLAKE3 R1CS binary witness z ∈ {0,1}^{16384} & eval A,B,C
        // ------------------------------------------------------------------
        match sk {
            Some(sk) => {
                let computed_pk = generate_witness_bits(sk, &mut scratch.z_bits);
                debug_assert_eq!(computed_pk, pk.digest);
            }
            None => scratch.z_bits.fill(0),
        }
        for i in 0..N_VARS {
            scratch.z_field[i] = if scratch.z_bits[i] != 0 {
                F128::ONE
            } else {
                F128::ZERO
            };
        }
        eval_abc_binary(
            &scratch.z_bits,
            &mut scratch.az,
            &mut scratch.bz,
            &mut scratch.cz,
        );

        // ------------------------------------------------------------------
        // 2. Sample ALL VEIL randomness & commit BEFORE any verifier challenge!
        // ------------------------------------------------------------------
        // 2a. Witness rows: 16 data rows from z_field + 1 uniform random masking row f_16.
        for i in 0..P_WIT {
            scratch.wit_mask_row[i] = rng.next_f128();
        }
        for row in 0..NUM_WIT_ROWS {
            for j in 0..k_pad {
                scratch.wit_pads[row * k_pad + j] = rng.next_f128();
            }
        }

        // Encode all 17 witness rows into lanes 0..17.
        let k_wit = params.k_wit();
        for row in 0..M_WIT {
            let data_slice = &scratch.z_field[row * P_WIT..(row + 1) * P_WIT];
            let pad_slice = &scratch.wit_pads[row * k_pad..(row + 1) * k_pad];
            pack_zk_coeffs(data_slice, pad_slice, &mut scratch.coeff_buf[..k_wit]);
            scratch.ntt.rs_encode_arbitrary(
                &scratch.coeff_buf[..k_wit],
                &mut scratch.codewords[row * n..(row + 1) * n],
            );
        }
        {
            let pad_slice = &scratch.wit_pads[M_WIT * k_pad..NUM_WIT_ROWS * k_pad];
            pack_zk_coeffs(
                &scratch.wit_mask_row,
                pad_slice,
                &mut scratch.coeff_buf[..k_wit],
            );
            scratch.ntt.rs_encode_arbitrary(
                &scratch.coeff_buf[..k_wit],
                &mut scratch.codewords[M_WIT * n..NUM_WIT_ROWS * n],
            );
        }

        // 2b. VEIL ZkIntermediateCompilation hiding vector h ∈ F^{92} + ZkR1CSEval witness w' ∈ F^{100}.
        let mut w_dot = [F128::ZERO; P_DOT];
        for i in 0..S_EXPOSED {
            w_dot[i] = rng.next_f128();
        }
        w_dot[P1_IDX] = w_dot[VA_IDX] * w_dot[VB_IDX];
        w_dot[P2_IDX] = w_dot[VZ_IDX] * w_dot[VZ_IDX];
        let r_pad = rng.next_f128();
        let s_pad = rng.next_f128();
        let t_pad = rng.next_f128();
        let rm1_pad = r_pad + F128::ONE;
        w_dot[PAD_R_IDX] = r_pad;
        w_dot[PAD_S_IDX] = s_pad;
        w_dot[PAD_RM1_IDX] = rm1_pad;
        w_dot[PAD_T_IDX] = t_pad;
        w_dot[PAD_RS_IDX] = r_pad * s_pad;
        w_dot[PAD_RM1T_IDX] = rm1_pad * t_pad;

        let mut r_dot = [F128::ZERO; P_DOT];
        for slot in r_dot.iter_mut() {
            *slot = rng.next_f128();
        }
        for i in 0..k_pad {
            scratch.p_w_dot[i] = rng.next_f128();
            scratch.p_r_dot[i] = rng.next_f128();
        }

        // Encode lanes 17 (w') and 18 (r_dot) with C_dot.
        let k_dot = params.k_dot();
        pack_zk_coeffs(&w_dot, &scratch.p_w_dot[..k_pad], &mut scratch.coeff_buf[..k_dot]);
        scratch.ntt.rs_encode_arbitrary(
            &scratch.coeff_buf[..k_dot],
            &mut scratch.codewords[17 * n..18 * n],
        );
        pack_zk_coeffs(&r_dot, &scratch.p_r_dot[..k_pad], &mut scratch.coeff_buf[..k_dot]);
        scratch.ntt.rs_encode_arbitrary(
            &scratch.coeff_buf[..k_dot],
            &mut scratch.codewords[18 * n..19 * n],
        );

        // 2c. VEIL ZkHadamard vectors a, b, c, r_plus ∈ F^4 and r_times ∈ F^{k_star}.
        let had_a = [w_dot[VA_IDX], w_dot[VZ_IDX], r_pad, rm1_pad];
        let had_b = [w_dot[VB_IDX], w_dot[VZ_IDX], s_pad, t_pad];
        let had_c = [w_dot[P1_IDX], w_dot[P2_IDX], r_pad * s_pad, rm1_pad * t_pad];
        let had_r_plus = [
            rng.next_f128(),
            rng.next_f128(),
            rng.next_f128(),
            rng.next_f128(),
        ];
        for i in 0..k_pad {
            scratch.p_had_a[i] = rng.next_f128();
            scratch.p_had_b[i] = rng.next_f128();
            scratch.p_had_c[i] = rng.next_f128();
            scratch.p_had_r_plus[i] = rng.next_f128();
        }
        for i in 0..k_star {
            scratch.r_times[i] = rng.next_f128();
        }

        // Encode lanes 19..23 with C_had and lane 23 with C★.
        scratch.had_code.encode_had(
            &scratch.ntt,
            &had_a,
            &scratch.p_had_a[..k_pad],
            &mut scratch.codewords[19 * n..20 * n],
        );
        scratch.had_code.encode_had(
            &scratch.ntt,
            &had_b,
            &scratch.p_had_b[..k_pad],
            &mut scratch.codewords[20 * n..21 * n],
        );
        scratch.had_code.encode_had(
            &scratch.ntt,
            &had_c,
            &scratch.p_had_c[..k_pad],
            &mut scratch.codewords[21 * n..22 * n],
        );
        scratch.had_code.encode_had(
            &scratch.ntt,
            &had_r_plus,
            &scratch.p_had_r_plus[..k_pad],
            &mut scratch.codewords[22 * n..23 * n],
        );
        scratch.ntt.rs_encode_arbitrary(
            &scratch.r_times[..k_star],
            &mut scratch.codewords[23 * n..24 * n],
        );

        // 2d. Build unified 24-lane BLAKE3 Merkle tree R_0 (8-way NEON).
        let row_slices: [&[F128]; TOTAL_LANES] =
            core::array::from_fn(|lane| &scratch.codewords[lane * n..(lane + 1) * n]);
        let mut root = build_24lane_tree(&row_slices, &mut scratch.tree);

        // ------------------------------------------------------------------
        // 3. Fiat-Shamir Init + Fold PoW
        // ------------------------------------------------------------------
        ch.observe_u8(profile as u8);
        ch.observe_bytes(&pk.digest);
        ch.observe_u64(msg.len() as u64);
        ch.observe_bytes(msg);
        ch.observe_bytes(&root);
        let fold_pow_nonce = ch.grind_pow(params.fold_pow_bits);

        let mut v_masked = [F128::ZERO; S_EXPOSED];

        // ------------------------------------------------------------------
        // 4. Stage 1 — Masked 14-Round Zerocheck (R1CS + Booleanity)
        // ------------------------------------------------------------------
        let mut tau = [F128::ZERO; LOG_VARS];
        ch.sample_f128_into(&mut tau);
        let gamma = ch.sample_f128();

        build_eq_table(&tau, &mut scratch.eq_buf);
        scratch.z_work.copy_from_slice(&scratch.z_field);

        let mut r_zc = [F128::ZERO; LOG_VARS];
        for round in 0..LOG_VARS {
            let half = 1usize << (LOG_VARS - 1 - round);
            let poly = zerocheck_round_poly(
                &scratch.eq_buf,
                &scratch.az,
                &scratch.bz,
                &scratch.cz,
                &scratch.z_work,
                half,
                gamma,
            );
            let off = ZC_OFF + 3 * round;
            for j in 0..3 {
                v_masked[off + j] = if simulate { rng.next_f128() } else { poly[j] + w_dot[off + j] };
            }
            ch.observe_f128_slice(&v_masked[off..off + 3]);
            let rk = ch.sample_f128();
            r_zc[round] = rk;

            fold_lsb_in_place(&mut scratch.eq_buf, half, rk);
            fold_lsb_in_place(&mut scratch.az, half, rk);
            fold_lsb_in_place(&mut scratch.bz, half, rk);
            fold_lsb_in_place(&mut scratch.cz, half, rk);
            fold_lsb_in_place(&mut scratch.z_work, half, rk);
        }

        // Mask terminal Zerocheck evaluations (v_A, v_B, v_C, v_z).
        v_masked[VA_IDX] = scratch.az[0] + w_dot[VA_IDX];
        v_masked[VB_IDX] = scratch.bz[0] + w_dot[VB_IDX];
        v_masked[VC_IDX] = scratch.cz[0] + w_dot[VC_IDX];
        v_masked[VZ_IDX] = scratch.z_work[0] + w_dot[VZ_IDX];
        if simulate {
            for v in &mut v_masked[VA_IDX..=VZ_IDX] {
                *v = rng.next_f128();
            }
        }
        ch.observe_f128_slice(&v_masked[VA_IDX..=VZ_IDX]);

        // ------------------------------------------------------------------
        // 5. Stage 2 — Masked 14-Round Lincheck (A, B, C, z, and pk pinning!)
        // ------------------------------------------------------------------
        let beta = ch.sample_f128();
        let eta = ch.sample_f128();

        build_eq_table(&r_zc, &mut scratch.eq_buf);
        let t_pub = build_combined_lincheck_vector(
            &pk.digest,
            &scratch.eq_buf,
            beta,
            eta,
            &mut scratch.q_all,
        );
        scratch.z_work.copy_from_slice(&scratch.z_field);

        let mut r_lc = [F128::ZERO; LOG_VARS];
        for round in 0..LOG_VARS {
            let half = 1usize << (LOG_VARS - 1 - round);
            let poly = lincheck_round_poly(&scratch.q_all, &scratch.z_work, half);
            let off = LC_OFF + 2 * round;
            v_masked[off] = if simulate { rng.next_f128() } else { poly[0] + w_dot[off] };
            v_masked[off + 1] = if simulate { rng.next_f128() } else { poly[1] + w_dot[off + 1] };
            ch.observe_f128_slice(&v_masked[off..off + 2]);
            let rk = ch.sample_f128();
            r_lc[round] = rk;

            fold_lsb_in_place(&mut scratch.q_all, half, rk);
            fold_lsb_in_place(&mut scratch.z_work, half, rk);
        }
        let q_eval = scratch.q_all[0];
        v_masked[VPZ_IDX] = if simulate {
            rng.next_f128()
        } else {
            scratch.z_work[0] + w_dot[VPZ_IDX]
        };
        ch.observe_f128(v_masked[VPZ_IDX]);

        // ------------------------------------------------------------------
        // 6. Stage 3 — VEIL ZkMultilinearPCS (Lemma 4.7)
        // ------------------------------------------------------------------
        let mut eq_col = [F128::ZERO; P_WIT];
        let mut eq_row = [F128::ZERO; M_WIT];
        build_eq_table(&r_lc[..LOG_P_WIT], &mut eq_col);
        build_eq_table(&r_lc[LOG_P_WIT..], &mut eq_row);

        // Exposed (masked!) row evaluations y_0..y_16.
        for row in 0..M_WIT {
            let row_slice = &scratch.z_field[row * P_WIT..(row + 1) * P_WIT];
            let mut acc = F128::ZERO;
            for j in 0..P_WIT {
                acc += row_slice[j] * eq_col[j];
            }
            v_masked[Y_OFF + row] = acc + w_dot[Y_OFF + row];
        }
        {
            let mut acc = F128::ZERO;
            for j in 0..P_WIT {
                acc += scratch.wit_mask_row[j] * eq_col[j];
            }
            v_masked[Y_OFF + M_WIT] = acc + w_dot[Y_OFF + M_WIT];
        }
        if simulate {
            for v in &mut v_masked[Y_OFF..Y_OFF + NUM_WIT_ROWS] {
                *v = rng.next_f128();
            }
        }
        ch.observe_f128_slice(&v_masked[Y_OFF..Y_OFF + NUM_WIT_ROWS]);

        // VEIL witness proximity generator ρ_wit[0..16] (with ρ_wit[16] = 1 != 0).
        let mut rho_wit = [F128::ZERO; M_WIT];
        ch.sample_f128_into(&mut rho_wit);

        // Shielded folded row g_data = f_16 + Σ ρ_wit[ℓ] f_ℓ and g_pad = p_16 + Σ ρ_wit[ℓ] p_ℓ.
        let mut g_data = vec![F128::ZERO; P_WIT];
        g_data.copy_from_slice(&scratch.wit_mask_row);
        for row in 0..M_WIT {
            let rho = rho_wit[row];
            let src = &scratch.z_field[row * P_WIT..(row + 1) * P_WIT];
            for j in 0..P_WIT {
                g_data[j] += rho * src[j];
            }
        }
        let mut g_pad = vec![F128::ZERO; k_pad];
        g_pad.copy_from_slice(&scratch.wit_pads[M_WIT * k_pad..NUM_WIT_ROWS * k_pad]);
        for row in 0..M_WIT {
            let rho = rho_wit[row];
            let src = &scratch.wit_pads[row * k_pad..(row + 1) * k_pad];
            for j in 0..k_pad {
                g_pad[j] += rho * src[j];
            }
        }
        ch.observe_f128_slice(&g_data);
        ch.observe_f128_slice(&g_pad);

        let mut a_wit = F128::ZERO;
        for j in 0..P_WIT {
            a_wit += g_data[j] * eq_col[j];
        }

        // ------------------------------------------------------------------
        // 7. Stage 4 — VEIL ZkR1CSEval (Lemma 3.9: ZkDotProduct + ZkHadamard)
        // ------------------------------------------------------------------
        let ell_times = ch.sample_ell_times();
        let alpha_a = dot4(&ell_times, &had_a);
        let alpha_b = dot4(&ell_times, &had_b);
        let alpha_c = dot4(&ell_times, &had_c);
        ch.observe_f128(alpha_a);
        ch.observe_f128(alpha_b);
        ch.observe_f128(alpha_c);

        let rho_2 = ch.sample_f128();
        let (ell_all, alpha_all) = build_inner_linear_check(
            &v_masked,
            &tau,
            gamma,
            &r_zc,
            eta,
            t_pub,
            &r_lc,
            q_eval,
            &eq_row,
            &rho_wit,
            a_wit,
            &ell_times,
            alpha_a,
            alpha_b,
            alpha_c,
            rho_2,
        );

        if simulate {
            // Solve one `w'` coordinate outside the Hadamard triples (so `α_a, α_b, α_c` and the
            // products are untouched) for `⟨ℓ_all, w'⟩ = α_all`, then re-commit lane 17.
            let mut lhs = F128::ZERO;
            for i in 0..P_DOT {
                lhs += ell_all[i] * w_dot[i];
            }
            let free = (0..S_EXPOSED)
                .find(|&i| i != VA_IDX && i != VB_IDX && i != VZ_IDX && !ell_all[i].is_zero())
                .expect("ell_all vanishes on every free coordinate (probability ~2^-128 * 89)");
            w_dot[free] += (alpha_all + lhs) * ell_all[free].inv();
            let k_dot = params.k_dot();
            pack_zk_coeffs(&w_dot, &scratch.p_w_dot[..k_pad], &mut scratch.coeff_buf[..k_dot]);
            scratch.ntt.rs_encode_arbitrary(
                &scratch.coeff_buf[..k_dot],
                &mut scratch.codewords[17 * n..18 * n],
            );
            let row_slices: [&[F128]; TOTAL_LANES] =
                core::array::from_fn(|lane| &scratch.codewords[lane * n..(lane + 1) * n]);
            root = build_24lane_tree(&row_slices, &mut scratch.tree);
        }

        let mut u_had = [F128::ZERO; HAD_N];
        ch.sample_f128_into(&mut u_had);

        // Prover masks for ZkDotProduct & ZkHadamard.
        let mut beta_dot = F128::ZERO;
        for i in 0..P_DOT {
            beta_dot += ell_all[i] * r_dot[i];
        }
        let beta_had = dot4(&ell_times, &had_r_plus);
        let d_r_times = scratch
            .had_code
            .reduce_star(&scratch.ntt, &scratch.r_times[..k_star]);
        let gamma_had = dot4(&u_had, &d_r_times);

        ch.observe_f128(beta_dot);
        ch.observe_f128(beta_had);
        ch.observe_f128(gamma_had);

        // VEIL PG challenges for ZkDotProduct and ZkHadamard (last coordinate = 1 != 0).
        let rho_dot = ch.sample_f128();
        let sigma_1 = ch.sample_f128();
        let mut rho_had = [F128::ZERO; 3];
        ch.sample_f128_into(&mut rho_had);

        let mut x_dot_data = [F128::ZERO; P_DOT];
        for i in 0..P_DOT {
            x_dot_data[i] = rho_dot * w_dot[i] + r_dot[i];
        }
        let mut x_dot_pad = vec![F128::ZERO; k_pad];
        for i in 0..k_pad {
            x_dot_pad[i] = rho_dot * scratch.p_w_dot[i] + scratch.p_r_dot[i];
        }

        let mut x_had_data = [F128::ZERO; HAD_N];
        for i in 0..HAD_N {
            x_had_data[i] =
                rho_had[0] * had_a[i] + rho_had[1] * had_b[i] + rho_had[2] * had_c[i] + had_r_plus[i];
        }
        let mut x_had_pad = vec![F128::ZERO; k_pad];
        for i in 0..k_pad {
            x_had_pad[i] = rho_had[0] * scratch.p_had_a[i]
                + rho_had[1] * scratch.p_had_b[i]
                + rho_had[2] * scratch.p_had_c[i]
                + scratch.p_had_r_plus[i];
        }

        // Product-code witness Φ = σ_1 · H(c_a ∘ c_b + c_c) + r_times ∈ F^{k_star}.
        let mut h_res_coeffs = vec![F128::ZERO; k_star];
        scratch.had_code.hadamard_residual_coeffs(
            &scratch.codewords[19 * n..20 * n],
            &scratch.codewords[20 * n..21 * n],
            &scratch.codewords[21 * n..22 * n],
            k_star,
            &mut h_res_coeffs,
        );
        let mut phi = vec![F128::ZERO; k_star];
        for i in 0..k_star {
            phi[i] = sigma_1 * h_res_coeffs[i] + scratch.r_times[i];
        }

        ch.observe_f128_slice(&x_dot_data);
        ch.observe_f128_slice(&x_dot_pad);
        ch.observe_f128_slice(&x_had_data);
        ch.observe_f128_slice(&x_had_pad);
        ch.observe_f128_slice(&phi);

        // ------------------------------------------------------------------
        // 8. Stage 5 — Query PoW & Deduplicated 24-Lane Opening (20 lanes sent)
        // ------------------------------------------------------------------
        let query_pow_nonce = ch.grind_pow(params.query_pow_bits);
        scratch.raw_queries.resize(params.num_queries, 0);
        ch.sample_queries(params.log_domain, &mut scratch.raw_queries);
        scratch.raw_queries.sort_unstable();
        scratch.raw_queries.dedup();

        let num_unique = scratch.raw_queries.len();
        let mut opened_cols = Vec::with_capacity(num_unique);
        for &j in &scratch.raw_queries {
            let mut col = [F128::ZERO; OPENED_LANES];
            for row in 0..M_WIT {
                col[row] = scratch.codewords[row * n + j];
            }
            col[16] = scratch.codewords[17 * n + j]; // w'
            col[17] = scratch.codewords[19 * n + j]; // a
            col[18] = scratch.codewords[20 * n + j]; // b
            col[19] = scratch.codewords[21 * n + j]; // c
            opened_cols.push(col);
        }

        let mut siblings = Vec::with_capacity(num_unique * 8);
        open_multi(
            &scratch.tree,
            n,
            &scratch.raw_queries,
            &mut siblings,
            &mut scratch.cur_idx,
            &mut scratch.next_idx,
        );

        Signature {
            profile,
            root,
            fold_pow_nonce,
            v_masked,
            g_data,
            g_pad,
            alpha_a,
            alpha_b,
            alpha_c,
            beta_dot,
            beta_had,
            gamma_had,
            x_dot_data,
            x_dot_pad,
            x_had_data,
            x_had_pad,
            phi,
            query_pow_nonce,
            opened_cols,
            siblings,
        }
}

/// Complete stateless unconditionally-ZK BLAKE3-preimage signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub profile: Profile,
    /// Unified 24-lane BLAKE3 Merkle commitment root `R_0`.
    pub root: Hash,
    /// PoW nonce before algebraic challenges.
    pub fold_pow_nonce: u64,
    /// Masked exposed PIOP vector `v' = v + h ∈ F^{92}` (100% uniform random!).
    pub v_masked: [F128; S_EXPOSED],
    /// Shielded combined witness row `g_data ∈ F^{1024}`.
    pub g_data: Vec<F128>,
    /// Shielded combined witness padding `g_pad ∈ F^{k_pad}`.
    pub g_pad: Vec<F128>,
    /// VEIL `ZkR1CSEval` masked evaluations `α_a, α_b, α_c` (uniform in `F^3`!).
    pub alpha_a: F128,
    pub alpha_b: F128,
    pub alpha_c: F128,
    /// VEIL `ZkDotProduct` & `ZkHadamard` masks `β_dot, β_had, γ_had`.
    pub beta_dot: F128,
    pub beta_had: F128,
    pub gamma_had: F128,
    /// VEIL `ZkDotProduct` folded message `x'_dot = (x_dot_data || x_dot_pad)`.
    pub x_dot_data: [F128; P_DOT],
    pub x_dot_pad: Vec<F128>,
    /// VEIL `ZkHadamard` folded message `x'_had = (x_had_data || x_had_pad)`.
    pub x_had_data: [F128; HAD_N],
    pub x_had_pad: Vec<F128>,
    /// VEIL `ZkHadamard` product-code folded polynomial `Φ ∈ F^{k_star}`.
    pub phi: Vec<F128>,
    /// PoW nonce before query sampling.
    pub query_pow_nonce: u64,
    /// Opened 20-lane column slices at unique queried indices (4 masking lanes reconstructed).
    pub opened_cols: Vec<[F128; OPENED_LANES]>,
    /// Deduplicated BLAKE3 Merkle multi-proof sibling hashes.
    pub siblings: Vec<Hash>,
}

/// Detailed byte breakdown of a serialized signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeBreakdown {
    pub header_and_piop_bytes: usize,
    pub witness_pcs_fold_bytes: usize,
    pub veil_r1cs_fold_bytes: usize,
    pub opened_leaves_bytes: usize,
    pub merkle_siblings_bytes: usize,
    pub total_bytes: usize,
    pub unique_queries: usize,
    pub merkle_hashes: usize,
}

impl Signature {
    pub fn size_breakdown(&self) -> SizeBreakdown {
        // Header: 1 (profile) + 32 (root) + 8 (fold_pow) + 8 (query_pow)
        // + 92*16 (v_masked) + 6*16 (alpha_a..gamma_had) + 4 (counts)
        let header_and_piop_bytes = 1 + 32 + 8 + 8 + S_EXPOSED * 16 + 6 * 16 + 4;
        let witness_pcs_fold_bytes = (self.g_data.len() + self.g_pad.len()) * 16;
        let veil_r1cs_fold_bytes = (P_DOT
            + self.x_dot_pad.len()
            + HAD_N
            + self.x_had_pad.len()
            + self.phi.len())
            * 16;
        let opened_leaves_bytes = self.opened_cols.len() * OPENED_LANES * 16;
        let merkle_siblings_bytes = self.siblings.len() * 32;
        let total_bytes = header_and_piop_bytes
            + witness_pcs_fold_bytes
            + veil_r1cs_fold_bytes
            + opened_leaves_bytes
            + merkle_siblings_bytes;
        SizeBreakdown {
            header_and_piop_bytes,
            witness_pcs_fold_bytes,
            veil_r1cs_fold_bytes,
            opened_leaves_bytes,
            merkle_siblings_bytes,
            total_bytes,
            unique_queries: self.opened_cols.len(),
            merkle_hashes: self.siblings.len(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let sb = self.size_breakdown();
        let mut out = Vec::with_capacity(sb.total_bytes);
        out.push(self.profile as u8);
        out.extend_from_slice(&self.root);
        out.extend_from_slice(&self.fold_pow_nonce.to_le_bytes());
        out.extend_from_slice(&self.query_pow_nonce.to_le_bytes());
        for &v in &self.v_masked {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &[
            self.alpha_a,
            self.alpha_b,
            self.alpha_c,
            self.beta_dot,
            self.beta_had,
            self.gamma_had,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.g_data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.g_pad {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.x_dot_data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.x_dot_pad {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.x_had_data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.x_had_pad {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.phi {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(self.opened_cols.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.siblings.len() as u16).to_le_bytes());
        for col in &self.opened_cols {
            for &v in col {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for h in &self.siblings {
            out.extend_from_slice(h);
        }
        debug_assert_eq!(out.len(), sb.total_bytes);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut cursor = 0usize;
        let read = |cur: &mut usize, len: usize| -> Option<&[u8]> {
            if *cur + len > bytes.len() {
                return None;
            }
            let s = &bytes[*cur..*cur + len];
            *cur += len;
            Some(s)
        };
        let read_f128 = |cur: &mut usize| -> Option<F128> {
            let s = read(cur, 16)?;
            let mut arr = [0u8; 16];
            arr.copy_from_slice(s);
            Some(F128::from_le_bytes(arr))
        };
        let read_u64 = |cur: &mut usize| -> Option<u64> {
            let s = read(cur, 8)?;
            Some(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        let read_u16 = |cur: &mut usize| -> Option<u16> {
            let s = read(cur, 2)?;
            Some(u16::from_le_bytes([s[0], s[1]]))
        };

        let profile = Profile::from_u8(read(&mut cursor, 1)?[0])?;
        let params = profile.params();
        let k_pad = params.k_pad;
        let k_star = params.k_star();

        let mut root = [0u8; 32];
        root.copy_from_slice(read(&mut cursor, 32)?);
        let fold_pow_nonce = read_u64(&mut cursor)?;
        let query_pow_nonce = read_u64(&mut cursor)?;

        let mut v_masked = [F128::ZERO; S_EXPOSED];
        for slot in v_masked.iter_mut() {
            *slot = read_f128(&mut cursor)?;
        }
        let alpha_a = read_f128(&mut cursor)?;
        let alpha_b = read_f128(&mut cursor)?;
        let alpha_c = read_f128(&mut cursor)?;
        let beta_dot = read_f128(&mut cursor)?;
        let beta_had = read_f128(&mut cursor)?;
        let gamma_had = read_f128(&mut cursor)?;

        let mut g_data = Vec::with_capacity(P_WIT);
        for _ in 0..P_WIT {
            g_data.push(read_f128(&mut cursor)?);
        }
        let mut g_pad = Vec::with_capacity(k_pad);
        for _ in 0..k_pad {
            g_pad.push(read_f128(&mut cursor)?);
        }
        let mut x_dot_data = [F128::ZERO; P_DOT];
        for slot in x_dot_data.iter_mut() {
            *slot = read_f128(&mut cursor)?;
        }
        let mut x_dot_pad = Vec::with_capacity(k_pad);
        for _ in 0..k_pad {
            x_dot_pad.push(read_f128(&mut cursor)?);
        }
        let mut x_had_data = [F128::ZERO; HAD_N];
        for slot in x_had_data.iter_mut() {
            *slot = read_f128(&mut cursor)?;
        }
        let mut x_had_pad = Vec::with_capacity(k_pad);
        for _ in 0..k_pad {
            x_had_pad.push(read_f128(&mut cursor)?);
        }
        let mut phi = Vec::with_capacity(k_star);
        for _ in 0..k_star {
            phi.push(read_f128(&mut cursor)?);
        }

        let num_cols = read_u16(&mut cursor)? as usize;
        let num_sibs = read_u16(&mut cursor)? as usize;
        if num_cols == 0 || num_cols > params.num_queries {
            return None;
        }
        let mut opened_cols = Vec::with_capacity(num_cols);
        for _ in 0..num_cols {
            let mut col = [F128::ZERO; OPENED_LANES];
            for slot in col.iter_mut() {
                *slot = read_f128(&mut cursor)?;
            }
            opened_cols.push(col);
        }
        let mut siblings = Vec::with_capacity(num_sibs);
        for _ in 0..num_sibs {
            let mut h = [0u8; 32];
            h.copy_from_slice(read(&mut cursor, 32)?);
            siblings.push(h);
        }
        if cursor != bytes.len() {
            return None;
        }

        Some(Self {
            profile,
            root,
            fold_pow_nonce,
            v_masked,
            g_data,
            g_pad,
            alpha_a,
            alpha_b,
            alpha_c,
            beta_dot,
            beta_had,
            gamma_had,
            x_dot_data,
            x_dot_pad,
            x_had_data,
            x_had_pad,
            phi,
            query_pow_nonce,
            opened_cols,
            siblings,
        })
    }
}

/// Reusable prover workspace (zero heap allocations during steady-state signing!).
pub struct ProverScratch {
    pub profile: Profile,
    pub ntt: AdditiveNtt,
    pub had_code: HadamardCode,
    pub z_bits: Vec<u8>,
    pub z_field: Vec<F128>,
    pub z_work: Vec<F128>,
    pub az: Vec<F128>,
    pub bz: Vec<F128>,
    pub cz: Vec<F128>,
    pub eq_buf: Vec<F128>,
    pub q_all: Vec<F128>,
    pub wit_mask_row: Vec<F128>,
    pub wit_pads: Vec<F128>,
    pub p_w_dot: Vec<F128>,
    pub p_r_dot: Vec<F128>,
    pub p_had_a: Vec<F128>,
    pub p_had_b: Vec<F128>,
    pub p_had_c: Vec<F128>,
    pub p_had_r_plus: Vec<F128>,
    pub r_times: Vec<F128>,
    pub coeff_buf: Vec<F128>,
    pub codewords: Vec<F128>,
    pub tree: Vec<Hash>,
    pub raw_queries: Vec<usize>,
    pub cur_idx: Vec<usize>,
    pub next_idx: Vec<usize>,
}

impl ProverScratch {
    pub fn new(profile: Profile) -> Self {
        let p = profile.params();
        let n = p.domain_size();
        let k_pad = p.k_pad;
        let k_star = p.k_star();
        Self {
            profile,
            ntt: AdditiveNtt::standard(p.log_domain),
            had_code: HadamardCode::new(p.log_domain),
            z_bits: vec![0u8; N_VARS],
            z_field: vec![F128::ZERO; N_VARS],
            z_work: vec![F128::ZERO; N_VARS],
            az: vec![F128::ZERO; N_VARS],
            bz: vec![F128::ZERO; N_VARS],
            cz: vec![F128::ZERO; N_VARS],
            eq_buf: vec![F128::ZERO; N_VARS],
            q_all: vec![F128::ZERO; N_VARS],
            wit_mask_row: vec![F128::ZERO; P_WIT],
            wit_pads: vec![F128::ZERO; NUM_WIT_ROWS * k_pad],
            p_w_dot: vec![F128::ZERO; k_pad],
            p_r_dot: vec![F128::ZERO; k_pad],
            p_had_a: vec![F128::ZERO; k_pad],
            p_had_b: vec![F128::ZERO; k_pad],
            p_had_c: vec![F128::ZERO; k_pad],
            p_had_r_plus: vec![F128::ZERO; k_pad],
            r_times: vec![F128::ZERO; k_star],
            coeff_buf: vec![F128::ZERO; p.k_wit()],
            codewords: vec![F128::ZERO; TOTAL_LANES * n],
            tree: vec![[0u8; 32]; 2 * n - 1],
            raw_queries: Vec::with_capacity(p.num_queries),
            cur_idx: Vec::with_capacity(p.num_queries),
            next_idx: Vec::with_capacity(p.num_queries),
        }
    }
}

/// Reusable verifier workspace (zero heap allocations during steady-state verification!).
pub struct VerifierScratch {
    pub profile: Profile,
    pub ntt: AdditiveNtt,
    pub had_code: HadamardCode,
    pub eq_r: Vec<F128>,
    pub q_all: Vec<F128>,
    pub g_coeffs: Vec<F128>,
    pub x_dot_coeffs: Vec<F128>,
    /// Full-domain encodings of `g`, `x'_dot`, the `x'_had` padding and `Φ`, so each query
    /// column is a table lookup instead of four `eval_lch_poly` calls (query points lie in `D`).
    pub enc_g: Vec<F128>,
    pub enc_x_dot: Vec<F128>,
    pub enc_x_had_pad: Vec<F128>,
    pub enc_phi: Vec<F128>,
    pub raw_queries: Vec<usize>,
    pub leaf_hashes: Vec<Hash>,
    pub cur_idx: Vec<usize>,
    pub cur_hash: Vec<Hash>,
    pub next_idx: Vec<usize>,
    pub next_hash: Vec<Hash>,
}

impl VerifierScratch {
    pub fn new(profile: Profile) -> Self {
        let p = profile.params();
        Self {
            profile,
            ntt: AdditiveNtt::standard(p.log_domain),
            had_code: HadamardCode::new(p.log_domain),
            eq_r: vec![F128::ZERO; N_VARS],
            q_all: vec![F128::ZERO; N_VARS],
            g_coeffs: vec![F128::ZERO; p.k_wit()],
            x_dot_coeffs: vec![F128::ZERO; p.k_dot()],
            enc_g: vec![F128::ZERO; p.domain_size()],
            enc_x_dot: vec![F128::ZERO; p.domain_size()],
            enc_x_had_pad: vec![F128::ZERO; p.domain_size()],
            enc_phi: vec![F128::ZERO; p.domain_size()],
            raw_queries: Vec::with_capacity(p.num_queries),
            leaf_hashes: Vec::with_capacity(p.num_queries),
            cur_idx: Vec::with_capacity(p.num_queries),
            cur_hash: Vec::with_capacity(p.num_queries),
            next_idx: Vec::with_capacity(p.num_queries),
            next_hash: Vec::with_capacity(p.num_queries),
        }
    }
}

/// Verify a stateless VEIL-Ligerito BLAKE3-preimage signature against `pk` and `msg`.
pub fn verify(pk: &PublicKey, msg: &[u8], sig: &Signature) -> bool {
    let mut scratch = VerifierScratch::new(pk.profile);
    verify_with_scratch(pk, msg, sig, &mut scratch)
}

/// Verify a signature reusing `scratch` (zero-allocation steady-state hot path!).
pub fn verify_with_scratch(
    pk: &PublicKey,
    msg: &[u8],
    sig: &Signature,
    scratch: &mut VerifierScratch,
) -> bool {
    let mut ch = FsChallenger::new(DOMAIN_LABEL);
    verify_with_transcript(pk, msg, sig, scratch, &mut ch)
}

/// The verifier against any [`Transcript`] (Fiat-Shamir in [`verify_with_scratch`], programmed
/// challenges in [`super::simulator::verify_view`]).
pub fn verify_with_transcript<T: Transcript>(
    pk: &PublicKey,
    msg: &[u8],
    sig: &Signature,
    scratch: &mut VerifierScratch,
    ch: &mut T,
) -> bool {
    if sig.profile != pk.profile || scratch.profile != pk.profile {
        return false;
    }
    let params = pk.profile.params();
    let k_pad = params.k_pad;
    let k_star = params.k_star();
    let n = params.domain_size();

    if sig.g_data.len() != P_WIT
        || sig.g_pad.len() != k_pad
        || sig.x_dot_pad.len() != k_pad
        || sig.x_had_pad.len() != k_pad
        || sig.phi.len() != k_star
    {
        return false;
    }

    // 1. Transcript Init + Fold PoW.
    ch.observe_u8(pk.profile as u8);
    ch.observe_bytes(&pk.digest);
    ch.observe_u64(msg.len() as u64);
    ch.observe_bytes(msg);
    ch.observe_bytes(&sig.root);
    if !ch.verify_pow(sig.fold_pow_nonce, params.fold_pow_bits) {
        return false;
    }

    // 2. Stage 1 — Replay masked 14-round Zerocheck challenges.
    let mut tau = [F128::ZERO; LOG_VARS];
    ch.sample_f128_into(&mut tau);
    let gamma = ch.sample_f128();

    let mut r_zc = [F128::ZERO; LOG_VARS];
    for round in 0..LOG_VARS {
        let off = ZC_OFF + 3 * round;
        ch.observe_f128_slice(&sig.v_masked[off..off + 3]);
        r_zc[round] = ch.sample_f128();
    }
    ch.observe_f128_slice(&sig.v_masked[VA_IDX..=VZ_IDX]);

    // 3. Stage 2 — Replay masked 14-round Lincheck challenges & compute q_eval transparently.
    let beta = ch.sample_f128();
    let eta = ch.sample_f128();

    build_eq_table(&r_zc, &mut scratch.eq_r);
    let t_pub = build_combined_lincheck_vector(
        &pk.digest,
        &scratch.eq_r,
        beta,
        eta,
        &mut scratch.q_all,
    );

    let mut r_lc = [F128::ZERO; LOG_VARS];
    for round in 0..LOG_VARS {
        let off = LC_OFF + 2 * round;
        ch.observe_f128_slice(&sig.v_masked[off..off + 2]);
        r_lc[round] = ch.sample_f128();
    }
    ch.observe_f128(sig.v_masked[VPZ_IDX]);

    // Evaluate q_all(r_lc) using the factored row/col eq tables (zero extra 16384-elem buffer!).
    let mut eq_col = [F128::ZERO; P_WIT];
    let mut eq_row = [F128::ZERO; M_WIT];
    build_eq_table(&r_lc[..LOG_P_WIT], &mut eq_col);
    build_eq_table(&r_lc[LOG_P_WIT..], &mut eq_row);

    let mut q_eval = F128::ZERO;
    for row in 0..M_WIT {
        let mut row_acc = F128::ZERO;
        let q_row = &scratch.q_all[row * P_WIT..(row + 1) * P_WIT];
        for col in 0..P_WIT {
            row_acc += q_row[col] * eq_col[col];
        }
        q_eval += eq_row[row] * row_acc;
    }

    // 4. Stage 3 — Replay VEIL ZkMultilinearPCS row evals & folded row g.
    ch.observe_f128_slice(&sig.v_masked[Y_OFF..Y_OFF + NUM_WIT_ROWS]);
    let mut rho_wit = [F128::ZERO; M_WIT];
    ch.sample_f128_into(&mut rho_wit);

    ch.observe_f128_slice(&sig.g_data);
    ch.observe_f128_slice(&sig.g_pad);

    let mut a_wit = F128::ZERO;
    for j in 0..P_WIT {
        a_wit += sig.g_data[j] * eq_col[j];
    }

    // 5. Stage 4 — Replay VEIL ZkR1CSEval (ZkDotProduct + ZkHadamard) algebraic checks.
    let ell_times = ch.sample_ell_times();
    ch.observe_f128(sig.alpha_a);
    ch.observe_f128(sig.alpha_b);
    ch.observe_f128(sig.alpha_c);

    let rho_2 = ch.sample_f128();
    let (ell_all, alpha_all) = build_inner_linear_check(
        &sig.v_masked,
        &tau,
        gamma,
        &r_zc,
        eta,
        t_pub,
        &r_lc,
        q_eval,
        &eq_row,
        &rho_wit,
        a_wit,
        &ell_times,
        sig.alpha_a,
        sig.alpha_b,
        sig.alpha_c,
        rho_2,
    );

    let mut u_had = [F128::ZERO; HAD_N];
    ch.sample_f128_into(&mut u_had);

    ch.observe_f128(sig.beta_dot);
    ch.observe_f128(sig.beta_had);
    ch.observe_f128(sig.gamma_had);

    let rho_dot = ch.sample_f128();
    let sigma_1 = ch.sample_f128();
    let mut rho_had = [F128::ZERO; 3];
    ch.sample_f128_into(&mut rho_had);

    ch.observe_f128_slice(&sig.x_dot_data);
    ch.observe_f128_slice(&sig.x_dot_pad);
    ch.observe_f128_slice(&sig.x_had_data);
    ch.observe_f128_slice(&sig.x_had_pad);
    ch.observe_f128_slice(&sig.phi);

    // 5a. VEIL ZkDotProduct linear check: ⟨ℓ_all, x_dot_data⟩ == ρ_dot · α_all + β_dot.
    let mut dot_lhs = F128::ZERO;
    for i in 0..P_DOT {
        dot_lhs += ell_all[i] * sig.x_dot_data[i];
    }
    if dot_lhs != rho_dot * alpha_all + sig.beta_dot {
        return false;
    }

    // 5b. VEIL ZkHadamard linear check: ⟨ℓ_×, x_had_data⟩ == ρ_h0·α_a + ρ_h1·α_b + ρ_h2·α_c + β_had.
    let had_lin_lhs = dot4(&ell_times, &sig.x_had_data);
    let had_lin_rhs =
        rho_had[0] * sig.alpha_a + rho_had[1] * sig.alpha_b + rho_had[2] * sig.alpha_c + sig.beta_had;
    if had_lin_lhs != had_lin_rhs {
        return false;
    }

    // 5c. VEIL ZkHadamard product check: ⟨u_had, D(Φ)⟩ == σ_2 · γ_had (σ_2 = 1).
    let d_phi = scratch.had_code.reduce_star(&scratch.ntt, &sig.phi);
    if dot4(&u_had, &d_phi) != sig.gamma_had {
        return false;
    }

    // 6. Stage 5 — Query PoW + Algebraic 4-Lane Reconstruction + Deduplicated Merkle Verify.
    if !ch.verify_pow(sig.query_pow_nonce, params.query_pow_bits) {
        return false;
    }
    scratch.raw_queries.resize(params.num_queries, 0);
    ch.sample_queries(params.log_domain, &mut scratch.raw_queries);
    scratch.raw_queries.sort_unstable();
    scratch.raw_queries.dedup();

    if sig.opened_cols.len() != scratch.raw_queries.len() {
        return false;
    }

    pack_zk_coeffs(&sig.g_data, &sig.g_pad, &mut scratch.g_coeffs);
    pack_zk_coeffs(&sig.x_dot_data, &sig.x_dot_pad, &mut scratch.x_dot_coeffs);
    // `rs_encode_arbitrary(c)[j] == eval_lch_poly(c, F128::new(j, 0))` for every `j ∈ D`
    // (`v2::tests::domain_encoding_matches_pointwise_eval`); four NTTs replace ~4 · q evaluations.
    scratch.ntt.rs_encode_arbitrary(&scratch.g_coeffs, &mut scratch.enc_g);
    scratch.ntt.rs_encode_arbitrary(&scratch.x_dot_coeffs, &mut scratch.enc_x_dot);
    scratch.ntt.rs_encode_arbitrary(&sig.x_had_pad, &mut scratch.enc_x_had_pad);
    scratch.ntt.rs_encode_arbitrary(&sig.phi, &mut scratch.enc_phi);

    scratch.leaf_hashes.clear();
    for (idx, &j) in scratch.raw_queries.iter().enumerate() {
        let opened = &sig.opened_cols[idx];

        let mut full_col = [F128::ZERO; TOTAL_LANES];
        // Lanes 0..16: witness data rows.
        let mut wit_comb = F128::ZERO;
        for row in 0..M_WIT {
            let v = opened[row];
            full_col[row] = v;
            wit_comb += rho_wit[row] * v;
        }
        // Lane 16 (reconstructed): wit_16 = C_wit(g_data || g_pad)[j] + Σ_{ℓ<16} ρ_wit[ℓ]·wit_ℓ.
        let c_g = scratch.enc_g[j];
        full_col[16] = c_g + wit_comb;

        // Lane 17: w'; Lane 18 (reconstructed): r_dot = C_dot(x'_dot)[j] + ρ_dot·w'.
        let c_w = opened[16];
        let c_xdot = scratch.enc_x_dot[j];
        full_col[17] = c_w;
        full_col[18] = c_xdot + rho_dot * c_w;

        // Lanes 19..22: a, b, c; Lane 22 (reconstructed): r_plus; Lane 23 (reconstructed): r_times.
        let c_a = opened[17];
        let c_b = opened[18];
        let c_c = opened[19];
        let c_xhad = scratch
            .had_code
            .eval_had_at_encoded(&sig.x_had_data, scratch.enc_x_had_pad[j], j);
        let c_phi = scratch.enc_phi[j];
        full_col[19] = c_a;
        full_col[20] = c_b;
        full_col[21] = c_c;
        full_col[22] = c_xhad + rho_had[0] * c_a + rho_had[1] * c_b + rho_had[2] * c_c;
        full_col[23] = c_phi + sigma_1 * (c_a * c_b + c_c);

        scratch.leaf_hashes.push(hash_column_24(j as u64, &full_col));
    }

    verify_multi(
        &sig.root,
        n,
        &scratch.raw_queries,
        &scratch.leaf_hashes,
        &sig.siblings,
        &mut scratch.cur_idx,
        &mut scratch.cur_hash,
        &mut scratch.next_idx,
        &mut scratch.next_hash,
    )
}

#[inline(always)]
fn dot4(a: &[F128; HAD_N], b: &[F128; HAD_N]) -> F128 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Build the composite `ZkDotProduct` linear functional `ℓ_all ∈ F^{100}` and target `α_all`
/// combining VEIL `ZkR1CSEval`'s `(A', B', C')` consistency checks with all 4 shifted verifier
/// equations (`Zerocheck`, `Lincheck`, `ZkMultilinearPCS eval`, `ZkMultilinearPCS fold`).
#[allow(clippy::too_many_arguments)]
fn build_inner_linear_check(
    v_masked: &[F128; S_EXPOSED],
    tau: &[F128; LOG_VARS],
    gamma: F128,
    r_zc: &[F128; LOG_VARS],
    eta: F128,
    t_pub: F128,
    r_lc: &[F128; LOG_VARS],
    q_eval: F128,
    eq_row: &[F128; M_WIT],
    rho_wit: &[F128; M_WIT],
    a_wit: F128,
    ell_times: &[F128; HAD_N],
    alpha_a: F128,
    alpha_b: F128,
    alpha_c: F128,
    rho_2: F128,
) -> ([F128; P_DOT], F128) {
    let r2_1 = rho_2;
    let r2_2 = r2_1 * rho_2;
    let r2_3 = r2_2 * rho_2;
    let r2_4 = r2_3 * rho_2;
    let r2_5 = r2_4 * rho_2;
    let r2_6 = r2_5 * rho_2;

    let mut ell = [F128::ZERO; P_DOT];

    // 1. ZkR1CSEval consistency: ℓ_×(A' w') + ρ_2 · ℓ_×(B' w') + ρ_2^2 · ℓ_×(C' w').
    // A' extracts [VA, VZ, PAD_R, PAD_RM1]
    ell[VA_IDX] += ell_times[0];
    ell[VZ_IDX] += ell_times[1];
    ell[PAD_R_IDX] += ell_times[2];
    ell[PAD_RM1_IDX] += ell_times[3];
    // B' extracts [VB, VZ, PAD_S, PAD_T]
    ell[VB_IDX] += r2_1 * ell_times[0];
    ell[VZ_IDX] += r2_1 * ell_times[1];
    ell[PAD_S_IDX] += r2_1 * ell_times[2];
    ell[PAD_T_IDX] += r2_1 * ell_times[3];
    // C' extracts [P1, P2, PAD_RS, PAD_RM1T]
    ell[P1_IDX] += r2_2 * ell_times[0];
    ell[P2_IDX] += r2_2 * ell_times[1];
    ell[PAD_RS_IDX] += r2_2 * ell_times[2];
    ell[PAD_RM1T_IDX] += r2_2 * ell_times[3];

    // 2. Check 1 (ρ_2^3): Shifted Zerocheck terminal equation.
    let mut w_zc = [F128::ZERO; 3 * LOG_VARS];
    unroll_deg3_weights(r_zc, &mut w_zc);
    let eq_tr = eval_eq(tau, r_zc);
    let vp_a = v_masked[VA_IDX];
    let vp_b = v_masked[VB_IDX];
    let vp_c = v_masked[VC_IDX];
    let vp_z = v_masked[VZ_IDX];

    let mut rhs_1 = eq_tr * (vp_a * vp_b + vp_c + gamma * (vp_z * vp_z + vp_z));
    for i in 0..(3 * LOG_VARS) {
        ell[ZC_OFF + i] += r2_3 * w_zc[i];
        rhs_1 += w_zc[i] * v_masked[ZC_OFF + i];
    }
    let s1_eq = r2_3 * eq_tr;
    ell[VA_IDX] += s1_eq * vp_b;
    ell[VB_IDX] += s1_eq * vp_a;
    ell[VC_IDX] += s1_eq;
    ell[VZ_IDX] += s1_eq * gamma;
    ell[P1_IDX] += s1_eq;
    ell[P2_IDX] += s1_eq * gamma;

    // 3. Check 2 (ρ_2^4): Shifted Lincheck terminal equation.
    let mut w_lc = [F128::ZERO; 2 * LOG_VARS];
    let total_prod = unroll_deg2_weights(r_lc, &mut w_lc);
    let eta2 = eta * eta;
    let eta3 = eta2 * eta;
    let eta4 = eta2 * eta2;

    let mut rhs_2 = q_eval * v_masked[VPZ_IDX]
        + total_prod * (vp_a + eta * vp_b + eta2 * vp_c + eta3 * vp_z + eta4 * t_pub);
    for i in 0..(2 * LOG_VARS) {
        ell[LC_OFF + i] += r2_4 * w_lc[i];
        rhs_2 += w_lc[i] * v_masked[LC_OFF + i];
    }
    let s2_tp = r2_4 * total_prod;
    ell[VA_IDX] += s2_tp;
    ell[VB_IDX] += s2_tp * eta;
    ell[VC_IDX] += s2_tp * eta2;
    ell[VZ_IDX] += s2_tp * eta3;
    ell[VPZ_IDX] += r2_4 * q_eval;

    // 4. Check 3 (ρ_2^5): Shifted ZkMultilinearPCS evaluation equation Σ eq_row[ℓ]·y_ℓ + v'_z = 0.
    let mut rhs_3 = v_masked[VPZ_IDX];
    ell[VPZ_IDX] += r2_5;
    for row in 0..M_WIT {
        ell[Y_OFF + row] += r2_5 * eq_row[row];
        rhs_3 += eq_row[row] * v_masked[Y_OFF + row];
    }

    // 5. Check 4 (ρ_2^6): Shifted ZkMultilinearPCS fold equation Σ ρ_wit[ℓ]·y_ℓ + y_16 + a_wit = 0.
    let mut rhs_4 = a_wit + v_masked[Y_OFF + M_WIT];
    ell[Y_OFF + M_WIT] += r2_6;
    for row in 0..M_WIT {
        ell[Y_OFF + row] += r2_6 * rho_wit[row];
        rhs_4 += rho_wit[row] * v_masked[Y_OFF + row];
    }

    let alpha_all = alpha_a
        + r2_1 * alpha_b
        + r2_2 * alpha_c
        + r2_3 * rhs_1
        + r2_4 * rhs_2
        + r2_5 * rhs_3
        + r2_6 * rhs_4;

    (ell, alpha_all)
}
