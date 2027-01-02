//! Honest-Verifier Zero-Knowledge (HVZK) mode + explicit Simulator for Ligerito PCS.
//!
//! # Construction (Zero Extra Proof Bytes, Zero Extra Commitments)
//!
//! In Ligerito, a polynomial `W` of size `m_0 · n_0` (`m_0 = 2^initial_dim`,
//! `n_0 = 2^initial_k`) over base field `T = GF(2^32)` is laid out row-major as
//! an `m_0 × n_0` matrix, each column is non-systematically RS-encoded to length
//! `4 m_0`, and the verifier queries `q = num_queries` (`148`) encoded rows `Q_0`
//! and folds columns by `ρ_0 ∈ U^{initial_k}` (`U = GF(2^128)`) into `v_1 ∈ U^{m_0}`.
//!
//! To achieve **Honest-Verifier Zero-Knowledge** without changing proof size or
//! the verifier, `ZkLayout` partitions the `m_0 × n_0` matrix into four regions:
//!
//! 1. **Row blinding (`R_row`)**: FIRST `q = num_queries` rows `0 .. q`, all columns.
//!    In Ligerito's additive FFT (Novel Polynomial Basis `{X_i}`), `deg(X_i) = i`, so
//!    `span{X_0, ..., X_{q-1}}` equals ALL polynomials of degree `< q`. Therefore, for
//!    ANY `q` distinct query points `Q_0`, the `q × q` evaluation matrix `(X_i(ω_j))`
//!    is **always invertible** (unlike high-index `X_i` which vanish on subspaces!),
//!    making the `q` opened rows `Enc(W)[Q_0, 0..data_cols]` **perfectly uniform**
//!    and independent of the private witness.
//! 2. **Public region**: rows `q .. q + public_rows`, cols `0 .. data_cols`
//!    (public statement/header data; evaluation claims are restricted to this region
//!    so `eval_rounds` never reads private witness coordinates).
//! 3. **Private witness region**: rows `q + public_rows .. m_0`, cols `0 .. data_cols`
//!    (`87.5%` capacity at `n_0 = 64`: `909,160` `u32`s at `2^20`, `14,671,744` `u32`s at `2^24`).
//! 4. **Column blinding (`R_col`)**: ALL rows `0 .. m_0`, last `blinding_cols = 8` columns.
//!    Over `GF(2^128) / GF(2^32)` (extension degree 4), the 8-to-4 `GF(2^32)`-linear
//!    folding map `e_mask = eq(ρ_0, data_cols..n_0)` is surjective with probability
//!    `≥ 1 - 2^{-128}`:
//!    - 4 coordinates bijectively mask every entry of `v_1 = partial_eval(W, ρ_0)` to
//!      uniform over `GF(2^128)`, hiding `cm_1..cm_L`, all sumcheck rounds, and `yr`;
//!    - 4 coordinates in `ker(e_mask)` remain completely unconstrained by `v_1`, giving
//!      every unopened Merkle leaf of `cm_0` 128 bits of fresh entropy (ROM hiding).
//!
//! Consequently, [`simulate_zk_with_evaluations`] generates verifying proofs given
//! **only** the public region and public claims (zero private witness) whose opened
//! field elements have the exact same probability distribution as real proofs.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::{
    eval_proof::EvalClaim,
    transcript::Transcript,
    verifier::verify_with_evaluations,
    FinalizedLigeritoProof, LigeritoError, Result, VerifierConfig,
};
use binary_fields::BinaryFieldElement;

#[cfg(feature = "prover")]
use crate::{prover::prove_with_evaluations, ProverConfig};
#[cfg(feature = "prover")]
use rand::{RngCore, SeedableRng};

/// Default number of blinding columns per row for `GF(2^32) → GF(2^128)` (2 × ext_degree = 8).
/// 4 columns surjectively blind `v_1 ∈ GF(2^128)` (`P[rank < 4] ≤ 2^{-128}`), and 4 columns in
/// `ker(e_mask)` provide 128 bits of independent entropy per unopened Merkle leaf in the ROM.
pub const DEFAULT_ZK_BLINDING_COLS: usize = 8;

/// Partition of a Ligerito `m_0 × n_0` polynomial matrix for HVZK proofs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZkLayout {
    pub m0: usize,
    pub n0: usize,
    pub public_rows: usize,
    pub blinding_rows: usize,
    pub blinding_cols: usize,
}

impl ZkLayout {
    /// Build a validated HVZK layout for `config` with `public_rows` rows reserved for public
    /// metadata / evaluation claims.
    pub fn for_config(config: &VerifierConfig, public_rows: usize) -> Result<Self> {
        Self::for_config_with_grind(config, public_rows, 0)
    }

    /// Build a validated HVZK layout for `config` assuming `grind_bits` of per-phase
    /// Fiat-Shamir query grinding.
    pub fn for_config_with_grind(
        config: &VerifierConfig,
        public_rows: usize,
        grind_bits: u32,
    ) -> Result<Self> {
        if !config.is_well_formed_with_grind(grind_bits) {
            return Err(LigeritoError::InvalidProof);
        }
        let m0 = 1usize << config.initial_dim;
        let n0 = 1usize << config.initial_k;
        let blinding_rows = config.num_queries;
        let blinding_cols = DEFAULT_ZK_BLINDING_COLS;

        if n0 <= blinding_cols || m0 <= public_rows + blinding_rows {
            return Err(LigeritoError::InvalidProof);
        }

        Ok(Self {
            m0,
            n0,
            public_rows,
            blinding_rows,
            blinding_cols,
        })
    }

    /// Number of non-blinding data columns per row (`n0 - blinding_cols`).
    #[inline]
    pub const fn data_cols(&self) -> usize {
        self.n0 - self.blinding_cols
    }

    /// Number of private witness rows (`m0 - public_rows - blinding_rows`).
    #[inline]
    pub const fn private_rows(&self) -> usize {
        self.m0 - self.public_rows - self.blinding_rows
    }

    /// Total number of field elements available in the public region.
    #[inline]
    pub const fn public_capacity(&self) -> usize {
        self.public_rows * self.data_cols()
    }

    /// Total number of field elements available in the private witness region.
    #[inline]
    pub const fn private_capacity(&self) -> usize {
        self.private_rows() * self.data_cols()
    }

    /// Total polynomial size (`m0 * n0`).
    #[inline]
    pub const fn poly_len(&self) -> usize {
        self.m0 * self.n0
    }

    /// Map a linear public slot `slot < public_capacity()` to its polynomial index
    /// (rows `blinding_rows .. blinding_rows + public_rows`, cols `0 .. data_cols`).
    #[inline]
    pub const fn public_index(&self, slot: usize) -> usize {
        let row = self.blinding_rows + slot / self.data_cols();
        let col = slot % self.data_cols();
        row * self.n0 + col
    }

    /// Map a linear private slot `slot < private_capacity()` to its polynomial index
    /// (rows `blinding_rows + public_rows .. m0`, cols `0 .. data_cols`).
    #[inline]
    pub const fn private_index(&self, slot: usize) -> usize {
        let row = self.blinding_rows + self.public_rows + slot / self.data_cols();
        let col = slot % self.data_cols();
        row * self.n0 + col
    }

    /// Returns `true` iff `poly_index` lies strictly inside the public region
    /// (`blinding_rows <= row < blinding_rows + public_rows && col < data_cols()`),
    /// so opening it leaks zero private witness bits.
    #[inline]
    pub const fn is_public_index(&self, poly_index: usize) -> bool {
        let row = poly_index / self.n0;
        let col = poly_index % self.n0;
        row >= self.blinding_rows
            && row < self.blinding_rows + self.public_rows
            && col < self.data_cols()
    }

    /// Fraction of the matrix dedicated to blinding (`(poly_len - data_slots) / poly_len`).
    pub fn blinding_overhead_pct(&self) -> f64 {
        let data = self.public_capacity() + self.private_capacity();
        100.0 * (1.0 - (data as f64) / (self.poly_len() as f64))
    }
}

#[cfg(feature = "prover")]
#[inline]
fn random_field_elem<T: BinaryFieldElement>(rng: &mut impl RngCore) -> T {
    if T::BIT_WIDTH <= 32 {
        T::from_uniform_u128(rng.next_u32() as u128)
    } else if T::BIT_WIDTH <= 64 {
        T::from_uniform_u128(rng.next_u64() as u128)
    } else {
        let lo = rng.next_u64() as u128;
        let hi = rng.next_u64() as u128;
        T::from_uniform_u128(lo | (hi << 64))
    }
}

/// Pack `public_data` + `private_witness` into a full `m0 * n0` HVZK-blinded polynomial.
///
/// Every blinding column (`col >= data_cols`) across ALL rows and every blinding row
/// (`row < blinding_rows`) across ALL columns is filled with uniform randomness derived from
/// a single 32-byte seed drawn from `rng` (expanded via ChaCha20).
#[cfg(feature = "prover")]
pub fn pack_zk_poly<T: BinaryFieldElement>(
    layout: &ZkLayout,
    public_data: &[T],
    private_witness: &[T],
    rng: &mut impl RngCore,
) -> Result<Vec<T>> {
    if public_data.len() > layout.public_capacity() || private_witness.len() > layout.private_capacity() {
        return Err(LigeritoError::InvalidProof);
    }

    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let mut prng = rand_chacha::ChaCha20Rng::from_seed(seed);
    for b in &mut seed {
        // SAFETY: zeroize temporary seed bytes on the stack without compiler elision.
        unsafe { core::ptr::write_volatile(b, 0) };
    }

    let mut poly = vec![T::zero(); layout.poly_len()];
    let data_cols = layout.data_cols();
    let n0 = layout.n0;
    let row_blind_len = layout.blinding_rows * n0;

    // 1. Fill row blinding (ALL columns of the FIRST `blinding_rows = q` rows: deg < q basis!)
    for elem in &mut poly[..row_blind_len] {
        *elem = random_field_elem::<T>(&mut prng);
    }

    // 2. Copy public data row-by-row into rows `blinding_rows .. blinding_rows + public_rows`, cols `0..data_cols`
    if data_cols > 0 {
        for (row_offset, chunk) in public_data.chunks(data_cols).enumerate() {
            let base = (layout.blinding_rows + row_offset) * n0;
            poly[base..base + chunk.len()].copy_from_slice(chunk);
        }

        // 3. Copy private witness row-by-row into rows `blinding_rows + public_rows .. m0`, cols `0..data_cols`
        let priv_start_row = layout.blinding_rows + layout.public_rows;
        for (row_offset, chunk) in private_witness.chunks(data_cols).enumerate() {
            let base = (priv_start_row + row_offset) * n0;
            poly[base..base + chunk.len()].copy_from_slice(chunk);
        }
    }

    // 4. Fill column blinding (last `blinding_cols` columns of EVERY remaining row)
    let blind_end = data_cols + layout.blinding_cols;
    for row in poly[row_blind_len..].chunks_exact_mut(n0) {
        for elem in &mut row[data_cols..blind_end] {
            *elem = random_field_elem::<T>(&mut prng);
        }
    }

    Ok(poly)
}

/// Generate a true Honest-Verifier Zero-Knowledge Ligerito proof for `public_data` +
/// `private_witness` with public evaluation `claims`.
///
/// Rejects any claim targeting a private witness coordinate so `eval_rounds` never touches
/// private rows.
#[cfg(feature = "prover")]
pub fn prove_zk_with_evaluations<T, U, F>(
    config: &ProverConfig<T, U>,
    layout: &ZkLayout,
    public_data: &[T],
    private_witness: &[T],
    claims: &[EvalClaim<T>],
    fs: F,
    rng: &mut impl RngCore,
) -> Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    F: Transcript,
{
    if claims.iter().any(|c| !layout.is_public_index(c.index)) {
        return Err(LigeritoError::InvalidProof);
    }
    let poly = pack_zk_poly(layout, public_data, private_witness, rng)?;
    prove_with_evaluations(config, &poly, claims, fs)
}

/// Verify an HVZK Ligerito proof, ensuring all evaluation claims lie in the public region.
pub fn verify_zk_with_evaluations<T, U, F>(
    config: &VerifierConfig,
    layout: &ZkLayout,
    proof: &FinalizedLigeritoProof<T, U>,
    claims: &[EvalClaim<T>],
    fs: F,
) -> Result<bool>
where
    T: BinaryFieldElement + Send + Sync,
    U: BinaryFieldElement + Send + Sync + From<T> + 'static,
    F: Transcript,
{
    if claims.iter().any(|c| !layout.is_public_index(c.index)) {
        return Ok(false);
    }
    verify_with_evaluations(config, proof, claims, fs)
}

/// Explicit Honest-Verifier Zero-Knowledge **Simulator**.
///
/// Given **ONLY** the public region data and public claims (ZERO private witness!), constructs
/// a dummy all-zero private region + fresh CSPRNG blinding and produces a valid proof whose
/// revealed field elements (`opened_rows`, `eval_rounds`, `sumcheck_transcript`, `yr`, recursive
/// openings) have the **exact same distribution** as a real proof on any private witness.
#[cfg(feature = "prover")]
pub fn simulate_zk_with_evaluations<T, U, F>(
    config: &ProverConfig<T, U>,
    layout: &ZkLayout,
    public_data: &[T],
    claims: &[EvalClaim<T>],
    fs: F,
    rng: &mut impl RngCore,
) -> Result<FinalizedLigeritoProof<T, U>>
where
    T: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static,
    U: BinaryFieldElement + Send + Sync + From<T> + bytemuck::Pod + 'static,
    F: Transcript,
{
    prove_zk_with_evaluations(config, layout, public_data, &[], claims, fs, rng)
}

#[cfg(all(test, feature = "std", feature = "prover"))]
mod tests {
    use super::*;
    use crate::{
        hardcoded_config_16, hardcoded_config_16_verifier, hardcoded_config_20,
        hardcoded_config_20_verifier, FiatShamir,
    };
    use ligerito_binary_fields::{BinaryElem128, BinaryElem32};
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;
    use std::marker::PhantomData;

    #[test]
    fn test_zk_prove_verify_and_simulate_16() {
        let pcfg = hardcoded_config_16(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let vcfg = hardcoded_config_16_verifier();
        let layout = ZkLayout::for_config(&vcfg, 4).unwrap();
        assert_eq!(layout.data_cols(), 8);
        assert_eq!(layout.public_capacity(), 32);

        let public_data: Vec<BinaryElem32> = (0..16).map(|i| BinaryElem32::from(0x1337_0000 + i)).collect();
        let secret_witness: Vec<BinaryElem32> = (0..10_000)
            .map(|i| BinaryElem32::from(0xDEAD_0000u32.wrapping_add(i * 7919)))
            .collect();
        let claims: Vec<EvalClaim<BinaryElem32>> = (0..8)
            .map(|slot| EvalClaim {
                index: layout.public_index(slot),
                value: public_data[slot],
            })
            .collect();

        let mut rng_real = ChaCha20Rng::from_seed([0x11u8; 32]);
        let real_proof = prove_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &secret_witness,
            &claims,
            FiatShamir::new_blake3(),
            &mut rng_real,
        )
        .unwrap();
        assert!(verify_zk_with_evaluations(
            &vcfg,
            &layout,
            &real_proof,
            &claims,
            FiatShamir::new_blake3()
        )
        .unwrap());

        // Explicit HVZK Simulator — receives ZERO secret witness!
        let mut rng_sim = ChaCha20Rng::from_seed([0x22u8; 32]);
        let sim_proof = simulate_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &claims,
            FiatShamir::new_blake3(),
            &mut rng_sim,
        )
        .unwrap();
        assert!(verify_zk_with_evaluations(
            &vcfg,
            &layout,
            &sim_proof,
            &claims,
            FiatShamir::new_blake3()
        )
        .unwrap());

        // Same witness with different randomness must produce completely different commitments/transcripts
        let mut rng_real2 = ChaCha20Rng::from_seed([0x33u8; 32]);
        let real_proof2 = prove_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &secret_witness,
            &claims,
            FiatShamir::new_blake3(),
            &mut rng_real2,
        )
        .unwrap();
        assert_ne!(
            real_proof.initial_ligero_cm.root.root,
            real_proof2.initial_ligero_cm.root.root
        );
        assert_ne!(
            real_proof.final_ligero_proof.yr[0],
            real_proof2.final_ligero_proof.yr[0]
        );
    }

    #[test]
    fn test_zk_rejects_private_claim_and_tampering() {
        let pcfg = hardcoded_config_16(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let vcfg = hardcoded_config_16_verifier();
        let layout = ZkLayout::for_config(&vcfg, 2).unwrap();

        let public_data = vec![BinaryElem32::from(42); 4];
        let secret_witness = vec![BinaryElem32::from(99); 100];

        // Attempting to open a private index must be rejected by both prover and verifier
        let private_claim = [EvalClaim {
            index: layout.private_index(0),
            value: secret_witness[0],
        }];
        let mut rng = ChaCha20Rng::from_seed([0x44u8; 32]);
        assert!(prove_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &secret_witness,
            &private_claim,
            FiatShamir::new_blake3(),
            &mut rng,
        )
        .is_err());

        // Public claim tamper test
        let claims = [EvalClaim {
            index: layout.public_index(0),
            value: public_data[0],
        }];
        let proof = prove_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &secret_witness,
            &claims,
            FiatShamir::new_blake3(),
            &mut rng,
        )
        .unwrap();
        let bad_claims = [EvalClaim {
            index: layout.public_index(0),
            value: public_data[0].add(&BinaryElem32::one()),
        }];
        assert!(!verify_zk_with_evaluations(
            &vcfg,
            &layout,
            &proof,
            &bad_claims,
            FiatShamir::new_blake3()
        )
        .unwrap());
    }

    #[test]
    fn test_zk_20_real_vs_simulated_indistinguishability() {
        let pcfg = hardcoded_config_20(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let vcfg = hardcoded_config_20_verifier();
        let layout = ZkLayout::for_config(&vcfg, 1).unwrap();
        // 56/64 cols * (16384 - 1 - 148) rows = 909,160 private u32 elements (~86.7% capacity)
        assert!(layout.private_capacity() > 900_000);

        let public_data = vec![BinaryElem32::from(0xCAFE_BABEu32); 8];
        // Extreme biased witness (all 0x0000_0001) — without HVZK, opened rows & yr would be heavily biased!
        let biased_secret = vec![BinaryElem32::from(1u32); layout.private_capacity()];
        let claims = [EvalClaim {
            index: layout.public_index(0),
            value: public_data[0],
        }];

        let mut rng_real = ChaCha20Rng::from_seed([0xAAu8; 32]);
        let real = prove_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &biased_secret,
            &claims,
            FiatShamir::new_blake3(),
            &mut rng_real,
        )
        .unwrap();
        assert!(verify_zk_with_evaluations(&vcfg, &layout, &real, &claims, FiatShamir::new_blake3()).unwrap());

        let mut rng_sim = ChaCha20Rng::from_seed([0xBBu8; 32]);
        let sim = simulate_zk_with_evaluations(
            &pcfg,
            &layout,
            &public_data,
            &claims,
            FiatShamir::new_blake3(),
            &mut rng_sim,
        )
        .unwrap();
        assert!(verify_zk_with_evaluations(&vcfg, &layout, &sim, &claims, FiatShamir::new_blake3()).unwrap());

        // Check bit balance of opened_rows and final yr in BOTH real (biased all-1s witness!) and simulated proofs.
        // Uniform random words have 50.0% ones; biased non-ZK witness would skew wildly.
        let ones_ratio = |p: &FinalizedLigeritoProof<BinaryElem32, BinaryElem128>| -> (f64, f64) {
            let row_ones: u64 = p
                .initial_ligero_proof
                .opened_rows
                .iter()
                .flat_map(|r| r.iter())
                .map(|e| e.poly().value().count_ones() as u64)
                .sum();
            let row_bits = (p.initial_ligero_proof.opened_rows.len()
                * p.initial_ligero_proof.opened_rows[0].len()
                * 32) as f64;
            let yr_ones: u64 = p
                .final_ligero_proof
                .yr
                .iter()
                .map(|e| e.poly().value().count_ones() as u64)
                .sum();
            let yr_bits = (p.final_ligero_proof.yr.len() * 128) as f64;
            (row_ones as f64 / row_bits, yr_ones as f64 / yr_bits)
        };

        let (real_row_r, real_yr_r) = ones_ratio(&real);
        let (sim_row_r, sim_yr_r) = ones_ratio(&sim);
        println!(
            "2^20 HVZK bit-balance: real=(rows:{real_row_r:.4}, yr:{real_yr_r:.4}) sim=(rows:{sim_row_r:.4}, yr:{sim_yr_r:.4})"
        );
        assert!((real_row_r - 0.5).abs() < 0.02);
        assert!((real_yr_r - 0.5).abs() < 0.02);
        assert!((sim_row_r - 0.5).abs() < 0.02);
        assert!((sim_yr_r - 0.5).abs() < 0.02);
    }

    #[test]
    fn test_post_commit_linear_claims_soundness_and_forgery_rejection() {
        use crate::{
            prove_with_post_commit_linear_claims, verify_with_post_commit_linear_claims, LinearClaim,
        };
        use rand::{rngs::StdRng, SeedableRng};
        use std::marker::PhantomData;

        let cfg = hardcoded_config_16(PhantomData::<BinaryElem32>, PhantomData::<BinaryElem128>);
        let vcfg = hardcoded_config_16_verifier();
        let layout = ZkLayout::for_config(&vcfg, 4).unwrap();
        let pub_data: Vec<BinaryElem32> = (0..16u32).map(|i| BinaryElem32::from(i + 1)).collect();
        let priv_data: Vec<BinaryElem32> = (0..256u32)
            .map(|i| BinaryElem32::from(i.wrapping_mul(0x9e3779b9) ^ 0x12345678))
            .collect();
        let mut rng = StdRng::seed_from_u64(42);
        let poly = pack_zk_poly(&layout, &pub_data, &priv_data, &mut rng).unwrap();

        let (proof, claimed_val) = prove_with_post_commit_linear_claims(
            &cfg,
            &poly,
            FiatShamir::new_blake3(),
            |fs, cm0_root| {
                fs.absorb_bytes(b"test-linear-binding", cm0_root);
                let weights: Vec<(usize, BinaryElem128)> = (0..256)
                    .map(|i| (layout.private_index(i), fs.get_challenge::<BinaryElem128>()))
                    .collect();
                let mut val = BinaryElem128::zero();
                for &(idx, w) in &weights {
                    val = val.add(&w.mul(&BinaryElem128::from(poly[idx])));
                }
                Ok((vec![LinearClaim::sparse(weights, val)], val))
            },
        )
        .unwrap();

        // Honest verification MUST pass!
        let ok = verify_with_post_commit_linear_claims(
            &vcfg,
            &proof,
            FiatShamir::new_blake3(),
            |fs, cm0_root| {
                fs.absorb_bytes(b"test-linear-binding", cm0_root);
                let weights: Vec<(usize, BinaryElem128)> = (0..256)
                    .map(|i| (layout.private_index(i), fs.get_challenge::<BinaryElem128>()))
                    .collect();
                Some(vec![LinearClaim::sparse(weights, claimed_val)])
            },
        )
        .unwrap();
        assert!(ok, "honest post-commit linear claim must verify");

        // 1-bit tampered claim value MUST FAIL!
        let forged_val = claimed_val.add(&BinaryElem128::one());
        let bad = verify_with_post_commit_linear_claims(
            &vcfg,
            &proof,
            FiatShamir::new_blake3(),
            |fs, cm0_root| {
                fs.absorb_bytes(b"test-linear-binding", cm0_root);
                let weights: Vec<(usize, BinaryElem128)> = (0..256)
                    .map(|i| (layout.private_index(i), fs.get_challenge::<BinaryElem128>()))
                    .collect();
                Some(vec![LinearClaim::sparse(weights, forged_val)])
            },
        )
        .unwrap();
        assert!(!bad, "forged linear claim evaluation MUST be rejected");
    }
}
