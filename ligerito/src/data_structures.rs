#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use binary_fields::BinaryFieldElement;
use merkle_tree::{BatchedMerkleProof, CompleteMerkleTree, MerkleRoot};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "prover")]
use reed_solomon::ReedSolomon;

/// Prover configuration (only with prover feature)
#[cfg(feature = "prover")]
pub struct ProverConfig<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub recursive_steps: usize,
    pub initial_dims: (usize, usize),
    pub dims: Vec<(usize, usize)>,
    pub initial_k: usize,
    pub ks: Vec<usize>,
    pub initial_reed_solomon: ReedSolomon<T>,
    pub reed_solomon_codes: Vec<ReedSolomon<U>>,
    /// Number of query rows to open (security parameter |S|)
    ///
    /// This determines the soundness of the proof system. The minimum value is 148
    /// for 100-bit security when using Reed-Solomon codes with rate ρ=1/4 and ℓ≤8.
    ///
    /// Higher values provide more security:
    /// - 148: 100-bit security (minimum recommended)
    /// - 256: ~170-bit security
    /// - 512: ~340-bit security
    ///
    /// Note: If using RAA codes for G₁ (future WASM optimization), this would need
    /// to be 1060 for round 1 due to RAA's worse distance (0.19 vs 0.25).
    ///
    /// GPU backends can handle larger values efficiently, while increasing proof size
    /// linearly with the number of queries.
    pub num_queries: usize,
}

#[cfg(feature = "prover")]
impl<T: BinaryFieldElement, U: BinaryFieldElement> ProverConfig<T, U> {
    /// Validate configuration parameters with optional per-phase Fiat-Shamir grinding.
    pub fn validate_with_grind(&self, grind_bits: u32) -> crate::Result<()> {
        let m0 = self.initial_dims.0;
        let blk0 = self.initial_reed_solomon.block_length();
        if m0 == 0 || !m0.is_power_of_two() || blk0 == 0 || blk0 % m0 != 0 {
            #[cfg(feature = "std")]
            return Err(crate::LigeritoError::InvalidConfig(
                "invalid initial_reed_solomon dimensions".into(),
            ));
            #[cfg(not(feature = "std"))]
            return Err(crate::LigeritoError::InvalidConfig);
        }
        let inv_rate = blk0 / m0;
        if !inv_rate.is_power_of_two() || inv_rate < 2 {
            #[cfg(feature = "std")]
            return Err(crate::LigeritoError::InvalidConfig(format!(
                "Reed-Solomon inv_rate must be a power of two >= 2, got {inv_rate}"
            )));
            #[cfg(not(feature = "std"))]
            return Err(crate::LigeritoError::InvalidConfig);
        }
        let log_inv_rate = inv_rate.trailing_zeros() as usize;
        if grind_bits > crate::security::MAX_GRIND_BITS {
            #[cfg(feature = "std")]
            return Err(crate::LigeritoError::InvalidConfig(format!(
                "grind_bits must be <= {}, got {grind_bits}",
                crate::security::MAX_GRIND_BITS
            )));
            #[cfg(not(feature = "std"))]
            return Err(crate::LigeritoError::InvalidConfig);
        }
        #[cfg(feature = "std")]
        let required =
            crate::security::queries_for_bits_udr_grinded(log_inv_rate, 100.0, grind_bits)
                .unwrap_or(usize::MAX);
        #[cfg(not(feature = "std"))]
        let required = if grind_bits == 0 {
            crate::security::queries_for_100_bits(log_inv_rate).unwrap_or(usize::MAX)
        } else {
            1
        };
        if self.num_queries < required {
            #[cfg(feature = "std")]
            return Err(crate::LigeritoError::InvalidConfig(format!(
                "num_queries must be >= {required} for 100-bit security at rate 1/{inv_rate} with {grind_bits}-bit grind, got {}",
                self.num_queries
            )));
            #[cfg(not(feature = "std"))]
            return Err(crate::LigeritoError::InvalidConfig);
        }
        // the encoded initial matrix holds 2^(n + log_inv_rate) elements
        let log_size = self.initial_dims.0.trailing_zeros() as usize + self.initial_k;
        if log_size + log_inv_rate >= usize::BITS as usize {
            #[cfg(feature = "std")]
            return Err(crate::LigeritoError::InvalidConfig(format!(
                "2^{log_size} polynomial is too large for a {}-bit target",
                usize::BITS
            )));
            #[cfg(not(feature = "std"))]
            return Err(crate::LigeritoError::InvalidConfig);
        }
        let shape_ok = self.initial_dims.1 == 1 << self.initial_k
            && self.recursive_steps >= 1
            && self.dims.len() == self.recursive_steps
            && self.ks.len() == self.recursive_steps
            && self.reed_solomon_codes.len() == self.recursive_steps
            && self.initial_reed_solomon.message_length() == self.initial_dims.0
            && self.initial_reed_solomon.block_length() == self.initial_dims.0 << log_inv_rate
            && self.verifier_config().is_well_formed_with_grind(grind_bits)
            && self
                .dims
                .iter()
                .zip(&self.ks)
                .zip(&self.reed_solomon_codes)
                .all(|((&(m, n), &k), rs)| {
                    n == 1 << k
                        && rs.message_length() == m
                        && rs.block_length() == m << log_inv_rate
                        && m.is_power_of_two()
                });
        if !shape_ok {
            #[cfg(feature = "std")]
            return Err(crate::LigeritoError::InvalidConfig(
                "inconsistent dims / ks / reed-solomon codes".into(),
            ));
            #[cfg(not(feature = "std"))]
            return Err(crate::LigeritoError::InvalidConfig);
        }
        Ok(())
    }

    /// Validate configuration parameters
    pub fn validate(&self) -> crate::Result<()> {
        self.validate_with_grind(0)
    }

    /// The verifier configuration matching this prover configuration.
    pub fn verifier_config(&self) -> VerifierConfig {
        let log_inv_rate = if self.initial_dims.0 > 0 {
            (self.initial_reed_solomon.block_length() / self.initial_dims.0).trailing_zeros()
                as usize
        } else {
            crate::security::LOG_INV_RATE
        };
        VerifierConfig {
            recursive_steps: self.recursive_steps,
            initial_dim: self.initial_dims.0.trailing_zeros() as usize,
            log_dims: self
                .dims
                .iter()
                .map(|&(m, _)| m.trailing_zeros() as usize)
                .collect(),
            initial_k: self.initial_k,
            ks: self.ks.clone(),
            num_queries: self.num_queries,
            log_inv_rate,
        }
    }
}

/// Verifier configuration
#[derive(Clone, Debug)]
pub struct VerifierConfig {
    pub recursive_steps: usize,
    pub initial_dim: usize,
    pub log_dims: Vec<usize>,
    pub initial_k: usize,
    pub ks: Vec<usize>,
    /// Number of query rows (must match prover)
    pub num_queries: usize,
    /// `log2(1/ρ)` Reed-Solomon blowup factor (default `2` = rate `1/4`).
    pub log_inv_rate: usize,
}

impl VerifierConfig {
    /// Log₂ of the committed polynomial size: initial_dim + initial_k.
    /// This is the number of sumcheck rounds needed for evaluation proofs.
    pub fn poly_log_size(&self) -> usize {
        self.initial_dim + self.initial_k
    }

    /// Per-level soundness accounting (see [`crate::security`]).
    #[cfg(feature = "std")]
    pub fn security_report(&self) -> crate::security::SecurityReport {
        crate::security::analyze(self)
    }

    /// Validate structural shape (dimensions chain, valid rate, no usize overflow)
    /// without enforcing a minimum query count (used by [`crate::security::admit`]).
    pub fn is_shape_valid(&self) -> bool {
        self.recursive_steps >= 1
            && self.log_inv_rate >= 1
            && self.log_inv_rate <= 8
            && self.num_queries >= 1
            && self.log_dims.len() == self.recursive_steps
            && self.ks.len() == self.recursive_steps
            && self.poly_log_size() + self.log_inv_rate < usize::BITS as usize
            && (0..self.recursive_steps).all(|i| {
                let prev = if i == 0 {
                    self.initial_dim
                } else {
                    self.log_dims[i - 1]
                };
                prev == self.log_dims[i] + self.ks[i]
            })
    }

    /// Check shape AND the 100-bit row-test query bound with `grind_bits` of grinding.
    pub fn is_well_formed_with_grind(&self, grind_bits: u32) -> bool {
        if grind_bits > crate::security::MAX_GRIND_BITS || !self.is_shape_valid() {
            return false;
        }
        #[cfg(feature = "std")]
        {
            crate::security::queries_for_bits_udr_grinded(self.log_inv_rate, 100.0, grind_bits)
                .is_some_and(|q| self.num_queries >= q)
        }
        #[cfg(not(feature = "std"))]
        {
            if grind_bits == 0 {
                crate::security::queries_for_100_bits(self.log_inv_rate)
                    .is_some_and(|q| self.num_queries >= q)
            } else {
                true
            }
        }
    }

    /// Dimensions chain correctly (each round's message length equals the
    /// previous round's folded length) and `num_queries` meets the 100-bit
    /// row-test bound for the code rate (see [`crate::security`]).
    pub fn is_well_formed(&self) -> bool {
        self.is_well_formed_with_grind(0)
    }

    /// Bind the public parameters into the Fiat-Shamir transcript.
    pub(crate) fn absorb_into(&self, fs: &mut impl crate::transcript::Transcript) {
        let mut header = Vec::with_capacity(4 * (4 + 2 * self.recursive_steps));
        for v in [
            self.initial_dim,
            self.initial_k,
            self.recursive_steps,
            self.num_queries,
        ]
        .into_iter()
        .chain(self.log_dims.iter().copied())
        .chain(self.ks.iter().copied())
        {
            header.extend_from_slice(&(v as u32).to_le_bytes());
        }
        fs.absorb_bytes(b"ligerito-v1-config", &header);
        if self.log_inv_rate != crate::security::LOG_INV_RATE {
            fs.absorb_bytes(b"ligerito-v1-rate", &(self.log_inv_rate as u32).to_le_bytes());
        }
    }
}

/// Recursive Ligero witness (prover side only)
///
/// The encoded matrix is stored column-major in one buffer: column `c` is
/// `cols[c * num_rows .. (c + 1) * num_rows]`. Rows (the Merkle leaves) are
/// gathered on demand. Build with `ligero::ligero_commit` or
/// `RecursiveLigeroWitness::from_columns`.
#[cfg(feature = "prover")]
pub struct RecursiveLigeroWitness<T: BinaryFieldElement> {
    pub(crate) cols: Vec<T>,
    pub(crate) num_rows: usize,
    pub(crate) num_cols: usize,
    pub tree: CompleteMerkleTree,
}

#[cfg(feature = "prover")]
impl<T: BinaryFieldElement> RecursiveLigeroWitness<T> {
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Row `i` of the encoded matrix (a Merkle leaf).
    pub fn row(&self, i: usize) -> Vec<T> {
        (0..self.num_cols)
            .map(|c| self.cols[c * self.num_rows + i])
            .collect()
    }
}

/// Recursive Ligero commitment
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct RecursiveLigeroCommitment {
    pub root: MerkleRoot,
}

impl RecursiveLigeroCommitment {
    pub fn size_of(&self) -> usize {
        self.root.size_of()
    }
}

/// Recursive Ligero proof
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct RecursiveLigeroProof<T: BinaryFieldElement> {
    pub opened_rows: Vec<Vec<T>>,
    pub merkle_proof: BatchedMerkleProof,
}

impl<T: BinaryFieldElement> RecursiveLigeroProof<T> {
    pub fn size_of(&self) -> usize {
        self.opened_rows
            .iter()
            .map(|row| row.len() * core::mem::size_of::<T>())
            .sum::<usize>()
            + self.merkle_proof.size_of()
    }
}

/// Final Ligero proof
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct FinalLigeroProof<T: BinaryFieldElement> {
    pub yr: Vec<T>,
    pub opened_rows: Vec<Vec<T>>,
    pub merkle_proof: BatchedMerkleProof,
}

impl<T: BinaryFieldElement> FinalLigeroProof<T> {
    pub fn size_of(&self) -> usize {
        self.yr.len() * core::mem::size_of::<T>()
            + self
                .opened_rows
                .iter()
                .map(|row| row.len() * core::mem::size_of::<T>())
                .sum::<usize>()
            + self.merkle_proof.size_of()
    }
}

/// Sumcheck transcript
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct SumcheckTranscript<T: BinaryFieldElement> {
    pub transcript: Vec<(T, T, T)>, // Quadratic polynomial coefficients
}

impl<T: BinaryFieldElement> SumcheckTranscript<T> {
    pub fn size_of(&self) -> usize {
        self.transcript.len() * 3 * core::mem::size_of::<T>()
    }
}

/// Complete Ligerito proof (builder pattern)
pub struct LigeritoProof<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub initial_ligero_cm: Option<RecursiveLigeroCommitment>,
    pub initial_ligero_proof: Option<RecursiveLigeroProof<T>>,
    pub recursive_commitments: Vec<RecursiveLigeroCommitment>,
    pub recursive_proofs: Vec<RecursiveLigeroProof<U>>,
    pub final_ligero_proof: Option<FinalLigeroProof<U>>,
    pub sumcheck_transcript: Option<SumcheckTranscript<U>>,
}

impl<T: BinaryFieldElement, U: BinaryFieldElement> Default for LigeritoProof<T, U> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: BinaryFieldElement, U: BinaryFieldElement> LigeritoProof<T, U> {
    pub fn new() -> Self {
        Self {
            initial_ligero_cm: None,
            initial_ligero_proof: None,
            recursive_commitments: Vec::new(),
            recursive_proofs: Vec::new(),
            final_ligero_proof: None,
            sumcheck_transcript: None,
        }
    }
}

/// Finalized Ligerito proof
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct FinalizedLigeritoProof<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub initial_ligero_cm: RecursiveLigeroCommitment,
    pub initial_ligero_proof: RecursiveLigeroProof<T>,
    pub recursive_commitments: Vec<RecursiveLigeroCommitment>,
    pub recursive_proofs: Vec<RecursiveLigeroProof<U>>,
    pub final_ligero_proof: FinalLigeroProof<U>,
    pub sumcheck_transcript: SumcheckTranscript<U>,
    /// Evaluation sumcheck rounds proving P(z_k) = v_k at specific positions.
    /// Empty when no evaluation claims are made (backwards compatible).
    #[cfg_attr(feature = "serde", serde(default))]
    pub eval_rounds: Vec<crate::eval_proof::EvalSumcheckRound<U>>,
}

impl<T: BinaryFieldElement, U: BinaryFieldElement> FinalizedLigeritoProof<T, U> {
    pub fn size_of(&self) -> usize {
        self.initial_ligero_cm.size_of()
            + self.initial_ligero_proof.size_of()
            + self
                .recursive_commitments
                .iter()
                .map(|c| c.size_of())
                .sum::<usize>()
            + self
                .recursive_proofs
                .iter()
                .map(|p| p.size_of())
                .sum::<usize>()
            + self.final_ligero_proof.size_of()
            + self.sumcheck_transcript.size_of()
            + self.eval_rounds.len() * 3 * core::mem::size_of::<U>()
    }
}

/// A finalized Ligerito proof paired with per-phase Fiat-Shamir grinding nonces.
///
/// Separate wrapper type so [`FinalizedLigeritoProof`] remains 100% wire-compatible
/// with existing `penumbra-pq-pool` and Zafu WASM proofs.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "scale",
    derive(codec::Encode, codec::Decode, scale_info::TypeInfo)
)]
pub struct GrindedLigeritoProof<T: BinaryFieldElement, U: BinaryFieldElement> {
    pub grind_bits: u32,
    pub grind_nonces: Vec<u64>,
    pub proof: FinalizedLigeritoProof<T, U>,
}

impl<T: BinaryFieldElement, U: BinaryFieldElement> GrindedLigeritoProof<T, U> {
    pub fn size_of(&self) -> usize {
        core::mem::size_of::<u32>()
            + self.grind_nonces.len() * core::mem::size_of::<u64>()
            + self.proof.size_of()
    }
}

/// Finalize a proof builder into a complete proof
pub fn finalize<T: BinaryFieldElement, U: BinaryFieldElement>(
    proof: LigeritoProof<T, U>,
) -> crate::Result<FinalizedLigeritoProof<T, U>> {
    Ok(FinalizedLigeritoProof {
        initial_ligero_cm: proof
            .initial_ligero_cm
            .ok_or(crate::LigeritoError::InvalidProof)?,
        initial_ligero_proof: proof
            .initial_ligero_proof
            .ok_or(crate::LigeritoError::InvalidProof)?,
        recursive_commitments: proof.recursive_commitments,
        recursive_proofs: proof.recursive_proofs,
        final_ligero_proof: proof
            .final_ligero_proof
            .ok_or(crate::LigeritoError::InvalidProof)?,
        sumcheck_transcript: proof
            .sumcheck_transcript
            .ok_or(crate::LigeritoError::InvalidProof)?,
        eval_rounds: Vec::new(),
    })
}
