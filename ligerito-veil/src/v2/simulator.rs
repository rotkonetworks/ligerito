//! Zero-knowledge simulator for v2 signatures (interactive model). Written for this repository;
//! upstream has no v2 simulator.
//!
//! The simulator never sees `sk`. Given the verifier's challenges in advance (a
//! [`ProgrammedTranscript`], i.e. a programmable random oracle) it:
//! 1. commits zero data rows plus the same masking row, padding and VEIL randomness the honest
//!    prover samples;
//! 2. samples every masked PIOP message `v'` uniformly (honestly `v' = v + h` with `h` uniform);
//! 3. solves one coordinate of the VEIL witness `w'` (outside the Hadamard triples) so the folded
//!    `ZkDotProduct` check `⟨ℓ_all, w'⟩ = α_all` holds, re-commits that lane, and runs the rest
//!    of the honest prover unchanged.
//!
//! What is executed here: simulated views pass the programmed verifier
//! ([`verify_view`]) for any public key, with no secret key, and fail under Fiat-Shamir.
//! What is not: that simulated and real views are identically distributed. That rests on
//! upstream's VEIL argument (Lemmas 3.4, 3.6, 3.9, 4.3, 4.7 of ePrint 2026/683) and is not
//! machine-checked; `VeilCompilerV2.lean` only proves the per-challenge masking bijections.

use super::blake3::Blake3Xof;
use super::protocol::{PublicKey, ProverScratch, Signature, VerifierScratch, prove_core, verify_with_transcript};
use super::transcript::{FsChallenger, ProgrammedTranscript};

/// Produce a view that verifies against `pk` under the challenges in `ch`, without a secret key.
pub fn simulate_signature(
    pk: &PublicKey,
    msg: &[u8],
    sim_seed: &[u8; 32],
    ch: &mut ProgrammedTranscript,
    scratch: &mut ProverScratch,
) -> Signature {
    let mut seed_ch = FsChallenger::new(b"VEIL-SIG-V2-SIMULATOR");
    seed_ch.observe_bytes(sim_seed);
    let rng: Blake3Xof = seed_ch.squeeze_xof();
    prove_core(pk, None, msg, rng, scratch, ch)
}

/// Run the v2 verifier against programmed challenges (PoW skipped, observations ignored).
pub fn verify_view(
    pk: &PublicKey,
    msg: &[u8],
    sig: &Signature,
    ch: &mut ProgrammedTranscript,
    scratch: &mut VerifierScratch,
) -> bool {
    verify_with_transcript(pk, msg, sig, scratch, ch)
}
