import VeilLigerito.ZkCode

/-!
# VEIL-ZK Ligerito Prefix-Reveal Protocol Specification (Trusted Base)

1-to-1 formal specification of `crates/veil-ligerito/src/protocol.rs` (`KeyPair::from_secret_prefix`,
`KeyPair::sign_with_scratch`, `verify_with_scratch`).

## Audit Notes (following `succinctlabs/veil-formal-verification` conventions)
Every field in `VerifierView`, `realView`, and `verifierAccepts` corresponds directly to the Rust
code in `crates/veil-ligerito/src/protocol.rs`:
- `s`          ↔ `KeyPair.secret_prefix : [F128; 2]`
- `p_pk`       ↔ `pad` in `KeyPair::from_secret_prefix`
- `p_rev`      ↔ `scratch.w_rev[0..pad_len]` in `sign_with_scratch`
- `r_mask`     ↔ `scratch.r_mask[0..k_tot]` in `sign_with_scratch`
- `rho1, rho2` ↔ `(rho1, rho2)` sampled from `FsChallenger` (VEIL PG vector `(ρ₁, ρ₂, 1)`)
- `delta_tail` ↔ `Signature.delta_tail`
- `x_comb`     ↔ `Signature.x_comb`
- `pk_leaves`  ↔ `Signature.pk_leaves`
- `c_rev_j`, `c_mask_j` ↔ reconstructed in `verify_with_scratch` lines 696-698 and checked against
  `sig_root` via BLAKE3 Merkle multi-proof (modeled as oracle lookup in the ROM).
-/

namespace VeilLigerito.Protocol

open Vec

/-- Protocol instance parameters for the UDR VEIL-ZK Ligerito prefix-reveal scheme. -/
structure ProtocolParams (F : Type u) [CharTwoField F] where
  /-- Secret prefix length `P` (in `F` elements; `P = 2` = 256 bits in Rust). -/
  P : Nat
  /-- VEIL `k`-ZK padding length `k = K - P`. -/
  k : Nat
  /-- Codeword length `N = (k + P) * 2^log_inv_rate`. -/
  N : Nat
  /-- Number of i.i.d. uniform query indices `q`. -/
  q : Nat
  /-- Codeword length is positive. -/
  hN : 0 < N
  /-- VEIL `k`-ZK query bound `q ≤ k` (or `T * q ≤ k` for `T`-use keys). -/
  hqk : q ≤ k
  /-- The linear code `C : F^{k+P} → F^N` (`AdditiveNtt::rs_encode`). -/
  C : LinearCode F (k + P) N
  /-- Minimum Hamming distance `dMin = N - (k + P) + 1`. -/
  dMin : Nat
  hMinDist : MinDistance C dMin
  /-- UDR proximity radius `δ` satisfying `2 * δ < dMin` (`δ < Δ/2`). -/
  δ : Nat
  hPosDelta : 0 < δ
  hDeltaLeN : δ ≤ N
  hUdr : 2 * δ < dMin
  /-- VEIL `k`-ZK code property of `C`. -/
  hZkCode : ZkCodeEquiv C

/-- Honest prover randomness for one key + one signature. -/
structure ProverRand (F : Type u) (P k : Nat) where
  p_pk : Vec F k
  p_rev : Vec F k
  r_mask : Vec F (k + P)

/-- Verifier challenges sampled via BLAKE3 Fiat-Shamir in the Random Oracle Model. -/
structure VerifierRand (F : Type u) (N q : Nat) where
  rho1 : F
  rho2 : F
  queries : Fin q → Fin N

/-- Committed oracle tables fixed by the BLAKE3 Merkle roots `(pk.root, sig.sig_root)`
    under collision resistance of BLAKE3 in the Random Oracle Model. -/
structure CommittedOracles (F : Type u) (N : Nat) where
  c_pk : Vec F N
  c_rev : Vec F N
  c_mask : Vec F N

/-- Everything the verifier observes in one execution (matching `Signature` + Merkle openings). -/
structure VerifierView (F : Type u) (P k N q : Nat) where
  rho1 : F
  rho2 : F
  queries : Fin q → Fin N
  delta_tail : Vec F k
  x_comb : Vec F (k + P)
  opened_pk : Fin q → F
  opened_rev : Fin q → F
  opened_mask : Fin q → F

/-- **Verifier Acceptance Predicate** — exact mirror of `verify_with_scratch` in
    `crates/veil-ligerito/src/protocol.rs`:
    1. Reconstructs `c_rev_rec j = opened_pk j + C(0^P ‖ delta_tail) (queries j)` and verifies
       Merkle authentication (`c_rev_rec j = opened_rev j`), i.e. prefix-zero difference check.
    2. Reconstructs `c_mask_rec j = C(x_comb) (queries j) + rho1 * opened_pk j + rho2 * c_rev_rec j`
       and verifies Merkle authentication (`c_mask_rec j = opened_mask j`), i.e. VEIL PG check. -/
def verifierAccepts {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (v : VerifierView F pp.P pp.k pp.N pp.q) : Prop :=
  let c_delta := pp.C.encode (packZkCoeffs (Vec.zero pp.P) v.delta_tail)
  let c_x := pp.C.encode v.x_comb
  ∀ t : Fin pp.q,
    let j := v.queries t
    let c_pk := v.opened_pk t
    let c_rev_rec := c_pk + c_delta j
    let c_mask_rec := c_x j + v.rho1 * c_pk + v.rho2 * c_rev_rec
    c_rev_rec = v.opened_rev t ∧ c_mask_rec = v.opened_mask t

/-- **Honest Execution View** (`KeyPair::from_secret_prefix` + `KeyPair::sign_with_scratch`). -/
def realView {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (pR : ProverRand F pp.P pp.k)
    (vR : VerifierRand F pp.N pp.q) : VerifierView F pp.P pp.k pp.N pp.q :=
  let w_pk := packZkCoeffs s pR.p_pk
  let w_rev := packZkCoeffs s pR.p_rev
  let c_pk := pp.C.encode w_pk
  let c_rev := pp.C.encode w_rev
  let c_mask := pp.C.encode pR.r_mask
  { rho1 := vR.rho1
    rho2 := vR.rho2
    queries := vR.queries
    delta_tail := pR.p_pk +ᵥ pR.p_rev
    x_comb := (vR.rho1 •ᵥ w_pk) +ᵥ (vR.rho2 •ᵥ w_rev) +ᵥ pR.r_mask
    opened_pk := fun t => c_pk (vR.queries t)
    opened_rev := fun t => c_rev (vR.queries t)
    opened_mask := fun t => c_mask (vR.queries t) }

/-- **Cheating Prover View** against arbitrary ROM-committed oracle tables `(c_pk, c_rev, c_mask)`:
    after observing `(rho1, rho2)`, an adaptive cheating prover chooses arbitrary `(delta_tail, x_comb)`.
    Merkle openings are bound by BLAKE3 ROM collision resistance to the committed tables. -/
def cheatingView {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (oracles : CommittedOracles F pp.N)
    (respDelta : F → F → Vec F pp.k)
    (respX : F → F → Vec F (pp.k + pp.P))
    (vR : VerifierRand F pp.N pp.q) : VerifierView F pp.P pp.k pp.N pp.q :=
  { rho1 := vR.rho1
    rho2 := vR.rho2
    queries := vR.queries
    delta_tail := respDelta vR.rho1 vR.rho2
    x_comb := respX vR.rho1 vR.rho2
    opened_pk := fun t => oracles.c_pk (vR.queries t)
    opened_rev := fun t => oracles.c_rev (vR.queries t)
    opened_mask := fun t => oracles.c_mask (vR.queries t) }

end VeilLigerito.Protocol
