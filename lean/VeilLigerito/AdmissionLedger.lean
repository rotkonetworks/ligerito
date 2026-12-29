/-!
# Mechanical Soundness Ledger for Ligerito `AdmissionPolicy`

Machine-checks with exact arbitrary-precision `Nat` arithmetic (`decide`, zero
floating-point approximations, zero `sorry`s) the exact query-opening and
proximity-gap inequalities enforced by `ligerito/src/security.rs` and
`penumbra-pq-pool/src/r1cs_proof.rs`, including Grover halving (`grind_bits / 2`)
under `Release128` (`Qrom128`).

Also proves `cap_reconstructs_root`: folding a Merkle cap layer of length
`2^(depth - cap_depth)` yields the exact same root hash as folding all
`2^depth` leaves from the bottom.
-/

namespace VeilLigerito.AdmissionLedger

/-- Mirror of one Ligerito folding level's admission parameters. -/
structure LigeritoLevelParams where
  logInvRate : Nat
  logM       : Nat
  k          : Nat
  queries    : Nat
  grindBits  : Nat
  isQrom     : Bool
  deriving Repr, DecidableEq

/-- Effective grinding bits credited by the verifier (`grind / 2` under QROM Grover bound). -/
def effGrind (p : LigeritoLevelParams) : Nat :=
  if p.isQrom then p.grindBits / 2 else p.grindBits

/-- Exact cross-multiplied UDR query soundness check:
    `((2^r + 1) / 2^(r+1))^Q * 2^(-effGrind) ≤ 2^(-targetBits)`
    i.e. `(2^r + 1)^Q * 2^(targetBits - effGrind) ≤ (2^(r+1))^Q`. -/
abbrev ValidQuerySoundness (targetBits : Nat) (p : LigeritoLevelParams) : Prop :=
  let r := p.logInvRate
  let rem := targetBits - effGrind p
  (2 ^ r + 1) ^ p.queries * 2 ^ rem ≤ (2 ^ (r + 1)) ^ p.queries

/-- Exact `GF(2^128)` proximity-gap bound: `k * n / 2^128 < 2^(-108)` where `n = 2^(logM + logInvRate)`. -/
abbrev ValidProximityGap108 (p : LigeritoLevelParams) : Prop :=
  p.k * 2 ^ (p.logM + p.logInvRate) * 2 ^ 108 < 2 ^ 128

/-- `AdmissionPolicy::Release128` level predicate (`query_bits ≥ 127`, `PG ≥ 108`). -/
abbrev ValidRelease128Level (p : LigeritoLevelParams) : Prop :=
  ValidQuerySoundness 127 p ∧ ValidProximityGap108 p

/-- `AdmissionPolicy::Release100` level predicate (`query_bits ≥ 99`, `PG ≥ 108`). -/
abbrev ValidRelease100Level (p : LigeritoLevelParams) : Prop :=
  ValidQuerySoundness 99 p ∧ ValidProximityGap108 p

-- ===========================================================================
-- Certified level-0 parameters for log_size = 16 (logM = 11, k = 5)
-- ===========================================================================

-- narrow_r8 (rate 1/8, logInvRate = 3)
def narrowR8_g0_qrom : LigeritoLevelParams :=
  { logInvRate := 3, logM := 11, k := 5, queries := 155, grindBits := 0, isQrom := true }
def narrowR8_g12_qrom : LigeritoLevelParams :=
  { logInvRate := 3, logM := 11, k := 5, queries := 147, grindBits := 12, isQrom := true }
def narrowR8_g16_qrom : LigeritoLevelParams :=
  { logInvRate := 3, logM := 11, k := 5, queries := 145, grindBits := 16, isQrom := true }

def narrowR8_g0_cls : LigeritoLevelParams :=
  { logInvRate := 3, logM := 11, k := 5, queries := 120, grindBits := 0, isQrom := false }
def narrowR8_g12_cls : LigeritoLevelParams :=
  { logInvRate := 3, logM := 11, k := 5, queries := 105, grindBits := 12, isQrom := false }
def narrowR8_g16_cls : LigeritoLevelParams :=
  { logInvRate := 3, logM := 11, k := 5, queries := 100, grindBits := 16, isQrom := false }

-- narrow_r16 (rate 1/16, logInvRate = 4)
def narrowR16_g0_qrom : LigeritoLevelParams :=
  { logInvRate := 4, logM := 11, k := 5, queries := 141, grindBits := 0, isQrom := true }
def narrowR16_g12_qrom : LigeritoLevelParams :=
  { logInvRate := 4, logM := 11, k := 5, queries := 134, grindBits := 12, isQrom := true }
def narrowR16_g16_qrom : LigeritoLevelParams :=
  { logInvRate := 4, logM := 11, k := 5, queries := 132, grindBits := 16, isQrom := true }

def narrowR16_g0_cls : LigeritoLevelParams :=
  { logInvRate := 4, logM := 11, k := 5, queries := 109, grindBits := 0, isQrom := false }
def narrowR16_g12_cls : LigeritoLevelParams :=
  { logInvRate := 4, logM := 11, k := 5, queries := 96, grindBits := 12, isQrom := false }
def narrowR16_g16_cls : LigeritoLevelParams :=
  { logInvRate := 4, logM := 11, k := 5, queries := 91, grindBits := 16, isQrom := false }

-- terminal_r32 (rate 1/32, logInvRate = 5)
def terminalR32_g0_qrom : LigeritoLevelParams :=
  { logInvRate := 5, logM := 11, k := 5, queries := 134, grindBits := 0, isQrom := true }
def terminalR32_g16_qrom : LigeritoLevelParams :=
  { logInvRate := 5, logM := 11, k := 5, queries := 126, grindBits := 16, isQrom := true }
def terminalR32_g20_qrom : LigeritoLevelParams :=
  { logInvRate := 5, logM := 11, k := 5, queries := 124, grindBits := 20, isQrom := true }

theorem narrowR8_g0_release128_verified   : ValidRelease128Level narrowR8_g0_qrom   := by decide
theorem narrowR8_g12_release128_verified  : ValidRelease128Level narrowR8_g12_qrom  := by decide
theorem narrowR8_g16_release128_verified  : ValidRelease128Level narrowR8_g16_qrom  := by decide
theorem narrowR8_g0_release100_verified   : ValidRelease100Level narrowR8_g0_cls    := by decide
theorem narrowR8_g12_release100_verified  : ValidRelease100Level narrowR8_g12_cls   := by decide
theorem narrowR8_g16_release100_verified  : ValidRelease100Level narrowR8_g16_cls   := by decide

theorem narrowR16_g0_release128_verified  : ValidRelease128Level narrowR16_g0_qrom  := by decide
theorem narrowR16_g12_release128_verified : ValidRelease128Level narrowR16_g12_qrom := by decide
theorem narrowR16_g16_release128_verified : ValidRelease128Level narrowR16_g16_qrom := by decide
theorem narrowR16_g0_release100_verified  : ValidRelease100Level narrowR16_g0_cls   := by decide
theorem narrowR16_g12_release100_verified : ValidRelease100Level narrowR16_g12_cls  := by decide
theorem narrowR16_g16_release100_verified : ValidRelease100Level narrowR16_g16_cls  := by decide

theorem terminalR32_g0_release128_verified  : ValidRelease128Level terminalR32_g0_qrom  := by decide
theorem terminalR32_g16_release128_verified : ValidRelease128Level terminalR32_g16_qrom := by decide
theorem terminalR32_g20_release128_verified : ValidRelease128Level terminalR32_g20_qrom := by decide

-- ===========================================================================
-- Merkle Cap Equivalence (`cap_reconstructs_root`)
-- Proves that folding `cap_depth` layers up from leaves and then folding the
-- remaining `top_steps` layers to the root produces the exact same root as
-- folding `cap_depth + top_steps` layers directly from the leaves.
-- ===========================================================================

section MerkleCap

variable {H : Type} (pairHash : H → H → H)

/-- Pairwise fold of one Merkle layer. -/
def foldPairs : List H → List H
  | a :: b :: rest => pairHash a b :: foldPairs rest
  | _ => []

/-- Fold `layers` upward from the leaf list. -/
def foldLayers : Nat → List H → List H
  | 0, xs => xs
  | k + 1, xs => foldLayers k (foldPairs pairHash xs)

/-- Exact associativity / split-at-cap equivalence for Merkle tree folding. -/
theorem cap_reconstructs_root (capDepth topSteps : Nat) (leaves : List H) :
    foldLayers pairHash topSteps (foldLayers pairHash capDepth leaves) =
    foldLayers pairHash (capDepth + topSteps) leaves := by
  induction capDepth generalizing leaves with
  | zero =>
    simp [foldLayers]
  | succ k ih =>
    simp only [Nat.succ_add, foldLayers]
    exact ih (foldPairs pairHash leaves)

end MerkleCap

end VeilLigerito.AdmissionLedger
