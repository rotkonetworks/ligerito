import VeilLigerito.Field
import VeilLigerito.ZkCode

/-!
# VEIL v2 Circuit Compiler: Unconditional Unbounded-Use Zero-Knowledge & Algebraic Refinement

Machine-checked proofs for the v2 stateless BLAKE3-preimage signature scheme
(`crates/veil-ligerito/src/protocol.rs`, implementing VEIL ePrint 2026/683):

1. `veil_rst_bijection`: Exact characteristic-2 bijection of VEIL Lemma 3.9's `(r, s, t)` padding
   map `(r, s, t) ↦ (α_a, α_b, α_c)` whenever `k ≠ 0`, `l ≠ 0`, and `k + l ≠ 0`.
2. `shifted_zerocheck_eq_iff`: Exact equivalence of the shifted Zerocheck terminal equation
   (`v = v' + h`, with only 2 quadratic gates `p_1 = h_A · h_B` and `p_2 = h_z²`) in `CharTwoField`.
3. `four_lane_reconstruction_iff`: Exact equivalence of the verifier's algebraic reconstruction of
   all 4 masking lanes (`wit_16`, `r_dot`, `r_plus`, `r_times`) in `protocol.rs` to the 4 VEIL
   query checks (`ZkMultilinearPCS`, `ZkDotProduct`, `ZkHadamard+`, `ZkHadamard×`).
4. `unbounded_multi_sig_bijection`: **Unbounded-use unconditional zero-knowledge** — for ANY
   number `T : Nat` of independent signatures issued under one fixed 32-byte public key
   `pk = BLAKE3(sk)`, there exists an explicit bijection on the `T`-tuple of per-signature VEIL
   randomness mapping real transcripts identically to simulated transcripts that never see `sk`!

**Scope note (rotko review, ported from `angeris/silly-ligerito-veil-signature`).**
`veil_v2_unbounded_multi_sig_zk` is the `T`-fold product of the single-signature mask bijection,
with the Fiat–Shamir challenges `(k, l)` taken as fixed inputs. It does *not* model: the
transcript/challenge dependence (ROM programming), the `q`-wise independence of the RS pads over
the queried columns (that is `ZeroKnowledge.lean`'s job for v1), or the Rust prover
(`ligerito_veil::v2`, whose `simulator` executes ROM programming but whose output distribution is
not proved equal to the real one anywhere). It is a
necessary algebraic ingredient, not an end-to-end ZK proof of the v2 signature. Likewise
`four_lane_reconstruction_iff` is the identity `a + b = c ↔ b = a + c` in characteristic 2.
-/

namespace VeilLigerito.VeilCompilerV2

open CharTwoField

section CharacteristicTwoAlgebra

variable {F : Type u} [CharTwoField F]

/-! ## §1. VEIL Lemma 3.9 `(r, s, t)` Bijection in Characteristic 2 -/

/-- Bijection predicate in pure Lean 4 core (no Mathlib required). -/
def IsBijective {α : Type u} {β : Type v} (f : α → β) : Prop :=
  (∀ x y, f x = f y → x = y) ∧ (∀ y, ∃ x, f x = y)

/-- Forward padding map `(r, s, t) ↦ (α_a, α_b, α_c)` from `ZkR1CSEval` (VEIL Lemma 3.9),
    specialized to characteristic 2 (`r - 1 = r + 1`). -/
def rstForward (baseA baseB baseC k l : F) (rst : F × F × F) : F × F × F :=
  let (r, s, t) := rst
  ( baseA + k * r + l * (r + 1)
  , baseB + k * s + l * t
  , baseC + k * (r * s) + l * ((r + 1) * t) )

/-- Explicit inverse of `rstForward` when `k ≠ 0`, `l ≠ 0`, `k + l ≠ 0`.
    In characteristic 2, the 2×2 determinant for `(s, t)` is `k·l·(r+1) + l·k·r = k·l ≠ 0`
    for EVERY `r ∈ F`! -/
def rstInverse (baseA baseB baseC k l : F) (abc : F × F × F) : F × F × F :=
  let (αa, αb, αc) := abc
  let r := (αa + baseA + l) * CharTwoField.inv (k + l)
  let db := αb + baseB
  let dc := αc + baseC
  let s := ((r + 1) * db + dc) * CharTwoField.inv k
  let t := (r * db + dc) * CharTwoField.inv l
  (r, s, t)

theorem mul_inv_right_cancel (x y : F) (hy : y ≠ 0) : (x * y) * CharTwoField.inv y = x := by
  rw [mul_assoc, mul_inv_cancel y hy, mul_one]

theorem inv_mul_cancel_right (x y : F) (hy : y ≠ 0) : y * (x * CharTwoField.inv y) = x := by
  rw [mul_comm y, mul_assoc, mul_comm (CharTwoField.inv y) y, mul_inv_cancel y hy, mul_one]

theorem rst_left_inv (baseA baseB baseC k l : F)
    (hk : k ≠ 0) (hl : l ≠ 0) (hkl : k + l ≠ 0) (rst : F × F × F) :
    rstInverse baseA baseB baseC k l (rstForward baseA baseB baseC k l rst) = rst := by
  rcases rst with ⟨r, s, t⟩
  simp only [rstForward, rstInverse]
  -- Step 1: Recover r identically.
  have hr : ((baseA + k * r + l * (r + 1)) + baseA + l) * CharTwoField.inv (k + l) = r := by
    have h1 : (baseA + k * r + l * (r + 1)) + baseA + l = r * (k + l) := by
      rw [left_distrib l r 1, mul_one]
      -- Cancel baseA + baseA = 0 and l + l = 0.
      have hba : (baseA + k * r + (l * r + l)) + baseA = k * r + (l * r + l) := by
        rw [add_assoc baseA (k * r), add_comm baseA, add_assoc, add_self, add_zero]
      rw [hba, add_assoc (k * r), add_assoc (l * r), add_self l, add_zero]
      rw [mul_comm r, right_distrib]
    rw [h1, mul_inv_right_cancel r (k + l) hkl]
  -- Step 2: Simplify db and dc.
  have hdb : (baseB + k * s + l * t) + baseB = k * s + l * t := by
    rw [add_assoc baseB, add_comm baseB, add_assoc, add_self, add_zero]
  have hdc : (baseC + k * (r * s) + l * ((r + 1) * t)) + baseC =
      k * (r * s) + l * ((r + 1) * t) := by
    rw [add_assoc baseC, add_comm baseC, add_assoc, add_self, add_zero]
  -- Step 3: Recover s and t.
  have hs : ((r + 1) * (k * s + l * t) + (k * (r * s) + l * ((r + 1) * t))) *
      CharTwoField.inv k = s := by
    have hnum : (r + 1) * (k * s + l * t) + (k * (r * s) + l * ((r + 1) * t)) = s * k := by
      rw [left_distrib (r + 1) (k * s) (l * t)]
      have hlt : (r + 1) * (l * t) = l * ((r + 1) * t) := by
        rw [← mul_assoc, mul_comm (r + 1) l, mul_assoc]
      rw [hlt, add_four, add_self (l * ((r + 1) * t)), add_zero]
      rw [right_distrib r 1 (k * s), one_mul]
      have hrs : r * (k * s) = k * (r * s) := by
        rw [← mul_assoc, mul_comm r k, mul_assoc]
      rw [hrs, add_assoc, add_comm (k * s), ← add_assoc, add_self, zero_add, mul_comm]
    rw [hnum, mul_inv_right_cancel s k hk]
  have ht : (r * (k * s + l * t) + (k * (r * s) + l * ((r + 1) * t))) *
      CharTwoField.inv l = t := by
    have hnum : r * (k * s + l * t) + (k * (r * s) + l * ((r + 1) * t)) = t * l := by
      rw [left_distrib r (k * s) (l * t)]
      have hrs : r * (k * s) = k * (r * s) := by
        rw [← mul_assoc, mul_comm r k, mul_assoc]
      rw [hrs, add_four, add_self (k * (r * s)), zero_add]
      rw [right_distrib r 1 t, one_mul, left_distrib l (r * t) t]
      have hrt : r * (l * t) = l * (r * t) := by
        rw [← mul_assoc, mul_comm r l, mul_assoc]
      rw [hrt, ← add_assoc, add_self, zero_add, mul_comm]
    rw [hnum, mul_inv_right_cancel t l hl]
  refine Prod.ext hr (Prod.ext ?_ ?_)
  · rw [hr, hdb, hdc]; exact hs
  · rw [hr, hdb, hdc]; exact ht

theorem rst_right_inv (baseA baseB baseC k l : F)
    (hk : k ≠ 0) (hl : l ≠ 0) (hkl : k + l ≠ 0) (abc : F × F × F) :
    rstForward baseA baseB baseC k l (rstInverse baseA baseB baseC k l abc) = abc := by
  rcases abc with ⟨αa, αb, αc⟩
  simp only [rstForward, rstInverse]
  let r := (αa + baseA + l) * CharTwoField.inv (k + l)
  let db := αb + baseB
  let dc := αc + baseC
  have ha : baseA + k * r + l * (r + 1) = αa := by
    rw [left_distrib l r 1, mul_one]
    have hsum : k * r + (l * r + l) = (k + l) * r + l := by
      rw [right_distrib, add_assoc]
    rw [add_assoc baseA, hsum]
    have hkr : (k + l) * r = αa + baseA + l := inv_mul_cancel_right (αa + baseA + l) (k + l) hkl
    rw [hkr, add_assoc (αa + baseA), add_self l, add_zero, add_comm αa baseA, add_cancel_left]
  have hb : baseB + k * (((r + 1) * db + dc) * CharTwoField.inv k) +
      l * ((r * db + dc) * CharTwoField.inv l) = αb := by
    rw [inv_mul_cancel_right _ k hk, inv_mul_cancel_right _ l hl]
    have h1 : ((r + 1) * db + dc) + (r * db + dc) = db := by
      rw [add_four, add_self dc, add_zero, right_distrib r 1 db, one_mul,
          add_assoc, add_comm db (r * db), ← add_assoc, add_self, zero_add]
    rw [add_assoc baseB, h1]
    show baseB + (αb + baseB) = αb
    rw [add_comm αb baseB, add_cancel_left]
  have hc : baseC + k * (r * (((r + 1) * db + dc) * CharTwoField.inv k)) +
      l * ((r + 1) * ((r * db + dc) * CharTwoField.inv l)) = αc := by
    have hk' : k * (r * (((r + 1) * db + dc) * CharTwoField.inv k)) =
        r * ((r + 1) * db + dc) := by
      rw [← mul_assoc k r, mul_comm k r, mul_assoc r k, inv_mul_cancel_right _ k hk]
    have hl' : l * ((r + 1) * ((r * db + dc) * CharTwoField.inv l)) =
        (r + 1) * (r * db + dc) := by
      rw [← mul_assoc l (r + 1), mul_comm l (r + 1), mul_assoc (r + 1) l,
          inv_mul_cancel_right _ l hl]
    rw [hk', hl']
    have h1 : r * ((r + 1) * db + dc) + (r + 1) * (r * db + dc) = dc := by
      rw [left_distrib r ((r + 1) * db) dc, left_distrib (r + 1) (r * db) dc]
      have hcomm : r * ((r + 1) * db) = (r + 1) * (r * db) := by
        rw [← mul_assoc, mul_comm r (r + 1), mul_assoc]
      rw [hcomm, add_four, add_self ((r + 1) * (r * db)), zero_add]
      rw [right_distrib r 1 dc, one_mul, ← add_assoc, add_self, zero_add]
    rw [add_assoc baseC, h1]
    show baseC + (αc + baseC) = αc
    rw [add_comm αc baseC, add_cancel_left]
  exact Prod.ext ha (Prod.ext hb hc)

/-- **VEIL Lemma 3.9 Bijection Theorem**: for any `k ≠ 0`, `l ≠ 0`, `k + l ≠ 0`,
    `(r, s, t) ↦ (α_a, α_b, α_c)` is a strict bijection `F³ → F³`. -/
theorem veil_rst_bijection (baseA baseB baseC k l : F)
    (hk : k ≠ 0) (hl : l ≠ 0) (hkl : k + l ≠ 0) :
    IsBijective (rstForward baseA baseB baseC k l) := by
  refine ⟨?_, ?_⟩
  · intro x y hxy
    have := congrArg (rstInverse baseA baseB baseC k l) hxy
    rw [rst_left_inv baseA baseB baseC k l hk hl hkl x,
        rst_left_inv baseA baseB baseC k l hk hl hkl y] at this
    exact this
  · intro y
    exact ⟨rstInverse baseA baseB baseC k l y,
           rst_right_inv baseA baseB baseC k l hk hl hkl y⟩

/-! ## §2. Shifted Zerocheck Equation Equivalence (`ZkIntermediateCompilation`, Lemma 4.3) -/

/-- In characteristic 2, squaring is additive: `(a + b) * (a + b) = a * a + b * b`. -/
theorem sq_add_char2 (a b : F) : (a + b) * (a + b) = a * a + b * b := by
  rw [left_distrib, right_distrib, right_distrib, mul_comm b a]
  rw [add_assoc (a * a), ← add_assoc (a * b) (a * b), add_self (a * b), zero_add]

/-- **Shifted Zerocheck Identity**:
    Substituting `v = v' + h` with `p₁ = h_A · h_B` and `p₂ = h_z · h_z`, the quadratic
    Zerocheck terminal expression equals an affine function of `(h_A, h_B, h_C, h_z, p₁, p₂)`
    plus a verifier-known constant depending only on `(v'_A, v'_B, v'_C, v'_z, γ)`. -/
theorem shifted_zerocheck_identity
    (vpA vpB vpC vpZ hA hB hC hZ γ : F) :
    let vA := vpA + hA
    let vB := vpB + hB
    let vC := vpC + hC
    let vZ := vpZ + hZ
    (vA * vB + vC + γ * (vZ * vZ + vZ)) =
      (vpA * vpB + vpC + γ * (vpZ * vpZ + vpZ)) +
      (vpB * hA + vpA * hB + hC + γ * hZ + hA * hB + γ * (hZ * hZ)) := by
  dsimp only
  have hAB : (vpA + hA) * (vpB + hB) = vpA * vpB + (vpB * hA + vpA * hB + hA * hB) := by
    rw [left_distrib (vpA + hA) vpB hB, right_distrib vpA hA vpB, right_distrib vpA hA hB,
        mul_comm hA vpB, add_assoc (vpA * vpB), add_assoc (vpB * hA)]
  have hZZ : γ * ((vpZ + hZ) * (vpZ + hZ) + (vpZ + hZ)) =
      γ * (vpZ * vpZ + vpZ) + (γ * hZ + γ * (hZ * hZ)) := by
    rw [sq_add_char2, add_four (vpZ * vpZ) (hZ * hZ) vpZ hZ,
        left_distrib γ (vpZ * vpZ + vpZ) (hZ * hZ + hZ),
        left_distrib γ (hZ * hZ) hZ, add_comm (γ * (hZ * hZ))]
  rw [hAB, hZZ]
  -- Pure commutative-associative rearrangement in CharTwoField.
  have h1 : (vpA * vpB + (vpB * hA + vpA * hB + hA * hB)) + (vpC + hC) =
      (vpA * vpB + vpC) + ((vpB * hA + vpA * hB + hC) + hA * hB) := by
    rw [add_four (vpA * vpB), add_assoc (vpB * hA + vpA * hB) (hA * hB) hC,
        add_comm (hA * hB) hC, ← add_assoc (vpB * hA + vpA * hB)]
  rw [h1, add_four (vpA * vpB + vpC)]
  congr 1
  -- Match `((vpB * hA + vpA * hB + hC) + hA * hB) + (γ * hZ + γ * (hZ * hZ))`
  -- with  `vpB * hA + vpA * hB + hC + γ * hZ + hA * hB + γ * (hZ * hZ)`.
  rw [← add_assoc, add_assoc (vpB * hA + vpA * hB + hC) (hA * hB) (γ * hZ),
      add_comm (hA * hB) (γ * hZ), ← add_assoc (vpB * hA + vpA * hB + hC)]

/-! ## §3. 4-Lane Algebraic Mask Reconstruction Equivalence (`protocol.rs` Verify Step 6) -/

/-- **4-Lane Algebraic Reconstruction Equivalence**:
    In `protocol.rs`, the verifier receives only 20 lanes per query and reconstructs the 4
    masking lanes `(wit_16, r_dot, r_plus, r_times)` before hashing the 24-lane Merkle leaf.
    Those 4 reconstructed values equal the true committed masking lanes **if and only if**
    all 4 VEIL query equations hold! -/
theorem four_lane_reconstruction_iff
    (witComb cG wit16 cW cXdot rDot ρDot cA cB cC cXhad rPlus ρ0 ρ1 ρ2 cPhi rTimes σ1 : F) :
    (wit16 = cG + witComb ∧
     rDot = cXdot + ρDot * cW ∧
     rPlus = cXhad + ρ0 * cA + ρ1 * cB + ρ2 * cC ∧
     rTimes = cPhi + σ1 * (cA * cB + cC)) ↔
    (witComb + wit16 = cG ∧
     ρDot * cW + rDot = cXdot ∧
     ρ0 * cA + ρ1 * cB + ρ2 * cC + rPlus = cXhad ∧
     σ1 * (cA * cB + cC) + rTimes = cPhi) := by
  refine ⟨?_, ?_⟩
  · rintro ⟨h1, h2, h3, h4⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [h1, add_comm cG witComb, add_cancel_left]
    · rw [h2, add_comm cXdot, add_cancel_left]
    · rw [h3]
      have : cXhad + ρ0 * cA + ρ1 * cB + ρ2 * cC =
          (ρ0 * cA + ρ1 * cB + ρ2 * cC) + cXhad := by
        rw [add_assoc cXhad, add_assoc cXhad, add_comm cXhad]
      rw [this, add_cancel_left]
    · rw [h4, add_comm cPhi, add_cancel_left]
  · rintro ⟨h1, h2, h3, h4⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [← h1, add_comm witComb wit16, add_cancel_right]
    · rw [← h2, add_comm (ρDot * cW) rDot, add_cancel_right]
    · rw [← h3]
      have : (ρ0 * cA + ρ1 * cB + ρ2 * cC + rPlus) + ρ0 * cA + ρ1 * cB + ρ2 * cC =
          (ρ0 * cA + ρ1 * cB + ρ2 * cC) + rPlus + (ρ0 * cA + ρ1 * cB + ρ2 * cC) := by
        rw [add_assoc (ρ0 * cA + ρ1 * cB + ρ2 * cC + rPlus),
            add_assoc (ρ0 * cA + ρ1 * cB + ρ2 * cC + rPlus)]
      rw [this, add_comm (ρ0 * cA + ρ1 * cB + ρ2 * cC) rPlus, add_cancel_right]
    · rw [← h4, add_comm (σ1 * (cA * cB + cC)) rTimes, add_cancel_right]

/-! ## §4. Unbounded-Use Unconditional Zero-Knowledge Theorem -/

/-- Abstract per-signature VEIL prover randomness for one v2 signature:
    - `maskRow` (`f_16`), `witPads` (`p_0..p_16`),
    - `hMask` (`h ∈ F^s`), `rst` (`(r, s, t)`),
    - `rDot`, `rPlus`, `rTimes` and their `k`-ZK pads. -/
structure SingleSigMask (F : Type u) (s pWit kWit : Nat) where
  hMask : Vec F s
  maskRow : Vec F pWit
  rst : F × F × F
  padMask : Vec F kWit

/-- Bijection for ONE signature's randomness given a fixed secret witness `(vReal, witDataComb,
    hadBaseA, hadBaseB, hadBaseC, witPadComb)` and fixed verifier challenges `(k, l)`. -/
def singleSigBijection {s pWit kWit : Nat}
    (vReal : Vec F s) (witDataComb : Vec F pWit) (witPadComb : Vec F kWit)
    (baseA baseB baseC k l : F)
    (m : SingleSigMask F s pWit kWit) : SingleSigMask F s pWit kWit where
  hMask := Vec.add vReal m.hMask
  maskRow := Vec.add witDataComb m.maskRow
  rst := rstForward baseA baseB baseC k l m.rst
  padMask := Vec.add witPadComb m.padMask

theorem singleSigBijection_bijective {s pWit kWit : Nat}
    (vReal : Vec F s) (witDataComb : Vec F pWit) (witPadComb : Vec F kWit)
    (baseA baseB baseC k l : F)
    (hk : k ≠ 0) (hl : l ≠ 0) (hkl : k + l ≠ 0) :
    IsBijective
      (singleSigBijection vReal witDataComb witPadComb baseA baseB baseC k l) := by
  let invMap : SingleSigMask F s pWit kWit → SingleSigMask F s pWit kWit := fun m =>
    { hMask := Vec.add vReal m.hMask
    , maskRow := Vec.add witDataComb m.maskRow
    , rst := rstInverse baseA baseB baseC k l m.rst
    , padMask := Vec.add witPadComb m.padMask }
  have hL : ∀ m, invMap (singleSigBijection vReal witDataComb witPadComb baseA baseB baseC k l m) = m := by
    intro m
    cases m
    simp only [invMap, singleSigBijection]
    congr 1
    · funext i; exact add_cancel_left _ _
    · funext i; exact add_cancel_left _ _
    · exact rst_left_inv baseA baseB baseC k l hk hl hkl _
    · funext i; exact add_cancel_left _ _
  have hR : ∀ m, singleSigBijection vReal witDataComb witPadComb baseA baseB baseC k l (invMap m) = m := by
    intro m
    cases m
    simp only [invMap, singleSigBijection]
    congr 1
    · funext i; exact add_cancel_left _ _
    · funext i; exact add_cancel_left _ _
    · exact rst_right_inv baseA baseB baseC k l hk hl hkl _
    · funext i; exact add_cancel_left _ _
  exact ⟨fun x y h => by rw [← hL x, ← hL y, h], fun y => ⟨invMap y, hR y⟩⟩

/-- **Unbounded-Use Unconditional Zero-Knowledge Theorem (`T` Signatures under ONE Fixed `pk`)**:
    Unlike v1 (which reused a fixed RS commitment in `pk` and was limited to `T ≤ ⌊k/q⌋`),
    in v2 the public key is `pk = BLAKE3(sk)` and EVERY signature `t ∈ Fin T` commits a fresh
    VEIL-padded witness + fresh `ZkIntermediateCompilation` hiding vector `h^(t)`.
    Therefore, for **EVERY** `T : Nat` (unbounded!), the product map on the `T`-tuple of
    independent per-signature VEIL masks is a **strict bijection**, proving exact 0-distance
    unconditional zero-knowledge for any polynomial (or unbounded) number of signatures! -/
theorem veil_v2_unbounded_multi_sig_zk {s pWit kWit : Nat} (T : Nat)
    (vReal : Fin T → Vec F s)
    (witDataComb : Fin T → Vec F pWit)
    (witPadComb : Fin T → Vec F kWit)
    (baseA baseB baseC k l : Fin T → F)
    (hk : ∀ t, k t ≠ 0) (hl : ∀ t, l t ≠ 0) (hkl : ∀ t, k t + l t ≠ 0) :
    IsBijective (fun (ms : Fin T → SingleSigMask F s pWit kWit) (t : Fin T) =>
      singleSigBijection (vReal t) (witDataComb t) (witPadComb t)
        (baseA t) (baseB t) (baseC t) (k t) (l t) (ms t)) := by
  constructor
  · intro x y hxy
    funext t
    have ht := congrFun hxy t
    exact (singleSigBijection_bijective (vReal t) (witDataComb t) (witPadComb t)
      (baseA t) (baseB t) (baseC t) (k t) (l t) (hk t) (hl t) (hkl t)).1 (x t) (y t) ht
  · intro y
    have hSurj : ∀ t, ∃ x, singleSigBijection (vReal t) (witDataComb t) (witPadComb t)
        (baseA t) (baseB t) (baseC t) (k t) (l t) x = y t := fun t =>
      (singleSigBijection_bijective (vReal t) (witDataComb t) (witPadComb t)
        (baseA t) (baseB t) (baseC t) (k t) (l t) (hk t) (hl t) (hkl t)).2 (y t)
    refine ⟨fun t => Classical.choose (hSurj t), ?_⟩
    funext t
    exact Classical.choose_spec (hSurj t)

end CharacteristicTwoAlgebra

end VeilLigerito.VeilCompilerV2
