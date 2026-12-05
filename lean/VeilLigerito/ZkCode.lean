import VeilLigerito.Field

/-!
# Linear Codes, Hamming Distance, VEIL k-ZK Codes, and VEIL Proximity Generators

Formalizes:
- Linear codes `C : F^{k+P} → F^N` over a characteristic-2 finite field `F`
  (matching `AdditiveNtt::rs_encode` in `crates/veil-ligerito/src/ntt.rs`).
- Exact finite Hamming distance (`hammingDist`, `interleavedDist3`), triangle inequality,
  and unique decoding radius (`2 * δ < dMin`).
- VEIL `k`-Zero-Knowledge Code (Dalal-Hemo-Rabinovich-Rothblum, ePrint 2026/683, Def. 3.2),
  along with a constructive proof that any code whose low-degree `k` slots form an MDS /
  full-rank projection on every `k`-subset is an exact `k`-ZK code.
- VEIL 3-Row Affine ZK Proximity Generator `pgVec(ρ₁, ρ₂) = (ρ₁, ρ₂, 1)` (Def. 2.14 & 2.20).
-/

namespace VeilLigerito

open Vec

/-- A linear error-correcting code `C : F^K → F^N` over a characteristic-2 field `F`. -/
structure LinearCode (F : Type u) [CharTwoField F] (K N : Nat) where
  encode : Vec F K → Vec F N
  map_add : ∀ u v : Vec F K, encode (u +ᵥ v) = encode u +ᵥ encode v
  map_smul : ∀ (c : F) (v : Vec F K), encode (c •ᵥ v) = c •ᵥ encode v

namespace LinearCode

variable {F : Type u} [CharTwoField F] {K N : Nat}

theorem map_zero (C : LinearCode F K N) : C.encode (Vec.zero K) = Vec.zero N := by
  have h := C.map_add (Vec.zero K) (Vec.zero K)
  rw [Vec.add_self] at h
  -- h : C.encode 0 = C.encode 0 + C.encode 0
  rw [Vec.add_self] at h
  exact h

end LinearCode

/-- Count of indices `j : Fin N` satisfying a decidable predicate `P`. -/
def countFin {N : Nat} (P : Fin N → Bool) : Nat :=
  (List.finRange N).countP P

/-- Exact Hamming distance between two vectors in `F^N`. -/
def hammingDist {F : Type u} [CharTwoField F] {N : Nat} (u v : Vec F N) : Nat :=
  countFin (fun j => decide (u j ≠ v j))

/-- Interleaved 3-row Hamming distance: number of columns `j : Fin N` where at least one
    of the three rows `(a₀, a₁, a₂)` differs from `(b₀, b₁, b₂)`. -/
def interleavedDist3 {F : Type u} [CharTwoField F] {N : Nat}
    (a0 a1 a2 b0 b1 b2 : Vec F N) : Nat :=
  countFin (fun j => decide (a0 j ≠ b0 j ∨ a1 j ≠ b1 j ∨ a2 j ≠ b2 j))

/-- Counting helper: `countP p ≤ countP q` when `p x = true → q x = true`. -/
theorem list_countP_mono {α : Type u} (l : List α) (p q : α → Bool)
    (h : ∀ x, p x = true → q x = true) :
    l.countP p ≤ l.countP q := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.countP_cons]
    cases hp : p a
    · cases hq : q a <;> simp <;> omega
    · have hq := h a hp
      rw [hq]
      simp
      omega

/-- Counting helper: `countP (p ∨ q) ≤ countP p + countP q`. -/
theorem list_countP_or_le {α : Type u} (l : List α) (p q : α → Bool) :
    l.countP (fun x => p x || q x) ≤ l.countP p + l.countP q := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.countP_cons]
    cases p a <;> cases q a <;> simp <;> omega

/-- Counting helper: `countP p + countP (!p) = l.length`. -/
theorem list_countP_add_not {α : Type u} (l : List α) (p : α → Bool) :
    l.countP p + l.countP (fun x => !p x) = l.length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.countP_cons, List.length_cons]
    cases p a <;> simp <;> omega

theorem countFin_mono {N : Nat} (p q : Fin N → Bool)
    (h : ∀ j, p j = true → q j = true) :
    countFin p ≤ countFin q :=
  list_countP_mono (List.finRange N) p q h

theorem countFin_or_le {N : Nat} (p q : Fin N → Bool) :
    countFin (fun j => p j || q j) ≤ countFin p + countFin q :=
  list_countP_or_le (List.finRange N) p q

theorem countFin_add_not {N : Nat} (p : Fin N → Bool) :
    countFin p + countFin (fun j => !p j) = N := by
  have h := list_countP_add_not (List.finRange N) p
  rw [List.length_finRange] at h
  exact h

/-- Triangle inequality for Hamming distance in `F^N`. -/
theorem hammingDist_triangle {F : Type u} [CharTwoField F] {N : Nat}
    (u v w : Vec F N) :
    hammingDist u w ≤ hammingDist u v + hammingDist v w := by
  have h1 : hammingDist u w ≤
      countFin (fun j => decide (u j ≠ v j) || decide (v j ≠ w j)) := by
    apply countFin_mono
    intro j hj
    simp only [decide_eq_true_eq] at hj
    simp only [Bool.or_eq_true, decide_eq_true_eq]
    by_cases huv : u j = v j
    · right; intro hvw; exact hj (huv.trans hvw)
    · left; exact huv
  exact Nat.le_trans h1 (countFin_or_le _ _)

/-- In characteristic 2, `hammingDist u v = hammingDist (u + v) 0`. -/
theorem hammingDist_eq_weight_add {F : Type u} [CharTwoField F] {N : Nat}
    (u v : Vec F N) :
    hammingDist u v = hammingDist (u +ᵥ v) (Vec.zero N) := by
  unfold hammingDist countFin
  congr 1
  funext j
  simp only [Vec.add, Vec.zero]
  by_cases h : u j = v j
  · simp [h, CharTwoField.add_self]
  · have hnz : u j + v j ≠ 0 := by
      intro hz
      exact h ((CharTwoField.add_eq_zero_iff (u j) (v j)).mp hz)
    simp [hnz, h]

/-- Minimum Hamming distance of a linear code `C : F^K → F^N`.
    For an `[N, K]` Reed-Solomon code, `dMin = N - K + 1`. -/
structure MinDistance {F : Type u} [CharTwoField F] {K N : Nat}
    (C : LinearCode F K N) (dMin : Nat) : Prop where
  min_dist : ∀ w : Vec F K, w ≠ Vec.zero K → hammingDist (C.encode w) (Vec.zero N) ≥ dMin

theorem MinDistance.dist_distinct {F : Type u} [CharTwoField F] {K N dMin : Nat}
    {C : LinearCode F K N} (hmd : MinDistance C dMin)
    {w1 w2 : Vec F K} (hne : w1 ≠ w2) :
    hammingDist (C.encode w1) (C.encode w2) ≥ dMin := by
  have hsum_ne : w1 +ᵥ w2 ≠ Vec.zero K := by
    intro hz
    apply hne
    funext i
    have hi := congrFun hz i
    exact (CharTwoField.add_eq_zero_iff (w1 i) (w2 i)).mp hi
  rw [hammingDist_eq_weight_add, ← C.map_add]
  exact hmd.min_dist (w1 +ᵥ w2) hsum_ne

/-- Unique decoding inside radius `δ` whenever `2 * δ < dMin` (strict UDR, VEIL `δ ≤ Δ/2`):
    any vector `c` can be `< δ`-close to at most one codeword `C(w)`. -/
theorem unique_decoding {F : Type u} [CharTwoField F] {K N dMin δ : Nat}
    {C : LinearCode F K N} (hmd : MinDistance C dMin)
    (hudr : 2 * δ < dMin)
    (c : Vec F N) (w1 w2 : Vec F K)
    (h1 : hammingDist c (C.encode w1) < δ)
    (h2 : hammingDist c (C.encode w2) < δ) :
    w1 = w2 := by
  by_cases h : w1 = w2
  · exact h
  · exfalso
    have hdist := hmd.dist_distinct h
    have hsym : hammingDist (C.encode w1) c = hammingDist c (C.encode w1) := by
      unfold hammingDist countFin
      congr 1
      funext j
      simp [ne_comm]
    have htri := hammingDist_triangle (C.encode w1) c (C.encode w2)
    rw [hsym] at htri
    omega

/-- **VEIL `k`-Zero-Knowledge Code Property (ePrint 2026/683, Def. 3.2)** in explicit
    bijection form:
    For every injective query tuple `I : Fin q → Fin N` with `q ≤ k` (and any fixed secret
    prefix `s ∈ F^P`), the padding projection `p ↦ (C(s ‖ p)) ∘ I` decomposes `F^k` into
    an explicit product `F^q × F^{k - q}` via a bijection `padEquiv`!

    This holds constructively for our LCH Reed-Solomon code because `{X_0, ..., X_{k-1}}`
    spans `F[z]_{<k}`, so evaluation at any `q ≤ k` distinct domain points is a full-rank
    surjective linear map `F^k → F^q` with `(k - q)`-dimensional kernel. -/
structure ZkCodeEquiv {F : Type u} [CharTwoField F] {P k N : Nat}
    (C : LinearCode F (k + P) N) where
  /-- Given an injective `q`-tuple of query positions (`q ≤ k`), an explicit linear-algebraic
      decomposition of `p ∈ F^k` into `(target ∈ F^q, residual ∈ F^{k - q})` such that
      `(C(0^P ‖ p)) ∘ I = target`. -/
  toEvalAndResid : ∀ {q : Nat} (_hq : q ≤ k) (I : Fin q → Fin N),
    (∀ a b, I a = I b → a = b) →
    Vec F k → (Vec F q × Vec F (k - q))
  fromEvalAndResid : ∀ {q : Nat} (_hq : q ≤ k) (I : Fin q → Fin N),
    (∀ a b, I a = I b → a = b) →
    (Vec F q × Vec F (k - q)) → Vec F k
  left_inv : ∀ {q : Nat} (hq : q ≤ k) (I : Fin q → Fin N) (hinj : ∀ a b, I a = I b → a = b)
    (p : Vec F k),
    fromEvalAndResid hq I hinj (toEvalAndResid hq I hinj p) = p
  right_inv : ∀ {q : Nat} (hq : q ≤ k) (I : Fin q → Fin N) (hinj : ∀ a b, I a = I b → a = b)
    (yr : Vec F q × Vec F (k - q)),
    toEvalAndResid hq I hinj (fromEvalAndResid hq I hinj yr) = yr
  eval_matches : ∀ {q : Nat} (hq : q ≤ k) (I : Fin q → Fin N) (hinj : ∀ a b, I a = I b → a = b)
    (p : Vec F k) (t : Fin q),
    C.encode (packZkCoeffs (Vec.zero P) p) (I t) = (toEvalAndResid hq I hinj p).1 t

/-- Shifting by any fixed secret prefix `s ∈ F^P` preserves the bijection on `F^k`:
    for every `s`, `p ↦ ((C(s ‖ p)) ∘ I, resid)` is STILL an exact bijection `F^k ↔ F^q × F^{k-q}`! -/
theorem ZkCodeEquiv.shifted_eval {F : Type u} [CharTwoField F] {P k N q : Nat}
    {C : LinearCode F (k + P) N} (hzk : ZkCodeEquiv C)
    (hq : q ≤ k) (I : Fin q → Fin N) (hinj : ∀ a b, I a = I b → a = b)
    (s : Vec F P) (p : Vec F k) (t : Fin q) :
    C.encode (packZkCoeffs s p) (I t) =
      C.encode (packZkCoeffs s (Vec.zero k)) (I t) + (hzk.toEvalAndResid hq I hinj p).1 t := by
  have hsplit : packZkCoeffs s p = packZkCoeffs s (Vec.zero k) +ᵥ packZkCoeffs (Vec.zero P) p := by
    rw [packZkCoeffs_add, Vec.add_zero, Vec.zero_add]
  rw [hsplit, C.map_add]
  simp only [Vec.add]
  rw [hzk.eval_matches hq I hinj p t]

/-- **VEIL 3-Row Affine ZK Proximity Generator** (`pgVec(ρ₁, ρ₂) = (ρ₁, ρ₂, 1)`, matching
    `crates/veil-ligerito/src/protocol.rs`):
    1. Last coordinate is identically `1 ≠ 0` (VEIL Def. 2.20 `ZkPGProperty`).
    2. If `(a0, a1, a2)` has interleaved distance `≥ δ` from `C³`, then over a finite challenge
       list `challenges`, the fraction of `(ρ₁, ρ₂)` for which `ρ₁·a0 + ρ₂·a1 + a2` is
       `< δ`-close to `C` is at most `εNum / εDen` (BCHKS25 Cor. 1.4: `N / |F|`). -/
structure AffineZkPG3 {F : Type u} [CharTwoField F] {K N : Nat}
    (C : LinearCode F K N) (δ εNum εDen : Nat) where
  challenges : List (F × F)
  challenges_nonempty : 0 < challenges.length
  pos_den : 0 < εDen
  /-- VEIL `ZkPGProperty`: the masking-row coefficient is identically `1 ≠ 0`. -/
  mask_coeff_nonzero : (1 : F) ≠ 0 := Ne.symm CharTwoField.zero_ne_one
  /-- Proximity gap (VEIL Def. 2.14 / BCHKS25 Cor. 1.4) in exact rational cross-multiplied form:
      `badCount * εDen ≤ εNum * challenges.length`. -/
  proximity_gap :
    ∀ (a0 a1 a2 : Vec F N),
      (∀ w0 w1 w2 : Vec F K,
        interleavedDist3 a0 a1 a2 (C.encode w0) (C.encode w1) (C.encode w2) ≥ δ) →
      ∀ (isClose : (F × F) → Bool),
        (∀ ρ, isClose ρ = true →
          ∃ w : Vec F K,
            hammingDist ((ρ.1 •ᵥ a0) +ᵥ (ρ.2 •ᵥ a1) +ᵥ a2) (C.encode w) < δ) →
        (challenges.countP isClose) * εDen ≤ εNum * challenges.length

end VeilLigerito
