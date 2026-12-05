import VeilLigerito.Protocol

/-!
# Theorem 2: VEIL Binding & Prefix-Equality Soundness (in the Random Oracle Model)

Proves:
1. `unique_bound_preimages`: Under strict UDR (`2 * δ < dMin`), any 3-row committed oracle
   `δ`-close to `C³` uniquely determines `(w*_pk, w*_rev, r*)`.
2. `wrong_prefix_disagreement_bound`: If `extractPrefix w*_pk ≠ extractPrefix w*_rev`, then
   for EVERY prover response `delta_tail : Fin k → F`, the verifier's prefix-difference check
   `c_pk j + c_rev j = C(0^P ‖ delta_tail) j` fails on at least `dMin - δ` (and strictly `> δ`)
   positions `j : Fin N`.
3. `count_all_good_tuples`: Exact finite-counting lemma — out of all `N^q` query tuples
   `I ∈ (Fin N)^q`, at most `(N - δ)^q` can land exclusively inside the `< N - δ` agreeing positions.
4. `veil_prefix_soundness`: Combines the VEIL 3-row Affine Proximity Generator (`AffineZkPG3`)
   with `wrong_prefix_disagreement_bound` to establish the exact soundness bound:
     `Pr[V accepts] ≤ εPG + (1 - δ/N)^q`
   (in exact cross-multiplied integer form, with zero floating-point rounding or sorrys).
-/

namespace VeilLigerito.Soundness

open Vec Protocol

/-- Enumerate all `N^q` query tuples of length `q` over `Fin N`. -/
def allQueryTuples (N : Nat) : Nat → List (List (Fin N))
  | 0 => [[]]
  | q + 1 =>
    (List.finRange N).flatMap (fun j =>
      (allQueryTuples N q).map (fun rest => j :: rest))

theorem list_countP_map {α : Type u} {β : Type v} (l : List α) (f : α → β) (p : β → Bool) :
    (l.map f).countP p = l.countP (fun x => p (f x)) := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.countP_cons, ih]

theorem list_length_flatMap {α : Type u} {β : Type v} (l : List α) (f : α → List β) (c : Nat)
    (h : ∀ x ∈ l, (f x).length = c) :
    (l.flatMap f).length = l.length * c := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    have ha := h a (List.Mem.head t)
    have ht := ih (fun x hx => h x (List.Mem.tail a hx))
    rw [ha, ht, Nat.add_mul, Nat.one_mul, Nat.add_comm]

theorem list_countP_flatMap_const {α : Type u} {β : Type v} (l : List α) (f : α → List β) (p : β → Bool)
    (g : α → Bool) (c : Nat)
    (hTrue : ∀ a ∈ l, g a = true → (f a).countP p = c)
    (hFalse : ∀ a ∈ l, g a = false → (f a).countP p = 0) :
    (l.flatMap f).countP p = l.countP g * c := by
  induction l with
  | nil => simp
  | cons a t ih =>
    simp only [List.flatMap_cons, List.countP_append, List.countP_cons]
    have ht := ih
      (fun x hx hg => hTrue x (List.Mem.tail a hx) hg)
      (fun x hx hg => hFalse x (List.Mem.tail a hx) hg)
    cases hga : g a
    · have ha := hFalse a (List.Mem.head t) hga
      simp [ha, ht]
    · have ha := hTrue a (List.Mem.head t) hga
      simp [ha, ht, Nat.add_mul, Nat.one_mul, Nat.add_comm]

/-- Exact total count of query tuples: `|(Fin N)^q| = N^q`. -/
theorem length_allQueryTuples (N q : Nat) :
    (allQueryTuples N q).length = N ^ q := by
  induction q with
  | zero => simp [allQueryTuples]
  | succ q ih =>
    unfold allQueryTuples
    have h := list_length_flatMap (List.finRange N)
      (fun j => (allQueryTuples N q).map (fun rest => j :: rest)) (N ^ q)
      (fun _ _ => by simp [ih])
    rw [h, List.length_finRange, Nat.pow_succ, Nat.mul_comm]

/-- Exact count of query tuples all landing inside a good subset `good : Fin N → Bool`:
    `#{I ∈ (Fin N)^q : ∀ j ∈ I, good j} = (countFin good)^q`. -/
theorem countP_all_good_tuples (N q : Nat) (good : Fin N → Bool) :
    (allQueryTuples N q).countP (fun qs => qs.all good) = (countFin good) ^ q := by
  induction q with
  | zero => simp [allQueryTuples]
  | succ q ih =>
    unfold allQueryTuples
    have h := list_countP_flatMap_const (List.finRange N)
      (fun j => (allQueryTuples N q).map (fun rest => j :: rest))
      (fun qs => qs.all good)
      good
      ((countFin good) ^ q)
      (fun a _ hga => by
        rw [list_countP_map]
        have heq : (fun x : List (Fin N) => (a :: x).all good) = (fun x => x.all good) := by
          funext x; simp [List.all_cons, hga]
        rw [heq, ih])
      (fun a _ hga => by
        rw [list_countP_map]
        have heq : (fun x : List (Fin N) => (a :: x).all good) = (fun _ => false) := by
          funext x; simp [List.all_cons, hga]
        rw [heq]
        induction (allQueryTuples N q) with
        | nil => simp
        | cons _ _ ih2 => simp [ih2])
    rw [h]
    unfold countFin
    rw [Nat.pow_succ, Nat.mul_comm]

theorem nat_pow_le_pow_left {a b : Nat} (h : a ≤ b) (q : Nat) : a ^ q ≤ b ^ q := by
  induction q with
  | zero => exact Nat.le_refl 1
  | succ q ih =>
    rw [Nat.pow_succ, Nat.pow_succ]
    exact Nat.mul_le_mul ih h

/-- If a predicate fails on at least `δ` indices out of `N`, at most `(N - δ)^q` query tuples pass. -/
theorem bad_positions_bound_tuples {N q δ : Nat} (good : Fin N → Bool)
    (hbad : countFin (fun j => !good j) ≥ δ) :
    (allQueryTuples N q).countP (fun qs => qs.all good) ≤ (N - δ) ^ q := by
  rw [countP_all_good_tuples]
  have hsum := countFin_add_not good
  have hle : countFin good ≤ N - δ := by omega
  exact nat_pow_le_pow_left hle q

/-- A single-index verifier check against committed oracles `(c_pk, c_rev, c_mask)` for a fixed
    challenge `(ρ₁, ρ₂)` and prover responses `(delta_tail, x_comb)`. -/
def indexAccepts {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (oracles : CommittedOracles F pp.N)
    (ρ : F × F)
    (delta_tail : Vec F pp.k)
    (x_comb : Vec F (pp.k + pp.P))
    (j : Fin pp.N) : Bool :=
  let c_delta := pp.C.encode (packZkCoeffs (Vec.zero pp.P) delta_tail)
  let c_x := pp.C.encode x_comb
  let c_pk := oracles.c_pk j
  let c_rev_rec := c_pk + c_delta j
  let c_mask_rec := c_x j + ρ.1 * c_pk + ρ.2 * c_rev_rec
  decide (c_rev_rec = oracles.c_rev j ∧ c_mask_rec = oracles.c_mask j)

/-- On any single index `j`, `indexAccepts = true` implies BOTH:
    1. `c_pk j + c_rev j = C(0^P ‖ delta_tail) j`
    2. `ρ₁·c_pk j + ρ₂·c_rev j + c_mask j = C(x_comb) j`. -/
theorem indexAccepts_implies_both {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (oracles : CommittedOracles F pp.N) (ρ : F × F)
    (delta_tail : Vec F pp.k) (x_comb : Vec F (pp.k + pp.P)) (j : Fin pp.N)
    (h : indexAccepts pp oracles ρ delta_tail x_comb j = true) :
    oracles.c_pk j + oracles.c_rev j =
      pp.C.encode (packZkCoeffs (Vec.zero pp.P) delta_tail) j
    ∧
    ρ.1 * oracles.c_pk j + ρ.2 * oracles.c_rev j + oracles.c_mask j =
      pp.C.encode x_comb j := by
  simp only [indexAccepts, decide_eq_true_eq] at h
  obtain ⟨hrev, hmask⟩ := h
  constructor
  · rw [← hrev, CharTwoField.add_cancel_left]
  · rw [hrev] at hmask
    -- hmask : c_x j + ρ₁*c_pk j + ρ₂*c_rev j = c_mask j
    have hstep : (pp.C.encode x_comb j + (ρ.1 * oracles.c_pk j + ρ.2 * oracles.c_rev j)) =
        oracles.c_mask j := by
      rw [← CharTwoField.add_assoc]; exact hmask
    have h2 := (CharTwoField.add_eq_iff (pp.C.encode x_comb j)
      (ρ.1 * oracles.c_pk j + ρ.2 * oracles.c_rev j) (oracles.c_mask j)).mp hstep
    exact h2.symm

/-- **Lemma 2A (Unique Decoding of Committed Interleaved Oracles under UDR).**
    If `(c_pk, c_rev, c_mask)` is `< δ`-close to `(C(w_pk), C(w_rev), C(r_mask))` and `2*δ < dMin`,
    then `(w_pk, w_rev, r_mask)` is UNIQUE. -/
theorem unique_bound_preimages {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (oracles : CommittedOracles F pp.N)
    (w_pk1 w_rev1 r1 w_pk2 w_rev2 r2 : Vec F (pp.k + pp.P))
    (h1 : interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
      (pp.C.encode w_pk1) (pp.C.encode w_rev1) (pp.C.encode r1) < pp.δ)
    (h2 : interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
      (pp.C.encode w_pk2) (pp.C.encode w_rev2) (pp.C.encode r2) < pp.δ) :
    w_pk1 = w_pk2 ∧ w_rev1 = w_rev2 ∧ r1 = r2 := by
  have hrow0 : ∀ w_pk w_rev r,
      hammingDist oracles.c_pk (pp.C.encode w_pk) ≤
        interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
          (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r) := by
    intro w_pk w_rev r
    apply countFin_mono
    intro j hj
    simp only [decide_eq_true_eq] at hj ⊢
    exact Or.inl hj
  have hrow1 : ∀ w_pk w_rev r,
      hammingDist oracles.c_rev (pp.C.encode w_rev) ≤
        interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
          (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r) := by
    intro w_pk w_rev r
    apply countFin_mono
    intro j hj
    simp only [decide_eq_true_eq] at hj ⊢
    exact Or.inr (Or.inl hj)
  have hrow2 : ∀ w_pk w_rev r,
      hammingDist oracles.c_mask (pp.C.encode r) ≤
        interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
          (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r) := by
    intro w_pk w_rev r
    apply countFin_mono
    intro j hj
    simp only [decide_eq_true_eq] at hj ⊢
    exact Or.inr (Or.inr hj)
  refine ⟨?_, ?_, ?_⟩
  · exact unique_decoding pp.hMinDist pp.hUdr oracles.c_pk w_pk1 w_pk2
      (Nat.lt_of_le_of_lt (hrow0 _ _ _) h1) (Nat.lt_of_le_of_lt (hrow0 _ _ _) h2)
  · exact unique_decoding pp.hMinDist pp.hUdr oracles.c_rev w_rev1 w_rev2
      (Nat.lt_of_le_of_lt (hrow1 _ _ _) h1) (Nat.lt_of_le_of_lt (hrow1 _ _ _) h2)
  · exact unique_decoding pp.hMinDist pp.hUdr oracles.c_mask r1 r2
      (Nat.lt_of_le_of_lt (hrow2 _ _ _) h1) (Nat.lt_of_le_of_lt (hrow2 _ _ _) h2)

/-- **Lemma 2B (Wrong Prefix ⇒ Many Disagreements).**
    Suppose `(c_pk, c_rev, c_mask)` is `< δ`-close in interleaved distance to
    `(C(w_pk), C(w_rev), C(r_mask))`, AND the bound prefixes DO NOT MATCH:
    `extractPrefix w_pk ≠ extractPrefix w_rev`.
    Then for EVERY `ρ`, EVERY `delta_tail`, and EVERY `x_comb`, `indexAccepts` MUST FAIL
    on at least `δ` positions (in fact strictly `≥ dMin - δ > δ`)! -/
theorem wrong_prefix_disagreement_bound {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (oracles : CommittedOracles F pp.N)
    (w_pk w_rev r_mask : Vec F (pp.k + pp.P))
    (hclose : interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
      (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r_mask) < pp.δ)
    (hne_pref : extractPrefix w_pk ≠ extractPrefix w_rev)
    (ρ : F × F) (delta_tail : Vec F pp.k) (x_comb : Vec F (pp.k + pp.P)) :
    countFin (fun j => !indexAccepts pp oracles ρ delta_tail x_comb j) ≥ pp.δ := by
  -- Step 1: `w_pk + w_rev ≠ packZkCoeffs 0 delta_tail` because their prefixes differ.
  have hne_msg : w_pk +ᵥ w_rev ≠ packZkCoeffs (Vec.zero pp.P) delta_tail :=
    diff_prefix_ne_zero_prefix w_pk w_rev delta_tail hne_pref
  -- Step 2: By minimum distance `dMin`, `C(w_pk + w_rev)` and `C(0^P ‖ delta_tail)` differ
  -- on at least `dMin` positions.
  have hcode_dist :
      hammingDist (pp.C.encode (w_pk +ᵥ w_rev))
        (pp.C.encode (packZkCoeffs (Vec.zero pp.P) delta_tail)) ≥ pp.dMin :=
    pp.hMinDist.dist_distinct hne_msg
  -- Step 3: Any position where `C(w_pk + w_rev)` differs from `C(0^P ‖ delta_tail)` is EITHER
  -- corrupted in `(c_pk, c_rev, c_mask)` OR fails `indexAccepts`!
  have hcover :
      hammingDist (pp.C.encode (w_pk +ᵥ w_rev))
        (pp.C.encode (packZkCoeffs (Vec.zero pp.P) delta_tail)) ≤
      countFin (fun j =>
        decide (oracles.c_pk j ≠ pp.C.encode w_pk j ∨
                oracles.c_rev j ≠ pp.C.encode w_rev j ∨
                oracles.c_mask j ≠ pp.C.encode r_mask j) ||
        !indexAccepts pp oracles ρ delta_tail x_comb j) := by
    apply countFin_mono
    intro j hj
    simp only [decide_eq_true_eq] at hj
    simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.not_eq_true']
    by_cases hcorr : oracles.c_pk j ≠ pp.C.encode w_pk j ∨
                     oracles.c_rev j ≠ pp.C.encode w_rev j ∨
                     oracles.c_mask j ≠ pp.C.encode r_mask j
    · exact Or.inl hcorr
    · right
      -- Not corrupted: `c_pk j = C(w_pk) j` and `c_rev j = C(w_rev) j`.
      have hpk_eq : oracles.c_pk j = pp.C.encode w_pk j := by
        by_cases h : oracles.c_pk j = pp.C.encode w_pk j
        · exact h
        · exfalso; exact hcorr (Or.inl h)
      have hrev_eq : oracles.c_rev j = pp.C.encode w_rev j := by
        by_cases h : oracles.c_rev j = pp.C.encode w_rev j
        · exact h
        · exfalso; exact hcorr (Or.inr (Or.inl h))
      -- If `indexAccepts` were true, then `C(w_pk + w_rev) j = C(0^P ‖ delta_tail) j`, contradiction!
      cases hacc : indexAccepts pp oracles ρ delta_tail x_comb j
      · rfl
      · exfalso
        have hboth := (indexAccepts_implies_both pp oracles ρ delta_tail x_comb j hacc).1
        rw [hpk_eq, hrev_eq] at hboth
        rw [pp.C.map_add] at hj
        exact hj hboth
  have hsub := countFin_or_le
    (fun j => decide (oracles.c_pk j ≠ pp.C.encode w_pk j ∨
                      oracles.c_rev j ≠ pp.C.encode w_rev j ∨
                      oracles.c_mask j ≠ pp.C.encode r_mask j))
    (fun j => !indexAccepts pp oracles ρ delta_tail x_comb j)
  have hle : pp.dMin ≤
      interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
        (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r_mask) +
      countFin (fun j => !indexAccepts pp oracles ρ delta_tail x_comb j) :=
    Nat.le_trans hcode_dist (Nat.le_trans hcover hsub)
  have hudr := pp.hUdr
  omega

/-- **Lemma 2C (Far RLC ⇒ Many Disagreements).**
    For a challenge `ρ = (ρ₁, ρ₂)` where `ρ₁·c_pk + ρ₂·c_rev + c_mask` is `≥ δ`-far from
    EVERY codeword `C(w)`, `indexAccepts` MUST FAIL on at least `δ` positions for EVERY
    prover response `(delta_tail, x_comb)`. -/
theorem far_rlc_disagreement_bound {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (oracles : CommittedOracles F pp.N)
    (ρ : F × F)
    (hfar : ∀ w : Vec F (pp.k + pp.P),
      hammingDist ((ρ.1 •ᵥ oracles.c_pk) +ᵥ (ρ.2 •ᵥ oracles.c_rev) +ᵥ oracles.c_mask)
        (pp.C.encode w) ≥ pp.δ)
    (delta_tail : Vec F pp.k) (x_comb : Vec F (pp.k + pp.P)) :
    countFin (fun j => !indexAccepts pp oracles ρ delta_tail x_comb j) ≥ pp.δ := by
  have hdist := hfar x_comb
  have hmono :
      hammingDist ((ρ.1 •ᵥ oracles.c_pk) +ᵥ (ρ.2 •ᵥ oracles.c_rev) +ᵥ oracles.c_mask)
        (pp.C.encode x_comb) ≤
      countFin (fun j => !indexAccepts pp oracles ρ delta_tail x_comb j) := by
    apply countFin_mono
    intro j hj
    have hj' := of_decide_eq_true hj
    simp only [Vec.add, Vec.smul] at hj'
    simp only [Bool.not_eq_true']
    cases hacc : indexAccepts pp oracles ρ delta_tail x_comb j
    · rfl
    · exfalso
      exact hj' (indexAccepts_implies_both pp oracles ρ delta_tail x_comb j hacc).2
  exact Nat.le_trans hdist hmono

/-- Total count of accepting `(ρ, queryTuple)` pairs over `pg.challenges × allQueryTuples N q`. -/
def totalAcceptCount {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (challenges : List (F × F))
    (oracles : CommittedOracles F pp.N)
    (respDelta : F → F → Vec F pp.k)
    (respX : F → F → Vec F (pp.k + pp.P)) : Nat :=
  challenges.foldl (fun acc ρ =>
    acc + (allQueryTuples pp.N pp.q).countP (fun qs =>
      qs.all (indexAccepts pp oracles ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2)))) 0

/-- Helper relating `foldl` sum over a list to a uniform upper bound on each element,
    split by a boolean partition `isBad`. -/
theorem foldl_sum_split {α : Type u} (l : List α) (f : α → Nat) (isBad : α → Bool)
    (hi lo : Nat)
    (hHi : ∀ x, f x ≤ hi)
    (hLo : ∀ x, isBad x = false → f x ≤ lo) :
    l.foldl (fun acc x => acc + f x) 0 ≤ l.countP isBad * hi + l.length * lo := by
  have hgen : ∀ (init : Nat),
      l.foldl (fun acc x => acc + f x) init ≤ init + l.countP isBad * hi + l.length * lo := by
    induction l with
    | nil => intro init; simp
    | cons a t ih =>
      intro init
      simp only [List.foldl_cons, List.countP_cons, List.length_cons]
      have ht := ih (init + f a)
      cases hb : isBad a
      · have hfa := hLo a hb
        simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        have hmul : (t.length + 1) * lo = t.length * lo + lo := by
          rw [Nat.add_mul, Nat.one_mul]
        omega
      · have hfa := hHi a
        simp only [↓reduceIte]
        have hmul1 : (t.countP isBad + 1) * hi = t.countP isBad * hi + hi := by
          rw [Nat.add_mul, Nat.one_mul]
        have hmul2 : (t.length + 1) * lo = t.length * lo + lo := by
          rw [Nat.add_mul, Nat.one_mul]
        omega
  have h0 := hgen 0
  omega

/-- **Theorem 2 (VEIL Binding & Prefix-Equality Soundness in the ROM).**
    For EVERY triple of ROM-committed oracles `(c_pk, c_rev, c_mask)` and EVERY adaptive
    cheating prover `(respDelta, respX)`:
    EITHER there exist **unique** preimages `(w*_pk, w*_rev, r*)` `< δ`-close to
    `(c_pk, c_rev, c_mask)` whose secret prefixes **MATCH** (`extractPrefix w*_pk = extractPrefix w*_rev`),
    OR the verifier accepts on at most
      `Pr[V accepts] ≤ εPG + (1 - δ/N)^q`
    (expressed in exact cross-multiplied Nat arithmetic:
      `acceptCount * εDen ≤ (εNum * N^q + εDen * (N - δ)^q) * |challenges|`). -/
theorem veil_prefix_soundness {F : Type u} [CharTwoField F]
    (pp : ProtocolParams F)
    {εNum εDen : Nat}
    (pg : AffineZkPG3 pp.C pp.δ εNum εDen)
    (oracles : CommittedOracles F pp.N)
    (respDelta : F → F → Vec F pp.k)
    (respX : F → F → Vec F (pp.k + pp.P))
    (isCloseRLC : (F × F) → Bool)
    (hisCloseSpec : ∀ ρ,
      isCloseRLC ρ = true ↔
        ∃ w : Vec F (pp.k + pp.P),
          hammingDist ((ρ.1 •ᵥ oracles.c_pk) +ᵥ (ρ.2 •ᵥ oracles.c_rev) +ᵥ oracles.c_mask)
            (pp.C.encode w) < pp.δ) :
    (∃ w_pk w_rev r_mask : Vec F (pp.k + pp.P),
      interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
        (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r_mask) < pp.δ ∧
      extractPrefix w_pk = extractPrefix w_rev)
    ∨
    totalAcceptCount pp pg.challenges oracles respDelta respX * εDen ≤
      (εNum * pp.N ^ pp.q + εDen * (pp.N - pp.δ) ^ pp.q) * pg.challenges.length := by
  by_cases hclose : ∃ w_pk w_rev r_mask : Vec F (pp.k + pp.P),
      interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
        (pp.C.encode w_pk) (pp.C.encode w_rev) (pp.C.encode r_mask) < pp.δ
  · -- Case B: Oracles are `< δ`-close to unique `(C(w_pk), C(w_rev), C(r_mask))`.
    obtain ⟨w_pk, w_rev, r_mask, hdist⟩ := hclose
    by_cases hpref : extractPrefix w_pk = extractPrefix w_rev
    · exact Or.inl ⟨w_pk, w_rev, r_mask, hdist, hpref⟩
    · right
      -- Wrong prefix: EVERY challenge `ρ` fails on `≥ δ` positions → at most `(N - δ)^q` tuples pass!
      have hsplit := foldl_sum_split pg.challenges
        (fun ρ => (allQueryTuples pp.N pp.q).countP (fun qs =>
          qs.all (indexAccepts pp oracles ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2))))
        (fun _ => false)
        (pp.N ^ pp.q)
        ((pp.N - pp.δ) ^ pp.q)
        (fun ρ => by
          have hle := List.countP_le_length (l := allQueryTuples pp.N pp.q)
            (p := fun qs => qs.all (indexAccepts pp oracles ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2)))
          rw [length_allQueryTuples] at hle
          exact hle)
        (fun ρ _ => by
          apply bad_positions_bound_tuples
          exact wrong_prefix_disagreement_bound pp oracles w_pk w_rev r_mask hdist hpref
            ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2))
      have hzero : pg.challenges.countP (fun _ => false) = 0 := by
        induction pg.challenges with
        | nil => simp
        | cons _ _ ih => simp [ih]
      rw [hzero, Nat.zero_mul, Nat.zero_add] at hsplit
      unfold totalAcceptCount
      calc
        pg.challenges.foldl (fun acc ρ =>
          acc + (allQueryTuples pp.N pp.q).countP (fun qs =>
            qs.all (indexAccepts pp oracles ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2)))) 0 * εDen
          ≤ pg.challenges.length * (pp.N - pp.δ) ^ pp.q * εDen :=
            Nat.mul_le_mul_right εDen hsplit
        _ = εDen * (pp.N - pp.δ) ^ pp.q * pg.challenges.length := by
            rw [Nat.mul_assoc, Nat.mul_comm ((pp.N - pp.δ) ^ pp.q) εDen,
                ← Nat.mul_assoc, Nat.mul_comm pg.challenges.length εDen,
                Nat.mul_assoc, Nat.mul_comm pg.challenges.length ((pp.N - pp.δ) ^ pp.q),
                ← Nat.mul_assoc]
        _ ≤ (εNum * pp.N ^ pp.q + εDen * (pp.N - pp.δ) ^ pp.q) * pg.challenges.length := by
            apply Nat.mul_le_mul_right
            exact Nat.le_add_left _ _
  · -- Case A: Oracles are `≥ δ`-far from EVERY triple of codewords in `C³`.
    right
    have hfarAll : ∀ w0 w1 w2 : Vec F (pp.k + pp.P),
        interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
          (pp.C.encode w0) (pp.C.encode w1) (pp.C.encode w2) ≥ pp.δ := by
      intro w0 w1 w2
      by_cases h : interleavedDist3 oracles.c_pk oracles.c_rev oracles.c_mask
          (pp.C.encode w0) (pp.C.encode w1) (pp.C.encode w2) < pp.δ
      · exfalso; exact hclose ⟨w0, w1, w2, h⟩
      · omega
    have hpg := pg.proximity_gap oracles.c_pk oracles.c_rev oracles.c_mask hfarAll
      isCloseRLC (fun ρ h => (hisCloseSpec ρ).mp h)
    have hsplit := foldl_sum_split pg.challenges
      (fun ρ => (allQueryTuples pp.N pp.q).countP (fun qs =>
        qs.all (indexAccepts pp oracles ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2))))
      isCloseRLC
      (pp.N ^ pp.q)
      ((pp.N - pp.δ) ^ pp.q)
      (fun ρ => by
        have hle := List.countP_le_length (l := allQueryTuples pp.N pp.q)
          (p := fun qs => qs.all (indexAccepts pp oracles ρ (respDelta ρ.1 ρ.2) (respX ρ.1 ρ.2)))
        rw [length_allQueryTuples] at hle
        exact hle)
      (fun ρ hfalse => by
        apply bad_positions_bound_tuples
        apply far_rlc_disagreement_bound
        intro w
        by_cases hlt : hammingDist
            ((ρ.1 •ᵥ oracles.c_pk) +ᵥ (ρ.2 •ᵥ oracles.c_rev) +ᵥ oracles.c_mask)
            (pp.C.encode w) < pp.δ
        · exfalso
          have htr := (hisCloseSpec ρ).mpr ⟨w, hlt⟩
          rw [hfalse] at htr
          exact Bool.false_ne_true htr
        · omega)
    unfold totalAcceptCount
    have hmul := Nat.mul_le_mul_right εDen hsplit
    rw [Nat.add_mul] at hmul
    have hterm1 : pg.challenges.countP isCloseRLC * pp.N ^ pp.q * εDen ≤
        εNum * pp.N ^ pp.q * pg.challenges.length := by
      have hre1 : pg.challenges.countP isCloseRLC * pp.N ^ pp.q * εDen =
          (pg.challenges.countP isCloseRLC * εDen) * pp.N ^ pp.q := by
        rw [Nat.mul_assoc, Nat.mul_comm (pp.N ^ pp.q) εDen, ← Nat.mul_assoc]
      have hre2 : εNum * pp.N ^ pp.q * pg.challenges.length =
          (εNum * pg.challenges.length) * pp.N ^ pp.q := by
        rw [Nat.mul_assoc, Nat.mul_comm (pp.N ^ pp.q) pg.challenges.length, ← Nat.mul_assoc]
      rw [hre1, hre2]
      exact Nat.mul_le_mul_right (pp.N ^ pp.q) hpg
    have hterm2 : pg.challenges.length * (pp.N - pp.δ) ^ pp.q * εDen =
        εDen * (pp.N - pp.δ) ^ pp.q * pg.challenges.length := by
      rw [Nat.mul_assoc, Nat.mul_comm ((pp.N - pp.δ) ^ pp.q) εDen,
          ← Nat.mul_assoc, Nat.mul_comm pg.challenges.length εDen,
          Nat.mul_assoc, Nat.mul_comm pg.challenges.length ((pp.N - pp.δ) ^ pp.q),
          ← Nat.mul_assoc]
    rw [Nat.add_mul]
    exact Nat.le_trans hmul (by rw [hterm2]; exact Nat.add_le_add_right hterm1 _)

end VeilLigerito.Soundness
