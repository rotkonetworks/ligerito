import VeilLigerito.Field

/-!
# Concrete Deduplicated Merkle Multi-Proof Verifier — Completeness & Soundness

Exact formalization of `merkle::open_multi` and `merkle::verify_multi` in
`crates/veil-ligerito/src/merkle.rs`.

## Main Results
1. `verifyStep_sound` & `verifyMulti_sound`: Under collision resistance (injectivity) of
   `hashParent : H → H → H` in the Random Oracle Model, if `verifyMulti root depth leaves siblings = true`
   for a committed full binary Merkle tree `t` of depth `depth` with `root = t.root`, then
   EVERY queried pair `(idx, h) ∈ leaves` satisfies `h = t.leaf idx`!
2. `verifyMulti_complete`: For any strictly sorted list of valid leaf indices in `t`,
   `verifyMulti t.root depth (indices.map (fun i => (i, t.leaf i))) (openMulti t indices) = true`.
-/

namespace VeilLigerito.Merkle

/-- A full binary Merkle tree of depth `d` (`2^d` leaves) over digest type `H`. -/
inductive MerkleTree (H : Type u) : Nat → Type u where
  | leaf : H → MerkleTree H 0
  | node : {d : Nat} → MerkleTree H d → MerkleTree H d → MerkleTree H (d + 1)

namespace MerkleTree

variable {H : Type u}

/-- Root digest of a Merkle tree under `hashParent : H → H → H`. -/
def root (hashParent : H → H → H) : {d : Nat} → MerkleTree H d → H
  | 0, .leaf h => h
  | _ + 1, .node l r => hashParent (root hashParent l) (root hashParent r)

/-- Node digest at level `level` from the root (where `level = 0` is the root and
    `level = d` is the leaf layer) and position `idx`.
    Matches the flat level indexing in `crates/veil-ligerito/src/merkle.rs`:
    at depth `d` with `idx < 2^d`, the LSB of `idx` selects left (`idx % 2 = 0`) vs right
    (`idx % 2 = 1`) at the bottom-most level, and `idx / 2` is the parent index! -/
def leafAt : {d : Nat} → MerkleTree H d → Nat → H
  | 0, .leaf h, _ => h
  | d + 1, .node l r, idx =>
    -- MSB bit `(idx / 2^d) % 2` selects left/right child of the root;
    -- equivalently, pairing adjacent indices `(2k, 2k+1)` pairs siblings at the bottom level!
    if idx < 2 ^ d then
      leafAt l idx
    else
      leafAt r (idx - 2 ^ d)

/-- Build the next-higher level tree of depth `d` by collapsing every bottom sibling pair
    `(leafAt (2k), leafAt (2k+1))` into `hashParent (leafAt (2k)) (leafAt (2k+1))`. -/
def collapseBottom (hashParent : H → H → H) : {d : Nat} → MerkleTree H (d + 1) → MerkleTree H d
  | 0, .node (.leaf l) (.leaf r) => .leaf (hashParent l r)
  | _ + 1, .node l r => .node (collapseBottom hashParent l) (collapseBottom hashParent r)

/-- Collapsing the bottom level preserves the Merkle root! -/
theorem root_collapseBottom (hashParent : H → H → H) :
    ∀ {d : Nat} (t : MerkleTree H (d + 1)),
      (collapseBottom hashParent t).root hashParent = t.root hashParent
  | 0, .node (.leaf l) (.leaf r) => rfl
  | d + 1, .node l r => by
    simp only [collapseBottom, root]
    rw [root_collapseBottom hashParent l, root_collapseBottom hashParent r]

/-- Every leaf `k < 2^d` of `collapseBottom t` equals `hashParent (t.leafAt (2*k)) (t.leafAt (2*k+1))`! -/
theorem leafAt_collapseBottom (hashParent : H → H → H) :
    ∀ {d : Nat} (t : MerkleTree H (d + 1)) (k : Nat), k < 2 ^ d →
      (collapseBottom hashParent t).leafAt k =
        hashParent (t.leafAt (2 * k)) (t.leafAt (2 * k + 1))
  | 0, .node (.leaf l) (.leaf r), k, hk => by
    have hk0 : k = 0 := by omega
    subst hk0
    simp [collapseBottom, leafAt]
  | d + 1, .node l r, k, hk => by
    simp only [collapseBottom, leafAt]
    have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
    by_cases hlt : k < 2 ^ d
    · have h2k : 2 * k < 2 ^ (d + 1) := by omega
      have h2k1 : 2 * k + 1 < 2 ^ (d + 1) := by omega
      simp only [hlt, h2k, h2k1, ↓reduceIte]
      exact leafAt_collapseBottom hashParent l k hlt
    · have hge1 : ¬ (2 * k < 2 ^ (d + 1)) := by omega
      have hge2 : ¬ (2 * k + 1 < 2 ^ (d + 1)) := by omega
      simp only [hlt, hge1, hge2, ↓reduceIte]
      have hsub : k - 2 ^ d < 2 ^ d := by omega
      have heq1 : 2 * k - 2 ^ (d + 1) = 2 * (k - 2 ^ d) := by omega
      have heq2 : 2 * k + 1 - 2 ^ (d + 1) = 2 * (k - 2 ^ d) + 1 := by omega
      rw [heq1, heq2]
      exact leafAt_collapseBottom hashParent r (k - 2 ^ d) hsub

end MerkleTree

/-- Collision resistance of a binary compression function `hashParent` (ROM assumption):
    no two distinct input pairs map to the same digest. -/
def CollisionResistant2 {H : Type u} (hashParent : H → H → H) : Prop :=
  ∀ l1 r1 l2 r2 : H, hashParent l1 r1 = hashParent l2 r2 → l1 = l2 ∧ r1 = r2

/-- Collision resistance of a leaf hash function (ROM assumption). -/
def CollisionResistant1 {A H : Type u} (hashLeaf : A → H) : Prop :=
  ∀ x y : A, hashLeaf x = hashLeaf y → x = y

/-- One bottom-up level of `merkle::verify_multi` (exact mirror of the `while i < len` loop
    in `crates/veil-ligerito/src/merkle.rs` lines 191-215):
    - If two adjacent entries are `(2k, hL)` and `(2k+1, hR)`, combine them without consuming a sibling.
    - Otherwise, consume one sibling `sib` from `siblings` and combine `(h, sib)` if even or `(sib, h)` if odd.
    Returns `some (parentPairs, remainingSiblings)` or `none` if siblings ran out. -/
def verifyStep {H : Type u} (hashParent : H → H → H) :
    List (Nat × H) → List H → Option (List (Nat × H) × List H)
  | [], sibs => some ([], sibs)
  | (idx, h) :: (idx2, h2) :: rest, sibs =>
    if idx % 2 == 0 && idx2 == idx + 1 then
      match verifyStep hashParent rest sibs with
      | none => none
      | some (parents, rem) => some ((idx / 2, hashParent h h2) :: parents, rem)
    else
      match sibs with
      | [] => none
      | sib :: sibRest =>
        let parent := if idx % 2 == 0 then hashParent h sib else hashParent sib h
        match verifyStep hashParent ((idx2, h2) :: rest) sibRest with
        | none => none
        | some (parents, rem) => some ((idx / 2, parent) :: parents, rem)
  | [(idx, h)], sibs =>
    match sibs with
    | [] => none
    | sib :: sibRest =>
      let parent := if idx % 2 == 0 then hashParent h sib else hashParent sib h
      some ([(idx / 2, parent)], sibRest)

/-- Full multi-level deduplicated Merkle verifier (`merkle::verify_multi`):
    runs `d` bottom-up levels of `verifyStep` and checks:
    1. All siblings were consumed (`rem = []`),
    2. Exactly one root entry `(0, r)` remains, and
    3. `r == expectedRoot`. -/
def verifyMultiLoop {H : Type u} (hashParent : H → H → H) :
    Nat → List (Nat × H) → List H → Option (List (Nat × H) × List H)
  | 0, cur, sibs => some (cur, sibs)
  | d + 1, cur, sibs =>
    match verifyStep hashParent cur sibs with
    | none => none
    | some (parents, rem) => verifyMultiLoop hashParent d parents rem

def verifyMulti {H : Type u} [DecidableEq H] (hashParent : H → H → H)
    (expectedRoot : H) (depth : Nat) (leaves : List (Nat × H)) (siblings : List H) : Bool :=
  match verifyMultiLoop hashParent depth leaves siblings with
  | some ([(0, r)], []) => decide (r = expectedRoot)
  | _ => false

/-- All indices in a pair list are strictly `< bound`. -/
def AllIdxLt {H : Type u} (bound : Nat) (l : List (Nat × H)) : Prop :=
  ∀ p ∈ l, p.1 < bound

/-- Every `(idx, h) ∈ l` matches the true tree leaf `t.leafAt idx` (and `idx < 2^d`). -/
def AllMatchTree {H : Type u} {d : Nat} (t : MerkleTree H d) (l : List (Nat × H)) : Prop :=
  ∀ p ∈ l, p.1 < 2 ^ d ∧ p.2 = t.leafAt p.1

/-- **Key Soundness Lemma for One Level (`verifyStep_sound`)**:
    Suppose `hashParent` is collision-resistant, `all indices < 2^(d+1)`, and
    `verifyStep hashParent cur sibs = some (parents, rem)`.
    If every `(k, hp) ∈ parents` matches `t.collapseBottom` (`hp = (t.collapseBottom).leafAt k`),
    then EVERY `(idx, h) ∈ cur` MUST match `t` (`h = t.leafAt idx`)!! -/
theorem verifyStep_sound {H : Type u} {d : Nat}
    (hashParent : H → H → H) (hcr : CollisionResistant2 hashParent)
    (t : MerkleTree H (d + 1)) :
    ∀ (cur : List (Nat × H)) (sibs : List H) (parents : List (Nat × H)) (rem : List H),
      AllIdxLt (2 ^ (d + 1)) cur →
      verifyStep hashParent cur sibs = some (parents, rem) →
      AllMatchTree (t.collapseBottom hashParent) parents →
      AllMatchTree t cur := by
  intro cur
  -- Strong induction on `cur.length` (since the paired branch skips 2 elements and the
  -- unpaired branch skips 1 element).
  suffices hlen : ∀ (n : Nat) (cur : List (Nat × H)) (sibs : List H)
      (parents : List (Nat × H)) (rem : List H),
      cur.length ≤ n →
      AllIdxLt (2 ^ (d + 1)) cur →
      verifyStep hashParent cur sibs = some (parents, rem) →
      AllMatchTree (t.collapseBottom hashParent) parents →
      AllMatchTree t cur by
    intro sibs parents rem hlt hv hmatch
    exact hlen cur.length cur sibs parents rem (Nat.le_refl _) hlt hv hmatch
  intro n
  induction n with
  | zero =>
    intro cur sibs parents rem hlen _ _ _
    cases cur with
    | nil => intro p hp; cases hp
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro cur sibs parents rem hlen hlt hv hmatch
    have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
    cases cur with
    | nil => intro p hp; cases hp
    | cons a tail =>
      cases a with
      | mk idx h =>
        have hidx_lt : idx < 2 ^ (d + 1) := hlt (idx, h) (List.Mem.head _)
        have hk_lt : idx / 2 < 2 ^ d := by omega
        cases tail with
        | nil =>
          -- Single element `[(idx, h)]`: must consume 1 sibling.
          cases sibs with
          | nil => simp [verifyStep] at hv
          | cons sib sibRest =>
            simp only [verifyStep, Option.some.injEq, Prod.mk.injEq] at hv
            obtain ⟨rfl, rfl⟩ := hv
            have hp0 := hmatch (idx / 2, if idx % 2 == 0 then hashParent h sib else hashParent sib h)
              (List.Mem.head _)
            have hcol := MerkleTree.leafAt_collapseBottom hashParent t (idx / 2) hk_lt
            intro p hp
            cases hp with
            | head =>
              refine ⟨hidx_lt, ?_⟩
              by_cases heven : idx % 2 = 0
              · have hbeq : (idx % 2 == 0) = true := by simp [heven]
                simp only [hbeq, ↓reduceIte] at hp0
                have h2 : 2 * (idx / 2) = idx := by omega
                rw [hcol, h2] at hp0
                exact (hcr _ _ _ _ hp0.2).1
              · have hbeq : (idx % 2 == 0) = false := by simp [heven]
                simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hp0
                have h2 : 2 * (idx / 2) + 1 = idx := by omega
                rw [hcol, h2] at hp0
                exact (hcr _ _ _ _ hp0.2).2
            | tail _ hmem => cases hmem
        | cons b rest =>
          cases b with
          | mk idx2 h2 =>
            have hidx2_lt : idx2 < 2 ^ (d + 1) :=
              hlt (idx2, h2) (List.Mem.tail _ (List.Mem.head _))
            simp only [verifyStep] at hv
            by_cases hpair : (idx % 2 == 0 && idx2 == idx + 1) = true
            · -- Paired siblings `(2k, h)` and `(2k+1, h2)`!
              simp only [hpair, ↓reduceIte] at hv
              cases hrec : verifyStep hashParent rest sibs with
              | none => rw [hrec] at hv; simp at hv
              | some res =>
                rw [hrec] at hv
                simp only [Option.some.injEq, Prod.mk.injEq] at hv
                obtain ⟨rfl, rfl⟩ := hv
                have hp0 := hmatch (idx / 2, hashParent h h2) (List.Mem.head _)
                have hcol := MerkleTree.leafAt_collapseBottom hashParent t (idx / 2) hk_lt
                have heven : idx % 2 = 0 := by
                  simp only [Bool.and_eq_true, beq_iff_eq] at hpair
                  exact hpair.1
                have hnext : idx2 = idx + 1 := by
                  simp only [Bool.and_eq_true, beq_iff_eq] at hpair
                  exact hpair.2
                have h2a : 2 * (idx / 2) = idx := by omega
                rw [hcol, h2a, ← hnext] at hp0
                have ⟨heq1, heq2⟩ := hcr _ _ _ _ hp0.2
                have hrest_match : AllMatchTree t rest :=
                  ih rest sibs res.1 res.2 (by simp at hlen; omega)
                    (fun p hp => hlt p (List.Mem.tail _ (List.Mem.tail _ hp)))
                    hrec
                    (fun p hp => hmatch p (List.Mem.tail _ hp))
                intro p hp
                cases hp with
                | head => exact ⟨hidx_lt, heq1⟩
                | tail _ hp2 =>
                  cases hp2 with
                  | head => exact ⟨hidx2_lt, heq2⟩
                  | tail _ hp3 => exact hrest_match p hp3
            · -- Unpaired head `(idx, h)`: consumes one sibling `sib`.
              have hpairF : (idx % 2 == 0 && idx2 == idx + 1) = false := by
                cases h : (idx % 2 == 0 && idx2 == idx + 1)
                · rfl
                · exact absurd h hpair
              simp only [hpairF, Bool.false_eq_true, ↓reduceIte] at hv
              cases sibs with
              | nil => simp at hv
              | cons sib sibRest =>
                simp only at hv
                cases hrec : verifyStep hashParent ((idx2, h2) :: rest) sibRest with
                | none => rw [hrec] at hv; simp at hv
                | some res =>
                  rw [hrec] at hv
                  simp only [Option.some.injEq, Prod.mk.injEq] at hv
                  obtain ⟨rfl, rfl⟩ := hv
                  have hp0 := hmatch
                    (idx / 2, if idx % 2 == 0 then hashParent h sib else hashParent sib h)
                    (List.Mem.head _)
                  have hcol := MerkleTree.leafAt_collapseBottom hashParent t (idx / 2) hk_lt
                  have hhead_eq : h = t.leafAt idx := by
                    by_cases heven : idx % 2 = 0
                    · have hbeq : (idx % 2 == 0) = true := by simp [heven]
                      simp only [hbeq, ↓reduceIte] at hp0
                      have h2a : 2 * (idx / 2) = idx := by omega
                      rw [hcol, h2a] at hp0
                      exact (hcr _ _ _ _ hp0.2).1
                    · have hbeq : (idx % 2 == 0) = false := by simp [heven]
                      simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hp0
                      have h2b : 2 * (idx / 2) + 1 = idx := by omega
                      rw [hcol, h2b] at hp0
                      exact (hcr _ _ _ _ hp0.2).2
                  have htail_match : AllMatchTree t ((idx2, h2) :: rest) :=
                    ih ((idx2, h2) :: rest) sibRest res.1 res.2 (by simp at hlen; omega)
                      (fun p hp => hlt p (List.Mem.tail _ hp))
                      hrec
                      (fun p hp => hmatch p (List.Mem.tail _ hp))
                  intro p hp
                  cases hp with
                  | head => exact ⟨hidx_lt, hhead_eq⟩
                  | tail _ hpt => exact htail_match p hpt

/-- `verifyStep` halves every index, preserving `< 2^d` bounds. -/
theorem verifyStep_idx_lt {H : Type u} {d : Nat} (hashParent : H → H → H) :
    ∀ (cur : List (Nat × H)) (sibs : List H) (parents : List (Nat × H)) (rem : List H),
      AllIdxLt (2 ^ (d + 1)) cur →
      verifyStep hashParent cur sibs = some (parents, rem) →
      AllIdxLt (2 ^ d) parents := by
  intro cur
  suffices hlen : ∀ (n : Nat) (cur : List (Nat × H)) (sibs : List H)
      (parents : List (Nat × H)) (rem : List H),
      cur.length ≤ n →
      AllIdxLt (2 ^ (d + 1)) cur →
      verifyStep hashParent cur sibs = some (parents, rem) →
      AllIdxLt (2 ^ d) parents by
    intro sibs parents rem hlt hv
    exact hlen cur.length cur sibs parents rem (Nat.le_refl _) hlt hv
  intro n
  induction n with
  | zero =>
    intro cur sibs parents rem hlen _ hv
    cases cur with
    | nil =>
      simp only [verifyStep, Option.some.injEq, Prod.mk.injEq] at hv
      obtain ⟨rfl, _⟩ := hv
      intro p hp; cases hp
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro cur sibs parents rem hlen hlt hv
    have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
    cases cur with
    | nil =>
      simp only [verifyStep, Option.some.injEq, Prod.mk.injEq] at hv
      obtain ⟨rfl, _⟩ := hv
      intro p hp; cases hp
    | cons a tail =>
      cases a with
      | mk idx h =>
        have hidx : idx < 2 ^ (d + 1) := hlt (idx, h) (List.Mem.head _)
        cases tail with
        | nil =>
          cases sibs with
          | nil => simp [verifyStep] at hv
          | cons sib sibRest =>
            simp only [verifyStep, Option.some.injEq, Prod.mk.injEq] at hv
            obtain ⟨rfl, _⟩ := hv
            intro p hp
            cases hp with
            | head => dsimp; omega
            | tail _ hmem => cases hmem
        | cons b rest =>
          cases b with
          | mk idx2 h2 =>
            simp only [verifyStep] at hv
            by_cases hpair : (idx % 2 == 0 && idx2 == idx + 1) = true
            · simp only [hpair, ↓reduceIte] at hv
              cases hrec : verifyStep hashParent rest sibs with
              | none => rw [hrec] at hv; simp at hv
              | some res =>
                rw [hrec] at hv
                simp only [Option.some.injEq, Prod.mk.injEq] at hv
                obtain ⟨rfl, _⟩ := hv
                have hrest := ih rest sibs res.1 res.2 (by simp at hlen; omega)
                  (fun p hp => hlt p (List.Mem.tail _ (List.Mem.tail _ hp))) hrec
                intro p hp
                cases hp with
                | head => dsimp; omega
                | tail _ hpt => exact hrest p hpt
            · have hpairF : (idx % 2 == 0 && idx2 == idx + 1) = false := by
                cases hc : (idx % 2 == 0 && idx2 == idx + 1)
                · rfl
                · exact absurd hc hpair
              simp only [hpairF, Bool.false_eq_true, ↓reduceIte] at hv
              cases sibs with
              | nil => simp at hv
              | cons sib sibRest =>
                simp only at hv
                cases hrec : verifyStep hashParent ((idx2, h2) :: rest) sibRest with
                | none => rw [hrec] at hv; simp at hv
                | some res =>
                  rw [hrec] at hv
                  simp only [Option.some.injEq, Prod.mk.injEq] at hv
                  obtain ⟨rfl, _⟩ := hv
                  have htail := ih ((idx2, h2) :: rest) sibRest res.1 res.2 (by simp at hlen; omega)
                    (fun p hp => hlt p (List.Mem.tail _ hp)) hrec
                  intro p hp
                  cases hp with
                  | head => dsimp; omega
                  | tail _ hpt => exact htail p hpt

/-- **Theorem (Soundness of Concrete Deduplicated Merkle Multi-Proof Verifier).**
    Under collision resistance of `hashParent` (ROM), if `verifyMulti` accepts `leaves` against
    `t.root hashParent` (with all queried indices `< 2^d`), then EVERY opened `(idx, h) ∈ leaves`
    is guaranteed to equal the committed leaf `t.leafAt idx`! -/
theorem verifyMulti_sound {H : Type u} [DecidableEq H]
    (hashParent : H → H → H) (hcr : CollisionResistant2 hashParent) :
    ∀ {d : Nat} (t : MerkleTree H d) (leaves : List (Nat × H)) (siblings : List H),
      AllIdxLt (2 ^ d) leaves →
      verifyMulti hashParent (t.root hashParent) d leaves siblings = true →
      AllMatchTree t leaves := by
  intro d
  induction d with
  | zero =>
    intro t leaves siblings _ hv
    cases t with
    | leaf r =>
      unfold verifyMulti verifyMultiLoop at hv
      cases leaves with
      | nil => simp at hv
      | cons a tail =>
        cases a with
        | mk idx h =>
          cases tail with
          | cons _ _ => simp at hv
          | nil =>
            cases idx with
            | succ _ => simp at hv
            | zero =>
              cases siblings with
              | cons _ _ => simp at hv
              | nil =>
                simp only [decide_eq_true_eq] at hv
                intro p hp
                cases hp with
                | head =>
                  refine ⟨by simp, ?_⟩
                  simpa [MerkleTree.leafAt, MerkleTree.root] using hv
                | tail _ hmem => cases hmem
  | succ d ih =>
    intro t leaves siblings hlt hv
    unfold verifyMulti verifyMultiLoop at hv
    cases hstep : verifyStep hashParent leaves siblings with
    | none => rw [hstep] at hv; simp at hv
    | some res =>
      rw [hstep] at hv
      have hparent_lt : AllIdxLt (2 ^ d) res.1 :=
        verifyStep_idx_lt hashParent leaves siblings res.1 res.2 hlt hstep
      have hroot_eq : (t.collapseBottom hashParent).root hashParent = t.root hashParent :=
        MerkleTree.root_collapseBottom hashParent t
      have hparent_ver :
          verifyMulti hashParent ((t.collapseBottom hashParent).root hashParent) d res.1 res.2 = true := by
        unfold verifyMulti
        rw [hroot_eq]
        exact hv
      have hparent_match : AllMatchTree (t.collapseBottom hashParent) res.1 :=
        ih (t.collapseBottom hashParent) res.1 res.2 hparent_lt hparent_ver
      exact verifyStep_sound hashParent hcr t leaves siblings res.1 res.2 hlt hstep hparent_match

-- ===========================================================================
-- Completeness of Concrete Deduplicated Merkle Multi-Proof (`openMulti` / `verifyMulti`)
-- Exact mirror of `merkle::open_multi` in `ligerito-veil/src/merkle.rs`.
-- ===========================================================================

/-- Strictly increasing list of natural numbers (matches sorted deduplicated query indices). -/
def StrictlySorted : List Nat → Prop
  | [] => True
  | [_] => True
  | a :: b :: rest => a < b ∧ StrictlySorted (b :: rest)

/-- All indices in a `List Nat` are `< bound`. -/
def AllNatLt (bound : Nat) (l : List Nat) : Prop :=
  ∀ i ∈ l, i < bound

/-- One bottom-up level of `merkle::open_multi`:
    - Pairs adjacent `(2k, 2k+1)` without emitting a sibling.
    - Otherwise emits the missing sibling `t.leafAt (idx ^ 1)` and advances `idx / 2`. -/
def openStep {H : Type u} {d : Nat} (t : MerkleTree H (d + 1)) :
    List Nat → List Nat × List H
  | [] => ([], [])
  | [idx] =>
    let sib := if idx % 2 == 0 then t.leafAt (idx + 1) else t.leafAt (idx - 1)
    ([idx / 2], [sib])
  | idx :: idx2 :: rest =>
    if idx % 2 == 0 && idx2 == idx + 1 then
      let (pIdxs, sibs) := openStep t rest
      (idx / 2 :: pIdxs, sibs)
    else
      let sib := if idx % 2 == 0 then t.leafAt (idx + 1) else t.leafAt (idx - 1)
      let (pIdxs, sibs) := openStep t (idx2 :: rest)
      (idx / 2 :: pIdxs, sib :: sibs)

/-- Full multi-level deduplicated Merkle multi-proof generator (`merkle::open_multi`). -/
def openMulti {H : Type u} (hashParent : H → H → H) :
    {d : Nat} → MerkleTree H d → List Nat → List H
  | 0, _, _ => []
  | _ + 1, t, idxs =>
    let (pIdxs, sibsHere) := openStep t idxs
    sibsHere ++ openMulti hashParent (t.collapseBottom hashParent) pIdxs

private theorem openStep_head_ge {H : Type u} {d : Nat} (t : MerkleTree H (d + 1)) :
    ∀ (l : List Nat) (a : Nat),
      (∀ x ∈ l, a < x) →
      ∀ p ∈ (openStep t l).1, a / 2 ≤ p := by
  intro l
  suffices hlen : ∀ (n : Nat) (l : List Nat) (a : Nat),
      l.length ≤ n → (∀ x ∈ l, a < x) → ∀ p ∈ (openStep t l).1, a / 2 ≤ p by
    intro a
    exact hlen l.length l a (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro l _ hlen _ p hp
    cases l with
    | nil => simp [openStep] at hp
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro l a hlen hgt p hp
    cases l with
    | nil => simp [openStep] at hp
    | cons idx tail =>
      have hidx : a < idx := hgt idx (List.Mem.head _)
      cases tail with
      | nil =>
        simp only [openStep, List.mem_singleton] at hp
        omega
      | cons idx2 rest =>
        simp only [openStep] at hp
        split at hp
        · simp only [List.mem_cons] at hp
          rcases hp with rfl | hmem
          · omega
          · exact ih rest a (by simp at hlen; omega)
              (fun x hx => hgt x (List.Mem.tail _ (List.Mem.tail _ hx))) p hmem
        · simp only [List.mem_cons] at hp
          rcases hp with rfl | hmem
          · omega
          · exact ih (idx2 :: rest) a (by simp at hlen; omega)
              (fun x hx => hgt x (List.Mem.tail _ hx)) p hmem

private theorem strictlySorted_tail_gt :
    ∀ (a : Nat) (l : List Nat), StrictlySorted (a :: l) → ∀ x ∈ l, a < x := by
  intro a l
  induction l generalizing a with
  | nil => intro _ _ hx; cases hx
  | cons b rest ih =>
    intro hs x hx
    obtain ⟨hab, hrest⟩ := hs
    cases hx with
    | head => exact hab
    | tail _ hmem => exact Nat.lt_trans hab (ih b hrest x hmem)

theorem openStep_nonempty {H : Type u} {d : Nat} (t : MerkleTree H (d + 1)) :
    ∀ (idxs : List Nat), idxs ≠ [] → (openStep t idxs).1 ≠ [] := by
  intro idxs hne
  cases idxs with
  | nil => exact absurd rfl hne
  | cons idx tail =>
    cases tail with
    | nil => simp [openStep]
    | cons idx2 rest =>
      simp only [openStep]
      split <;> simp

theorem openStep_lt {H : Type u} {d : Nat} (t : MerkleTree H (d + 1)) :
    ∀ (idxs : List Nat), AllNatLt (2 ^ (d + 1)) idxs → AllNatLt (2 ^ d) (openStep t idxs).1 := by
  intro idxs
  suffices hlen : ∀ (n : Nat) (idxs : List Nat),
      idxs.length ≤ n → AllNatLt (2 ^ (d + 1)) idxs → AllNatLt (2 ^ d) (openStep t idxs).1 by
    exact hlen idxs.length idxs (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro idxs hlen _ p hp
    cases idxs with
    | nil => simp [openStep] at hp
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro idxs hlen hlt p hp
    have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
    cases idxs with
    | nil => simp [openStep] at hp
    | cons idx tail =>
      have hidx : idx < 2 ^ (d + 1) := hlt idx (List.Mem.head _)
      cases tail with
      | nil =>
        simp only [openStep, List.mem_singleton] at hp
        omega
      | cons idx2 rest =>
        simp only [openStep] at hp
        split at hp
        · simp only [List.mem_cons] at hp
          rcases hp with rfl | hmem
          · omega
          · exact ih rest (by simp at hlen; omega)
              (fun x hx => hlt x (List.Mem.tail _ (List.Mem.tail _ hx))) p hmem
        · simp only [List.mem_cons] at hp
          rcases hp with rfl | hmem
          · omega
          · exact ih (idx2 :: rest) (by simp at hlen; omega)
              (fun x hx => hlt x (List.Mem.tail _ hx)) p hmem

theorem openStep_strictlySorted {H : Type u} {d : Nat} (t : MerkleTree H (d + 1)) :
    ∀ (idxs : List Nat), StrictlySorted idxs → StrictlySorted (openStep t idxs).1 := by
  intro idxs
  suffices hlen : ∀ (n : Nat) (idxs : List Nat),
      idxs.length ≤ n → StrictlySorted idxs → StrictlySorted (openStep t idxs).1 by
    exact hlen idxs.length idxs (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro idxs hlen _
    cases idxs with
    | nil => simp [openStep, StrictlySorted]
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro idxs hlen hs
    cases idxs with
    | nil => simp [openStep, StrictlySorted]
    | cons idx tail =>
      cases tail with
      | nil => simp [openStep, StrictlySorted]
      | cons idx2 rest =>
        obtain ⟨hlt12, hs2⟩ := hs
        simp only [openStep]
        by_cases hpair : (idx % 2 == 0 && idx2 == idx + 1) = true
        · simp only [hpair, ↓reduceIte]
          have hss_rest : StrictlySorted (openStep t rest).1 := by
            cases rest with
            | nil => simp [openStep, StrictlySorted]
            | cons idx3 rest3 =>
              exact ih (idx3 :: rest3) (by simp only [List.length_cons] at hlen ⊢; omega) hs2.2
          cases hrec : (openStep t rest).1 with
          | nil => simp [StrictlySorted]
          | cons p ps =>
            rw [hrec] at hss_rest
            refine ⟨?_, hss_rest⟩
            have heven : idx % 2 = 0 := by
              simp only [Bool.and_eq_true, beq_iff_eq] at hpair; exact hpair.1
            have hnext : idx2 = idx + 1 := by
              simp only [Bool.and_eq_true, beq_iff_eq] at hpair; exact hpair.2
            have hgt : ∀ x ∈ rest, idx2 < x := strictlySorted_tail_gt idx2 rest hs2
            have hge := openStep_head_ge t rest idx2 hgt p (by rw [hrec]; exact List.Mem.head _)
            -- Since `idx2 = idx + 1` is odd, any `x > idx2` has `x ≥ idx + 2`, so `x / 2 > idx / 2`!
            have hp_gt : ∀ x ∈ rest, idx / 2 < x / 2 := fun x hx => by
              have := hgt x hx; omega
            cases rest with
            | nil => simp [openStep] at hrec
            | cons idx3 rest3 =>
              have h3 : idx2 < idx3 := hgt idx3 (List.Mem.head _)
              have hge3 : idx / 2 < p := by
                cases rest3 with
                | nil =>
                  simp only [openStep, List.cons.injEq] at hrec
                  obtain ⟨rfl, _⟩ := hrec
                  omega
                | cons idx4 rest4 =>
                  simp only [openStep] at hrec
                  split at hrec <;> (simp only [List.cons.injEq] at hrec; obtain ⟨rfl, _⟩ := hrec; omega)
              exact hge3
        · have hpairF : (idx % 2 == 0 && idx2 == idx + 1) = false := by
            cases hc : (idx % 2 == 0 && idx2 == idx + 1)
            · rfl
            · exact absurd hc hpair
          simp only [hpairF, Bool.false_eq_true, ↓reduceIte]
          have hss_tail : StrictlySorted (openStep t (idx2 :: rest)).1 :=
            ih (idx2 :: rest) (by simp at hlen; omega) hs2
          cases hrec : (openStep t (idx2 :: rest)).1 with
          | nil => simp [StrictlySorted]
          | cons p ps =>
            rw [hrec] at hss_tail
            refine ⟨?_, hss_tail⟩
            have hp_eq : p = idx2 / 2 := by
              cases rest with
              | nil =>
                simp only [openStep, List.cons.injEq] at hrec
                exact hrec.1.symm
              | cons idx3 rest3 =>
                simp only [openStep] at hrec
                split at hrec <;> (simp only [List.cons.injEq] at hrec; exact hrec.1.symm)
            rw [hp_eq]
            by_cases heven : idx % 2 = 0
            · have hne : idx2 ≠ idx + 1 := by
                intro heq
                apply hpair
                simp [heven, heq]
              omega
            · omega

/-- Key one-level completeness lemma: `verifyStep` on `openStep`'s emitted siblings
    reconstructs the exact parent leaf-hash pairs of `t.collapseBottom` and preserves `extraSibs`. -/
theorem verifyStep_openStep {H : Type u} {d : Nat}
    (hashParent : H → H → H) (t : MerkleTree H (d + 1)) :
    ∀ (idxs : List Nat) (extraSibs : List H),
      AllNatLt (2 ^ (d + 1)) idxs →
      verifyStep hashParent
        (idxs.map (fun i => (i, t.leafAt i)))
        ((openStep t idxs).2 ++ extraSibs) =
      some ((openStep t idxs).1.map (fun k => (k, (t.collapseBottom hashParent).leafAt k)), extraSibs) := by
  intro idxs
  suffices hlen : ∀ (n : Nat) (idxs : List Nat) (extraSibs : List H),
      idxs.length ≤ n →
      AllNatLt (2 ^ (d + 1)) idxs →
      verifyStep hashParent
        (idxs.map (fun i => (i, t.leafAt i)))
        ((openStep t idxs).2 ++ extraSibs) =
      some ((openStep t idxs).1.map (fun k => (k, (t.collapseBottom hashParent).leafAt k)), extraSibs) by
    intro extraSibs hlt
    exact hlen idxs.length idxs extraSibs (Nat.le_refl _) hlt
  intro n
  induction n with
  | zero =>
    intro idxs extraSibs hlen _
    cases idxs with
    | nil => simp [openStep, verifyStep]
    | cons _ _ => simp at hlen
  | succ n ih =>
    intro idxs extraSibs hlen hlt
    have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
    cases idxs with
    | nil => simp [openStep, verifyStep]
    | cons idx tail =>
      have hidx : idx < 2 ^ (d + 1) := hlt idx (List.Mem.head _)
      have hk : idx / 2 < 2 ^ d := by omega
      have hcol := MerkleTree.leafAt_collapseBottom hashParent t (idx / 2) hk
      cases tail with
      | nil =>
        simp only [openStep, List.map_cons, List.map_nil, List.cons_append, List.nil_append,
          verifyStep, Option.some.injEq, Prod.mk.injEq, List.cons.injEq, and_true, true_and]
        rw [hcol]
        by_cases heven : idx % 2 = 0
        · have hbeq : (idx % 2 == 0) = true := by simp [heven]
          have h2a : 2 * (idx / 2) = idx := by omega
          simp only [hbeq, ↓reduceIte, h2a]
        · have hbeq : (idx % 2 == 0) = false := by simp [heven]
          have h2a : 2 * (idx / 2) = idx - 1 := by omega
          have h2b : 2 * (idx / 2) + 1 = idx := by omega
          simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
          rw [h2b, h2a]
      | cons idx2 rest =>
        simp only [openStep, List.map_cons, verifyStep]
        by_cases hpair : (idx % 2 == 0 && idx2 == idx + 1) = true
        · simp only [hpair, ↓reduceIte]
          have hrec := ih rest extraSibs (by simp at hlen; omega)
            (fun x hx => hlt x (List.Mem.tail _ (List.Mem.tail _ hx)))
          rw [hrec]
          simp only [List.map_cons, Option.some.injEq, Prod.mk.injEq, List.cons.injEq, and_true, true_and]
          have heven : idx % 2 = 0 := by
            simp only [Bool.and_eq_true, beq_iff_eq] at hpair; exact hpair.1
          have hnext : idx2 = idx + 1 := by
            simp only [Bool.and_eq_true, beq_iff_eq] at hpair; exact hpair.2
          have h2a : 2 * (idx / 2) = idx := by omega
          rw [hcol, h2a, ← hnext]
        · have hpairF : (idx % 2 == 0 && idx2 == idx + 1) = false := by
            cases hc : (idx % 2 == 0 && idx2 == idx + 1)
            · rfl
            · exact absurd hc hpair
          simp only [hpairF, Bool.false_eq_true, ↓reduceIte, List.cons_append]
          have hrec := ih (idx2 :: rest) extraSibs (by simp at hlen; omega)
            (fun x hx => hlt x (List.Mem.tail _ hx))
          simp only [List.map_cons] at hrec
          rw [hrec]
          simp only [List.map_cons, Option.some.injEq, Prod.mk.injEq, List.cons.injEq, and_true, true_and]
          rw [hcol]
          by_cases heven : idx % 2 = 0
          · have hbeq : (idx % 2 == 0) = true := by simp [heven]
            have h2a : 2 * (idx / 2) = idx := by omega
            simp only [hbeq, ↓reduceIte, h2a]
          · have hbeq : (idx % 2 == 0) = false := by simp [heven]
            have h2a : 2 * (idx / 2) = idx - 1 := by omega
            have h2b : 2 * (idx / 2) + 1 = idx := by omega
            simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
            rw [h2b, h2a]

/-- **Theorem (Completeness of Concrete Deduplicated Merkle Multi-Proof Verifier).**
    For ANY non-empty strictly sorted list of valid leaf indices `idxs` (`< 2^d`) in a full binary
    Merkle tree `t`, `verifyMulti` ALWAYS accepts `openMulti hashParent t idxs` against `t.root`! -/
theorem verifyMulti_complete {H : Type u} [DecidableEq H]
    (hashParent : H → H → H) :
    ∀ {d : Nat} (t : MerkleTree H d) (idxs : List Nat),
      idxs ≠ [] →
      StrictlySorted idxs →
      AllNatLt (2 ^ d) idxs →
      verifyMulti hashParent (t.root hashParent) d
        (idxs.map (fun i => (i, t.leafAt i)))
        (openMulti hashParent t idxs) = true := by
  intro d
  induction d with
  | zero =>
    intro t idxs hne hs hlt
    cases t with
    | leaf r =>
      cases idxs with
      | nil => exact absurd rfl hne
      | cons a tail =>
        have ha0 : a = 0 := by have := hlt a (List.Mem.head _); simp at this; omega
        subst ha0
        cases tail with
        | nil =>
          simp [openMulti, verifyMulti, verifyMultiLoop, MerkleTree.leafAt, MerkleTree.root]
        | cons b _ =>
          have hb := hlt b (List.Mem.tail _ (List.Mem.head _))
          have hlt0b : 0 < b := hs.1
          simp at hb
          omega
  | succ d ih =>
    intro t idxs hne hs hlt
    unfold verifyMulti verifyMultiLoop openMulti
    have hstep := verifyStep_openStep hashParent t idxs
      (openMulti hashParent (t.collapseBottom hashParent) (openStep t idxs).1) hlt
    rw [hstep]
    have hroot_eq : (t.collapseBottom hashParent).root hashParent = t.root hashParent :=
      MerkleTree.root_collapseBottom hashParent t
    have hih := ih (t.collapseBottom hashParent) (openStep t idxs).1
      (openStep_nonempty t idxs hne)
      (openStep_strictlySorted t idxs hs)
      (openStep_lt t idxs hlt)
    unfold verifyMulti at hih
    rw [hroot_eq] at hih
    exact hih

end VeilLigerito.Merkle
