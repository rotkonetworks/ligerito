import VeilLigerito.MerkleVerify

/-!
# Formal Verification of `ligerito-merkle` (`BatchedMerkleProof` & Graypaper `trace`)

Exact Lean 4 formalization and machine-checked completeness & soundness proofs for the
`ligerito-merkle` crate (`ligerito-merkle/src/lib.rs` and `ligerito-merkle/src/batch.rs`).

## Main Results
1. `ligerito_verifyBatch_sound`: Under collision resistance of `hashLeaf` and `hashSiblings`,
   if `ligeritoVerifyBatch` accepts `(root, siblings, depth, leaves, idxs)` against a committed
   tree `t`, then `leaves.length = idxs.length`, `idxs` is strictly sorted and `< 2^depth`, and
   EVERY queried `(idx, leaf)` satisfies `leaf = orig idx`.
2. `ligerito_verifyBatch_complete`: For any non-empty strictly sorted in-bounds query list `idxs`,
   `ligeritoVerifyBatch` accepts the proof produced by `openMulti` (`prove_batch`).
3. `ligerito_verifyBatch_rejects_oob` & `ligerito_verifyBatch_rejects_len_mismatch`:
   Explicit rejection theorems for out-of-range indices (`idx ≥ 2^depth`) and mismatched lengths.
4. `ligerito_trace_len`, `ligerito_trace_complete`, `ligerito_trace_sound`:
   Exact length, completeness, and collision-resistant soundness of the Graypaper top-to-bottom
   single-leaf inclusion trace `CompleteMerkleTree::trace`.
-/

namespace VeilLigerito.LigeritoMerkle

open VeilLigerito.Merkle

-- ===========================================================================
-- §1. Executable Boolean Guards Matching `ligerito-merkle/src/batch.rs`
-- ===========================================================================

/-- Executable check for `leaf_indices.windows(2).all(|w| w[0] < w[1])`. -/
def strictlySortedBool : List Nat → Bool
  | [] => true
  | [_] => true
  | a :: b :: rest => decide (a < b) && strictlySortedBool (b :: rest)

/-- Executable check for `leaf_indices.iter().all(|&idx| idx < bound)`. -/
def allLtBool (bound : Nat) : List Nat → Bool
  | [] => true
  | x :: rest => decide (x < bound) && allLtBool bound rest

theorem strictlySortedBool_iff :
    ∀ xs : List Nat, strictlySortedBool xs = true ↔ StrictlySorted xs
  | [] => by simp [strictlySortedBool, StrictlySorted]
  | [_] => by simp [strictlySortedBool, StrictlySorted]
  | a :: b :: rest => by
    simp only [strictlySortedBool, StrictlySorted, Bool.and_eq_true, decide_eq_true_eq]
    rw [strictlySortedBool_iff (b :: rest)]

theorem allLtBool_iff (bound : Nat) :
    ∀ xs : List Nat, allLtBool bound xs = true ↔ AllNatLt bound xs
  | [] => by
    simp [allLtBool, AllNatLt]
  | x :: rest => by
    simp only [allLtBool, Bool.and_eq_true, decide_eq_true_eq]
    rw [allLtBool_iff bound rest]
    constructor
    · intro ⟨hx, hrest⟩ y hy
      cases hy with
      | head => exact hx
      | tail _ hmem => exact hrest y hmem
    · intro hall
      exact ⟨hall x (List.Mem.head _), fun y hy => hall y (List.Mem.tail _ hy)⟩

-- ===========================================================================
-- §2. `ligerito-merkle::batch::verify_batch` Model, Completeness & Soundness
-- ===========================================================================

/-- Exact executable specification of `ligerito_merkle::batch::verify_batch`. -/
def ligeritoVerifyBatch {Leaf : Type u} {H : Type v} [DecidableEq H]
    (hashLeaf : Leaf → H) (hashSiblings : H → H → H)
    (root : Option H) (siblings : List H) (depth : Nat)
    (leaves : List Leaf) (leafIndices : List Nat) : Bool :=
  match root with
  | none => false
  | some expectedRoot =>
    if leaves.isEmpty || leaves.length != leafIndices.length then
      false
    else if !allLtBool (2 ^ depth) leafIndices then
      false
    else if !strictlySortedBool leafIndices then
      false
    else
      verifyMulti hashSiblings expectedRoot depth
        (leafIndices.zip (leaves.map hashLeaf)) siblings

/-- Helper: `idxs.zip ((idxs.map orig).map hashLeaf)` equals `idxs.map (fun i => (i, t.leafAt i))`
    whenever `t.leafAt i = hashLeaf (orig i)` for all `i < 2^d`. -/
private theorem zip_map_eq_leafPairs {Leaf : Type u} {H : Type v}
    (hashLeaf : Leaf → H) (orig : Nat → Leaf) {d : Nat} (t : MerkleTree H d)
    (ht : ∀ i, i < 2 ^ d → t.leafAt i = hashLeaf (orig i)) :
    ∀ idxs : List Nat, AllNatLt (2 ^ d) idxs →
      idxs.zip ((idxs.map orig).map hashLeaf) = idxs.map (fun i => (i, t.leafAt i))
  | [], _ => rfl
  | i :: rest, hlt => by
    have hi : i < 2 ^ d := hlt i (List.Mem.head _)
    have hrest : AllNatLt (2 ^ d) rest := fun x hx => hlt x (List.Mem.tail _ hx)
    simp only [List.map_cons, List.zip_cons_cons, ht i hi,
      zip_map_eq_leafPairs hashLeaf orig t ht rest hrest]

/-- **Theorem (Completeness of `ligerito-merkle::verify_batch`).**
    For any committed tree `t` of depth `d` with `t.leafAt i = hashLeaf (orig i)` and any
    non-empty strictly sorted in-bounds query list `idxs`, `verify_batch` accepts `prove_batch`. -/
theorem ligerito_verifyBatch_complete {Leaf : Type u} {H : Type v} [DecidableEq H]
    (hashLeaf : Leaf → H) (hashSiblings : H → H → H)
    (orig : Nat → Leaf) {d : Nat} (t : MerkleTree H d)
    (ht : ∀ i, i < 2 ^ d → t.leafAt i = hashLeaf (orig i))
    (idxs : List Nat)
    (hne : idxs ≠ [])
    (hs : StrictlySorted idxs)
    (hlt : AllNatLt (2 ^ d) idxs) :
    ligeritoVerifyBatch hashLeaf hashSiblings
      (some (t.root hashSiblings))
      (openMulti hashSiblings t idxs) d
      (idxs.map orig) idxs = true := by
  unfold ligeritoVerifyBatch
  have hne_map : (idxs.map orig).isEmpty = false := by
    cases idxs with
    | nil => exact absurd rfl hne
    | cons _ _ => rfl
  have hlen : ((idxs.map orig).length != idxs.length) = false := by
    simp
  have halt : allLtBool (2 ^ d) idxs = true := (allLtBool_iff (2 ^ d) idxs).mpr hlt
  have hss : strictlySortedBool idxs = true := (strictlySortedBool_iff idxs).mpr hs
  simp only [hne_map, hlen, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
    halt, hss, Bool.not_true]
  rw [zip_map_eq_leafPairs hashLeaf orig t ht idxs hlt]
  exact verifyMulti_complete hashSiblings t idxs hne hs hlt

/-- Membership helper for `List.zip` with `List.map`. -/
private theorem mem_zip_map_of_mem_zip {A : Type u} {B : Type v} {C : Type w}
    (f : B → C) :
    ∀ {xs : List A} {ys : List B} {a : A} {b : B},
      (a, b) ∈ xs.zip ys → (a, f b) ∈ xs.zip (ys.map f)
  | [], _, _, _, h => by simp at h
  | _, [], _, _, h => by simp at h
  | x :: xs, y :: ys, a, b, h => by
    simp only [List.zip_cons_cons, List.mem_cons, Prod.mk.injEq] at h
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons, Prod.mk.injEq]
    rcases h with ⟨rfl, rfl⟩ | htail
    · exact Or.inl ⟨rfl, rfl⟩
    · exact Or.inr (mem_zip_map_of_mem_zip f htail)

/-- First component of any element in `xs.zip ys` is in `xs`. -/
private theorem mem_fst_of_mem_zip {A : Type u} {B : Type v} :
    ∀ {xs : List A} {ys : List B} {a : A} {b : B},
      (a, b) ∈ xs.zip ys → a ∈ xs
  | [], _, _, _, h => by simp at h
  | _, [], _, _, h => by simp at h
  | x :: xs, y :: ys, a, b, h => by
    simp only [List.zip_cons_cons, List.mem_cons, Prod.mk.injEq] at h
    rcases h with ⟨rfl, _⟩ | htail
    · exact List.Mem.head _
    · exact List.Mem.tail _ (mem_fst_of_mem_zip htail)

/-- **Theorem (Soundness of `ligerito-merkle::verify_batch`).**
    Under collision resistance of `hashLeaf` and `hashSiblings`, if `ligeritoVerifyBatch` accepts
    against a committed tree `t` (with `t.leafAt i = hashLeaf (orig i)`), then:
    1. `leaves.length = idxs.length` and `idxs ≠ []`,
    2. `idxs` is strictly sorted and every index is `< 2^d`, and
    3. every `(idx, lf) ∈ idxs.zip leaves` is bound to the exact committed leaf `lf = orig idx`. -/
theorem ligerito_verifyBatch_sound {Leaf H : Type u} [DecidableEq H]
    (hashLeaf : Leaf → H) (hashSiblings : H → H → H)
    (hCR1 : CollisionResistant1 hashLeaf)
    (hCR2 : CollisionResistant2 hashSiblings)
    (orig : Nat → Leaf) {d : Nat} (t : MerkleTree H d)
    (ht : ∀ i, i < 2 ^ d → t.leafAt i = hashLeaf (orig i))
    (siblings : List H) (leaves : List Leaf) (idxs : List Nat)
    (hver : ligeritoVerifyBatch hashLeaf hashSiblings
      (some (t.root hashSiblings)) siblings d leaves idxs = true) :
    leaves.length = idxs.length ∧
    StrictlySorted idxs ∧
    AllNatLt (2 ^ d) idxs ∧
    (∀ idx lf, (idx, lf) ∈ idxs.zip leaves → idx < 2 ^ d ∧ lf = orig idx) := by
  dsimp only [ligeritoVerifyBatch] at hver
  by_cases h1 : (leaves.isEmpty || leaves.length != idxs.length) = true
  · simp [h1] at hver
  · simp only [h1] at hver
    by_cases h2 : (!allLtBool (2 ^ d) idxs) = true
    · simp [h2] at hver
    · simp only [h2] at hver
      by_cases h3 : (!strictlySortedBool idxs) = true
      · simp [h3] at hver
      · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hver
        have hlen : leaves.length = idxs.length := by
          by_cases hne : leaves.length = idxs.length
          · exact hne
          · exact absurd (by simp [hne]) h1
        have hlt : AllNatLt (2 ^ d) idxs := by
          have hb : allLtBool (2 ^ d) idxs = true := by
            cases hc : allLtBool (2 ^ d) idxs
            · exact absurd (by simp [hc]) h2
            · rfl
          exact (allLtBool_iff (2 ^ d) idxs).mp hb
        have hss : StrictlySorted idxs := by
          have hb : strictlySortedBool idxs = true := by
            cases hc : strictlySortedBool idxs
            · exact absurd (by simp [hc]) h3
            · rfl
          exact (strictlySortedBool_iff idxs).mp hb
        have hall_pairs : AllIdxLt (2 ^ d) (idxs.zip (leaves.map hashLeaf)) := by
          intro p hp
          exact hlt p.1 (mem_fst_of_mem_zip hp)
        have hsound := verifyMulti_sound hashSiblings hCR2 t
          (idxs.zip (leaves.map hashLeaf)) siblings hall_pairs hver
        refine ⟨hlen, hss, hlt, ?_⟩
        intro idx lf hmem
        have hidx_mem : idx ∈ idxs := mem_fst_of_mem_zip hmem
        have hidx_lt : idx < 2 ^ d := hlt idx hidx_mem
        have hzip_hash : (idx, hashLeaf lf) ∈ idxs.zip (leaves.map hashLeaf) :=
          mem_zip_map_of_mem_zip hashLeaf hmem
        have hhash_eq : hashLeaf lf = t.leafAt idx := (hsound (idx, hashLeaf lf) hzip_hash).2
        rw [ht idx hidx_lt] at hhash_eq
        exact ⟨hidx_lt, hCR1 lf (orig idx) hhash_eq⟩

/-- **Theorem (Out-of-Range Index Rejection).**
    Any query index `idx ≥ 2^d` (such as `idx = 2^d`, which shares low bits with `0`)
    is unconditionally rejected by `ligeritoVerifyBatch`. -/
theorem ligerito_verifyBatch_rejects_oob {Leaf : Type u} {H : Type v} [DecidableEq H]
    (hashLeaf : Leaf → H) (hashSiblings : H → H → H)
    (root : Option H) (siblings : List H) (depth : Nat)
    (leaves : List Leaf) (idxs : List Nat)
    (idx : Nat) (hmem : idx ∈ idxs) (hoob : 2 ^ depth ≤ idx) :
    ligeritoVerifyBatch hashLeaf hashSiblings root siblings depth leaves idxs = false := by
  cases root with
  | none => rfl
  | some expectedRoot =>
    have hnot : allLtBool (2 ^ depth) idxs = false := by
      cases hc : allLtBool (2 ^ depth) idxs
      · rfl
      · have hlt := (allLtBool_iff (2 ^ depth) idxs).mp hc idx hmem
        omega
    unfold ligeritoVerifyBatch
    by_cases h1 : (leaves.isEmpty || leaves.length != idxs.length) = true
    · simp [h1]
    · simp [h1, hnot]

/-- **Theorem (Length-Mismatch Rejection).**
    Any call with `leaves.length ≠ idxs.length` is unconditionally rejected (never panics). -/
theorem ligerito_verifyBatch_rejects_len_mismatch {Leaf : Type u} {H : Type v} [DecidableEq H]
    (hashLeaf : Leaf → H) (hashSiblings : H → H → H)
    (root : Option H) (siblings : List H) (depth : Nat)
    (leaves : List Leaf) (idxs : List Nat)
    (hne : leaves.length ≠ idxs.length) :
    ligeritoVerifyBatch hashLeaf hashSiblings root siblings depth leaves idxs = false := by
  cases root with
  | none => rfl
  | some expectedRoot =>
    unfold ligeritoVerifyBatch
    have hb : (leaves.isEmpty || leaves.length != idxs.length) = true := by
      simp [hne]
    simp [hb]

-- ===========================================================================
-- §3. Graypaper Single-Leaf Trace (`CompleteMerkleTree::trace`)
-- ===========================================================================

/-- Bottom-up sibling trace from leaf level `0` up to level `d - 1`
    (exact mirror of the `for layer_idx in 0..(self.layers.len() - 1)` loop
    in `ligerito-merkle/src/lib.rs` lines 214-231). -/
def traceBottomUp {H : Type u} (hashSiblings : H → H → H) :
    {d : Nat} → MerkleTree H d → Nat → List H
  | 0, _, _ => []
  | _ + 1, t, idx =>
    let sibIdx := if idx % 2 == 0 then idx + 1 else idx - 1
    t.leafAt sibIdx :: traceBottomUp hashSiblings (t.collapseBottom hashSiblings) (idx / 2)

/-- Top-to-bottom Graypaper trace `T(tree, idx)` (`trace.reverse()` in `ligerito-merkle/src/lib.rs`). -/
def traceTopDown {H : Type u} (hashSiblings : H → H → H) {d : Nat}
    (t : MerkleTree H d) (idx : Nat) : List H :=
  (traceBottomUp hashSiblings t idx).reverse

/-- Bottom-up root reconstruction from a leaf hash, leaf index, and bottom-up sibling list. -/
def reconstructBottomUp {H : Type u} (hashSiblings : H → H → H) :
    H → Nat → List H → H
  | cur, _, [] => cur
  | cur, idx, sib :: rest =>
    let next := if idx % 2 == 0 then hashSiblings cur sib else hashSiblings sib cur
    reconstructBottomUp hashSiblings next (idx / 2) rest

/-- Graypaper trace verification: walks `traceTopDown.reverse` bottom-up
    (exact mirror of `test_trace_verification` in `ligerito-merkle/src/lib.rs`). -/
def reconstructFromTrace {H : Type u} (hashSiblings : H → H → H)
    (leafHash : H) (idx : Nat) (trace : List H) : H :=
  reconstructBottomUp hashSiblings leafHash idx trace.reverse

theorem traceBottomUp_length {H : Type u} (hashSiblings : H → H → H) :
    ∀ {d : Nat} (t : MerkleTree H d) (idx : Nat),
      (traceBottomUp hashSiblings t idx).length = d
  | 0, _, _ => rfl
  | d + 1, t, idx => by
    simp only [traceBottomUp, List.length_cons]
    rw [traceBottomUp_length hashSiblings (t.collapseBottom hashSiblings) (idx / 2)]

/-- **Theorem (Trace Length).** `CompleteMerkleTree::trace(idx)` has exact length `depth`. -/
theorem ligerito_trace_len {H : Type u} (hashSiblings : H → H → H)
    {d : Nat} (t : MerkleTree H d) (idx : Nat) :
    (traceTopDown hashSiblings t idx).length = d := by
  simp [traceTopDown, traceBottomUp_length]

private theorem reconstructBottomUp_traceBottomUp {H : Type u} (hashSiblings : H → H → H) :
    ∀ {d : Nat} (t : MerkleTree H d) (idx : Nat), idx < 2 ^ d →
      reconstructBottomUp hashSiblings (t.leafAt idx) idx (traceBottomUp hashSiblings t idx) =
        t.root hashSiblings
  | 0, .leaf h, idx, _ => by
    simp [traceBottomUp, reconstructBottomUp, MerkleTree.leafAt, MerkleTree.root]
  | d + 1, t, idx, hlt => by
    have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
    have hdiv : idx / 2 < 2 ^ d := by omega
    simp only [traceBottomUp, reconstructBottomUp]
    have hcol := MerkleTree.leafAt_collapseBottom hashSiblings t (idx / 2) hdiv
    have hroot := MerkleTree.root_collapseBottom hashSiblings t
    by_cases heven : idx % 2 = 0
    · have hbeq : (idx % 2 == 0) = true := by simp [heven]
      have h2a : 2 * (idx / 2) = idx := by omega
      have h2b : 2 * (idx / 2) + 1 = idx + 1 := by omega
      have hnode : hashSiblings (t.leafAt idx) (t.leafAt (idx + 1)) =
          (t.collapseBottom hashSiblings).leafAt (idx / 2) := by
        rw [hcol, h2b, h2a]
      simp only [hbeq, ↓reduceIte, hnode]
      rw [reconstructBottomUp_traceBottomUp hashSiblings (t.collapseBottom hashSiblings) (idx / 2) hdiv]
      exact hroot
    · have hbeq : (idx % 2 == 0) = false := by simp [heven]
      have h2a : 2 * (idx / 2) = idx - 1 := by omega
      have h2b : 2 * (idx / 2) + 1 = idx := by omega
      have hnode : hashSiblings (t.leafAt (idx - 1)) (t.leafAt idx) =
          (t.collapseBottom hashSiblings).leafAt (idx / 2) := by
        rw [hcol, h2b, h2a]
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte, hnode]
      rw [reconstructBottomUp_traceBottomUp hashSiblings (t.collapseBottom hashSiblings) (idx / 2) hdiv]
      exact hroot

/-- **Theorem (Graypaper Trace Completeness).**
    For every leaf `idx < 2^d`, reconstructing from `t.leafAt idx` and `traceTopDown t idx`
    recovers the exact Merkle root `t.root`. -/
theorem ligerito_trace_complete {H : Type u} (hashSiblings : H → H → H)
    {d : Nat} (t : MerkleTree H d) (idx : Nat) (hlt : idx < 2 ^ d) :
    reconstructFromTrace hashSiblings (t.leafAt idx) idx (traceTopDown hashSiblings t idx) =
      t.root hashSiblings := by
  unfold reconstructFromTrace traceTopDown
  rw [List.reverse_reverse]
  exact reconstructBottomUp_traceBottomUp hashSiblings t idx hlt

private theorem reconstructBottomUp_sound {H : Type u} (hashSiblings : H → H → H)
    (hCR : CollisionResistant2 hashSiblings) :
    ∀ {d : Nat} (t : MerkleTree H d) (h : H) (idx : Nat) (sibs : List H),
      idx < 2 ^ d →
      sibs.length = d →
      reconstructBottomUp hashSiblings h idx sibs = t.root hashSiblings →
      h = t.leafAt idx
  | 0, .leaf r, h, idx, sibs, _, hlen, hrec => by
    cases sibs with
    | nil =>
      simp only [reconstructBottomUp, MerkleTree.root] at hrec
      simpa [MerkleTree.leafAt] using hrec
    | cons _ _ => simp at hlen
  | d + 1, t, h, idx, sibs, hlt, hlen, hrec => by
    cases sibs with
    | nil => simp at hlen
    | cons sib rest =>
      have hpow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
      have hdiv : idx / 2 < 2 ^ d := by omega
      have hrest_len : rest.length = d := by simp at hlen; exact hlen
      simp only [reconstructBottomUp] at hrec
      rw [← MerkleTree.root_collapseBottom hashSiblings t] at hrec
      have hparent := reconstructBottomUp_sound hashSiblings hCR
        (t.collapseBottom hashSiblings)
        (if (idx % 2 == 0) = true then hashSiblings h sib else hashSiblings sib h)
        (idx / 2) rest hdiv hrest_len hrec
      rw [MerkleTree.leafAt_collapseBottom hashSiblings t (idx / 2) hdiv] at hparent
      by_cases heven : idx % 2 = 0
      · have hbeq : (idx % 2 == 0) = true := by simp [heven]
        have h2a : 2 * (idx / 2) = idx := by omega
        simp only [hbeq, ↓reduceIte] at hparent
        have ⟨hl, _⟩ := hCR _ _ _ _ hparent
        rw [h2a] at hl
        exact hl
      · have hbeq : (idx % 2 == 0) = false := by simp [heven]
        have h2b : 2 * (idx / 2) + 1 = idx := by omega
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte] at hparent
        have ⟨_, hr⟩ := hCR _ _ _ _ hparent
        rw [h2b] at hr
        exact hr

/-- **Theorem (Graypaper Trace Soundness).**
    Under collision resistance of `hashSiblings`, any depth-`d` top-down trace that reconstructs
    `t.root` for `idx < 2^d` cryptographically binds `leafHash = t.leafAt idx`. -/
theorem ligerito_trace_sound {H : Type u} (hashSiblings : H → H → H)
    (hCR : CollisionResistant2 hashSiblings)
    {d : Nat} (t : MerkleTree H d) (leafHash : H) (idx : Nat) (trace : List H)
    (hlt : idx < 2 ^ d)
    (hlen : trace.length = d)
    (hrec : reconstructFromTrace hashSiblings leafHash idx trace = t.root hashSiblings) :
    leafHash = t.leafAt idx := by
  unfold reconstructFromTrace at hrec
  exact reconstructBottomUp_sound hashSiblings hCR t leafHash idx trace.reverse hlt
    (by simp [hlen]) hrec

-- ===========================================================================
-- §4. Zero-Axiom Concrete `decide` Checks (Mirroring `ligerito-merkle` Tests)
-- ===========================================================================

private def toyLeaf (x : Nat) : Nat := x * 257 + 13
private def toyParent (l r : Nat) : Nat := l * 1009 + r * 37 + 7

private def toyTree4 : MerkleTree Nat 4 :=
  let mk2 (a b c d : Nat) : MerkleTree Nat 2 :=
    .node (.node (.leaf (toyLeaf a)) (.leaf (toyLeaf b)))
          (.node (.leaf (toyLeaf c)) (.leaf (toyLeaf d)))
  .node (.node (mk2 0 1 2 3) (mk2 4 5 6 7))
        (.node (mk2 8 9 10 11) (mk2 12 13 14 15))

/-- Matches `ligerito-merkle::tests::test_batch_proof` (`queries = [0, 2, 6, 9]` on 16 leaves). -/
theorem ligerito_merkle_batch_accepts_0_2_6_9 :
    let idxs := [0, 2, 6, 9]
    let proof := openMulti toyParent toyTree4 idxs
    ligeritoVerifyBatch toyLeaf toyParent (some (toyTree4.root toyParent)) proof 4 idxs idxs = true := by
  decide

/-- Out-of-range index `16 = 2^4` is rejected even with valid proof for index `0`. -/
theorem ligerito_merkle_batch_rejects_oob_16 :
    let proof0 := openMulti toyParent toyTree4 [0]
    ligeritoVerifyBatch toyLeaf toyParent (some (toyTree4.root toyParent)) proof0 4 [0] [16] = false := by
  decide

/-- Unsorted indices `[2, 0]` and duplicates `[0, 0]` are rejected. -/
theorem ligerito_merkle_batch_rejects_unsorted_and_dup :
    let proof02 := openMulti toyParent toyTree4 [0, 2]
    ligeritoVerifyBatch toyLeaf toyParent (some (toyTree4.root toyParent)) proof02 4 [2, 0] [2, 0] = false ∧
    ligeritoVerifyBatch toyLeaf toyParent (some (toyTree4.root toyParent)) proof02 4 [0, 0] [0, 0] = false := by
  decide

/-- Matches `ligerito-merkle::tests::test_trace_all_leaves` on 16 leaves. -/
theorem ligerito_merkle_trace_all_16_leaves :
    (List.range 16).all (fun idx =>
      reconstructFromTrace toyParent (toyLeaf idx) idx (traceTopDown toyParent toyTree4 idx) ==
        toyTree4.root toyParent) = true := by
  decide

end VeilLigerito.LigeritoMerkle
