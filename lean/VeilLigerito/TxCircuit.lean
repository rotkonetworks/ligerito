/-!
# Formal Verification of `tx_circuit.rs` (Penumbra-2 Shielded Transaction R1CS)

Mirrors `crates/pq/pq-pool/src/tx_circuit.rs`:
1. **`enforce_digest_lt_iff`**:
   `a + diff + 1 = b` with `a, b, diff < 2^256` and zero carry-out holds iff `a < b` (strict
   unsigned 256-bit comparison, zero modular wraparound).
2. **`imt_non_membership_sound`**:
   For any adjacent pair `(low, next)` in the sorted indexed nullifier tree (i.e. no `x ∈ spentSet`
   satisfies `low < x < next`), proving `low < spendNf ∧ spendNf < next` guarantees
   `spendNf ∉ spentSet`.
3. **`tx_value_conservation`**:
   Each value item `(asset, amount, isInflow)` is assigned to exactly one slot `s` whose
   `slotAsset s = asset` (via prefix-disjoint one-hot selectors proved exact in
   `LigeritoVmSoundness.enforce_one_hot_exact`). If every slot balances exactly over `ℕ`
   (`sumIn s = sumOut s`, enforced with zero carry-out at `SUM_BITS = 72`), then for **every**
   asset `A` — even if multiple slots hold the same asset `A`! — total inflows of `A` equal
   total outflows of `A` over `ℕ`.
4. **`sum_bits_no_overflow`**:
   Up to 255 items per side of width 64 bits sum strictly below `2^72`.
-/

namespace VeilLigerito.TxCircuit

def SUM_BITS : Nat := 72

/-- 255 items of up to `2^64 - 1` fit strictly inside `SUM_BITS = 72` bits. -/
theorem sum_bits_no_overflow : 255 * (2 ^ 64 - 1) < 2 ^ SUM_BITS := by decide

/-- **Strict 256-bit Unsigned Inequality Equivalence** (`tx_circuit::enforce_digest_lt`). -/
theorem enforce_digest_lt_iff (a b : Nat) (_ha : a < 2 ^ 256) (hb : b < 2 ^ 256) :
    (∃ diff : Nat, diff < 2 ^ 256 ∧ a + diff + 1 = b) ↔ a < b := by
  constructor
  · rintro ⟨diff, _, heq⟩
    omega
  · intro hlt
    exact ⟨b - a - 1, by omega, by omega⟩

/-- **Indexed Nullifier Tree Non-Membership Soundness** (`tx_circuit::synthesize` vote arm). -/
theorem imt_non_membership_sound (spentSet : List Nat) (low next spendNf : Nat)
    (hgap : ∀ x ∈ spentSet, ¬ (low < x ∧ x < next))
    (hlo : low < spendNf)
    (hhi : spendNf < next) :
    spendNf ∉ spentSet := by
  intro hmem
  exact hgap spendNf hmem ⟨hlo, hhi⟩

/-- One value flow item in a shielded transaction (spend, output, or public flow). -/
structure TxItem where
  asset    : Nat
  amount   : Nat
  isInflow : Bool
  slot     : Nat
  deriving Repr, DecidableEq

def slotInflow (items : List TxItem) (s : Nat) : Nat :=
  (items.filter (fun it => it.slot == s && it.isInflow)).map (·.amount) |>.sum

def slotOutflow (items : List TxItem) (s : Nat) : Nat :=
  (items.filter (fun it => it.slot == s && !it.isInflow)).map (·.amount) |>.sum

def assetInflow (items : List TxItem) (a : Nat) : Nat :=
  (items.filter (fun it => it.asset == a && it.isInflow)).map (·.amount) |>.sum

def assetOutflow (items : List TxItem) (a : Nat) : Nat :=
  (items.filter (fun it => it.asset == a && !it.isInflow)).map (·.amount) |>.sum

/-- Filtering preserves `Nodup`. -/
private theorem nodup_filter {α : Type} (p : α → Bool) :
    ∀ {xs : List α}, xs.Nodup → (xs.filter p).Nodup
  | [], _ => List.nodup_nil
  | x :: rest, h => by
    rw [List.nodup_cons] at h
    have ih := nodup_filter p h.2
    simp only [List.filter_cons]
    split
    · rw [List.nodup_cons]
      exact ⟨fun hm => h.1 (List.mem_filter.mp hm).1, ih⟩
    · exact ih

/-- Partitioning items of asset `a` by their assigned slot preserves total inflow sum. -/
theorem sum_by_slot_inflow (items : List TxItem) (slotAssets : List Nat) (a : Nat)
    (hbound : ∀ it ∈ items, it.slot < slotAssets.length)
    (hmatch : ∀ it ∈ items, slotAssets[it.slot]? = some it.asset) :
    (((List.range slotAssets.length).filter (fun s => slotAssets[s]? == some a)).map
      (fun s => slotInflow items s)).sum = assetInflow items a := by
  induction items with
  | nil =>
    simp only [slotInflow, assetInflow, List.filter_nil, List.map_nil, List.sum_nil]
    generalize ((List.range slotAssets.length).filter (fun s => slotAssets[s]? == some a)) = slots
    induction slots with
    | nil => simp
    | cons _ _ ih => simp [ih]
  | cons hd tl ih =>
    have hhd_b : hd.slot < slotAssets.length := hbound hd (by simp)
    have hhd_m : slotAssets[hd.slot]? = some hd.asset := hmatch hd (by simp)
    have htl := ih (fun it hi => hbound it (by simp [hi])) (fun it hi => hmatch it (by simp [hi]))
    have hnodup : ((List.range slotAssets.length).filter (fun s => slotAssets[s]? == some a)).Nodup :=
      nodup_filter _ List.nodup_range
    have hstep : ∀ (slots : List Nat), slots.Nodup →
        (slots.map (fun s => slotInflow (hd :: tl) s)).sum =
          (if hd.isInflow && decide (hd.slot ∈ slots) then hd.amount else 0) +
          (slots.map (fun s => slotInflow tl s)).sum := by
      intro slots hnd
      induction slots with
      | nil => simp
      | cons s rest ihr =>
        rw [List.nodup_cons] at hnd
        have ⟨hnotin, hnd_r⟩ := hnd
        have hih := ihr hnd_r
        simp only [List.map_cons, List.sum_cons, hih, List.mem_cons]
        have hhs : slotInflow (hd :: tl) s =
            (if hd.isInflow && (hd.slot == s) then hd.amount else 0) + slotInflow tl s := by
          unfold slotInflow
          simp only [List.filter_cons]
          by_cases hc : (hd.slot == s && hd.isInflow) = true
          · have hc2 : (hd.isInflow && (hd.slot == s)) = true := by
              rw [Bool.and_comm]; exact hc
            simp [hc, hc2]
          · simp only [Bool.not_eq_true] at hc
            have hc2 : (hd.isInflow && (hd.slot == s)) = false := by
              rw [Bool.and_comm]; exact hc
            simp [hc, hc2]
        by_cases hse : hd.slot = s
        · subst hse
          cases hinf : hd.isInflow <;> simp [hhs, hnotin, hinf] <;> omega
        · have hneq : (hd.slot == s) = false := beq_eq_false_iff_ne.mpr hse
          cases hinf : hd.isInflow <;> simp [hhs, hneq, hse, hinf] <;> omega
    rw [hstep _ hnodup, htl]
    unfold assetInflow
    simp only [List.filter_cons]
    have hmem_iff :
        hd.slot ∈ (List.range slotAssets.length).filter (fun s => slotAssets[s]? == some a) ↔
          hd.asset = a := by
      rw [List.mem_filter]
      constructor
      · rintro ⟨_, hok⟩
        simpa [hhd_m] using hok
      · intro ha
        exact ⟨List.mem_range.mpr hhd_b, by simp [hhd_m, ha]⟩
    by_cases ha : hd.asset = a
    · have hm : hd.slot ∈ (List.range slotAssets.length).filter (fun s => slotAssets[s]? == some a) :=
        hmem_iff.mpr ha
      cases hd.isInflow <;> simp [ha, hm]
    · have hnm : hd.slot ∉ (List.range slotAssets.length).filter (fun s => slotAssets[s]? == some a) :=
        fun hm => ha (hmem_iff.mp hm)
      cases hd.isInflow <;> simp [ha, hnm]

/-- Flipping `isInflow` swaps `slotInflow` and `slotOutflow`. -/
private theorem slotInflow_flip (s : Nat) :
    ∀ items : List TxItem,
      slotInflow (items.map (fun it => { it with isInflow := !it.isInflow })) s =
        slotOutflow items s
  | [] => rfl
  | hd :: tl => by
    have ih := slotInflow_flip s tl
    unfold slotInflow slotOutflow at ih ⊢
    simp only [List.map_cons, List.filter_cons]
    cases (hd.slot == s) <;> cases hd.isInflow <;> simp [ih]

/-- Flipping `isInflow` swaps `assetInflow` and `assetOutflow`. -/
private theorem assetInflow_flip (a : Nat) :
    ∀ items : List TxItem,
      assetInflow (items.map (fun it => { it with isInflow := !it.isInflow })) a =
        assetOutflow items a
  | [] => rfl
  | hd :: tl => by
    have ih := assetInflow_flip a tl
    unfold assetInflow assetOutflow at ih ⊢
    simp only [List.map_cons, List.filter_cons]
    cases (hd.asset == a) <;> cases hd.isInflow <;> simp [ih]

/-- **Per-Asset Exact Value Conservation Theorem** (`tx_circuit::synthesize`):
    If every item binds to a valid slot holding its asset and every slot satisfies
    `slotInflow s = slotOutflow s`, then for **every** asset `a`,
    `assetInflow items a = assetOutflow items a` over `ℕ` (even if duplicate asset slots exist!). -/
theorem tx_value_conservation (items : List TxItem) (slotAssets : List Nat) (a : Nat)
    (hbound : ∀ it ∈ items, it.slot < slotAssets.length)
    (hmatch : ∀ it ∈ items, slotAssets[it.slot]? = some it.asset)
    (hbal : ∀ s, s < slotAssets.length → slotInflow items s = slotOutflow items s) :
    assetInflow items a = assetOutflow items a := by
  let flipped := items.map (fun it => { it with isInflow := !it.isInflow })
  have hin := sum_by_slot_inflow items slotAssets a hbound hmatch
  have hbound_f : ∀ it ∈ flipped, it.slot < slotAssets.length := by
    intro it hi
    simp only [flipped, List.mem_map] at hi
    rcases hi with ⟨x, hx, rfl⟩
    exact hbound x hx
  have hmatch_f : ∀ it ∈ flipped, slotAssets[it.slot]? = some it.asset := by
    intro it hi
    simp only [flipped, List.mem_map] at hi
    rcases hi with ⟨x, hx, rfl⟩
    exact hmatch x hx
  have hout_f := sum_by_slot_inflow flipped slotAssets a hbound_f hmatch_f
  rw [← hin, ← assetInflow_flip a items, ← hout_f]
  congr 1
  apply List.map_congr_left
  intro s hs
  rw [List.mem_filter] at hs
  rw [slotInflow_flip s items]
  exact hbal s (List.mem_range.mp hs.1)

end VeilLigerito.TxCircuit
