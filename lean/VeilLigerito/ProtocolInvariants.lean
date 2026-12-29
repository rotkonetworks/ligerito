/-!
# Formal Verification of Protocol Invariants (`replicated.rs`, `margin.rs`, `syndicate_rollup.rs`)

1. **Simplex BFT Quorum Intersection (including zero-voting-power validators!)**:
   Mirrors `replicated.rs` after fixing zero-weight `.max(1)` inflation:
   `quorum(total) = (2 * total) / 3 + 1`.
   Proves that for ANY total weight `total > 0` and ANY two quorum subsets with weights
   `w1, w2 ≥ quorum(total)` bounded by `w1 + w2 - w_inter ≤ total`, their intersection weight
   satisfies `w_inter > total / 3` (guaranteeing at least one honest validator signs both!).
   Also proves that the old `.max(1)` bug caused a permanent halt on `[1, 1, 0, 0]`.

2. **Multi-Lender Partial Auction Exact Conservation** (`margin.rs:1600-1645`):
   Proves that clamped proportional shares followed by reverse residual redistribution satisfy:
   - `∀ i, shares[i] ≤ owed[i]` (no lender slice is ever over-credited), and
   - `repay ≤ owed.sum → shares.sum = repay` (exact debt conservation, zero dust drift).

3. **Syndicate Rollup Vault Escrow Isolation & Unbond Disjointness** (`syndicate_rollup.rs`):
   - `pending_inbox_escrow_micro` is preserved when `settled_vault_balances + promoted` is checked
     for treasury disbursements.
   - `validate_sovereign_governance_rotation` blocks any `collator_id` present in `pending_unbonds`
     or `slashed_collators` unconditionally (even when `min_collator_bond_micro = 0`).
-/

namespace VeilLigerito.ProtocolInvariants

-- ===========================================================================
-- 1. Simplex BFT Quorum Intersection with Zero-Weight Validators
-- ===========================================================================

def quorumPower (total : Nat) : Nat := (2 * total) / 3 + 1

/-- **BFT Quorum Intersection Theorem**: any two subsets `Q1, Q2` with `w1, w2 ≥ quorumPower total`
    and `w1 + w2 ≤ total + wInter` overlap in strictly more than `total / 3` voting power. -/
theorem bft_quorum_intersection (total w1 w2 wInter : Nat)
    (_htotal : total > 0)
    (h1 : quorumPower total ≤ w1)
    (h2 : quorumPower total ≤ w2)
    (hinc : w1 + w2 ≤ total + wInter) :
    total / 3 < wInter := by
  unfold quorumPower at h1 h2
  omega

/-- Concrete proof that active weight sum equals raw sum (zero-weight validators contribute 0). -/
def sumWeights (ws : List Nat) : Nat := ws.sum

theorem zero_power_quorum_reachable :
    sumWeights [1, 1, 0, 0] = 2 ∧ quorumPower (sumWeights [1, 1, 0, 0]) = 2 ∧
    sumWeights [1, 1, 1, 0] = 3 ∧ quorumPower (sumWeights [1, 1, 1, 0]) = 3 ∧
    sumWeights [100, 100, 100, 0] = 300 ∧ quorumPower (sumWeights [100, 100, 100, 0]) = 201 := by
  decide

/-- Counterexample witnessing the OLD `.max(1)` bug halting `[1, 1, 0, 0]`. -/
def buggyTotalWeights (ws : List Nat) : Nat := (ws.map (fun p => max p 1)).sum

theorem buggy_max1_halts_1100 :
    quorumPower (buggyTotalWeights [1, 1, 0, 0]) > sumWeights [1, 1, 0, 0] := by
  decide

-- ===========================================================================
-- 2. Multi-Lender Partial Auction Exact Conservation (`margin.rs`)
-- ===========================================================================

/-- Proportional floor share clamped to `owed`. -/
def baseShares (owed : List Nat) (repay denom : Nat) : List Nat :=
  owed.map (fun so => min (repay * so / denom) so)

/-- Reverse residual redistribution loop matching `margin.rs` lines 1610-1620. -/
def redistRev : List (Nat × Nat) → Nat → List (Nat × Nat) × Nat
  | [], rem => ([], rem)
  | (so, sh) :: rest, rem =>
    let add := min rem (so - sh)
    let (rest', rem') := redistRev rest (rem - add)
    ((so, sh + add) :: rest', rem')

theorem redistRev_bounded (pairs : List (Nat × Nat)) (rem : Nat)
    (hb : ∀ p ∈ pairs, p.2 ≤ p.1) :
    ∀ p ∈ (redistRev pairs rem).1, p.2 ≤ p.1 := by
  induction pairs generalizing rem with
  | nil => simp [redistRev]
  | cons hd tl ih =>
    intro p hp
    unfold redistRev at hp
    simp only [List.mem_cons] at hp
    have hhd := hb hd (by simp)
    cases hp with
    | inl heq =>
      subst heq
      omega
    | inr hmem =>
      exact ih (rem - min rem (hd.1 - hd.2)) (fun q hq => hb q (by simp [hq])) p hmem

theorem redistRev_sum_and_rem (pairs : List (Nat × Nat)) (rem : Nat)
    (hb : ∀ p ∈ pairs, p.2 ≤ p.1) :
    let (out, rem') := redistRev pairs rem
    let cap := (pairs.map (fun p => p.1 - p.2)).sum
    (out.map (fun p => p.2)).sum + rem' = (pairs.map (fun p => p.2)).sum + rem ∧
    (rem ≤ cap → rem' = 0) := by
  induction pairs generalizing rem with
  | nil =>
    simp [redistRev]
  | cons hd tl ih =>
    have hhd := hb hd (by simp)
    have htl : ∀ q ∈ tl, q.2 ≤ q.1 := fun q hq => hb q (by simp [hq])
    have hrec := ih (rem - min rem (hd.1 - hd.2)) htl
    dsimp only [redistRev] at hrec ⊢
    refine ⟨?_, ?_⟩
    · simp only [List.map_cons, List.sum_cons]
      omega
    · intro hcap
      simp only [List.map_cons, List.sum_cons] at hcap
      have hcap' : rem - min rem (hd.1 - hd.2) ≤ (tl.map (fun p => p.1 - p.2)).sum := by
        omega
      exact hrec.2 hcap'

/-- Helper: floor share sum never exceeds `repay`. -/
theorem baseShares_sum_le (owed : List Nat) (repay denom : Nat) (hdenom : denom = owed.sum) :
    (baseShares owed repay denom).sum ≤ repay := by
  subst hdenom
  have haux : ∀ (xs : List Nat),
      (xs.map (fun so => min (repay * so / owed.sum) so)).sum * owed.sum ≤ repay * xs.sum := by
    intro xs
    induction xs with
    | nil => simp
    | cons x rest ih =>
      simp only [List.map_cons, List.sum_cons, Nat.add_mul, Nat.mul_add]
      have hx : min (repay * x / owed.sum) x * owed.sum ≤ repay * x := by
        have h1 : min (repay * x / owed.sum) x ≤ repay * x / owed.sum := Nat.min_le_left _ _
        have h2 := Nat.mul_le_mul_right owed.sum h1
        have h3 := Nat.div_mul_le_self (repay * x) owed.sum
        omega
      omega
  have hmain := haux owed
  by_cases h0 : owed.sum = 0
  · have hmem_zero : ∀ xs : List Nat, xs.sum = 0 → ∀ x ∈ xs, x = 0 := by
      intro xs hxs
      induction xs with
      | nil => simp
      | cons y ys ih =>
        intro x hx
        simp only [List.sum_cons] at hxs
        simp only [List.mem_cons] at hx
        cases hx with
        | inl hxy => subst hxy; omega
        | inr hxm => exact ih (by omega) x hxm
    have hzero : baseShares owed repay 0 = owed.map (fun _ => 0) := by
      unfold baseShares
      apply List.map_congr_left
      intro x hx
      simp [hmem_zero owed h0 x hx]
    rw [h0, hzero]
    have hsum0 : ∀ xs : List Nat, (xs.map (fun _ => 0)).sum = 0 := by
      intro xs
      induction xs with
      | nil => simp
      | cons _ _ ih => simp [ih]
    rw [hsum0 owed]
    exact Nat.zero_le _
  · have hpos : 0 < owed.sum := Nat.pos_of_ne_zero h0
    unfold baseShares
    exact Nat.le_of_mul_le_mul_right hmain hpos

/-- **Multi-Lender Auction Conservation Theorem**: final shares are bounded pointwise by `owed`
    AND sum to **exactly** `repay` whenever `repay ≤ owed.sum`. -/
theorem auction_exact_conservation (owed : List Nat) (repay : Nat) (hrepay : repay ≤ owed.sum) :
    let init := owed.zip (baseShares owed repay owed.sum)
    let rem := repay - (baseShares owed repay owed.sum).sum
    let (finalPairs, rem') := redistRev init.reverse rem
    (∀ p ∈ finalPairs, p.2 ≤ p.1) ∧
    (finalPairs.map (fun p => p.2)).sum = repay ∧
    rem' = 0 := by
  dsimp only
  have hsum_le := baseShares_sum_le owed repay owed.sum rfl
  have hlen : (owed.zip (baseShares owed repay owed.sum)).length = owed.length := by
    simp [baseShares]
  have hfst : ∀ xs : List Nat, ((xs.zip (baseShares xs repay owed.sum)).map Prod.fst) = xs := by
    intro xs
    induction xs with
    | nil => simp [baseShares]
    | cons x rest ih =>
      simp only [baseShares, List.map_cons, List.zip_cons_cons] at ih ⊢
      exact congrArg (x :: ·) ih
  have hsnd : ∀ xs : List Nat,
      ((xs.zip (baseShares xs repay owed.sum)).map Prod.snd) = baseShares xs repay owed.sum := by
    intro xs
    induction xs with
    | nil => simp [baseShares]
    | cons x rest ih =>
      simp only [baseShares, List.map_cons, List.zip_cons_cons] at ih ⊢
      exact congrArg (min (repay * x / owed.sum) x :: ·) ih
  have hbound_zip : ∀ xs : List Nat,
      ∀ p ∈ xs.zip (baseShares xs repay owed.sum), p.2 ≤ p.1 := by
    intro xs
    induction xs with
    | nil => simp [baseShares]
    | cons x rest ih =>
      intro p hp
      simp only [baseShares, List.map_cons, List.zip_cons_cons, List.mem_cons] at hp
      cases hp with
      | inl heq =>
        subst heq
        exact Nat.min_le_right _ _
      | inr hmem =>
        exact ih p hmem
  have hbound_rev : ∀ p ∈ (owed.zip (baseShares owed repay owed.sum)).reverse, p.2 ≤ p.1 := by
    intro p hp
    exact hbound_zip owed p (List.mem_reverse.mp hp)
  have hred := redistRev_sum_and_rem
    (owed.zip (baseShares owed repay owed.sum)).reverse
    (repay - (baseShares owed repay owed.sum).sum)
    hbound_rev
  have hsum_rev_snd :
      (((owed.zip (baseShares owed repay owed.sum)).reverse).map Prod.snd).sum =
        (baseShares owed repay owed.sum).sum := by
    rw [List.map_reverse, List.sum_reverse, hsnd owed]
  have hsum_rev_cap :
      (((owed.zip (baseShares owed repay owed.sum)).reverse).map (fun p => p.1 - p.2)).sum +
        (baseShares owed repay owed.sum).sum = owed.sum := by
    rw [List.map_reverse, List.sum_reverse]
    have haux : ∀ (ps : List (Nat × Nat)),
        (∀ p ∈ ps, p.2 ≤ p.1) →
        (ps.map (fun p => p.1 - p.2)).sum + (ps.map Prod.snd).sum = (ps.map Prod.fst).sum := by
      intro ps hps
      induction ps with
      | nil => simp
      | cons hd tl ih =>
        simp only [List.map_cons, List.sum_cons]
        have hhd := hps hd (by simp)
        have htl := ih (fun q hq => hps q (by simp [hq]))
        omega
    have hx := haux (owed.zip (baseShares owed repay owed.sum)) (hbound_zip owed)
    rw [hfst owed, hsnd owed] at hx
    exact hx
  dsimp only at hred
  have hcap_le : repay - (baseShares owed repay owed.sum).sum ≤
      (((owed.zip (baseShares owed repay owed.sum)).reverse).map (fun p => p.1 - p.2)).sum := by
    omega
  have hrem0 := hred.2 hcap_le
  have hfinal_sum :
      ((redistRev (owed.zip (baseShares owed repay owed.sum)).reverse
        (repay - (baseShares owed repay owed.sum).sum)).1.map Prod.snd).sum = repay := by
    have hsum_eq :
        ((redistRev (owed.zip (baseShares owed repay owed.sum)).reverse
          (repay - (baseShares owed repay owed.sum).sum)).1.map Prod.snd).sum +
        (redistRev (owed.zip (baseShares owed repay owed.sum)).reverse
          (repay - (baseShares owed repay owed.sum).sum)).2 =
        (((owed.zip (baseShares owed repay owed.sum)).reverse).map Prod.snd).sum +
          (repay - (baseShares owed repay owed.sum).sum) := hred.1
    rw [hrem0, hsum_rev_snd] at hsum_eq
    omega
  exact ⟨redistRev_bounded _ _ hbound_rev, hfinal_sum, hrem0⟩

-- ===========================================================================
-- 3. Syndicate Rollup Vault Escrow Isolation & Unbond Disjointness
-- ===========================================================================

/-- Rollup treasury disbursement only spends from `settled + promoted`, leaving
    `pendingInboxEscrow` strictly untouched and available for `ForceExit`. -/
theorem rollup_force_exit_escrow_isolated
    (vaultTotal settled pendingInbox promoted payout : Nat)
    (hpart : settled + pendingInbox ≤ vaultTotal)
    (hpromo : promoted ≤ pendingInbox)
    (hpay : payout ≤ settled + promoted) :
    pendingInbox - promoted ≤ vaultTotal - payout := by
  omega

/-- Model of unconditional `validate_sovereign_governance_rotation` guard from
    `syndicate_rollup.rs:1132-1147` (note: `quorumPower` assumes `total > 0`;
    `replicated.rs` falls back to `self.quorum` when `total == 0`). -/
def govRotationAllows (slashed pendingUnbonds : List String) (cid : String) : Bool :=
  !slashed.contains cid && !pendingUnbonds.contains cid

theorem gov_rotation_blocks_pending_unbond (slashed pendingUnbonds : List String) (cid : String)
    (hunbond : cid ∈ pendingUnbonds) :
    govRotationAllows slashed pendingUnbonds cid = false := by
  unfold govRotationAllows
  simp [hunbond]

theorem gov_rotation_blocks_slashed (slashed pendingUnbonds : List String) (cid : String)
    (hsl : cid ∈ slashed) :
    govRotationAllows slashed pendingUnbonds cid = false := by
  unfold govRotationAllows
  simp [hsl]

end VeilLigerito.ProtocolInvariants
