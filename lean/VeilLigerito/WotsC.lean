import VeilLigerito.MerkleVerify

/-!
# Formal Verification of 128-bit WOTS+C & Simplex Preimage-Reveal Votes

Machine-checked Lean 4 proofs for `ligerito-wots` (`commonwarexyz/monorepo#6022`):

## Main Results
1. `walkChain_add` & `wotsc_complete`: Walking forward `(maxStep - d)` steps from a signature
   at position `d ≤ maxStep` always recovers the public key chain endpoint `walkChain 0 maxStep seed`.
2. `wotsc_fixed_sum_no_dominance`: For any two distinct equal-length digit lists `d ≠ d'` with
   identical digit sum (`listSum d = listSum d'`), there MUST exist a chain `i` with `d'[i] < d[i]`.
   This certifies why WOTS+C eliminates checksum chains.
3. `wotsc_forge_yields_unrevealed_preimage`: Under step-wise collision resistance of the
   domain-separated hash chain, forging a valid WOTS+C signature on `d' ≠ d` (both having fixed
   sum `targetSum`) forces the forger to produce the exact unrevealed earlier chain node
   `walkChain 0 d'_i seed_i` at some chain `i` with `d'_i < d_i`.
4. `simplex_leafB_binds_secrets`: Under collision resistance of `hashLeafB`, `hashN`, and `hashF`,
   verifying both a `Nullify` and a `Finalize` vote against the same `leafB` recovers both
   committed secrets `(N, F)` — certifying the 32-byte `NullifyFinalize` equivocation fault.
-/

namespace VeilLigerito.WotsC

open VeilLigerito.Merkle

-- ===========================================================================
-- §1. Hash Chain Walking & Completeness
-- ===========================================================================

/-- Walk a domain-separated hash chain `stepFn : Nat → H → H` forward `count` steps
    starting from step index `start`. -/
def walkChain {H : Type u} (stepFn : Nat → H → H) : Nat → Nat → H → H
  | _, 0, x => x
  | start, k + 1, x => walkChain stepFn (start + 1) k (stepFn start x)

/-- Chain walking is additive in step counts. -/
theorem walkChain_add {H : Type u} (stepFn : Nat → H → H) :
    ∀ (start a b : Nat) (x : H),
      walkChain stepFn (start + a) b (walkChain stepFn start a x) =
        walkChain stepFn start (a + b) x
  | start, 0, b, x => by
    simp [walkChain]
  | start, a + 1, b, x => by
    simp only [walkChain]
    have h1 : start + (a + 1) = (start + 1) + a := by omega
    have h2 : a + 1 + b = (a + b) + 1 := by omega
    rw [h1, h2]
    exact walkChain_add stepFn (start + 1) a b (stepFn start x)

/-- **Theorem (WOTS+C Chain Completeness).**
    Walking `(maxStep - d)` steps from a signature value at position `d ≤ maxStep`
    recovers the exact public-key endpoint `walkChain stepFn 0 maxStep seed`. -/
theorem wotsc_complete {H : Type u} (stepFn : Nat → H → H)
    (maxStep d : Nat) (hd : d ≤ maxStep) (seed : H) :
    walkChain stepFn d (maxStep - d) (walkChain stepFn 0 d seed) =
      walkChain stepFn 0 maxStep seed := by
  have h := walkChain_add stepFn 0 d (maxStep - d) seed
  have hsum : d + (maxStep - d) = maxStep := by omega
  simpa [hsum] using h

/-- Step-wise collision resistance of a domain-separated chain hash function. -/
def StepCollisionResistant {H : Type u} (stepFn : Nat → H → H) : Prop :=
  ∀ (step : Nat) (x y : H), stepFn step x = stepFn step y → x = y

/-- Under step-wise collision resistance, `walkChain` is injective in its starting value. -/
theorem walkChain_injective {H : Type u} (stepFn : Nat → H → H)
    (hCR : StepCollisionResistant stepFn) :
    ∀ (start count : Nat) (x y : H),
      walkChain stepFn start count x = walkChain stepFn start count y → x = y
  | _, 0, _, _, h => h
  | start, k + 1, x, y, h => by
    simp only [walkChain] at h
    have hstep := walkChain_injective stepFn hCR (start + 1) k (stepFn start x) (stepFn start y) h
    exact hCR start x y hstep

-- ===========================================================================
-- §2. Fixed-Sum Unforgeability (Why WOTS+C Needs No Checksum Chains)
-- ===========================================================================

/-- Sum of a list of natural numbers (the fixed digit sum `d_0 + ... + d_15 = TARGET_SUM`). -/
def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

/-- If every coordinate satisfies `a_i ≤ b_i`, then `listSum a ≤ listSum b`. -/
private theorem listSum_le_of_pointwise :
    ∀ (a b : List Nat), a.length = b.length →
      (∀ (i : Nat) (ha : i < a.length) (hb : i < b.length), a[i]'ha ≤ b[i]'hb) →
      listSum a ≤ listSum b
  | [], [], _, _ => Nat.le_refl 0
  | x :: xs, y :: ys, hlen, hle => by
    simp only [listSum]
    have hhead : x ≤ y := hle 0 (by simp) (by simp)
    have htail : listSum xs ≤ listSum ys :=
      listSum_le_of_pointwise xs ys (by simp at hlen; exact hlen)
        (fun i ha hb => hle (i + 1) (by simp; omega) (by simp; omega))
    omega
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen

/-- If every coordinate satisfies `a_i ≤ b_i` AND `listSum a = listSum b`, then `a = b`. -/
private theorem eq_of_pointwise_le_and_sum_eq :
    ∀ (a b : List Nat), a.length = b.length →
      (∀ (i : Nat) (ha : i < a.length) (hb : i < b.length), a[i]'ha ≤ b[i]'hb) →
      listSum a = listSum b →
      a = b
  | [], [], _, _, _ => rfl
  | x :: xs, y :: ys, hlen, hle, hsum => by
    have hhead : x ≤ y := hle 0 (by simp) (by simp)
    have htail_le : listSum xs ≤ listSum ys :=
      listSum_le_of_pointwise xs ys (by simp at hlen; exact hlen)
        (fun i ha hb => hle (i + 1) (by simp; omega) (by simp; omega))
    simp only [listSum] at hsum
    have hxy : x = y := by omega
    have htsum : listSum xs = listSum ys := by omega
    have hxsys : xs = ys :=
      eq_of_pointwise_le_and_sum_eq xs ys (by simp at hlen; exact hlen)
        (fun i ha hb => hle (i + 1) (by simp; omega) (by simp; omega)) htsum
    rw [hxy, hxsys]
  | [], _ :: _, hlen, _, _ => by simp at hlen
  | _ :: _, [], hlen, _, _ => by simp at hlen

/-- Decidable witness search for a coordinate where `b_i < a_i`. -/
private theorem exists_lt_of_not_forall_le :
    ∀ (a b : List Nat), a.length = b.length →
      ¬ (∀ (i : Nat) (ha : i < a.length) (hb : i < b.length), a[i]'ha ≤ b[i]'hb) →
      ∃ (i : Nat) (ha : i < a.length) (hb : i < b.length), b[i]'hb < a[i]'ha
  | [], [], _, hnot => by
    exfalso
    apply hnot
    intro i ha
    simp at ha
  | x :: xs, y :: ys, hlen, hnot => by
    by_cases hxy : y < x
    · exact ⟨0, by simp, by simp, hxy⟩
    · have htail_not :
          ¬ (∀ (i : Nat) (ha : i < xs.length) (hb : i < ys.length), xs[i]'ha ≤ ys[i]'hb) := by
        intro hall
        apply hnot
        intro i ha hb
        cases i with
        | zero => simp; omega
        | succ k => exact hall k (by simp at ha; omega) (by simp at hb; omega)
      obtain ⟨k, ha, hb, hlt⟩ :=
        exists_lt_of_not_forall_le xs ys (by simp at hlen; exact hlen) htail_not
      exact ⟨k + 1, by simp; omega, by simp; omega, hlt⟩
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen

/-- **Theorem (WOTS+C Fixed-Sum No-Dominance).**
    For ANY two distinct equal-length digit lists `d ≠ d'` with the same digit sum
    (`listSum d = listSum d'`), there MUST exist a chain index `i` where `d'[i] < d[i]`. -/
theorem wotsc_fixed_sum_no_dominance
    (d d' : List Nat) (hlen : d.length = d'.length)
    (hsum : listSum d = listSum d') (hne : d ≠ d') :
    ∃ (i : Nat) (hd : i < d.length) (hd' : i < d'.length), d'[i]'hd' < d[i]'hd := by
  apply exists_lt_of_not_forall_le d d' hlen
  intro hall
  exact hne (eq_of_pointwise_le_and_sum_eq d d' hlen hall hsum)

/-- **Theorem (WOTS+C Forgery Forces Unrevealed Hash-Chain Preimage).**
    Suppose an honest signature on `d` revealed `sig_i = walkChain stepFn 0 d_i seed_i`,
    and a forger produces values `forged : Nat → H` verifying for a distinct fixed-sum
    digit list `d' ≠ d` (same `listSum`, all `≤ maxStep`) against the same public key endpoints.
    Under step-wise collision resistance, there exists a chain `i` with `d'_i < d_i` such that
    `forged i` equals the exact unrevealed earlier chain node `walkChain stepFn 0 d'_i seed_i`
    (which hashes forward `d_i - d'_i ≥ 1` steps to `sig_i`). -/
theorem wotsc_forge_yields_unrevealed_preimage {H : Type u}
    (stepFn : Nat → Nat → H → H)
    (hCR : ∀ c, StepCollisionResistant (stepFn c))
    (maxStep : Nat)
    (seeds forged : Nat → H)
    (d d' : List Nat)
    (hlen : d.length = d'.length)
    (hsum : listSum d = listSum d')
    (hne : d ≠ d')
    (hd'_le : ∀ (i : Nat) (hi : i < d'.length), d'[i]'hi ≤ maxStep)
    (hver : ∀ (i : Nat) (hi : i < d'.length),
      walkChain (stepFn i) (d'[i]'hi) (maxStep - d'[i]'hi) (forged i) =
        walkChain (stepFn i) 0 maxStep (seeds i)) :
    ∃ (i : Nat) (hd : i < d.length) (hd' : i < d'.length),
      d'[i]'hd' < d[i]'hd ∧
      forged i = walkChain (stepFn i) 0 (d'[i]'hd') (seeds i) ∧
      walkChain (stepFn i) (d'[i]'hd') (d[i]'hd - d'[i]'hd') (forged i) =
        walkChain (stepFn i) 0 (d[i]'hd) (seeds i) := by
  obtain ⟨i, hd, hd', hlt⟩ := wotsc_fixed_sum_no_dominance d d' hlen hsum hne
  have hcomp := wotsc_complete (stepFn i) maxStep (d'[i]'hd') (hd'_le i hd') (seeds i)
  have heq_end :
      walkChain (stepFn i) (d'[i]'hd') (maxStep - d'[i]'hd') (forged i) =
        walkChain (stepFn i) (d'[i]'hd') (maxStep - d'[i]'hd')
          (walkChain (stepFn i) 0 (d'[i]'hd') (seeds i)) := by
    rw [hver i hd', hcomp]
  have hpre : forged i = walkChain (stepFn i) 0 (d'[i]'hd') (seeds i) :=
    walkChain_injective (stepFn i) (hCR i) (d'[i]'hd') (maxStep - d'[i]'hd') _ _ heq_end
  have hfwd :
      walkChain (stepFn i) (d'[i]'hd') (d[i]'hd - d'[i]'hd') (forged i) =
        walkChain (stepFn i) 0 (d[i]'hd) (seeds i) := by
    rw [hpre]
    have hadd := walkChain_add (stepFn i) 0 (d'[i]'hd') (d[i]'hd - d'[i]'hd') (seeds i)
    have hsub : d'[i]'hd' + (d[i]'hd - d'[i]'hd') = d[i]'hd := by omega
    simpa [hsub] using hadd
  exact ⟨i, hd, hd', hlt, hpre, hfwd⟩

-- ===========================================================================
-- §3. Simplex Consensus `leafB` Preimage-Reveal Equivocation Binding
-- ===========================================================================

/-- Collision resistance for a 3-argument commitment hash `H(h_n, h_f, k_fin)`. -/
def CollisionResistant3 {H : Type u} (f : H → H → H → H) : Prop :=
  ∀ a1 b1 c1 a2 b2 c2, f a1 b1 c1 = f a2 b2 c2 → a1 = a2 ∧ b1 = b2 ∧ c1 = c2

/-- **Theorem (Simplex `NullifyFinalize` Equivocation Binding).**
    If a validator commits `leafB = hashLeafB (hashN n) (hashF f) kFin`, and both a
    `Nullify` vote revealing `n'` and a `Finalize` vote revealing `f'` open to `leafB`,
    then under collision resistance `n' = n ∧ f' = f ∧ kFin' = kFin`, so the pair `(n', f')`
    forms a valid 32-byte equivocation proof. -/
theorem simplex_leafB_binds_secrets {H : Type u}
    (hashLeafB : H → H → H → H) (hashN hashF : H → H)
    (hCR3 : CollisionResistant3 hashLeafB)
    (hCRN : CollisionResistant1 hashN)
    (hCRF : CollisionResistant1 hashF)
    (n f kFin n' hF' kFinN f' hN' kFinF : H)
    (hNullify : hashLeafB (hashN n') hF' kFinN = hashLeafB (hashN n) (hashF f) kFin)
    (hFinalize : hashLeafB hN' (hashF f') kFinF = hashLeafB (hashN n) (hashF f) kFin) :
    n' = n ∧ f' = f ∧ kFinN = kFin ∧ kFinF = kFin := by
  obtain ⟨hn_eq, _, hkN⟩ := hCR3 _ _ _ _ _ _ hNullify
  obtain ⟨_, hf_eq, hkF⟩ := hCR3 _ _ _ _ _ _ hFinalize
  exact ⟨hCRN n' n hn_eq, hCRF f' f hf_eq, hkN, hkF⟩

-- ===========================================================================
-- §4. Compact 256-Byte WOTS+C (`L = 15`, 1 Zero Byte, `TARGET_SUM = 1912`)
-- ===========================================================================

/-- **Theorem (Compact 256B WOTS+C Zero-Byte + Fixed-Sum No-Dominance).**
    If two 16-byte digests both satisfy `d[15] = 0` (`d = xs ++ [0]`, `d' = ys ++ [0]`)
    and `listSum xs = listSum ys` with `d ≠ d'`, then `ys` MUST fall strictly below `xs`
    in at least one of the 15 transmitted chains. Thus forging without inverting a chain
    still requires matching all 16 digest bytes identically. -/
theorem wotsc_compact_no_dominance
    (xs ys : List Nat) (hlen : xs.length = ys.length)
    (hsum : listSum xs = listSum ys) (hne : xs ++ [0] ≠ ys ++ [0]) :
    ∃ (i : Nat) (hx : i < xs.length) (hy : i < ys.length), ys[i]'hy < xs[i]'hx := by
  have hxy : xs ≠ ys := fun h => hne (by rw [h])
  exact wotsc_fixed_sum_no_dominance xs ys hlen hsum hxy

-- ===========================================================================
-- §5. Chained WOTS+C Account State-Machine & CPFP Safety
-- ===========================================================================

/-- Abstract chained WOTS+C account state `(counter, key)`. -/
structure AccountState (H : Type u) where
  counter : Nat
  key : H

/-- Single transaction rotation step (models `AccountState::verify_and_rotate`). -/
def rotateAccount {H Msg Sig : Type u}
    (verify : H → Nat → Msg → H → Sig → Prop)
    (st : AccountState H) (body : Msg) (nextKey : H) (sig : Sig)
    (st' : AccountState H) : Prop :=
  verify st.key st.counter body nextKey sig ∧ st' = ⟨st.counter + 1, nextKey⟩

/-- Reachable future state after `k ≥ 1` rotations. -/
inductive MultiRotate {H Msg Sig : Type u}
    (verify : H → Nat → Msg → H → Sig → Prop) :
    AccountState H → AccountState H → Prop
  | step {s1 s2 : AccountState H} {body : Msg} {nk : H} {sig : Sig} :
      rotateAccount verify s1 body nk sig s2 → MultiRotate verify s1 s2
  | trans {s1 s2 s3 : AccountState H} :
      MultiRotate verify s1 s2 → MultiRotate verify s2 s3 → MultiRotate verify s1 s3

/-- **Theorem (Chained Account Replay Impossibility).**
    Any sequence of one or more valid rotations strictly increases `counter`, so no
    transaction bound to `(label, st.counter)` can ever be replayed at any future state. -/
theorem account_rotate_strictly_monotone {H Msg Sig : Type u}
    (verify : H → Nat → Msg → H → Sig → Prop)
    {s1 s2 : AccountState H} (h : MultiRotate verify s1 s2) :
    s1.counter < s2.counter := by
  induction h with
  | step hrot =>
    rcases hrot with ⟨_, rfl⟩
    dsimp only
    omega
  | trans _ _ ih1 ih2 =>
    omega

/-- **Theorem (CPFP Pair Chaining).**
    Validating a CPFP pair `(tx_n, tx_{n+1})` binds `tx_{n+1}` to `tx_n`'s committed `nextKey`
    at `counter + 1` and atomically advances the account to `(counter + 2, nextKey2)`. -/
theorem cpfp_pair_advances_two {H Msg Sig : Type u}
    (verify : H → Nat → Msg → H → Sig → Prop)
    (s0 s1 s2 : AccountState H) (b1 b2 : Msg) (nk1 nk2 : H) (sig1 sig2 : Sig)
    (h1 : rotateAccount verify s0 b1 nk1 sig1 s1)
    (h2 : rotateAccount verify s1 b2 nk2 sig2 s2) :
    verify s0.key s0.counter b1 nk1 sig1 ∧
    verify nk1 (s0.counter + 1) b2 nk2 sig2 ∧
    s2 = ⟨s0.counter + 2, nk2⟩ := by
  rcases h1 with ⟨hv1, rfl⟩
  rcases h2 with ⟨hv2, rfl⟩
  exact ⟨hv1, hv2, rfl⟩

-- ===========================================================================
-- §6. Two-Level Per-View Merkle Tree (`ValidatorSubtree` + `EpochTree`) Soundness
-- ===========================================================================

/-- Global-indexed Merkle authentication path folding (matches `consensus::fold_path`, which folds
    the lower subtree path and the upper epoch path as one global-`(level, pos)` path). -/
def foldMerklePath {H : Type u} (hashParent : Nat → Nat → H → H → H) :
    Nat → Nat → H → List H → H
  | _, _, cur, [] => cur
  | lvl, idx, cur, sib :: rest =>
    let parent :=
      if idx % 2 = 0 then hashParent lvl (idx / 2) cur sib
      else hashParent lvl (idx / 2) sib cur
    foldMerklePath hashParent (lvl + 1) (idx / 2) parent rest

private theorem div_pow_succ (idx k : Nat) :
    (idx / 2) / 2 ^ k = idx / 2 ^ (k + 1) := by
  rw [Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm]

/-- **Theorem (Two-Level Merkle Equivalence).**
    Folding a lower subtree path `lower` (depth `SUBTREE_DEPTH = 6`) from `leaf` to `subtreeRoot`,
    and then folding an upper epoch path `upper` starting at `(lvl + lower.length, idx / 2^lower.length)`,
    produces the EXACT same root as folding the unified path `lower ++ upper` in one pass. -/
theorem two_level_merkle_sound {H : Type u}
    (hashParent : Nat → Nat → H → H → H) :
    ∀ (lower upper : List H) (lvl idx : Nat) (leaf : H),
      foldMerklePath hashParent lvl idx leaf (lower ++ upper) =
        foldMerklePath hashParent (lvl + lower.length) (idx / 2 ^ lower.length)
          (foldMerklePath hashParent lvl idx leaf lower) upper
  | [], upper, lvl, idx, leaf => by
    simp [foldMerklePath]
  | sib :: rest, upper, lvl, idx, leaf => by
    simp only [List.cons_append, foldMerklePath, List.length_cons]
    rw [two_level_merkle_sound hashParent rest upper (lvl + 1) (idx / 2)]
    have hl : lvl + 1 + rest.length = lvl + (rest.length + 1) := by omega
    rw [hl, div_pow_succ]

-- ===========================================================================
-- §7. Zero-Axiom Concrete `decide` Checks
-- ===========================================================================

/-- Wire format v2 target sum `S = 2,585` is realizable by 16 digits in `[0, 255]`
    (`161 × 15 + 170 = 2,585`), so the fixed-sum layer is non-empty. The security theorems
    above (`wotsc_fixed_sum_no_dominance`, `wotsc_forge_yields_unrevealed_preimage`) are generic
    in the sum, so shifting `S` off the midpoint does not touch them. -/
theorem wotsc_target_sum_2585_realizable :
    let d := [161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 170]
    listSum d = 2585 ∧ d.length = 16 ∧ d.all (· ≤ 255) = true := by
  decide

/-- Verifier work at `S = 2,585`: walking every chain from its revealed digit to 255 costs
    `16 × 255 − 2,585 = 1,495` steps (vs `2,040` at the midpoint, −26.7%). -/
theorem wotsc_verify_hashes_2585 : 16 * 255 - 2585 = 1495 ∧ 16 * 255 - 2040 = 2040 := by
  decide

/-- Concrete 15-chain compact 256-byte WOTS+C balanced digit vector (`127 × 8 + 128 × 7 = 1,912`). -/
theorem wotsc_compact_target_1912_balanced :
    listSum [127, 128, 127, 128, 127, 128, 127, 128, 127, 128, 127, 128, 127, 128, 127] = 1912 := by
  decide

/-- Concrete check at `S = 2,585`: raising chain 0 from 161 to 230 forces another chain down. -/
theorem wotsc_fixed_sum_concrete_pair :
    let d  := [161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 170]
    let d' := [230,  92, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 161, 170]
    listSum d = 2585 ∧ listSum d' = 2585 ∧ d'[1]! < d[1]! := by
  decide

end VeilLigerito.WotsC
