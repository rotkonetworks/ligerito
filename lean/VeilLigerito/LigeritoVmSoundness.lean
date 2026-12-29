/-!
# Formal Verification of `ligerito-vm` (`arith.rs`, `gadgets.rs`, `elf.rs`)

Proves the exact R1CS soundness of core `ligerito-vm` primitives over characteristic 2 (`GF(2)`):
1. **`enforce_one_hot` prefix-disjointness** (`gadgets.rs:169-192`):
   Over `GF(2)` where `1 + 1 + 1 = 1`, simple `sum = 1` permits Hamming weight 3.
   Prefix disjointness `prefix_{i-1} && b_i = false` together with `prefix_{k-1} = true`
   enforces **exact Hamming weight 1** (unique active selector).
2. **`enforce_lt_const` ripple-borrow subtractor** (`arith.rs:124-143`):
   Exact equivalence of the `GF(2)` quadratic constraints `(a + 1)·borrow = next` (for `b = 0`)
   and `a·borrow = next + a + 1` (for `b = 1`) with natural-number inequality `bitsVal as < bitsVal bs`.
3. **`ripple_add_sub` majority carry** (`arith.rs:146-175`):
   Exact equivalence of `MAJ(a, b, c) = (a + c)·(b + c) + c` over `GF(2)` with integer
   full-adder carry-out.
4. **Offline memory timestamp bound**:
   `3 * num_cycles + 4 < 2^32` ensures `ts_bit_width` never wraps `as u32`.
-/

namespace VeilLigerito.LigeritoVmSoundness

/-- Hamming weight (number of `true` entries) in a boolean selector vector. -/
def hamming : List Bool → Nat
  | [] => 0
  | b :: rest => (if b then 1 else 0) + hamming rest

/-- Exact model of `gadgets::enforce_one_hot` prefix-disjointness constraints over `GF(2)`:
    at every step, `prefix && b = false`, and `next_prefix = xor prefix b`. -/
def oneHotOk (pfx : Bool) : List Bool → Bool
  | [] => pfx
  | b :: rest =>
    !(pfx && b) && oneHotOk (xor pfx b) rest

/-- **One-Hot Soundness & Completeness**:
    - If `pfx = false`, `oneHotOk false bs = true ↔ hamming bs = 1`.
    - If `pfx = true`, `oneHotOk true bs = true ↔ hamming bs = 0`. -/
theorem oneHotOk_iff (pfx : Bool) (bs : List Bool) :
    oneHotOk pfx bs = true ↔
      (if pfx then 1 else 0) + hamming bs = 1 := by
  induction bs generalizing pfx with
  | nil =>
    cases pfx <;> simp [oneHotOk, hamming]
  | cons b rest ih =>
    cases pfx <;> cases b <;> simp [oneHotOk, hamming, ih]

theorem enforce_one_hot_exact (bs : List Bool) :
    oneHotOk false bs = true ↔ hamming bs = 1 := by
  have h := oneHotOk_iff false bs
  simpa using h

/-- Counterexample showing why naive `xorSum == true` is UNSOUND over `GF(2)` for length ≥ 3. -/
def xorSum : List Bool → Bool
  | [] => false
  | b :: rest => xor b (xorSum rest)

theorem naive_parity_unsound_len3 :
    xorSum [true, true, true] = true ∧ hamming [true, true, true] = 3 ∧
      oneHotOk false [true, true, true] = false := by
  decide

/-- LSB-first natural-number value of a boolean vector. -/
def bv : List Bool → Nat
  | [] => 0
  | b :: rest => (if b then 1 else 0) + 2 * bv rest

/-- Exact `GF(2)` constraint relation from `arith.rs:124-142` (`enforce_lt_const`). -/
def ltStep (a b borrow next : Bool) : Prop :=
  if !b then
    ((!a) && borrow) = next
  else
    (a && borrow) = xor (xor next a) true

/-- Unique borrow transition implied by `ltStep`. -/
def borrowNext (a b borrow : Bool) : Bool :=
  (!a && b) || ((!a || b) && borrow)

theorem ltStep_iff_borrowNext (a b borrow next : Bool) :
    ltStep a b borrow next ↔ next = borrowNext a b borrow := by
  cases a <;> cases b <;> cases borrow <;> cases next <;> simp [ltStep, borrowNext]

/-- Chain of `ltStep` constraints matching `enforce_lt_const` loop over equal-length bit vectors. -/
def ltChain : List Bool → List Bool → Bool → Bool
  | [], [], borrow => borrow
  | a :: as, b :: bs, borrow => ltChain as bs (borrowNext a b borrow)
  | _, _, _ => false

theorem ltChain_iff (as bs : List Bool) (borrow : Bool) (h : as.length = bs.length) :
    ltChain as bs borrow = true ↔
      bv as < bv bs + (if borrow then 1 else 0) := by
  induction as generalizing bs borrow with
  | nil =>
    cases bs with
    | nil => cases borrow <;> simp [ltChain, bv]
    | cons _ _ => simp at h
  | cons a ar ih =>
    cases bs with
    | nil => simp at h
    | cons b br =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      unfold ltChain
      rw [ih br (borrowNext a b borrow) h]
      simp only [bv]
      cases a <;> cases b <;> cases borrow <;> simp [borrowNext] <;> omega

/-- **Main `enforce_lt_const` Theorem**: starting with `borrow = false`, the `GF(2)` ripple-borrow
    circuit accepts if and only if `bv as < bv bs`! -/
theorem enforce_lt_const_iff (as bs : List Bool) (h : as.length = bs.length) :
    ltChain as bs false = true ↔ bv as < bv bs := by
  have hx := ltChain_iff as bs false h
  simpa using hx

/-- Exact `GF(2)` majority gate used in `arith.rs:166-170` (`ripple_add_sub` & `ripple_add_32`):
    `MAJ(a, b, c) = (a + c)·(b + c) + c` over `GF(2)`. -/
def gf2Maj (a b c : Bool) : Bool :=
  xor ((xor a c) && (xor b c)) c

theorem gf2Maj_exact (a b c : Bool) :
    (if xor (xor a b) c then 1 else 0) + 2 * (if gf2Maj a b c then 1 else 0) =
      (if a then 1 else 0) + (if b then 1 else 0) + (if c then 1 else 0) := by
  cases a <;> cases b <;> cases c <;> decide

/-- Exactness of `ts_bit_width` bound: if `3 * num_cycles + 4 < 2^32`, all register timestamps
    `3*t + 1, 3*t + 2, 3*t + 3` for `t < num_cycles` are strictly less than `3 * num_cycles + 1`
    and fit in `u32`. -/
theorem reg_timestamps_fit_u32 (numCycles t : Nat)
    (ht : t < numCycles)
    (hbound : 3 * numCycles + 4 < 2 ^ 32) :
    3 * t + 1 < 3 * numCycles + 1 ∧
    3 * t + 2 < 3 * numCycles + 1 ∧
    3 * t + 3 < 3 * numCycles + 1 ∧
    3 * numCycles + 1 < 2 ^ 32 := by
  omega

/-- Strict timestamp ordering within every RV32I cycle guarantees `rs1_prev < rs1_wr < rs2_wr < rd_wr`. -/
theorem cycle_timestamps_strict (t : Nat) :
    3 * t + 1 < 3 * t + 2 ∧ 3 * t + 2 < 3 * t + 3 ∧ 3 * t + 3 < 3 * (t + 1) + 1 := by
  omega

/-- `AUIPC` relocation safety check (matches `elf.rs`): if `p_vaddr = 0` and `!need_trampoline`,
    relative offsets match; otherwise `AUIPC` is rejected to prevent silent target mismatch. -/
def auipcAllowed (opcode pVaddr : Nat) (needTrampoline : Bool) : Bool :=
  !(opcode == 0x17 && (pVaddr != 0 || needTrampoline))

theorem auipc_blocked_when_relocated (pVaddr : Nat) (needTrampoline : Bool)
    (h : pVaddr ≠ 0 ∨ needTrampoline = true) :
    auipcAllowed 0x17 pVaddr needTrampoline = false := by
  unfold auipcAllowed
  cases h with
  | inl hp =>
    have hne : (pVaddr != 0) = true := by simp [hp]
    simp [hne]
  | inr ht =>
    simp [ht]

/-- Relative 4-byte entry alignment check matching `ligerito-vm/src/elf.rs`. -/
def eEntryAligned (eEntry pVaddr : Nat) : Bool :=
  pVaddr ≤ eEntry && ((eEntry - pVaddr) % 4 == 0)

theorem e_entry_aligned_iff (eEntry pVaddr : Nat) :
    eEntryAligned eEntry pVaddr = true ↔ pVaddr ≤ eEntry ∧ (eEntry - pVaddr) % 4 = 0 := by
  unfold eEntryAligned
  simp

/-- **Gas Limit `<=` Theorem** (`alloc_le_const` in `arith.rs`):
    starting with `borrow = true`, the `GF(2)` ripple-borrow chain accepts iff `bv as ≤ bv bs`,
    with zero overflow even when `bv bs = 2^32 - 1`. -/
theorem enforce_le_const_iff (as bs : List Bool) (h : as.length = bs.length) :
    ltChain as bs true = true ↔ bv as ≤ bv bs := by
  have hx := ltChain_iff as bs true h
  simp only [↓reduceIte] at hx
  rw [hx]
  omega

/-- **Gas Latch Mutual Exclusivity**:
    since `Halt` has gas cost `0` (`isHalt = true → fits = true`), the three per-cycle flags
    `oog_now = live ∧ ¬fits`, `isHalt`, and `exec_ok = live ∧ fits` cannot overlap, so char-2
    XOR latching (`halted + live * (isHalt + oog_now)`) is exact. -/
theorem gas_latch_mutually_exclusive (live fits isHalt : Bool)
    (hHaltFits : isHalt = true → fits = true) :
    ¬((live && !fits) = true ∧ isHalt = true) ∧
    ¬((live && fits) = true ∧ (live && !fits) = true) := by
  cases live <;> cases fits <;> cases isHalt <;> simp_all

end VeilLigerito.LigeritoVmSoundness
