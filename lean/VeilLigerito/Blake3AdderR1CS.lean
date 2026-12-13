/-!
# BLAKE3 Carry-Free 32-Bit Addition R1CS Equivalence

Machine-checked proof of the carry-free 32-bit addition R1CS encoding used in
`crates/veil-ligerito/src/blake3_r1cs.rs` (`emit_add32`).

For any `x, y, s : BitVec 32`, our BLAKE3 circuit emits exactly 32 `GF(2)` R1CS
constraints (using zero materialized carry wires!):
- Row `0`:       `s₀ = x₀ ⊕ y₀`
- Row `1`:       `x₀ ∧ y₀ = s₁ ⊕ x₁ ⊕ y₁`
- Row `i + 1` (`i = 1..30`):
                 `(s_i ⊕ y_i) ∧ (s_i ⊕ x_i) = (s_{i+1} ⊕ x_{i+1} ⊕ y_{i+1}) ⊕ (s_i ⊕ x_i ⊕ y_i)`

We prove `add32_r1cs_iff`: these 32 quadratic constraints hold **if and only if**
`s = x + y` (exact modular `BitVec 32` addition mod `2^32`).
-/

namespace VeilLigerito.Blake3AdderR1CS

/-- Majority of three bits: `maj a b c = (a ∧ b) ∨ (a ∧ c) ∨ (b ∧ c)`. -/
def maj (a b c : Bool) : Bool :=
  (a && b) || (a && c) || (b && c)

/-- Standard ripple carry into bit position `i` when adding `x` and `y`. -/
def rippleCarry (x y : BitVec 32) : Nat → Bool
  | 0 => false
  | i + 1 => maj (x.getLsbD i) (y.getLsbD i) (rippleCarry x y i)

/-- Implicit carry bit reconstructed from `(x, y, s)` at position `i`:
    `c_0 = false`, `c_i = s_i ⊕ x_i ⊕ y_i` for `i ≥ 1`. -/
def implicitCarry (x y s : BitVec 32) : Nat → Bool
  | 0 => false
  | i + 1 => xor (xor (s.getLsbD (i + 1)) (x.getLsbD (i + 1))) (y.getLsbD (i + 1))

/-- The exact 32 carry-free R1CS constraints emitted by `blake3_r1cs::emit_add32`. -/
def Add32R1CS (x y s : BitVec 32) : Prop :=
  (s.getLsbD 0 = xor (x.getLsbD 0) (y.getLsbD 0)) ∧
  ((x.getLsbD 0 && y.getLsbD 0) = xor (xor (s.getLsbD 1) (x.getLsbD 1)) (y.getLsbD 1)) ∧
  (∀ i : Nat, 1 ≤ i → i < 31 →
    ((xor (s.getLsbD i) (y.getLsbD i)) && (xor (s.getLsbD i) (x.getLsbD i))) =
      xor (xor (xor (s.getLsbD (i + 1)) (x.getLsbD (i + 1))) (y.getLsbD (i + 1)))
          (xor (xor (s.getLsbD i) (x.getLsbD i)) (y.getLsbD i)))

/-- Boolean identity at bit `i ≥ 1`:
    `(s ⊕ y) ∧ (s ⊕ x) = c_next ⊕ (s ⊕ x ⊕ y)` iff `c_next = maj x y (s ⊕ x ⊕ y)`. -/
theorem carry_free_step_iff (xi yi si cNext : Bool) :
    ((xor si yi && xor si xi) = xor cNext (xor (xor si xi) yi)) ↔
    (cNext = maj xi yi (xor (xor si xi) yi)) := by
  cases xi <;> cases yi <;> cases si <;> cases cNext <;> decide

/-- Bit-0 majority simplifies to `x_0 ∧ y_0`. -/
theorem maj_false (a b : Bool) : maj a b false = (a && b) := by
  cases a <;> cases b <;> decide

/-- Inverting `c = s ⊕ x ⊕ y` recovers `s = x ⊕ y ⊕ c`. -/
theorem sum_from_carry_iff (xi yi si ci : Bool) :
    (ci = xor (xor si xi) yi) ↔ (si = xor (xor xi yi) ci) := by
  cases xi <;> cases yi <;> cases si <;> cases ci <;> decide

/-- Key inductive equivalence: `Add32R1CS x y s` holds iff every bit `i < 32` satisfies
    the ripple-carry sum equation `s_i = x_i ⊕ y_i ⊕ rippleCarry x y i`. -/
theorem add32R1CS_iff_bits (x y s : BitVec 32) :
    Add32R1CS x y s ↔
      ∀ i : Nat, i < 32 →
        s.getLsbD i = xor (xor (x.getLsbD i) (y.getLsbD i)) (rippleCarry x y i) := by
  constructor
  · intro ⟨h0, h1, hStep⟩
    have hCarry : ∀ i : Nat, i < 32 → implicitCarry x y s i = rippleCarry x y i := by
      intro i hi
      induction i with
      | zero => rfl
      | succ k ih =>
        cases k with
        | zero =>
          simp only [implicitCarry, rippleCarry, maj_false]
          exact h1.symm
        | succ m =>
          have hm1 : 1 ≤ m + 1 := Nat.succ_le_succ (Nat.zero_le m)
          have hm31 : m + 1 < 31 := by omega
          have hEq := hStep (m + 1) hm1 hm31
          have hIff := (carry_free_step_iff (x.getLsbD (m + 1)) (y.getLsbD (m + 1))
            (s.getLsbD (m + 1)) (implicitCarry x y s (m + 2))).mp hEq
          have hPrev : implicitCarry x y s (m + 1) = rippleCarry x y (m + 1) := ih (by omega)
          simp only [implicitCarry] at hPrev
          change implicitCarry x y s (m + 2) =
            maj (x.getLsbD (m + 1)) (y.getLsbD (m + 1)) (rippleCarry x y (m + 1))
          rw [hIff, hPrev]
    intro i hi
    cases i with
    | zero =>
      simp only [rippleCarry, Bool.xor_false]
      exact h0
    | succ k =>
      have hc := hCarry (k + 1) hi
      simp only [implicitCarry] at hc
      exact (sum_from_carry_iff (x.getLsbD (k + 1)) (y.getLsbD (k + 1))
        (s.getLsbD (k + 1)) (rippleCarry x y (k + 1))).mp hc.symm
  · intro hBits
    refine ⟨?_, ?_, ?_⟩
    · have h0 := hBits 0 (by omega)
      simp only [rippleCarry, Bool.xor_false] at h0
      exact h0
    · have h1 := hBits 1 (by omega)
      simp only [rippleCarry, maj_false] at h1
      exact (sum_from_carry_iff (x.getLsbD 1) (y.getLsbD 1) (s.getLsbD 1)
        (x.getLsbD 0 && y.getLsbD 0)).mpr h1
    · intro i hi1 hi31
      have hi := hBits i (by omega)
      have hiNext := hBits (i + 1) (by omega)
      have hc_i : rippleCarry x y i = xor (xor (s.getLsbD i) (x.getLsbD i)) (y.getLsbD i) :=
        (sum_from_carry_iff (x.getLsbD i) (y.getLsbD i) (s.getLsbD i) (rippleCarry x y i)).mpr hi
      have hc_next :
          rippleCarry x y (i + 1) =
            xor (xor (s.getLsbD (i + 1)) (x.getLsbD (i + 1))) (y.getLsbD (i + 1)) :=
        (sum_from_carry_iff (x.getLsbD (i + 1)) (y.getLsbD (i + 1))
          (s.getLsbD (i + 1)) (rippleCarry x y (i + 1))).mpr hiNext
      apply (carry_free_step_iff (x.getLsbD i) (y.getLsbD i) (s.getLsbD i)
        (xor (xor (s.getLsbD (i + 1)) (x.getLsbD (i + 1))) (y.getLsbD (i + 1)))).mpr
      rw [← hc_next, ← hc_i]
      rfl

/-- Full-adder 1-bit arithmetic invariant. -/
theorem full_adder_nat (a b c : Bool) :
    a.toNat + b.toNat + c.toNat = (xor (xor a b) c).toNat + 2 * (maj a b c).toNat := by
  cases a <;> cases b <;> cases c <;> decide

/-- Bit extraction lemma: `n % 2^(k+1) = n % 2^k + ((n.testBit k).toNat * 2^k)`. -/
theorem mod_pow2_succ (n k : Nat) :
    n % 2 ^ (k + 1) = n % 2 ^ k + (n.testBit k).toNat * 2 ^ k := by
  have h1 : n % 2 ^ (k + 1) = n % 2 ^ k + 2 ^ k * ((n / 2 ^ k) % 2) := by
    rw [Nat.pow_succ, Nat.mod_mul]
  rw [h1, Nat.mul_comm (2 ^ k)]
  have hbit : (n.testBit k).toNat = (n / 2 ^ k) % 2 := by
    rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.and_comm, Nat.and_one_is_mod]
    have hlt : (n / 2 ^ k) % 2 < 2 := Nat.mod_lt _ (by omega)
    rcases (by omega : (n / 2 ^ k) % 2 = 0 ∨ (n / 2 ^ k) % 2 = 1) with h | h
    · rw [h]; rfl
    · rw [h]; rfl
  rw [hbit]

/-- Ripple-carry invariant over the low `k ≤ 32` bits:
    if `s_i = x_i ⊕ y_i ⊕ c_i` for all `i < k`, then
    `(x % 2^k) + (y % 2^k) = (s % 2^k) + c_k * 2^k`. -/
theorem ripple_sum_mod_pow2 (x y s : BitVec 32) (k : Nat) (hk : k ≤ 32)
    (hBits : ∀ i : Nat, i < k →
      s.getLsbD i = xor (xor (x.getLsbD i) (y.getLsbD i)) (rippleCarry x y i)) :
    x.toNat % 2 ^ k + y.toNat % 2 ^ k =
      s.toNat % 2 ^ k + (rippleCarry x y k).toNat * 2 ^ k := by
  induction k with
  | zero =>
    simp [rippleCarry, Nat.mod_one]
  | succ m ih =>
    have hm : m ≤ 32 := by omega
    have hPrev := ih hm (fun i hi => hBits i (by omega))
    have hBitM := hBits m (by omega)
    rw [mod_pow2_succ x.toNat m, mod_pow2_succ y.toNat m, mod_pow2_succ s.toNat m]
    have hx : x.toNat.testBit m = x.getLsbD m := by rfl
    have hy : y.toNat.testBit m = y.getLsbD m := by rfl
    have hs : s.toNat.testBit m = s.getLsbD m := by rfl
    rw [hx, hy, hs, hBitM]
    have hFA := full_adder_nat (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)
    change x.toNat % 2 ^ m + (x.getLsbD m).toNat * 2 ^ m +
        (y.toNat % 2 ^ m + (y.getLsbD m).toNat * 2 ^ m) =
      s.toNat % 2 ^ m +
        (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m +
      (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat * 2 ^ (m + 1)
    have hPow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hPow]
    have hFAmul :
        (x.getLsbD m).toNat * 2 ^ m + (y.getLsbD m).toNat * 2 ^ m +
          (rippleCarry x y m).toNat * 2 ^ m =
        (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m +
          (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat * (2 * 2 ^ m) := by
      have := congrArg (· * 2 ^ m) hFA
      simp only [Nat.add_mul] at this
      rw [Nat.mul_comm 2 (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat,
          Nat.mul_assoc] at this
      exact this
    omega

/-- Bit-level arithmetic of `x + y`: the low `k` bits of `x + y` match `rippleCarry` directly. -/
theorem add_bits_eq_ripple (x y : BitVec 32) (k : Nat) (hk : k ≤ 32) :
    (∀ i : Nat, i < k →
      (x + y).getLsbD i = xor (xor (x.getLsbD i) (y.getLsbD i)) (rippleCarry x y i)) ∧
    (x.toNat % 2 ^ k + y.toNat % 2 ^ k =
      (x + y).toNat % 2 ^ k + (rippleCarry x y k).toNat * 2 ^ k) := by
  induction k with
  | zero =>
    refine ⟨fun _ hi => absurd hi (Nat.not_lt_zero _), ?_⟩
    simp [rippleCarry, Nat.mod_one]
  | succ m ih =>
    have hm : m ≤ 32 := by omega
    obtain ⟨hBitsM, hModM⟩ := ih hm
    have hSumMod : (x + y).toNat % 2 ^ (m + 1) = (x.toNat + y.toNat) % 2 ^ (m + 1) := by
      change ((x.toNat + y.toNat) % 2 ^ 32) % 2 ^ (m + 1) = (x.toNat + y.toNat) % 2 ^ (m + 1)
      have hDiv : 2 ^ (m + 1) ∣ 2 ^ 32 := Nat.pow_dvd_pow 2 (by omega)
      exact Nat.mod_mod_of_dvd (x.toNat + y.toNat) hDiv
    -- Extract the m-th bit of (x + y) from the modular invariant at m.
    have hAddMod : (x.toNat + y.toNat) % 2 ^ (m + 1) =
        (x.toNat % 2 ^ (m + 1) + y.toNat % 2 ^ (m + 1)) % 2 ^ (m + 1) := by
      rw [Nat.add_mod]
    rw [mod_pow2_succ x.toNat m, mod_pow2_succ y.toNat m] at hAddMod
    have hx : x.toNat.testBit m = x.getLsbD m := by rfl
    have hy : y.toNat.testBit m = y.getLsbD m := by rfl
    rw [hx, hy] at hAddMod
    have hFA := full_adder_nat (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)
    have hPow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
    have hFAmul :
        (x.getLsbD m).toNat * 2 ^ m + (y.getLsbD m).toNat * 2 ^ m +
          (rippleCarry x y m).toNat * 2 ^ m =
        (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m +
          (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat * 2 ^ (m + 1) := by
      have := congrArg (· * 2 ^ m) hFA
      simp only [Nat.add_mul] at this
      rw [Nat.mul_comm 2 (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat,
          Nat.mul_assoc, ← hPow] at this
      exact this
    have hComb :
        x.toNat % 2 ^ m + (x.getLsbD m).toNat * 2 ^ m +
          (y.toNat % 2 ^ m + (y.getLsbD m).toNat * 2 ^ m) =
        (x + y).toNat % 2 ^ m +
          (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m +
          (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat * 2 ^ (m + 1) := by
      omega
    have hLt : (x + y).toNat % 2 ^ m +
        (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m < 2 ^ (m + 1) := by
      have h1 : (x + y).toNat % 2 ^ m < 2 ^ m := Nat.mod_lt _ (Nat.two_pow_pos m)
      have h2 : (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat ≤ 1 := by
        cases (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)) <;> decide
      have h3 : (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m ≤ 2 ^ m := by
        calc _ ≤ 1 * 2 ^ m := Nat.mul_le_mul_right _ h2
          _ = 2 ^ m := Nat.one_mul _
      omega
    have hNewMod : (x + y).toNat % 2 ^ (m + 1) =
        (x + y).toNat % 2 ^ m +
          (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m := by
      rw [hSumMod, hAddMod, hComb, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLt]
    have hBitEqNat : ((x + y).getLsbD m).toNat =
        (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat := by
      have hStep := mod_pow2_succ (x + y).toNat m
      have hs : (x + y).toNat.testBit m = (x + y).getLsbD m := by rfl
      rw [hs] at hStep
      have hMulEq : ((x + y).getLsbD m).toNat * 2 ^ m =
          (xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m)).toNat * 2 ^ m := by
        omega
      exact Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos m) hMulEq
    have hBitEq : (x + y).getLsbD m =
        xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m) := by
      cases hL : (x + y).getLsbD m <;>
        cases hR : xor (xor (x.getLsbD m) (y.getLsbD m)) (rippleCarry x y m) <;>
        simp [hL, hR] at hBitEqNat <;> rfl
    refine ⟨?_, ?_⟩
    · intro i hi
      rcases (by omega : i < m ∨ i = m) with hlt | heq
      · exact hBitsM i hlt
      · subst heq; exact hBitEq
    · rw [mod_pow2_succ x.toNat m, mod_pow2_succ y.toNat m, hx, hy, hNewMod]
      change _ = _ + (maj (x.getLsbD m) (y.getLsbD m) (rippleCarry x y m)).toNat * 2 ^ (m + 1)
      exact hComb

/-- **Main BLAKE3 Adder R1CS Theorem (Completeness & Soundness)**:
    The 32 carry-free R1CS constraints `Add32R1CS x y s` hold if and only if
    `s = x + y` in `BitVec 32` (exact modular 32-bit addition). -/
theorem add32_r1cs_iff (x y s : BitVec 32) :
    Add32R1CS x y s ↔ s = x + y := by
  constructor
  · intro hR1CS
    have hBits := (add32R1CS_iff_bits x y s).mp hR1CS
    have hEq := ripple_sum_mod_pow2 x y s 32 (Nat.le_refl 32) hBits
    have hxMod : x.toNat % 2 ^ 32 = x.toNat := Nat.mod_eq_of_lt x.isLt
    have hyMod : y.toNat % 2 ^ 32 = y.toNat := Nat.mod_eq_of_lt y.isLt
    have hsMod : s.toNat % 2 ^ 32 = s.toNat := Nat.mod_eq_of_lt s.isLt
    rw [hxMod, hyMod, hsMod] at hEq
    apply BitVec.eq_of_toNat_eq
    change s.toNat = (x.toNat + y.toNat) % 2 ^ 32
    rw [hEq, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt s.isLt]
  · intro hSum
    subst hSum
    apply (add32R1CS_iff_bits x y (x + y)).mpr
    exact (add_bits_eq_ripple x y 32 (Nat.le_refl 32)).1

end VeilLigerito.Blake3AdderR1CS
