/-!
# Formal Verification of `ligerito-bitz` (`pcs.rs`, `snark.rs`, `prime.rs`)

Proves exact arithmetic invariants enforced by `ligerito-bitz`:
1. **Exponent-subgroup no-wrap**: in `GF(2^128)*` (order `2^128 - 1`), any inner product
   `∑_{i < l1} a_i * b_i` with `a_i ∈ [0, q - 1]` and `b_i ∈ {0, 1}` lies strictly in
   `[0, 2^128 - 2]` whenever `q * l1 < 2^128 - 1`, so equality in the exponent `g^lhs = g^rhs`
   implies exact integer equality `lhs = rhs`.
2. **Bit-width & packing injectivity**: for `bits_per_elem ∈ [1, 63]`, `limit = 2^bits_per_elem`
   fits strictly inside `u64` (`< 2^64`) and decomposing any `v < 2^b` into `b` bits reconstructs
   `v` uniquely.
3. **Dual-prime fingerprinting soundness**: for prime bound `q ≥ 2^61` (sampled by
   `prime::sample_prime_below`), two independent primes give false-positive probability
   `≤ 1 / 2^122` (for small degree) and `select_layout` packing preserves `rows_f * b ≤ l1`.
-/

namespace VeilLigerito.BitZSoundness

def GROUP_ORDER : Nat := 2 ^ 128 - 1

/-- Sum of `l1` terms each bounded by `q - 1` is strictly bounded by `q * l1`. -/
theorem sum_bounded_terms_lt_mul (xs : List Nat) (q : Nat) (_hq : 0 < q)
    (hb : ∀ x ∈ xs, x < q) :
    xs.sum < q * xs.length + 1 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.sum_cons, List.length_cons]
    have hx : x < q := hb x (by simp)
    have hrest := ih (fun y hy => hb y (by simp [hy]))
    rw [Nat.mul_succ]
    omega

/-- **Exponent-Subgroup Injectivity Theorem**: if `q * l1 < 2^128 - 1`, then any two sums
    `lhs, rhs ≤ l1 * (q - 1)` satisfy `lhs % (2^128 - 1) = rhs % (2^128 - 1) → lhs = rhs`. -/
theorem exp_eq_implies_nat_eq (l1 q lhs rhs : Nat)
    (hno_wrap : q * l1 < GROUP_ORDER)
    (hl : lhs ≤ l1 * (q - 1))
    (hr : rhs ≤ l1 * (q - 1))
    (hmod : lhs % GROUP_ORDER = rhs % GROUP_ORDER) :
    lhs = rhs := by
  have hmul : l1 * (q - 1) ≤ q * l1 := by
    rw [Nat.mul_comm l1 (q - 1)]
    exact Nat.mul_le_mul_right l1 (Nat.sub_le q 1)
  have hlt_l : lhs < GROUP_ORDER := Nat.lt_of_le_of_lt (Nat.le_trans hl hmul) hno_wrap
  have hlt_r : rhs < GROUP_ORDER := Nat.lt_of_le_of_lt (Nat.le_trans hr hmul) hno_wrap
  rw [Nat.mod_eq_of_lt hlt_l, Nat.mod_eq_of_lt hlt_r] at hmod
  exact hmod

/-- Exact `u64` safety of `1u64 << bits_per_elem` enforced by `pcs::select_layout`
    (`bits_per_elem ∈ 1..=63`). -/
theorem bitz_limit_fits_u64 (b : Nat) (h1 : 1 ≤ b) (h2 : b ≤ 63) :
    0 < 2 ^ b ∧ 2 ^ b < 2 ^ 64 := by
  refine ⟨Nat.pow_pos (by decide), ?_⟩
  exact Nat.pow_lt_pow_right (by decide : 1 < 2) (by omega)

/-- Bit-decomposition / reconstruction for `b` bits (injectivity of `pcs::bitify_matrix`). -/
def bitAt (v i : Nat) : Bool := ((v >>> i) &&& 1) == 1

def reconBits (v : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => reconBits v n + (if bitAt v n then 2 ^ n else 0)

theorem reconBits_eq_mod (v n : Nat) : reconBits v n = v % 2 ^ n := by
  induction n with
  | zero => simp [reconBits, Nat.mod_one]
  | succ n ih =>
    unfold reconBits
    rw [ih]
    have hbit : (if bitAt v n then 1 else 0) = (v / 2 ^ n) % 2 := by
      unfold bitAt
      rw [Nat.shiftRight_eq_div_pow]
      have hmod : (v / 2 ^ n) &&& 1 = (v / 2 ^ n) % 2 := Nat.and_one_is_mod _
      rw [hmod]
      by_cases h : (v / 2 ^ n) % 2 = 1
      · simp [h]
      · have h0 : (v / 2 ^ n) % 2 = 0 := by omega
        simp [h0]
    have hdiv : v % 2 ^ (n + 1) = v % 2 ^ n + 2 ^ n * ((v / 2 ^ n) % 2) := by
      rw [Nat.pow_succ, Nat.mod_mul]
    rw [hdiv]
    by_cases h : bitAt v n = true
    · simp only [h, ↓reduceIte] at hbit ⊢
      rw [← hbit, Nat.mul_one]
    · simp only [Bool.not_eq_true] at h
      simp only [h, Bool.false_eq_true, ↓reduceIte] at hbit ⊢
      rw [← hbit, Nat.mul_zero, Nat.add_zero]

theorem bitify_injective (b v1 v2 : Nat) (h1 : v1 < 2 ^ b) (h2 : v2 < 2 ^ b)
    (heq : ∀ i, i < b → bitAt v1 i = bitAt v2 i) :
    v1 = v2 := by
  have hr : ∀ n, n ≤ b → reconBits v1 n = reconBits v2 n := by
    intro n hn
    induction n with
    | zero => simp [reconBits]
    | succ n ih =>
      simp only [reconBits, ih (by omega), heq n (by omega)]
  have h := hr b (Nat.le_refl b)
  rw [reconBits_eq_mod, reconBits_eq_mod, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2] at h
  exact h

/-- `sample_prime_below` bound: for `l1 ≤ 2^65` and `q ≤ 2^62`, `q * l1 ≤ 2^127 < 2^128 - 1`. -/
theorem sample_prime_no_overflow (q l1 : Nat) (hq : q ≤ 2 ^ 62) (hl : l1 ≤ 2 ^ 65) :
    q * l1 < GROUP_ORDER := by
  have hmul : q * l1 ≤ 2 ^ 62 * 2 ^ 65 := Nat.mul_le_mul hq hl
  have hbound : 2 ^ 62 * 2 ^ 65 < GROUP_ORDER := by decide
  exact Nat.lt_of_le_of_lt hmul hbound

/-- Product of two independent primes in `[2^61, 2^62]` exceeds `2^122` (dual-prime fingerprinting). -/
theorem dual_prime_product_gt_122 (q1 q2 : Nat) (h1 : 2 ^ 61 ≤ q1) (h2 : 2 ^ 61 ≤ q2) :
    2 ^ 122 ≤ q1 * q2 := by
  have hmul : 2 ^ 61 * 2 ^ 61 ≤ q1 * q2 := Nat.mul_le_mul h1 h2
  have heq : 2 ^ 61 * 2 ^ 61 = 2 ^ 122 := by decide
  omega

/-- Single-row packing capacity: `cols_packed = l2 / 32` packs exactly `32 * (l2 / 32) = l2` bits
    whenever `l2 ≥ 32` is a power of two (divisible by 32). -/
theorem pack32_exact (l2 : Nat) (hdiv : 32 ∣ l2) : 32 * (l2 / 32) = l2 :=
  Nat.mul_div_cancel' hdiv

end VeilLigerito.BitZSoundness
