/-!
# Algebraic Primitives: Characteristic-2 Finite Fields and Vector Operations

Matches `crates/veil-ligerito/src/field.rs` (`F128` over `GF(2^128)` with GHASH modulus
`x^128 + x^7 + x^2 + x + 1`).

Zero external dependencies (pure Lean 4 core).
-/

namespace VeilLigerito

/-- A finite field of characteristic 2, abstracting `F128 = GF(2^128)`.
    Addition is XOR (`add_self : a + a = 0`), so subtraction coincides with addition. -/
class CharTwoField (F : Type u) extends Add F, Mul F, Zero F, One F where
  add_assoc : ∀ a b c : F, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : F, a + b = b + a
  zero_add : ∀ a : F, 0 + a = a
  add_self : ∀ a : F, a + a = 0
  mul_assoc : ∀ a b c : F, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : F, a * b = b * a
  one_mul : ∀ a : F, 1 * a = a
  zero_mul : ∀ a : F, 0 * a = 0
  left_distrib : ∀ a b c : F, a * (b + c) = a * b + a * c
  inv : F → F
  mul_inv_cancel : ∀ a : F, a ≠ 0 → a * inv a = 1
  zero_ne_one : (0 : F) ≠ 1
  decEq : DecidableEq F

@[instance_reducible]
instance CharTwoField.instDecidableEq {F : Type u} [h : CharTwoField F] : DecidableEq F :=
  h.decEq

namespace CharTwoField

variable {F : Type u} [CharTwoField F]

theorem add_zero (a : F) : a + 0 = a := by
  rw [add_comm, zero_add]

theorem mul_one (a : F) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem mul_zero (a : F) : a * 0 = 0 := by
  rw [mul_comm, zero_mul]

theorem right_distrib (a b c : F) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

/-- Characteristic-2 cancellation: `(a + b) + b = a`. -/
theorem add_cancel_right (a b : F) : (a + b) + b = a := by
  rw [add_assoc, add_self, add_zero]

/-- Characteristic-2 left cancellation: `a + (a + b) = b`. -/
theorem add_cancel_left (a b : F) : a + (a + b) = b := by
  rw [← add_assoc, add_self, zero_add]

/-- Characteristic-2 equivalence: `a + b = c ↔ a = b + c`. -/
theorem add_eq_iff (a b c : F) : a + b = c ↔ a = b + c := by
  constructor
  · intro h
    rw [← h, add_comm a b, add_cancel_left]
  · intro h
    rw [h, add_comm b c, add_cancel_right]

/-- Characteristic-2 zero sum equivalence: `a + b = 0 ↔ a = b`. -/
theorem add_eq_zero_iff (a b : F) : a + b = 0 ↔ a = b := by
  rw [add_eq_iff, add_zero]

/-- Rearrangement helper: `(a + b) + (c + d) = (a + c) + (b + d)`. -/
theorem add_four (a b c d : F) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [add_assoc, ← add_assoc b c d, add_comm b c, add_assoc c b d, ← add_assoc]

end CharTwoField

/-- A length-`n` vector over `F`. -/
abbrev Vec (F : Type u) (n : Nat) := Fin n → F

namespace Vec

variable {F : Type u} [CharTwoField F]

def zero (n : Nat) : Vec F n := fun _ => 0

def add {n : Nat} (u v : Vec F n) : Vec F n := fun i => u i + v i

def smul {n : Nat} (c : F) (v : Vec F n) : Vec F n := fun i => c * v i

infixl:65 " +ᵥ " => Vec.add
infixr:73 " •ᵥ " => Vec.smul

theorem add_assoc {n : Nat} (u v w : Vec F n) : (u +ᵥ v) +ᵥ w = u +ᵥ (v +ᵥ w) := by
  funext i; exact CharTwoField.add_assoc (u i) (v i) (w i)

theorem add_comm {n : Nat} (u v : Vec F n) : u +ᵥ v = v +ᵥ u := by
  funext i; exact CharTwoField.add_comm (u i) (v i)

theorem zero_add {n : Nat} (u : Vec F n) : zero n +ᵥ u = u := by
  funext i; exact CharTwoField.zero_add (u i)

theorem add_zero {n : Nat} (u : Vec F n) : u +ᵥ zero n = u := by
  funext i; exact CharTwoField.add_zero (u i)

theorem add_self {n : Nat} (u : Vec F n) : u +ᵥ u = zero n := by
  funext i; exact CharTwoField.add_self (u i)

theorem add_cancel_left {n : Nat} (u v : Vec F n) : u +ᵥ (u +ᵥ v) = v := by
  funext i; exact CharTwoField.add_cancel_left (u i) (v i)

theorem add_cancel_right {n : Nat} (u v : Vec F n) : (u +ᵥ v) +ᵥ v = u := by
  funext i; exact CharTwoField.add_cancel_right (u i) (v i)

theorem smul_one {n : Nat} (u : Vec F n) : (1 : F) •ᵥ u = u := by
  funext i; exact CharTwoField.one_mul (u i)

theorem smul_add {n : Nat} (c : F) (u v : Vec F n) :
    c •ᵥ (u +ᵥ v) = (c •ᵥ u) +ᵥ (c •ᵥ v) := by
  funext i; exact CharTwoField.left_distrib c (u i) (v i)

/-- Exact Rust correspondence to `ntt::pack_zk_coeffs(prefix, padding, out)`:
    places `pad ∈ F^k` in low-degree slots `0..k` and `pref ∈ F^P` in high-degree slots `k..k+P`. -/
def packZkCoeffs {P k : Nat} (pref : Vec F P) (pad : Vec F k) : Vec F (k + P) :=
  fun i =>
    if h : i.val < k then
      pad ⟨i.val, h⟩
    else
      pref ⟨i.val - k, by omega⟩

/-- Extract the secret prefix (high-degree slots `k..k+P`) from a packed vector. -/
def extractPrefix {P k : Nat} (v : Vec F (k + P)) : Vec F P :=
  fun j => v ⟨k + j.val, by omega⟩

/-- Extract the VEIL padding (low-degree slots `0..k`) from a packed vector. -/
def extractPad {P k : Nat} (v : Vec F (k + P)) : Vec F k :=
  fun j => v ⟨j.val, by omega⟩

omit [CharTwoField F] in
theorem extractPrefix_packZkCoeffs {P k : Nat} (pref : Vec F P) (pad : Vec F k) :
    extractPrefix (packZkCoeffs pref pad) = pref := by
  funext j
  simp only [extractPrefix, packZkCoeffs]
  have hnot : ¬ (k + j.val < k) := by omega
  simp only [hnot, ↓reduceDIte]
  congr 1
  exact Fin.ext (by dsimp; omega)

omit [CharTwoField F] in
theorem extractPad_packZkCoeffs {P k : Nat} (pref : Vec F P) (pad : Vec F k) :
    extractPad (packZkCoeffs pref pad) = pad := by
  funext j
  simp only [extractPad, packZkCoeffs, j.isLt, ↓reduceDIte]

theorem packZkCoeffs_add {P k : Nat} (p1 p2 : Vec F P) (r1 r2 : Vec F k) :
    packZkCoeffs p1 r1 +ᵥ packZkCoeffs p2 r2 = packZkCoeffs (p1 +ᵥ p2) (r1 +ᵥ r2) := by
  funext i
  simp only [Vec.add, packZkCoeffs]
  split <;> rfl

/-- Core prefix-cancellation lemma: adding two preimages with the SAME prefix `s`
    produces a vector whose prefix slots are identically zero! -/
theorem packZkCoeffs_same_prefix_add {P k : Nat} (s : Vec F P) (r1 r2 : Vec F k) :
    packZkCoeffs s r1 +ᵥ packZkCoeffs s r2 = packZkCoeffs (Vec.zero P) (r1 +ᵥ r2) := by
  rw [packZkCoeffs_add, Vec.add_self]

/-- Converse: if two vectors have DIFFERENT prefixes, their sum cannot equal any zero-prefix vector. -/
theorem diff_prefix_ne_zero_prefix {P k : Nat} (w1 w2 : Vec F (k + P)) (tail : Vec F k)
    (hne : extractPrefix w1 ≠ extractPrefix w2) :
    w1 +ᵥ w2 ≠ packZkCoeffs (Vec.zero P) tail := by
  intro heq
  apply hne
  funext j
  have hval := congrFun heq ⟨k + j.val, by omega⟩
  simp only [Vec.add, packZkCoeffs, Vec.zero] at hval
  have hnot : ¬ (k + j.val < k) := by omega
  simp only [hnot, ↓reduceDIte] at hval
  exact (CharTwoField.add_eq_zero_iff (w1 ⟨k + j.val, by omega⟩) (w2 ⟨k + j.val, by omega⟩)).mp hval

end Vec

end VeilLigerito
