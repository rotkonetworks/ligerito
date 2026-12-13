/-!
# Concrete 128-Bit UDR Parameter Verification for v2 Circuit Profiles

Machine-checked exact integer-arithmetic verification (`decide`) of both v2 circuit-based
profiles in `crates/veil-ligerito/src/protocol.rs`:
- `SecureUdr128` (`N = 8192, k_pad = 144, q = 139, fold_pow = 14b, query_pow = 16b`)
- `CompactUdr128` (`N = 8192, k_pad = 136, q = 134, fold_pow = 14b, query_pow = 20b`)

Verifies zero conjectures:
1. BLAKE3 R1CS dimensions (`N_ACTIVE_VARS = 15105 ≤ 16384`, `N_CONSTRAINTS = 14592 ≤ 16384`,
   `M_WIT * P_WIT = 16 * 1024 = 16384`).
2. VEIL unconditional `k`-ZK condition (`q ≤ k_pad`) for all 3 codes (`C_wit`, `C_dot`, `C_had`).
3. Strict UDR condition (`2 * δ_num < N - K + 1`) for `C_wit`, `C_dot`, AND product code `C★`.
4. Exact 128-bit query soundness `(N - δ_num)^q * 2^128 < N^q * 2^query_pow_bits` in exact `Nat`.
5. Exact fold PoW boost `N < 2^fold_pow_bits` so `N / 2^(128 + fold_pow_bits) < 2^(-128)`.
-/

namespace VeilLigerito.ParametersV2

/-- Circuit geometry constants matching `crates/veil-ligerito/src/blake3_r1cs.rs` and `protocol.rs`. -/
def LOG_VARS : Nat := 14
def N_VARS : Nat := 2 ^ LOG_VARS -- 16384
def N_ACTIVE_VARS : Nat := 1 + 256 + 512 + 56 * 256 -- 15105
def N_CONSTRAINTS : Nat := 56 * 256 + 256 -- 14592
def M_WIT : Nat := 16
def P_WIT : Nat := 1024
def P_DOT : Nat := 100
def P_HAD : Nat := 4

structure CircuitProfileParams where
  N : Nat
  kPad : Nat
  q : Nat
  foldPowBits : Nat
  queryPowBits : Nat

def SecureUdr128 : CircuitProfileParams :=
  { N := 8192, kPad := 144, q := 139, foldPowBits := 14, queryPowBits := 16 }

def CompactUdr128 : CircuitProfileParams :=
  { N := 8192, kPad := 136, q := 134, foldPowBits := 14, queryPowBits := 20 }

/-- Machine-checkable predicate for a 128-bit PROVEN UDR v2 circuit profile (zero conjectures). -/
abbrev ValidCircuitUdr128 (p : CircuitProfileParams) : Prop :=
  -- 1. BLAKE3 R1CS fits in 16 x 1024 witness matrix
  N_ACTIVE_VARS ≤ N_VARS ∧
  N_CONSTRAINTS ≤ N_VARS ∧
  M_WIT * P_WIT = N_VARS ∧
  -- 2. VEIL k-ZK padding covers all q queries
  p.q ≤ p.kPad ∧
  -- 3. Code dimensions fit in N and C★ fits in the 512-point inverse NTT
  let kWit := P_WIT + p.kPad
  let kDot := P_DOT + p.kPad
  let kHad := P_HAD + p.kPad
  let kStar := 2 * kHad - 1
  kWit < p.N ∧
  kDot < p.N ∧
  kStar ≤ 512 ∧
  kStar < kWit ∧
  -- 4. Unique-decoding-radius integer numerator δ_num = (N - kWit) / 2 satisfies 2*δ_num < Δ_num
  let deltaNum := (p.N - kWit) / 2
  2 * deltaNum < p.N - kWit + 1 ∧
  2 * deltaNum < p.N - kDot + 1 ∧
  2 * deltaNum < p.N - kStar + 1 ∧
  -- 5. Exact 128-bit proven UDR query soundness: ((N - deltaNum) / N)^q * 2^(-queryPow) < 2^(-128)
  (p.N - deltaNum) ^ p.q * 2 ^ 128 < p.N ^ p.q * 2 ^ p.queryPowBits ∧
  -- 6. Fold PoW boosts N / |F| = N / 2^128 strictly below 2^(-128)
  p.N < 2 ^ p.foldPowBits

/-- `SecureUdr128` (`q = 139`, `k_pad = 144`, `14b + 16b` PoW) achieves >128-bit proven UDR. -/
theorem secureUdr128_v2_verified : ValidCircuitUdr128 SecureUdr128 := by
  decide

/-- `CompactUdr128` (`q = 134`, `k_pad = 136`, `14b + 20b` PoW) achieves >128-bit proven UDR. -/
theorem compactUdr128_v2_verified : ValidCircuitUdr128 CompactUdr128 := by
  decide

end VeilLigerito.ParametersV2
