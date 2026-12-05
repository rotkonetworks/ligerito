/-!
# Theorem 4: Concrete 128-Bit Parameter Verification for All Four Rust Profiles

Machine-checks with exact arbitrary-precision natural-number arithmetic (`decide`) that EVERY
concrete parameter set shipped in `crates/veil-ligerito/src/protocol.rs` satisfies:
1. Power-of-two NTT dimensions (`K = P + k = 2^log_k`, `N = K * 2^log_inv_rate`).
2. VEIL `k`-ZK perfect-hiding budget (`max_uses * (num_queries + ood_samples) ≤ k`).
3. Strict UDR condition (`2 * δ < N - K + 1`) for the UDR profiles (`Udr128`, `FastUdr128`,
   `Multi4Udr128`).
4. Exact 128-bit query soundness `(1 - δ/N)^q · 2^{-query_pow} < 2^{-128}` and
   128-bit proximity-gap soundness `(N / 2^128) · 2^{-fold_pow} < 2^{-128}`.
-/

namespace VeilLigerito.Parameters

/-- Exact parameter mirror of `protocol::Params` in `crates/veil-ligerito/src/protocol.rs`. -/
structure RustProfile where
  prefix_len : Nat
  log_k : Nat
  log_inv_rate : Nat
  num_queries : Nat
  ood_samples : Nat
  fold_pow_bits : Nat
  query_pow_bits : Nat
  max_uses : Nat
  deriving Repr, DecidableEq

def RustProfile.K (p : RustProfile) : Nat := 2 ^ p.log_k
def RustProfile.padLen (p : RustProfile) : Nat := p.K - p.prefix_len
def RustProfile.N (p : RustProfile) : Nat := p.K * 2 ^ p.log_inv_rate
def RustProfile.dMin (p : RustProfile) : Nat := p.N - p.K + 1
/-- UDR radius `δ = 15 * N / 32` for rate `1/16` (`Δ = 1 - 1/16 + 1/N > 15/16`, so `δ < Δ/2`). -/
def RustProfile.deltaUdr (p : RustProfile) : Nat := 15 * p.N / 32

-- Exact constants copied verbatim from `crates/veil-ligerito/src/protocol.rs`!
def udr128 : RustProfile :=
  { prefix_len := 2, log_k := 7, log_inv_rate := 4, num_queries := 123,
    ood_samples := 0, fold_pow_bits := 12, query_pow_bits := 16, max_uses := 1 }

def fastUdr128 : RustProfile :=
  { prefix_len := 2, log_k := 8, log_inv_rate := 4, num_queries := 141,
    ood_samples := 0, fold_pow_bits := 13, query_pow_bits := 0, max_uses := 1 }

def slim128 : RustProfile :=
  { prefix_len := 2, log_k := 6, log_inv_rate := 4, num_queries := 60,
    ood_samples := 2, fold_pow_bits := 14, query_pow_bits := 17, max_uses := 1 }

def multi4Udr128 : RustProfile :=
  { prefix_len := 2, log_k := 9, log_inv_rate := 4, num_queries := 123,
    ood_samples := 0, fold_pow_bits := 14, query_pow_bits := 16, max_uses := 4 }

/-- Exact 128-bit UDR validity predicate:
    - VEIL `k`-ZK hiding budget `max_uses * (q + ood) ≤ k`
    - Strict UDR `2 * δ < dMin`
    - Query soundness: `((N - δ) / N)^q * 2^{-query_pow} < 2^{-128}`
    - Affine PG soundness (BCHKS25 Cor. 1.4): `(N / 2^128) * 2^{-fold_pow} < 2^{-128}` (i.e. `N < 2^fold_pow`) -/
abbrev ValidUdr128 (p : RustProfile) : Prop :=
  p.prefix_len + p.padLen = p.K ∧
  p.max_uses * (p.num_queries + p.ood_samples) ≤ p.padLen ∧
  2 * p.deltaUdr < p.dMin ∧
  (p.N - p.deltaUdr) ^ p.num_queries * 2 ^ 128 < p.N ^ p.num_queries * 2 ^ p.query_pow_bits ∧
  p.N < 2 ^ p.fold_pow_bits

theorem udr128_verified : ValidUdr128 udr128 := by
  decide

theorem fastUdr128_verified : ValidUdr128 fastUdr128 := by
  decide

theorem multi4Udr128_verified : ValidUdr128 multi4Udr128 := by
  decide

/-- Exact 128-bit Johnson-OOD validity for `Slim128` (`θ = 725/1000 = 1 - √(1/16) - 0.025`,
    Johnson list size `L ≤ 1/(2·0.025·0.25) = 80`):
    - VEIL `k`-ZK hiding budget `60 + 2 = 62 ≤ 62 = k`
    - Query soundness: `(275/1000)^60 * 2^{-17} < 2^{-128}`
    - 2-point OOD binding over `GF(2^128) \ D`: `L^2 * (K - 1)^2 * 2^128 < (2^128 - N)^2` -/
theorem slim128_verified :
    slim128.prefix_len + slim128.padLen = slim128.K ∧
    slim128.max_uses * (slim128.num_queries + slim128.ood_samples) ≤ slim128.padLen ∧
    275 ^ slim128.num_queries * 2 ^ 128 < 1000 ^ slim128.num_queries * 2 ^ slim128.query_pow_bits ∧
    80 ^ 2 * (slim128.K - 1) ^ 2 * 2 ^ 128 < (2 ^ 128 - slim128.N) ^ 2 := by
  decide

-- ===========================================================================
-- Core Ligerito UDR Query Soundness Verification (`ligerito/src/security.rs`)
-- Certifies `QUERIES_100_BITS = [_, 241, 148, 121, 110]` satisfies
-- `(1 - δ/2)^Q < 2^{-100}` where `δ = 1 - 2^{-log_inv_rate}`, AND minimality
-- (that `Q - 1` does NOT reach 100 bits)!
-- ===========================================================================

/-- Exact cross-multiplied 100-bit UDR Ligero row-test query bound for inverse rate `2^r`:
    `1 - (1 - 2^{-r})/2 = (2^r + 1) / (2^{r + 1})`, so `(2^r + 1)^Q * 2^100 ≤ (2^{r+1})^Q`. -/
abbrev ValidLigerito100Query (logInvRate Q : Nat) : Prop :=
  (2 ^ logInvRate + 1) ^ Q * 2 ^ 100 ≤ (2 ^ (logInvRate + 1)) ^ Q ∧
  (2 ^ logInvRate + 1) ^ (Q - 1) * 2 ^ 100 > (2 ^ (logInvRate + 1)) ^ (Q - 1)

theorem ligerito_queries_100_rate2_verified : ValidLigerito100Query 1 241 := by decide
theorem ligerito_queries_100_rate4_verified : ValidLigerito100Query 2 148 := by decide
theorem ligerito_queries_100_rate8_verified : ValidLigerito100Query 3 121 := by decide
theorem ligerito_queries_100_rate16_verified : ValidLigerito100Query 4 110 := by decide

end VeilLigerito.Parameters
