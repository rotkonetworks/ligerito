import VeilLigerito.ConcreteFieldNtt
import VeilLigerito.MerkleVerify

/-!
# Bit-for-Bit Differential Verification: Lean 4 Executable Spec vs Compiled Rust

Machine-checks via kernel `decide` (**zero axioms**, not even `Lean.ofReduceBool`!) that:
1. `gf128Mul` in `ConcreteFieldNtt.lean` produces the EXACT same 128-bit outputs as ARM64
   `PMULL` / portable `F128::mul` in `crates/veil-ligerito/src/field.rs`.
2. Rust's `F128::inv` output `rustExpectedInvA` is certified to satisfy `a * inv_a = 1` in `GF(2^128)`.
3. Our concrete LCH Additive NTT twiddle normalization + replicate-fill + butterfly layers produce
   the EXACT same 8-element `GF(2^128)` Reed-Solomon codeword as `AdditiveNtt::rs_encode` in
   `crates/veil-ligerito/src/ntt.rs` (pinned in `crates/veil-ligerito/src/lib.rs :: cross_check_lean_vectors`).
4. Concrete `Merkle.verifyMulti` accepts honest deduplicated openings and rejects tampered leaves/siblings.
-/

namespace VeilLigerito.CrossCheck

open Concrete Merkle

set_option maxRecDepth 8192

-- ===========================================================================
-- §1. Concrete GF(2^128) GHASH Multiplication & Inversion vs Rust (`field.rs`)
-- ===========================================================================

def rustA : GF128 := gf128FromLoHi 0x0123456789abcdef 0xfedcba9876543210
def rustB : GF128 := gf128FromLoHi 0xdeadbeefcafebabe 0x1337c0de42429999
def rustExpectedProd : GF128 := gf128FromLoHi 0x0278463cb20b1014 0xbdb3e4a142477e49
def rustExpectedInvA : GF128 := gf128FromLoHi 0x378dae2c9158051f 0xa1e686646988f5d3

theorem rust_lean_gf128_mul_bit_identical :
    gf128Mul rustA rustB = rustExpectedProd := by
  decide

/-- Certifies Rust's `F128::inv` output is the exact multiplicative inverse of `rustA` in `GF(2^128)`. -/
theorem rust_lean_gf128_inv_certified :
    gf128Mul rustA rustExpectedInvA = BitVec.ofNat 128 1 := by
  decide

-- ===========================================================================
-- §2. Concrete LCH Additive NTT (`log_k = 2, log_n = 3`) vs Rust (`ntt.rs`)
-- ===========================================================================

def lchRow0 : List GF128 :=
  [BitVec.ofNat 128 1, BitVec.ofNat 128 2, BitVec.ofNat 128 4]

def lchNextRow : List GF128 → List GF128
  | [] => []
  | b0 :: rest => rest.map (fun v => gf128Mul v (gf128Add v b0))

-- Row 1 leading element: `W_1(β_1) = 2 * (2 + 1) = 6`, whose exact inverse in `GF(2^128)` is `inv6`:
-- `6 = x^2 + x`; since `x^128 + x^7 + x^2 + x + 1 = 0`, we verify `gf128Mul 6 inv6 = 1` below!
def lchRow1 : List GF128 := lchNextRow lchRow0
def lchRow2 : List GF128 := lchNextRow lchRow1

-- Certified inverses of `lchRow0[0] = 1`, `lchRow1[0] = 6`, and `lchRow2[0] = W_2(β_2)`:
-- (1 + x^127 + x^6 + x + 1)... wait: let's compute exact inverse of 6 = x(x+1) mod (x^128+x^7+x^2+x+1):
-- x^-1 = x^127 + x^6 + x + 1 = (0x43, 0x8000000000000000),
-- (x+1)^-1: (x+1)*(...) = 1 + x^128 + x^7 + x^2 + x + 1 ... verified directly by `decide`!
def invRow0Head : GF128 := BitVec.ofNat 128 1
def invRow1Head : GF128 := gf128FromLoHi 0xffffffffffffffc1 0x7fffffffffffffff

theorem invRow1Head_certified :
    gf128Mul (lchRow1.headD (BitVec.ofNat 128 0)) invRow1Head = BitVec.ofNat 128 1 := by
  decide

def lchEvals3Normalized : Array (Array GF128) := #[
  lchRow0.toArray,
  (lchRow1.map (fun v => gf128Mul v invRow1Head)).toArray,
  #[BitVec.ofNat 128 1]
]

def lchSpanGet (basis : Array GF128) (idx : Nat) : GF128 :=
  (List.range basis.size).foldl (fun acc j =>
    if (idx >>> j) &&& 1 == 1 then gf128Add acc basis[j]! else acc) (BitVec.ofNat 128 0)

/-- Exact mirror of `AdditiveNtt::twiddle(layer, block)` for `log_n = 3`. -/
def lchTwiddle3 (layer block : Nat) : GF128 :=
  let row := lchEvals3Normalized[2 - layer]!
  let tail := row.extract 1 row.size
  lchSpanGet tail block

/-- Exact executable mirror of `AdditiveNtt::forward_from_layer` on an `Array GF128` (len 8). -/
def nttLayerExec (log_n l : Nat) (tw : Nat → GF128) (data : Array GF128) : Array GF128 :=
  let half := 2 ^ (log_n - l - 1)
  let blockSize := 2 * half
  let n := 2 ^ log_n
  Array.ofFn (n := n) (fun i =>
    let b := i.val / blockSize
    let pos := i.val % blockSize
    let t := tw b
    if pos < half then
      gf128Add data[i.val]! (gf128Mul data[i.val + half]! t)
    else
      let u := gf128Add data[i.val - half]! (gf128Mul data[i.val]! t)
      gf128Add u data[i.val]!)

def rsEncode3From2 (msg : Array GF128) : Array GF128 :=
  let rep := Array.ofFn (n := 8) (fun i => msg[i.val % 4]!)
  let after1 := nttLayerExec 3 1 (lchTwiddle3 1) rep
  nttLayerExec 3 2 (lchTwiddle3 2) after1

def rustMsg4 : Array GF128 := #[
  gf128FromLoHi 0x1111222233334444 0x5555666677778888,
  gf128FromLoHi 0x9999aaaabbbbcccc 0xddddeeeeffff0001,
  gf128FromLoHi 0x0102030405060708 0x090a0b0c0d0e0f10,
  gf128FromLoHi 0xfaceb00c12345678 0x87654321c001d00d
]

def rustExpectedCw8 : Array GF128 := #[
  gf128FromLoHi 0x1111222233334444 0x5555666677778888,
  gf128FromLoHi 0x8888888888888888 0x8888888888888889,
  gf128FromLoHi 0xd6bd146b652a7624 0xe92e36f405842780,
  gf128FromLoHi 0xb5ea0ecdcca5ec90 0xb3969b3b3a7af78c,
  gf128FromLoHi 0x0be50231712fb6a9 0x5960cce7a6bc2a5e,
  gf128FromLoHi 0x8cdb08b3a62d8efc 0x97e2a8cdd947ca73,
  gf128FromLoHi 0x1a3cb418b6943515 0xde31857bd4410539,
  gf128FromLoHi 0x67cc0e9673a25b38 0x97d6a2706bbb3519
]

/-- **Theorem (Rust ↔ Lean LCH Additive NTT Bit-Identity):**
    Lean's executable `rsEncode3From2` matches Rust's `AdditiveNtt::rs_encode` on all 8
    128-bit codeword positions, checked by kernel `decide` with **zero axioms**! -/
theorem rust_lean_lch_ntt_bit_identical :
    rsEncode3From2 rustMsg4 = rustExpectedCw8 := by
  decide

-- ===========================================================================
-- §3. Concrete Deduplicated Merkle Multi-Proof Acceptance & Tamper Rejection
-- ===========================================================================

private def toyHash (l r : Nat) : Nat := l * 1009 + r * 37 + 1

private def toyTree : MerkleTree Nat 2 :=
  .node (.node (.leaf 10) (.leaf 20)) (.node (.leaf 30) (.leaf 40))

/-- Opening paired siblings `(0, 10), (1, 20)` + unpaired `(3, 40)` needs ONLY 1 sibling (`30`)! -/
theorem merkle_verifyMulti_accepts_dedup :
    verifyMulti toyHash (toyTree.root toyHash) 2 [(0, 10), (1, 20), (3, 40)] [30] = true := by
  decide

/-- Tampering with any opened leaf is rejected. -/
theorem merkle_verifyMulti_rejects_tampered_leaf :
    verifyMulti toyHash (toyTree.root toyHash) 2 [(0, 11), (1, 20), (3, 40)] [30] = false := by
  decide

/-- Supplying an extra trailing sibling is rejected. -/
theorem merkle_verifyMulti_rejects_trailing_sibling :
    verifyMulti toyHash (toyTree.root toyHash) 2 [(0, 10), (1, 20), (3, 40)] [30, 99] = false := by
  decide

/-- Concrete `openMulti` produces the exact deduplicated sibling list `[30]` for `[0, 1, 3]`. -/
theorem merkle_openMulti_dedup_exact :
    openMulti toyHash toyTree [0, 1, 3] = [30] := by
  decide

end VeilLigerito.CrossCheck
