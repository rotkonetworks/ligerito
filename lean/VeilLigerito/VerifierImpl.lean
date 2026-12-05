import VeilLigerito.MerkleVerify
import VeilLigerito.ConcreteFieldNtt
import VeilLigerito.Soundness

/-!
# Concrete Verifier Implementation Refinement & End-to-End Soundness

Bridges the gap between the concrete verifier implementation (`crates/veil-ligerito/src/protocol.rs`,
`verify_with_scratch`) and the abstract protocol soundness theorem (`Soundness.veil_prefix_soundness`):

1. `verifyImpl`: Executable Lean mirror of `verify_with_scratch` combining:
   - Prefix-zero packing `delta_coeffs = packZkCoeffs 0 delta_tail`
   - Codeword encoding `c_delta = C.encode delta_coeffs`, `c_x = C.encode x_comb`
     (instantiated by `Concrete.rsEncodeLinearCode`)
   - Per-query algebraic reconstruction `c_rev = c_pk + c_delta j`, `c_mask = c_x j + ρ₁·c_pk + ρ₂·c_rev`
   - Domain-separated BLAKE3 leaf hashing (`hashPkLeaf`, `hashSigLeaf`)
   - Concrete deduplicated Merkle multi-proof verification (`Merkle.verifyMulti`) on BOTH `pk_root` and `sig_root`!
2. `verifyImpl_refines_protocol`: Proves that under collision resistance of `(hashParent, hashPkLeaf, hashSigLeaf)`
   in the Random Oracle Model, `verifyImpl = true` **IMPLIES** `Protocol.verifierAccepts pp (cheatingView ...)`!
3. `verifyImpl_implies_indexAccepts`: Connects `verifyImpl = true` directly to `Soundness.indexAccepts`
   and therefore to `Soundness.veil_prefix_soundness`!
-/

namespace VeilLigerito.VerifierImpl

open Vec Protocol Merkle

/-- Committed Merkle trees of depth `log_n` (`2^log_n = N` leaves) whose leaves are
    `hashPkLeaf (j, c_pk j)` and `hashSigLeaf (j, c_rev j, c_mask j)` for each `j : Fin N`. -/
structure CommittedMerkleTrees {F H : Type u} [CharTwoField F] (N log_n : Nat)
    (hashPkLeaf : Nat × F → H)
    (hashSigLeaf : Nat × F × F → H) where
  hN_pow : N = 2 ^ log_n
  oracles : CommittedOracles F N
  pkTree : MerkleTree H log_n
  sigTree : MerkleTree H log_n
  hPkLeaves : ∀ (j : Fin N),
    pkTree.leafAt j.val = hashPkLeaf (j.val, oracles.c_pk j)
  hSigLeaves : ∀ (j : Fin N),
    sigTree.leafAt j.val = hashSigLeaf (j.val, oracles.c_rev j, oracles.c_mask j)

/-- Concrete verifier input tuple (mirror of `Signature` fields verified by `verify_with_scratch`). -/
structure ConcreteSig (F H : Type u) (P k q : Nat) where
  delta_tail : Vec F k
  x_comb : Vec F (k + P)
  pk_leaves : Fin q → F
  pk_siblings : List H
  sig_siblings : List H

/-- **Concrete Executable Verifier (`verifyImpl`)** — exact mirror of `verify_with_scratch` in
    `crates/veil-ligerito/src/protocol.rs` lines 675-725:
    1. Packs `delta_coeffs = packZkCoeffs 0 sig.delta_tail` (forcing prefix slots to zero!).
    2. Encodes `c_delta = C.encode delta_coeffs` and `c_x = C.encode sig.x_comb`.
    3. For each queried position `t : Fin q` (`j = vR.queries t`), reconstructs
       `c_rev = c_pk + c_delta j` and `c_mask = c_x j + ρ₁·c_pk + ρ₂·c_rev`,
       and builds leaf-hash lists `pkLeafList` and `sigLeafList`.
    4. Runs concrete `Merkle.verifyMulti` on BOTH `pkRoot` and `sigRoot`! -/
def verifyImpl {F H : Type u} [CharTwoField F] [DecidableEq H]
    (log_n : Nat) (pp : ProtocolParams F)
    (hashParent : H → H → H)
    (hashPkLeaf : Nat × F → H)
    (hashSigLeaf : Nat × F × F → H)
    (pkRoot sigRoot : H)
    (vR : VerifierRand F pp.N pp.q)
    (sig : ConcreteSig F H pp.P pp.k pp.q) : Bool :=
  let c_delta := pp.C.encode (packZkCoeffs (Vec.zero pp.P) sig.delta_tail)
  let c_x := pp.C.encode sig.x_comb
  let pkLeafList : List (Nat × H) :=
    (List.finRange pp.q).map (fun t =>
      let j := vR.queries t
      (j.val, hashPkLeaf (j.val, sig.pk_leaves t)))
  let sigLeafList : List (Nat × H) :=
    (List.finRange pp.q).map (fun t =>
      let j := vR.queries t
      let c_pk := sig.pk_leaves t
      let c_rev := c_pk + c_delta j
      let c_mask := c_x j + vR.rho1 * c_pk + vR.rho2 * c_rev
      (j.val, hashSigLeaf (j.val, c_rev, c_mask)))
  verifyMulti hashParent pkRoot log_n pkLeafList sig.pk_siblings &&
  verifyMulti hashParent sigRoot log_n sigLeafList sig.sig_siblings

/-- **Theorem (Concrete Verifier Refinement in the ROM).**
    Under BLAKE3 collision resistance (`hashParent`, `hashPkLeaf`, `hashSigLeaf` injective),
    if `verifyImpl` returns `true` against committed Merkle trees `(pkTree, sigTree)`, then:
    1. Every opened `sig.pk_leaves t` equals the committed oracle `trees.oracles.c_pk (vR.queries t)`, AND
    2. The algebraic protocol predicate `Protocol.verifierAccepts pp (cheatingView ...)` HOLDS! -/
theorem verifyImpl_refines_protocol {F H : Type u} [CharTwoField F] [DecidableEq H]
    (log_n : Nat) (pp : ProtocolParams F)
    (hashParent : H → H → H)
    (hashPkLeaf : Nat × F → H)
    (hashSigLeaf : Nat × F × F → H)
    (hcrParent : CollisionResistant2 hashParent)
    (hcrPk : CollisionResistant1 hashPkLeaf)
    (hcrSig : CollisionResistant1 hashSigLeaf)
    (trees : CommittedMerkleTrees pp.N log_n hashPkLeaf hashSigLeaf)
    (vR : VerifierRand F pp.N pp.q)
    (sig : ConcreteSig F H pp.P pp.k pp.q)
    (hver : verifyImpl log_n pp hashParent hashPkLeaf hashSigLeaf
      (trees.pkTree.root hashParent) (trees.sigTree.root hashParent) vR sig = true) :
    (∀ t : Fin pp.q, sig.pk_leaves t = trees.oracles.c_pk (vR.queries t)) ∧
    verifierAccepts pp
      (cheatingView pp trees.oracles (fun _ _ => sig.delta_tail) (fun _ _ => sig.x_comb) vR) := by
  simp only [verifyImpl, Bool.and_eq_true] at hver
  obtain ⟨hpkOk, hsigOk⟩ := hver

  -- All indices in both leaf lists are `< 2^log_n`.
  have hpkLt : AllIdxLt (2 ^ log_n)
      ((List.finRange pp.q).map (fun t =>
        let j := vR.queries t
        (j.val, hashPkLeaf (j.val, sig.pk_leaves t)))) := by
    intro p hp
    rcases List.mem_map.mp hp with ⟨t, _, rfl⟩
    exact trees.hN_pow ▸ (vR.queries t).isLt
  have hsigLt : AllIdxLt (2 ^ log_n)
      ((List.finRange pp.q).map (fun t =>
        let j := vR.queries t
        let c_pk := sig.pk_leaves t
        let c_rev := c_pk + pp.C.encode (packZkCoeffs (Vec.zero pp.P) sig.delta_tail) j
        let c_mask := pp.C.encode sig.x_comb j + vR.rho1 * c_pk + vR.rho2 * c_rev
        (j.val, hashSigLeaf (j.val, c_rev, c_mask)))) := by
    intro p hp
    rcases List.mem_map.mp hp with ⟨t, _, rfl⟩
    exact trees.hN_pow ▸ (vR.queries t).isLt

  -- Apply `verifyMulti_sound` to BOTH trees!
  have hpkMatch := verifyMulti_sound hashParent hcrParent trees.pkTree _ sig.pk_siblings hpkLt hpkOk
  have hsigMatch := verifyMulti_sound hashParent hcrParent trees.sigTree _ sig.sig_siblings hsigLt hsigOk

  -- Extract per-query leaf equality for `pk_leaves`.
  have hpkEq : ∀ t : Fin pp.q, sig.pk_leaves t = trees.oracles.c_pk (vR.queries t) := by
    intro t
    have hmem : ( (vR.queries t).val, hashPkLeaf ((vR.queries t).val, sig.pk_leaves t) ) ∈
        (List.finRange pp.q).map (fun t =>
          let j := vR.queries t
          (j.val, hashPkLeaf (j.val, sig.pk_leaves t))) :=
      List.mem_map.mpr ⟨t, List.mem_finRange t, rfl⟩
    have hm := (hpkMatch _ hmem).2
    rw [trees.hPkLeaves (vR.queries t)] at hm
    have hinj := hcrPk _ _ hm
    exact (Prod.mk.inj hinj).2

  -- Extract per-query algebraic consistency from `sigTree` leaf equality!
  refine ⟨hpkEq, ?_⟩
  intro t
  simp only [cheatingView]
  have hmem : ( (vR.queries t).val,
      hashSigLeaf ((vR.queries t).val,
        sig.pk_leaves t + pp.C.encode (packZkCoeffs (Vec.zero pp.P) sig.delta_tail) (vR.queries t),
        pp.C.encode sig.x_comb (vR.queries t) + vR.rho1 * sig.pk_leaves t +
          vR.rho2 * (sig.pk_leaves t + pp.C.encode (packZkCoeffs (Vec.zero pp.P) sig.delta_tail) (vR.queries t))) ) ∈
      (List.finRange pp.q).map (fun t =>
        let j := vR.queries t
        let c_pk := sig.pk_leaves t
        let c_rev := c_pk + pp.C.encode (packZkCoeffs (Vec.zero pp.P) sig.delta_tail) j
        let c_mask := pp.C.encode sig.x_comb j + vR.rho1 * c_pk + vR.rho2 * c_rev
        (j.val, hashSigLeaf (j.val, c_rev, c_mask))) :=
    List.mem_map.mpr ⟨t, List.mem_finRange t, rfl⟩
  have hm := (hsigMatch _ hmem).2
  rw [trees.hSigLeaves (vR.queries t)] at hm
  have hinj := hcrSig _ _ hm
  have hpair := (Prod.mk.inj hinj).2
  have ⟨hrev, hmask⟩ := Prod.mk.inj hpair
  rw [hpkEq t] at hrev hmask
  exact ⟨hrev, hmask⟩

/-- **Corollary (End-to-End Concrete Verifier Soundness Bridge):**
    Every acceptance of the concrete Merkle + algebraic verifier `verifyImpl` on `vR` implies
    `Soundness.indexAccepts = true` for EVERY query `vR.queries t`, directly feeding into
    `Soundness.veil_prefix_soundness` (`Pr[verifyImpl accepts] ≤ εPG + (1 - δ/N)^q`)! -/
theorem verifyImpl_implies_indexAccepts {F H : Type u} [CharTwoField F] [DecidableEq H]
    (log_n : Nat) (pp : ProtocolParams F)
    (hashParent : H → H → H)
    (hashPkLeaf : Nat × F → H)
    (hashSigLeaf : Nat × F × F → H)
    (hcrParent : CollisionResistant2 hashParent)
    (hcrPk : CollisionResistant1 hashPkLeaf)
    (hcrSig : CollisionResistant1 hashSigLeaf)
    (trees : CommittedMerkleTrees pp.N log_n hashPkLeaf hashSigLeaf)
    (vR : VerifierRand F pp.N pp.q)
    (sig : ConcreteSig F H pp.P pp.k pp.q)
    (hver : verifyImpl log_n pp hashParent hashPkLeaf hashSigLeaf
      (trees.pkTree.root hashParent) (trees.sigTree.root hashParent) vR sig = true) :
    ∀ t : Fin pp.q,
      Soundness.indexAccepts pp trees.oracles (vR.rho1, vR.rho2) sig.delta_tail sig.x_comb
        (vR.queries t) = true := by
  intro t
  have hacc := (verifyImpl_refines_protocol log_n pp hashParent hashPkLeaf hashSigLeaf
    hcrParent hcrPk hcrSig trees vR sig hver).2 t
  simp only [Soundness.indexAccepts, decide_eq_true_eq]
  exact hacc

end VeilLigerito.VerifierImpl
