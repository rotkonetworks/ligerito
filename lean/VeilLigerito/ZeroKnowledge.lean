import VeilLigerito.Protocol

/-!
# Theorem 3: Exact Perfect VEIL Zero-Knowledge (Single-Use and T-Use Reusable Keys)

Following Ron Rothblum et al.'s VEIL (`ePrint 2026/683`, Lemma 3.4 & `ZkDotProduct/Zkness.lean`),
we prove **perfect (information-theoretic) zero-knowledge** by constructing:
1. A witness-independent simulator `simView` that does NOT depend on the secret prefix `s ∈ F^P`.
2. An explicit bijection `realToSim ↔ simToReal` between the honest prover's randomness
   `(p_pk, p_rev, r_mask)` and the simulator's randomness `(y_sim, resid_sim, delta_sim, x_sim)`
   such that `realView pp s pR vR = simView pp vR (realToSim ... pR)`.

Because `realToSim` is an exact bijection on the uniform randomness space, the real transcript
distribution is **identically equal** to the witness-independent simulator distribution!

We prove BOTH:
- **Theorem 3A (`perfect_zk_single_use`)**: Single signature with `q ≤ k` (`Udr128`, `FastUdr128`,
  `Slim128`).
- **Theorem 3B (`perfect_zk_multi_use`)**: `T` sequential signatures under the **SAME public key**
  `p_pk ∈ F^k` with combined query count `T * q ≤ k` (`Multi4Udr128`, where `4 * 123 = 492 ≤ 510`).
-/

namespace VeilLigerito.ZeroKnowledge

open Vec Protocol

/-- Simulator randomness for a single signature (witness-independent!).
    Notice `SimRand` has exact cardinality `|F|^q * |F|^{k-q} * |F|^k * |F|^{k+P} = |F|^{3k+P}`,
    identical to `ProverRand` (`|F|^k * |F|^k * |F|^{k+P}`). -/
structure SimRand (F : Type u) (P k q : Nat) where
  y_pk : Vec F q
  resid : Vec F (k - q)
  delta_sim : Vec F k
  x_sim : Vec F (k + P)

/-- **Witness-Independent VEIL Simulator (`simView`).**
    Takes ONLY verifier randomness `vR` and fresh simulator randomness `simR` — NEVER sees `s`!
    Constructs `opened_rev` and `opened_mask` by the exact algebraic verifier equations. -/
def simView {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (vR : VerifierRand F pp.N pp.q)
    (simR : SimRand F pp.P pp.k pp.q) : VerifierView F pp.P pp.k pp.N pp.q :=
  let c_delta := pp.C.encode (packZkCoeffs (Vec.zero pp.P) simR.delta_sim)
  let c_x := pp.C.encode simR.x_sim
  { rho1 := vR.rho1
    rho2 := vR.rho2
    queries := vR.queries
    delta_tail := simR.delta_sim
    x_comb := simR.x_sim
    opened_pk := simR.y_pk
    opened_rev := fun t => simR.y_pk t + c_delta (vR.queries t)
    opened_mask := fun t =>
      let j := vR.queries t
      let c_rev := simR.y_pk t + c_delta j
      c_x j + vR.rho1 * simR.y_pk t + vR.rho2 * c_rev }

/-- Forward map of the exact VEIL ZK bijection: `ProverRand → SimRand`. -/
def realToSim {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (vR : VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, vR.queries a = vR.queries b → a = b)
    (pR : ProverRand F pp.P pp.k) : SimRand F pp.P pp.k pp.q :=
  let evalRes := pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj pR.p_pk
  let shift : Vec F pp.q := fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)
  let w_pk := packZkCoeffs s pR.p_pk
  let w_rev := packZkCoeffs s pR.p_rev
  { y_pk := shift +ᵥ evalRes.1
    resid := evalRes.2
    delta_sim := pR.p_pk +ᵥ pR.p_rev
    x_sim := (vR.rho1 •ᵥ w_pk) +ᵥ (vR.rho2 •ᵥ w_rev) +ᵥ pR.r_mask }

/-- Inverse map of the exact VEIL ZK bijection: `SimRand → ProverRand`. -/
def simToReal {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (vR : VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, vR.queries a = vR.queries b → a = b)
    (simR : SimRand F pp.P pp.k pp.q) : ProverRand F pp.P pp.k :=
  let shift : Vec F pp.q := fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)
  let p_pk := pp.hZkCode.fromEvalAndResid pp.hqk vR.queries hinj (shift +ᵥ simR.y_pk, simR.resid)
  let p_rev := p_pk +ᵥ simR.delta_sim
  let w_pk := packZkCoeffs s p_pk
  let w_rev := packZkCoeffs s p_rev
  let r_mask := ((vR.rho1 •ᵥ w_pk) +ᵥ (vR.rho2 •ᵥ w_rev)) +ᵥ simR.x_sim
  { p_pk := p_pk, p_rev := p_rev, r_mask := r_mask }

theorem simToReal_realToSim {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (vR : VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, vR.queries a = vR.queries b → a = b)
    (pR : ProverRand F pp.P pp.k) :
    simToReal pp s vR hinj (realToSim pp s vR hinj pR) = pR := by
  cases pR with
  | mk p_pk p_rev r_mask =>
    simp only [simToReal, realToSim, Vec.add_cancel_left]
    have hp : pp.hZkCode.fromEvalAndResid pp.hqk vR.queries hinj
        ((pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj p_pk).1,
         (pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj p_pk).2) = p_pk :=
      pp.hZkCode.left_inv pp.hqk vR.queries hinj p_pk
    simp only [hp, Vec.add_cancel_left]

theorem realToSim_simToReal {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (vR : VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, vR.queries a = vR.queries b → a = b)
    (simR : SimRand F pp.P pp.k pp.q) :
    realToSim pp s vR hinj (simToReal pp s vR hinj simR) = simR := by
  cases simR with
  | mk y_pk resid delta_sim x_sim =>
    simp only [realToSim, simToReal]
    have hinv := pp.hZkCode.right_inv pp.hqk vR.queries hinj
      ((fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)) +ᵥ y_pk, resid)
    simp only [hinv, Vec.add_cancel_left]

/-- **Theorem 3A (Exact Single-Use Perfect Zero-Knowledge via VEIL Bijection).**
    For EVERY secret prefix `s`, EVERY injective query tuple `vR.queries`, and EVERY honest
    prover randomness `pR`, the real verifier view is identically equal to the witness-independent
    VEIL simulator evaluated at the bijective image `realToSim pp s vR hinj pR`. -/
theorem perfect_zk_single_use {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (vR : VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, vR.queries a = vR.queries b → a = b)
    (pR : ProverRand F pp.P pp.k) :
    realView pp s pR vR = simView pp vR (realToSim pp s vR hinj pR) := by
  simp only [realView, simView, realToSim]
  -- Show opened_pk matches:
  have hpk : (fun t => pp.C.encode (packZkCoeffs s pR.p_pk) (vR.queries t)) =
      (fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)) +ᵥ
        (pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj pR.p_pk).1 := by
    funext t
    exact pp.hZkCode.shifted_eval pp.hqk vR.queries hinj s pR.p_pk t
  -- Show opened_rev matches:
  have hrev : (fun t => pp.C.encode (packZkCoeffs s pR.p_rev) (vR.queries t)) =
      (fun t =>
        ((fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)) +ᵥ
          (pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj pR.p_pk).1) t +
        pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev)) (vR.queries t)) := by
    funext t
    rw [← congrFun hpk t, ← packZkCoeffs_same_prefix_add s pR.p_pk pR.p_rev, pp.C.map_add]
    simp only [Vec.add]
    exact (CharTwoField.add_cancel_left _ _).symm
  -- Show opened_mask matches:
  have hmask : (fun t => pp.C.encode pR.r_mask (vR.queries t)) =
      (fun t =>
        pp.C.encode ((vR.rho1 •ᵥ packZkCoeffs s pR.p_pk) +ᵥ
                     (vR.rho2 •ᵥ packZkCoeffs s pR.p_rev) +ᵥ pR.r_mask) (vR.queries t) +
        vR.rho1 * (((fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)) +ᵥ
          (pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj pR.p_pk).1) t) +
        vR.rho2 * ((((fun t => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (vR.queries t)) +ᵥ
          (pp.hZkCode.toEvalAndResid pp.hqk vR.queries hinj pR.p_pk).1) t) +
          pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev)) (vR.queries t))) := by
    funext t
    rw [← congrFun hrev t, ← congrFun hpk t]
    rw [pp.C.map_add, pp.C.map_add, pp.C.map_smul, pp.C.map_smul]
    simp only [Vec.add, Vec.smul]
    let a := vR.rho1 * pp.C.encode (packZkCoeffs s pR.p_pk) (vR.queries t)
    let b := vR.rho2 * pp.C.encode (packZkCoeffs s pR.p_rev) (vR.queries t)
    let m := pp.C.encode pR.r_mask (vR.queries t)
    show m = ((a + b) + m) + a + b
    symm
    calc ((a + b) + m) + a + b
        = (m + (a + b)) + a + b := by rw [CharTwoField.add_comm (a + b) m]
      _ = m + ((a + b) + a) + b := by rw [CharTwoField.add_assoc m (a + b) a]
      _ = m + (a + (a + b)) + b := by rw [CharTwoField.add_comm (a + b) a]
      _ = m + b + b := by rw [CharTwoField.add_cancel_left a b]
      _ = m := CharTwoField.add_cancel_right m b
  congr 1

-- ===========================================================================
-- Theorem 3B: T-Use Multi-Signature Perfect Zero-Knowledge (T * q ≤ k)
-- Applies directly to `Multi4Udr128` (4 * 123 = 492 ≤ 510 = k).
-- ===========================================================================

/-- Prover randomness for `T` signatures sharing ONE public key `p_pk ∈ F^k`,
    each using fresh `(p_rev_i, r_mask_i)`. -/
structure MultiProverRand (F : Type u) (P k T : Nat) where
  p_pk : Vec F k
  p_rev : Fin T → Vec F k
  r_mask : Fin T → Vec F (k + P)

/-- Simulator randomness for `T` joint signatures (witness-independent!). -/
structure MultiSimRand (F : Type u) (P k q T : Nat) where
  y_pk : Vec F (T * q)
  resid : Vec F (k - T * q)
  delta_sim : Fin T → Vec F k
  x_sim : Fin T → Vec F (k + P)

/-- Flatten `T` query tuples of length `q` into one length-`(T * q)` query tuple. -/
def flattenQueries {N q T : Nat} (hq : 0 < q) (qs : Fin T → Fin q → Fin N) :
    Fin (T * q) → Fin N :=
  fun idx =>
    let sigIdx : Fin T := ⟨idx.val / q,
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm T q))⟩
    let qIdx : Fin q := ⟨idx.val % q, Nat.mod_lt idx.val hq⟩
    qs sigIdx qIdx

def flatIndex {q T : Nat} (i : Fin T) (t : Fin q) : Fin (T * q) :=
  ⟨i.val * q + t.val, by
    have h1 : (i.val + 1) * q ≤ T * q := Nat.mul_le_mul_right q i.isLt
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega⟩

theorem flattenQueries_flatIndex {N q T : Nat} (hq : 0 < q) (qs : Fin T → Fin q → Fin N)
    (i : Fin T) (t : Fin q) :
    flattenQueries hq qs (flatIndex i t) = qs i t := by
  simp only [flattenQueries, flatIndex]
  have hdiv : (i.val * q + t.val) / q = i.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hq, Nat.div_eq_of_lt t.isLt, Nat.zero_add]
  have hmod : (i.val * q + t.val) % q = t.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt t.isLt]
  congr 1 <;> ext <;> assumption

/-- Joint witness-independent simulator for `T` signatures under the same public key. -/
def multiSimView {F : Type u} [CharTwoField F] (pp : ProtocolParams F) (T : Nat)
    (vRs : Fin T → VerifierRand F pp.N pp.q)
    (simR : MultiSimRand F pp.P pp.k pp.q T) :
    Fin T → VerifierView F pp.P pp.k pp.N pp.q :=
  fun i =>
    let vR := vRs i
    let y_i : Vec F pp.q := fun t => simR.y_pk (flatIndex i t)
    let c_delta := pp.C.encode (packZkCoeffs (Vec.zero pp.P) (simR.delta_sim i))
    let c_x := pp.C.encode (simR.x_sim i)
    { rho1 := vR.rho1
      rho2 := vR.rho2
      queries := vR.queries
      delta_tail := simR.delta_sim i
      x_comb := simR.x_sim i
      opened_pk := y_i
      opened_rev := fun t => y_i t + c_delta (vR.queries t)
      opened_mask := fun t =>
        let j := vR.queries t
        let c_rev := y_i t + c_delta j
        c_x j + vR.rho1 * y_i t + vR.rho2 * c_rev }

/-- Forward map of the `T`-signature VEIL ZK bijection (`T * q ≤ k`). -/
def multiRealToSim {F : Type u} [CharTwoField F] (pp : ProtocolParams F) (T : Nat)
    (hq : 0 < pp.q) (hTq : T * pp.q ≤ pp.k)
    (s : Vec F pp.P)
    (vRs : Fin T → VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, flattenQueries hq (fun i => (vRs i).queries) a =
                   flattenQueries hq (fun i => (vRs i).queries) b → a = b)
    (pR : MultiProverRand F pp.P pp.k T) : MultiSimRand F pp.P pp.k pp.q T :=
  let allQ := flattenQueries hq (fun i => (vRs i).queries)
  let evalRes := pp.hZkCode.toEvalAndResid hTq allQ hinj pR.p_pk
  let shift : Vec F (T * pp.q) :=
    fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ idx)
  let w_pk := packZkCoeffs s pR.p_pk
  { y_pk := shift +ᵥ evalRes.1
    resid := evalRes.2
    delta_sim := fun i => pR.p_pk +ᵥ pR.p_rev i
    x_sim := fun i =>
      let w_rev := packZkCoeffs s (pR.p_rev i)
      ((vRs i).rho1 •ᵥ w_pk) +ᵥ ((vRs i).rho2 •ᵥ w_rev) +ᵥ pR.r_mask i }

/-- Inverse map of the `T`-signature VEIL ZK bijection (`T * q ≤ k`). -/
def multiSimToReal {F : Type u} [CharTwoField F] (pp : ProtocolParams F) (T : Nat)
    (hq : 0 < pp.q) (hTq : T * pp.q ≤ pp.k)
    (s : Vec F pp.P)
    (vRs : Fin T → VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, flattenQueries hq (fun i => (vRs i).queries) a =
                   flattenQueries hq (fun i => (vRs i).queries) b → a = b)
    (simR : MultiSimRand F pp.P pp.k pp.q T) : MultiProverRand F pp.P pp.k T :=
  let allQ := flattenQueries hq (fun i => (vRs i).queries)
  let shift : Vec F (T * pp.q) :=
    fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ idx)
  let p_pk := pp.hZkCode.fromEvalAndResid hTq allQ hinj (shift +ᵥ simR.y_pk, simR.resid)
  let w_pk := packZkCoeffs s p_pk
  { p_pk := p_pk
    p_rev := fun i => p_pk +ᵥ simR.delta_sim i
    r_mask := fun i =>
      let w_rev := packZkCoeffs s (p_pk +ᵥ simR.delta_sim i)
      (((vRs i).rho1 •ᵥ w_pk) +ᵥ ((vRs i).rho2 •ᵥ w_rev)) +ᵥ simR.x_sim i }

theorem multiSimToReal_multiRealToSim {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (T : Nat) (hq : 0 < pp.q) (hTq : T * pp.q ≤ pp.k)
    (s : Vec F pp.P) (vRs : Fin T → VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, flattenQueries hq (fun i => (vRs i).queries) a =
                   flattenQueries hq (fun i => (vRs i).queries) b → a = b)
    (pR : MultiProverRand F pp.P pp.k T) :
    multiSimToReal pp T hq hTq s vRs hinj (multiRealToSim pp T hq hTq s vRs hinj pR) = pR := by
  cases pR with
  | mk p_pk p_rev r_mask =>
    simp only [multiSimToReal, multiRealToSim, Vec.add_cancel_left]
    have hp : pp.hZkCode.fromEvalAndResid hTq
        (flattenQueries hq (fun i => (vRs i).queries)) hinj
        ((pp.hZkCode.toEvalAndResid hTq
            (flattenQueries hq (fun i => (vRs i).queries)) hinj p_pk).1,
         (pp.hZkCode.toEvalAndResid hTq
            (flattenQueries hq (fun i => (vRs i).queries)) hinj p_pk).2) = p_pk :=
      pp.hZkCode.left_inv hTq _ hinj p_pk
    simp only [hp, Vec.add_cancel_left]

theorem multiRealToSim_multiSimToReal {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (T : Nat) (hq : 0 < pp.q) (hTq : T * pp.q ≤ pp.k)
    (s : Vec F pp.P) (vRs : Fin T → VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, flattenQueries hq (fun i => (vRs i).queries) a =
                   flattenQueries hq (fun i => (vRs i).queries) b → a = b)
    (simR : MultiSimRand F pp.P pp.k pp.q T) :
    multiRealToSim pp T hq hTq s vRs hinj (multiSimToReal pp T hq hTq s vRs hinj simR) = simR := by
  cases simR with
  | mk y_pk resid delta_sim x_sim =>
    simp only [multiRealToSim, multiSimToReal]
    have hinv := pp.hZkCode.right_inv hTq (flattenQueries hq (fun i => (vRs i).queries)) hinj
      ((fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k))
          (flattenQueries hq (fun i => (vRs i).queries) idx)) +ᵥ y_pk, resid)
    simp only [hinv, Vec.add_cancel_left]

/-- **Theorem 3B (Exact T-Use Joint Perfect Zero-Knowledge).**
    Across up to `T` signatures under the SAME public key `p_pk` (with `T * q ≤ k`),
    the joint tuple of all `T` verifier views is identically equal to the witness-independent
    simulator evaluated at the bijective image `multiRealToSim`. -/
theorem perfect_zk_multi_use {F : Type u} [CharTwoField F] (pp : ProtocolParams F)
    (T : Nat) (hq : 0 < pp.q) (hTq : T * pp.q ≤ pp.k)
    (s : Vec F pp.P) (vRs : Fin T → VerifierRand F pp.N pp.q)
    (hinj : ∀ a b, flattenQueries hq (fun i => (vRs i).queries) a =
                   flattenQueries hq (fun i => (vRs i).queries) b → a = b)
    (pR : MultiProverRand F pp.P pp.k T) :
    (fun i : Fin T => realView pp s ⟨pR.p_pk, pR.p_rev i, pR.r_mask i⟩ (vRs i)) =
      multiSimView pp T vRs (multiRealToSim pp T hq hTq s vRs hinj pR) := by
  funext i
  simp only [realView, multiSimView, multiRealToSim]
  let allQ := flattenQueries hq (fun k => (vRs k).queries)
  have hpk : (fun t => pp.C.encode (packZkCoeffs s pR.p_pk) ((vRs i).queries t)) =
      (fun t => ((fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ idx)) +ᵥ
        (pp.hZkCode.toEvalAndResid hTq allQ hinj pR.p_pk).1) (flatIndex i t)) := by
    funext t
    have hsh := pp.hZkCode.shifted_eval hTq allQ hinj s pR.p_pk (flatIndex i t)
    have hfl := flattenQueries_flatIndex hq (fun k => (vRs k).queries) i t
    change pp.C.encode (packZkCoeffs s pR.p_pk) ((vRs i).queries t) =
      pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ (flatIndex i t)) +
      (pp.hZkCode.toEvalAndResid hTq allQ hinj pR.p_pk).1 (flatIndex i t)
    rw [← hsh]
    exact congrArg (pp.C.encode (packZkCoeffs s pR.p_pk)) hfl.symm
  have hrev : (fun t => pp.C.encode (packZkCoeffs s (pR.p_rev i)) ((vRs i).queries t)) =
      (fun t =>
        (((fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ idx)) +ᵥ
          (pp.hZkCode.toEvalAndResid hTq allQ hinj pR.p_pk).1) (flatIndex i t)) +
        pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev i)) ((vRs i).queries t)) := by
    funext t
    rw [← congrFun hpk t, ← packZkCoeffs_same_prefix_add s pR.p_pk (pR.p_rev i), pp.C.map_add]
    simp only [Vec.add]
    exact (CharTwoField.add_cancel_left _ _).symm
  have hmask : (fun t => pp.C.encode (pR.r_mask i) ((vRs i).queries t)) =
      (fun t =>
        pp.C.encode (((vRs i).rho1 •ᵥ packZkCoeffs s pR.p_pk) +ᵥ
                     ((vRs i).rho2 •ᵥ packZkCoeffs s (pR.p_rev i)) +ᵥ pR.r_mask i) ((vRs i).queries t) +
        (vRs i).rho1 * (((fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ idx)) +ᵥ
          (pp.hZkCode.toEvalAndResid hTq allQ hinj pR.p_pk).1) (flatIndex i t)) +
        (vRs i).rho2 * ((((fun idx => pp.C.encode (packZkCoeffs s (Vec.zero pp.k)) (allQ idx)) +ᵥ
          (pp.hZkCode.toEvalAndResid hTq allQ hinj pR.p_pk).1) (flatIndex i t)) +
          pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev i)) ((vRs i).queries t))) := by
    funext t
    rw [← congrFun hrev t, ← congrFun hpk t]
    rw [pp.C.map_add, pp.C.map_add, pp.C.map_smul, pp.C.map_smul]
    simp only [Vec.add, Vec.smul]
    let a := (vRs i).rho1 * pp.C.encode (packZkCoeffs s pR.p_pk) ((vRs i).queries t)
    let b := (vRs i).rho2 * pp.C.encode (packZkCoeffs s (pR.p_rev i)) ((vRs i).queries t)
    let m := pp.C.encode (pR.r_mask i) ((vRs i).queries t)
    show m = ((a + b) + m) + a + b
    symm
    calc ((a + b) + m) + a + b
        = (m + (a + b)) + a + b := by rw [CharTwoField.add_comm (a + b) m]
      _ = m + ((a + b) + a) + b := by rw [CharTwoField.add_assoc m (a + b) a]
      _ = m + (a + (a + b)) + b := by rw [CharTwoField.add_comm (a + b) a]
      _ = m + b + b := by rw [CharTwoField.add_cancel_left a b]
      _ = m := CharTwoField.add_cancel_right m b
  congr 1

end VeilLigerito.ZeroKnowledge
