import VeilLigerito.Protocol

/-!
# Theorem 1: Perfect Completeness

Proves that for every secret prefix `s ∈ F^P`, every prover randomness `(p_pk, p_rev, r_mask)`,
and every verifier challenge `(ρ₁, ρ₂, queries)`, the honest protocol execution
(`KeyPair::from_secret_prefix` + `KeyPair::sign_with_scratch`) is ALWAYS accepted by
`verify_with_scratch`.
-/

namespace VeilLigerito.Completeness

open Vec Protocol

/-- **Theorem 1 (Completeness).**
    The honest prover passes both the prefix-difference reconstruction check and the
    VEIL random linear combination reconstruction check at every query index with probability 1. -/
theorem completeness {F : Type u} [CharTwoField F]
    (pp : ProtocolParams F)
    (s : Vec F pp.P)
    (pR : ProverRand F pp.P pp.k)
    (vR : VerifierRand F pp.N pp.q) :
    verifierAccepts pp (realView pp s pR vR) := by
  intro t
  simp only [realView]
  let w_pk := packZkCoeffs s pR.p_pk
  let w_rev := packZkCoeffs s pR.p_rev
  let j := vR.queries t

  -- Part 1: Prefix-zero difference reconstruction:
  -- c_pk(j) + C(0^P ‖ (p_pk + p_rev))(j) = c_rev(j)
  have hrev : pp.C.encode w_pk j +
      pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev)) j =
      pp.C.encode w_rev j := by
    change pp.C.encode (packZkCoeffs s pR.p_pk) j +
      pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev)) j =
      pp.C.encode (packZkCoeffs s pR.p_rev) j
    rw [← packZkCoeffs_same_prefix_add s pR.p_pk pR.p_rev]
    rw [pp.C.map_add]
    simp only [Vec.add]
    exact CharTwoField.add_cancel_left (pp.C.encode w_pk j) (pp.C.encode w_rev j)

  -- Part 2: VEIL RLC reconstruction:
  -- C(ρ₁·w_pk + ρ₂·w_rev + r_mask)(j) + ρ₁·c_pk(j) + ρ₂·c_rev_rec(j) = c_mask(j)
  have hmask :
      pp.C.encode ((vR.rho1 •ᵥ w_pk) +ᵥ (vR.rho2 •ᵥ w_rev) +ᵥ pR.r_mask) j +
        vR.rho1 * pp.C.encode w_pk j +
        vR.rho2 * (pp.C.encode w_pk j +
          pp.C.encode (packZkCoeffs (Vec.zero pp.P) (pR.p_pk +ᵥ pR.p_rev)) j) =
      pp.C.encode pR.r_mask j := by
    rw [hrev]
    rw [pp.C.map_add, pp.C.map_add, pp.C.map_smul, pp.C.map_smul]
    simp only [Vec.add, Vec.smul]
    let a := vR.rho1 * pp.C.encode w_pk j
    let b := vR.rho2 * pp.C.encode w_rev j
    let m := pp.C.encode pR.r_mask j
    show ((a + b) + m) + a + b = m
    calc ((a + b) + m) + a + b
        = (m + (a + b)) + a + b := by rw [CharTwoField.add_comm (a + b) m]
      _ = m + ((a + b) + a) + b := by rw [CharTwoField.add_assoc m (a + b) a]
      _ = m + (a + (a + b)) + b := by rw [CharTwoField.add_comm (a + b) a]
      _ = m + b + b := by rw [CharTwoField.add_cancel_left a b]
      _ = m := CharTwoField.add_cancel_right m b

  exact ⟨hrev, hmask⟩

end VeilLigerito.Completeness
