import VeilLigerito.Field
import VeilLigerito.ZkCode
import VeilLigerito.Protocol
import VeilLigerito.Completeness
import VeilLigerito.Soundness
import VeilLigerito.ZeroKnowledge
import VeilLigerito.Parameters
import VeilLigerito.MerkleVerify
import VeilLigerito.LigeritoMerkle
import VeilLigerito.WotsC
import VeilLigerito.ConcreteFieldNtt
import VeilLigerito.VerifierImpl
import VeilLigerito.CrossCheck

/-!
# VEIL-Ligerito Prefix-Reveal Signature Scheme — Top-Level Verified Summary

Importing this root module type-checks every theorem in the project and prints the exact
axioms used by each main theorem (`#print axioms`), certifying zero `sorry`s and zero
non-standard axioms.
-/

#print axioms VeilLigerito.Completeness.completeness
#print axioms VeilLigerito.Soundness.unique_bound_preimages
#print axioms VeilLigerito.Soundness.wrong_prefix_disagreement_bound
#print axioms VeilLigerito.Soundness.veil_prefix_soundness
#print axioms VeilLigerito.ZeroKnowledge.perfect_zk_single_use
#print axioms VeilLigerito.ZeroKnowledge.perfect_zk_multi_use
#print axioms VeilLigerito.Parameters.udr128_verified
#print axioms VeilLigerito.Parameters.fastUdr128_verified
#print axioms VeilLigerito.Parameters.multi4Udr128_verified
#print axioms VeilLigerito.Parameters.slim128_verified
#print axioms VeilLigerito.Parameters.ligerito_queries_100_rate2_verified
#print axioms VeilLigerito.Parameters.ligerito_queries_100_rate4_verified
#print axioms VeilLigerito.Parameters.ligerito_queries_100_rate8_verified
#print axioms VeilLigerito.Parameters.ligerito_queries_100_rate16_verified
#print axioms VeilLigerito.Merkle.verifyMulti_sound
#print axioms VeilLigerito.Merkle.verifyMulti_complete
#print axioms VeilLigerito.LigeritoMerkle.ligerito_verifyBatch_sound
#print axioms VeilLigerito.LigeritoMerkle.ligerito_verifyBatch_complete
#print axioms VeilLigerito.LigeritoMerkle.ligerito_verifyBatch_rejects_oob
#print axioms VeilLigerito.LigeritoMerkle.ligerito_trace_complete
#print axioms VeilLigerito.LigeritoMerkle.ligerito_trace_sound
#print axioms VeilLigerito.LigeritoMerkle.ligerito_merkle_batch_accepts_0_2_6_9
#print axioms VeilLigerito.LigeritoMerkle.ligerito_merkle_trace_all_16_leaves
#print axioms VeilLigerito.WotsC.wotsc_complete
#print axioms VeilLigerito.WotsC.wotsc_fixed_sum_no_dominance
#print axioms VeilLigerito.WotsC.wotsc_forge_yields_unrevealed_preimage
#print axioms VeilLigerito.WotsC.wotsc_compact_no_dominance
#print axioms VeilLigerito.WotsC.simplex_leafB_binds_secrets
#print axioms VeilLigerito.WotsC.account_rotate_strictly_monotone
#print axioms VeilLigerito.WotsC.cpfp_pair_advances_two
#print axioms VeilLigerito.WotsC.two_level_merkle_sound
#print axioms VeilLigerito.WotsC.wotsc_target_sum_2040_balanced
#print axioms VeilLigerito.WotsC.wotsc_compact_target_1912_balanced
#print axioms VeilLigerito.Concrete.nttLayer_add
#print axioms VeilLigerito.Concrete.nttLayer_smul
#print axioms VeilLigerito.Concrete.rsEncodeLinearCode
#print axioms VeilLigerito.VerifierImpl.verifyImpl_refines_protocol
#print axioms VeilLigerito.VerifierImpl.verifyImpl_implies_indexAccepts
#print axioms VeilLigerito.CrossCheck.rust_lean_gf128_mul_bit_identical
#print axioms VeilLigerito.CrossCheck.rust_lean_gf128_inv_certified
#print axioms VeilLigerito.CrossCheck.invRow1Head_certified
#print axioms VeilLigerito.CrossCheck.rust_lean_lch_ntt_bit_identical
#print axioms VeilLigerito.CrossCheck.merkle_verifyMulti_accepts_dedup
#print axioms VeilLigerito.CrossCheck.merkle_openMulti_dedup_exact
