//! Negative tests for Fiat-Shamir transcript binding (issue #3).
//!
//! Verifies that mutating shape, `log_inv_rate`, public context, claim parameters,
//! or grinding parameters changes derived challenges and causes verifier rejection.

use ligerito::{AdmissionPolicy, FiatShamir, Transcript};
use ligerito_binary_fields::BinaryElem128;
use ligerito_bitz::{mod_add, mod_mul, sample_prime_below, BitzPcs, PostCommitClaim};

fn build_fixture() -> (Vec<u64>, usize, usize, usize, Vec<u64>, Vec<u64>) {
    let rows_f = 4usize;
    let l2 = 32usize;
    let bits_per_elem = 16usize;
    let f: Vec<u64> = (0..(rows_f * l2))
        .map(|i| ((i as u64).wrapping_mul(37).wrapping_add(13)) & ((1u64 << bits_per_elem) - 1))
        .collect();
    let v1: Vec<u64> = (0..rows_f).map(|i| (i as u64) * 5 + 3).collect();
    let v2: Vec<u64> = (0..l2).map(|j| (j as u64) * 7 + 11).collect();
    (f, rows_f, l2, bits_per_elem, v1, v2)
}

fn eval_bilinear_mod(f: &[u64], rows_f: usize, l2: usize, v1: &[u64], v2: &[u64], q: u64) -> u64 {
    let mut acc = 0u64;
    for r in 0..rows_f {
        let mut row_sum = 0u64;
        for c in 0..l2 {
            row_sum = mod_add(row_sum, mod_mul(f[r * l2 + c] % q, v2[c] % q, q), q);
        }
        acc = mod_add(acc, mod_mul(v1[r] % q, row_sum, q), q);
    }
    acc
}

fn derive_claim(
    root: &[u8; 32],
    f: &[u64],
    rows_f: usize,
    l2: usize,
    v1: &[u64],
    v2: &[u64],
) -> PostCommitClaim {
    let q = sample_prime_below(root, 1u64 << 61);
    let mu = eval_bilinear_mod(f, rows_f, l2, v1, v2, q);
    PostCommitClaim {
        q,
        v1: v1.to_vec(),
        v2: v2.to_vec(),
        mu,
    }
}

fn is_accepted(res: Result<bool, ligerito_bitz::BitzError>) -> bool {
    matches!(res, Ok(true))
}

#[test]
fn transcript_challenges_diverge_on_single_bit_flip() {
    let sample_pair = |ctx: &[u8], shape: &[u8; 13]| -> (BinaryElem128, BinaryElem128) {
        let mut fs = FiatShamir::new_sha256(0);
        fs.absorb_bytes(b"ligerito-bitz-post-commit-v2", ctx);
        fs.absorb_bytes(b"bitz-shape", shape);
        (fs.get_challenge(), fs.get_challenge())
    };

    let base_ctx = b"rollup-batch-0001";
    let base_shape: [u8; 13] = [16, 6, 5, 11, 2, 4, 0, 0, 0, 0, 0, 0, 0];
    let base = sample_pair(base_ctx, &base_shape);

    // Flip 1 bit in public context
    let mut ctx_flip = *base_ctx;
    ctx_flip[0] ^= 1;
    assert_ne!(
        base,
        sample_pair(&ctx_flip, &base_shape),
        "context flip must change challenges"
    );

    // Flip 1 bit in log_inv_rate (byte 4 of bitz-shape)
    let mut rate_flip = base_shape;
    rate_flip[4] ^= 1;
    assert_ne!(
        base,
        sample_pair(base_ctx, &rate_flip),
        "log_inv_rate flip must change challenges"
    );

    // Flip 1 bit in rows_f (byte 5 of bitz-shape)
    let mut rows_flip = base_shape;
    rows_flip[5] ^= 1;
    assert_ne!(
        base,
        sample_pair(base_ctx, &rows_flip),
        "rows_f flip must change challenges"
    );

    // Flip 1 bit in bits_per_elem (byte 0 of bitz-shape)
    let mut bits_flip = base_shape;
    bits_flip[0] ^= 1;
    assert_ne!(
        base,
        sample_pair(base_ctx, &bits_flip),
        "bits_per_elem flip must change challenges"
    );
}

#[test]
fn mutated_shape_rate_context_claim_and_grind_are_rejected() {
    let (f, rows_f, l2, bits_per_elem, v1, v2) = build_fixture();
    let ctx = b"transcript-binding-negative-test";
    let policy = AdmissionPolicy::Release100;
    let grind_bits = 4u32;
    let log_inv_rate = 2usize;

    let (proof, _) = BitzPcs::prove_post_commit_hybrid_claims_with_rate(
        &f,
        rows_f,
        l2,
        bits_per_elem,
        ctx,
        policy,
        grind_bits,
        log_inv_rate,
        |_bits, _fs, root| {
            let cl = derive_claim(root, &f, rows_f, l2, &v1, &v2);
            Ok((vec![cl], vec![], ()))
        },
    )
    .expect("honest proof must succeed");

    // Sanity: honest proof verifies
    assert!(
        is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &proof,
            rows_f,
            l2,
            bits_per_elem,
            log_inv_rate,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "honest proof must verify"
    );

    // 1. Mutated public context
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &proof,
            rows_f,
            l2,
            bits_per_elem,
            log_inv_rate,
            b"transcript-binding-negative-tesU",
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "mutated public context must be rejected"
    );

    // 2. Mutated expected_log_inv_rate
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &proof,
            rows_f,
            l2,
            bits_per_elem,
            1,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "mismatched expected_log_inv_rate must be rejected"
    );

    // 3. Mutated proof.log_inv_rate (even when expected matches mutated value)
    let mut p_bad_rate = proof.clone();
    p_bad_rate.log_inv_rate = 1;
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &p_bad_rate,
            rows_f,
            l2,
            bits_per_elem,
            1,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "mutated proof.log_inv_rate must be rejected"
    );

    // 4. Mutated shape fields (bits_per_elem, log_poly)
    let mut p_bad_bits = proof.clone();
    p_bad_bits.bits_per_elem += 1;
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &p_bad_bits,
            rows_f,
            l2,
            bits_per_elem + 1,
            log_inv_rate,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "mutated bits_per_elem must be rejected"
    );

    let mut p_bad_log_poly = proof.clone();
    p_bad_log_poly.log_poly += 1;
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &p_bad_log_poly,
            rows_f,
            l2,
            bits_per_elem,
            log_inv_rate,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "mutated log_poly must be rejected"
    );

    // 5. Mutated claim value mu
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &proof,
            rows_f,
            l2,
            bits_per_elem,
            log_inv_rate,
            ctx,
            policy,
            |_fs, root| {
                let mut cl = derive_claim(root, &f, rows_f, l2, &v1, &v2);
                cl.mu = (cl.mu + 1) % cl.q;
                Some((vec![cl], vec![]))
            },
        )),
        "mutated claim mu must be rejected"
    );

    // 6. Mutated grind_bits and mutated grind_nonce
    let mut p_bad_grind = proof.clone();
    p_bad_grind.grind_bits = 0;
    p_bad_grind.pcs.grind_bits = 0;
    p_bad_grind.pcs.grind_nonces.clear();
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &p_bad_grind,
            rows_f,
            l2,
            bits_per_elem,
            log_inv_rate,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "stripped grind_bits must be rejected"
    );

    let mut p_bad_nonce = proof.clone();
    p_bad_nonce.pcs.grind_nonces[0] ^= 1;
    assert!(
        !is_accepted(BitzPcs::verify_post_commit_hybrid_claims_with_rate(
            &p_bad_nonce,
            rows_f,
            l2,
            bits_per_elem,
            log_inv_rate,
            ctx,
            policy,
            |_fs, root| Some((vec![derive_claim(root, &f, rows_f, l2, &v1, &v2)], vec![])),
        )),
        "mutated grind nonce must be rejected"
    );
}
