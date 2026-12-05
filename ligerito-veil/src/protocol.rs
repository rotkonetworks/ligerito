//! VEIL-ZK Bare-Metal Ligerito Prefix-Reveal Signature Protocol
//! built on `ligerito-binary-fields::BinaryElem128` + AVX-512/AVX2/NEON SIMD.
//!
//! 100% wire-compatible and bit-for-bit identical to `angeris/silly-ligerito-veil-signature`,
//! and formally verified by the Lean 4 suite under `lean/VeilLigerito/`.

use alloc::vec;
use alloc::vec::Vec;

use ligerito_binary_fields::BinaryFieldElement;

use crate::blake3::{
    BLAKE3_IV, Blake3Xof, FLAG_CHUNK_END, FLAG_CHUNK_START, Hash, compress8_cv, compress16_cv,
    hash_pk_leaf, hash_sig_leaf,
};
use crate::merkle::{build_pk_tree, build_sig_tree, open_multi, verify_multi};
use crate::ntt::{AdditiveNtt, F128, f128_from_le_bytes, f128_to_le_bytes, pack_zk_coeffs};
use crate::transcript::FsChallenger;

/// Protocol domain-separation label (absorbed at start of every Fiat-Shamir transcript).
pub const DOMAIN_LABEL: &[u8] = b"veil-ligerito-prefix-reveal-v1";

/// Fixed secret prefix length: 2 × 128 bits = 256 bits (32 bytes) for post-quantum 128-bit security.
pub const PREFIX_LEN: usize = 2;

/// Parameter profiles for the VEIL-ZK Ligerito prefix-reveal signature scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Profile {
    /// Default 128-bit unconditional UDR profile (~31.2 KiB proof, 1-use PK).
    Udr128 = 0,
    /// Zero-query-PoW 128-bit UDR profile (~45.6 KiB proof, 1-use PK).
    FastUdr128 = 1,
    /// Compact 128-bit Johnson-OOD profile (~15.7 KiB proof, 2 OOD samples, 1-use PK).
    Slim128 = 2,
    /// 4-use reusable public key profile at 128-bit UDR (`4 * 123 = 492 <= k = 510`).
    Multi4Udr128 = 3,
}

/// Concrete numerical parameters derived from a [`Profile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub profile: Profile,
    pub prefix_len: usize,
    pub log_k: usize,
    pub log_inv_rate: usize,
    pub num_queries: usize,
    pub ood_samples: usize,
    pub fold_pow_bits: u32,
    pub query_pow_bits: u32,
    pub max_uses: usize,
}

impl Params {
    #[inline(always)]
    pub const fn k_total(&self) -> usize {
        1usize << self.log_k
    }

    #[inline(always)]
    pub const fn pad_len(&self) -> usize {
        self.k_total() - self.prefix_len
    }

    #[inline(always)]
    pub const fn log_n(&self) -> usize {
        self.log_k + self.log_inv_rate
    }

    #[inline(always)]
    pub const fn code_len(&self) -> usize {
        1usize << self.log_n()
    }
}

impl Profile {
    pub const ALL: [Profile; 4] = [
        Profile::Udr128,
        Profile::FastUdr128,
        Profile::Slim128,
        Profile::Multi4Udr128,
    ];

    #[inline]
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(Profile::Udr128),
            1 => Some(Profile::FastUdr128),
            2 => Some(Profile::Slim128),
            3 => Some(Profile::Multi4Udr128),
            _ => None,
        }
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Profile::Udr128 => "Udr128",
            Profile::FastUdr128 => "FastUdr128",
            Profile::Slim128 => "Slim128",
            Profile::Multi4Udr128 => "Multi4Udr128",
        }
    }

    #[inline]
    pub const fn params(self) -> Params {
        match self {
            Profile::Udr128 => Params {
                profile: self,
                prefix_len: PREFIX_LEN,
                log_k: 7,
                log_inv_rate: 4,
                num_queries: 123,
                ood_samples: 0,
                fold_pow_bits: 12,
                query_pow_bits: 16,
                max_uses: 1,
            },
            Profile::FastUdr128 => Params {
                profile: self,
                prefix_len: PREFIX_LEN,
                log_k: 8,
                log_inv_rate: 4,
                num_queries: 141,
                ood_samples: 0,
                fold_pow_bits: 13,
                query_pow_bits: 0,
                max_uses: 1,
            },
            Profile::Slim128 => Params {
                profile: self,
                prefix_len: PREFIX_LEN,
                log_k: 6,
                log_inv_rate: 4,
                num_queries: 60,
                ood_samples: 2,
                fold_pow_bits: 14,
                query_pow_bits: 17,
                max_uses: 1,
            },
            Profile::Multi4Udr128 => Params {
                profile: self,
                prefix_len: PREFIX_LEN,
                log_k: 9,
                log_inv_rate: 4,
                num_queries: 123,
                ood_samples: 0,
                fold_pow_bits: 14,
                query_pow_bits: 16,
                max_uses: 4,
            },
        }
    }

    pub fn build_ntt(self) -> AdditiveNtt {
        AdditiveNtt::standard(self.params().log_n())
    }
}

/// 33-byte public key (`profile || MerkleRoot_BLAKE3(C(s || p_pk))`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublicKey {
    pub profile: Profile,
    pub root: Hash,
}

impl PublicKey {
    pub fn to_bytes(&self) -> [u8; 33] {
        let mut out = [0u8; 33];
        out[0] = self.profile as u8;
        out[1..33].copy_from_slice(&self.root);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 33 {
            return None;
        }
        let profile = Profile::from_id(bytes[0])?;
        let mut root = [0u8; 32];
        root.copy_from_slice(&bytes[1..33]);
        Some(Self { profile, root })
    }
}

/// Full signer keypair holding the secret prefix, key padding, and cached Merkle commitment.
#[derive(Clone, Debug)]
pub struct KeyPair {
    pub profile: Profile,
    pub pk: PublicKey,
    pub secret_prefix: [F128; PREFIX_LEN],
    w_pk: Vec<F128>,
    c_pk: Vec<F128>,
    pk_tree: Vec<Hash>,
}

/// Reusable prover workspace so repeated signing performs zero internal heap allocations.
#[derive(Clone, Debug)]
pub struct ProverScratch {
    w_rev: Vec<F128>,
    r_mask: Vec<F128>,
    c_rev: Vec<F128>,
    c_mask: Vec<F128>,
    sig_tree: Vec<Hash>,
    queries: Vec<usize>,
    cur_idx: Vec<usize>,
    next_idx: Vec<usize>,
}

impl ProverScratch {
    pub fn new(profile: Profile) -> Self {
        let p = profile.params();
        let k_tot = p.k_total();
        let n = p.code_len();
        Self {
            w_rev: vec![F128::zero(); k_tot],
            r_mask: vec![F128::zero(); k_tot],
            c_rev: vec![F128::zero(); n],
            c_mask: vec![F128::zero(); n],
            sig_tree: vec![[0u8; 32]; 2 * n - 1],
            queries: vec![0usize; p.num_queries],
            cur_idx: Vec::with_capacity(p.num_queries),
            next_idx: Vec::with_capacity(p.num_queries),
        }
    }
}

/// Reusable verifier workspace so repeated verification performs zero internal heap allocations.
#[derive(Clone, Debug)]
pub struct VerifierScratch {
    delta_coeffs: Vec<F128>,
    c_delta: Vec<F128>,
    c_x: Vec<F128>,
    queries: Vec<usize>,
    pk_leaf_hashes: Vec<Hash>,
    sig_leaf_hashes: Vec<Hash>,
    cur_idx: Vec<usize>,
    cur_hash: Vec<Hash>,
    next_idx: Vec<usize>,
    next_hash: Vec<Hash>,
}

impl VerifierScratch {
    pub fn new(profile: Profile) -> Self {
        let p = profile.params();
        let k_tot = p.k_total();
        let n = p.code_len();
        Self {
            delta_coeffs: vec![F128::zero(); k_tot],
            c_delta: vec![F128::zero(); n],
            c_x: vec![F128::zero(); n],
            queries: vec![0usize; p.num_queries],
            pk_leaf_hashes: Vec::with_capacity(p.num_queries),
            sig_leaf_hashes: Vec::with_capacity(p.num_queries),
            cur_idx: Vec::with_capacity(p.num_queries),
            cur_hash: Vec::with_capacity(p.num_queries),
            next_idx: Vec::with_capacity(p.num_queries),
            next_hash: Vec::with_capacity(p.num_queries),
        }
    }
}

/// A VEIL-ZK Ligerito prefix-reveal signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub profile: Profile,
    pub sig_root: Hash,
    pub ood_evals: Vec<F128>,
    pub fold_pow_nonce: u64,
    pub delta_tail: Vec<F128>,
    pub x_comb: Vec<F128>,
    pub query_pow_nonce: u64,
    pub pk_leaves: Vec<F128>,
    pub pk_siblings: Vec<Hash>,
    pub sig_siblings: Vec<Hash>,
}

/// Breakdown of signature byte size by component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeBreakdown {
    pub header_bytes: usize,
    pub ood_bytes: usize,
    pub delta_tail_bytes: usize,
    pub x_comb_bytes: usize,
    pub pk_leaves_bytes: usize,
    pub pk_merkle_bytes: usize,
    pub sig_merkle_bytes: usize,
    pub total_bytes: usize,
}

impl Signature {
    pub fn size_breakdown(&self) -> SizeBreakdown {
        let header_bytes = 1 + 32 + 8 + 8 + 2 + 2 + 2;
        let ood_bytes = self.ood_evals.len() * 16;
        let delta_tail_bytes = self.delta_tail.len() * 16;
        let x_comb_bytes = self.x_comb.len() * 16;
        let pk_leaves_bytes = self.pk_leaves.len() * 16;
        let pk_merkle_bytes = self.pk_siblings.len() * 32;
        let sig_merkle_bytes = self.sig_siblings.len() * 32;
        let total_bytes = header_bytes
            + ood_bytes
            + delta_tail_bytes
            + x_comb_bytes
            + pk_leaves_bytes
            + pk_merkle_bytes
            + sig_merkle_bytes;
        SizeBreakdown {
            header_bytes,
            ood_bytes,
            delta_tail_bytes,
            x_comb_bytes,
            pk_leaves_bytes,
            pk_merkle_bytes,
            sig_merkle_bytes,
            total_bytes,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let total = self.size_breakdown().total_bytes;
        let mut out = Vec::with_capacity(total);
        out.push(self.profile as u8);
        out.extend_from_slice(&self.sig_root);
        out.extend_from_slice(&self.fold_pow_nonce.to_le_bytes());
        out.extend_from_slice(&self.query_pow_nonce.to_le_bytes());
        out.extend_from_slice(&(self.pk_leaves.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.pk_siblings.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.sig_siblings.len() as u16).to_le_bytes());

        for &e in &self.ood_evals {
            out.extend_from_slice(&f128_to_le_bytes(e));
        }
        for &e in &self.delta_tail {
            out.extend_from_slice(&f128_to_le_bytes(e));
        }
        for &e in &self.x_comb {
            out.extend_from_slice(&f128_to_le_bytes(e));
        }
        for &e in &self.pk_leaves {
            out.extend_from_slice(&f128_to_le_bytes(e));
        }
        for h in &self.pk_siblings {
            out.extend_from_slice(h);
        }
        for h in &self.sig_siblings {
            out.extend_from_slice(h);
        }
        debug_assert_eq!(out.len(), total);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 55 {
            return None;
        }
        let profile = Profile::from_id(bytes[0])?;
        let p = profile.params();

        let mut sig_root = [0u8; 32];
        sig_root.copy_from_slice(&bytes[1..33]);
        let fold_pow_nonce = u64::from_le_bytes(bytes[33..41].try_into().ok()?);
        let query_pow_nonce = u64::from_le_bytes(bytes[41..49].try_into().ok()?);
        let num_leaves = u16::from_le_bytes(bytes[49..51].try_into().ok()?) as usize;
        let num_pk_sibs = u16::from_le_bytes(bytes[51..53].try_into().ok()?) as usize;
        let num_sig_sibs = u16::from_le_bytes(bytes[53..55].try_into().ok()?) as usize;

        if num_leaves == 0 || num_leaves > p.num_queries {
            return None;
        }
        let max_sibs = p.num_queries * p.log_n();
        if num_pk_sibs > max_sibs || num_sig_sibs > max_sibs {
            return None;
        }

        let num_ood = p.ood_samples * 3;
        let expected_len = 55
            + (num_ood + p.pad_len() + p.k_total() + num_leaves) * 16
            + (num_pk_sibs + num_sig_sibs) * 32;
        if bytes.len() != expected_len {
            return None;
        }

        let mut cursor = 55usize;
        let read_f128_vec = |cursor: &mut usize, count: usize| -> Vec<F128> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                let mut b = [0u8; 16];
                b.copy_from_slice(&bytes[*cursor..*cursor + 16]);
                *cursor += 16;
                v.push(f128_from_le_bytes(b));
            }
            v
        };
        let read_hash_vec = |cursor: &mut usize, count: usize| -> Vec<Hash> {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                let mut h = [0u8; 32];
                h.copy_from_slice(&bytes[*cursor..*cursor + 32]);
                *cursor += 32;
                v.push(h);
            }
            v
        };

        let ood_evals = read_f128_vec(&mut cursor, num_ood);
        let delta_tail = read_f128_vec(&mut cursor, p.pad_len());
        let x_comb = read_f128_vec(&mut cursor, p.k_total());
        let pk_leaves = read_f128_vec(&mut cursor, num_leaves);
        let pk_siblings = read_hash_vec(&mut cursor, num_pk_sibs);
        let sig_siblings = read_hash_vec(&mut cursor, num_sig_sibs);
        debug_assert_eq!(cursor, bytes.len());

        Some(Self {
            profile,
            sig_root,
            ood_evals,
            fold_pow_nonce,
            delta_tail,
            x_comb,
            query_pow_nonce,
            pk_leaves,
            pk_siblings,
            sig_siblings,
        })
    }
}

impl KeyPair {
    pub fn generate(profile: Profile, ntt: &AdditiveNtt, seed: Hash) -> Self {
        let mut xof = Blake3Xof::from_seed(&seed, 0x4B45_5947_454E_0001);
        let mut secret_bytes = [0u8; 32];
        let mut pad_seed = [0u8; 32];
        xof.fill_bytes(&mut secret_bytes);
        xof.fill_bytes(&mut pad_seed);
        Self::from_secret_prefix(profile, ntt, secret_bytes, pad_seed)
    }

    pub fn from_secret_prefix(
        profile: Profile,
        ntt: &AdditiveNtt,
        secret_prefix_bytes: [u8; 32],
        pad_seed: Hash,
    ) -> Self {
        let p = profile.params();
        debug_assert_eq!(ntt.log_domain_size(), p.log_n());

        let s0 = f128_from_le_bytes(secret_prefix_bytes[0..16].try_into().unwrap());
        let s1 = f128_from_le_bytes(secret_prefix_bytes[16..32].try_into().unwrap());
        let secret_prefix = [s0, s1];

        let mut xof = Blake3Xof::from_seed(&pad_seed, 0x504B_5041_445F_0001);
        let mut pad = vec![F128::zero(); p.pad_len()];
        for slot in pad.iter_mut() {
            *slot = xof.next_f128();
        }

        let mut w_pk = vec![F128::zero(); p.k_total()];
        pack_zk_coeffs(&secret_prefix, &pad, &mut w_pk);

        let mut c_pk = vec![F128::zero(); p.code_len()];
        ntt.rs_encode(&w_pk, &mut c_pk);

        let mut pk_tree = vec![[0u8; 32]; 2 * p.code_len() - 1];
        let root = build_pk_tree(&c_pk, &mut pk_tree);

        Self {
            profile,
            pk: PublicKey { profile, root },
            secret_prefix,
            w_pk,
            c_pk,
            pk_tree,
        }
    }

    pub fn secret_prefix_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..16].copy_from_slice(&f128_to_le_bytes(self.secret_prefix[0]));
        out[16..32].copy_from_slice(&f128_to_le_bytes(self.secret_prefix[1]));
        out
    }

    pub fn sign_with_scratch(
        &self,
        ntt: &AdditiveNtt,
        msg: &[u8],
        sign_seed: Hash,
        scratch: &mut ProverScratch,
    ) -> Signature {
        let p = self.profile.params();
        let k_tot = p.k_total();
        let pad_len = p.pad_len();
        let n = p.code_len();
        debug_assert_eq!(ntt.log_domain_size(), p.log_n());

        let mut xof = Blake3Xof::from_seed(&sign_seed, 0x5349_474E_524E_4401);
        for i in 0..pad_len {
            scratch.w_rev[i] = xof.next_f128();
        }
        scratch.w_rev[pad_len..k_tot].copy_from_slice(&self.secret_prefix);

        for i in 0..k_tot {
            scratch.r_mask[i] = xof.next_f128();
        }

        ntt.rs_encode(&scratch.w_rev, &mut scratch.c_rev);
        ntt.rs_encode(&scratch.r_mask, &mut scratch.c_mask);
        let sig_root = build_sig_tree(&scratch.c_rev, &scratch.c_mask, &mut scratch.sig_tree);

        let mut ch = FsChallenger::new(DOMAIN_LABEL);
        ch.observe_u8(self.profile as u8);
        ch.observe_bytes(&self.pk.root);
        ch.observe_bytes(&sig_root);
        ch.observe_u64(msg.len() as u64);
        ch.observe_bytes(msg);

        let mut ood_evals = Vec::with_capacity(p.ood_samples * 3);
        if p.ood_samples > 0 {
            let mut ood_pts = [F128::zero(); 4];
            ch.sample_ood_points(p.log_n(), &mut ood_pts[..p.ood_samples]);
            for &alpha in &ood_pts[..p.ood_samples] {
                ood_evals.push(ntt.eval_lch_poly(&self.w_pk, alpha));
                ood_evals.push(ntt.eval_lch_poly(&scratch.w_rev, alpha));
                ood_evals.push(ntt.eval_lch_poly(&scratch.r_mask, alpha));
            }
            ch.observe_f128_slice(&ood_evals);
        }

        let fold_pow_nonce = ch.grind_pow(p.fold_pow_bits);
        let mut rho = [F128::zero(); 2];
        ch.sample_f128_into(&mut rho);
        let (rho1, rho2) = (rho[0], rho[1]);

        let mut delta_tail = Vec::with_capacity(pad_len);
        for i in 0..pad_len {
            delta_tail.push(self.w_pk[i].add(&scratch.w_rev[i]));
        }
        let mut x_comb = Vec::with_capacity(k_tot);
        for i in 0..k_tot {
            let t1 = rho1.mul(&self.w_pk[i]);
            let t2 = rho2.mul(&scratch.w_rev[i]);
            x_comb.push(t1.add(&t2).add(&scratch.r_mask[i]));
        }

        ch.observe_f128_slice(&delta_tail);
        ch.observe_f128_slice(&x_comb);

        let query_pow_nonce = ch.grind_pow(p.query_pow_bits);
        scratch.queries.resize(p.num_queries, 0);
        ch.sample_queries(p.log_n(), &mut scratch.queries);
        scratch.queries.sort_unstable();
        scratch.queries.dedup();

        let mut pk_leaves = Vec::with_capacity(scratch.queries.len());
        for &idx in &scratch.queries {
            pk_leaves.push(self.c_pk[idx]);
        }

        let mut pk_siblings = Vec::with_capacity(scratch.queries.len() * 6);
        let mut sig_siblings = Vec::with_capacity(scratch.queries.len() * 6);
        open_multi(
            &self.pk_tree,
            n,
            &scratch.queries,
            &mut pk_siblings,
            &mut scratch.cur_idx,
            &mut scratch.next_idx,
        );
        open_multi(
            &scratch.sig_tree,
            n,
            &scratch.queries,
            &mut sig_siblings,
            &mut scratch.cur_idx,
            &mut scratch.next_idx,
        );

        Signature {
            profile: self.profile,
            sig_root,
            ood_evals,
            fold_pow_nonce,
            delta_tail,
            x_comb,
            query_pow_nonce,
            pk_leaves,
            pk_siblings,
            sig_siblings,
        }
    }

    pub fn sign(&self, ntt: &AdditiveNtt, msg: &[u8], sign_seed: Hash) -> Signature {
        let mut scratch = ProverScratch::new(self.profile);
        self.sign_with_scratch(ntt, msg, sign_seed, &mut scratch)
    }
}

/// Verify a VEIL-ZK Ligerito prefix-reveal signature using a reusable [`VerifierScratch`]
/// (zero heap allocations on the hot path, SIMD-batched leaf & Merkle verification).
pub fn verify_with_scratch(
    pk: &PublicKey,
    ntt: &AdditiveNtt,
    msg: &[u8],
    sig: &Signature,
    scratch: &mut VerifierScratch,
) -> bool {
    if sig.profile != pk.profile {
        return false;
    }
    if sig.sig_root == pk.root {
        return false;
    }

    let p = pk.profile.params();
    let k_tot = p.k_total();
    let pad_len = p.pad_len();
    let n = p.code_len();
    debug_assert_eq!(ntt.log_domain_size(), p.log_n());

    if sig.delta_tail.len() != pad_len
        || sig.x_comb.len() != k_tot
        || sig.ood_evals.len() != p.ood_samples * 3
    {
        return false;
    }

    let mut ch = FsChallenger::new(DOMAIN_LABEL);
    ch.observe_u8(pk.profile as u8);
    ch.observe_bytes(&pk.root);
    ch.observe_bytes(&sig.sig_root);
    ch.observe_u64(msg.len() as u64);
    ch.observe_bytes(msg);

    let mut ood_pts = [F128::zero(); 4];
    if p.ood_samples > 0 {
        ch.sample_ood_points(p.log_n(), &mut ood_pts[..p.ood_samples]);
        ch.observe_f128_slice(&sig.ood_evals);
    }

    if !ch.verify_pow(sig.fold_pow_nonce, p.fold_pow_bits) {
        return false;
    }
    let mut rho = [F128::zero(); 2];
    ch.sample_f128_into(&mut rho);
    let (rho1, rho2) = (rho[0], rho[1]);

    ch.observe_f128_slice(&sig.delta_tail);
    ch.observe_f128_slice(&sig.x_comb);

    if !ch.verify_pow(sig.query_pow_nonce, p.query_pow_bits) {
        return false;
    }
    scratch.queries.resize(p.num_queries, 0);
    ch.sample_queries(p.log_n(), &mut scratch.queries);
    scratch.queries.sort_unstable();
    scratch.queries.dedup();

    let num_q = scratch.queries.len();
    if sig.pk_leaves.len() != num_q {
        return false;
    }

    scratch.delta_coeffs[..pad_len].copy_from_slice(&sig.delta_tail);
    for slot in &mut scratch.delta_coeffs[pad_len..k_tot] {
        *slot = F128::zero();
    }

    if p.ood_samples > 0 {
        for (t, &alpha) in ood_pts[..p.ood_samples].iter().enumerate() {
            let e_pk = sig.ood_evals[3 * t];
            let e_rev = sig.ood_evals[3 * t + 1];
            let e_mask = sig.ood_evals[3 * t + 2];

            let p_delta = ntt.eval_lch_poly(&scratch.delta_coeffs, alpha);
            if e_pk.add(&e_rev) != p_delta {
                return false;
            }
            let p_x = ntt.eval_lch_poly(&sig.x_comb, alpha);
            if rho1.mul(&e_pk).add(&rho2.mul(&e_rev)).add(&e_mask) != p_x {
                return false;
            }
        }
    }

    ntt.rs_encode(&scratch.delta_coeffs, &mut scratch.c_delta);
    ntt.rs_encode(&sig.x_comb, &mut scratch.c_x);

    // Reconstruct `(c_rev[j], c_mask[j])` and hash leaves in 16-way / 8-way SIMD batches!
    scratch.pk_leaf_hashes.clear();
    scratch.sig_leaf_hashes.clear();
    let mut pk_blocks16 = [[0u32; 16]; 16];
    let mut sig_blocks16 = [[0u32; 16]; 16];
    let mut pk_ctr16 = [0u64; 16];
    let mut sig_ctr16 = [0u64; 16];
    let mut out16 = [[0u8; 32]; 16];

    let mut pos = 0usize;
    while pos + 16 <= num_q {
        for lane in 0..16 {
            let idx = pos + lane;
            let j = scratch.queries[idx];
            let c_pk = sig.pk_leaves[idx];
            let c_rev = c_pk.add(&scratch.c_delta[j]);
            let c_mask = scratch.c_x[j]
                .add(&rho1.mul(&c_pk))
                .add(&rho2.mul(&c_rev));

            let pkb = f128_to_le_bytes(c_pk);
            let revb = f128_to_le_bytes(c_rev);
            let mskb = f128_to_le_bytes(c_mask);
            for w in 0..4 {
                let o = w * 4;
                pk_blocks16[lane][w] =
                    u32::from_le_bytes([pkb[o], pkb[o + 1], pkb[o + 2], pkb[o + 3]]);
                sig_blocks16[lane][w] =
                    u32::from_le_bytes([revb[o], revb[o + 1], revb[o + 2], revb[o + 3]]);
                sig_blocks16[lane][4 + w] =
                    u32::from_le_bytes([mskb[o], mskb[o + 1], mskb[o + 2], mskb[o + 3]]);
            }
            for w in 4..16 {
                pk_blocks16[lane][w] = 0;
            }
            for w in 8..16 {
                sig_blocks16[lane][w] = 0;
            }
            pk_ctr16[lane] = j as u64;
            sig_ctr16[lane] = (1u64 << 63) | (j as u64);
        }
        compress16_cv(
            &BLAKE3_IV,
            &pk_blocks16,
            &pk_ctr16,
            16,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
            &mut out16,
        );
        scratch.pk_leaf_hashes.extend_from_slice(&out16);
        compress16_cv(
            &BLAKE3_IV,
            &sig_blocks16,
            &sig_ctr16,
            32,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
            &mut out16,
        );
        scratch.sig_leaf_hashes.extend_from_slice(&out16);
        pos += 16;
    }

    if pos + 8 <= num_q {
        let mut pk_blocks8 = [[0u32; 16]; 8];
        let mut sig_blocks8 = [[0u32; 16]; 8];
        let mut pk_ctr8 = [0u64; 8];
        let mut sig_ctr8 = [0u64; 8];
        let mut out8 = [[0u8; 32]; 8];
        for lane in 0..8 {
            let idx = pos + lane;
            let j = scratch.queries[idx];
            let c_pk = sig.pk_leaves[idx];
            let c_rev = c_pk.add(&scratch.c_delta[j]);
            let c_mask = scratch.c_x[j]
                .add(&rho1.mul(&c_pk))
                .add(&rho2.mul(&c_rev));

            let pkb = f128_to_le_bytes(c_pk);
            let revb = f128_to_le_bytes(c_rev);
            let mskb = f128_to_le_bytes(c_mask);
            for w in 0..4 {
                let o = w * 4;
                pk_blocks8[lane][w] =
                    u32::from_le_bytes([pkb[o], pkb[o + 1], pkb[o + 2], pkb[o + 3]]);
                sig_blocks8[lane][w] =
                    u32::from_le_bytes([revb[o], revb[o + 1], revb[o + 2], revb[o + 3]]);
                sig_blocks8[lane][4 + w] =
                    u32::from_le_bytes([mskb[o], mskb[o + 1], mskb[o + 2], mskb[o + 3]]);
            }
            pk_ctr8[lane] = j as u64;
            sig_ctr8[lane] = (1u64 << 63) | (j as u64);
        }
        compress8_cv(
            &BLAKE3_IV,
            &pk_blocks8,
            &pk_ctr8,
            16,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
            &mut out8,
        );
        scratch.pk_leaf_hashes.extend_from_slice(&out8);
        compress8_cv(
            &BLAKE3_IV,
            &sig_blocks8,
            &sig_ctr8,
            32,
            FLAG_CHUNK_START | FLAG_CHUNK_END,
            &mut out8,
        );
        scratch.sig_leaf_hashes.extend_from_slice(&out8);
        pos += 8;
    }

    while pos < num_q {
        let j = scratch.queries[pos];
        let c_pk = sig.pk_leaves[pos];
        let c_rev = c_pk.add(&scratch.c_delta[j]);
        let c_mask = scratch.c_x[j]
            .add(&rho1.mul(&c_pk))
            .add(&rho2.mul(&c_rev));

        scratch
            .pk_leaf_hashes
            .push(hash_pk_leaf(j as u64, &f128_to_le_bytes(c_pk)));
        scratch.sig_leaf_hashes.push(hash_sig_leaf(
            j as u64,
            &f128_to_le_bytes(c_rev),
            &f128_to_le_bytes(c_mask),
        ));
        pos += 1;
    }

    let pk_ok = verify_multi(
        &pk.root,
        n,
        &scratch.queries,
        &scratch.pk_leaf_hashes,
        &sig.pk_siblings,
        &mut scratch.cur_idx,
        &mut scratch.cur_hash,
        &mut scratch.next_idx,
        &mut scratch.next_hash,
    );
    if !pk_ok {
        return false;
    }

    verify_multi(
        &sig.sig_root,
        n,
        &scratch.queries,
        &scratch.sig_leaf_hashes,
        &sig.sig_siblings,
        &mut scratch.cur_idx,
        &mut scratch.cur_hash,
        &mut scratch.next_idx,
        &mut scratch.next_hash,
    )
}

pub fn verify(pk: &PublicKey, ntt: &AdditiveNtt, msg: &[u8], sig: &Signature) -> bool {
    let mut scratch = VerifierScratch::new(pk.profile);
    verify_with_scratch(pk, ntt, msg, sig, &mut scratch)
}
