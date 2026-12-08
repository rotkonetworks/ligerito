//! Chained 128-bit WOTS+C Account State Machine (`commonwarexyz/monorepo#6022` Section 2).
//!
//! - **288 bytes** total auth overhead per transaction (`16 B next_key + 272 B WOTS+C sig`)
//! - **No Merkle tree needed** for linearly ordered accounts
//! - **Always-rotate on revert**: valid auth rotates `(counter, key) -> (counter + 1, next_key)`
//!   even if the inner transaction body fails execution
//! - **CPFP fee pooling**: supports validating a queued `(tx_n, tx_{n+1})` pair against `K_n -> K_{n+1}`

use alloc::vec::Vec;

use crate::simd_blake3::{Hash16, Hash32};
use crate::wots::{
    Domain, SIGNATURE_BYTES, WotsKeyPair, WotsPublicKey, WotsSignature, verify_batch, verify_one,
};

pub const ACCOUNT_AUTH_BYTES: usize = 16 + SIGNATURE_BYTES; // 288 B

/// On-chain account state (`label[16 B]`, `counter[8 B]`, `key[16 B]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccountState {
    pub label: Hash16,
    pub counter: u64,
    pub key: WotsPublicKey,
}

/// 288-byte per-transaction authentication envelope (`next_key || WOTS+C sig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccountAuth {
    pub next_key: WotsPublicKey,
    pub sig: WotsSignature,
}

impl AccountAuth {
    pub fn to_bytes(&self) -> [u8; ACCOUNT_AUTH_BYTES] {
        let mut out = [0u8; ACCOUNT_AUTH_BYTES];
        out[..16].copy_from_slice(&self.next_key.0);
        out[16..].copy_from_slice(&self.sig.to_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8; ACCOUNT_AUTH_BYTES]) -> Self {
        let mut nk = [0u8; 16];
        nk.copy_from_slice(&bytes[..16]);
        let sig_bytes: &[u8; SIGNATURE_BYTES] = bytes[16..].try_into().unwrap();
        Self {
            next_key: WotsPublicKey(nk),
            sig: WotsSignature::from_bytes(sig_bytes),
        }
    }
}

fn build_tx_signing_msg(body: &[u8], next_key: &WotsPublicKey) -> Vec<u8> {
    let mut m = Vec::with_capacity(body.len() + 16);
    m.extend_from_slice(body);
    m.extend_from_slice(&next_key.0);
    m
}

impl AccountState {
    /// Genesis account initialized with `K_0` derived from `(seed, label, counter = 0)`.
    pub fn genesis(seed: &Hash32, label: Hash16) -> Self {
        let kp0 = WotsKeyPair::derive(seed, Domain::new(label, 0));
        Self {
            label,
            counter: 0,
            key: kp0.pk,
        }
    }

    /// Sign transaction `counter` with `K_counter` committing to `K_{counter+1}` (288 B auth).
    pub fn sign_tx(seed: &Hash32, label: Hash16, counter: u64, body: &[u8]) -> AccountAuth {
        let kp_cur = WotsKeyPair::derive(seed, Domain::new(label, counter));
        let kp_next = WotsKeyPair::derive(seed, Domain::new(label, counter + 1));
        let msg = build_tx_signing_msg(body, &kp_next.pk);
        let sig = kp_cur.sign(&msg);
        AccountAuth {
            next_key: kp_next.pk,
            sig,
        }
    }

    /// Verify `auth` against current `(label, counter, key)` and **unconditionally rotate**
    /// `(counter, key) -> (counter + 1, auth.next_key)` when valid (enforcing rotate-on-revert!).
    pub fn verify_and_rotate(&mut self, body: &[u8], auth: &AccountAuth) -> bool {
        let domain = Domain::new(self.label, self.counter);
        let msg = build_tx_signing_msg(body, &auth.next_key);
        if !verify_one(&self.key, &domain, &msg, &auth.sig) {
            return false;
        }
        self.counter += 1;
        self.key = auth.next_key;
        true
    }

    /// Validate a CPFP fee-bump pair `(tx_n, tx_{n+1})` where `tx_{n+1}` is signed under
    /// `tx_n`'s pending `next_key`, rotating state by 2 on success.
    pub fn verify_cpfp_pair(
        &mut self,
        body_n: &[u8],
        auth_n: &AccountAuth,
        body_n1: &[u8],
        auth_n1: &AccountAuth,
    ) -> bool {
        let mut preview = self.clone();
        if !preview.verify_and_rotate(body_n, auth_n) {
            return false;
        }
        if !preview.verify_and_rotate(body_n1, auth_n1) {
            return false;
        }
        *self = preview;
        true
    }
}

/// Batch-verify a block of independent account transactions across distinct accounts using the
/// dynamic lane-refilling SIMD pool (all `N` auths verified in parallel lanes, rotating every
/// account unconditionally iff the whole batch passes).
pub fn verify_accounts_batch(txs: &mut [(&mut AccountState, &[u8], &AccountAuth)]) -> bool {
    if txs.is_empty() {
        return true;
    }
    let msgs: Vec<Vec<u8>> = txs
        .iter()
        .map(|(_, body, auth)| build_tx_signing_msg(body, &auth.next_key))
        .collect();
    let items: Vec<(&WotsPublicKey, Domain, &[u8], &WotsSignature)> = txs
        .iter()
        .zip(msgs.iter())
        .map(|((acct, _, auth), msg)| {
            (
                &acct.key,
                Domain::new(acct.label, acct.counter),
                msg.as_slice(),
                &auth.sig,
            )
        })
        .collect();
    if !verify_batch(&items) {
        return false;
    }
    for (acct, _, auth) in txs.iter_mut() {
        acct.counter += 1;
        acct.key = auth.next_key;
    }
    true
}
