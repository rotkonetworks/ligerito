//! Archival storage for stateless votes with deduplicated upper paths.
//!
//! On the wire every vote carries its full `SUBTREE_DEPTH + upper_depth` path (see
//! [`crate::consensus`]). The top `upper_depth` siblings depend only on the validator's
//! registration and the 32-view window, so all votes a validator casts in one window share them.
//! [`PathArchive`] stores those shared siblings once per `(registration root, window)` and keeps
//! only the 6 lower siblings per vote. At `D = 23` a stored notarize vote is 368 B instead of
//! 640 B, plus 272 B per validator per window (8.5 B per view).
//!
//! The archive is storage, not trust: [`PathArchive::expand`] rebuilds the full path and
//! callers verify it against the registration exactly like a vote off the wire. Archive only
//! votes that have already been verified; [`PathArchive::compress`] rejects a vote whose upper
//! siblings conflict with ones already stored for that window, which cannot happen for two
//! valid votes without a hash collision.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use crate::consensus::{
    EpochRegistration, FinalizeFastVote, FinalizeFullVote, NotarizeVote, NullifyFinalizeFault,
    NullifyVote, SUBTREE_DEPTH, VIEWS_PER_SUBTREE,
};
use crate::simd_blake3::Hash16;

/// Votes whose authentication path can be moved in and out of a [`PathArchive`].
pub trait VotePath {
    fn path(&self) -> &[Hash16];
    fn path_mut(&mut self) -> &mut Vec<Hash16>;
}

macro_rules! impl_vote_path {
    ($($t:ty),*) => {$(
        impl VotePath for $t {
            #[inline]
            fn path(&self) -> &[Hash16] {
                &self.path
            }
            #[inline]
            fn path_mut(&mut self) -> &mut Vec<Hash16> {
                &mut self.path
            }
        }
    )*};
}
impl_vote_path!(NotarizeVote, NullifyVote, FinalizeFastVote, FinalizeFullVote, NullifyFinalizeFault);

/// Window index of `view` inside `reg`'s epoch, or `None` if `view` is outside it.
#[inline]
fn window_of(reg: &EpochRegistration, view: u64) -> Option<u64> {
    reg.contains(view).then(|| (view - reg.base_view) / VIEWS_PER_SUBTREE as u64)
}

/// Upper-path table keyed by `(registration root, window)`.
///
/// The registration root identifies one validator's epoch registration, so the key needs neither
/// the validator id nor the base view.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PathArchive {
    windows: BTreeMap<(Hash16, u64), Vec<Hash16>>,
}

impl PathArchive {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored `(registration, window)` entries.
    pub fn len(&self) -> usize {
        self.windows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    /// Split a full path into its 6 lower siblings, storing the upper siblings for the window.
    ///
    /// Returns `None` if `view` is outside the registration, the path length is wrong, or the
    /// window already holds different upper siblings.
    pub fn compress(
        &mut self,
        reg: &EpochRegistration,
        view: u64,
        path: &[Hash16],
    ) -> Option<[Hash16; SUBTREE_DEPTH]> {
        let window = window_of(reg, view)?;
        if path.len() != reg.path_len() {
            return None;
        }
        let (lower, upper) = path.split_at(SUBTREE_DEPTH);
        match self.windows.get(&(reg.root, window)) {
            Some(stored) if stored.as_slice() != upper => return None,
            Some(_) => {}
            None => {
                self.windows.insert((reg.root, window), upper.to_vec());
            }
        }
        lower.try_into().ok()
    }

    /// Rebuild the full path for a vote stored with only its lower siblings.
    pub fn expand(
        &self,
        reg: &EpochRegistration,
        view: u64,
        lower: &[Hash16],
    ) -> Option<Vec<Hash16>> {
        let window = window_of(reg, view)?;
        if lower.len() != SUBTREE_DEPTH {
            return None;
        }
        let upper = self.windows.get(&(reg.root, window))?;
        if upper.len() != reg.upper_depth as usize {
            return None;
        }
        let mut path = Vec::with_capacity(reg.path_len());
        path.extend_from_slice(lower);
        path.extend_from_slice(upper);
        Some(path)
    }

    /// Replace `vote`'s full path with its lower siblings (see [`Self::compress`]).
    /// The vote is left unchanged on failure.
    pub fn compress_vote<V: VotePath>(&mut self, reg: &EpochRegistration, view: u64, vote: &mut V) -> bool {
        match self.compress(reg, view, vote.path()) {
            Some(lower) => {
                *vote.path_mut() = lower.to_vec();
                true
            }
            None => false,
        }
    }

    /// Restore `vote`'s full path from its stored lower siblings (see [`Self::expand`]).
    /// The vote is left unchanged on failure.
    pub fn expand_vote<V: VotePath>(&self, reg: &EpochRegistration, view: u64, vote: &mut V) -> bool {
        match self.expand(reg, view, vote.path()) {
            Some(full) => {
                *vote.path_mut() = full;
                true
            }
            None => false,
        }
    }

    /// Bytes the table occupies in [`Self::to_bytes`] form.
    pub fn encoded_len(&self) -> usize {
        4 + self
            .windows
            .values()
            .map(|upper| 16 + 8 + 1 + 16 * upper.len())
            .sum::<usize>()
    }

    /// `count_le(4) ‖ { root(16) ‖ window_le(8) ‖ upper_len(1) ‖ upper(16·upper_len) }*`,
    /// entries in key order (so equal archives encode identically).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(&(self.windows.len() as u32).to_le_bytes());
        for ((root, window), upper) in &self.windows {
            out.extend_from_slice(root);
            out.extend_from_slice(&window.to_le_bytes());
            out.push(upper.len() as u8);
            for h in upper {
                out.extend_from_slice(h);
            }
        }
        out
    }

    /// Parse [`Self::to_bytes`] output; `None` on truncation, trailing bytes, out-of-order or
    /// duplicate keys, or an upper path longer than [`crate::consensus::MAX_UPPER_DEPTH`].
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let count = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
        let mut off = 4;
        let mut windows = BTreeMap::new();
        let mut prev: Option<(Hash16, u64)> = None;
        for _ in 0..count {
            let root: Hash16 = bytes.get(off..off + 16)?.try_into().ok()?;
            let window = u64::from_le_bytes(bytes.get(off + 16..off + 24)?.try_into().ok()?);
            let n = *bytes.get(off + 24)? as usize;
            if n > crate::consensus::MAX_UPPER_DEPTH as usize {
                return None;
            }
            off += 25;
            let upper: Vec<Hash16> = bytes
                .get(off..off + 16 * n)?
                .chunks_exact(16)
                .map(|c| c.try_into().unwrap())
                .collect();
            off += 16 * n;
            let key = (root, window);
            if prev.is_some_and(|p| p >= key) {
                return None;
            }
            prev = Some(key);
            windows.insert(key, upper);
        }
        (off == bytes.len()).then_some(Self { windows })
    }
}
