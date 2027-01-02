//! Static-dispatch commitment backend trait (`CpuCommitBackend`, `WebGpuCommitBackend`).
//!
//! Keeps prover inner loops monomorphized (zero `dyn` dispatch) while allowing
//! callers to swap between host CPU commitments (`RecursiveLigeroWitness`) and
//! resident GPU commitments (`GpuCommitment`) with identical Merkle roots and
//! batch opening proofs.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use binary_fields::BinaryFieldElement;
use merkle_tree::{BatchedMerkleProof, MerkleRoot};
use reed_solomon::ReedSolomon;

use crate::data_structures::RecursiveLigeroWitness;
use crate::ligero::ligero_commit;

/// A commitment handle (CPU-resident or GPU-resident) capable of answering
/// batched row openings without exposing the full encoded matrix.
pub trait ResidentCommitment<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static> {
    type Error: core::fmt::Debug;

    /// 32-byte Merkle root of the committed encoded matrix.
    fn root(&self) -> MerkleRoot;

    /// Number of encoded rows (`block_length`).
    fn num_rows(&self) -> usize;

    /// Number of columns (`n`).
    fn num_cols(&self) -> usize;

    /// Open strictly ascending, distinct 0-based `queries`, returning the opened
    /// rows alongside their deduplicated [`BatchedMerkleProof`].
    fn open_queries(
        &self,
        queries: &[usize],
    ) -> core::result::Result<(Vec<Vec<F>>, BatchedMerkleProof), Self::Error>;
}

/// Static-dispatch backend for Ligero polynomial commitments.
pub trait CommitBackend {
    type Commitment<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static>: ResidentCommitment<F>;
    type Error: core::fmt::Debug;

    /// Commit to `poly` laid out as an `m × n` message matrix using `rs`.
    fn commit<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static>(
        &self,
        poly: &[F],
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
    ) -> core::result::Result<Self::Commitment<F>, Self::Error>;
}

/// Default CPU commitment backend (infallible, delegates to [`ligero_commit`]).
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuCommitBackend;

impl<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static> ResidentCommitment<F>
    for RecursiveLigeroWitness<F>
{
    type Error = core::convert::Infallible;

    fn root(&self) -> MerkleRoot {
        self.tree.get_root()
    }

    fn num_rows(&self) -> usize {
        self.num_rows
    }

    fn num_cols(&self) -> usize {
        self.num_cols
    }

    fn open_queries(
        &self,
        queries: &[usize],
    ) -> core::result::Result<(Vec<Vec<F>>, BatchedMerkleProof), Self::Error> {
        let num_rows = self.num_rows;
        let num_cols = self.num_cols;
        let mut rows = Vec::with_capacity(queries.len());
        if !queries.is_empty() {
            let cols = &self.cols[..num_cols * num_rows];
            for &q in queries {
                let mut row = Vec::with_capacity(num_cols);
                if num_cols > 0 {
                    assert!(q < num_rows, "query index out of bounds");
                    for col in cols.chunks_exact(num_rows) {
                        row.push(col[q]);
                    }
                }
                rows.push(row);
            }
        }
        let proof = self.tree.prove(queries);
        Ok((rows, proof))
    }
}

impl CommitBackend for CpuCommitBackend {
    type Commitment<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static> =
        RecursiveLigeroWitness<F>;
    type Error = core::convert::Infallible;

    fn commit<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static>(
        &self,
        poly: &[F],
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
    ) -> core::result::Result<Self::Commitment<F>, Self::Error> {
        Ok(ligero_commit(poly, m, n, rs))
    }
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
impl<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static> ResidentCommitment<F>
    for crate::gpu::commit::GpuCommitment<F>
{
    type Error = crate::gpu::GpuError;

    fn root(&self) -> MerkleRoot {
        crate::gpu::commit::GpuCommitment::root(self)
    }

    fn num_rows(&self) -> usize {
        crate::gpu::commit::GpuCommitment::num_rows(self)
    }

    fn num_cols(&self) -> usize {
        crate::gpu::commit::GpuCommitment::num_cols(self)
    }

    fn open_queries(
        &self,
        queries: &[usize],
    ) -> core::result::Result<(Vec<Vec<F>>, BatchedMerkleProof), Self::Error> {
        crate::gpu::commit::GpuCommitment::open_queries(self, queries)
    }
}

#[cfg(all(feature = "webgpu", not(target_arch = "wasm32")))]
impl CommitBackend for crate::gpu::commit::WebGpuCommitBackend {
    type Commitment<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static> =
        crate::gpu::commit::GpuCommitment<F>;
    type Error = crate::gpu::GpuError;

    fn commit<F: BinaryFieldElement + Send + Sync + bytemuck::Pod + 'static>(
        &self,
        poly: &[F],
        m: usize,
        n: usize,
        rs: &ReedSolomon<F>,
    ) -> core::result::Result<Self::Commitment<F>, Self::Error> {
        pollster::block_on(self.commit_async(poly, m, n, rs))
    }
}
