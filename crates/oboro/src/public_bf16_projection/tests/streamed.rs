use super::*;
use oboro_cuda::{CpuReferenceGpuBackend, CudaError, FftDirection};
use std::cell::Cell;

/// Exercise the device dispatch on the exact CPU oracle without a driver.
#[derive(Default)]
struct Streaming {
    subtrees: Cell<usize>,
    selected: Cell<usize>,
    tamper: bool,
}

impl GpuKernelBackend for Streaming {
    fn prefers_streamed_circle_sources(&self) -> bool {
        true
    }

    fn tensor_core_split_gemv_ext12(
        &self,
        x: &[Ext12M31],
        w: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        CpuReferenceGpuBackend.tensor_core_split_gemv_ext12(x, w, cols)
    }

    fn tensor_core_split_gemv_ext16(
        &self,
        x: &[F],
        w: &[i8],
        cols: usize,
    ) -> Result<Vec<F>, CudaError> {
        let mut out = CpuReferenceGpuBackend.tensor_core_split_gemv_ext16(x, w, cols)?;
        if self.tamper {
            out.pop();
        }
        Ok(out)
    }

    fn lazy_dot_m31(&self, x: &[M31], y: &[M31]) -> M31 {
        CpuReferenceGpuBackend.lazy_dot_m31(x, y)
    }

    fn circle_fft_batch_m31(
        &self,
        rows: &mut [M31],
        n: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError> {
        CpuReferenceGpuBackend.circle_fft_batch_m31(rows, n, direction)
    }

    fn sha512_salted_leaves(
        &self,
        id: u32,
        rows: u32,
        first: u64,
        columns: &[M31],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        CpuReferenceGpuBackend.sha512_salted_leaves(id, rows, first, columns, salts, out)
    }

    fn sha512_merkle_subtree(
        &self,
        children: &[[u8; 64]],
        levels: u32,
        all: bool,
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        assert!(all);
        self.subtrees.set(self.subtrees.get() + 1);
        CpuReferenceGpuBackend.sha512_merkle_subtree(children, levels, all, out)
    }

    fn circle_m31_source_columns(
        &self,
        values: &[M31],
        width: usize,
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        self.selected.set(indices.len());
        let mut words =
            CpuReferenceGpuBackend.circle_m31_source_columns(values, width, n, indices)?;
        if self.tamper {
            words[0] += M31::ONE;
        }
        Ok(words)
    }
}

fn transcript(root: &[u8; 64]) -> Transcript512 {
    let mut tr = Transcript512::new(b"streamed-successor-test");
    let public = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, public, 0);
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", root)
        .unwrap();
    tr
}

fn proof(backend: &dyn GpuKernelBackend) -> Result<Vec<u8>, OboroError> {
    let levels = [
        level(0, 1, 8, 2, 1800),
        level(1, 1, 7, 5, 1800),
        level(2, 1, 6, 1, 1800),
    ];
    proof_for(backend, &levels)
}

fn proof_for(
    backend: &dyn GpuKernelBackend,
    levels: &[LigeritoLevelSpec],
) -> Result<Vec<u8>, OboroError> {
    let ids = &[73, 91, 137, 149][..levels.len()];
    let depth = |l: &LigeritoLevelSpec| l.log_cols + l.blowup_bits;
    let width = 1 << levels[0].log_cols;
    let n = 1 << depth(&levels[0]);
    let salts = |id: u32, n: usize| {
        (0..n)
            .map(|i| sha512(&((u64::from(id) << 32) + i as u64).to_le_bytes()))
            .collect()
    };
    let rows = [
        F::ONE,
        F::from_m31_limbs(std::array::from_fn(|i| M31::new(i as u32 + 3))),
    ];
    let mut folded = vec![F::ZERO; width];
    let mut columns = vec![vec![]; n];
    let plan = CircleFftPlan::new(depth(&levels[0])).unwrap();
    for (r, weight) in rows.iter().enumerate() {
        let row: Vec<_> = (0..width)
            .map(|i| M31::new((17 * i + r * 71) as u32))
            .collect();
        let mut encoded = vec![M31::ZERO; columns.len()];
        plan.forward_eval_m31(&row, &mut encoded).unwrap();
        for (c, x) in columns.iter_mut().zip(encoded) {
            c.push(x);
        }
        for (sum, x) in folded.iter_mut().zip(row) {
            *sum += weight.scale_m31(x);
        }
    }
    let tree = SaltedMerkleTree512::build(ids[0], &columns, salts(ids[0], n)).unwrap();
    let weights = vec![F::ONE; width];
    let claim = PublicRecursiveClaim {
        levels,
        source_ids: ids,
        source_kind: SourceKind::M31,
        root: tree.root(),
        row_weights: &rows,
        running_weights: &weights,
        value: F::dot(&weights, &folded),
    };
    let proof = open_with_backend(
        &claim,
        &mut transcript(&claim.root),
        &folded,
        &tree,
        |indices| Ok(indices.iter().map(|&i| columns[i].clone()).collect()),
        levels[1..]
            .iter()
            .zip(&ids[1..])
            .map(|(l, &id)| salts(id, 1 << depth(l)))
            .collect(),
        backend,
    )?;
    claim.verify(&mut transcript(&claim.root), &proof).unwrap();
    Ok(proof.encode(levels, ids, SourceKind::M31, &WireLimits::default())?)
}

#[test]
fn streamed_successor_preserves_every_proof_byte_and_rehashes_selected_columns() {
    let backend = Streaming::default();
    assert_eq!(
        proof(&backend).unwrap(),
        proof(&CpuReferenceGpuBackend).unwrap()
    );
    assert_eq!(backend.subtrees.get(), 2);
    assert!((1..=1800).contains(&backend.selected.get()));
    let corrupted = Streaming {
        tamper: true,
        ..Streaming::default()
    };
    assert!(matches!(
        proof(&corrupted),
        Err(OboroError::Verify(VerifyError::Merkle(
            oboro_pcs::MerkleError::RootMismatch
        )))
    ));
}

#[test]
fn streamed_successors_require_sparse_queries_and_exact_dimensions() {
    let backend = Streaming::default();
    let row = [F::ONE; 256];
    let l = level(1, 1, 7, 5, 1800);
    assert!(
        StreamedCircleRows::prepare(&CpuReferenceGpuBackend, &l, &row)
            .unwrap()
            .is_none()
    );
    assert!(StreamedCircleRows::prepare(&backend, &l, &row[..255]).is_err());
    for level in [level(1, 1, 7, 5, 2048), level(1, 1, 7, 4, 500)] {
        assert!(StreamedCircleRows::prepare(&backend, &level, &row)
            .unwrap()
            .is_none());
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a matching CUDA image and device"]
fn device_streamed_successor_matches_host() {
    let gpu = oboro_cuda::CudaKernelBackend::open(0).unwrap();
    assert_eq!(
        proof(&gpu).unwrap(),
        proof(&CpuReferenceGpuBackend).unwrap()
    );
    // Reach the first reflected upper stage with only 32 physical
    // successor rows. Compare the full wire proof after verification.
    let sparse = [
        level(0, 1, 8, 2, 1800),
        level(1, 1, 7, 7, 1800),
        level(2, 1, 6, 1, 1800),
    ];
    assert_eq!(
        proof_for(&gpu, &sparse).unwrap(),
        proof_for(&CpuReferenceGpuBackend, &sparse).unwrap()
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an H100 and compiled sm_90a image"]
fn h100_two_streamed_successors_match_host() {
    // The production 18 -> 14 -> 10 -> 6 projection tail has two successive
    // 256-physical-row commitments. The first uses the pre-reversed lift and
    // upper FFT stages, the second the local transform.
    let mut levels = [
        level(0, 1, 18, 1, 1500),
        level(1, 4, 14, 2, 1000),
        level(2, 4, 10, 2, 1000),
        level(3, 4, 6, 2, 1000),
    ];
    for level in &mut levels {
        level.cap_depth = 6;
    }
    let gpu = oboro_cuda::CudaKernelBackend::open(0).unwrap();
    assert!(gpu.name().contains("H100"), "driver reports {}", gpu.name());
    assert_eq!(
        proof_for(&gpu, &levels).unwrap(),
        proof_for(&CpuReferenceGpuBackend, &levels).unwrap()
    );
}

#[test]
fn short_device_fold_fails_before_weight_dot() {
    let bad = Streaming {
        tamper: true,
        ..Streaming::default()
    };
    assert!(checked_weight_gemv(&bad, &[F::ONE], &[1; 4], 4).is_err());
    assert_eq!(
        checked_weight_gemv(&Streaming::default(), &[F::ONE], &[1; 4], 4).unwrap(),
        [F::ONE; 4]
    );
}
