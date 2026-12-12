use super::*;
use oboro_core::{sha512, Ext12M31};
use oboro_cuda::CpuReferenceGpuBackend as Cpu;
use oboro_pcs::CircleFftPlan;

struct Streaming;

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
        Cpu.tensor_core_split_gemv_ext12(x, w, cols)
    }

    fn lazy_dot_m31(&self, x: &[M31], y: &[M31]) -> M31 {
        Cpu.lazy_dot_m31(x, y)
    }

    fn circle_m31_source_leaves(
        &self,
        id: u32,
        values: &[M31],
        width: usize,
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        Cpu.circle_m31_source_leaves(id, values, width, salts, out)
    }

    fn circle_m31_source_columns(
        &self,
        values: &[M31],
        width: usize,
        n: usize,
        indices: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        Cpu.circle_m31_source_columns(values, width, n, indices)
    }

    fn sha512_merkle_layer(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        Cpu.sha512_merkle_layer(children, out)
    }
}

fn level(live: usize, log_cols: u32, blowup_bits: u32) -> LigeritoLevelSpec {
    LigeritoLevelSpec {
        level: 0,
        log_rows: live.next_power_of_two().ilog2(),
        log_cols,
        blowup_bits,
        q_queries: 5,
        cap_depth: 0,
    }
}

fn compare(backend: &dyn GpuKernelBackend, live: usize, log_cols: u32, blowup: u32) {
    let (spec, id) = (level(live, log_cols, blowup), 0x7d2a_e013);
    let n = 1 << (log_cols + blowup);
    let rows = 1 << spec.log_rows;
    let data: Vec<Vec<_>> = (0..live)
        .map(|r| {
            (0..1 << log_cols)
                .map(|c| M31::from_i64((r * 31 + 17) as i64 * (c as i64 - 97)))
                .collect()
        })
        .collect();
    let strips: Vec<_> = data.iter().rev().map(Vec::as_slice).collect();
    let source = StreamedCircleRows::from_m31_rows(backend, &spec, &strips)
        .unwrap()
        .unwrap();
    let source: &dyn DeferredSuccessor<ProverError> = &source;
    let salts: Vec<_> = (0..n).map(|i| sha512(&(i as u64).to_le_bytes())).collect();
    let tree = source.commit(id, salts.clone()).unwrap();

    let plan = CircleFftPlan::new(log_cols + blowup).unwrap();
    let mut columns = vec![vec![M31::ZERO; rows]; n];
    let mut encoded = vec![M31::ZERO; n];
    for (r, strip) in strips.iter().enumerate() {
        plan.forward_eval_m31(strip, &mut encoded).unwrap();
        for (col, &cell) in columns.iter_mut().zip(&encoded) {
            col[r] = cell;
        }
    }
    let oracle = SaltedMerkleTree512::build(id, &columns, salts).unwrap();
    assert_eq!(tree.root(), oracle.root());
    let indices = [n - 1, 0, n / 2, 1, n - 1];
    let cells = source.select(&indices).unwrap();
    assert_eq!(cells.len(), indices.len());
    for (&i, col) in indices.iter().zip(&cells) {
        assert_eq!(*col, columns[i]);
        let path = tree.open(i).unwrap();
        assert_eq!(path, oracle.open(i).unwrap());
        SaltedMerkleTree512::verify_opening(
            &tree.root(),
            id,
            rows as u32,
            tree.depth(),
            col,
            &path,
        )
        .unwrap();
        if live < rows {
            let mut bad = col.clone();
            bad[live] = M31::ONE;
            assert!(SaltedMerkleTree512::verify_opening(
                &tree.root(),
                id,
                rows as u32,
                tree.depth(),
                &bad,
                &path,
            )
            .is_err());
        }
    }
}

#[test]
fn borrowed_rows_preserve_column_order_and_salted_root() {
    for live in [1, 9, 16, 31, 32, 33, 127, 128, 129, 257] {
        compare(&Streaming, live, 5, 1 + (live % 2) as u32);
    }
}

#[test]
fn rejects_mismatched_padding_and_width_before_dispatch() {
    let row = &[M31::ONE; 8][..];
    let spec = level(3, 3, 2);
    assert!(StreamedCircleRows::from_m31_rows(&Cpu, &spec, &[row; 3])
        .unwrap()
        .is_none());
    for strips in [
        vec![],
        vec![row; 2],
        vec![row; 5],
        vec![row, row, &row[..7]],
    ] {
        assert!(StreamedCircleRows::from_m31_rows(&Streaming, &spec, &strips).is_err());
    }
    for (cols, blowup) in [(3, 0), (23, 1), (u32::MAX, 1)] {
        assert!(
            StreamedCircleRows::from_m31_rows(&Streaming, &level(3, cols, blowup), &[row; 3])
                .is_err()
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a matching CUDA image and device"]
fn device_witness_tiles_match_host_roots_paths_and_columns() {
    let gpu = oboro_cuda::CudaKernelBackend::open(0).unwrap();
    for live in [1, 9, 32, 128, 129, 257] {
        compare(&gpu, live, 5, 1);
    }
    compare(&gpu, 203, 12, 2);
}
