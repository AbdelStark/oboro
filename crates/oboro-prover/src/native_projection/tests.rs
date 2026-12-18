use super::*;
use oboro_cuda::CpuReferenceGpuBackend;
use oboro_ir::native_fp::bf16_dot;
use oboro_pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};

struct WrongColumnLength(usize);

impl GpuKernelBackend for WrongColumnLength {
    fn tensor_core_split_gemv_ext12(
        &self,
        _: &[oboro_core::Ext12M31],
        _: &[i8],
        _: usize,
    ) -> Result<Vec<oboro_core::Ext12M31>, CudaError> {
        unreachable!()
    }

    fn lazy_dot_m31(&self, _: &[M31], _: &[M31]) -> M31 {
        unreachable!()
    }

    fn circle_source_columns(
        &self,
        _: &[i8],
        _: usize,
        _: usize,
        _: &[usize],
    ) -> Result<Vec<M31>, CudaError> {
        Ok(vec![M31::ZERO; self.0])
    }
}

fn check_digit_source(backend: &dyn GpuKernelBackend) {
    let grid = Bf16DigitGrid::from_descriptor(-7, 3).unwrap();
    let raw = [
        0x3f80, 0xc000, 0x3c00, 0x3fc0, 0xbc00, 0x8000, 0x3f00, 0xbe80, 0x4040,
    ];
    let scaled: [i32; 9] = [128, -256, 1, 192, -1, 0, 64, -32, 384];
    let spec = LigeritoLevelSpec {
        level: 0,
        log_cols: 3,
        log_rows: 3,
        blowup_bits: 1,
        cap_depth: 2,
        q_queries: 1800,
    };
    let salts: Vec<_> = (0..16).map(|i| [i; 64]).collect();
    let source = Bf16DigitSource::build(backend, &raw, 3, grid, &spec, 42, salts.clone()).unwrap();
    // Both rectangular axes are padded from three to four, plus a fourth
    // digit plane. This tile uses a wider grid than its own finite words need.
    let mut expected = vec![0i8; 64];
    for (i, &v) in scaled.iter().enumerate() {
        let j = (i / 3) * 4 + i % 3;
        expected[j] = (v.signum() * (v.abs() % 128)) as i8;
        expected[16 + j] = (v / 128) as i8;
    }
    assert_eq!(source.packed, expected);
    let plan = CircleFftPlan::new(4).unwrap();
    let mut reference_columns = vec![vec![]; 16];
    for row in expected.chunks_exact(8) {
        let coeff: Vec<_> = row.iter().map(|&x| M31::from_i64(i64::from(x))).collect();
        let mut reference = [M31::ZERO; 16];
        plan.forward_eval_m31(&coeff, &mut reference).unwrap();
        for (c, v) in reference_columns.iter_mut().zip(reference) {
            c.push(v);
        }
    }
    assert_eq!(source.columns, reference_columns);
    let reference = SaltedMerkleTree512::build(42, &reference_columns, salts.clone()).unwrap();
    assert_eq!(source.tree.root(), reference.root());
    // The resident form has the same digits and tree, and reads back any columns
    // in the order asked, repeats included.
    let resident =
        Bf16ResidentSource::build(backend, &raw, 3, grid, &spec, 42, salts.clone()).unwrap();
    assert_eq!(resident.packed, expected);
    assert_eq!(resident.tree.root(), reference.root());
    // Kept planes give the same source; planes of another shape or another leaf
    // count are refused.
    let planes = Bf16ResidentSource::planes(&raw, 3, grid, &spec).unwrap();
    assert_eq!(planes, expected);
    let mut kept =
        Bf16ResidentSource::from_planes(backend, planes, &spec, 42, salts.clone()).unwrap();
    assert_eq!(kept.tree.root(), reference.root());
    assert!(
        Bf16ResidentSource::from_planes(backend, vec![0; 63], &spec, 42, salts.clone()).is_err()
    );
    assert!(Bf16ResidentSource::from_planes(
        backend,
        expected.clone(),
        &spec,
        42,
        salts[1..].to_vec()
    )
    .is_err());
    let asked = [15, 0, 7, 7, 8];
    assert_eq!(
        resident.columns(backend, &asked).unwrap(),
        asked.map(|i| reference_columns[i].clone())
    );
    assert!(resident.columns(backend, &[16]).is_err());
    for length in [7, 9, 16] {
        assert!(resident.columns(&WrongColumnLength(length), &[0]).is_err());
    }
    let prefix = resident.checked_rows(6).unwrap();
    assert_eq!(prefix.digits(), (6, &expected[..48]));
    assert_eq!(
        prefix.columns(backend, &asked).unwrap(),
        asked.map(|i| reference_columns[i].clone())
    );
    assert!(prefix.columns(backend, &[16]).is_err());
    for rows in [0, 1, 9, usize::MAX] {
        assert!(resident.checked_rows(rows).is_err());
    }
    for length in [5, 7, 8] {
        assert!(prefix.columns(&WrongColumnLength(length), &[0]).is_err());
    }
    kept.packed[48] = 1;
    kept.packed[63] = -1;
    assert!(kept.checked_rows(6).is_err());
    kept.packed.truncate(56);
    assert!(kept.columns(backend, &[0]).is_err());
    for (i, col) in reference_columns.iter().enumerate() {
        SaltedMerkleTree512::verify_opening(
            &reference.root(),
            42,
            8,
            4,
            col,
            &source.tree.open(i).unwrap(),
        )
        .unwrap();
    }
    let x = [0x3f80, 0xbf80, 0x3f00];
    let c = project_bf16_tile_with_backend(backend, &raw, &x, grid).unwrap();
    assert_eq!(c.weight_grid, grid);
    assert_eq!(c.sums.len(), 3 * grid.len() * c.input_grid.len());
    for (i, (row, &out)) in raw.chunks_exact(3).zip(&c.output_bits).enumerate() {
        assert_eq!(out, bf16_dot(row, &x).unwrap().bits);
        for a in 0..3 {
            // x has unit 1/2 and integer digits [2,-2,1].
            let expected_sum = [2, -2, 1]
                .iter()
                .enumerate()
                .map(|(k, &x)| x * i32::from(expected[a * 16 + i * 4 + k]))
                .sum::<i32>();
            assert_eq!(c.sums[i * 3 + a], expected_sum);
        }
    }
}

#[test]
fn registered_ragged_digit_source_matches_scalar_fft_merkle_and_native_dots() {
    check_digit_source(&CpuReferenceGpuBackend);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an H100 and compiled sm_90a image"]
fn h100_registered_digit_source_matches_all_scalar_cells_and_root() {
    check_digit_source(&oboro_cuda::CudaKernelBackend::open(0).unwrap());
}

fn check_wide_grid(backend: &dyn GpuKernelBackend) {
    // Both grids span 38 digits. Pair the largest finite words with the
    // least subnormals, and reverse signs across rows to exercise cancellation.
    let pairs = [
        (0x7f7f, 1),
        (0xff7f, 1),
        (1, 0x7f7f),
        (0x8001, 0x7f7f),
        (0x3f82, 0x3e84),
        (0x8000, 0xc018),
        (0x0080, 0x3f81),
    ];
    let k = 37;
    let x: Vec<_> = (0..k).map(|i| pairs[i % pairs.len()].0).collect();
    let weights: Vec<_> = (0..5)
        .flat_map(|out| {
            (0..k).map(move |i| {
                let w = pairs[i % pairs.len()].1;
                if (out + 2 * i) % 5 == 0 {
                    w ^ 0x8000
                } else {
                    w
                }
            })
        })
        .collect();
    let expected = Bf16ProjectionContractions::from_operands(&weights, &x).unwrap();
    assert_eq!(
        (expected.weight_grid.len(), expected.input_grid.len()),
        (38, 38)
    );
    // Tiles of 2, 2 and 1 outputs, each using three GEMVs (16+16+6 digits).
    let budget = 2 * 38 * (k + size_of::<Ext16M31>());
    let result = project(backend, &weights, &x, None, budget).unwrap();
    assert_eq!(result.weight_grid, expected.weight_grid);
    assert_eq!(result.input_grid, expected.input_grid);
    assert_eq!(result.sums, expected.sums);
    assert_eq!(result.output_bits, expected.output_bits);
    for (row, &bits) in weights.chunks_exact(k).zip(&result.output_bits) {
        assert_eq!(bits, bf16_dot(row, &x).unwrap().bits);
    }
}

#[test]
fn all_digit_groups_and_output_tiles_match_exact_integer_dots() {
    check_wide_grid(&CpuReferenceGpuBackend);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an H100 and compiled sm_90a image"]
fn h100_bf16_digit_contractions_match_exact_integer_dots() {
    check_wide_grid(&oboro_cuda::CudaKernelBackend::open(0).unwrap());
}

#[test]
fn signed_zero_and_midpoint_cancellation_match_single_rounding() {
    let weights = [
        0x8000, 0, 0x8000, 0x3f80, 0x3b80, 0x0001, 0xbf80, 0xbb80, 0x8001,
    ];
    let x = [0x3f80; 3];
    let result = project_bf16_with_backend(&CpuReferenceGpuBackend, &weights, &x).unwrap();
    // Zero and just beyond the two symmetric midpoints around +/-1.
    assert_eq!(result.output_bits, [0, 0x3f81, 0xbf81]);
    let result = project_bf16_with_backend(&CpuReferenceGpuBackend, &[0xbf80], &[0x8000]).unwrap();
    assert_eq!(result.sums, [0]);
    assert_eq!(result.output_bits, [0]);
}

#[test]
fn validates_shapes_finite_words_and_reassembly() {
    for (w, x) in [
        (&[][..], &[0][..]),
        (&[0][..], &[][..]),
        (&[0][..], &[0, 0][..]),
    ] {
        assert!(matches!(
            project_bf16_with_backend(&CpuReferenceGpuBackend, w, x),
            Err(ProverError::NativeFp(NativeFpError::Shape))
        ));
    }
    for (w, x) in [(0x7f80, 0), (0, 0xff81)] {
        assert!(matches!(
            project_bf16_with_backend(&CpuReferenceGpuBackend, &[w], &[x]),
            Err(ProverError::NativeFp(NativeFpError::NonFinite))
        ));
    }
    let g = Bf16DigitGrid::from_words(&[1]).unwrap();
    for (k, rows, sums) in [
        (0, 1, vec![0]),
        (1, 0, vec![]),
        (1, 2, vec![0]),
        (MAX_NATIVE_DOT_LEN + 1, 1, vec![0]),
    ] {
        assert!(matches!(
            Bf16ProjectionContractions::from_sums(g, g, k, rows, sums),
            Err(NativeFpError::Shape)
        ));
    }
}
