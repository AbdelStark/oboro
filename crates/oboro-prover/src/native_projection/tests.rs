use super::*;
use oboro_cuda::CpuReferenceGpuBackend;
use oboro_ir::native_fp::bf16_dot;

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
    let result = project(backend, &weights, &x, budget).unwrap();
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
