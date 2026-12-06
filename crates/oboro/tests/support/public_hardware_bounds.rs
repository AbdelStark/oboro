//! NC12 exercises the signed GEMV and deferred M31 arithmetic of the CPU reference backend.

use oboro::core::M31_PRIME;
use oboro::cuda::{
    Acc96, CpuReferenceGpuBackend, CudaError, GpuKernelBackend, MAX_SAFE_INT32_K,
    MAX_U64_UNREDUCED_PRODUCTS,
};
use oboro::{ErrorCode, Ext12M31, OboroErrorCode, M31};

#[test]
fn nc12_signed_gemv_reduction_boundary() {
    let k = MAX_SAFE_INT32_K;
    let term = -128i64 * 255;
    assert_eq!(k, 65_793);
    assert_eq!(term * k as i64, i64::from(i32::MIN) + 128);
    assert!(i32::try_from(term * (k + 1) as i64).is_err());

    // B1. A real low byte of 255 and weight of -128 attain the bound.
    let challenges = vec![Ext12M31::from_i64(255); k + 1];
    let weights = vec![i8::MIN; k + 1];
    let backend = CpuReferenceGpuBackend;
    let admitted = backend
        .tensor_core_split_gemv_ext12(&challenges[..k], &weights[..k], 1)
        .unwrap();
    assert_eq!(admitted, [Ext12M31::from_i64(127)]);
    let err = backend
        .tensor_core_split_gemv_ext12(&challenges, &weights, 1)
        .unwrap_err();
    assert_eq!(
        err,
        CudaError::Int32AccumulatorOverflow {
            k_len: k + 1,
            max_safe_k: k,
        }
    );
    assert_eq!(err.code(), ErrorCode::CUDA_001);
}

#[test]
fn nc12_byte_lane_product_reduction_boundary() {
    // The byte-lane product returns the raw accumulator. A weight of -128 and a
    // lane byte of 255 attain its bound at K = 65,793, and one more term is refused.
    let k = MAX_SAFE_INT32_K;
    let backend = CpuReferenceGpuBackend;
    let (weights, lanes) = (vec![i8::MIN; k + 1], vec![u8::MAX; k + 1]);
    assert_eq!(
        backend.int8_gemm(&weights[..k], &lanes[..k], k).unwrap(),
        [i32::MIN + 128]
    );
    let err = backend.int8_gemm(&weights, &lanes, k + 1).unwrap_err();
    assert_eq!(
        err,
        CudaError::Int32AccumulatorOverflow {
            k_len: k + 1,
            max_safe_k: k,
        }
    );
    assert_eq!(err.code(), ErrorCode::CUDA_001);
}

#[test]
fn nc12_public_byte_limbs_signed_weights_and_row_order() {
    // B2/B3. Distinct bytes in all four positions exercise radix 256, and
    // the rectangular, row-major matrix includes both signed byte extremes.
    let words = [0x7eff_8000, 0x0102_0304, 0x4000_00ff, 0x0080_0100];
    let raw: [[u32; 12]; 4] =
        words.map(|word| std::array::from_fn(|coordinate| word + coordinate as u32));
    let weights: [[i8; 3]; 4] = [[-128, -1, 0], [1, 127, 2], [63, 0, -7], [5, -9, 1]];
    let row_major = weights.concat();
    let backend = CpuReferenceGpuBackend;
    let check = |rows: &[[u32; 12]; 4]| {
        let challenges = rows.map(|row| Ext12M31::from_m31_limbs(row.map(M31::new)));
        let output = backend
            .tensor_core_split_gemv_ext12(&challenges, &row_major, 3)
            .unwrap();
        assert_eq!(output.len(), 3);
        for (col, value) in output.iter().enumerate() {
            for (coordinate, actual) in value.to_m31_limbs().iter().enumerate() {
                let expected: i64 = rows
                    .iter()
                    .zip(weights)
                    .map(|(row, w)| i64::from(row[coordinate]) * i64::from(w[col]))
                    .sum();
                assert_eq!(
                    i64::from(actual.value()),
                    expected.rem_euclid(i64::from(M31_PRIME))
                );
            }
        }
        output
    };
    let first = check(&raw);

    // B4/B5. Each neighboring public input is evaluated against its own
    // dense integer result, including a change to a single limb and a row swap.
    let mut next = raw;
    next[0][7] += 1;
    assert_ne!(check(&next), first);
    let mut reordered = raw;
    reordered.swap(1, 2);
    assert_ne!(check(&reordered), first);

    // B6. The kernel accepts i8 weights. Check the whole representable domain
    // against signed integers, including the two values next to its endpoints.
    let signed: Vec<i8> = (i8::MIN..=i8::MAX).collect();
    let outputs = backend
        .tensor_core_split_gemv_ext12(&[Ext12M31::ONE], &signed, signed.len())
        .unwrap();
    assert_eq!(outputs.len(), 256);
    for (expected, actual) in (-128i64..=127).zip(outputs) {
        assert_eq!(actual, Ext12M31::from_i64(expected));
    }
    assert!(i8::try_from(-129i16).is_err());
    assert!(i8::try_from(128i16).is_err());
}

#[test]
fn nc12_four_product_chunks_and_acc96_high_carries() {
    let p = u128::from(M31_PRIME);
    let max = M31::new(M31_PRIME - 1);
    let product = (p - 1) * (p - 1);
    assert_eq!(MAX_U64_UNREDUCED_PRODUCTS, 4);
    assert!(u64::try_from(4 * product).is_ok());
    assert!(u64::try_from(5 * product).is_err());
    for n in [4usize, 5, 8, 9] {
        let row = [max; 9];
        let value = CpuReferenceGpuBackend.lazy_dot_m31(&row[..n], &row[..n]);
        assert_eq!(u128::from(value.value()), n as u128 * product % p);
    }

    // Start near the register boundary to check exact low/high limb states
    // and the outgoing carry with a u128 oracle, without billions of additions.
    let mut acc = Acc96 {
        hi: u32::MAX - 1,
        lo_mid: u64::MAX,
    };
    let mut exact = (u128::from(acc.hi) << 64) + u128::from(acc.lo_mid);
    for term in [1, u64::MAX, 1, u64::MAX, 10] {
        exact += u128::from(term);
        acc.accumulate_u64(term);
        if exact < (1u128 << 96) {
            assert_eq!((u128::from(acc.hi) << 64) + u128::from(acc.lo_mid), exact);
        }
        assert_eq!(u128::from(acc.reduce_m31().value()), exact % p);
    }

    // Both the outgoing carry and a nonzero low word survive this addition.
    let mut full = Acc96 {
        hi: u32::MAX,
        lo_mid: u64::MAX,
    };
    full.accumulate_u64(u64::MAX);
    let expected = ((1u128 << 96) - 1 + u128::from(u64::MAX)) % p;
    assert_eq!(u128::from(full.reduce_m31().value()), expected);
}
