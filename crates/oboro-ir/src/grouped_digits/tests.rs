use super::*;
use oboro_core::{ErrorCode, OboroErrorCode};

#[test]
fn canonical_digits_match_both_integer_domains() {
    use DigitGrouping::{Grouped2, Grouped4};
    for (group, value, expected) in [
        (Grouped2, -65_536, &[0i16, -256][..]),
        (Grouped2, -257, &[255, -2]),
        (Grouped2, -1, &[255, -1]),
        (Grouped2, 0, &[0, 0]),
        (Grouped2, 65_535, &[255, 255]),
        (Grouped4, i32::MIN, &[0, 0, 0, -128]),
        (Grouped4, -257, &[255, 254, 255, -1]),
        (Grouped4, -1, &[255, 255, 255, -1]),
        (Grouped4, 0, &[0, 0, 0, 0]),
        (Grouped4, i32::MAX, &[255, 255, 255, 127]),
    ] {
        let digits = group.decompose(value).unwrap();
        assert_eq!(digits.as_slice(), expected);
        group.verify_digits(value, expected).unwrap();
    }
    for value in [-65_537, 65_536] {
        assert_eq!(
            Grouped2.decompose(value).unwrap_err().code(),
            ErrorCode::IR_012
        );
    }
    for (group, digits) in [
        (Grouped2, &[-1i16, 0][..]),
        (Grouped2, &[256, 0]),
        (Grouped2, &[0, -257]),
        (Grouped2, &[0, 256]),
        (Grouped4, &[0, 0, -1, 0]),
        (Grouped4, &[0, 0, 256, 0]),
        (Grouped4, &[0, 0, 0, 128]),
        (Grouped4, &[0, 0, 0, -129]),
    ] {
        assert_eq!(
            group.verify_digits(0, digits).unwrap_err().code(),
            ErrorCode::IR_012
        );
    }
    assert_eq!(
        Grouped4.verify_digits(1, &[0; 4]).unwrap_err().code(),
        ErrorCode::IR_013
    );
    assert_eq!(
        Grouped2.verify_digits(1, &[1, 0, 0, 0]).unwrap_err().code(),
        ErrorCode::IR_015
    );
}

#[test]
fn model_widths_match_independent_integer_dots_in_one_weight_traversal() {
    use DigitGrouping::{Grouped2, Grouped4};
    let widths: &[usize] = if cfg!(miri) {
        &[17]
    } else {
        &[4096, 5120, 8192, 14336, 16384]
    };
    for &k in widths {
        for group in [Grouped2, Grouped4] {
            let inputs: &[i32] = match group {
                Grouped2 => &[-65_536, -513, -1, 0, 128, 65_535],
                Grouped4 => &[i32::MIN, -257, -1, 0, 0x0182_7364, i32::MAX],
            };
            let activations: Vec<_> = inputs.iter().copied().cycle().take(k).collect();
            let weights: Vec<_> = [-128, 9, 0, -7, 127].into_iter().cycle().take(k).collect();
            let mut reads = 0;
            let sums = group
                .contract(
                    &activations,
                    weights.iter().copied().inspect(|_| reads += 1),
                )
                .unwrap();
            assert_eq!(reads, k);
            let full_dot: i128 = activations
                .iter()
                .zip(&weights)
                .map(|(&x, &w)| i128::from(x) * i128::from(w))
                .sum();
            assert_eq!(sums.recombine(), full_dot);

            // Independent oracle uses the binary representation of x and
            // computes each digit reduction separately.
            for (g, &actual) in sums.as_slice().iter().enumerate() {
                let mut expected = 0i64;
                for (&x, &w) in activations.iter().zip(&weights) {
                    let shifted = x >> (8 * g);
                    let digit = if g + 1 == sums.as_slice().len() {
                        shifted
                    } else {
                        shifted & 255
                    };
                    expected += i64::from(digit) * i64::from(w);
                }
                assert_eq!(actual, expected);
                ContractionLimbs::from_integer(k, expected)
                    .unwrap()
                    .verify_integer(k, actual)
                    .unwrap();
            }
        }
    }
}

#[test]
fn wide_honest_results_and_geometry_are_checked_before_field_reduction() {
    use DigitGrouping::{Grouped2, Grouped4};
    let k = if cfg!(miri) { 4 } else { 4096 };
    let act = vec![128; k];
    let sums = Grouped2
        .contract(&act, std::iter::repeat(1).take(k))
        .unwrap();
    assert_eq!(sums.as_slice(), &[128 * k as i64, 0]);
    let wide = Grouped4
        .contract(&[i32::MIN, i32::MIN], [-128, -128])
        .unwrap();
    assert_eq!(wide.recombine(), 1i128 << 39);
    assert_eq!(
        Grouped4.contract(&[i32::MAX], [1]).unwrap().recombine(),
        i128::from(i32::MAX)
    );
    let err = Grouped2.contract(&[1, 2], [1]).unwrap_err();
    assert_eq!(err.code(), ErrorCode::IR_015);
    assert_eq!(
        Grouped2.contract(&[1], [1, 2]).unwrap_err().code(),
        ErrorCode::IR_015
    );
    assert_eq!(
        Grouped2.contract(&[], []).unwrap_err().code(),
        ErrorCode::IR_015
    );
    let mut reads = 0;
    let err = Grouped2
        .contract(&vec![0; 32_768], std::iter::once(1).inspect(|_| reads += 1))
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::IR_014);
    assert_eq!(reads, 0);
}

#[test]
fn private_host_digits_and_sums_have_redacted_debug() {
    let digits = DigitGrouping::Grouped2.decompose(55_555).unwrap();
    let sums = DigitGrouping::Grouped2.contract(&[55_555], [-11]).unwrap();
    for report in [
        format!("{digits:?}"),
        format!("{digits:#?}"),
        format!("{sums:?}"),
        format!("{sums:#?}"),
    ] {
        assert!(report.contains("<redacted:"));
        assert!(!report.contains("217"));
        assert!(!report.contains("-2387"));
    }
}
