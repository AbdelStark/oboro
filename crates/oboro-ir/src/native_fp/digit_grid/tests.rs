use super::*;
use crate::native_fp::bf16_dot;

#[test]
fn verifier_recovers_grids_from_authenticated_metadata() {
    for (words, unit, count) in [
        (&[0x8000][..], 0, 1),
        (&[0x0001, 0x7f7f], -133, 38),
        (&[0x7f00], 127, 1),
        (&[0x7f7f], 120, 2),
    ] {
        let grid = Bf16DigitGrid::from_words(words).unwrap();
        assert_eq!((grid.exponent(), grid.len()), (unit, count));
        assert_eq!(Bf16DigitGrid::from_descriptor(unit, count).unwrap(), grid);
    }
    for (unit, count) in [
        (i32::MIN, 1),
        (-134, 1),
        (128, 1),
        (i32::MAX, 1),
        (-133, 0),
        (-133, 39),
        (120, 3),
        (127, 2),
        (0, usize::MAX),
    ] {
        assert_eq!(
            Bf16DigitGrid::from_descriptor(unit, count),
            Err(NativeFpError::InvalidEncoding)
        );
    }
}

#[test]
fn all_finite_encodings_reconstruct_exactly_on_the_full_grid() {
    let grid = Bf16DigitGrid::from_words(&[1, 0x7f7f]).unwrap();
    assert_eq!((grid.exponent(), grid.len()), (-133, 38));
    let mut digits = vec![0; grid.len()];
    for word in 0..=u16::MAX {
        let expected = f32::from_bits(u32::from(word) << 16);
        if !expected.is_finite() {
            assert_eq!(
                grid.digits(word, &mut digits),
                Err(NativeFpError::NonFinite)
            );
            continue;
        }
        grid.digits(word, &mut digits).unwrap();
        let value: f64 = digits
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                assert!(d.unsigned_abs() <= 127);
                assert!(d == 0 || (d < 0) == expected.is_sign_negative());
                f64::from(d) * 2f64.powi(grid.exponent() + (7 * i) as i32)
            })
            .sum();
        assert_eq!(value, f64::from(expected));
    }
}

#[test]
fn reject_out_of_grid_words_before_changing_the_output() {
    let grid = Bf16DigitGrid::from_words(&[0x3f80, 0x8000, 0x4000]).unwrap();
    assert_eq!((grid.exponent(), grid.len()), (0, 1));
    let mut scratch = [37];
    for (word, err) in [
        (0x3f00, NativeFpError::InvalidEncoding),
        (0x4300, NativeFpError::InvalidEncoding),
        (0x7fc0, NativeFpError::NonFinite),
    ] {
        assert_eq!(grid.digits(word, &mut scratch), Err(err));
        assert_eq!(scratch, [37]);
    }
    assert_eq!(grid.digits(0x3f80, &mut []), Err(NativeFpError::Shape));
    assert_eq!(Bf16DigitGrid::from_words(&[]), Err(NativeFpError::Shape));
    assert_eq!(
        Bf16DigitGrid::from_words(&[0x7f80]),
        Err(NativeFpError::NonFinite)
    );
    let zeros = Bf16DigitGrid::from_words(&[0x8000, 0]).unwrap();
    assert_eq!((zeros.exponent(), zeros.len()), (0, 1));
}

#[test]
fn rounds_once_even_at_ties_and_preserves_negative_underflow() {
    let projection =
        Bf16ProjectionContractions::from_operands(&[0x3f80, 0x3b80, 0x3f81, 0x3b80], &[0x3f80; 2])
            .unwrap();
    assert_eq!(projection.output_bits, [0x3f80, 0x3f82]);
    let zeros = Bf16ProjectionContractions::from_operands(&[0x8000, 0x8001], &[1]).unwrap();
    assert_eq!(zeros.output_bits, [0, 0x8000]);
    let extreme =
        Bf16ProjectionContractions::from_operands(&[0x7f7f, 0x7f7f], &[0x7f7f, 0xff7f]).unwrap();
    assert_eq!(extreme.output_bits, [0]);
    assert!(matches!(
        Bf16ProjectionContractions::from_operands(&[0x7f7f], &[0x7f7f]),
        Err(NativeFpError::Overflow)
    ));
}

#[test]
fn ordered_contractions_match_dense_products_and_independent_bf16_oracle() {
    let mut seed = 937u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let exp = 80 + (seed >> 17) % 70;
        ((seed & (1 << 15)) | (exp << 7) | (seed & 0x7f)) as u16
    };
    for k in [1, 7, 67, 4096] {
        let w: Vec<_> = (0..3 * k).map(|_| sample()).collect();
        let x: Vec<_> = (0..k).map(|_| sample()).collect();
        let p = Bf16ProjectionContractions::from_operands(&w, &x).unwrap();
        let mut wd = vec![0; p.weight_grid.len()];
        let mut xd = vec![0; p.input_grid.len()];
        let pairs = wd.len() * xd.len();
        for (row, w) in w.chunks_exact(k).enumerate() {
            assert_eq!(p.output_bits[row], bf16_dot(w, &x).unwrap().bits);
            let mut reference = vec![0i32; pairs];
            for (&a, &b) in w.iter().zip(&x) {
                p.weight_grid.digits(a, &mut wd).unwrap();
                p.input_grid.digits(b, &mut xd).unwrap();
                for (i, &u) in wd.iter().enumerate() {
                    for (j, &v) in xd.iter().enumerate() {
                        reference[i * xd.len() + j] += i32::from(u) * i32::from(v);
                    }
                }
            }
            assert_eq!(p.sums[row * pairs..(row + 1) * pairs], reference);
        }
        Bf16ProjectionContractions::verify_outputs(
            p.weight_grid,
            p.input_grid,
            k,
            3,
            &p.sums,
            &p.output_bits,
        )
        .unwrap();
    }
}

#[test]
fn check_signed_claims_before_recombination() {
    let g = Bf16DigitGrid::from_words(&[0x3f80]).unwrap();
    let check = |k, rows, sums: &[i32], outputs: &[u16]| {
        Bf16ProjectionContractions::verify_outputs(g, g, k, rows, sums, outputs)
    };
    for value in [127 * 127 + 1, -(127 * 127) - 1, i32::MIN] {
        assert_eq!(check(1, 1, &[value], &[0]), Err(NativeFpError::Bound));
    }
    assert_eq!(check(1, 1, &[1], &[0]), Err(NativeFpError::ClaimMismatch));
    for (k, rows) in [(0, 1), (MAX_NATIVE_DOT_LEN + 1, 1), (1, usize::MAX), (1, 0)] {
        assert_eq!(check(k, rows, &[1], &[0]), Err(NativeFpError::Shape));
    }
    assert_eq!(check(1, 1, &[1, 2], &[0]), Err(NativeFpError::Shape));
    assert_eq!(check(1, 1, &[1], &[]), Err(NativeFpError::Shape));
}

#[test]
fn diagonals_round_midpoints_sticky_and_signed_subnormals_once() {
    // BF16 1, 2^-8, 2^-24 on a finite grid wider than one plane.
    let weight = [0x3f80, 0x3b80, 0x3380];
    for (x, expected) in [
        ([0x3f80, 0x3f80, 0], 0x3f80),
        ([0x3f80, 0x3f80, 0x3f80], 0x3f81),
        ([0x3f80, 0x4040, 0], 0x3f82),
    ] {
        let claim = Bf16ProjectionContractions::from_operands(&weight, &x).unwrap();
        let diagonals = claim.diagonals().unwrap();
        assert_eq!(claim.output_bits, [expected]);
        Bf16ProjectionContractions::verify_diagonal_outputs(
            claim.weight_grid,
            claim.input_grid,
            3,
            1,
            &diagonals,
            &[expected],
        )
        .unwrap();
        assert!(Bf16ProjectionContractions::verify_diagonal_outputs(
            claim.weight_grid,
            claim.input_grid,
            3,
            1,
            &diagonals,
            &[expected ^ 1]
        )
        .is_err());
        assert_eq!(
            Bf16ProjectionContractions::diagonal_outputs(
                claim.weight_grid,
                claim.input_grid,
                3,
                1,
                &diagonals
            ),
            Ok(vec![expected])
        );
    }
    // Derivation keeps the bounds and shapes of the check.
    let one = Bf16DigitGrid::from_words(&[0x3f80]).unwrap();
    let derive = |k, rows, diagonals: &[i32]| {
        Bf16ProjectionContractions::diagonal_outputs(one, one, k, rows, diagonals)
    };
    assert_eq!(
        derive(1, 1, &[2 * 127 * 127 + 1]),
        Err(NativeFpError::Bound)
    );
    assert_eq!(derive(1, 2, &[1]), Err(NativeFpError::Shape));
    assert_eq!(derive(0, 1, &[1]), Err(NativeFpError::Shape));
    assert_eq!(derive(1, 2, &[1, -1]), Ok(vec![0x3f80, 0xbf80]));
    let tiny = Bf16ProjectionContractions::from_operands(&[0x8001], &[0x3f00]).unwrap();
    assert_eq!(tiny.output_bits, [0x8000]);
    let check = |n, word| {
        Bf16ProjectionContractions::verify_diagonal_outputs(
            tiny.weight_grid,
            tiny.input_grid,
            1,
            1,
            &[n],
            &[word],
        )
    };
    check(-1, 0x8000).unwrap();
    check(0, 0).unwrap();
    assert!(check(0, 0x8000).is_err());
    for n in [-2 * 127 * 127 - 1, 2 * 127 * 127 + 1, i32::MIN] {
        assert_eq!(check(n, 0), Err(NativeFpError::Bound));
    }
}

#[test]
fn a_short_row_added_once_rounds_like_its_separate_diagonals() {
    // Neighbours that cancel, a tie that only the lowest diagonal breaks, both
    // extremes of every diagonal, then rows from a fixed generator.
    let bound = 2 * 16_384 * DIGIT_MAX * DIGIT_MAX;
    let mut rows = vec![
        vec![128, -1],
        vec![1, 0, 0, 0, 192],
        vec![-1, 0, 0, 0, 192],
        vec![bound; 14],
        vec![-bound; 14],
        vec![0; 14],
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..2_000 {
        let mut row = vec![0; 1 + i % 14];
        for n in &mut row {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            // Mostly small digits, so that high diagonals often cancel exactly.
            let span = if state >> 60 == 0 { bound } else { 3 };
            *n = ((state >> 20) as i32).rem_euclid(2 * span + 1) - span;
        }
        rows.push(row);
    }
    // Exercise the 192-bit (15..=23) and ExactDot (>=24) paths including exact cancellation,
    // lowest-diagonal sticky bits, and i32::MIN/MAX extremes.
    for w in [15usize, 16, 19, 22, 23, 24] {
        rows.push(vec![bound; w]);
        rows.push(vec![-bound; w]);
        rows.push(vec![0; w]);
        let mut sticky_pos = vec![0; w];
        sticky_pos[0] = 1;
        sticky_pos[w - 1] = 192;
        rows.push(sticky_pos);
        let mut sticky_neg = vec![0; w];
        sticky_neg[0] = -1;
        sticky_neg[w - 1] = 192;
        rows.push(sticky_neg);
        let mut cancel = vec![0; w];
        cancel[12] = -128;
        cancel[13] = 1;
        rows.push(cancel);
        for _ in 0..40 {
            let mut row = vec![0; w];
            for n in &mut row {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let span = if state >> 60 == 0 { bound } else { 3 };
                *n = ((state >> 20) as i32).rem_euclid(2 * span + 1) - span;
            }
            rows.push(row);
        }
    }
    // The i64 (5) and 192-bit (23) folds hold even at the i32 extremes.
    rows.extend([
        vec![i32::MIN; 5],
        vec![i32::MAX; 5],
        vec![i32::MIN, i32::MAX, 0, i32::MIN, 1],
        vec![i32::MIN; 23],
        vec![i32::MAX; 23],
    ]);
    for row in &rows {
        for exponent in [-266, -141, -7, 60] {
            let mut separate = ExactDot::default();
            for (s, &n) in row.iter().enumerate() {
                separate
                    .add(i128::from(n), exponent + DIGIT_BITS * s as i32)
                    .unwrap();
            }
            assert_eq!(
                round_diagonals(row, exponent),
                separate.round_bf16(),
                "{row:?} at 2^{exponent}"
            );
        }
    }
}

#[test]
fn diagonal_rows_bounds_check_handles_all_i32_extremes_and_width_tiers() {
    for (dw, dx) in [(3usize, 3usize), (5, 5), (8, 8), (12, 12), (13, 13)] {
        let wg = Bf16DigitGrid::from_descriptor(-64, dw).unwrap();
        let xg = Bf16DigitGrid::from_descriptor(-64, dx).unwrap();
        let k = 16_384usize;
        let bound = 2 * k as i32 * DIGIT_MAX * DIGIT_MAX;
        let width = dw + dx - 1;
        let mut valid = vec![0i32; width];
        valid[0] = bound;
        valid[width - 1] = -bound;
        let out = Bf16ProjectionContractions::diagonal_outputs(wg, xg, k, 1, &valid).unwrap();
        Bf16ProjectionContractions::verify_diagonal_outputs(wg, xg, k, 1, &valid, &out).unwrap();
        for bad in [i32::MIN, -bound - 1, bound + 1, i32::MAX] {
            let mut row = valid.clone();
            row[width / 2] = bad;
            assert_eq!(
                Bf16ProjectionContractions::diagonal_outputs(wg, xg, k, 1, &row),
                Err(NativeFpError::Bound),
                "width={width} bad={bad}"
            );
        }
    }
}

#[test]
fn from_words_fast_path_matches_reference_decode_across_all_edge_cases() {
    fn ref_from_words(words: &[u16]) -> Result<Bf16DigitGrid, NativeFpError> {
        if words.is_empty() {
            return Err(NativeFpError::Shape);
        }
        let mut lowest = i32::MAX;
        let mut highest = i32::MIN;
        for &raw in words {
            let (significand, biased) = decode(raw)?;
            let magnitude = significand.unsigned_abs() as u32;
            if magnitude != 0 {
                let unit = i32::from(biased) - 134;
                lowest = lowest.min(unit + magnitude.trailing_zeros() as i32);
                highest = highest.max(unit + magnitude.ilog2() as i32);
            }
        }
        if lowest == i32::MAX {
            return Bf16DigitGrid::from_descriptor(0, 1);
        }
        Bf16DigitGrid::from_descriptor(lowest, (1 + (highest - lowest) / DIGIT_BITS) as usize)
    }

    assert_eq!(Bf16DigitGrid::from_words(&[]), Err(NativeFpError::Shape));
    // Every single one of the 65,536 u16 bit patterns individually.
    for raw in 0..=u16::MAX {
        assert_eq!(
            Bf16DigitGrid::from_words(&[raw]),
            ref_from_words(&[raw]),
            "raw={raw:#06x}"
        );
    }
    // Critical subnormal/normal cross-boundary and high-exponent pairs.
    let edge_cases: &[&[u16]] = &[
        &[0x0000, 0x8000],
        &[0x0002, 0x0081],
        &[0x0040, 0x0081],
        &[0x0040, 0x0101],
        &[0x0001, 0x7f7f],
        &[0x7f00, 0x7f7f],
        &[0x7f00, 0x7e81],
        &[0x3f80, 0x4001],
        &[0xbf80, 0x4301, 0x8000],
        &[0x0080, 0x0381],
        &[0x0000, 0x7f80, 0x3f80],
        &[0x3f80, 0xffff],
    ];
    for &case in edge_cases {
        assert_eq!(
            Bf16DigitGrid::from_words(case),
            ref_from_words(case),
            "case={case:x?}"
        );
    }
    // Every nonfinite word mixed with valid words must fail with NonFinite.
    for nonfin in (0x7f80u16..=0x7fff).chain(0xff80u16..=0xffff) {
        assert_eq!(
            Bf16DigitGrid::from_words(&[0x3f80, nonfin, 0x0001]),
            Err(NativeFpError::NonFinite)
        );
    }
    // Seeded random vectors across varied lengths and exponent spans.
    let mut state = 0x517c_c1b7_2722_0a95u64;
    for len in 1..=128usize {
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let mut w = (state >> 48) as u16;
            if (w & 0x7f80) == 0x7f80 {
                w &= !0x0080;
            }
            row.push(w);
        }
        assert_eq!(Bf16DigitGrid::from_words(&row), ref_from_words(&row));
    }
}

#[test]
fn digit_planes_match_checked_pairs_for_every_bf16_word() {
    for exponent in -133..=-127 {
        let count = (1 + (127 - exponent) / 7) as usize;
        let grid = Bf16DigitGrid::from_descriptor(exponent, count).unwrap();
        let words: Vec<_> = (0..=u16::MAX)
            .filter(|&word| grid.digit_pair(word).is_ok())
            .collect();
        for words in words.chunks(MAX_NATIVE_DOT_LEN - 3) {
            let stride = words.len().next_power_of_two();
            let mut expected = vec![128u8; (count + 1) * stride];
            expected[count * stride..].fill(1);
            for (i, &word) in words.iter().enumerate() {
                let (plane, low, high) = grid.digit_pair(word).unwrap();
                expected[plane * stride + i] = (128 + i16::from(low)) as u8;
                if high != 0 {
                    expected[(plane + 1) * stride + i] = (128 + i16::from(high)) as u8;
                }
            }
            let actual = Bf16DigitGrid::pack_lanes(&[words], &[grid], words.len()).unwrap();
            assert!(actual == expected, "grid exponent {exponent}");
        }
        for word in (0x7f80..=0x7fff).chain(0xff80..=0xffff) {
            assert!(Bf16DigitGrid::pack_lanes(&[&[word]], &[grid], 1).is_err());
        }
    }
    let top = Bf16DigitGrid::from_descriptor(127, 1).unwrap();
    assert!(Bf16DigitGrid::pack_lanes(&[&[0]], &[], 1).is_err());
    assert!(Bf16DigitGrid::pack_lanes(&[&[0]], &[top], 2).is_err());
    assert!(Bf16DigitGrid::pack_lanes(&[], &[], MAX_NATIVE_DOT_LEN + 1).is_err());
    assert_eq!(
        Bf16DigitGrid::pack_lanes(&[&[0x7f00, 0xff00]], &[top], 2).unwrap(),
        [129, 127, 1, 1]
    );
    for word in [0x0001, 0x3f80, 0x7f01] {
        assert!(Bf16DigitGrid::pack_lanes(&[&[word]], &[top], 1).is_err());
    }
}
