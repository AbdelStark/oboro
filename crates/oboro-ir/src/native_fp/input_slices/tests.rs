use super::*;
use crate::native_fp::{bf16_dot, Bf16ProjectionContractions};

// Use the reference splitter for the weight matrix. These products are
// independent of the verifier's reported-claim and endpoint checks.
fn product(plan: &InputSlices, grid: Bf16DigitGrid, weights: &[u16], k: usize) -> Vec<i32> {
    let mut claims = Vec::new();
    for row in weights.chunks_exact(k) {
        for lanes in plan.groups() {
            let mut s = 0i64;
            for (j, &word) in row.iter().enumerate() {
                for (i, w) in grid.nonzero_digits(word).unwrap() {
                    s += i64::from(w) * i64::from(lanes[i * k + j]);
                }
            }
            claims.push(i32::try_from(s).unwrap());
        }
    }
    claims
}

#[test]
fn plane_norms_match_checked_digits_for_every_bf16_word() {
    for (i, e) in [-133, -132, -91, -62, -23, -8, 0, 78]
        .into_iter()
        .enumerate()
    {
        let grid = Bf16DigitGrid::from_descriptor(e, i + 1).unwrap();
        for word in 0..=u16::MAX {
            let expected = grid.nonzero_digits(word).map(|digits| {
                let mut norms = vec![PlaneNorm::default(); grid.len()];
                for (p, digit) in digits {
                    let max = digit.unsigned_abs();
                    let one = u32::from(max);
                    norms[p] = PlaneNorm {
                        max,
                        one,
                        squared: one * one,
                    };
                }
                norms
            });
            assert_eq!(
                PlaneNorm::from_tile(grid, &[word], 1),
                expected,
                "{grid:?} {word:04x}"
            );
        }
    }
}

#[test]
fn plane_norms_take_independent_row_maxima_at_full_width() {
    let grid = Bf16DigitGrid::from_descriptor(-7, 2).unwrap();
    let k = MAX_NATIVE_DOT_LEN;
    let mut tile = vec![0xbfff; 2 * k]; // magnitudes [127, 1]
    tile[k..].fill(0x42ff); // magnitudes [64, 127]
    let top = PlaneNorm {
        max: 127,
        one: 127 * k as u32,
        squared: 127 * 127 * k as u32,
    };
    assert_eq!(PlaneNorm::from_tile(grid, &tile, k).unwrap(), [top; 2]);
    for (word, error) in [
        (0x7f80, NativeFpError::NonFinite),
        (0x4380, NativeFpError::InvalidEncoding),
        (0x0001, NativeFpError::InvalidEncoding),
    ] {
        tile[2 * k - 1] = word;
        assert_eq!(PlaneNorm::from_tile(grid, &tile, k), Err(error));
    }
}

#[test]
fn norm_square_root_is_exact_at_both_sides_of_squares() {
    for s in [
        1,
        2,
        3,
        7,
        15,
        127,
        254,
        1 << 31,
        (1u128 << 60) - 1,
        (1 << 63) + 5,
    ] {
        assert_eq!(floor_sqrt(s * s - 1), s - 1);
        assert_eq!(floor_sqrt(s * s), s);
        assert_eq!(floor_sqrt(s * s + 1), s);
    }
    assert_eq!(floor_sqrt(u128::MAX), u128::from(u64::MAX));
}

#[test]
fn cut_ties_are_symmetric_and_keep_an_exact_remainder() {
    for m in 1..=40 {
        let half = 1i128 << (m - 1);
        for (x, q) in [
            (1, 0),
            (3, 2),
            (5, 2),
            (7, 4),
            (-1, 0),
            (-3, -2),
            (-5, -2),
            (-7, -4),
        ] {
            let v = x * half;
            assert_eq!(split(v, m), (q, v - (q << m)));
            assert_eq!(split(v, 0), (v, 0));
        }
    }
}

#[test]
fn exact_slices_recover_subnormals_negative_zero_and_midpoints() {
    for (w, x) in [
        (vec![1, 0, 0x8001, 0, 3, 0, 0x8003, 0], vec![0x3f00, 0x8000]),
        (
            vec![
                0x3f80, 0x3b80, 0xbf80, 0xbb80, 0x3f81, 0x3b80, 0x3f80, 0xbf80,
            ],
            vec![0x3f80; 2],
        ),
        (vec![0x7f7f, 0xff7f, 0x7e80, 0x7f00], vec![0x0080, 0x0080]),
    ] {
        let reference = Bf16ProjectionContractions::from_operands(&w, &x).unwrap();
        let grid = reference.weight_grid;
        let norms = PlaneNorm::from_tile(grid, &w, 2).unwrap();
        let plan = InputSlices::new(grid, &norms, &x, 0, &[7; 8]).unwrap();
        let claims = product(&plan, grid, &w, 2);
        let outputs = plan.unverified_outputs(w.len() / 2, &claims).unwrap();
        assert_eq!(outputs, reference.output_bits);
        for (row, word) in w.chunks_exact(2).zip(outputs) {
            assert_eq!(word, bf16_dot(row, &x).unwrap().bits);
        }
    }
}

#[test]
fn nonzero_tail_must_decide_both_endpoints_including_zero_sign() {
    // At activation scale 2^-10, 1024 + 1 survives a two-bit cut:
    // both 1024 - 1 and 1024 + 1 round to 1.0.
    let x = [0x3f80, 0x3a80];
    let w = [0x3f80, 0x3f80];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, 2).unwrap();
    let plan = InputSlices::new(grid, &norms, &x, 2, &[10]).unwrap();
    assert!(matches!(
        plan.rounding,
        Rounding::Balanced { tail_bound: 1, .. }
    ));
    assert_eq!(plan.unverified_outputs(1, &[256]).unwrap(), [0x3f80]);
    // The true dot is 1029. The lower endpoint straddles the midpoint at 1028.
    let extra = PlaneNorm::from_tile(grid, &[0x3f80; 3], 3).unwrap();
    let ambiguous = InputSlices::new(grid, &extra, &[0x3f80, 0x3b80, 0x3a80], 2, &[10]).unwrap();
    assert_eq!(
        ambiguous.unverified_outputs(1, &[257]),
        Err(NativeFpError::EnclosureMismatch)
    );
    // A permitted center equal to zero still cannot obscure a negative residual.
    let z = [1, 1];
    let norms = PlaneNorm::from_tile(Bf16DigitGrid::from_words(&z).unwrap(), &z, 2).unwrap();
    let plan =
        InputSlices::new(Bf16DigitGrid::from_words(&z).unwrap(), &norms, &x, 2, &[10]).unwrap();
    assert_eq!(
        plan.unverified_outputs(1, &[0]),
        Err(NativeFpError::EnclosureMismatch)
    );
}

#[test]
fn rejects_partial_quotients_bad_widths_and_unfaithful_reports() {
    let w = [0x3fff; 4];
    let x = [0x3f80, 0x3a80, 0x3f80, 0x3f80];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, 4).unwrap();
    for widths in [&[][..], &[1], &[17], &[2], &[8; 9], &[16; 8]] {
        assert!(InputSlices::new(grid, &norms, &x, 0, widths).is_err());
    }
    assert!(InputSlices::new(grid, &norms, &x, 41, &[8]).is_err());
    assert!(InputSlices::new(grid, &[], &x, 0, &[10, 12]).is_err());
    let mut bad = norms.clone();
    bad[0].squared = u32::MAX;
    assert!(InputSlices::new(grid, &bad, &x, 0, &[10, 12]).is_err());
    let plan = InputSlices::new(grid, &norms, &x, 0, &[10, 12]).unwrap();
    assert!(plan.unverified_outputs(0, &[]).is_err());
    assert!(plan.unverified_outputs(1, &[0]).is_err());
    assert!(plan.unverified_outputs(1, &[0, i32::MIN]).is_err());
    assert!(plan.unverified_outputs(1, &[i32::MAX, 0]).is_err());
}

fn pow2(bit: i32) -> u16 {
    u16::try_from(bit + 127).unwrap() << 7
}

#[test]
fn honest_but_unsupported_tile_never_discards_unproved_low_bits() {
    // RFC-0021 completeness example. Even though both grids fit, no
    // cut and eight-width schedule can cover this exact finite tile.
    let x: Vec<_> = (0..7)
        .chain(49..56)
        .flat_map(|j| std::iter::repeat(0x8000 | pow2(j - 55)).take(1024))
        .collect();
    let k = x.len();
    let mut w = vec![0; 9 * k];
    for (i, row) in w.chunks_exact_mut(k).take(8).enumerate() {
        // 127 times 2^(7i-55) has significand 254.
        row.fill(pow2(7 * i as i32 - 49) | 126);
    }
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    assert_eq!(grid, Bf16DigitGrid::from_descriptor(-55, 8).unwrap());
    assert_eq!(grid, Bf16DigitGrid::from_words(&x).unwrap());
    let norms = PlaneNorm::from_tile(grid, &w, k).unwrap();
    let mut widths = [13; 8];
    widths[7] = 14;
    assert!(matches!(
        InputSlices::new(grid, &norms, &x, 0, &widths),
        Err(NativeFpError::Bound)
    ));
    let plan = InputSlices::new(grid, &norms, &x, 39, &[11; 6]).unwrap();
    assert!(matches!(plan.rounding,Rounding::Balanced{tail_bound,..} if tail_bound>0));
    assert_eq!(
        plan.unverified_outputs(1, &[0; 6]),
        Err(NativeFpError::EnclosureMismatch)
    );
    let full = InputSlices::diagonals(grid, &x).unwrap();
    assert_eq!(full.groups().len(), 15);
    let claims = product(&full, grid, &w, k);
    let outputs = full.unverified_outputs(9, &claims).unwrap();
    for (row, &y) in w.chunks_exact(k).zip(&outputs) {
        assert_eq!(bf16_dot(row, &x).unwrap().bits, y);
    }
    assert_eq!(outputs.last(), Some(&0));
}

#[test]
fn both_sides_count_towards_an_integer_identity() {
    // Every one of these 13 bit positions appears 1024 times. A single
    // group fits HALF_M31 in isolation but its signed residual would not.
    let x: Vec<_> = (0..13)
        .flat_map(|b| std::iter::repeat(0x8000 | pow2(b)).take(1024))
        .collect();
    let w = vec![0x42fe; x.len()];
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    let norms = PlaneNorm::from_tile(grid, &w, x.len()).unwrap();
    let one = InputSlices::new(grid, &norms, &x, 0, &[13]).unwrap();
    let sums = product(&one, grid, &w, x.len());
    assert_eq!(sums, [-1_065_223_168]);
    check_integer_span(i128::from(sums[0]).abs()).unwrap();
    assert_eq!(one.unverified_outputs(1, &sums), Err(NativeFpError::Bound));
    let two = InputSlices::new(grid, &norms, &x, 0, &[7, 7]).unwrap();
    let exact = two
        .unverified_outputs(1, &product(&two, grid, &w, x.len()))
        .unwrap();
    assert_eq!(exact, [bf16_dot(&w, &x).unwrap().bits]);
}

#[test]
fn signed_reports_are_widened_before_their_magnitude_is_checked() {
    let grid = Bf16DigitGrid::from_words(&[0x3f80]).unwrap();
    let norms = PlaneNorm::from_tile(grid, &[0x3f80], 1).unwrap();
    let one = InputSlices::new(grid, &norms, &[0x3f80], 0, &[2]).unwrap();
    assert_eq!(one.unverified_outputs(1, &[1]).unwrap(), [0x3f80]);
    for v in [i32::MIN, i32::MAX, -i32::MAX, 1 - i32::MAX, 2] {
        assert_eq!(one.unverified_outputs(1, &[v]), Err(NativeFpError::Bound));
    }
}

#[test]
fn all_accepted_intervals_match_independent_dots() {
    let mut state = 0x63ac_07deu32;
    let mut operand = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let exponent = 119 + ((state >> 8) % 16) as u16;
        (exponent << 7) | (state as u16 & 0x807f)
    };
    let mut accepted = 0;
    let mut ambiguous = 0;
    for k in [1, 3, 7, 17, 33, 127] {
        let w: Vec<_> = (0..k * 5).map(|_| operand()).collect();
        let grid = Bf16DigitGrid::from_words(&w).unwrap();
        let norms = PlaneNorm::from_tile(grid, &w, k).unwrap();
        for _ in 0..8 {
            let input: Vec<_> = (0..k).map(|_| operand()).collect();
            let expected: Vec<_> = w
                .chunks_exact(k)
                .map(|row| bf16_dot(row, &input).unwrap().bits)
                .collect();
            compare_proposal(grid, &norms, &input, 5);
            for cut in [0, 1, 7, 15, 20, 30, 40] {
                let plan = InputSlices::new(grid, &norms, &input, cut, &[7; 8]).unwrap();
                let sums = product(&plan, grid, &w, k);
                match plan.unverified_outputs(5, &sums) {
                    Ok(actual) => {
                        assert_eq!(actual, expected);
                        accepted += 1;
                    }
                    Err(NativeFpError::EnclosureMismatch) => {
                        assert_ne!(cut, 0);
                        ambiguous += 1;
                    }
                    Err(e) => panic!("unexpected error {e:?}"),
                }
            }
        }
    }
    assert!(accepted > 48 && ambiguous > 0);
}

#[test]
fn no_schedule_requests_complete_diagonals_before_the_first_contraction() {
    // All eight planes attain their maximum norm, on distinct rows.
    let k = 16_384;
    let mut weights = vec![0u16; k * 8];
    for (i, row) in weights.chunks_exact_mut(k).enumerate() {
        // 127 * 2^(7i-55) has significand 254 and exponent 7i-49.
        row.fill(pow2(7 * i as i32 - 49) | 126);
    }
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    let norms = PlaneNorm::from_tile(grid, &weights, k).unwrap();
    assert_eq!(norms.len(), 8);
    assert!(norms.iter().all(|n| n.one == 127 * k as u32));
    let mut x = vec![0xbf80; k];
    x[0] = 0x8000 | pow2(-55);
    assert!(SliceSchedule::suggest(grid, &norms, &x, 8)
        .unwrap()
        .is_none());
    let full = compare_proposal(grid, &norms, &x, 8);
    let sums = product(&full, grid, &weights, k);
    let output = full.unverified_outputs(8, &sums).unwrap();
    for (row, &y) in weights.chunks_exact(k).zip(&output) {
        assert_eq!(y, bf16_dot(row, &x).unwrap().bits);
    }
}

// Preserve the original scalar algorithm as an oracle for the factors
// and all three contributions to the public integer bounds.
#[test]
fn signed_digits_and_bounds_match_the_wide_splitter() {
    // All eight weight planes have nonzero norms. Exercise both signs,
    // a 105-bit product and a tail whose squared norm needs over 64 bits.
    let mut input = vec![0, 0x8000, pow2(-55)];
    for j in [0, 1, 7, 16, 23, 31, 39, 48, 55] {
        let v = pow2(j - 55);
        input.extend([v, v | 0x8000]);
    }
    input.extend([0x3fff, 0xbfff]);
    let k = input.len();
    let mut weights = vec![0; k];
    for (i, w) in weights.iter_mut().take(8).enumerate() {
        *w = pow2(7 * i as i32 - 49) | 126;
    }
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    let norms = PlaneNorm::from_tile(grid, &weights, k).unwrap();
    let (a, x) = checked_inputs(grid, &norms, &input).unwrap();
    assert_eq!((grid.len(), a.len()), (8, 8));
    for rows in [1, MAX_ROWS] {
        compare_proposal(grid, &norms, &input, rows);
    }
    compare_proposal(grid, &norms, &vec![0x8000; k], 1);
    for cut in 0u8..=40 {
        for first in 2u8..=16 {
            // The final sign needs one extra bit. Respect the limit
            // on the start of the last group, even for an uneven split.
            let mut widths = vec![first];
            let mut offset = cut + first;
            while offset < 90 {
                let bits = (90 - offset).clamp(2, 16);
                widths.push(bits);
                offset += bits;
            }
            widths.push(16);
            let plan = InputSlices::new(grid, &norms, &input, cut, &widths).unwrap();
            let mut bounds = vec![0i128; widths.len()];
            let mut tail_bound = 0i128;
            for (i, &weight) in norms.iter().enumerate() {
                let mut tail = Norm::default();
                let mut refs = vec![Norm::default(); widths.len()];
                for (j, &v) in x.iter().enumerate() {
                    let (mut h, r) = split(v << (7 * i), cut);
                    tail.add(r);
                    for (g, &bits) in widths.iter().enumerate() {
                        let d = balanced_digit(h, bits);
                        assert_eq!(i128::from(plan.digits[g * plan.stride + i * k + j]), d);
                        refs[g].add(d);
                        h = (h - d) >> bits;
                    }
                    assert_eq!(h, 0);
                }
                tail_bound += weight.dot_bound(tail) as i128;
                for (sum, terms) in bounds.iter_mut().zip(refs) {
                    *sum += weight.dot_bound(terms) as i128;
                }
            }
            let Rounding::Balanced {
                bounds: actual,
                tail_bound: residual,
                ..
            } = plan.rounding
            else {
                panic!("unexpected diagonal mode")
            };
            assert_eq!(actual, bounds);
            assert_eq!(residual, tail_bound);
        }
    }
}

// Compare every digit and bound before contracting. Identical rounded
// outputs alone would miss an understated residual or a shifted carry.
fn compare_proposal(
    grid: Bf16DigitGrid,
    norms: &[PlaneNorm],
    x: &[u16],
    rows: usize,
) -> InputSlices {
    let (schedule, actual) = SliceSchedule::suggest_with_plan(grid, norms, x, rows).unwrap();
    assert_eq!(
        schedule,
        SliceSchedule::suggest(grid, norms, x, rows).unwrap()
    );
    let verifier = match schedule {
        Some(s) => InputSlices::new(grid, norms, x, s.cut, &s.widths),
        None => InputSlices::diagonals(grid, x),
    }
    .unwrap();
    assert_eq!(actual.stride, verifier.stride);
    assert_eq!(actual.rounding, verifier.rounding);
    assert_eq!(actual.digits, verifier.digits);
    actual
}
