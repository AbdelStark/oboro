use super::*;
use oboro_core::{Ext12M31, Ext16M31};

// Expand the Boolean cube in numeric order by appending one MSB-first bit
// at a time. This oracle has no shifts, offsets or carry-state recurrence.
fn weights<F: ExtensionField>(point: &[F]) -> Vec<F> {
    let mut weights = vec![F::ONE];
    for &r in point {
        weights = weights
            .into_iter()
            .flat_map(|w| [w * (F::ONE - r), w * r])
            .collect();
    }
    weights
}

fn check_all_windows<F: ExtensionField>(generator: F) {
    for bits in 0..=4 {
        let z: Vec<_> = (0..bits).map(|i| generator + F::from_i64(i + 2)).collect();
        let source = weights(&z);
        for free in 0..=bits {
            let q: Vec<_> = (0..free)
                .map(|i| -generator + F::from_i64(2 * i + 7))
                .collect();
            let checked = weights(&q);
            for (offset, window) in source.windows(checked.len()).enumerate() {
                let expected = window
                    .iter()
                    .zip(&checked)
                    .fold(F::ZERO, |s, (&a, &b)| s + a * b);
                assert_eq!(shifted_eq(&z, offset, &q).unwrap(), expected);
            }
            assert!(shifted_eq(&z, source.len() - checked.len() + 1, &q).is_err());
        }
    }
}

#[test]
fn two_carries_match_independent_multilinear_expansion_on_every_small_window() {
    check_all_windows(Ext12M31::W);
    check_all_windows(Ext16M31::Z);
}

type F = Ext12M31;

fn bool_point(bits: usize, index: usize) -> Vec<F> {
    (0..bits)
        .rev()
        .map(|bit| F::from_i64(((index >> bit) & 1) as i64))
        .collect()
}

#[test]
fn arbitrary_order_unaligned_runs_and_zero_padded_tails_share_one_map() {
    let positions = [15, 2, 3, 4, 5, 6, 7, 8, 9, 0, 12];
    let mut declared: Vec<_> = positions.iter().map(|i| i + 100).collect();
    let plan = PreHeadGather::from_output_positions(17, 100, &declared).unwrap();
    declared.reverse();
    assert_eq!(plan.checked_positions(), &positions);
    assert_eq!(plan.total_rows(), 17);

    let z = [
        F::W,
        F::from_i64(-7),
        F::from_i64(13),
        F::from_i64(5),
        F::from_i64(4),
    ];
    let q = [F::from_i64(17), -F::W, F::from_i64(6), F::from_i64(-2)];
    let source = weights(&z);
    let checked = weights(&q);
    let direct = positions
        .iter()
        .zip(&checked)
        .fold(F::ZERO, |sum, (&row, &w)| sum + w * source[row as usize]);
    assert_eq!(plan.selector(&z, &q).unwrap(), direct);

    let hidden: Vec<_> = (0i16..17).flat_map(|r| [r, -2 * r]).collect();
    let gathered = plan.gather_rows(&hidden, 2).unwrap();
    let direct_rows: Vec<_> = positions
        .iter()
        .flat_map(|&i| [i as i16, -2 * (i as i16)])
        .collect();
    assert_eq!(gathered, direct_rows);

    // Check the gather identity against a full sum on the *padded* hidden cube.
    let mut reduced = F::ZERO;
    for row in 0..32 {
        let selector = plan.selector(&bool_point(5, row), &q).unwrap();
        if row >= 17 {
            assert_eq!(selector, F::ZERO);
        } else {
            reduced += selector * F::from_i64(i64::from(hidden[2 * row + 1]));
        }
    }
    let direct = gathered
        .chunks_exact(2)
        .zip(&checked)
        .fold(F::ZERO, |sum, (pair, &mass)| {
            sum + F::from_i64(i64::from(pair[1])) * mass
        });
    assert_eq!(reduced, direct);
    for padded in 11..16 {
        assert_eq!(plan.selector(&z, &bool_point(4, padded)).unwrap(), F::ZERO);
    }
}

#[test]
fn single_checked_row_of_1024_and_full_twenty_bit_boundary() {
    let plan = PreHeadGather::new(1024, &[731]).unwrap();
    let hidden: Vec<_> = (0i32..1024).flat_map(|i| [3 * i + 1, 7 * i - 6]).collect();
    assert_eq!(plan.gather_rows(&hidden, 2).unwrap(), hidden[1462..1464]);
    for row in [0, 730, 731, 732, 1023] {
        assert_eq!(
            plan.selector(&bool_point(10, row), &[]).unwrap(),
            if row == 731 { F::ONE } else { F::ZERO }
        );
    }
    let end = (1 << 20) - 1;
    let plan = PreHeadGather::new(1 << 20, &[end - 1, end]).unwrap();
    assert_eq!(
        plan.selector(&bool_point(20, end as usize), &[F::W])
            .unwrap(),
        F::W
    );
}

#[test]
fn invalid_geometries_are_rejected_before_hidden_rows_are_accessed() {
    for (total, indices) in [
        (0, &[0][..]),
        (3, &[]),
        (1, &[1]),
        (2, &[1, 0, 1]),
        (4, &[2, 2]),
        (MAX_ROWS + 1, &[0]),
    ] {
        assert!(PreHeadGather::new(total, indices).is_err());
    }
    for (first, indices) in [(100, &[99][..]), (100, &[104]), (u32::MAX - 2, &[u32::MAX])] {
        assert!(PreHeadGather::from_output_positions(4, first, indices).is_err());
    }
    let last = PreHeadGather::from_output_positions(1, u32::MAX, &[u32::MAX]).unwrap();
    assert_eq!(last.checked_positions(), [0]);
    assert_eq!(last.selector::<F>(&[], &[]).unwrap(), F::ONE);

    let plan = PreHeadGather::new(3, &[2, 1]).unwrap();
    assert!(plan.gather_rows::<i16>(&[], 0).is_err());
    assert!(plan.gather_rows::<i16>(&[0; 5], 2).is_err());
    assert!(plan.gather_rows::<i16>(&[], usize::MAX).is_err());
    assert!(plan.selector(&[F::ZERO], &[F::ZERO]).is_err());
    assert!(plan.selector(&[F::ZERO; 2], &[]).is_err());
    assert!(shifted_eq::<F>(&[], 0, &[F::ONE]).is_err());
    assert!(shifted_eq::<F>(&[F::ONE; MAX_ROW_BITS + 1], 0, &[]).is_err());
    assert!(shifted_eq::<F>(&[F::ONE; MAX_ROW_BITS], usize::MAX, &[]).is_err());
}

#[test]
fn segmented_maverick_rows_cross_a_real_30_variable_boundary() {
    // 5120 real features need 13 variables. Each full physical source therefore
    // has 2^17 token rows. Only the three selected rows are backed by this test.
    let width = 5120;
    let cap = 1usize << 17;
    let total = 7 * cap + 13;
    let plan =
        PreHeadGather::new(total, &[(total - 1) as u32, (cap - 1) as u32, cap as u32]).unwrap();
    let mut extents = [cap; 8];
    extents[7] = 13;
    let expected = [(7, 12), (0, cap - 1), (1, 0)];
    let backing: Vec<Vec<_>> = (0..3i16)
        .map(|id| (0..width as i16).map(|k| id - k).collect())
        .collect();
    let mut calls = 0;
    let rows = plan
        .gather_segmented_rows(width, &extents, |seg, local| {
            assert_eq!((seg, local), expected[calls]);
            let values = &backing[calls];
            calls += 1;
            Ok(values)
        })
        .unwrap();
    assert_eq!(calls, expected.len());
    assert_eq!(rows, backing.concat());
    for (segment, wrong_size) in [(0, cap - 1), (7, 12), (7, 14), (7, cap)] {
        let mut wrong = extents;
        wrong[segment] = wrong_size;
        assert!(plan
            .gather_segmented_rows::<i16>(width, &wrong, |_, _| panic!("invalid geometry read"))
            .is_err());
    }
    assert!(plan
        .gather_segmented_rows::<i16>(width, &extents[..7], |_, _| panic!("missing segment read"))
        .is_err());
    assert!(plan
        .gather_segmented_rows::<i16>(width, &extents, |_, _| Ok(&[]))
        .is_err());
    assert!(plan
        .gather_segmented_rows::<i16>(usize::MAX, &[], |_, _| panic!("oversized width read"))
        .is_err());
}
