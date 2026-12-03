use super::*;

#[test]
fn narrow_conversion_preserves_signed_bounds_and_rejects_missing_rows() {
    let c = ColData::from_optional([i32::MIN, 0, i32::MAX].map(|x| Some(i128::from(x)))).unwrap();
    assert_eq!(c.len(), 3);
    assert_eq!(c.integer_at(0).unwrap(), i64::from(i32::MIN));
    assert_eq!(c.integer_at(2).unwrap(), i64::from(i32::MAX));
    assert!(matches!(
        c.integer_at(3),
        Err(IrError::InvalidLookup { .. })
    ));
    for invalid in [
        None,
        Some(i128::from(i32::MIN) - 1),
        Some(i128::from(i32::MAX) + 1),
    ] {
        assert!(matches!(
            ColData::from_optional([Some(8), invalid, Some(11)]),
            Err(IrError::InvalidLookup { .. })
        ));
    }
    assert!(!format!("{c:?}").contains(&i32::MIN.to_string()));
}

#[test]
fn lookup_ids_require_actual_integer_membership_in_order() {
    let base = ColData::BaseM31(vec![M31::TWO, M31::ZERO, M31::ONE]);
    assert_eq!(
        base.checked_range_ids(3)
            .collect::<Result<Vec<_>, _>>()
            .unwrap(),
        [2, 0, 1]
    );
    let narrow = ColData::Narrow(vec![-1, 0, 7, 8]);
    assert!(narrow.range_id(0, 8).is_err());
    assert_eq!(narrow.range_id(2, 8).unwrap(), 7);
    assert!(narrow.range_id(3, 8).is_err());
    assert!(narrow.range_id(1, 0).is_err());
    let high_base = ColData::BaseM31(vec![M31::from_i64(-1)]);
    assert_eq!(high_base.integer_at(0).unwrap(), 2_147_483_646);
    assert!(high_base.range_id(0, 8).is_err());
    assert!(!format!("{high_base:?}").contains("2147483646"));
}

#[test]
fn contractions_preserve_sign_in_both_widths_and_check_registered_bounds() {
    let small = ColData::Narrow(vec![-3, 5]);
    let base = ColData::BaseM31(vec![M31::TWO, M31::new(4)]);
    assert_eq!(
        checked_integer_contraction(&small, &base, 5, 4).unwrap(),
        14
    );
    assert!(checked_integer_contraction(&small, &base, 4, 4).is_err());
    assert!(checked_integer_contraction(&small, &base, 5, 3).is_err());

    let min = ColData::Narrow(vec![i32::MIN; 3]);
    let max = ColData::Narrow(vec![i32::MAX; 3]);
    let bound = 1u128 << 31;
    assert_eq!(
        checked_integer_contraction(&min, &min, bound, bound).unwrap(),
        3i128 << 62
    );
    assert_eq!(
        checked_integer_contraction(&min, &max, bound, bound - 1).unwrap(),
        3 * i128::from(i32::MIN) * i128::from(i32::MAX)
    );
    assert!(checked_integer_contraction(&min, &small, bound, 5).is_err());
    assert!(checked_integer_contraction(&min, &max, u128::MAX, u128::MAX).is_err());
    let zero = ColData::Narrow(vec![0; 3]);
    assert_eq!(
        checked_integer_contraction(&min, &zero, u128::MAX, 0).unwrap(),
        0
    );
}

fn totals(id: u64, positions: u64, reads: u64) -> CutWeightTotals {
    CutWeightTotals {
        instance_id: CheckInstanceId(id),
        total_positions: positions,
        weight_elements_read: reads,
    }
}

fn cut(id: u64, start: u64, end: u64, reads: u64) -> CutPartition {
    CutPartition {
        instance_id: CheckInstanceId(id),
        start,
        end,
        weight_elements_read: reads,
    }
}

#[test]
fn accounting_requires_each_registered_cut_even_when_aggregate_counts_match() {
    let id = (1u64 << 32) + 7;
    let plans = [totals(id, 8, 7), totals(7, 8, 7), totals(9, 0, 0)];
    let cuts = [cut(id, 4, 8, 7), cut(7, 0, 8, 7), cut(id, 0, 4, 0)];
    let mut receipts = cuts;
    receipts.reverse();
    verify_cut_accounting(&plans, &cuts, &receipts).unwrap();

    let wrong = [
        [cut(id, 0, 8, 7), cuts[1], cuts[2]],
        [cuts[0], cut(id, 0, 8, 7), cuts[2]],
        [cuts[0], cuts[1], cuts[1]],
        [cut(id, 4, 8, 6), cuts[1], cut(id, 0, 4, 1)],
    ];
    for actual in wrong {
        assert!(matches!(
            verify_cut_accounting(&plans, &cuts, &actual),
            Err(IrError::F13CutWeightAccountMismatch)
        ));
    }
    assert!(verify_cut_accounting(&plans, &cuts, &cuts[..2]).is_err());
    assert!(verify_cut_accounting(&plans[..1], &cuts, &cuts).is_err());
    assert!(verify_cut_accounting(&[plans[0], plans[0]], &cuts, &cuts).is_err());
}

#[test]
fn registered_splits_must_cover_the_plan_and_have_bounded_width() {
    let plan = [totals(1, 8, 3)];
    for cuts in [
        [cut(1, 0, 3, 1), cut(1, 4, 8, 2)],        // gap
        [cut(1, 0, 5, 1), cut(1, 4, 8, 2)],        // overlap
        [cut(1, 0, 4, 1), cut(1, 4, 7, 2)],        // missing suffix
        [cut(1, 0, 8, 1), cut(1, 8, 8, 2)],        // zero-width cut
        [cut(1, 0, 4, 1), cut(1, 4, 3, 2)],        // reversed cut
        [cut(1, 0, 4, 1), cut(1, 4, 8, 3)],        // wrong aggregate reads
        [cut(1, 0, 4, u64::MAX), cut(1, 4, 8, 4)], // counter overflow
    ] {
        assert!(matches!(
            verify_cut_accounting(&plan, &cuts, &cuts),
            Err(IrError::F13CutWeightAccountMismatch)
        ));
    }

    let max = BDT_GKR_MAX_PART_SIZE as u64;
    let exact = [cut(1, 0, max, 0)];
    verify_cut_accounting(&[totals(1, max, 0)], &exact, &exact).unwrap();
    let oversized = [cut(1, 0, max + 1, 0)];
    assert!(verify_cut_accounting(&[totals(1, max + 1, 0)], &oversized, &oversized).is_err());
}

#[test]
fn selected_weight_receipts_count_actual_reads_in_each_absolute_interval() {
    let source = [7, -128, 99, -4, 33, 127];
    let expected = [totals(42, 6, 3)];
    let plan = [cut(42, 0, 3, 1), cut(42, 3, 6, 2)];
    let (a, first) = read_selected_cut_weights(&plan[0], &source, &[false, true, false]).unwrap();
    let (b, second) = read_selected_cut_weights(&plan[1], &source, &[true, false, true]).unwrap();
    assert_eq!((a, b), (-128, 123));
    verify_cut_accounting(&expected, &plan, &[first, second]).unwrap();

    let (partial, missed) =
        read_selected_cut_weights(&plan[1], &source, &[true, false, false]).unwrap();
    assert_eq!((partial, missed.weight_elements_read), (-4, 1));
    assert!(matches!(
        verify_cut_accounting(&expected, &plan, &[first, missed]),
        Err(IrError::F13CutWeightAccountMismatch)
    ));
    assert!(read_selected_cut_weights(&plan[1], &source[..5], &[true; 3]).is_err());
    assert!(read_selected_cut_weights(&plan[1], &source, &[true; 2]).is_err());
    assert!(read_selected_cut_weights(&cut(42, 3, 2, 0), &source, &[]).is_err());
}
