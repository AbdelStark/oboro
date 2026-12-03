use super::*;
use oboro_core::{Ext12M31, Ext16M31, M31_PRIME};

fn direct<F: ExtensionField>(rows: &[(M31, M31)], alpha: F) -> FractionRoot<F> {
    let mut denominator = F::ONE;
    let mut sum = F::ZERO;
    for &(id, weight) in rows {
        let factor = alpha - F::from_m31(id);
        denominator *= factor;
        sum += factor.inv().unwrap().scale_m31(weight);
    }
    FractionRoot {
        numerator: sum * denominator,
        denominator,
    }
}

fn binary<F: ExtensionField>(rows: &[(M31, M31)], alpha: F) -> FractionRoot<F> {
    let mut level: Vec<_> = rows
        .iter()
        .map(|&(id, weight)| (F::from_m31(weight), alpha - F::from_m31(id)))
        .collect();
    level.resize(level.len().next_power_of_two(), (F::ZERO, F::ONE));
    while level.len() > 1 {
        level = level
            .chunks_exact(2)
            .map(|pair| {
                let [(a, b), (c, d)] = [pair[0], pair[1]];
                (a * d + c * b, b * d)
            })
            .collect();
    }
    FractionRoot {
        numerator: level[0].0,
        denominator: level[0].1,
    }
}

fn compare<F: ExtensionField>(alpha: F) {
    // Includes nonunit weights, cancellation, repeated IDs and a zero weight.
    let rows: Vec<_> = (0..19)
        .map(|i| {
            (
                M31::new(1 + i * 7 % 11),
                M31::from_i64(i64::from(i % 5) - 2),
            )
        })
        .collect();
    for n in [0, 1, 3, 7, 8, 9, 16, 19] {
        let root = fraction_tree(n, alpha, &|i| Ok(rows[i])).unwrap();
        assert_eq!(root, binary(&rows[..n], alpha));
    }
    let full = fraction_tree(rows.len(), alpha, &|i| Ok(rows[i])).unwrap();
    assert_eq!(full, direct(&rows, alpha));
    // D(A) = (A-1)(A-2); N(A) = 3(A-2) + 4(A-1).
    let group = symbolic_group(0, 2, &|i| {
        Ok((M31::new(i as u32 + 1), M31::new(i as u32 + 3)))
    })
    .unwrap();
    assert_eq!(
        &group.denominator[..3],
        &[M31::TWO, M31::from_i64(-3), M31::ONE]
    );
    assert_eq!(&group.numerator[..2], &[M31::from_i64(-10), M31::new(7)]);
}

#[test]
fn three_symbolic_levels_match_every_component_of_a_binary_extension_tree() {
    assert_eq!(GROUP, 8);
    compare(Ext12M31::W + Ext12M31::from_i64(5));
    compare(Ext16M31::Z + Ext16M31::from_i64(17));
}

#[test]
fn clear_lookup_matches_direct_sums_for_both_physical_column_types() {
    let ids = [2, 4, 4, 2, 0, 4, 4, 0, 1];
    let input = ColData::Narrow(ids.to_vec());
    let base = ColData::BaseM31(ids.map(|i| M31::new(i as u32)).to_vec());
    let counts = [2, 1, 2, 0, 4].map(M31::new);
    let alpha = Ext12M31::W;
    let roots = evaluate_public_range_lookup(&input, &counts, alpha).unwrap();
    assert_eq!(
        evaluate_public_range_lookup(&base, &counts, alpha).unwrap(),
        roots
    );
    let queries: Vec<_> = ids
        .iter()
        .map(|&id| (M31::new(id as u32), M31::ONE))
        .collect();
    let table: Vec<_> = counts
        .iter()
        .enumerate()
        .map(|(i, &weight)| (M31::new(i as u32), weight))
        .collect();
    assert_eq!(roots.query, direct(&queries, alpha));
    assert_eq!(roots.table, direct(&table, alpha));
    assert_ne!(roots.query.denominator, roots.table.denominator);
    assert_eq!(
        roots.query.numerator * roots.table.denominator,
        roots.table.numerator * roots.query.denominator
    );
}

#[test]
fn range_lookup_enforces_count_and_id_bounds_and_the_full_pole_set() {
    let good = ColData::Narrow(vec![0, 2, 2]);
    for counts in [[2, 0, 1], [1, 1, 2], [1, 0, M31_PRIME - 1]] {
        assert!(evaluate_public_range_lookup(&good, &counts.map(M31::new), Ext12M31::W).is_err());
    }
    let counts = [1, 0, 2].map(M31::new);
    for pole in 0..3 {
        assert!(evaluate_public_range_lookup(&good, &counts, Ext12M31::from_i64(pole)).is_err());
    }
    for id in [-1, 3, i32::MAX] {
        assert!(
            evaluate_public_range_lookup(&ColData::Narrow(vec![id]), &[M31::ONE], Ext12M31::W)
                .is_err()
        );
    }
    let empty = ColData::Narrow(vec![]);
    assert!(evaluate_public_range_lookup(&empty, &[], Ext12M31::W).is_err());
    assert!(evaluate_public_range_lookup(&empty, &[M31::ZERO], Ext12M31::ZERO).is_err());
    let zero = evaluate_public_range_lookup(&empty, &[M31::ZERO], Ext12M31::W).unwrap();
    assert_eq!(zero.query, FractionRoot::ZERO);
    assert_eq!(zero.table.numerator, Ext12M31::ZERO);
    assert_eq!(zero.table.denominator, Ext12M31::W);
}

#[test]
fn scalar_partition_geometry_matches_the_published_steps_without_allocating_rows() {
    let example = LookupPartitionPlan::new(74_202_368, 30).unwrap();
    assert_eq!((example.part_bits(), example.part_count()), (25, 3));
    assert_eq!(example.range(0), Some(0..33_554_432));
    assert_eq!(example.range(1), Some(33_554_432..67_108_864));
    assert_eq!(example.range(2), Some(67_108_864..74_202_368));
    assert_eq!(example.range(3), None);
    for (n, bits, parts) in [
        (0, 25, 0),
        (1, 25, 1),
        (1 << 27, 25, 4),
        ((1 << 27) + 1, 26, 3),
        (3 << 26, 26, 3),
        (1u64 << 32, 30, 4),
    ] {
        let plan = LookupPartitionPlan::new(n, 30).unwrap();
        assert_eq!((plan.part_bits(), plan.part_count()), (bits, parts));
    }
    let max = LookupPartitionPlan::new(u64::MAX, 30).unwrap();
    assert_eq!(
        max.range(max.part_count() - 1),
        Some((u64::MAX - (1 << 30) + 1)..u64::MAX)
    );
    assert!(max.range(u64::MAX).is_none());
    for bad in [0, 31, u8::MAX] {
        assert!(LookupPartitionPlan::new(1, bad).is_err());
    }
}

#[test]
fn packed_intervals_preserve_local_member_rows_across_partitions() {
    let (plan, intervals) =
        LookupPartitionPlan::pack_dyadic_members(&[1, 4, 3, 1, 2, 0], 3).unwrap();
    assert_eq!(plan.part_bits(), 3);
    assert_eq!(intervals, [28..30, 0..16, 16..24, 30..32, 24..28, 32..33]);
    assert_eq!(plan.range(1), Some(8..16)); // Second half of source 1.
    assert_eq!(plan.range(4), Some(32..33));
    assert!(LookupPartitionPlan::pack_dyadic_members(&[63, 63], 30).is_err());
    assert!(LookupPartitionPlan::pack_dyadic_members(&[64], 30).is_err());

    // A public synthetic decomposition of the same total, supplied in ascending size.
    let n = 74_202_368u64;
    let members: Vec<_> = (0..64u8).filter(|bits| n & (1u64 << bits) != 0).collect();
    let (packed, ranges) = LookupPartitionPlan::pack_dyadic_members(&members, 30).unwrap();
    assert_eq!(packed, LookupPartitionPlan::new(n, 30).unwrap());
    assert_eq!(ranges.iter().map(|r| r.end - r.start).sum::<u64>(), n);
}
