use super::*;
use oboro_core::Ext16M31;

fn basis<F: ExtensionField>(index: usize, bits_lsb: &[F]) -> F {
    bits_lsb
        .iter()
        .enumerate()
        .fold(F::ONE, |value, (bit, &r)| {
            value
                * if (index >> bit) & 1 == 0 {
                    F::ONE - r
                } else {
                    r
                }
        })
}

fn check_prefix<F: ExtensionField>(generator: F) {
    for width in 0..=4 {
        let r: Vec<_> = (0..width)
            .map(|i| generator + F::from_i64(i as i64 + 1))
            .collect();
        let mut expected = F::ZERO;
        for t in 0..=1 << width {
            assert_eq!(eval_prefix_lt(t, &r), Ok(expected));
            if t < 1 << width {
                expected += basis(t, &r);
            }
        }
        assert!(eval_prefix_lt((1 << width) + 1, &r).is_err());
    }
}

#[test]
fn q51_public_prefix_matches_direct_interpolation_in_both_fields() {
    check_prefix(Ext12M31::W);
    check_prefix(Ext16M31::Z);
    assert!(eval_prefix_lt(1, &[Ext12M31::ZERO; 31]).is_err());
    let r = [Ext12M31::W; 30];
    assert_eq!(eval_prefix_lt(1 << 30, &r), Ok(Ext12M31::ONE));
    // At t=16385 the first half of a 15-bit cube and just row 0 of
    // its second half belong to the public prefix.
    let high = r[14];
    assert_eq!(
        eval_prefix_lt(16_385, &r[..15]),
        Ok(Ext12M31::ONE - high + high * basis(0, &r[..14]))
    );
}

/// Enumerate uniform (v, mask) for two distinct limbs. The observable is
/// precisely (v, B(v)), with a fresh mask for this one evaluation. It omits
/// other openings, round messages and the Fiat–Shamir transcript.
fn check_q51_joint_counts<const Q: usize>(other: usize) {
    assert!((1..Q).contains(&other));
    let mut joint_l1 = 0u32;
    for v in 0..Q {
        let [(first, first_unmasked), (second, second_unmasked)] = [0, other].map(|limb| {
            let mut histogram = [0u32; Q];
            let mut unmasked = 0;
            for mask in 0..Q {
                let result = q51_blinded_limb(
                    Ext12M31::from_i64(limb as i64),
                    Ext12M31::from_i64(v as i64),
                    Ext12M31::from_i64(mask as i64),
                );
                // These integer lifts have magnitude < 2^25 even for F_257.
                // Compare in M31 before taking the small-field residue.
                let expected = (1 - v as i64) * (limb + v * mask) as i64;
                assert_eq!(result, Ext12M31::from_i64(expected));
                let actual = result.to_m31_limbs()[0].to_centered_i64();
                let output = actual.rem_euclid(Q as i64) as usize;
                histogram[output] += 1;
                if mask == 0 {
                    unmasked = output;
                }
            }
            match v {
                0 => assert_eq!(histogram[limb], Q as u32),
                1 => assert_eq!(histogram[0], Q as u32),
                _ => assert_eq!(histogram, [1; Q]),
            }
            (histogram, unmasked)
        });
        // A fixed zero mask yields distinct point masses except at v=1.
        assert_eq!(first_unmasked == second_unmasked, v == 1);
        joint_l1 += first
            .iter()
            .zip(&second)
            .map(|(&a, &b)| a.abs_diff(b))
            .sum::<u32>();
    }
    // The exact distance is joint_l1 / (2 * Q²) = 1 / Q.
    assert_eq!(joint_l1, 2 * Q as u32);
}

#[test]
fn q51_one_point_distribution_depends_on_whether_the_challenge_is_boolean() {
    for other in 1..5 {
        check_q51_joint_counts::<5>(other);
    }
    check_q51_joint_counts::<257>(256);

    // A non-base limb and mask exercise the actual extension-field transform.
    let (limb, mask, v) = (
        Ext16M31::Z,
        Ext16M31::Z * Ext16M31::Z,
        Ext16M31::from_i64(3),
    );
    assert_eq!(
        q51_blinded_limb(limb, v, mask),
        (Ext16M31::ONE - v) * limb + (v - v * v) * mask
    );
}

fn members(first: &[bool; 16]) -> [PublicSelectorMember<'_>; 3] {
    [
        PublicSelectorMember {
            offset: 0,
            local_bits: 2,
            source_bits: 4,
            source_block: 2,
            selector: Some(PublicSelectorRead {
                bit_sources: &[
                    3,
                    0,
                    SELECTED_PRODUCT_FIXED_ZERO,
                    SELECTED_PRODUCT_FIXED_ONE,
                ],
                entries: first,
            }),
        },
        PublicSelectorMember {
            offset: 8,
            local_bits: 1,
            source_bits: 1,
            source_block: 0,
            selector: None,
        },
        PublicSelectorMember {
            offset: 12,
            local_bits: 2,
            source_bits: 2,
            source_block: 0,
            selector: Some(PublicSelectorRead {
                bit_sources: &[1, 0],
                entries: &[false, true, false, false],
            }),
        },
    ]
}

fn check_selector<F: ExtensionField>(generator: F) {
    // Original addresses 8..11 are mapped to table entries 9 and 11.
    let mut first = [false; 16];
    first[11] = true;
    let plan = PublicSelectorPlan::new(4, &members(&first)).unwrap();
    let active = [1, 3, 8, 9, 14];
    for i in 0..16 {
        let z: Vec<_> = (0..4).rev().map(|b| F::from_i64((i >> b) & 1)).collect();
        assert_eq!(
            plan.evaluate(&z),
            Ok(if active.contains(&i) { F::ONE } else { F::ZERO })
        );
    }
    let orig: Vec<_> = (1..=4).map(|i| generator + F::from_i64(i)).collect();
    let fin: Vec<_> = (7..=10).map(|i| generator - F::from_i64(i)).collect();
    let explicit = |z: &[F]| {
        let lsb: Vec<_> = z.iter().rev().copied().collect();
        active
            .iter()
            .fold(F::ZERO, |sum, &i| sum + basis(i as usize, &lsb))
    };
    let claims = SelectedProductEndpointClaims {
        orig_point: orig.clone(),
        orig_claim_0: explicit(&orig),
        fin_point: fin.clone(),
        fin_claim_1: explicit(&fin),
    };
    assert_eq!(plan.verify_endpoints(&orig, &fin, &claims), Ok(()));
    let mut changed = claims.clone();
    changed.orig_claim_0 += F::ONE;
    assert_eq!(
        plan.verify_endpoints(&orig, &fin, &changed),
        Err(IrError::Nc1342SelectorMismatch)
    );
    changed = claims.clone();
    changed.fin_claim_1 += F::ONE;
    assert_eq!(
        plan.verify_endpoints(&orig, &fin, &changed),
        Err(IrError::Nc1342SelectorMismatch)
    );
    changed.orig_claim_0 -= F::ONE;
    assert_eq!(
        plan.verify_endpoints(&orig, &fin, &changed),
        Err(IrError::Nc1342SelectorMismatch)
    );

    // The public selector can be evaluated at any point, yet only the two
    // independently prescribed coordinates belong to this split.
    let mut other = claims;
    other.orig_point[0] += F::ONE;
    other.orig_claim_0 = explicit(&other.orig_point);
    assert_eq!(
        plan.verify_endpoints(&orig, &fin, &other),
        Err(IrError::Nc1342SelectorMismatch)
    );
}

#[test]
fn both_selected_product_endpoints_match_the_independent_boolean_table() {
    check_selector(Ext12M31::W);
    check_selector(Ext16M31::Z);
}

#[test]
fn thirty_bit_check_reads_just_the_selected_local_bit() {
    let member = PublicSelectorMember {
        offset: 1 << 29,
        local_bits: 29,
        source_bits: 30,
        source_block: 1,
        selector: Some(PublicSelectorRead {
            bit_sources: &[29, 0],
            entries: &[false, false, false, true],
        }),
    };
    let plan = PublicSelectorPlan::new(30, &[member]).unwrap();
    let mut point = [Ext12M31::W; 30];
    point[0] += Ext12M31::ONE;
    assert_eq!(plan.evaluate(&point), Ok(point[0] * point[29]));
    assert!(plan.evaluate(&point[..29]).is_err());
}

#[test]
fn malformed_domains_reads_and_block_ranges_fail_at_registration() {
    let table = [true; 16];
    let [base, _, _] = members(&table);
    assert!(PublicSelectorPlan::new(31, &[base]).is_err());
    assert!(PublicSelectorPlan::new(4, &[]).is_err());
    assert!(PublicSelectorPlan::new(4, &[base, base]).is_err());
    for invalid in [
        PublicSelectorMember { offset: 2, ..base },
        PublicSelectorMember {
            offset: usize::MAX,
            ..base
        },
        PublicSelectorMember {
            local_bits: 5,
            ..base
        },
        PublicSelectorMember {
            source_bits: 1,
            ..base
        },
        PublicSelectorMember {
            source_block: 4,
            ..base
        },
        PublicSelectorMember {
            selector: Some(PublicSelectorRead {
                bit_sources: &[0, 0],
                entries: &[true; 4],
            }),
            ..base
        },
        PublicSelectorMember {
            selector: Some(PublicSelectorRead {
                bit_sources: &[4],
                entries: &[true; 2],
            }),
            ..base
        },
        PublicSelectorMember {
            selector: Some(PublicSelectorRead {
                bit_sources: &[0],
                entries: &[true; 1],
            }),
            ..base
        },
    ] {
        assert!(PublicSelectorPlan::new(4, &[invalid]).is_err());
    }
}

fn check_weight_kernel<F: ExtensionField>(gen: F) {
    use crate::bdt_gkr::{CheckInstanceId, CutPartition};
    let mut table = [false; 16];
    table[11] = true;
    let [first, mut middle, _] = members(&table);
    middle.source_bits = 4;
    middle.source_block = 4;
    let map = [
        CutWeightMember {
            source_id: 17,
            geometry: first,
        },
        CutWeightMember {
            source_id: 17,
            geometry: middle,
        },
        CutWeightMember {
            source_id: 32,
            geometry: PublicSelectorMember {
                offset: 10,
                local_bits: 0,
                source_bits: 0,
                source_block: 0,
                selector: None,
            },
        },
    ];
    // The true cut occupies 11 out of 16 cells, with an internal gap at 4..8.
    let cut = CutPartition {
        instance_id: CheckInstanceId(1 << 48),
        start: 5,
        end: 16,
        weight_elements_read: 5,
    };
    let plan = PublicCutWeightPlan::new(cut, &map).unwrap();
    // Independently enumerate the selected (cut row, original source, source row).
    let selected = [
        (1, 17, 9usize),
        (3, 17, 11),
        (8, 17, 8),
        (9, 17, 9),
        (10, 32, 0),
    ];
    let z: Vec<_> = (0..4).map(|i| gen + F::from_i64(i)).collect();
    let z_lsb: Vec<_> = z.iter().rev().copied().collect();
    let source_weight = |source, row| F::from_i64(i64::from(source) * 2 - (row * row) as i64);
    let mut total_from_queries = F::ZERO;
    let mut total_from_kernel = F::ZERO;
    for (source, bits) in [(17, 4usize), (32, 0)] {
        let y: Vec<_> = (0..bits)
            .map(|i| gen * gen + F::from_i64(2 * i as i64))
            .collect();
        let y_lsb: Vec<_> = y.iter().rev().copied().collect();
        let explicit = selected
            .iter()
            .filter(|(_, s, _)| *s == source)
            .fold(F::ZERO, |acc, &(row, _, orig)| {
                acc + basis(row, &z_lsb) * basis(orig, &y_lsb)
            });
        assert_eq!(plan.source_kernel(source, &z, &y), Ok(explicit));

        plan.visit_source_queries(source, &z, |point, weight| {
            let reversed: Vec<_> = point.iter().rev().copied().collect();
            for row in 0..1 << bits {
                total_from_queries += weight * basis(row, &reversed) * source_weight(source, row);
            }
        })
        .unwrap();
        let mut boolean = vec![F::ONE; 1 << bits];
        plan.fill_boolean_kernel(source, &z, &mut boolean).unwrap();
        for (row, &coefficient) in boolean.iter().enumerate() {
            let wanted = selected
                .iter()
                .filter(|(_, s, orig)| *s == source && *orig == row)
                .fold(F::ZERO, |sum, &(cut_row, _, _)| {
                    sum + basis(cut_row, &z_lsb)
                });
            assert_eq!(coefficient, wanted);
            let y: Vec<_> = (0..bits)
                .rev()
                .map(|b| F::from_i64(((row >> b) & 1) as i64))
                .collect();
            total_from_kernel +=
                plan.source_kernel(source, &z, &y).unwrap() * source_weight(source, row);
        }
    }
    let direct = selected.iter().fold(F::ZERO, |acc, &(row, source, orig)| {
        acc + basis(row, &z_lsb) * source_weight(source, orig)
    });
    assert_eq!(total_from_queries, direct);
    assert_eq!(total_from_kernel, direct);
    assert!(plan.source_kernel(18, &z, &z).is_err());
    assert!(plan.source_kernel(17, &z[..3], &z).is_err());
    assert!(plan.source_kernel(17, &z, &z[..3]).is_err());
    assert!(PublicCutWeightPlan::new(
        CutPartition {
            weight_elements_read: 4,
            ..cut
        },
        &map
    )
    .is_err());
    let mut padding = map;
    padding[2].geometry.offset = 15;
    assert!(PublicCutWeightPlan::new(cut, &padding).is_err());
    let mut width = map;
    width[1].geometry.source_bits = 5;
    assert!(PublicCutWeightPlan::new(cut, &width).is_err());
}

#[test]
fn cut_weight_functional_equals_the_direct_boolean_row_sum_in_both_fields() {
    check_weight_kernel(Ext12M31::W);
    check_weight_kernel(Ext16M31::Z);
}

#[test]
fn billion_cell_cut_projects_to_one_original_source_query() {
    use crate::bdt_gkr::{CheckInstanceId, CutPartition};
    let cut = CutPartition {
        instance_id: CheckInstanceId(7),
        start: 19,
        end: 19 + (1 << 30),
        weight_elements_read: 1 << 28,
    };
    let member = CutWeightMember {
        source_id: 3,
        geometry: PublicSelectorMember {
            offset: 0,
            local_bits: 29,
            source_bits: 30,
            source_block: 1,
            selector: Some(PublicSelectorRead {
                bit_sources: &[29, 0],
                entries: &[false, false, false, true],
            }),
        },
    };
    let plan = PublicCutWeightPlan::new(cut, &[member]).unwrap();
    let point = [Ext12M31::W; 30];
    let mut count = 0;
    plan.visit_source_queries(3, &point, |source, weight| {
        count += 1;
        assert_eq!(source[0], Ext12M31::ONE);
        assert_eq!(source[29], Ext12M31::ONE);
        assert_eq!(&source[1..29], &point[1..29]);
        assert_eq!(weight, (Ext12M31::ONE - point[0]) * point[29]);
    })
    .unwrap();
    assert_eq!(count, 1);
}

#[test]
fn weight_kernel_respects_every_two_bit_predicate_with_noncontiguous_address_bits() {
    use crate::bdt_gkr::{CheckInstanceId, CutPartition};
    let z = [Ext12M31::W, Ext12M31::from_i64(3), Ext12M31::from_i64(5)];
    let y = [z[2], z[0], z[1]];
    let z_lsb = [z[2], z[1], z[0]];
    let y_lsb = [y[2], y[1], y[0]];
    for predicate in 0u8..16 {
        let selected = |row: usize| {
            let code = (row >> 2 & 1) | ((row & 1) << 1);
            predicate >> code & 1 != 0
        };
        // Map source bit 2 to address bit 0, constant 1 to bit 1 and
        // source bit 0 to address bit 2. Unreachable addresses are decoys.
        let mut table = [true; 8];
        for i in [2, 3, 6, 7] {
            table[i] = predicate >> ((i & 1) | ((i >> 1) & 2)) & 1 != 0;
        }
        let member = CutWeightMember {
            source_id: 0,
            geometry: PublicSelectorMember {
                offset: 0,
                local_bits: 3,
                source_bits: 3,
                source_block: 0,
                selector: Some(PublicSelectorRead {
                    bit_sources: &[2, SELECTED_PRODUCT_FIXED_ONE, 0],
                    entries: &table,
                }),
            },
        };
        let cut = CutPartition {
            instance_id: CheckInstanceId(0),
            start: 0,
            end: 8,
            weight_elements_read: (0..8).filter(|&r| selected(r)).count() as u64,
        };
        let plan = PublicCutWeightPlan::new(cut, &[member]).unwrap();
        let direct = (0..8)
            .filter(|&r| selected(r))
            .fold(Ext12M31::ZERO, |sum, r| {
                sum + basis(r, &z_lsb) * basis(r, &y_lsb)
            });
        assert_eq!(plan.source_kernel(0, &z, &y), Ok(direct));
    }
}
