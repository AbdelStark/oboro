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

#[test]
fn q51_one_point_distribution_depends_on_whether_the_challenge_is_boolean() {
    // The chosen small integer representatives keep every product in the
    // centered M31 range. Reduce the actual helper's output modulo 5.
    let mut joint = [[0u8; 25]; 5];
    for limb in 0..5 {
        for v in 0..5 {
            let mut histogram = [0; 5];
            for mask in 0..5 {
                let result = q51_blinded_limb(
                    Ext12M31::from_i64(limb),
                    Ext12M31::from_i64(v),
                    Ext12M31::from_i64(mask),
                );
                let value = result.to_m31_limbs()[0].to_centered_i64().rem_euclid(5);
                histogram[value as usize] += 1;
                joint[limb as usize][(5 * v + value) as usize] += 1;
            }
            match v {
                0 => assert_eq!(histogram[limb as usize], 5),
                1 => assert_eq!(histogram[0], 5),
                _ => assert_eq!(histogram, [1; 5]),
            }
        }
    }
    // With uniformly drawn (v,mask) the joint observable (v,B) has
    // TV = 10 / (2 * 25) = 1/5 between different limbs.
    for other in &joint[1..] {
        let l1: u16 = joint[0]
            .iter()
            .zip(other)
            .map(|(&a, &b)| u16::from(a.abs_diff(b)))
            .sum();
        assert_eq!(l1, 10);
    }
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
