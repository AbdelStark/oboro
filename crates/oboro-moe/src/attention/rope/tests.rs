use super::*;
use oboro_core::{Ext12M31, Ext16M31, HALF_M31};

fn basis<F: ExtensionField>(point: &[F; 7], lane: usize) -> F {
    point.iter().enumerate().fold(F::ONE, |value, (bit, &r)| {
        value
            * if (lane >> bit) & 1 == 1 {
                r
            } else {
                F::ONE - r
            }
    })
}

// Independently construct each matrix entry for the active pairs. This also
// specifies a zero row for every passthrough lane without using the bit flip.
fn compare_matrix<F: ExtensionField>(generator: F) {
    let point = std::array::from_fn(|i| generator + F::from_i64(i as i64 - 3));
    let input = std::array::from_fn(|i| F::from_i64((53 * i % 97) as i64 - 43) - generator);
    for (layout, width) in [
        (RopePairLayout::AdjacentBit0, 0),
        (RopePairLayout::AdjacentBit0, 2),
        (RopePairLayout::AdjacentBit0, 78),
        (RopePairLayout::AdjacentBit0, 128),
        (RopePairLayout::HalfHeadBit6, 128),
        (RopePairLayout::HalfHeadBit6, 0),
    ] {
        let plan = RopeLanePlan::new(layout, width).unwrap();
        let mut expected = F::ZERO;
        for i in 0..width / 2 {
            let (left, right) = match layout {
                RopePairLayout::AdjacentBit0 => (2 * i, 2 * i + 1),
                RopePairLayout::HalfHeadBit6 => (i, i + width / 2),
            };
            expected += basis(&point, left) * input[right] + basis(&point, right) * input[left];
        }
        assert_eq!(plan.partner_mle(&input, &point), expected);
        if width == 0 {
            assert_eq!(plan.partner_point(&point), None);
        } else {
            let lowered = plan.partner_point(&point).unwrap();
            assert_eq!(plan.partner_point(&lowered), Some(point));
        }
        if width < 128 {
            let mut other = input;
            other[width..].fill(generator + F::from_i64(73));
            assert_eq!(plan.partner_mle(&other, &point), expected);
        }
    }
}

#[test]
fn full_and_partial_partner_mles_match_each_registered_pair() {
    compare_matrix(Ext12M31::W);
    compare_matrix(Ext16M31::Z);
}

#[test]
fn exact_signed_rotations_and_unrotated_lanes() {
    for layout in [RopePairLayout::AdjacentBit0, RopePairLayout::HalfHeadBit6] {
        let width = if layout == RopePairLayout::AdjacentBit0 {
            14
        } else {
            128
        };
        let plan = RopeLanePlan::new(layout, width).unwrap();
        assert_eq!((plan.layout(), plan.rotary_width()), (layout, width));
        let input = std::array::from_fn(|i| (i as i16) - 53);
        let quarter = plan
            .rotate_q14(&input, &vec![0; width / 2], &vec![16384; width / 2])
            .unwrap();
        for j in 0..width / 2 {
            let (a, b) = if layout == RopePairLayout::AdjacentBit0 {
                (2 * j, 2 * j + 1)
            } else {
                (j, j + 64)
            };
            assert_eq!((quarter[a], quarter[b]), (-input[b], input[a]));
        }
        assert_eq!(quarter[width..], input[width..]);
        let none = RopeLanePlan::new(layout, 0).unwrap();
        assert_eq!(none.rotate_q14(&input, &[], &[]).unwrap(), input);
        assert!(none.rotate_q14(&input, &[16384], &[0]).is_err());
    }
    let plan = RopeLanePlan::new(RopePairLayout::AdjacentBit0, 2).unwrap();
    // At 60 degrees the cosine is exactly 1/2. Odd inputs hit a signed midpoint.
    for (x, wanted) in [(1, 1), (-1, -1), (3, 2), (-3, -2), (0, 0)] {
        let mut input = [0; 128];
        input[0] = x;
        let output = plan.rotate_q14(&input, &[8192], &[14189]).unwrap();
        assert_eq!(output[0], wanted);
    }
    assert!(matches!(
        plan.rotate_q14(&[0; 128], &[], &[]),
        Err(MoeError::InvalidRopeGeometry)
    ));
}

#[test]
fn static_numerator_bound_and_signed_output_range_are_independent() {
    assert_eq!(ROPE_Q14_MAX_PRODUCT_SPAN, 759_275_520);
    assert_eq!(
        i128::from(HALF_M31) - ROPE_Q14_MAX_PRODUCT_SPAN,
        314_466_303
    );
    validate_rope_q14_table(&[-11585, 16384, 0], &[11586, 0, -16384]).unwrap();
    for (c, s) in [
        (11586, 11586),
        (16385, 0),
        (0, -16385),
        (i16::MIN, 0),
        (0, i16::MIN),
    ] {
        assert!(matches!(
            validate_rope_q14_table(&[c], &[s]),
            Err(MoeError::InvalidRopeCoefficient)
        ));
    }
    assert!(matches!(
        validate_rope_q14_table(&[], &[]),
        Err(MoeError::InvalidRopeGeometry)
    ));
    assert!(matches!(
        validate_rope_q14_table(&[1], &[]),
        Err(MoeError::InvalidRopeGeometry)
    ));

    let plan = RopeLanePlan::new(RopePairLayout::AdjacentBit0, 2).unwrap();
    let mut input = [0; 128];
    input[..2].copy_from_slice(&[i16::MIN, i16::MAX]);
    assert_eq!(plan.rotate_q14(&input, &[16384], &[0]).unwrap(), input);
    assert!(matches!(
        plan.rotate_q14(&input, &[-16384], &[0]),
        Err(MoeError::RopeOutputOutOfRange)
    ));
    assert!(matches!(
        plan.rotate_q14(&input, &[11585], &[11585]),
        Err(MoeError::RopeOutputOutOfRange)
    ));

    for width in [1, 127, 129, 130, usize::MAX] {
        assert!(RopeLanePlan::new(RopePairLayout::AdjacentBit0, width).is_err());
    }
    for width in [1, 2, 64, 126, 129, usize::MAX] {
        assert!(RopeLanePlan::new(RopePairLayout::HalfHeadBit6, width).is_err());
    }
}
