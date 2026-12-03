//! Independent polynomial and transcript-space checks for the RFC-0004 mask.
use oboro_core::{Ext12M31, Ext16M31, ExtensionField};
use oboro_pcs::{MaskLedgerError, RoundFunctional, SteleUMask};
use RoundFunctional::{AtZero, Equality, Plain};

fn scalar<F: ExtensionField>(seed: u32) -> F {
    let mut bytes = Vec::new();
    for i in 0..F::DEGREE as u32 {
        bytes.extend_from_slice(&(seed + i * 19).to_le_bytes());
    }
    F::read_le_bytes(&bytes).unwrap()
}

fn polynomial<F: ExtensionField>(coefficients: &[F], x: F) -> F {
    coefficients
        .iter()
        .enumerate()
        .fold(F::ZERO, |v, (d, &a)| v + a * x.pow(d as u64))
}

// Expand each summand of U independently, without using the implementation's prefix recurrence.
fn direct<F: ExtensionField>(mask: &SteleUMask<F>, x: &[F]) -> F {
    let mut result = F::ZERO;
    for (i, row) in mask.round_polys().iter().enumerate() {
        let mut term = polynomial(row, x[i]);
        for (f, &coordinate) in mask.functionals()[i + 1..].iter().zip(&x[i + 1..]) {
            if matches!(f, Plain { .. }) {
                term *= coordinate;
            }
        }
        result += term;
    }
    result
}

// Contract all remaining Boolean variables by enumerating their endpoints and weights.
fn boolean_sum<F: ExtensionField>(mask: &SteleUMask<F>, prefix: &[F]) -> F {
    let suffix = &mask.functionals()[prefix.len()..];
    let mut total = F::ZERO;
    for bits in 0..1usize << suffix.len() {
        let mut point = prefix.to_vec();
        let mut weight = F::ONE;
        for (j, f) in suffix.iter().enumerate() {
            let one = (bits >> j) & 1 == 1;
            point.push(if one { F::ONE } else { F::ZERO });
            weight *= match *f {
                Plain { .. } => F::ONE,
                Equality { z, .. } => {
                    if one {
                        z
                    } else {
                        F::ONE - z
                    }
                }
                AtZero { .. } => {
                    if one {
                        F::ZERO
                    } else {
                        F::ONE
                    }
                }
            };
        }
        total += weight * direct(mask, &point);
    }
    total
}

fn check_contractions<F: ExtensionField>() {
    for rotation in 0..3 {
        let fs: Vec<_> = (2..=5)
            .map(|degree| match (degree + rotation) % 3 {
                0 => Plain { degree },
                1 => Equality {
                    z: scalar(23),
                    degree,
                },
                _ => AtZero { degree },
            })
            .collect();
        let polys: Vec<_> = fs
            .iter()
            .enumerate()
            .map(|(i, f)| {
                (0..=f.degree())
                    .map(|d| {
                        if i + 1 < fs.len() && d == 0 {
                            F::ZERO
                        } else {
                            scalar((10 * i + d + 1) as u32)
                        }
                    })
                    .collect()
            })
            .collect();
        let mask = SteleUMask::with_functionals(fs.clone(), polys).unwrap();
        let point = [F::ZERO, scalar(31), F::ONE, scalar(47)];
        assert_eq!(mask.total_hypercube_sum(), boolean_sum(&mask, &[]));
        let mut claim = mask.total_hypercube_sum();
        for (i, &f) in fs.iter().enumerate() {
            let g = mask.round_univariate(i, &point[..i]);
            assert_eq!(g.len(), f.degree() + 1);
            assert_eq!(f.apply(&g), claim);
            for x in [F::ZERO, F::ONE, point[i], scalar(17)] {
                let mut prefix = point[..i].to_vec();
                prefix.push(x);
                assert_eq!(polynomial(&g, x), boolean_sum(&mask, &prefix));
            }
            claim = polynomial(&g, point[i]);
        }
        assert_eq!(claim, direct(&mask, &point));
        assert_eq!(mask.eval_full(&point), claim);
    }
}

fn check_bijection<F: ExtensionField>(fs: Vec<RoundFunctional<F>>, point: &[F]) {
    let dimension = fs.iter().map(|f| f.degree()).sum::<usize>();
    // Matrix from independent homogeneous coefficients to all free transcript coefficients.
    let mut image = Vec::new();
    for basis in 0..dimension {
        let mut free = vec![F::ZERO; dimension];
        free[basis] = F::ONE;
        let mask = SteleUMask::homogeneous(fs.clone(), &free).unwrap();
        mask.validate_homogeneous().unwrap();
        assert_eq!(boolean_sum(&mask, &[]), F::ZERO);
        let mut coordinates = Vec::new();
        for (i, f) in fs.iter().enumerate() {
            let g = mask.round_univariate(i, &point[..i]);
            // Given the previous claim, phi(g) fixes coefficient 1 for Plain and 0 otherwise.
            let fixed = usize::from(matches!(f, Plain { .. }));
            coordinates.extend(
                g.into_iter()
                    .enumerate()
                    .filter(|(index, _)| *index != fixed)
                    .map(|(_, x)| x),
            );
        }
        assert_eq!(coordinates.len(), dimension);
        image.push(coordinates);
    }
    for j in 0..dimension {
        let pivot = (j..dimension)
            .find(|&i| image[i][j] != F::ZERO)
            .expect("all transcript directions must be attainable");
        image.swap(j, pivot);
        let inverse = image[j][j].inv().unwrap();
        let (done, todo) = image.split_at_mut(j + 1);
        let pivot_row = &done[j];
        for row in todo {
            let factor = row[j] * inverse;
            for l in j..dimension {
                row[l] -= factor * pivot_row[l];
            }
        }
    }
}

fn check_transcripts<F: ExtensionField>() {
    // Degenerate challenges can occur on a legal transcript. They must preserve the rank as well.
    let point = [F::ZERO, F::ONE, scalar(13), F::ZERO];
    check_bijection(
        vec![
            AtZero { degree: 2 },
            Equality {
                z: F::ZERO,
                degree: 3,
            },
            Plain { degree: 4 },
            Plain { degree: 5 },
        ],
        &point,
    );
    check_bijection(
        vec![
            AtZero { degree: 5 },
            Equality {
                z: scalar(9),
                degree: 4,
            },
            Equality {
                z: F::ONE,
                degree: 3,
            },
            AtZero { degree: 2 },
        ],
        &point,
    );
    // Regression: the first round evaluation at zero must admit a nonzero mask in the plain protocol.
    check_bijection(vec![Plain { degree: 2 }; 4], &point);
}

#[test]
fn ext12_and_ext16_rounds_match_direct_tensor_contractions() {
    check_contractions::<Ext12M31>();
    check_contractions::<Ext16M31>();
}

#[test]
fn homogeneous_masks_span_all_legal_round_transcripts() {
    check_transcripts::<Ext12M31>();
    check_transcripts::<Ext16M31>();
}

#[test]
fn coefficient_widths_shapes_constraints_and_packing() {
    type M = SteleUMask<Ext12M31>;
    assert_eq!(M::required_scalars(&[3; 28]), 57);
    assert_eq!(M::required_scalars(&[4; 28]), 85);
    for n in [7, 8, 31] {
        M::validate_packing(n).unwrap();
    }
    assert!(matches!(
        M::validate_packing(6),
        Err(MaskLedgerError::MaskCodeRateTooHigh {
            mask_log_n: 6,
            min_required: 7
        })
    ));
    let zero = Ext12M31::ZERO;
    let one = Ext12M31::ONE;
    assert!(M::new_checked(vec![]).is_err());
    assert!(M::new_checked(vec![vec![zero; 2]]).is_err());
    assert!(M::with_functionals(vec![Plain { degree: 2 }], vec![vec![zero; 4]]).is_err());
    assert!(M::with_functionals(vec![Plain { degree: usize::MAX }], vec![vec![]]).is_err());
    assert!(M::homogeneous(vec![Plain { degree: usize::MAX }], &[]).is_err());
    assert!(M::homogeneous(vec![AtZero { degree: 2 }; 2], &[zero; 3]).is_err());
    assert!(M::homogeneous(vec![AtZero { degree: 2 }; 2], &[zero; 5]).is_err());
    assert!(matches!(
        M::new_checked(vec![vec![one; 3], vec![zero; 3]]),
        Err(MaskLedgerError::NonZeroInteriorConstantTerm { round: 0 })
    ));
    // The unweighted sum phi(w0)+phi(w1) is zero. The true two-variable sum is -1.
    let corrected =
        M::new_checked(vec![vec![zero, zero, one], vec![-one.halve(), zero, zero]]).unwrap();
    assert_eq!(corrected.total_hypercube_sum(), -one);
    assert!(corrected.validate_homogeneous().is_err());
}
