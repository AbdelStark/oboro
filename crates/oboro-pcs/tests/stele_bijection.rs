//! Exact counts for the RFC-0004 §1.1 mask transform over F3 and F5.
//! Three rounds (Plain, Equality, AtZero) have effective degrees (2, 1, 1).
//! Their five unrestricted coefficients give p^5 transcripts across all initial
//! claims, and p^4 transcripts when the public claim is fixed. These counts
//! concern the algebraic round messages for fixed verifier challenges.

use oboro_core::Ext12M31;
use oboro_pcs::{RoundFunctional, SteleUMask};

#[derive(Clone, Copy)]
struct Challenges {
    eq: i32,
    x: i32,
    y: i32,
}

#[derive(Clone, Copy)]
struct Transcript {
    claim: i32,
    x: [i32; 3],
    y: [i32; 2],
    z: [i32; 2],
}

impl Transcript {
    // Applying each round's functional must recover the previous claim.
    // The omitted coordinates x[1], y[0] and z[0] have coefficients 1 in
    // these three equations. Hence the index identifies the entire transcript.
    fn checked_index(self, p: i32, q: Challenges) -> usize {
        let [a, b, c] = self.x;
        assert_eq!((2 * a + b + c - self.claim).rem_euclid(p), 0);
        let at_x = a + q.x * (b + c * q.x);
        assert_eq!((self.y[0] + q.eq * self.y[1] - at_x).rem_euclid(p), 0);
        assert_eq!((self.z[0] - self.y[0] - q.y * self.y[1]).rem_euclid(p), 0);
        [self.claim, a, c, self.y[1], self.z[1]]
            .into_iter()
            .fold(0usize, |idx, v| idx * p as usize + v.rem_euclid(p) as usize)
    }

    fn plus(self, mask: Self) -> Self {
        Self {
            claim: self.claim + mask.claim,
            x: core::array::from_fn(|i| self.x[i] + mask.x[i]),
            y: core::array::from_fn(|i| self.y[i] + mask.y[i]),
            z: core::array::from_fn(|i| self.z[i] + mask.z[i]),
        }
    }
}

// U(X,Y,Z) = aX + bX² + cY + d + eZ. Both interior constants are fixed
// to zero and the Equality and AtZero companions are 1. Compute the three
// messages directly by reducing the remaining variables of this polynomial.
fn mask_transcript([a, b, c, d, e]: [i32; 5], q: Challenges) -> Transcript {
    let suffix = d + q.eq * c;
    let prefix = q.x * (a + q.x * b);
    Transcript {
        claim: a + b + 2 * suffix,
        x: [suffix, a, b],
        y: [d + prefix, c],
        z: [d + prefix + q.y * c, e],
    }
}

// H(X,Y,Z) = hX + w(X²-X)(1+Y)(1+Z) has public claim h for every
// secret w. Its mixed term gives a witness outside the separable mask family.
fn witness_transcript(h: i32, w: i32, q: Challenges) -> Transcript {
    let suffix = w * (1 + q.eq);
    let prefix = w * q.x * (q.x - 1);
    Transcript {
        claim: h,
        x: [0, h - suffix, suffix],
        y: [h * q.x + prefix, prefix],
        z: [h * q.x + prefix * (1 + q.y), prefix * (1 + q.y)],
    }
}

fn tape(mut index: i32, p: i32) -> [i32; 5] {
    core::array::from_fn(|_| {
        let coordinate = index % p;
        index /= p;
        coordinate
    })
}

fn check_distributions(p: i32, expected: usize) {
    assert_eq!(expected, p.pow(5) as usize);
    let fiber = expected / p as usize;
    for eq in 0..p {
        // The five indexed coordinates are independent of x and y. Count
        // every tape once per equality weight at a non-Boolean prefix.
        let prefix = Challenges { eq, x: 2, y: 2 };
        let mut counts = vec![0u16; expected];
        for i in 0..expected {
            let mask = mask_transcript(tape(i as i32, p), prefix);
            counts[mask.checked_index(p, prefix)] += 1;
        }
        assert!(counts.iter().all(|&count| count == 1));

        // Coordinates and consistency equations are linear in the tape. Check all
        // five basis vectors at every prefix, including Boolean challenges.
        for basis in 0..5 {
            let mut unit = [0; 5];
            unit[basis] = 1;
            let index = mask_transcript(unit, prefix).checked_index(p, prefix);
            for x in 0..p {
                for y in 0..p {
                    let q = Challenges { eq, x, y };
                    assert_eq!(mask_transcript(unit, q).checked_index(p, q), index);
                }
            }
        }
    }

    // At fixed h, adding any admissible witness transcript translates the four
    // free coordinates in F_p^4 bijectively. Check the full translated counts
    // for every witness and public claim of the mixed polynomial H above.
    let q = Challenges { eq: 1, x: 2, y: 1 };
    let masks: Vec<_> = (0..expected)
        .map(|i| mask_transcript(tape(i as i32, p), q))
        .filter(|m| m.claim.rem_euclid(p) == 0)
        .collect();
    assert_eq!(masks.len(), fiber);
    for h in 0..p {
        for w in 0..p {
            let witness = witness_transcript(h, w, q);
            let mut counts = vec![0u16; fiber];
            for &mask in &masks {
                let index = witness.plus(mask).checked_index(p, q);
                assert_eq!(index / fiber, h as usize);
                counts[index % fiber] += 1;
            }
            assert!(counts.iter().all(|&count| count == 1));
        }
    }
}

#[test]
fn f3_has_243_transcripts_and_81_per_public_claim() {
    check_distributions(3, 243);
}

#[test]
fn f5_has_3125_transcripts_and_625_per_public_claim() {
    check_distributions(5, 3125);
}

#[test]
fn mask_transform_agrees_with_the_implemented_rounds_on_each_basis_vector() {
    use RoundFunctional::{AtZero, Equality, Plain};
    let scalar = |v: i32| Ext12M31::from_i64(i64::from(v));
    let q = Challenges { eq: 2, x: 3, y: 4 };
    for basis in 0..5 {
        let mut unit = [0; 5];
        unit[basis] = 1;
        let [a, b, c, d, e] = unit;
        let g = mask_transcript(unit, q);
        // Actual supported degree-two rows. Setting the two leading quadratic
        // coefficients to zero selects the affine rounds of the finite model.
        // These basis images are small integers, so no M31 reduction occurs.
        let mask = SteleUMask::with_functionals(
            vec![
                Plain { degree: 2 },
                Equality {
                    degree: 2,
                    z: scalar(q.eq),
                },
                AtZero { degree: 2 },
            ],
            vec![
                [0, a, b].map(scalar).to_vec(),
                [0, c, 0].map(scalar).to_vec(),
                [d, e, 0].map(scalar).to_vec(),
            ],
        )
        .unwrap();
        let point = [scalar(q.x), scalar(q.y), scalar(2)];
        assert_eq!(mask.total_hypercube_sum(), scalar(g.claim));
        assert_eq!(mask.round_univariate(0, &[]), g.x.map(scalar));
        assert_eq!(
            mask.round_univariate(1, &point[..1]),
            [g.y[0], g.y[1], 0].map(scalar)
        );
        assert_eq!(
            mask.round_univariate(2, &point[..2]),
            [g.z[0], g.z[1], 0].map(scalar)
        );
        // The AtZero/PSC endpoint challenge used here is nonzero.
        assert_eq!(mask.eval_full(&point), scalar(g.z[0] + 2 * g.z[1]));
    }
}
