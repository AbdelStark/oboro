//! RFC-0013 finite-field boundaries and seeded full-width tower properties.

#[path = "../../../tests/support/seeded.rs"]
mod seeded;

use oboro_core::wire::{WireCursor, WireError};
use oboro_core::{Ext12M31, Ext16M31, CM31, HALF_M31, M31, M31_PRIME, QM31};
use seeded::Seeded;
use std::fmt::Debug;
use std::ops::{Add, Mul, Neg};

#[test]
fn canonical_boundary_arithmetic_matches_signed_integer_remainders() {
    let p = i64::from(M31_PRIME);
    let edges = [0, 1, 2, HALF_M31, HALF_M31 + 1, p - 2, p - 1];
    let centered = [0, 1, 2, HALF_M31, -HALF_M31, -2, -1];
    for (&x, expected_center) in edges.iter().zip(centered) {
        let raw = x as u32;
        let a = M31::from_canonical_checked(raw).unwrap();
        assert_eq!(a.value(), raw);
        assert_eq!(a.to_centered_i64(), expected_center);
        assert_eq!(M31::from_i64(expected_center), a);
        assert_eq!(WireCursor::new(&raw.to_le_bytes()).read_m31(), Ok(a));
        assert_eq!(i64::from((-a).value()), (-x).rem_euclid(p));
        assert_eq!(i64::from(a.double().value()), (2 * x) % p);
        assert_eq!(i64::from(a.halve().value()), (x * (HALF_M31 + 1)) % p);
        if x == 0 {
            assert_eq!(a.inv(), None);
        } else {
            assert_eq!((x * i64::from(a.inv().unwrap().value())) % p, 1);
        }
        for y in edges {
            let b = M31::new(y as u32);
            assert_eq!(i64::from((a + b).value()), (x + y) % p);
            assert_eq!(i64::from((a - b).value()), (x - y).rem_euclid(p));
            assert_eq!(i64::from((a * b).value()), (x * y) % p);
        }
    }
    for raw in [0x7fff_ffffu32, 0x8000_0000, u32::MAX] {
        assert_eq!(M31::from_canonical_checked(raw), None);
        assert_eq!(
            WireCursor::new(&raw.to_le_bytes()).read_m31(),
            Err(WireError::NonCanonicalM31 { raw })
        );
        assert_eq!(M31::new(raw).value(), raw % M31_PRIME);
    }
}

#[test]
fn seeded_case_replays_across_a_counter_boundary() {
    let mut random = Seeded::new("field-stream", 7);
    assert_eq!(random.next_u32(), 0xa062_ff70);
    for _ in 1..15 {
        random.next_u32();
    }
    assert_eq!(random.next_u32(), 0xd629_1e31);
    assert_eq!(random.next_u32(), 0xc6c4_28f6);
}

fn limb_triples<const N: usize>(family: &str, check: impl Fn(usize, [[M31; N]; 3])) {
    let count = seeded::cases();
    for case in 0..count {
        let mut random = Seeded::new(family, case);
        let triple = std::array::from_fn(|_| {
            std::array::from_fn(|_| M31::new(random.index(M31_PRIME as usize) as u32))
        });
        check(case, triple);
    }
    let edges = [M31::ZERO, M31::ONE, -M31::ONE];
    let vectors = [
        [M31::ZERO; N],
        [M31::ONE; N],
        [-M31::ONE; N],
        std::array::from_fn(|i| edges[i % edges.len()]),
    ];
    for (i, &a) in vectors.iter().enumerate() {
        for (j, &b) in vectors.iter().enumerate() {
            let c = vectors[(i + j + 1) % vectors.len()];
            check(count + i * vectors.len() + j, [a, b, c]);
        }
    }
}

fn field_laws<F>(case: usize, [a, b, c]: [F; 3], zero: F, one: F, inverse_product: Option<F>)
where
    F: Copy + Debug + Eq + Add<Output = F> + Neg<Output = F> + Mul<Output = F>,
{
    assert_eq!(a + b, b + a, "addition commutativity, case {case}");
    assert_eq!(
        (a + b) + c,
        a + (b + c),
        "addition associativity, case {case}"
    );
    assert_eq!(a + zero, a, "additive identity, case {case}");
    assert_eq!(a + -a, zero, "additive inverse, case {case}");
    assert_eq!(a * b, b * a, "multiplication commutativity, case {case}");
    assert_eq!(
        (a * b) * c,
        a * (b * c),
        "multiplication associativity, case {case}"
    );
    assert_eq!(a * one, a, "multiplicative identity, case {case}");
    assert_eq!(
        inverse_product,
        (a != zero).then_some(one),
        "multiplicative inverse, case {case}"
    );
    assert_eq!(a * (b + c), a * b + a * c, "distributivity, case {case}");
}

#[test]
fn ext12_products_match_schoolbook_and_flat_gaussian_on_seeded_and_boundary_limbs() {
    limb_triples("ext12-k2xt3", |case, limbs| {
        let [a, b, c] = limbs.map(Ext12M31::from_m31_limbs);
        let gaussian = |x: Ext12M31, y: Ext12M31| {
            Ext12M31::from_gaussian_w6(x.to_gaussian_w6() * y.to_gaussian_w6())
        };
        let product = gaussian(a, b);
        assert_eq!(a.mul_k2xt3(b), product, "K2×T3, case {case}");
        assert_eq!(a.mul_schoolbook(b), product, "schoolbook, case {case}");
        assert_eq!(a * b, product, "multiplication operator, case {case}");
        assert_eq!(
            Ext12M31::from_le_bytes(&a.to_le_bytes()),
            Some(a),
            "wire, case {case}"
        );
        field_laws(
            case,
            [a, b, c],
            Ext12M31::ZERO,
            Ext12M31::ONE,
            a.inv().map(|inverse| gaussian(a, inverse)),
        );

        // Exercise the underlying tower on the same independent coordinates.
        let quartics = [a.0[0], b.0[0], c.0[0]];
        field_laws(
            case,
            quartics,
            QM31::ZERO,
            QM31::ONE,
            quartics[0].inv().map(|inverse| quartics[0] * inverse),
        );
        let complexes = quartics.map(|q| q.c0);
        field_laws(
            case,
            complexes,
            CM31::ZERO,
            CM31::ONE,
            complexes[0].inv().map(|inverse| complexes[0] * inverse),
        );
        let base = complexes.map(|v| v.re);
        field_laws(
            case,
            base,
            M31::ZERO,
            M31::ONE,
            base[0].inv().map(|inverse| base[0] * inverse),
        );
    });
}

// Flatten the tower to CM31[z]/(z^8 - (2+i)) so the oracle uses neither
// quartic coefficient multiplication nor the implementation's z^4 -> u fold.
fn gaussian_product(a: Ext16M31, b: Ext16M31) -> Ext16M31 {
    fn coefficients(a: Ext16M31) -> [CM31; 8] {
        let [a, b, c, d] = a.0;
        [a.c0, b.c0, c.c0, d.c0, a.c1, b.c1, c.c1, d.c1]
    }
    let mut product = [CM31::ZERO; 15];
    let b = coefficients(b);
    for (j, x) in coefficients(a).into_iter().enumerate() {
        for (k, y) in b.iter().enumerate() {
            product[j + k] = product[j + k] + x * *y;
        }
    }
    for k in 8..15 {
        product[k - 8] = product[k - 8] + CM31::new(M31::TWO, M31::ONE) * product[k];
    }
    Ext16M31(std::array::from_fn(|i| {
        QM31::new(product[i], product[i + 4])
    }))
}

#[test]
fn ext16_products_match_schoolbook_and_flat_gaussian_on_seeded_and_boundary_limbs() {
    limb_triples("ext16-toom4", |case, limbs| {
        let [a, b, c] = limbs.map(Ext16M31::from_m31_limbs);
        for scalar in [M31::ZERO, M31::ONE, -M31::ONE, limbs[1][0]] {
            let expected = limbs[0].map(|x| {
                (u64::from(x.value()) * u64::from(scalar.value()) % u64::from(M31_PRIME)) as u32
            });
            assert_eq!(a.scale_m31(scalar).to_m31_limbs().map(M31::value), expected);
        }
        let product = gaussian_product(a, b);
        assert_eq!(a.mul_toom4(b), product, "Toom-4, case {case}");
        assert_eq!(a.mul_schoolbook(b), product, "schoolbook, case {case}");
        assert_eq!(a * b, product, "multiplication operator, case {case}");
        assert_eq!(
            Ext16M31::from_le_bytes(&a.to_le_bytes()),
            Some(a),
            "wire, case {case}"
        );
        field_laws(
            case,
            [a, b, c],
            Ext16M31::ZERO,
            Ext16M31::ONE,
            a.inv().map(|inverse| gaussian_product(a, inverse)),
        );
    });
}
