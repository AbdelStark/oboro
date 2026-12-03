use oboro_core::{
    Ext12M31, Ext16M31, ExtScalar, ExtensionField, CM31, INV12_M31, INV3_M31, INV45_M31, INV5_M31,
    M31, M31_PRIME, QM31,
};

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
fn full_width_products_inverses_and_field_laws() {
    let mut seed = 0x9841_02ab_d928_fa10u64;
    let mut sample = || {
        Ext16M31::from_m31_limbs(std::array::from_fn(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            M31::from_u64(seed)
        }))
    };
    for _ in 0..64 {
        let (a, b, c) = (sample(), sample(), sample());
        let expected = gaussian_product(a, b);
        assert_eq!(a.mul_toom4(b), expected);
        assert_eq!(a.mul_schoolbook(b), expected);
        assert_eq!(a * b, expected);
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a * (b * c), (a * b) * c);
        assert_eq!(gaussian_product(a, a.inv().unwrap()), Ext16M31::ONE);
    }
    assert_eq!(Ext16M31::ZERO.inv(), None);
}

#[test]
fn generator_relation_and_exact_frobenius_order() {
    let z = Ext16M31::Z;
    assert_eq!(
        z.pow(4),
        Ext16M31([QM31::U, QM31::ZERO, QM31::ZERO, QM31::ZERO])
    );
    let mut conjugate = z;
    for _ in 1..16 {
        conjugate = conjugate.pow(u64::from(M31_PRIME));
        assert_ne!(conjugate, z);
    }
    assert_eq!(conjugate.pow(u64::from(M31_PRIME)), z);
}

#[test]
fn interpolation_divisors_have_their_declared_inverses() {
    for (d, inv) in [
        (3u64, INV3_M31),
        (5, INV5_M31),
        (12, INV12_M31),
        (45, INV45_M31),
    ] {
        assert!(inv < M31_PRIME);
        assert_eq!(d * u64::from(inv) % u64::from(M31_PRIME), 1);
    }
}

#[test]
fn all_sixteen_wire_limbs_are_canonical_and_in_basis_order() {
    let limbs = std::array::from_fn(|i| M31::new(M31_PRIME - 1 - i as u32));
    let element = Ext16M31::from_m31_limbs(limbs);
    for (i, q) in element.0.iter().enumerate() {
        assert_eq!(q.to_m31_array(), limbs[i * 4..i * 4 + 4]);
    }
    assert_eq!(element.to_m31_limbs(), limbs);
    let bytes = element.to_le_bytes();
    assert_eq!(Ext16M31::from_le_bytes(&bytes), Some(element));
    for (i, limb) in limbs.iter().enumerate() {
        let range = 4 * i..4 * i + 4;
        assert_eq!(bytes[range.clone()], limb.value().to_le_bytes());
        for raw in [M31_PRIME, M31_PRIME + 1, u32::MAX] {
            let mut bad = bytes;
            bad[range.clone()].copy_from_slice(&raw.to_le_bytes());
            assert_eq!(Ext16M31::from_le_bytes(&bad), None);
        }
    }
}

fn check_generic_field<F: ExtensionField>(degree: usize, element: F) {
    assert_eq!(F::DEGREE, degree);
    assert_eq!(F::WIRE_BYTES, 4 * degree);
    assert_eq!(F::ZERO, F::default());
    assert_eq!(F::from_i64(-1), -F::ONE);
    assert_eq!(F::from_m31(M31::TWO), F::ONE + F::ONE);
    assert_eq!(element.halve().scale_m31(M31::TWO), element);
    let square = element.pow(2);
    let mut value = element;
    value *= element;
    assert_eq!(value, square);
    value += element;
    value -= square;
    assert_eq!(value, element);
    assert_eq!(element * element.inv().unwrap(), F::ONE);
    let mut wire = vec![0x42];
    element.write_le_bytes(&mut wire);
    assert_eq!(wire.len(), 1 + F::WIRE_BYTES);
    assert_eq!(wire[0], 0x42);
    assert_eq!(F::read_le_bytes(&wire[1..]), Some(element));
    assert_eq!(F::read_le_bytes(&wire[2..]), None);
    assert_eq!(F::read_le_bytes(&wire), None);
}

#[test]
fn both_runtime_variants_implement_the_field_contract() {
    for scalar in [ExtScalar::Ext12(Ext12M31::W), ExtScalar::Ext16(Ext16M31::Z)] {
        match scalar {
            ExtScalar::Ext12(x) => check_generic_field(12, x),
            ExtScalar::Ext16(x) => check_generic_field(16, x),
        }
    }
}
