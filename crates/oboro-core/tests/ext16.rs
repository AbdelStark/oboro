use oboro_core::{
    Ext12M31, Ext16M31, ExtScalar, ExtensionField, INV12_M31, INV3_M31, INV45_M31, INV5_M31, M31,
    M31_PRIME, QM31,
};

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

fn sample(i: usize) -> Ext16M31 {
    // Include 0, 1 and p - 1 limbs among scattered values.
    Ext16M31::from_m31_limbs(std::array::from_fn(|j| {
        let x = (i * 16 + j) as u64;
        M31::new(match x % 7 {
            0 => 0,
            1 => 1,
            2 => M31_PRIME - 1,
            _ => (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 33) as u32 % M31_PRIME,
        })
    }))
}

#[test]
fn deferred_interpolation_dot_equals_summed_products() {
    for len in [0, 1, 2, 7, 64, 1000] {
        let a: Vec<_> = (0..len).map(sample).collect();
        let b: Vec<_> = (0..len).map(|i| sample(3 * i + 11)).collect();
        let expected = a
            .iter()
            .zip(&b)
            .fold(Ext16M31::ZERO, |s, (&x, &y)| s + x.mul_schoolbook(y));
        assert_eq!(Ext16M31::dot(&a, &b), expected, "length {len}");
    }
}

#[test]
#[ignore = "timing only: cargo test --release -p oboro-core --test ext16 dot_timing -- --ignored --nocapture"]
fn dot_timing() {
    let n = 1 << 18;
    let a: Vec<_> = (0..n).map(sample).collect();
    let b: Vec<_> = (0..n).map(|i| sample(i + 5)).collect();
    let t = std::time::Instant::now();
    let folded = a
        .iter()
        .zip(&b)
        .fold(Ext16M31::ZERO, |s, (&x, &y)| s + x * y);
    let fold_time = t.elapsed();
    let t = std::time::Instant::now();
    let dot = Ext16M31::dot(&a, &b);
    let dot_time = t.elapsed();
    assert_eq!(dot, folded);
    println!("{n} products: fold {fold_time:?}, deferred dot {dot_time:?}");
}
