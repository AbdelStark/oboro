use super::*;
use NativeFpError::{EnclosureMismatch, InvalidEncoding, NonFinite, Shape};

const ONE: u16 = 0x3f80;
const TWO: u16 = 0x4000;
const THREE: u32 = 0x4040_0000;

#[test]
fn endpoints_are_inclusive_with_the_spacing_of_each_served_binade() {
    // x=1, gamma=2 and epsilon=3 give an exact reference of one.
    for sign in [0, 0x8000] {
        let accepts =
            |epsilon, y| verify_public_bf16_rmsnorm(&[ONE], &[TWO | sign], epsilon, &[y | sign]);
        for y in [ONE - 1, ONE, ONE + 1] {
            assert_eq!(accepts(THREE, y), Ok(()));
        }
        for y in [ONE - 2, ONE + 2] {
            assert_eq!(accepts(THREE, y), Err(EnclosureMismatch));
        }
        // Move the true real result just past a formerly exact endpoint.
        assert_eq!(accepts(THREE - 1, ONE - 1), Err(EnclosureMismatch));
        assert_eq!(accepts(THREE + 1, ONE + 1), Err(EnclosureMismatch));
        assert_eq!(accepts(THREE + 1, ONE - 1), Ok(()));
        assert_eq!(accepts(THREE - 1, ONE + 1), Ok(()));

        // From 1 the tolerance extends down *two* representable values.
        assert_eq!(
            verify_public_bf16_rmsnorm(&[ONE], &[(TWO - 2) | sign], THREE, &[ONE | sign]),
            Ok(())
        );
        assert_eq!(
            verify_public_bf16_rmsnorm(&[ONE], &[(TWO - 3) | sign], THREE, &[ONE | sign]),
            Err(EnclosureMismatch)
        );
    }
}

#[test]
fn signed_intervals_at_zero_and_in_the_subnormal_range() {
    for sign in [0, 0x8000] {
        for x in [0, 0x8000] {
            for y in [sign, 1 | sign] {
                assert_eq!(verify_public_bf16_rmsnorm(&[x], &[0x7f7f], 1, &[y]), Ok(()));
            }
            assert_eq!(
                verify_public_bf16_rmsnorm(&[x], &[ONE], 1, &[2 | sign]),
                Err(EnclosureMismatch)
            );
        }
        // Nonzero reference with magnitude half the least subnormal.
        for y in [0, 0x8000, 1 | sign] {
            assert_eq!(
                verify_public_bf16_rmsnorm(&[ONE], &[1 | sign], THREE, &[y]),
                Ok(())
            );
        }
        assert_eq!(
            verify_public_bf16_rmsnorm(&[ONE], &[1 | sign], THREE, &[1 | (sign ^ 0x8000)]),
            Err(EnclosureMismatch)
        );
    }
    // The sign of both factors contributes to the reference.
    assert_eq!(
        verify_public_bf16_rmsnorm(&[0xbf80], &[0xc000], THREE, &[ONE]),
        Ok(())
    );
}

#[test]
fn extreme_exponents_and_epsilon_sticky_bit_at_maximum_width() {
    const MAX: u16 = 0x7f7f;
    let d = MAX_NATIVE_DOT_LEN;
    let x = vec![MAX; d];
    let gain = vec![ONE; d];
    let mut served = vec![ONE; d];
    // For every channel the reference is strictly less than 1. Its
    // displacement is too small to see after adding epsilon in binary64.
    assert_eq!(verify_public_bf16_rmsnorm(&x, &gain, 1, &served), Ok(()));
    served[d - 1] = ONE - 1;
    assert_eq!(verify_public_bf16_rmsnorm(&x, &gain, 1, &served), Ok(()));
    served[d - 1] = ONE + 1;
    assert_eq!(
        verify_public_bf16_rmsnorm(&x, &gain, 1, &served),
        Err(EnclosureMismatch)
    );
    for sign in [0, 0x8000] {
        assert_eq!(
            verify_public_bf16_rmsnorm(&[MAX], &[MAX | sign], 1, &[MAX | sign]),
            Ok(())
        );
        assert_eq!(
            verify_public_bf16_rmsnorm(&[1], &[1 | sign], 0x7f7f_ffff, &[sign]),
            Ok(())
        );
    }
    // Concentrating all input mass in one lane yields nearly twice maxfinite.
    assert_eq!(
        verify_public_bf16_rmsnorm(&[MAX, 0, 0, 0], &[MAX; 4], 1, &[MAX, 0, 0, 0]),
        Err(EnclosureMismatch)
    );
}

#[test]
fn rejects_malformed_parameters_and_nonfinite_words() {
    let check = verify_public_bf16_rmsnorm;
    assert_eq!(check(&[], &[], THREE, &[]), Err(Shape));
    assert_eq!(check(&[ONE], &[ONE, ONE], THREE, &[ONE]), Err(Shape));
    assert_eq!(check(&[ONE], &[ONE], THREE, &[]), Err(Shape));
    let long = vec![ONE; MAX_NATIVE_DOT_LEN + 1];
    assert_eq!(check(&long, &long, THREE, &long), Err(Shape));
    for eps in [0, 0x8000_0000, 0x8000_0001, 0xbf80_0000] {
        assert_eq!(check(&[ONE], &[ONE], eps, &[ONE]), Err(InvalidEncoding));
    }
    for eps in [0x7f80_0000, 0xff80_0000, 0x7fc0_0001] {
        assert_eq!(check(&[ONE], &[ONE], eps, &[ONE]), Err(NonFinite));
    }
    for bad in [0x7f80, 0xff80, 0x7f81] {
        assert_eq!(check(&[bad], &[ONE], THREE, &[ONE]), Err(NonFinite));
        assert_eq!(check(&[ONE], &[bad], THREE, &[ONE]), Err(NonFinite));
        assert_eq!(check(&[ONE], &[ONE], THREE, &[bad]), Err(NonFinite));
    }
}

#[test]
fn compares_mixed_rows_to_an_independent_small_integer_oracle() {
    let mut seed = 0xd1a6_e352u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 10
    };
    let word = |n: i32| ((n as f32).to_bits() >> 16) as u16;
    let signed = |u: u32| (1 + (u % 15) as i32) * if u & 0x10 == 0 { 1 } else { -1 };
    for _ in 0..96 {
        let d = 2 + (draw() % 11) as usize;
        let x: Vec<_> = (0..d).map(|_| signed(draw())).collect();
        let gain: Vec<_> = (0..d).map(|_| signed(draw())).collect();
        let eps_quarters = 1 + (draw() % 16) as i32;
        let eps = (eps_quarters as f32 * 0.25).to_bits();
        let norm4 = 4 * x.iter().map(|n| n * n).sum::<i32>() + (d as i32) * eps_quarters;
        let x_words: Vec<_> = x.iter().copied().map(word).collect();
        let g_words: Vec<_> = gain.iter().copied().map(word).collect();
        // Approximate estimates select candidate bit patterns only. The oracle
        // independently decides acceptance using signed integers on a 2^-20 grid.
        let center: Vec<_> = x
            .iter()
            .zip(&gain)
            .map(|(&x, &g)| {
                let estimate = f64::from(2 * x * g) * (d as f64 / f64::from(norm4)).sqrt();
                ((estimate as f32).to_bits() >> 16) as u16
            })
            .collect();
        let mut candidate = center.clone();
        for i in 0..d {
            for delta in -2..=2i32 {
                candidate[i] = (i32::from(center[i]) + delta) as u16;
                let bits = candidate[i];
                let y = f32::from_bits(u32::from(bits) << 16);
                let scaled_y = (y * 1_048_576.0) as i128;
                let ulp = 1i128 << (i32::from((bits >> 7) & 255) - 134 + 20);
                let n = i128::from(x[i] * gain[i]);
                let target = 4 * n * n * d as i128 * (1i128 << 40);
                let center_in_ref_sign = scaled_y * n.signum();
                let lo = (center_in_ref_sign - ulp).max(0);
                let hi = center_in_ref_sign + ulp;
                let expected = hi >= 0
                    && lo * lo * i128::from(norm4) <= target
                    && target <= hi * hi * i128::from(norm4);
                let result = verify_public_bf16_rmsnorm(&x_words, &g_words, eps, &candidate);
                assert_eq!(
                    result,
                    if expected {
                        Ok(())
                    } else {
                        Err(EnclosureMismatch)
                    }
                );
            }
            candidate[i] = center[i];
        }
    }
}
