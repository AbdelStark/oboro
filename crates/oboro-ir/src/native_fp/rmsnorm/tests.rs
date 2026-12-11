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

fn exact_rmsnorm_reference(
    x: &[u16],
    gamma: &[u16],
    epsilon_bits: u32,
    served: &[u16],
) -> Result<(), NativeFpError> {
    let d = x.len();
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&d) || gamma.len() != d || served.len() != d {
        return Err(Shape);
    }
    let (epsilon, epsilon_exp) = binary32_scale(epsilon_bits)?;
    if epsilon <= 0 {
        return Err(InvalidEncoding);
    }
    let mut denominator = ExactDot::default();
    denominator.add(epsilon * d as i128, epsilon_exp)?;
    for &word in x {
        let (m, e) = decode(word)?;
        denominator.add(i128::from(m * m), 2 * (i32::from(e) - 134))?;
    }
    for ((&word, &gain), &candidate) in x.iter().zip(gamma).zip(served) {
        let (mx, ex) = decode(word)?;
        let (mg, eg) = decode(gain)?;
        let (my, ey) = decode(candidate)?;
        let numerator = mx * mg;
        let exponent = 2 * (i32::from(ex) + i32::from(eg) - i32::from(ey) - 134);
        let square = numerator.unsigned_abs().pow(2) * d as u64;
        let compare_endpoint = |endpoint: i64| -> Result<Ordering, NativeFpError> {
            let signs = endpoint.signum().cmp(&numerator.signum());
            if signs != Ordering::Equal || endpoint == 0 {
                return Ok(signs);
            }
            let magnitudes = denominator.cmp_scaled_nonnegative(
                endpoint.unsigned_abs().pow(2),
                square,
                exponent,
            )?;
            Ok(if endpoint < 0 {
                magnitudes.reverse()
            } else {
                magnitudes
            })
        };
        if compare_endpoint(my - 1)?.is_gt() || compare_endpoint(my + 1)?.is_lt() {
            return Err(EnclosureMismatch);
        }
    }
    Ok(())
}

#[test]
fn certified_fast_path_matches_exact_dot_oracle_at_llama_width_and_boundaries() {
    let mut seed = 0x51a7_9b3c_d4e5_f601u64;
    let mut draw = || {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let d = 4096usize;
    let eps = 1e-5f32.to_bits();
    let x: Vec<u16> = (0..d)
        .map(|_| {
            let s = ((draw() & 1) as u16) << 15;
            let exp = (118 + (draw() % 18) as u16) << 7;
            let frac = (draw() & 0x7f) as u16;
            s | exp | frac
        })
        .collect();
    let gamma: Vec<u16> = (0..d)
        .map(|_| {
            let s = ((draw() & 1) as u16) << 15;
            let exp = (122 + (draw() % 10) as u16) << 7;
            let frac = (draw() & 0x7f) as u16;
            s | exp | frac
        })
        .collect();
    let mean_sq: f64 = x
        .iter()
        .map(|&w| {
            let v = f64::from(f32::from_bits(u32::from(w) << 16));
            v * v
        })
        .sum::<f64>()
        / (d as f64)
        + f64::from(f32::from_bits(eps));
    let inv_rms = 1.0 / mean_sq.sqrt();
    let served: Vec<u16> = x
        .iter()
        .zip(&gamma)
        .map(|(&xw, &gw)| {
            let xf = f64::from(f32::from_bits(u32::from(xw) << 16));
            let gf = f64::from(f32::from_bits(u32::from(gw) << 16));
            let y = (xf * gf * inv_rms) as f32;
            (y.to_bits() >> 16) as u16
        })
        .collect();
    assert_eq!(
        verify_public_bf16_rmsnorm(&x, &gamma, eps, &served),
        exact_rmsnorm_reference(&x, &gamma, eps, &served)
    );
    assert_eq!(verify_public_bf16_rmsnorm(&x, &gamma, eps, &served), Ok(()));

    // Perturb individual lanes across +/-1, +/-2 ULPs and check exact parity with ExactDot.
    let mut trial = served.clone();
    for idx in [0usize, 1, 7, 1023, 2048, 4095] {
        for delta in [-2i32, -1, 1, 2] {
            trial[idx] = (i32::from(served[idx]) + delta) as u16;
            assert_eq!(
                verify_public_bf16_rmsnorm(&x, &gamma, eps, &trial),
                exact_rmsnorm_reference(&x, &gamma, eps, &trial),
                "idx={idx} delta={delta}"
            );
        }
        trial[idx] = served[idx];
    }

    // NonFinite in x[d - 1] must still take precedence over an EnclosureMismatch at lane 0.
    let mut bad_x = x.clone();
    bad_x[d - 1] = 0x7f80;
    let mut bad_y = served.clone();
    bad_y[0] ^= 0x8000;
    assert_eq!(
        verify_public_bf16_rmsnorm(&bad_x, &gamma, eps, &bad_y),
        Err(NonFinite)
    );
}
