/// Conservative probability threshold for a finite nonnegative security floor.
/// Integral powers of two are exact, including subnormal values.
pub(super) fn max_error_for_bits(bits: f64) -> f64 {
    if !(0.0..=1074.0).contains(&bits) {
        return 0.0;
    }
    let exponent = bits as u64;
    let mut bound = if exponent <= 1022 {
        f64::from_bits((1023 - exponent) << 52)
    } else {
        f64::from_bits(1 << (1074 - exponent))
    };

    // The fractional part is dyadic. Its successive bits select factors
    // sqrt(1/2), sqrt(sqrt(1/2)), ... . Step down one ULP after each
    // correctly rounded operation so the accumulated threshold stays <= 2^-bits.
    let mut fraction = bits.fract();
    let mut factor = 0.5_f64;
    while fraction != 0.0 {
        factor = f64::from_bits(factor.sqrt().to_bits() - 1);
        fraction *= 2.0;
        if fraction >= 1.0 {
            bound = f64::from_bits((bound * factor).to_bits().saturating_sub(1));
            fraction -= 1.0;
        }
    }
    bound
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_integral_thresholds_and_underflow() {
        for (bits, expected) in [
            (0.0, 1.0),
            (128.0, 2.0_f64.powi(-128)),
            (1022.0, f64::MIN_POSITIVE),
            (1023.0, f64::MIN_POSITIVE / 2.0),
            (1074.0, f64::from_bits(1)),
        ] {
            assert_eq!(max_error_for_bits(bits), expected);
        }
        for bits in [1074.5, 1075.0, f64::MAX, f64::NAN, f64::INFINITY, -1.0] {
            assert_eq!(max_error_for_bits(bits), 0.0);
        }
    }

    #[test]
    fn fractional_thresholds_are_conservative() {
        // Binary64 floors of 2^-bits computed independently with 500 decimal digits.
        for (bits, floor) in [
            (128.5, 0x37e6_a09e_667f_3bcc),
            (128.25, 0x37ea_e89f_995a_d3ad),
            (128.375, 0x37e8_ace5_422a_a0db),
            (
                f64::from_bits(128.0_f64.to_bits() + 1),
                0x37ef_ffff_ffff_ff4e,
            ),
            (1023.5, 0x0005_a827_999f_cef3),
            (1073.5, 1),
        ] {
            let got = max_error_for_bits(bits).to_bits();
            assert!(
                got <= floor && floor - got <= 8,
                "{bits}: {got:#x} vs {floor:#x}"
            );
        }
    }
}
