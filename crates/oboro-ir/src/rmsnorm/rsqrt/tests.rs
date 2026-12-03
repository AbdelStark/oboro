use super::*;
use oboro_core::{Ext12M31, Ext16M31};

// Evaluate each input integer's little-endian byte polynomial directly,
// independently of the integer verifier's per-column convolution.
fn polynomial<F: ExtensionField>(values: impl IntoIterator<Item = i64>, z: F) -> F {
    let mut power = F::ONE;
    let mut sum = F::ZERO;
    for v in values {
        sum += power * F::from_i64(v);
        power *= z;
    }
    sum
}

fn check_correction<F: ExtensionField>(z: F) {
    for m in [16_384u32, 53_247, 65_535] {
        let w = RsqrtCarryWitness::for_mantissa(m).unwrap();
        let m_z = polynomial((m as u16).to_le_bytes().map(i64::from), z);
        let j_z = polynomial(w.j.to_le_bytes().map(i64::from), z);
        let l_z = polynomial(w.lower_gap.map(i64::from), z);
        let h_z = polynomial(w.upper_gap.map(i64::from), z);
        let c_z = polynomial((1u64 << 44).to_le_bytes().map(i64::from), z);
        let odd = j_z + j_z - F::ONE;
        let radix_minus_z = F::from_i64(256) - z;
        let uncorrected = [
            l_z + m_z * odd * odd
                - c_z
                - radix_minus_z * polynomial(w.lower_carries.map(i64::from), z),
            F::from_i64(8) * m_z * j_z
                - l_z
                - h_z
                - F::ONE
                - radix_minus_z * polynomial(w.upper_carries.map(i64::from), z),
        ];
        let correction = radix_minus_z * polynomial([256; 5], z);
        assert_ne!(correction, F::ZERO);
        assert_eq!(uncorrected, [-correction; 2]);
        assert_eq!(w.folded_residuals(m, z).unwrap(), [F::ZERO; 2]);

        let mut changed = w;
        changed.lower_carries[2] += 1;
        changed.upper_gap[5] += 1;
        assert_eq!(
            changed.folded_residuals(m, z).unwrap(),
            [-radix_minus_z * z * z, -z.pow(5)]
        );
        assert!(changed.verify(m).is_err());
    }
}

#[test]
fn both_shifted_carry_polynomials_require_the_public_correction() {
    check_correction(Ext12M31::W + Ext12M31::from_i64(3));
    check_correction(Ext16M31::Z + Ext16M31::from_i64(7));
}

#[test]
fn rejects_independent_out_of_range_operands_and_inconsistent_advice() {
    let m = 16_384;
    let w = RsqrtCarryWitness::for_mantissa(m).unwrap();
    assert_eq!(w.j, 16_384);
    assert_eq!(RsqrtCarryWitness::for_mantissa(65_535).unwrap().j, 8192);
    assert_eq!(w.lower_carries[2], 256 - 63);
    assert_eq!(w.upper_carries[0], 256 - 1);
    for bad_m in [0, m - 1, 65_536, u32::MAX] {
        assert!(RsqrtCarryWitness::for_mantissa(bad_m).is_err());
        assert!(w.verify(bad_m).is_err());
    }
    for bad_j in [0, 8191, w.j - 1, w.j + 1, u16::MAX] {
        assert!(RsqrtCarryWitness { j: bad_j, ..w }.verify(m).is_err());
    }
    for i in 0..6 {
        let mut lower = w;
        lower.lower_gap[i] ^= 1;
        assert!(lower.verify(m).is_err());
        let mut upper = w;
        upper.upper_gap[i] ^= 1;
        assert!(upper.verify(m).is_err());
    }
    for i in 0..5 {
        let mut lower = w;
        lower.lower_carries[i] ^= 1;
        assert!(lower.verify(m).is_err());
        let mut upper = w;
        upper.upper_carries[i] ^= 1;
        assert!(upper.verify(m).is_err());
    }
    let lower = RsqrtCarryWitness {
        lower_carries: [1 << 19; 5],
        ..w
    };
    let upper = RsqrtCarryWitness {
        upper_carries: [1 << 12; 5],
        ..w
    };
    for bad in [lower, upper] {
        assert!(bad.verify(m).is_err());
        assert!(bad.folded_residuals(m, Ext12M31::W).is_err());
    }
    // A check at z = 256 alone discards the carry term.
    let mut wrong_carry = w;
    wrong_carry.lower_carries[0] += 1;
    assert_eq!(
        wrong_carry
            .folded_residuals(m, Ext12M31::from_i64(256))
            .unwrap(),
        [Ext12M31::ZERO; 2]
    );
    assert!(wrong_carry.verify(m).is_err());
}
