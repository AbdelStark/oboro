use super::*;
use oboro_core::{Ext12M31, Ext16M31};

fn integer(bytes: [u8; 6]) -> u64 {
    bytes.iter().rev().fold(0, |n, &b| (n << 8) | u64::from(b))
}

#[test]
fn all_49152_mantissas_satisfy_both_rounding_inequalities_and_carry_chains() {
    let mut lower_positions = [0; 5];
    let mut upper_positions = [0; 5];
    let (mut lower_cases, mut upper_cases, mut overlaps, mut rows) = (0, 0, 0, 0);
    for m in 16_384..65_536 {
        let w = RsqrtCarryWitness::for_mantissa(m).unwrap();
        w.verify(m).unwrap();

        // Independent wide-integer rounding oracle, including both endpoints
        // of the half-up interval and the actual magnitudes of both gaps.
        let twice = 2 * u64::from(w.j);
        let below = u64::from(m) * (twice - 1).pow(2);
        let above = u64::from(m) * (twice + 1).pow(2);
        assert!(below <= 1 << 44 && (1 << 44) < above);
        assert_eq!(integer(w.lower_gap), (1 << 44) - below);
        assert_eq!(integer(w.upper_gap), above - 1 - (1 << 44));
        let lower_negative = w.lower_carries.map(|c| c < 256);
        let upper_negative = w.upper_carries.map(|c| c < 256);
        for i in 0..5 {
            lower_positions[i] += usize::from(lower_negative[i]);
            upper_positions[i] += usize::from(upper_negative[i]);
        }
        let lower = lower_negative.contains(&true);
        let upper = upper_negative.contains(&true);
        lower_cases += usize::from(lower);
        upper_cases += usize::from(upper);
        overlaps += usize::from(lower && upper);
        rows += 1;
    }
    assert_eq!(rows, 49_152);
    assert_eq!(lower_positions, [0, 185, 6, 0, 0]);
    assert_eq!(upper_positions, [401, 2, 0, 0, 0]);
    assert_eq!((lower_cases, upper_cases, overlaps), (190, 401, 190));
    assert_eq!(lower_cases + upper_cases - overlaps, 401);
    assert_eq!(lower_cases + upper_cases, 591);
    assert_eq!(
        lower_positions
            .iter()
            .chain(&upper_positions)
            .sum::<usize>(),
        594
    );
}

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
