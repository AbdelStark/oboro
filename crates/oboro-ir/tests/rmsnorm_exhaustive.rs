use oboro_ir::rmsnorm::rsqrt::RsqrtCarryWitness;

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
