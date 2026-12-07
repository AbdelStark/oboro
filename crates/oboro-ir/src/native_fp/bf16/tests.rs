use super::*;

const ONE: u16 = 0x3f80;
const MAX: u16 = 0x7f7f;

fn pow2(e: i16) -> u16 {
    assert!((-126..=127).contains(&e));
    ((127 + e) as u16) << 7
}

#[test]
fn anchor_uses_effective_subnormal_exponents_and_skips_zero_products() {
    assert_eq!(
        bf16_dot(&[0x8000, MAX], &[MAX, 0]).unwrap(),
        Bf16Dot {
            bits: 0,
            anchor: None,
            used_fallback: false
        }
    );
    let x = bf16_dot(&[ONE, MAX], &[ONE, 0x8000]).unwrap();
    assert_eq!((x.bits, x.anchor, x.used_fallback), (ONE, Some(254), false));
    let smallest = bf16_dot(&[1], &[1]).unwrap();
    assert_eq!((smallest.bits, smallest.anchor), (0, Some(2)));
    assert_eq!(bf16_dot(&[0x8001], &[1]).unwrap().bits, 0x8000);
    assert_eq!(bf16_dot(&[1, 0x8001], &[1, 1]).unwrap().bits, 0);
}

#[test]
fn fast_ties_and_ambiguous_intervals_on_both_sides_of_even() {
    // At 1, consecutive codes are 2^-7 apart. The first midpoint chooses the
    // lower even code, the next midpoint the upper even code.
    for (base, exact, delta, adjacent) in [
        (ONE, ONE, pow2(-40), ONE + 1),
        (ONE + 1, ONE + 2, pow2(-40) | 0x8000, ONE + 1),
    ] {
        let mid = bf16_dot(&[base, pow2(-8)], &[ONE; 2]).unwrap();
        assert_eq!((mid.bits, mid.used_fallback), (exact, false));
        let near = bf16_dot(&[base, pow2(-8), delta], &[ONE; 3]).unwrap();
        assert_eq!((near.bits, near.used_fallback), (adjacent, true));
    }
    let sticky_cancels =
        bf16_dot(&[ONE, pow2(-8), pow2(-40), pow2(-40) | 0x8000], &[ONE; 4]).unwrap();
    assert_eq!(
        (sticky_cancels.bits, sticky_cancels.used_fallback),
        (ONE, true)
    );
    assert!(
        !bf16_dot(&[ONE, pow2(-40)], &[ONE; 2])
            .unwrap()
            .used_fallback
    );
}

#[test]
fn window_includes_the_product_exactly_32_exponents_below_anchor() {
    let at = bf16_dot(&[ONE, pow2(-8), pow2(-32)], &[ONE; 3]).unwrap();
    let below = bf16_dot(&[ONE, pow2(-8), pow2(-33)], &[ONE; 3]).unwrap();
    assert_eq!((at.bits, at.used_fallback), (ONE + 1, false));
    assert_eq!((below.bits, below.used_fallback), (ONE + 1, true));
}

#[test]
fn underflow_and_the_subnormal_to_normal_boundary_round_once() {
    assert_eq!(bf16_dot(&[1], &[pow2(-1)]).unwrap().bits, 0);
    assert_eq!(bf16_dot(&[0x8001], &[pow2(-1)]).unwrap().bits, 0x8000);
    let above = bf16_dot(&[1, 1], &[pow2(-1), 1]).unwrap();
    assert_eq!((above.bits, above.used_fallback), (1, true));
    assert_eq!(
        bf16_dot(&[0x007f, 1], &[ONE, pow2(-1)]).unwrap().bits,
        0x0080
    );
}

#[test]
fn finite_results_survive_overflowed_interval_endpoints() {
    // The infinity threshold is max-finite + 2^119. Moving one unit toward
    // zero produces max-finite, which requires the exact fallback here.
    for sign in [0, 0x8000] {
        assert_eq!(
            bf16_dot(&[MAX | sign, pow2(119) | sign], &[ONE; 2]),
            Err(NativeFpError::Overflow)
        );
        let unit_toward_zero = ONE | (sign ^ 0x8000);
        let near = bf16_dot(&[MAX | sign, pow2(119) | sign, unit_toward_zero], &[ONE; 3]).unwrap();
        assert_eq!((near.bits, near.used_fallback), (MAX | sign, true));
    }
    // Both endpoints overflow, in opposite directions. The positive and
    // negative omitted terms cancel exactly, leaving a small finite result.
    let x = [MAX, MAX, pow2(100), pow2(100), ONE];
    let y = [MAX, MAX | 0x8000, pow2(100), pow2(100) | 0x8000, ONE];
    let exact = bf16_dot(&x, &y).unwrap();
    assert_eq!(
        (exact.bits, exact.anchor, exact.used_fallback),
        (ONE, Some(508), true)
    );
}

#[test]
fn largest_supported_row_validates_every_operand() {
    let a = vec![MAX; MAX_NATIVE_DOT_LEN];
    let mut b = a.clone();
    assert_eq!(bf16_dot(&a, &b), Err(NativeFpError::Overflow));
    for raw in &mut b[MAX_NATIVE_DOT_LEN / 2..] {
        *raw |= 0x8000;
    }
    assert_eq!(bf16_dot(&a, &b).unwrap().bits, 0);
    for nonfinite in [0x7f80, 0xff80, 0x7fc0, 0xffff] {
        assert_eq!(
            bf16_dot(&[ONE, 0], &[ONE, nonfinite]),
            Err(NativeFpError::NonFinite)
        );
        assert_eq!(
            bf16_dot(&[ONE, nonfinite], &[ONE, 0]),
            Err(NativeFpError::NonFinite)
        );
    }
    assert_eq!(bf16_dot(&[], &[]), Err(NativeFpError::Shape));
    assert_eq!(bf16_dot(&[ONE], &[]), Err(NativeFpError::Shape));
    let over = vec![0; MAX_NATIVE_DOT_LEN + 1];
    assert_eq!(bf16_dot(&over, &over), Err(NativeFpError::Shape));
}

#[test]
fn tier_capacity_covers_every_ambiguous_interval_with_a_fixed_complete_option() {
    use Bf16TieZonePolicy::{FixedComplete, UniformTiered};
    use TieZoneTier::{Tier1Compact, Tier2Dense, Tier3Complete};
    let n = 16_385;
    for (count, tier, capacity) in [
        (0, Tier1Compact, 129),
        (129, Tier1Compact, 129),
        (130, Tier2Dense, 1025),
        (1025, Tier2Dense, 1025),
        (1026, Tier3Complete, n),
        (n, Tier3Complete, n),
    ] {
        assert_eq!(
            UniformTiered.plan(n, count).unwrap(),
            Bf16TieZonePlan { tier, capacity }
        );
        assert_eq!(
            FixedComplete.plan(n, count).unwrap(),
            Bf16TieZonePlan {
                tier: Tier3Complete,
                capacity: n
            }
        );
    }
    for n in [1, 63, 64, 65, 257, 1008, 1009] {
        let mut previous = 0;
        for count in 0..=n {
            let capacity = UniformTiered.plan(n, count).unwrap().capacity;
            assert!(capacity >= previous && (count..=n).contains(&capacity));
            previous = capacity;
        }
    }
    assert_eq!(FixedComplete.plan(0, 0), Err(NativeFpError::Shape));
    assert_eq!(UniformTiered.plan(7, 8), Err(NativeFpError::Shape));
    assert_eq!(
        UniformTiered.plan(usize::MAX, usize::MAX).unwrap().capacity,
        usize::MAX
    );
}

#[test]
fn observed_midpoint_heavy_projections_select_complete_capacity_without_losing_a_row() {
    // At 1 + 2^-8 the two small opposite tails cancel exactly. The interval
    // straddles the midpoint, so every such row really takes the exact path.
    const N: usize = 20_000;
    let midpoint = [ONE, pow2(-8), pow2(-40), pow2(-40) | 0x8000];
    let regular = [ONE, 0, 0, 0];
    let weights = [ONE; 4];
    for (tie_rows, tier) in [
        (0, TieZoneTier::Tier1Compact),
        (N / 2000, TieZoneTier::Tier1Compact),
        (N / 100, TieZoneTier::Tier2Dense),
        (N / 10, TieZoneTier::Tier3Complete),
        (N, TieZoneTier::Tier3Complete),
    ] {
        let mut observed = 0;
        for i in 0..N {
            let row = if i < tie_rows { &midpoint } else { &regular };
            let output = bf16_dot(row, &weights).unwrap();
            assert_eq!(output.bits, ONE);
            observed += usize::from(output.used_fallback);
        }
        assert_eq!(observed, tie_rows);
        let uniform = Bf16TieZonePolicy::UniformTiered.plan(N, observed).unwrap();
        assert_eq!(uniform.tier, tier);
        assert!(uniform.capacity >= observed);
        assert_eq!(
            Bf16TieZonePolicy::FixedComplete
                .plan(N, observed)
                .unwrap()
                .capacity,
            N
        );
    }
}

#[test]
fn a_positive_discarded_tail_can_cross_multiple_rounding_boundaries() {
    let mut row = vec![pow2(24), pow2(24) | 0x8000, ONE, pow2(-8)];
    row.extend([pow2(-9); 16]);
    let dot = bf16_dot(&row, &[ONE; 20]).unwrap();
    assert!(dot.used_fallback);
    // Exact 1 + 2^-8 + 2^-5 is halfway between fractions 4 and 5.
    assert_eq!(dot.bits, ONE + 4);
}

#[test]
fn normalization_uses_exact_denominator_and_rounds_subnormal_ties() {
    // All terms accumulate to precisely 2 via a full geometric series:
    // 1 + 1/2 + ... + 2^-8 + 2^-8. Use a power of two denominator to
    // verify round-to-nearest on each component.
    let mut terms = [
        0x3f80, 0x3f00, 0x3e80, 0x3e00, 0x3d80, 0x3d00, 0x3c80, 0x3c00, 0x3b80, 0x3b80,
    ];
    let expected = terms.map(|w| w - 128);
    normalize_bf16_exp_terms(&mut terms).unwrap();
    assert_eq!(terms, expected);
    // Exact denominator 2+3*2^-133 is distinguishable from 2: the
    // exact ratio for the third word is just below 1.5 subnormal units.
    let mut terms = [0x3f80, 0x3f80, 3];
    normalize_bf16_exp_terms(&mut terms).unwrap();
    assert_eq!(terms, [0x3f00, 0x3f00, 1]);
    let mut thirds = [0x3f80; 3];
    normalize_bf16_exp_terms(&mut thirds).unwrap();
    assert_eq!(thirds, [0x3eab; 3]);
    // A long causal prefix: exact zeros do not move the three equal thirds,
    // and 1,023 equal terms each round 1/1023 to 2^-10.
    let mut long = [0u16; 1023];
    long[..3].fill(0x3f80);
    normalize_bf16_exp_terms(&mut long).unwrap();
    assert!(long[..3] == [0x3eab; 3] && long[3..].iter().all(|&w| w == 0));
    let mut flat = [0x3f80u16; 1023];
    normalize_bf16_exp_terms(&mut flat).unwrap();
    assert_eq!(flat, [0x3a80; 1023]);
    for mut bad in [
        vec![],
        vec![0],
        vec![0x3f80; 1025],
        vec![0x3f80, 0xbf00],
        vec![0x3f80, 0x7f80],
        vec![0x3f80, 0x3f81],
    ] {
        assert!(normalize_bf16_exp_terms(&mut bad).is_err());
    }
}

#[test]
fn normalization_rounds_exact_and_nearby_midpoints_in_both_directions() {
    // Let u be the least subnormal. These BF16 terms pack the binary digits
    // of 1 - n*u in successive eight-bit groups. Together with 1 and n*u
    // the exact denominator is 2. A single extra u switches a rounded tie.
    for (n, small_chunk, tie_result) in [(1, 0x00ff, 0), (3, 0x00fd, 2)] {
        let mut terms = vec![n, 0x3f80, small_chunk];
        terms.extend((1..16).map(|i| (i << 10) | 0xff));
        terms.push(0x3f78);
        let mut at_tie = terms.clone();
        normalize_bf16_exp_terms(&mut at_tie).unwrap();
        assert_eq!(at_tie[0], tie_result);
        terms.push(1);
        normalize_bf16_exp_terms(&mut terms).unwrap();
        assert_eq!(terms[0], n / 2);
    }
}

fn midpoint_search(terms: &mut [u16]) -> Result<(), NativeFpError> {
    let mut denominator = ExactDot::default();
    for &word in terms.iter() {
        let (m, e) = decode(word)?;
        denominator.add(i128::from(m), i32::from(e) - 134)?;
    }
    for term in terms {
        let (n, en) = decode(*term)?;
        let mut lo = 0u16;
        let mut hi = *term; // denominator >= 1
        while lo < hi {
            let lower = lo + (hi - lo) / 2;
            let (m, em) = decode(lower)?;
            // The adjacent midpoint is (2m+1)*2^(em-135), also across a
            // power of two and in the subnormal range. Compare D * midpoint
            // with the exact numerator n*2^(en-134) on the accumulator grid.
            let cmp = denominator.cmp_scaled_nonnegative(
                (2 * m + 1) as u64,
                n as u64,
                i32::from(en) - i32::from(em) + 1,
            )?;
            if cmp.is_lt() || (cmp.is_eq() && lower & 1 != 0) {
                lo = lower + 1;
            } else {
                hi = lower;
            }
        }
        *term = lo;
    }
    Ok(())
}

#[test]
fn normalization_matches_exact_midpoint_search_across_all_positive_input_words() {
    fn check(mut words: Vec<u16>) {
        let mut expected = words.clone();
        midpoint_search(&mut expected).unwrap();
        normalize_bf16_exp_terms(&mut words).unwrap();
        assert_eq!(words, expected);
    }
    // Sweep subnormals, every input binade and all fractions at multiple
    // denominator exponents. The smallest extra word perturbs exact midpoints.
    for block in (0..=ONE).step_by(32) {
        for ones in [1, 2, 15, 128, 991] {
            let mut words = vec![ONE; ones];
            words.extend(block..=block.saturating_add(31).min(ONE));
            words.push(1);
            check(words);
        }
    }
    let mut negative_zero = [ONE, 0x8000];
    assert_eq!(
        normalize_bf16_exp_terms(&mut negative_zero),
        Err(NativeFpError::InvalidEncoding)
    );
    assert_eq!(negative_zero, [ONE, 0x8000]);
}

#[test]
#[ignore = "CPU microbenchmark; run with --release --ignored --nocapture"]
fn benchmark_normalization() {
    use crate::native_fp::Bf16Unary;
    use std::{hint::black_box, time::Instant};

    for width in [32, 128, 512, 1024] {
        let mut seed = 12041u32;
        let mut rows = vec![vec![ONE; width]; 32];
        for row in &mut rows {
            for word in &mut row[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let shift = -((seed >> 16) as f32 / 65536.0) * 12.0;
                let bits = shift.to_bits();
                let bf16 = ((bits + 32767 + ((bits >> 16) & 1)) >> 16) as u16;
                *word = Bf16Unary::Exp.accepted_magnitudes(bf16).unwrap().unwrap().0;
            }
        }
        let mut sample = vec![0; width];
        let mut elapsed = [Vec::new(), Vec::new()];
        for run in 0..9 {
            for order in 0..2 {
                let idx = (order + run) % 2;
                let normalize = [midpoint_search, normalize_bf16_exp_terms][idx];
                let begin = Instant::now();
                for _ in 0..(1024 / width) {
                    for row in &rows {
                        sample.copy_from_slice(black_box(row));
                        normalize(black_box(&mut sample)).unwrap();
                        black_box(&sample);
                    }
                }
                elapsed[idx].push(begin.elapsed().as_nanos());
            }
        }
        let [before, after] = elapsed.map(|mut times| {
            times.sort_unstable();
            times[4] as f64 / 32768.0
        });
        println!("width {width}, median ns/term over 9 samples: midpoint search {before:.2}, exact quotient {after:.2}");
    }
}
