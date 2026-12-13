//! Alternative input basis for the offline byte-count probe. Never accepts proofs.
use super::{check_integer_span, cost, rounded, value, Grid, Norm};

pub(super) fn planes(grid: Grid, words: &[u16]) -> Vec<Vec<i8>> {
    let mut result = vec![vec![0; words.len()]; grid.len()];
    for (a, &word) in words.iter().enumerate() {
        let (i, lo, hi) = grid.digit_pair(word).unwrap();
        result[i][a] = lo;
        if hi != 0 {
            result[i + 1][a] = hi;
        }
    }
    result
}

// Round a signed input at the binary cut. Floor followed by a positive
// remainder makes negative ties use the same odd-quotient test as positives.
fn split(x: i128, shift: usize) -> (i128, i128) {
    if shift == 0 {
        return (x, 0);
    }
    let radix = 1i128 << shift;
    let q = x >> shift;
    let r = x & (radix - 1);
    let hi = q + i128::from(r > radix / 2 || r == radix / 2 && q & 1 == 1);
    let lo = x - hi * radix;
    assert!(2 * lo.abs() <= radix);
    (hi, lo)
}

fn limit(weights: Norm, terms: impl Iterator<Item = i128>) -> i128 {
    let (mut max, mut one, mut squares) = (0u128, 0u128, 0u128);
    for term in terms {
        let v = term.unsigned_abs();
        max = max.max(v);
        one += v;
        squares += v * v;
    }
    i128::try_from(
        (u128::from(weights.squared) * squares)
            .isqrt()
            .min(u128::from(weights.one) * max)
            .min(u128::from(weights.max) * one),
    )
    .unwrap()
}

// A conservative selector avoids recomputing the whole tensor product for
// each trial. The actual center is within L of the exact sum. If both ends
// of the wider interval [exact - 2L, exact + 2L] agree, then [center - L,
// center + L] is safe. The final check uses only the center and L.
fn cutoff(x: &[i64], bounds: &[Norm], exact: &[i128], words: &[u16], e: i32) -> (usize, i128) {
    for bits in (0..=40).rev() {
        let mut tail = 0;
        for (i, &w) in bounds.iter().enumerate().take_while(|(i, _)| 7 * i < bits) {
            tail += limit(
                w,
                x.iter().map(|&v| split(i128::from(v) << (7 * i), bits).1),
            );
        }
        if exact.iter().zip(words).all(|(&dot, &word)| {
            rounded(dot - 2 * tail, e) == word && rounded(dot + 2 * tail, e) == word
        }) {
            return (bits, tail);
        }
    }
    unreachable!("zero cut preserves the exact product")
}

fn contract(planes: &[Vec<i8>], x: &[Vec<i16>], rows: usize, k: usize) -> Vec<i32> {
    let mut out = vec![0i64; rows];
    assert_eq!(planes.len(), x.len());
    for (weights, terms) in planes.iter().zip(x) {
        if terms.iter().all(|&d| d == 0) {
            continue;
        }
        assert_eq!(weights.len(), rows * k);
        assert_eq!(terms.len(), k);
        for (row, dst) in weights.chunks_exact(k).zip(&mut out) {
            let mut s = 0i64;
            // Each term is at most 127 * 32768. At most 8 * 16384
            // products enter a row, hence even their absolute sum fits i64.
            for j in 0..k {
                s += i64::from(row[j]) * i64::from(terms[j]);
            }
            *dst += s;
        }
    }
    out.into_iter().map(|v| i32::try_from(v).unwrap()).collect()
}

// Count byte-limb matrix products for a potential decomposition. A
// single signed byte is enough when the entire activation lane fits.
// Otherwise use the unsigned low byte and signed high byte. At most
// 16384 terms on these shapes fit the signed device accumulator.
fn byte_planes(lane: &[i16]) -> usize {
    if lane.iter().all(|&x| i8::try_from(x).is_ok()) {
        return usize::from(lane.iter().any(|&v| v != 0));
    }
    let (mut low, mut high) = (false, false);
    for &v in lane {
        let a = v as u8;
        let b = (v >> 8) as i8;
        assert_eq!(i32::from(v), i32::from(a) + 256 * i32::from(b));
        low |= a != 0;
        high |= b != 0;
    }
    usize::from(low) + usize::from(high)
}

#[test]
fn signed_input_bytes() {
    assert_eq!(byte_planes(&[0]), 0);
    assert_eq!(byte_planes(&[-128, 127]), 1);
    assert_eq!(byte_planes(&[1, 255]), 1);
    assert_eq!(byte_planes(&[-32768, 256]), 1);
    assert_eq!(byte_planes(&[-129, 127]), 2);
    assert_eq!(byte_planes(&(i16::MIN..=i16::MAX).collect::<Vec<_>>()), 2);
    check_integer_span(2 * 16384 * 127 * 255).unwrap();
}

pub(super) fn measure(
    planes: &[Vec<i8>],
    bounds: &[Norm],
    x: &[i64],
    diag: &[i32],
    w: usize,
    words: &[u16],
    e: i32,
) -> (usize, usize, usize, usize, usize, u128) {
    let (k, rows) = (x.len(), words.len());
    assert!(k <= 16384 && bounds.len() <= 8 && bounds.len() == planes.len());
    let exact: Vec<_> = diag.chunks_exact(w).map(value).collect();
    assert_eq!(exact.len(), rows);
    let (cut, tail) = cutoff(x, bounds, &exact, words, e);
    let mut high: Vec<Vec<_>> = (0..bounds.len())
        .map(|i| {
            x.iter()
                .map(|&v| split(i128::from(v) << (7 * i), cut).0)
                .collect()
        })
        .collect();
    check_integer_span(2 * k as i128 * 127 * 255).unwrap();
    let (mut byte_products, mut schedule) = (0, 0u128);
    let mut result = vec![0i128; rows];
    let (mut groups, mut bytes, mut offset, mut products) = (0, 0, cut, 0);
    while high.iter().flatten().any(|&v| v != 0) {
        assert!(groups < 16 && offset < 96);
        // Greedily choose the widest balanced digit admitted by the
        // actual activation norms and the registered weight bounds.
        let mut chosen = None;
        for b in (2..=16).rev() {
            let half = 1i128 << (b - 1);
            let d: Vec<Vec<i16>> = high
                .iter()
                .map(|a| {
                    a.iter()
                        .map(|&v| {
                            let r = ((v + half) & (2 * half - 1)) - half;
                            i16::try_from(r).unwrap()
                        })
                        .collect()
                })
                .collect();
            let limit: i128 = bounds
                .iter()
                .zip(&d)
                .map(|(&w, v)| limit(w, v.iter().map(|&x| i128::from(x))))
                .sum();
            if check_integer_span(limit).is_err() {
                continue;
            }
            let claims = contract(planes, &d, rows, k);
            let max = claims.iter().map(|&v| i128::from(v).abs()).max().unwrap();
            assert!(max <= limit);
            if check_integer_span(limit + max).is_err() {
                continue;
            }
            chosen = Some((b, d, claims));
            break;
        }
        let (bits, d, claims) = chosen.expect("no admissible digit");
        schedule |= (bits as u128) << (5 * groups);
        for (values, digit) in high.iter_mut().zip(d) {
            byte_products += byte_planes(&digit);
            if digit.iter().any(|&v| v != 0) {
                products += 1
            }
            for (v, t) in values.iter_mut().zip(digit) {
                let z = *v - i128::from(t);
                assert_eq!(z & ((1i128 << bits) - 1), 0);
                *v = z >> bits;
            }
        }
        for (y, &v) in result.iter_mut().zip(&claims) {
            *y += i128::from(v) * (1i128 << offset);
        }
        bytes += cost(&claims, 1);
        groups += 1;
        offset += bits;
    }
    for ((&center, &true_dot), &word) in result.iter().zip(&exact).zip(words) {
        assert!((center - true_dot).abs() <= tail);
        assert_eq!(rounded(center - tail, e), word);
        assert_eq!(rounded(center + tail, e), word);
    }
    assert!((products..=2 * products).contains(&byte_products));
    (cut, groups, bytes, products, byte_products, schedule)
}

#[test]
fn signed_midpoints() {
    for (n, q) in [
        (1, 0),
        (3, 2),
        (5, 2),
        (7, 4),
        (-1, 0),
        (-3, -2),
        (-5, -2),
        (-7, -4),
    ] {
        assert_eq!(split(n, 1), (q, n - 2 * q));
        assert_eq!(split(n, 0), (n, 0));
    }
}
