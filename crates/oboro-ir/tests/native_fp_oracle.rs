//! Independent finite-input differential for the three public projections.
//! Each lane contributes to a growable signed integer on the 2^-316 grid.
//! Rounding searches the exact midpoints of adjacent BF16 encodings, including
//! the boundary between maxfinite and overflow.

use oboro_ir::native_fp::{bf16_dot, bf16_dot_profiled, fp8_dot_bf16, mx_dot_bf16, NativeFpError};
use std::cmp::Ordering;

const BASE: i64 = 65_536;
const GRID: i32 = -316;
const CASES: usize = if cfg!(miri) {
    12
} else if cfg!(debug_assertions) {
    2_000
} else {
    100_000
};
const LONG: usize = if cfg!(miri) { 256 } else { 16_384 };

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        // SplitMix64, fixed per-format seeds.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 32) as u32
    }
}

// Decode a finite IEEE-style binary value, without going through a lifted
// operand or the production tile contraction. E2M1 admits every encoding and
// E4M3FN reserves only its largest magnitude for NaN.
fn dyadic(raw: u32, exponent_bits: u32, fraction_bits: u32, bias: i32) -> (i64, i32) {
    let fraction_unit = 1u32 << fraction_bits;
    let field = (raw >> fraction_bits) % (1 << exponent_bits);
    let mut coefficient = i64::from(raw % fraction_unit);
    if field != 0 {
        coefficient += i64::from(fraction_unit);
    }
    if (raw >> (exponent_bits + fraction_bits)) != 0 {
        coefficient = -coefficient;
    }
    (
        coefficient,
        field.max(1) as i32 - bias - fraction_bits as i32,
    )
}

#[derive(Default)]
struct Oracle(Vec<i64>);

impl Oracle {
    // Each signed digit stays strictly between -BASE and BASE, independently
    // of the number of additions. Carry propagation can extend the integer.
    fn add(&mut self, coefficient: i64, exponent: i32) {
        let shift = usize::try_from(i64::from(exponent) - i64::from(GRID)).unwrap();
        let mut index = shift / 16;
        let mut value = i128::from(coefficient) << (shift % 16);
        while value != 0 {
            if index >= self.0.len() {
                self.0.resize(index + 1, 0);
            }
            let digit = self.0[index] + (value % i128::from(BASE)) as i64;
            self.0[index] = digit % BASE;
            value = value / i128::from(BASE) + i128::from(digit / BASE);
            index += 1;
        }
    }

    fn rounded(mut self) -> Result<(u16, bool), NativeFpError> {
        // The entire lower part has magnitude strictly below one unit of the
        // highest nonzero digit, so that digit determines the sign exactly.
        let Some(&leading) = self.0.iter().rev().find(|&&digit| digit != 0) else {
            return Ok((0, false));
        };
        let mut carry = 0;
        for digit in &mut self.0 {
            let value = *digit * leading.signum() + carry;
            *digit = value.rem_euclid(BASE);
            carry = value.div_euclid(BASE);
        }
        assert_eq!(carry, 0);
        let top = self.0.iter().rposition(|&v| v != 0).unwrap();
        let bottom = self.0.iter().position(|&v| v != 0).unwrap();
        let (mut low, mut high) = (0u16, 0x7f80u16);
        let mut exact_midpoint = false;
        while low < high {
            let candidate = low + (high - low) / 2;
            let (m, e) = dyadic(u32::from(candidate), 8, 7, 127);
            // The midpoint above candidate is (2m+1)*2^(e-1). It spans at
            // most two base-65536 words; lower nonzero words break exact ties.
            let shift = (e - 1 - GRID) as usize;
            let index = shift / 16;
            let target = (2 * m + 1) << (shift % 16);
            let midpoint_top = index + usize::from(target >= BASE);
            let cmp = top.cmp(&midpoint_top).then_with(|| {
                let actual = self.0[index] + self.0.get(index + 1).copied().unwrap_or(0) * BASE;
                actual
                    .cmp(&target)
                    .then_with(|| (bottom < index).cmp(&false))
            });
            match cmp {
                Ordering::Less => high = candidate,
                Ordering::Greater => low = candidate + 1,
                Ordering::Equal => {
                    low = candidate + (candidate & 1);
                    exact_midpoint = true;
                    break;
                }
            }
        }
        if low == 0x7f80 {
            Err(NativeFpError::Overflow)
        } else {
            Ok((low | if leading < 0 { 0x8000 } else { 0 }, exact_midpoint))
        }
    }
}

#[test]
fn integer_grows_and_carries_across_arbitrary_exponent_ranges() {
    // Fill 512 radix-65536 words with the same signed digit, then carry
    // through all 8192 bits and cancel the new highest word.
    for sign in [-1, 1] {
        let mut oracle = Oracle::default();
        for bit in (0..8192).step_by(16) {
            oracle.add(sign * (BASE - 1), GRID + bit);
        }
        oracle.add(sign, GRID);
        assert_eq!(oracle.0.len(), 513);
        assert_eq!(oracle.0[512], sign);
        assert!(oracle.0[..512].iter().all(|&digit| digit == 0));
        oracle.add(-sign, GRID + 8192);
        // The surviving low-order terms form an exact BF16 midpoint.
        oracle.add(sign, 0);
        oracle.add(sign, -8);
        let even_one = if sign < 0 { 0xbf80 } else { 0x3f80 };
        assert_eq!(oracle.rounded(), Ok((even_one, true)));
    }
}

// Keep the seeded suite honest about its coverage: every format must actually
// encounter positive and negative underflow/zero, finite nonzero and overflow.
#[derive(Default)]
struct Outcomes {
    positive_zero: usize,
    negative_zero: usize,
    finite_nonzero: usize,
    overflow: usize,
}

impl Outcomes {
    fn check(
        &mut self,
        row: usize,
        actual: Result<u16, NativeFpError>,
        expected: Result<u16, NativeFpError>,
    ) {
        assert_eq!(actual, expected, "seeded row {row}");
        match expected {
            Ok(0) => self.positive_zero += 1,
            Ok(0x8000) => self.negative_zero += 1,
            Ok(_) => self.finite_nonzero += 1,
            Err(NativeFpError::Overflow) => self.overflow += 1,
            Err(other) => panic!("unexpected integer oracle error {other:?}"),
        }
    }

    fn finish(self) {
        if !cfg!(miri) {
            assert!(self.positive_zero > 0 && self.negative_zero > 0);
            assert!(self.finite_nonzero > 0 && self.overflow > 0);
        }
    }
}

fn bf16_sample(rng: &mut Rng, wide: bool) -> u16 {
    let r = rng.next();
    let exponent = if wide {
        (r >> 8) % 255
    } else {
        119 + (r >> 8) % 17
    };
    ((r & 0x8000_0000) >> 16 | exponent << 7 | (r & 127)) as u16
}

fn scale32(rng: &mut Rng, wide: bool) -> u32 {
    let r = rng.next();
    let exponent = if wide {
        (r >> 23) % 255
    } else {
        117 + ((r >> 23) % 21)
    };
    (r & 0x807f_ffff) | (exponent << 23)
}

fn e4m3(rng: &mut Rng) -> u8 {
    let r = rng.next() as u8;
    (r & 0x80) | ((r & 127) % 127)
}

fn scale8(rng: &mut Rng, wide: bool) -> u8 {
    let r = rng.next();
    (if wide { r % 255 } else { 119 + r % 17 }) as u8
}

fn bf16_oracle(a: &[u16], b: &[u16]) -> Oracle {
    let mut oracle = Oracle::default();
    for (&x, &y) in a.iter().zip(b) {
        let (mx, ex) = dyadic(u32::from(x), 8, 7, 127);
        let (my, ey) = dyadic(u32::from(y), 8, 7, 127);
        oracle.add(mx * my, ex + ey);
    }
    oracle
}

#[test]
fn exact_midpoint_is_independent_of_interval_fallback() {
    const ONE: u16 = 0x3f80;
    const HALF_ULP: u16 = 119 << 7; // 2^-8
    const TINY: u16 = 67 << 7; // 2^-60
    let rows = [
        ([ONE, HALF_ULP, 0, 0], ONE, true, false),
        ([ONE + 1, HALF_ULP, 0, 0], ONE + 2, true, false),
        ([ONE, HALF_ULP, TINY, TINY | 0x8000], ONE, true, true),
        ([ONE, HALF_ULP, TINY, 0], ONE + 1, false, true),
        ([ONE, TINY, 0, 0], ONE, false, false),
    ];
    // Negating each real dot preserves ties and interval ambiguity.
    for sign in [0, 0x8000] {
        for (row, bits, midpoint, fallback) in rows {
            let a = row.map(|x| x ^ sign);
            let expected = bits ^ sign;
            assert_eq!(
                bf16_oracle(&a, &[ONE; 4]).rounded(),
                Ok((expected, midpoint))
            );
            let (dot, actual_midpoint) = bf16_dot_profiled(&a, &[ONE; 4]).unwrap();
            assert_eq!(
                (dot.bits, actual_midpoint, dot.used_fallback),
                (expected, midpoint, fallback)
            );
        }
    }
}

#[test]
fn seeded_bf16_matches_exact_integer_midpoints() {
    let mut rng = Rng(0xbeef_1601);
    let mut outcomes = Outcomes::default();
    for row in 0..CASES {
        let n = if row + 1 == CASES {
            LONG
        } else {
            1 + rng.next() as usize % 37
        };
        let wide = row % 3 == 0;
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        for lane in 0..n {
            let (mut x, mut y) = (bf16_sample(&mut rng, wide), bf16_sample(&mut rng, wide));
            if row % 5 == 0 && lane % 2 == 1 {
                x = a[lane - 1] ^ 0x8000;
                y = b[lane - 1];
            }
            a.push(x);
            b.push(y);
        }
        let expected = bf16_oracle(&a, &b).rounded();
        let actual = bf16_dot_profiled(&a, &b).map(|(dot, midpoint)| (dot.bits, midpoint));
        assert_eq!(
            actual, expected,
            "BF16 encoding and exact midpoint on row {row}"
        );
        outcomes.check(row, bf16_dot(&a, &b).map(|d| d.bits), expected.map(|v| v.0));
    }
    outcomes.finish();
}

#[test]
fn seeded_fp8_signed_binary32_tiles_match_exact_integer_midpoints() {
    let mut rng = Rng(0xf832_0a91);
    let mut outcomes = Outcomes::default();
    for row in 0..CASES {
        let tiles = if row + 1 == CASES {
            LONG / 128
        } else {
            1 + usize::from(row % 3 == 0) + usize::from(row % 13 == 0)
        };
        let mut oracle = Oracle::default();
        let (mut a, mut b) = (
            Vec::with_capacity(tiles * 128),
            Vec::with_capacity(tiles * 128),
        );
        let (mut sx, mut sy) = (Vec::with_capacity(tiles), Vec::with_capacity(tiles));
        for _ in 0..tiles {
            let wide = row % 4 == 0;
            let (left, right) = (scale32(&mut rng, wide), scale32(&mut rng, wide));
            sx.push(left);
            sy.push(right);
            let (lm, le) = dyadic(left, 8, 23, 127);
            let (rm, re) = dyadic(right, 8, 23, 127);
            let scale = lm * rm;
            for lane in 0..128 {
                let (x, y) = if row % 17 == 0 && lane % 2 == 1 {
                    (a[a.len() - 1] ^ 0x80, b[b.len() - 1])
                } else {
                    (e4m3(&mut rng), e4m3(&mut rng))
                };
                let (mx, ex) = dyadic(u32::from(x), 4, 3, 7);
                let (my, ey) = dyadic(u32::from(y), 4, 3, 7);
                oracle.add(mx * my * scale, ex + ey + le + re);
                a.push(x);
                b.push(y);
            }
        }
        outcomes.check(
            row,
            fp8_dot_bf16(&a, &b, &sx, &sy),
            oracle.rounded().map(|v| v.0),
        );
    }
    outcomes.finish();
}

#[test]
fn seeded_mxfp4_e8m0_blocks_match_exact_integer_midpoints() {
    let mut rng = Rng(0xea80_0043);
    let mut outcomes = Outcomes::default();
    for row in 0..CASES {
        let blocks = if row + 1 == CASES {
            LONG / 32
        } else {
            1 + rng.next() as usize % 4
        };
        let mut oracle = Oracle::default();
        let (mut a, mut b) = (
            Vec::with_capacity(blocks * 32),
            Vec::with_capacity(blocks * 32),
        );
        let (mut sx, mut sy) = (Vec::with_capacity(blocks), Vec::with_capacity(blocks));
        for _ in 0..blocks {
            let wide = row % 3 == 0;
            let (left, right) = (scale8(&mut rng, wide), scale8(&mut rng, wide));
            sx.push(left);
            sy.push(right);
            let scale_exponent = i32::from(left) + i32::from(right) - 254;
            for lane in 0..32 {
                let (x, y) = if row % 17 == 0 && lane % 2 == 1 {
                    (a[a.len() - 1] ^ 8, b[b.len() - 1])
                } else {
                    let r = rng.next();
                    ((r & 15) as u8, ((r >> 4) & 15) as u8)
                };
                let (mx, ex) = dyadic(u32::from(x), 2, 1, 1);
                let (my, ey) = dyadic(u32::from(y), 2, 1, 1);
                oracle.add(mx * my, ex + ey + scale_exponent);
                a.push(x);
                b.push(y);
            }
        }
        outcomes.check(
            row,
            mx_dot_bf16(&a, &b, &sx, &sy),
            oracle.rounded().map(|v| v.0),
        );
    }
    outcomes.finish();
}
