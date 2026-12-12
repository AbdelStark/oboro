//! Exact 640-bit arithmetic, BF16 rounding-cell decomposition, and zero-abort
//! carry-collapse witness construction (RFC-0015 §1–§2).

use super::sparse::PublicCarryCorrections;
use crate::IrError;
use oboro_core::{check_integer_span, M31, M31_PRIME};

use super::super::MAX_NATIVE_DOT_LEN;

/// Radix of the registered weight/activation digit planes (`2^7 = 128`).
pub const CARRY_RADIX: i64 = 128;
/// Radix of the paired residual limbs (`128^2 = 2^14 = 16,384`).
pub const RESIDUAL_RADIX: u32 = 16_384;
/// Maximum diagonal width (`d_w = d_p = 38 => S_p = 75`).
pub const MAX_DIAGONALS: usize = 75;
/// Maximum carry depth (`S_p + 4 = 79`).
pub const MAX_CARRY_DEPTH: usize = MAX_DIAGONALS + 4;
/// Symmetric shift for `Narrow16` carries: `q_s in [-32_768, 32_767]`.
pub const NARROW16_BIAS: i32 = 1 << 15;
/// Symmetric shift for `Wide23` carries: `q_s in [-2^22, 2^22 - 1]`.
pub const WIDE23_BIAS: i32 = 1 << 22;
/// Maximum top-limb bound `M_top = 3 * 2^13 = 24,576` (power-of-two BF16).
pub const MAX_M_TOP: u32 = 3 * (1 << 13);
/// Maximum digit magnitude on the registered radix-128 planes.
const DIGIT_MAX: i64 = 127;
/// `range_16` table length (`[0, 65_535]`).
pub const RANGE16_TABLE_LEN: usize = 1 << 16;
/// `range_14` table length (`[0, 16_383]`).
pub const RANGE14_TABLE_LEN: usize = 1 << 14;
/// Maximum queries per `BDT-GKR` partition (`2^27 < M31_PRIME`, blocking multiplicity wrap).
pub const MAX_LOOKUP_PARTITION_SIZE: usize = 1 << 27;

/// Deterministic carry regime governing carry bounds and witness cell width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CarryRegime {
    /// Carries in `[-32_768, 32_767]` (`1` `M31` cell/carry; Stage A public-only).
    Narrow16 = 0x01,
    /// Carries in `[-2^22, 2^22 - 1]` (`2` `M31` cells/carry; `100%` complete for `K <= 16_384`,
    /// mandatory for Stage B `TV = 0` `FixedComplete`).
    Wide23 = 0x02,
}

impl CarryRegime {
    pub const fn from_u8(byte: u8) -> Option<Self> {
        match byte {
            0x01 => Some(Self::Narrow16),
            0x02 => Some(Self::Wide23),
            _ => None,
        }
    }

    pub const fn abs_max(self) -> i32 {
        match self {
            Self::Narrow16 => NARROW16_BIAS,
            Self::Wide23 => WIDE23_BIAS,
        }
    }

    /// Padded query counts for the two range proofs. Check before allocating row buffers.
    pub fn lookup_lengths(
        self,
        live_rows: usize,
        carry_depth: usize,
        u_limbs: usize,
    ) -> Result<(usize, usize), IrError> {
        if !(1..=MAX_LOOKUP_PARTITION_SIZE).contains(&live_rows)
            || !(2..=MAX_CARRY_DEPTH).contains(&carry_depth)
            || u_limbs > (carry_depth - 1) / 2
        {
            return Err(invalid("invalid rounding lookup dimensions"));
        }
        let rows = live_rows.next_power_of_two();
        let q16 = (carry_depth + 1).next_power_of_two();
        let limbs = match self {
            Self::Narrow16 => u_limbs,
            Self::Wide23 => u_limbs + 2 * (carry_depth - 1),
        };
        let q14 = if limbs == 0 {
            0
        } else {
            limbs.next_power_of_two()
        };
        if q16.max(q14) > MAX_LOOKUP_PARTITION_SIZE / rows {
            return Err(invalid("lookup partition exceeds 2^27 anti-wrap cap"));
        }
        Ok((q16 * rows, q14 * rows))
    }

    /// Checks the static worst-case `M31` integer span for `C_s - l_s - digit_val_s - 128 q_s + q_{s-1}`
    /// at reduction width `k_width`, returning `Err` if the span exceeds `HALF_M31`.
    pub fn check_span(self, k_width: usize) -> Result<(), IrError> {
        check_carry_span(k_width, self.abs_max())
    }
}

pub(super) fn check_carry_span(k_width: usize, carry_bound: i32) -> Result<(), IrError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
        return Err(invalid("carry-collapse reduction width outside 1..=16384"));
    }
    let b = 2i128 * (k_width as i128) * i128::from(DIGIT_MAX) * i128::from(DIGIT_MAX);
    let max_abs = b
        + i128::from(DIGIT_MAX)
        + i128::from(MAX_M_TOP)
        + i128::from(CARRY_RADIX + 1) * i128::from(carry_bound);
    check_integer_span(max_abs).map_err(|_| IrError::ContractionSpanOverflow { max_abs })
}

/// Exact endpoint inclusivity of a finite BF16 rounding cell on the `2^{e_0}` grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CellBoundaryMode {
    /// `Delta in [0, M_top * 16_384^{u_top}]` (even BF16 / `+0` on fine grid).
    ClosedClosed = 0x01,
    /// `Delta in [1, M_top * 16_384^{u_top} - 1]` (odd BF16 on fine grid).
    OpenOpen = 0x02,
    /// `Delta in [0, M_top * 16_384^{u_top} - 1]` (`-0`, coarse grid, or clamped `±0`).
    ClosedOpen = 0x03,
}

/// Exact reachable BF16 rounding-cell descriptor on `2^{e_0}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16RoundingCell {
    /// Starting radix-128 digit index of `L_base`.
    pub l_start: usize,
    /// At most 3 adjacent signed base-128 digits in `[-127, 127]` encoding `L_base`.
    pub l_digits: [i8; 3],
    /// Top radix-`16_384` limb index (`2 * u_top` on the radix-128 grid).
    pub u_top: usize,
    /// Exclusive upper bound (`CO`/`OO`) or exact midpoint (`CC`) for `d_top`, in `1..=24_576`.
    pub m_top: u32,
    /// Endpoint inclusivity mode.
    pub mode: CellBoundaryMode,
}

impl Bf16RoundingCell {
    /// Canonical padded dummy cell (`is_live = false`, `L_base = 0`, `u_top = 0`, `m_top = 1`, `CO`).
    pub const fn padded() -> Self {
        Self {
            l_start: 0,
            l_digits: [0; 3],
            u_top: 0,
            m_top: 1,
            mode: CellBoundaryMode::ClosedOpen,
        }
    }

    /// Digit of `L_base` at radix-128 position `s` (zero outside `l_start..l_start + 3`).
    #[inline]
    pub fn l_digit_at(&self, s: usize) -> i32 {
        if s >= self.l_start && s < self.l_start + 3 {
            i32::from(self.l_digits[s - self.l_start])
        } else {
            0
        }
    }

    pub(super) fn fits(&self, limbs: usize, depth: usize) -> bool {
        self.u_top <= limbs
            && self.u_top < depth.div_ceil(2)
            && (1..=MAX_M_TOP).contains(&self.m_top)
            // Zero lower endpoints can start above trimmed zero carries.
            && self.l_start < MAX_CARRY_DEPTH
            && !self.l_digits.contains(&i8::MIN)
            && self.l_max_index() < depth
    }

    /// Highest nonzero radix-128 index occupied by `L_base` (or `0` when `L_base == 0`).
    pub fn l_max_index(&self) -> usize {
        for offset in (0..3).rev() {
            if self.l_digits[offset] != 0 {
                return self.l_start.saturating_add(offset);
            }
        }
        0
    }
}

/// Unsigned 640-bit stack integer (`10 x u64`, little-endian limbs) for exact
/// arbitrary-grid BF16 arithmetic up to `S_p = 75` (`548` bits < `640` bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct U640([u64; 10]);

impl U640 {
    const ZERO: Self = Self([0; 10]);

    fn from_u64(v: u64) -> Self {
        let mut out = [0u64; 10];
        out[0] = v;
        Self(out)
    }

    fn bit_len(&self) -> u32 {
        for (i, &w) in self.0.iter().enumerate().rev() {
            if w != 0 {
                return (i as u32) * 64 + (64 - w.leading_zeros());
            }
        }
        0
    }

    fn is_zero(&self) -> bool {
        self.0 == [0; 10]
    }

    fn cmp_mag(&self, other: &Self) -> core::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn add_assign(&mut self, rhs: &Self) -> Result<(), IrError> {
        let mut carry = 0u128;
        for (a, &b) in self.0.iter_mut().zip(&rhs.0) {
            let sum = u128::from(*a) + u128::from(b) + carry;
            *a = sum as u64;
            carry = sum >> 64;
        }
        if carry != 0 {
            return Err(invalid("640-bit unsigned addition overflow"));
        }
        Ok(())
    }

    fn sub_assign(&mut self, rhs: &Self) -> Result<(), IrError> {
        let mut borrow = 0u128;
        for (a, &b) in self.0.iter_mut().zip(&rhs.0) {
            let need = u128::from(b) + borrow;
            if u128::from(*a) >= need {
                *a = (u128::from(*a) - need) as u64;
                borrow = 0;
            } else {
                *a = ((1u128 << 64) + u128::from(*a) - need) as u64;
                borrow = 1;
            }
        }
        if borrow != 0 {
            return Err(invalid("640-bit unsigned subtraction underflow"));
        }
        Ok(())
    }

    fn shl(self, bits: u32) -> Result<Self, IrError> {
        if self.is_zero() || bits == 0 {
            return Ok(self);
        }
        let word_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        if word_shift >= 10 {
            return Err(invalid("640-bit shift overflow"));
        }
        let mut out = [0u64; 10];
        for (i, &w) in self.0.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let dst = i + word_shift;
            if dst >= 10 {
                return Err(invalid("640-bit shift overflow"));
            }
            out[dst] |= w << bit_shift;
            if bit_shift != 0 {
                let hi = w >> (64 - bit_shift);
                if hi != 0 {
                    if dst + 1 >= 10 {
                        return Err(invalid("640-bit shift overflow"));
                    }
                    out[dst + 1] |= hi;
                }
            }
        }
        Ok(Self(out))
    }

    fn mul_u64(self, factor: u64) -> Result<Self, IrError> {
        let mut out = [0u64; 10];
        let mut carry = 0u128;
        for (dst, &w) in out.iter_mut().zip(&self.0) {
            let prod = u128::from(w) * u128::from(factor) + carry;
            *dst = prod as u64;
            carry = prod >> 64;
        }
        if carry != 0 {
            return Err(invalid("640-bit multiply overflow"));
        }
        Ok(Self(out))
    }
}

/// Signed 640-bit stack integer (sign-magnitude, canonical zero has `neg = false`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct I640 {
    neg: bool,
    mag: U640,
}

impl I640 {
    const ZERO: Self = Self {
        neg: false,
        mag: U640::ZERO,
    };

    fn from_i64(v: i64) -> Self {
        Self {
            neg: v < 0,
            mag: U640::from_u64(v.unsigned_abs()),
        }
    }

    fn from_shifted_i64(v: i64, shift: u32) -> Result<Self, IrError> {
        if v == 0 {
            return Ok(Self::ZERO);
        }
        Ok(Self {
            neg: v < 0,
            mag: U640::from_u64(v.unsigned_abs()).shl(shift)?,
        })
    }

    fn neg(self) -> Self {
        if self.mag.is_zero() {
            Self::ZERO
        } else {
            Self {
                neg: !self.neg,
                mag: self.mag,
            }
        }
    }

    fn cmp_signed(&self, other: &Self) -> core::cmp::Ordering {
        use core::cmp::Ordering;
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.mag.cmp_mag(&other.mag),
            (true, true) => other.mag.cmp_mag(&self.mag),
        }
    }

    fn add(self, rhs: Self) -> Result<Self, IrError> {
        if self.neg == rhs.neg {
            let mut mag = self.mag;
            mag.add_assign(&rhs.mag)?;
            Ok(Self {
                neg: if mag.is_zero() { false } else { self.neg },
                mag,
            })
        } else {
            match self.mag.cmp_mag(&rhs.mag) {
                core::cmp::Ordering::Equal => Ok(Self::ZERO),
                core::cmp::Ordering::Greater => {
                    let mut mag = self.mag;
                    mag.sub_assign(&rhs.mag)?;
                    Ok(Self { neg: self.neg, mag })
                }
                core::cmp::Ordering::Less => {
                    let mut mag = rhs.mag;
                    mag.sub_assign(&self.mag)?;
                    Ok(Self { neg: rhs.neg, mag })
                }
            }
        }
    }

    fn sub(self, rhs: Self) -> Result<Self, IrError> {
        self.add(rhs.neg())
    }
}

/// Computes `I_max(K, S_p) = B * (128^{S_p} - 1) / 127 = (2 * K * 127) * (128^{S_p} - 1)`.
fn max_reachable_i(k_width: usize, s_p: usize) -> Result<U640, IrError> {
    // B / 127 = 2 * K * 127 exactly!
    let factor = 2u64 * (k_width as u64) * (DIGIT_MAX as u64);
    let mut pow = U640::from_u64(1).shl((7 * s_p) as u32)?;
    pow.sub_assign(&U640::from_u64(1))?;
    pow.mul_u64(factor)
}

/// Exact floor division by `2^sh` for any `sh >= 1` and `|x| <= 1022`.
#[inline]
fn div_pow2_floor(x: i64, sh: u32) -> i64 {
    if sh >= 63 {
        if x < 0 {
            -1
        } else {
            0
        }
    } else {
        x >> sh
    }
}

/// Exact ceiling division by `2^sh` for any `sh >= 1` and `|x| <= 1022`.
#[inline]
fn div_pow2_ceil(x: i64, sh: u32) -> i64 {
    -div_pow2_floor(-x, sh)
}

/// Computes the exact reachable BF16 rounding cell on `2^{e_0}` (clamping `±0` strictly
/// inward when `S_p` is small), rejecting non-finite words and infeasible/unreachable cells.
pub fn bf16_rounding_cell(
    word: u16,
    e0: i32,
    k_width: usize,
    s_p: usize,
) -> Result<Bf16RoundingCell, IrError> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width)
        || !(1..=MAX_DIAGONALS).contains(&s_p)
        || !(-266..=254).contains(&e0)
    {
        return Err(invalid("BF16 rounding cell geometry out of range"));
    }
    let mag_bits = word & 0x7FFF;
    let neg = (word & 0x8000) != 0;
    let exp = (mag_bits >> 7) & 0xFF;
    let frac = mag_bits & 0x7F;
    if exp == 0xFF {
        return Err(invalid("non-finite BF16 output word rejected"));
    }
    let sig = i64::from(frac) + if exp == 0 { 0 } else { 128 };
    let unit = i32::from(exp.max(1)) - 134;
    let (l_num, u_num, closed_l, closed_u) = if mag_bits == 0 {
        if !neg {
            (0i64, 2i64, true, true)
        } else {
            (-2i64, 0i64, true, false)
        }
    } else {
        let even = (mag_bits & 1) == 0;
        let lo_pos = if exp >= 2 && frac == 0 {
            4 * sig - 1
        } else {
            4 * sig - 2
        };
        let hi_pos = 4 * sig + 2;
        if !neg {
            (lo_pos, hi_pos, even, even)
        } else {
            (-hi_pos, -lo_pos, even, even)
        }
    };

    let i_max = max_reachable_i(k_width, s_p)?;
    let pos_max = I640 {
        neg: false,
        mag: i_max,
    };
    let neg_max = pos_max.neg();

    let grid_exp = unit - 2;
    if e0 <= grid_exp {
        let sh = (grid_exp - e0) as u32;
        let l_scaled = I640::from_shifted_i64(l_num, sh)?;
        let u_scaled = I640::from_shifted_i64(u_num, sh)?;
        let l_int = if closed_l {
            l_scaled
        } else {
            l_scaled.add(I640::from_i64(1))?
        };
        let u_int = if closed_u {
            u_scaled
        } else {
            u_scaled.sub(I640::from_i64(1))?
        };
        if u_int.cmp_signed(&neg_max).is_lt() || l_int.cmp_signed(&pos_max).is_gt() {
            return Err(invalid("served BF16 word unreachable by contraction bound"));
        }

        // Strictly-shrinking power-of-2 +/-0 clamping: cap = 2^{k_cap} > I_max,
        // guaranteeing cap <= 2 * I_max < 4 * 128^{S_p + 3} << 128^{S_p + 4},
        // |L_base| < 128^{S_p + 4}, 2 * u_cap <= S_p + 3, and q_{M-1} == 0 at M = S_p + 4.
        if mag_bits == 0 {
            let k_cap = i_max.bit_len();
            let cap = U640::from_u64(1).shl(k_cap)?;
            let u_cap = (k_cap / 14) as usize;
            let m_cap = 1u32 << (k_cap % 14);
            let cap_pos = I640 {
                neg: false,
                mag: cap,
            };
            let cap_neg = cap_pos.neg();
            if !neg && u_int.cmp_signed(&cap_pos).is_ge() {
                return Ok(Bf16RoundingCell {
                    l_start: 0,
                    l_digits: [0; 3],
                    u_top: u_cap,
                    m_top: m_cap,
                    mode: CellBoundaryMode::ClosedOpen,
                });
            }
            if neg && l_int.cmp_signed(&cap_neg).is_lt() {
                let l_start = (k_cap / 7) as usize;
                let neg_digit = -(1i8 << (k_cap % 7));
                return Ok(Bf16RoundingCell {
                    l_start,
                    l_digits: [neg_digit, 0, 0],
                    u_top: u_cap,
                    m_top: m_cap,
                    mode: CellBoundaryMode::ClosedOpen,
                });
            }
        }

        let l_start = (sh / 7) as usize;
        let r_l = sh % 7;
        let shifted_mag = (l_num.unsigned_abs() as u32) << r_l;
        let sgn = if l_num < 0 { -1i8 } else { 1i8 };
        let l_digits = [
            sgn * (shifted_mag & 127) as i8,
            sgn * ((shifted_mag >> 7) & 127) as i8,
            sgn * ((shifted_mag >> 14) & 127) as i8,
        ];
        let diff = u_num - l_num;
        let (u_top, m_top) = match diff {
            2 => {
                let k = sh + 1;
                ((k / 14) as usize, 1u32 << (k % 14))
            }
            4 => {
                let k = sh + 2;
                ((k / 14) as usize, 1u32 << (k % 14))
            }
            3 => ((sh / 14) as usize, 3u32 << (sh % 14)),
            _ => return Err(invalid("unexpected BF16 cell width")),
        };
        let mode = match (closed_l, closed_u) {
            (true, true) => CellBoundaryMode::ClosedClosed,
            (false, false) => CellBoundaryMode::OpenOpen,
            (true, false) => CellBoundaryMode::ClosedOpen,
            (false, true) => return Err(invalid("unsupported BF16 cell boundary mode")),
        };
        Ok(Bf16RoundingCell {
            l_start,
            l_digits,
            u_top,
            m_top,
            mode,
        })
    } else {
        let sh = (e0 - grid_exp) as u32;
        let l_int_scalar = if closed_l {
            div_pow2_ceil(l_num, sh)
        } else {
            div_pow2_floor(l_num, sh) + 1
        };
        let u_int_scalar = if closed_u {
            div_pow2_floor(u_num, sh)
        } else {
            div_pow2_ceil(u_num, sh) - 1
        };
        if l_int_scalar > u_int_scalar {
            return Err(invalid("served BF16 word infeasible on coarse e0 grid"));
        }
        let l_int = I640::from_i64(l_int_scalar);
        let u_int = I640::from_i64(u_int_scalar);
        if u_int.cmp_signed(&neg_max).is_lt() || l_int.cmp_signed(&pos_max).is_gt() {
            return Err(invalid("served BF16 word unreachable by contraction bound"));
        }
        let m_top = (u_int_scalar - l_int_scalar + 1) as u32;
        let mag = l_int_scalar.unsigned_abs() as u32;
        let sgn = if l_int_scalar < 0 { -1i8 } else { 1i8 };
        let l_digits = [sgn * (mag & 127) as i8, sgn * ((mag >> 7) & 127) as i8, 0];
        Ok(Bf16RoundingCell {
            l_start: 0,
            l_digits,
            u_top: 0,
            m_top,
            mode: CellBoundaryMode::ClosedOpen,
        })
    }
}

/// Complete carry-collapse witness for a dyadic-padded batch of `N = 2^n` instances.
///
/// Columns are stored in canonical order:
/// - `d_limbs[0..u_limbs]` (each `M31` in `[0, 16_383]`),
/// - `d_top` (`M31` in `[0, m_top - 1]`),
/// - `aux` (`M31`: `b_mid` on `CC`, `S_low^-1` on `OO`, `0` on `CO`/padded),
/// - carries:
///   - `Narrow16`: `q_lo[0..num_carries]` storing `q_s + 32_768 in [0, 65_535]`,
///   - `Wide23`: `q_lo[0..num_carries]` (`[0, 65_535]`) and `q_hi[0..num_carries]` (`[0, 127]`),
///     with `q_s = q_lo + 65_536 * q_hi - 2^22`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CarryCollapseWitness {
    pub live_rows: usize,
    pub padded_rows: usize,
    pub k_width: usize,
    pub regime: CarryRegime,
    pub carry_depth: usize,
    pub u_limbs: usize,
    pub cells: Vec<Bf16RoundingCell>,
    pub d_limbs: Vec<Vec<M31>>,
    pub d_top: Vec<M31>,
    pub aux: Vec<M31>,
    pub q_lo: Vec<Vec<M31>>,
    pub q_hi: Vec<Vec<M31>>,
    pub mu_16: Vec<M31>,
    pub mu_14: Vec<M31>,
}

impl CarryCollapseWitness {
    /// Public callers can construct a witness directly. Validate before
    /// indexing columns, packing cells or starting any transcript phase.
    pub(super) fn check_public_shape(&self) -> Result<(), IrError> {
        let (len16, len14) =
            self.regime
                .lookup_lengths(self.live_rows, self.carry_depth, self.u_limbs)?;
        let hi = if self.regime == CarryRegime::Wide23 {
            self.num_carries()
        } else {
            0
        };
        if self.live_rows.next_power_of_two() != self.padded_rows
            || self.cells.len() != self.padded_rows
            || self.d_limbs.len() != self.u_limbs
            || self.q_lo.len() != self.num_carries()
            || self.q_hi.len() != hi
            || self.mu_16.len() != RANGE16_TABLE_LEN
            || self.mu_14.len() != RANGE14_TABLE_LEN
            || self.mu_16.iter().map(|x| u64::from(x.value())).sum::<u64>() != len16 as u64
            || self.mu_14.iter().map(|x| u64::from(x.value())).sum::<u64>() != len14 as u64
            || self
                .committed_columns()
                .iter()
                .any(|c| c.len() != self.padded_rows)
            || self.cells[..self.live_rows]
                .iter()
                .any(|c| !c.fits(self.u_limbs, self.carry_depth))
            || self.cells[self.live_rows..]
                .iter()
                .any(|c| *c != Bf16RoundingCell::padded())
        {
            return Err(invalid("malformed window witness"));
        }
        Ok(())
    }

    /// Number of carry polynomials (`M - 1`, since `q_{M-1} == 0`).
    pub fn num_carries(&self) -> usize {
        self.carry_depth.saturating_sub(1)
    }

    /// Total number of committed `M31` witness columns (each of length `padded_rows`).
    pub fn committed_column_count(&self) -> usize {
        let carry_cols = match self.regime {
            CarryRegime::Narrow16 => self.num_carries(),
            CarryRegime::Wide23 => 2 * self.num_carries(),
        };
        self.u_limbs + 2 + carry_cols
    }

    /// Returns references to all committed `M31` witness columns in canonical order:
    /// `[d_0..d_{U-1}, d_top, aux, q_lo_0..q_lo_{C-1}, (Wide23: q_hi_0..q_hi_{C-1})]`.
    pub fn committed_columns(&self) -> Vec<&[M31]> {
        let mut cols = Vec::with_capacity(self.committed_column_count());
        for d in &self.d_limbs {
            cols.push(d.as_slice());
        }
        cols.push(self.d_top.as_slice());
        cols.push(self.aux.as_slice());
        for q in &self.q_lo {
            cols.push(q.as_slice());
        }
        if self.regime == CarryRegime::Wide23 {
            for q in &self.q_hi {
                cols.push(q.as_slice());
            }
        }
        cols
    }

    /// Number of `range_16` query columns (live committed + virtual `g_top`).
    pub fn range16_column_count(&self) -> usize {
        // q_lo (num_carries) + d_top (1) + virtual g_top (1)
        self.num_carries() + 2
    }

    /// Number of `range_14` query columns (`d_u`, plus `Wide23` `q_hi` and virtual `127 - q_hi`).
    pub fn range14_column_count(&self) -> usize {
        match self.regime {
            CarryRegime::Narrow16 => self.u_limbs,
            CarryRegime::Wide23 => self.u_limbs + 2 * self.num_carries(),
        }
    }

    /// Builds the padded dyadic `range_16` query vector (column-major: `[col * padded_rows + row]`).
    pub fn build_range16_queries(&self) -> Result<Vec<M31>, IrError> {
        let cols = self.range16_column_count();
        let padded_cols = cols.next_power_of_two();
        let total = padded_cols
            .checked_mul(self.padded_rows)
            .ok_or_else(|| invalid("range_16 query table size overflow"))?;
        if total > MAX_LOOKUP_PARTITION_SIZE {
            return Err(invalid("range_16 query table exceeds 2^27 partition cap"));
        }
        let mut out = vec![M31::ZERO; total];
        let mut cursor = 0usize;
        for q in &self.q_lo {
            out[cursor..cursor + self.padded_rows].copy_from_slice(q);
            cursor += self.padded_rows;
        }
        out[cursor..cursor + self.padded_rows].copy_from_slice(&self.d_top);
        cursor += self.padded_rows;
        let g_slice = &mut out[cursor..cursor + self.padded_rows];
        let workers = cc_workers(self.padded_rows, 8_192);
        if workers <= 1 {
            for (dst, (cell, &dt)) in g_slice.iter_mut().zip(self.cells.iter().zip(&self.d_top)) {
                *dst = M31::new(cell.m_top - 1) - dt;
            }
        } else {
            let chunk = self.padded_rows.div_ceil(workers);
            std::thread::scope(|scope| {
                for ((dst_c, cell_c), dt_c) in g_slice
                    .chunks_mut(chunk)
                    .zip(self.cells.chunks(chunk))
                    .zip(self.d_top.chunks(chunk))
                {
                    scope.spawn(move || {
                        for (dst, (cell, &dt)) in dst_c.iter_mut().zip(cell_c.iter().zip(dt_c)) {
                            *dst = M31::new(cell.m_top - 1) - dt;
                        }
                    });
                }
            });
        }
        Ok(out)
    }

    /// Builds the padded dyadic `range_14` query vector (empty if `range14_column_count() == 0`).
    pub fn build_range14_queries(&self) -> Result<Vec<M31>, IrError> {
        let cols = self.range14_column_count();
        if cols == 0 {
            return Ok(Vec::new());
        }
        let padded_cols = cols.next_power_of_two();
        let total = padded_cols
            .checked_mul(self.padded_rows)
            .ok_or_else(|| invalid("range_14 query table size overflow"))?;
        if total > MAX_LOOKUP_PARTITION_SIZE {
            return Err(invalid("range_14 query table exceeds 2^27 partition cap"));
        }
        let mut out = vec![M31::ZERO; total];
        let mut cursor = 0usize;
        for d in &self.d_limbs {
            out[cursor..cursor + self.padded_rows].copy_from_slice(d);
            cursor += self.padded_rows;
        }
        if self.regime == CarryRegime::Wide23 {
            for q in &self.q_hi {
                out[cursor..cursor + self.padded_rows].copy_from_slice(q);
                cursor += self.padded_rows;
            }
            for q in &self.q_hi {
                for (dst, &v) in out[cursor..cursor + self.padded_rows]
                    .iter_mut()
                    .zip(q.iter())
                {
                    *dst = M31::new(127) - v;
                }
                cursor += self.padded_rows;
            }
        }
        Ok(out)
    }
}

/// Constructs the deterministic, zero-abort carry-collapse witness for a batch of exact
/// diagonal rows, validating every contraction bound, rounding cell, carry equation, and
/// `HALF_M31` integer span. Escalates deterministically from `Narrow16` to `Wide23` whenever
/// any honest carry exceeds `[-32_768, 32_767]` (or when `force_wide23` is set for `TV = 0`).
pub fn build_carry_collapse_witness(
    diagonals: &[Vec<i32>],
    e0_per_row: &[i32],
    k_width: usize,
    served_words: &[u16],
    force_wide23: bool,
) -> Result<CarryCollapseWitness, IrError> {
    let rows: Vec<_> = diagonals.iter().map(Vec::as_slice).collect();
    build_carry_collapse_witness_borrowed(&rows, e0_per_row, k_width, served_words, force_wide23)
}

/// Same checked construction over immutable views into packed contraction buffers.
pub fn build_carry_collapse_witness_borrowed(
    diagonals: &[&[i32]],
    e0_per_row: &[i32],
    k_width: usize,
    served_words: &[u16],
    force_wide23: bool,
) -> Result<CarryCollapseWitness, IrError> {
    build_witness(
        diagonals,
        e0_per_row,
        k_width,
        served_words,
        force_wide23,
        None,
    )
}

pub(super) fn build_witness(
    diagonals: &[&[i32]],
    e0_per_row: &[i32],
    k_width: usize,
    served_words: &[u16],
    force_wide23: bool,
    corrections: Option<&mut PublicCarryCorrections>,
) -> Result<CarryCollapseWitness, IrError> {
    let live_rows = diagonals.len();
    if !(1..=MAX_LOOKUP_PARTITION_SIZE / 4).contains(&live_rows)
        || e0_per_row.len() != live_rows
        || served_words.len() != live_rows
    {
        return Err(invalid("carry-collapse witness input length mismatch"));
    }
    CarryRegime::Wide23.check_span(k_width)?;
    let diag_bound = 2i32 * (k_width as i32) * (DIGIT_MAX as i32) * (DIGIT_MAX as i32);

    let padded_rows = live_rows.next_power_of_two();
    let mut cells = vec![Bf16RoundingCell::padded(); padded_rows];
    let workers = cc_workers(live_rows, 2_048);
    let resolve_chunk = |diags_c: &[&[i32]],
                         e0_c: &[i32],
                         served_c: &[u16],
                         out: &mut [Bf16RoundingCell]|
     -> Result<(usize, usize, usize), IrError> {
        let mut max_u = 0usize;
        let mut max_l = 0usize;
        let mut depth = 2usize;
        let mut cache: Vec<Option<(u16, i32, usize, Bf16RoundingCell)>> = vec![None; 2048];
        for (((row, &e0), &word), dst) in diags_c.iter().zip(e0_c).zip(served_c).zip(out) {
            let s_p = row.len();
            if !(1..=MAX_DIAGONALS).contains(&s_p) {
                return Err(invalid("diagonal row width outside 1..=75"));
            }
            if row
                .iter()
                .any(|&c| !(-diag_bound..=diag_bound).contains(&c))
            {
                return Err(invalid("diagonal coefficient exceeds 2 * K * 127^2"));
            }
            let slot = ((word as usize)
                ^ ((e0 as u32 as usize).wrapping_mul(31))
                ^ (s_p.wrapping_mul(131)))
                & 2047;
            let res = match cache[slot] {
                Some((cw, ce0, csp, cached)) if cw == word && ce0 == e0 && csp == s_p => cached,
                _ => {
                    let fresh = bf16_rounding_cell(word, e0, k_width, s_p)?;
                    cache[slot] = Some((word, e0, s_p, fresh));
                    fresh
                }
            };
            max_u = max_u.max(res.u_top);
            max_l = max_l.max(res.l_max_index());
            let row_min_depth = (s_p + 4).max(2 * res.u_top + 1).max(res.l_max_index() + 1);
            if row_min_depth > MAX_CARRY_DEPTH {
                return Err(invalid("rounding cell exceeds maximum carry depth"));
            }
            depth = depth.max(row_min_depth);
            *dst = res;
        }
        Ok((max_u, max_l, depth))
    };

    let (u_limbs, max_l_idx, mut carry_depth) = if workers <= 1 {
        resolve_chunk(diagonals, e0_per_row, served_words, &mut cells)?
    } else {
        let chunk = live_rows.div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = diagonals
                .chunks(chunk)
                .zip(e0_per_row.chunks(chunk))
                .zip(served_words.chunks(chunk))
                .zip(cells[..live_rows].chunks_mut(chunk))
                .map(|(((dc, ec), sc), dst)| scope.spawn(move || resolve_chunk(dc, ec, sc, dst)))
                .collect();
            let mut max = (0, 0, 0);
            for h in handles {
                let (u, l, d) = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                max = (max.0.max(u), max.1.max(l), max.2.max(d));
            }
            Ok::<_, IrError>(max)
        })?
    };
    let min_depth = 2usize.max(2 * u_limbs + 1).max(max_l_idx + 1);
    if force_wide23 {
        CarryRegime::Wide23.lookup_lengths(live_rows, carry_depth, u_limbs)?;
    } else {
        CarryRegime::Narrow16.lookup_lengths(live_rows, min_depth, u_limbs)?;
    }
    let mut num_carries = carry_depth - 1;

    let extract_into_chunk = |diags_c: &[&[i32]],
                              cells_c: &[Bf16RoundingCell],
                              d_limbs_c: &mut [&mut [M31]],
                              d_top_c: &mut [M31],
                              aux_c: &mut [M31],
                              raw_carries_c: &mut [&mut [i32]]|
     -> Result<bool, IrError> {
        let mut needs_w23 = force_wide23;
        for (i, (row, cell)) in diags_c.iter().zip(cells_c).enumerate() {
            let a = |s: usize| {
                i64::from(row.get(s).copied().unwrap_or(0)) - i64::from(cell.l_digit_at(s))
            };
            let mut put = |s: usize, q: i64| -> Result<(), IrError> {
                if !(-i64::from(WIDE23_BIAS)..i64::from(WIDE23_BIAS)).contains(&q) {
                    return Err(invalid("carry exceeds Wide23 [-2^22, 2^22 - 1] bound"));
                }
                let q = q as i32;
                needs_w23 |= !(-NARROW16_BIAS..NARROW16_BIAS).contains(&q);
                raw_carries_c[s][i] = q;
                Ok(())
            };

            // Below the top limb, each radix-128 pair fixes one residual modulo 128².
            let mut low = 0;
            let mut digit_sum = 0u32;
            for (u, limb) in d_limbs_c.iter_mut().take(cell.u_top).enumerate() {
                let s = 2 * u;
                let even = a(s) + low;
                let odd = a(s + 1);
                let pair = even + CARRY_RADIX * odd;
                let d = pair.rem_euclid(i64::from(RESIDUAL_RADIX));
                limb[i] = M31::new(d as u32);
                digit_sum += d as u32;
                let q = (even - d) / CARRY_RADIX;
                low = (odd + q) / CARRY_RADIX;
                put(s, q)?;
                put(s + 1, low)?;
            }

            // Above it the residual is zero. Solve backwards from the zero terminal carry.
            let t = 2 * cell.u_top;
            let mut high = 0;
            for s in (t + 1..carry_depth).rev() {
                high = CARRY_RADIX * high - a(s);
                put(s - 1, high)?;
            }
            let top = a(t) + low - CARRY_RADIX * high;
            if top == i64::from(cell.m_top)
                && digit_sum == 0
                && cell.mode == CellBoundaryMode::ClosedClosed
            {
                aux_c[i] = M31::ONE;
            } else {
                if !(0..i64::from(cell.m_top)).contains(&top) {
                    return Err(invalid(
                        "served BF16 word disagrees with exact single-rounding of diagonals",
                    ));
                }
                d_top_c[i] = M31::new(top as u32);
                if cell.mode == CellBoundaryMode::OpenOpen {
                    digit_sum += top as u32;
                    if digit_sum == 0 || digit_sum >= M31_PRIME {
                        return Err(invalid("OpenOpen cell requires strictly positive Delta"));
                    }
                    aux_c[i] = M31::new(digit_sum)
                        .inv()
                        .ok_or_else(|| invalid("OpenOpen S_low lacks M31 inverse"))?;
                }
            }
        }
        Ok(needs_w23)
    };

    let mut d_limbs = vec![vec![M31::ZERO; padded_rows]; u_limbs];
    let mut d_top = vec![M31::ZERO; padded_rows];
    let mut aux = vec![M31::ZERO; padded_rows];
    let mut raw_carries = vec![vec![0i32; padded_rows]; num_carries];
    let mut needs_wide23 = force_wide23;

    if workers <= 1 {
        let mut dl_refs: Vec<&mut [M31]> = d_limbs
            .iter_mut()
            .map(|col| &mut col[..live_rows])
            .collect();
        let mut rc_refs: Vec<&mut [i32]> = raw_carries
            .iter_mut()
            .map(|col| &mut col[..live_rows])
            .collect();
        needs_wide23 |= extract_into_chunk(
            diagonals,
            &cells,
            &mut dl_refs,
            &mut d_top[..live_rows],
            &mut aux[..live_rows],
            &mut rc_refs,
        )?;
    } else {
        let chunk = live_rows.div_ceil(workers);
        let num_chunks = live_rows.div_ceil(chunk);
        let mut dl_by_chunk: Vec<Vec<&mut [M31]>> = (0..num_chunks)
            .map(|_| Vec::with_capacity(u_limbs))
            .collect();
        for col in &mut d_limbs {
            for (ci, slice) in col[..live_rows].chunks_mut(chunk).enumerate() {
                dl_by_chunk[ci].push(slice);
            }
        }
        let mut rc_by_chunk: Vec<Vec<&mut [i32]>> = (0..num_chunks)
            .map(|_| Vec::with_capacity(num_carries))
            .collect();
        for col in &mut raw_carries {
            for (ci, slice) in col[..live_rows].chunks_mut(chunk).enumerate() {
                rc_by_chunk[ci].push(slice);
            }
        }
        let flags: Vec<bool> = std::thread::scope(|scope| {
            let handles: Vec<_> = diagonals
                .chunks(chunk)
                .zip(cells.chunks(chunk))
                .zip(dl_by_chunk)
                .zip(d_top[..live_rows].chunks_mut(chunk))
                .zip(aux[..live_rows].chunks_mut(chunk))
                .zip(rc_by_chunk)
                .map(|(((((dc, rc), mut dlc), dtc), axc), mut rcc)| {
                    scope.spawn(move || extract_into_chunk(dc, rc, &mut dlc, dtc, axc, &mut rcc))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect::<Result<Vec<_>, _>>()
        })?;
        for f in flags {
            needs_wide23 |= f;
        }
    }

    // On public Stage A runs (!force_wide23), drop trailing all-zero carry columns above
    // max(2, 2*u_limbs + 1, max_l_idx + 1). On fixed-complete Stage B (force_wide23), keep the
    // data-independent carry_depth = max(S_p + 4, ...) to avoid leaking carry magnitude.
    if !force_wide23 {
        let highest_nonzero_carry = raw_carries
            .iter()
            .rposition(|col| col[..live_rows].iter().any(|&q| q != 0));
        let tight_depth = match highest_nonzero_carry {
            Some(s) => min_depth.max(s + 2),
            None => min_depth,
        }
        .min(carry_depth);
        if tight_depth < carry_depth {
            debug_assert!(diagonals
                .iter()
                .all(|r| r.iter().skip(tight_depth).all(|&c| c == 0)));
            carry_depth = tight_depth;
            num_carries = carry_depth - 1;
            raw_carries.truncate(num_carries);
        }
    }

    if needs_wide23 && !force_wide23 {
        if let Some(out) = corrections {
            needs_wide23 = !out.split(&mut raw_carries, live_rows, k_width)?;
        }
    }
    let regime = if needs_wide23 {
        CarryRegime::Wide23
    } else {
        CarryRegime::Narrow16
    };
    regime.check_span(k_width)?;
    regime.lookup_lengths(live_rows, carry_depth, u_limbs)?;

    let (q_lo, q_hi) = match regime {
        CarryRegime::Narrow16 => {
            let mut lo = vec![vec![M31::ZERO; padded_rows]; num_carries];
            if workers > 1 && num_carries >= 2 {
                std::thread::scope(|scope| {
                    for (dst_col, src_col) in lo.iter_mut().zip(&raw_carries) {
                        scope.spawn(move || {
                            for (dst, &q) in dst_col.iter_mut().zip(src_col) {
                                *dst = M31::new((q + NARROW16_BIAS) as u32);
                            }
                        });
                    }
                });
            } else {
                for (dst_col, src_col) in lo.iter_mut().zip(&raw_carries) {
                    for (dst, &q) in dst_col.iter_mut().zip(src_col) {
                        *dst = M31::new((q + NARROW16_BIAS) as u32);
                    }
                }
            }
            (lo, Vec::new())
        }
        CarryRegime::Wide23 => {
            let mut lo = vec![vec![M31::ZERO; padded_rows]; num_carries];
            let mut hi = vec![vec![M31::ZERO; padded_rows]; num_carries];
            if workers > 1 && num_carries >= 2 {
                std::thread::scope(|scope| {
                    for ((dst_lo, dst_hi), src_col) in
                        lo.iter_mut().zip(hi.iter_mut()).zip(&raw_carries)
                    {
                        scope.spawn(move || {
                            for ((dl, dh), &q) in
                                dst_lo.iter_mut().zip(dst_hi.iter_mut()).zip(src_col)
                            {
                                let shifted = (q + WIDE23_BIAS) as u32;
                                *dl = M31::new(shifted & 0xFFFF);
                                *dh = M31::new(shifted >> 16);
                            }
                        });
                    }
                });
            } else {
                for ((dst_lo, dst_hi), src_col) in
                    lo.iter_mut().zip(hi.iter_mut()).zip(&raw_carries)
                {
                    for ((dl, dh), &q) in dst_lo.iter_mut().zip(dst_hi.iter_mut()).zip(src_col) {
                        let shifted = (q + WIDE23_BIAS) as u32;
                        *dl = M31::new(shifted & 0xFFFF);
                        *dh = M31::new(shifted >> 16);
                    }
                }
            }
            (lo, hi)
        }
    };

    let mut witness = CarryCollapseWitness {
        live_rows,
        padded_rows,
        k_width,
        regime,
        carry_depth,
        u_limbs,
        cells,
        d_limbs,
        d_top,
        aux,
        q_lo,
        q_hi,
        mu_16: Vec::new(),
        mu_14: Vec::new(),
    };

    // Populate exact histograms in parallel directly from witness columns without
    // materializing temporary multi-megabyte query tables.
    let (mu_16, mu_14) = if !cfg!(miri) && padded_rows >= 4_096 {
        let w_ref = &witness;
        let (r16, r14) = std::thread::scope(|scope| {
            let h16 = scope.spawn(move || build_direct_mu_16(w_ref));
            let r14 = build_direct_mu_14(w_ref);
            let r16 = h16.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            (r16, r14)
        });
        (r16?, r14?)
    } else {
        (build_direct_mu_16(&witness)?, build_direct_mu_14(&witness)?)
    };
    witness.mu_16 = mu_16;
    witness.mu_14 = mu_14;

    Ok(witness)
}

#[inline]
pub(super) fn cc_workers(elems: usize, min_per_worker: usize) -> usize {
    if cfg!(miri) || elems < 2 * min_per_worker {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16)
        .min(elems / min_per_worker)
        .max(1)
}

fn build_direct_mu_16(witness: &CarryCollapseWitness) -> Result<Vec<M31>, IrError> {
    let cols = witness.range16_column_count();
    let padded_cols = cols.next_power_of_two();
    let total = padded_cols
        .checked_mul(witness.padded_rows)
        .ok_or_else(|| invalid("range_16 query table size overflow"))?;
    if total > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("lookup query count exceeds 2^27 anti-wrap cap"));
    }
    let mut counts = vec![0u32; RANGE16_TABLE_LEN];
    counts[0] += ((padded_cols - cols) * witness.padded_rows) as u32;
    for q_col in &witness.q_lo {
        for &v in q_col {
            let idx = v.value() as usize;
            if idx >= RANGE16_TABLE_LEN {
                return Err(invalid("witness cell outside declared range lookup table"));
            }
            counts[idx] += 1;
        }
    }
    for (cell, &dt) in witness.cells.iter().zip(&witness.d_top) {
        let d_idx = dt.value() as usize;
        let g_idx = (M31::new(cell.m_top - 1) - dt).value() as usize;
        if d_idx >= RANGE16_TABLE_LEN || g_idx >= RANGE16_TABLE_LEN {
            return Err(invalid("witness cell outside declared range lookup table"));
        }
        counts[d_idx] += 1;
        counts[g_idx] += 1;
    }
    Ok(counts.into_iter().map(M31::new).collect())
}

fn build_direct_mu_14(witness: &CarryCollapseWitness) -> Result<Vec<M31>, IrError> {
    let cols = witness.range14_column_count();
    if cols == 0 {
        return Ok(vec![M31::ZERO; RANGE14_TABLE_LEN]);
    }
    let padded_cols = cols.next_power_of_two();
    let total = padded_cols
        .checked_mul(witness.padded_rows)
        .ok_or_else(|| invalid("range_14 query table size overflow"))?;
    if total > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("lookup query count exceeds 2^27 anti-wrap cap"));
    }
    let mut counts = vec![0u32; RANGE14_TABLE_LEN];
    counts[0] += ((padded_cols - cols) * witness.padded_rows) as u32;
    for d_col in &witness.d_limbs {
        for &v in d_col {
            let idx = v.value() as usize;
            if idx >= RANGE14_TABLE_LEN {
                return Err(invalid("witness cell outside declared range lookup table"));
            }
            counts[idx] += 1;
        }
    }
    if witness.regime == CarryRegime::Wide23 {
        for q_col in &witness.q_hi {
            for &v in q_col {
                let idx = v.value() as usize;
                let comp = (M31::new(127) - v).value() as usize;
                if idx >= RANGE14_TABLE_LEN || comp >= RANGE14_TABLE_LEN {
                    return Err(invalid("witness cell outside declared range lookup table"));
                }
                counts[idx] += 1;
                counts[comp] += 1;
            }
        }
    }
    Ok(counts.into_iter().map(M31::new).collect())
}

pub(super) fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidCqis { reason }
}
