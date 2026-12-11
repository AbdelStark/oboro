//! Exact 640-bit arithmetic, BF16 rounding-cell decomposition, and zero-abort
//! carry-collapse witness construction (RFC-0015 §1–§2).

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

    /// Checks the static worst-case `M31` integer span for `C_s - l_s - digit_val_s - 128 q_s + q_{s-1}`
    /// at reduction width `k_width`, returning `Err` if the span exceeds `HALF_M31`.
    pub fn check_span(self, k_width: usize) -> Result<(), IrError> {
        if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
            return Err(invalid("carry-collapse reduction width outside 1..=16384"));
        }
        let b = 2i128 * (k_width as i128) * i128::from(DIGIT_MAX) * i128::from(DIGIT_MAX);
        let max_abs = b
            + i128::from(DIGIT_MAX)
            + i128::from(MAX_M_TOP)
            + i128::from(CARRY_RADIX + 1) * i128::from(self.abs_max());
        check_integer_span(max_abs).map_err(|_| IrError::ContractionSpanOverflow { max_abs })
    }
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

    /// Highest nonzero radix-128 index occupied by `L_base` (or `0` when `L_base == 0`).
    pub fn l_max_index(&self) -> usize {
        for offset in (0..3).rev() {
            if self.l_digits[offset] != 0 {
                return self.l_start + offset;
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

    fn shr(self, bits: u32) -> Self {
        let word_shift = (bits / 64) as usize;
        let bit_shift = bits % 64;
        if word_shift >= 10 {
            return Self::ZERO;
        }
        let mut out = [0u64; 10];
        for i in word_shift..10 {
            let mut val = self.0[i] >> bit_shift;
            if bit_shift != 0 && i + 1 < 10 {
                val |= self.0[i + 1] << (64 - bit_shift);
            }
            out[i - word_shift] = val;
        }
        Self(out)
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

    fn low_u32(&self) -> u32 {
        self.0[0] as u32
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

    #[inline]
    fn to_i128_checked(self) -> Option<i128> {
        if self.mag.0[2..].iter().any(|&w| w != 0) {
            return None;
        }
        let mag128 = u128::from(self.mag.0[0]) | (u128::from(self.mag.0[1]) << 64);
        if mag128 >= (1u128 << 126) {
            return None;
        }
        let signed = mag128 as i128;
        Some(if self.neg { -signed } else { signed })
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

#[derive(Clone, Copy, Debug)]
struct ResolvedCell {
    cell: Bf16RoundingCell,
    l_base: I640,
    l_int: I640,
    u_int: I640,
}

fn resolve_bf16_cell(
    word: u16,
    e0: i32,
    k_width: usize,
    s_p: usize,
) -> Result<ResolvedCell, IrError> {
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
                let mut u_clamped = cap;
                u_clamped.sub_assign(&U640::from_u64(1))?;
                return Ok(ResolvedCell {
                    cell: Bf16RoundingCell {
                        l_start: 0,
                        l_digits: [0; 3],
                        u_top: u_cap,
                        m_top: m_cap,
                        mode: CellBoundaryMode::ClosedOpen,
                    },
                    l_base: I640::ZERO,
                    l_int: I640::ZERO,
                    u_int: I640 {
                        neg: false,
                        mag: u_clamped,
                    },
                });
            }
            if neg && l_int.cmp_signed(&cap_neg).is_lt() {
                let l_start = (k_cap / 7) as usize;
                let neg_digit = -(1i8 << (k_cap % 7));
                return Ok(ResolvedCell {
                    cell: Bf16RoundingCell {
                        l_start,
                        l_digits: [neg_digit, 0, 0],
                        u_top: u_cap,
                        m_top: m_cap,
                        mode: CellBoundaryMode::ClosedOpen,
                    },
                    l_base: cap_neg,
                    l_int: cap_neg,
                    u_int: I640::from_i64(-1),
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
        Ok(ResolvedCell {
            cell: Bf16RoundingCell {
                l_start,
                l_digits,
                u_top,
                m_top,
                mode,
            },
            l_base: l_scaled,
            l_int,
            u_int,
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
        Ok(ResolvedCell {
            cell: Bf16RoundingCell {
                l_start: 0,
                l_digits,
                u_top: 0,
                m_top,
                mode: CellBoundaryMode::ClosedOpen,
            },
            l_base: l_int,
            l_int,
            u_int,
        })
    }
}

/// Computes the exact reachable BF16 rounding cell on `2^{e_0}` (clamping `±0` strictly
/// inward when `S_p` is small), rejecting non-finite words and infeasible/unreachable cells.
pub fn bf16_rounding_cell(
    word: u16,
    e0: i32,
    k_width: usize,
    s_p: usize,
) -> Result<Bf16RoundingCell, IrError> {
    Ok(resolve_bf16_cell(word, e0, k_width, s_p)?.cell)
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
    let live_rows = diagonals.len();
    if live_rows == 0 || e0_per_row.len() != live_rows || served_words.len() != live_rows {
        return Err(invalid("carry-collapse witness input length mismatch"));
    }
    CarryRegime::Wide23.check_span(k_width)?;
    let diag_bound = 2i32 * (k_width as i32) * (DIGIT_MAX as i32) * (DIGIT_MAX as i32);

    // Pass 1: validate diagonal bounds and resolve BF16 cells (parallelized across row chunks).
    let workers = cc_workers(live_rows, 2_048);
    let resolve_chunk = |diags_c: &[Vec<i32>],
                         e0_c: &[i32],
                         served_c: &[u16]|
     -> Result<(Vec<ResolvedCell>, usize, usize, usize), IrError> {
        let mut out = Vec::with_capacity(diags_c.len());
        let mut max_u = 0usize;
        let mut max_l = 0usize;
        let mut depth = 2usize;
        let mut cache: Vec<Option<(u16, i32, usize, ResolvedCell)>> = vec![None; 2048];
        for ((row, &e0), &word) in diags_c.iter().zip(e0_c).zip(served_c) {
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
                    let fresh = resolve_bf16_cell(word, e0, k_width, s_p)?;
                    cache[slot] = Some((word, e0, s_p, fresh));
                    fresh
                }
            };
            max_u = max_u.max(res.cell.u_top);
            max_l = max_l.max(res.cell.l_max_index());
            let row_min_depth = (s_p + 4)
                .max(2 * res.cell.u_top + 1)
                .max(res.cell.l_max_index() + 1)
                .min(MAX_CARRY_DEPTH);
            depth = depth.max(row_min_depth);
            out.push(res);
        }
        Ok((out, max_u, max_l, depth))
    };

    let (resolved, max_u_top, max_l_idx, mut carry_depth) = if workers <= 1 {
        resolve_chunk(diagonals, e0_per_row, served_words)?
    } else {
        let chunk = live_rows.div_ceil(workers);
        let parts: Vec<(Vec<ResolvedCell>, usize, usize, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = diagonals
                .chunks(chunk)
                .zip(e0_per_row.chunks(chunk))
                .zip(served_words.chunks(chunk))
                .map(|((dc, ec), sc)| scope.spawn(move || resolve_chunk(dc, ec, sc)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let mut all = Vec::with_capacity(live_rows);
        let mut max_u = 0usize;
        let mut max_l = 0usize;
        let mut depth = 2usize;
        for (part, u, l, d) in parts {
            all.extend(part);
            max_u = max_u.max(u);
            max_l = max_l.max(l);
            depth = depth.max(d);
        }
        (all, max_u, max_l, depth)
    };

    let padded_rows = live_rows.next_power_of_two();
    let u_limbs = max_u_top;
    let mut num_carries = carry_depth - 1;

    // Pass 2: exact residual + carry extraction writing directly into disjoint column chunks
    // (zero secondary `ChunkWitness` allocations and zero single-thread merge copies;
    // fast `i128` path for `s_p <= 12` & `u_top <= 7` with exact `I640` fallback).
    const MAX_STACK_U: usize = MAX_CARRY_DEPTH / 2 + 1;
    debug_assert!(u_limbs <= MAX_STACK_U);

    let extract_into_chunk = |diags_c: &[Vec<i32>],
                              res_c: &[ResolvedCell],
                              d_limbs_c: &mut [&mut [M31]],
                              d_top_c: &mut [M31],
                              aux_c: &mut [M31],
                              raw_carries_c: &mut [&mut [i32]]|
     -> Result<bool, IrError> {
        let mut needs_w23 = force_wide23;
        let mut row_d = [0u32; MAX_STACK_U];

        for (row_idx, (row, res)) in diags_c.iter().zip(res_c).enumerate() {
            let cell = &res.cell;
            row_d[..u_limbs].fill(0);
            let mut row_d_top = 0u32;

            let fast_bounds = if row.len() <= 12 && cell.u_top <= 7 {
                res.l_int
                    .to_i128_checked()
                    .zip(res.u_int.to_i128_checked())
                    .zip(res.l_base.to_i128_checked())
            } else {
                None
            };

            let row_aux = if let Some(((l_int_i, u_int_i), l_base_i)) = fast_bounds {
                let mut exact_i = 0i128;
                for (s, &c) in row.iter().enumerate() {
                    if c != 0 {
                        exact_i += i128::from(c) << (7 * s);
                    }
                }
                if exact_i < l_int_i || exact_i > u_int_i {
                    return Err(invalid(
                        "served BF16 word disagrees with exact single-rounding of diagonals",
                    ));
                }
                let delta_i = exact_i - l_base_i;
                if delta_i < 0 {
                    return Err(invalid("negative rounding offset Delta"));
                }
                let mut rem_d = delta_i as u128;
                let w_raw = u128::from(cell.m_top) << (14 * cell.u_top);
                if cell.mode == CellBoundaryMode::ClosedClosed && rem_d == w_raw {
                    M31::ONE
                } else {
                    for limb in row_d[..u_limbs].iter_mut().take(cell.u_top) {
                        *limb = (rem_d as u32) & (RESIDUAL_RADIX - 1);
                        rem_d >>= 14;
                    }
                    if rem_d >= u128::from(cell.m_top) {
                        return Err(invalid("top residual limb exceeds M_top - 1"));
                    }
                    row_d_top = rem_d as u32;
                    let s_low: u32 = row_d_top + row_d[..u_limbs].iter().copied().sum::<u32>();
                    match cell.mode {
                        CellBoundaryMode::ClosedClosed | CellBoundaryMode::ClosedOpen => M31::ZERO,
                        CellBoundaryMode::OpenOpen => {
                            if s_low == 0 || s_low >= M31_PRIME {
                                return Err(invalid(
                                    "OpenOpen cell requires strictly positive Delta",
                                ));
                            }
                            M31::new(s_low)
                                .inv()
                                .ok_or_else(|| invalid("OpenOpen S_low lacks M31 inverse"))?
                        }
                    }
                }
            } else {
                // Exact 640-bit fallback for wide diagonals (`s_p > 12`) or large exponent grids.
                let mut exact_i = I640::ZERO;
                for (s, &c) in row.iter().enumerate() {
                    if c != 0 {
                        let term = I640::from_shifted_i64(i64::from(c), (7 * s) as u32)?;
                        exact_i = exact_i.add(term)?;
                    }
                }
                if exact_i.cmp_signed(&res.l_int).is_lt() || exact_i.cmp_signed(&res.u_int).is_gt()
                {
                    return Err(invalid(
                        "served BF16 word disagrees with exact single-rounding of diagonals",
                    ));
                }
                let delta = exact_i.sub(res.l_base)?;
                if delta.neg {
                    return Err(invalid("negative rounding offset Delta"));
                }
                let mut rem_d = delta.mag;
                let w_raw = U640::from_u64(u64::from(cell.m_top)).shl((14 * cell.u_top) as u32)?;
                if cell.mode == CellBoundaryMode::ClosedClosed && rem_d == w_raw {
                    M31::ONE
                } else {
                    for limb in row_d[..u_limbs].iter_mut().take(cell.u_top) {
                        *limb = rem_d.low_u32() & (RESIDUAL_RADIX - 1);
                        rem_d = rem_d.shr(14);
                    }
                    if rem_d.0[1..].iter().any(|&w| w != 0) || rem_d.0[0] >= u64::from(cell.m_top) {
                        return Err(invalid("top residual limb exceeds M_top - 1"));
                    }
                    row_d_top = rem_d.low_u32();
                    let s_low: u32 = row_d_top + row_d[..u_limbs].iter().copied().sum::<u32>();
                    match cell.mode {
                        CellBoundaryMode::ClosedClosed | CellBoundaryMode::ClosedOpen => M31::ZERO,
                        CellBoundaryMode::OpenOpen => {
                            if s_low == 0 || s_low >= M31_PRIME {
                                return Err(invalid(
                                    "OpenOpen cell requires strictly positive Delta",
                                ));
                            }
                            M31::new(s_low)
                                .inv()
                                .ok_or_else(|| invalid("OpenOpen S_low lacks M31 inverse"))?
                        }
                    }
                }
            };

            for (u, &val) in row_d[..u_limbs].iter().enumerate() {
                d_limbs_c[u][row_idx] = M31::new(val);
            }
            d_top_c[row_idx] = M31::new(row_d_top);
            aux_c[row_idx] = row_aux;

            // Extract exact carries q_s from C_s - l_s - digit_val_s + q_{s-1} == 128 * q_s.
            let step_carry = |s: usize, q_prev: i64| -> Result<i64, IrError> {
                let c_s = i64::from(row.get(s).copied().unwrap_or(0));
                let l_s = i64::from(cell.l_digit_at(s));
                let d_val = if s % 2 == 0 {
                    let u = s / 2;
                    if u < cell.u_top {
                        i64::from(row_d[u])
                    } else if u == cell.u_top {
                        if cell.mode == CellBoundaryMode::ClosedClosed && row_aux == M31::ONE {
                            i64::from(cell.m_top)
                        } else {
                            i64::from(row_d_top)
                        }
                    } else {
                        0
                    }
                } else {
                    0
                };
                let rhs = c_s - l_s - d_val + q_prev;
                if rhs.rem_euclid(CARRY_RADIX) != 0 {
                    return Err(invalid("carry-collapse residual not divisible by 128"));
                }
                Ok(rhs / CARRY_RADIX)
            };
            let mut q_prev = 0i64;
            for (s, carry_col) in raw_carries_c.iter_mut().enumerate() {
                let q_cur = step_carry(s, q_prev)?;
                if !(-i64::from(WIDE23_BIAS)..i64::from(WIDE23_BIAS)).contains(&q_cur) {
                    return Err(invalid("carry exceeds Wide23 [-2^22, 2^22 - 1] bound"));
                }
                if !(-i64::from(NARROW16_BIAS)..i64::from(NARROW16_BIAS)).contains(&q_cur) {
                    needs_w23 = true;
                }
                carry_col[row_idx] = q_cur as i32;
                q_prev = q_cur;
            }
            if step_carry(carry_depth - 1, q_prev)? != 0 {
                return Err(invalid("nonzero terminal carry q_{M-1}"));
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
            &resolved,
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
                .zip(resolved.chunks(chunk))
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
        let min_depth = 2usize.max(2 * u_limbs + 1).max(max_l_idx + 1);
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

    let regime = if needs_wide23 {
        CarryRegime::Wide23
    } else {
        CarryRegime::Narrow16
    };
    regime.check_span(k_width)?;

    let mut cells: Vec<Bf16RoundingCell> = resolved.into_iter().map(|r| r.cell).collect();
    cells.resize(padded_rows, Bf16RoundingCell::padded());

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
