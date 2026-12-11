//! Deterministic CPU reference, typed witness/commitment containers, and
//! analytical PCIe roofline model for the in-HBM RFC-0015 BF16 Carry-Collapse
//! GPU kernel (`oboro_carry_collapse_sm90`).
//!
//! Computes exact single-rounded IEEE-754 BF16 outputs `Y[r]` from signed
//! radix-128 diagonals `C[r, s]` and per-row exponents `e0[r]`, resolves the
//! exact reachable BF16 rounding cell on `2^{e0}`, and builds the canonical
//! column-major `M31` witness matrix
//! `[d_0..d_{U-1}, d_top, aux, q_lo_0..q_lo_{C-1}, (Wide23: q_hi_0..q_hi_{C-1})]`
//! alongside exact `range_16[65536]` and `range_14[16384]` lookup histograms.

use crate::gemv_tc::{reserved_vec, CudaError};
use crate::roofline::EvidenceClass;
use oboro_core::{check_integer_span, M31, M31_PRIME};

/// Maximum reduction width `K` covered by `Wide23` wrap-free `HALF_M31` bounds.
pub const CARRY_COLLAPSE_MAX_K: usize = 16_384;
/// Maximum diagonal width (`d_w = d_p = 38 => S_p = 75`).
pub const CARRY_COLLAPSE_MAX_DIAGONALS: usize = 75;
/// Maximum carry depth (`S_p + 4 = 79`).
pub const CARRY_COLLAPSE_MAX_DEPTH: usize = CARRY_COLLAPSE_MAX_DIAGONALS + 4;
/// `range_16` table length (`[0, 65_535]`).
pub const CARRY_COLLAPSE_RANGE16_LEN: usize = 1 << 16;
/// `range_14` table length (`[0, 16_383]`).
pub const CARRY_COLLAPSE_RANGE14_LEN: usize = 1 << 14;
/// Anti-wrap `BDT-GKR` partition cap (`2^27 < M31_PRIME`).
pub const CARRY_COLLAPSE_MAX_PARTITION: usize = 1 << 27;

const CARRY_RADIX: i64 = 128;
const RESIDUAL_MASK: u64 = 16_383;
const DIGIT_MAX: i64 = 127;
const MAX_M_TOP: u32 = 3 * (1 << 13);
const NARROW16_BIAS: i64 = 1 << 15;
const WIDE23_BIAS: i64 = 1 << 22;

/// Carry regime matching RFC-0015 (`Narrow16 = 0x01`, `Wide23 = 0x02`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum CarryCollapseRegime {
    /// Carries in `[-32_768, 32_767]` (`1` `M31` column per carry; public Stage A).
    Narrow16 = 0x01,
    /// Carries in `[-2^22, 2^22 - 1]` (`2` `M31` columns per carry; 100% complete
    /// for `K <= 16_384`, mandatory for Stage B `TV = 0` `FixedComplete`).
    Wide23 = 0x02,
}

impl CarryCollapseRegime {
    pub const fn as_byte(self) -> u8 {
        self as u8
    }

    pub const fn abs_max(self) -> i64 {
        match self {
            Self::Narrow16 => NARROW16_BIAS,
            Self::Wide23 => WIDE23_BIAS,
        }
    }

    /// Verifies that the static worst-case carry-collapse polynomial magnitude
    /// stays strictly within `HALF_M31` (`2^30 - 1`).
    pub fn check_span(self, k_width: usize) -> Result<(), CudaError> {
        if !(1..=CARRY_COLLAPSE_MAX_K).contains(&k_width) {
            return Err(CudaError::InvalidKernelShape {
                reason: "carry-collapse k_width outside 1..=16384",
            });
        }
        let b = 2i128 * (k_width as i128) * i128::from(DIGIT_MAX) * i128::from(DIGIT_MAX);
        let max_abs = b
            + i128::from(DIGIT_MAX)
            + i128::from(MAX_M_TOP)
            + i128::from(CARRY_RADIX + 1) * i128::from(self.abs_max());
        check_integer_span(max_abs).map_err(|_| CudaError::InvalidKernelShape {
            reason: "carry-collapse integer span exceeds HALF_M31",
        })
    }
}

/// Complete column-major `M31` witness batch produced by `carry_collapse_witness`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarryCollapseWitnessBatch {
    pub live_rows: usize,
    pub padded_rows: usize,
    pub k_width: usize,
    pub s_p: usize,
    pub u_limbs: usize,
    pub carry_depth: usize,
    pub regime: CarryCollapseRegime,
    pub served_words: Vec<u16>,
    /// Canonical column-major `M31` witness columns `[col * padded_rows + row]`:
    /// `[d_0..d_{U-1}, d_top, aux, q_lo_0..q_lo_{C-1}, (Wide23: q_hi_0..q_hi_{C-1})]`.
    pub witness_cols: Vec<M31>,
    pub mu_16: Vec<M31>,
    pub mu_14: Vec<M31>,
}

impl CarryCollapseWitnessBatch {
    pub fn num_carries(&self) -> usize {
        self.carry_depth.saturating_sub(1)
    }

    pub fn num_cols(&self) -> usize {
        let carry_cols = match self.regime {
            CarryCollapseRegime::Narrow16 => self.num_carries(),
            CarryCollapseRegime::Wide23 => 2 * self.num_carries(),
        };
        self.u_limbs + 2 + carry_cols
    }

    pub fn column(&self, col_idx: usize) -> &[M31] {
        let start = col_idx * self.padded_rows;
        &self.witness_cols[start..start + self.padded_rows]
    }
}

/// Output of the fused zero-PCIe-round-trip `carry_collapse_witness_leaves`
/// pipeline (`W_wit` and its Circle codeword remain strictly in device HBM).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarryCollapseCommittedBatch {
    pub live_rows: usize,
    pub padded_rows: usize,
    pub k_width: usize,
    pub s_p: usize,
    pub u_limbs: usize,
    pub carry_depth: usize,
    pub num_cols: usize,
    pub regime: CarryCollapseRegime,
    pub served_words: Vec<u16>,
    pub mu_16: Vec<M31>,
    pub mu_14: Vec<M31>,
    pub leaves: Vec<[u8; 64]>,
}

/// Complete RFC-0015 Stage B committed-`Y` column-major `M31` witness batch
/// produced by `stage_b_carry_collapse_witness`: appends `y_words` (`0` on
/// padded rows) at column index [`Self::y_col_index`] and folds `y_words` into
/// `range_16` (`mu_16`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageBWitnessBatch {
    pub live_rows: usize,
    pub padded_rows: usize,
    pub k_width: usize,
    pub s_p: usize,
    pub u_limbs: usize,
    pub carry_depth: usize,
    pub y_col_index: usize,
    pub regime: CarryCollapseRegime,
    pub served_words: Vec<u16>,
    /// Canonical column-major `M31` witness columns `[inner_cols..., y_words]`.
    pub witness_cols: Vec<M31>,
    /// Combined Stage B `range_16` histogram covering `q_lo`, `d_top`, `g_top`, `y_words`,
    /// and power-of-two column padding.
    pub mu_16: Vec<M31>,
    pub mu_14: Vec<M31>,
}

impl StageBWitnessBatch {
    pub fn num_cols(&self) -> usize {
        self.y_col_index + 1
    }

    pub fn column(&self, col_idx: usize) -> &[M31] {
        let start = col_idx * self.padded_rows;
        &self.witness_cols[start..start + self.padded_rows]
    }

    pub fn y_words_col(&self) -> &[M31] {
        self.column(self.y_col_index)
    }
}

/// Output of the fused Stage B hidden-layer `stage_b_carry_collapse_witness_leaves`
/// pipeline: neither `W_wit` (including `y_words`), its Circle codeword, nor
/// `Y[p,o]` ever crosses PCIe.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageBCommittedBatch {
    pub live_rows: usize,
    pub padded_rows: usize,
    pub k_width: usize,
    pub s_p: usize,
    pub u_limbs: usize,
    pub carry_depth: usize,
    pub y_col_index: usize,
    pub num_cols: usize,
    pub regime: CarryCollapseRegime,
    pub mu_16: Vec<M31>,
    pub mu_14: Vec<M31>,
    pub leaves: Vec<[u8; 64]>,
}

/// Analytical PCIe transfer model comparing host-round-trip Carry-Collapse
/// (`C[p,o,s]` D2H + `W_wit` H2D) against in-HBM fused `oboro_carry_collapse_sm90`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarryCollapsePcieRoofline {
    pub evidence: EvidenceClass,
    pub diagonals_d2h_bytes_unfused: u64,
    pub witness_h2d_bytes_unfused: u64,
    pub total_unfused_pcie_bytes: u64,
    pub fused_hbm_pcie_bytes: u64,
}

impl CarryCollapsePcieRoofline {
    /// Derived PCIe byte comparison for `total_outputs` BF16 projection outputs,
    /// `avg_s_p` radix-128 diagonals per output, `avg_witness_cols` `M31` witness
    /// columns per output, and `root_and_hist_bytes` of metadata/histograms/leaves.
    pub const fn estimate(
        total_outputs: u64,
        avg_s_p: u64,
        avg_witness_cols: u64,
        root_and_hist_bytes: u64,
    ) -> Self {
        let diagonals_d2h = total_outputs.saturating_mul(avg_s_p).saturating_mul(4);
        let witness_h2d = total_outputs
            .saturating_mul(avg_witness_cols)
            .saturating_mul(4);
        let served_y_bytes = total_outputs.saturating_mul(2);
        Self {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            diagonals_d2h_bytes_unfused: diagonals_d2h,
            witness_h2d_bytes_unfused: witness_h2d,
            total_unfused_pcie_bytes: diagonals_d2h.saturating_add(witness_h2d),
            fused_hbm_pcie_bytes: served_y_bytes.saturating_add(root_and_hist_bytes),
        }
    }

    /// Derived PCIe byte comparison for Stage B hidden layers where `y_words` is
    /// committed directly inside `W_wit` in HBM and neither `W_wit` nor `Y[p,o]`
    /// crosses PCIe (only `root_and_hist_bytes` of metadata/histograms/leaves).
    pub const fn estimate_stage_b(
        total_outputs: u64,
        avg_s_p: u64,
        avg_witness_cols: u64,
        root_and_hist_bytes: u64,
    ) -> Self {
        let diagonals_d2h = total_outputs.saturating_mul(avg_s_p).saturating_mul(4);
        let witness_h2d = total_outputs
            .saturating_mul(avg_witness_cols)
            .saturating_mul(4);
        Self {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            diagonals_d2h_bytes_unfused: diagonals_d2h,
            witness_h2d_bytes_unfused: witness_h2d,
            total_unfused_pcie_bytes: diagonals_d2h.saturating_add(witness_h2d),
            fused_hbm_pcie_bytes: root_and_hist_bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct U640([u64; 10]);

impl U640 {
    const ZERO: Self = Self([0; 10]);

    fn from_u64(v: u64) -> Self {
        let mut w = [0u64; 10];
        w[0] = v;
        Self(w)
    }

    fn is_zero(&self) -> bool {
        self.0 == [0; 10]
    }

    fn cmp_mag(&self, other: &Self) -> core::cmp::Ordering {
        self.0.iter().rev().cmp(other.0.iter().rev())
    }

    fn bit_len(&self) -> u32 {
        for (i, &w) in self.0.iter().enumerate().rev() {
            if w != 0 {
                return (i as u32) * 64 + (64 - w.leading_zeros());
            }
        }
        0
    }

    fn add_assign(&mut self, rhs: &Self) -> Result<(), CudaError> {
        let mut carry = 0u128;
        for (a, &b) in self.0.iter_mut().zip(&rhs.0) {
            let sum = u128::from(*a) + u128::from(b) + carry;
            *a = sum as u64;
            carry = sum >> 64;
        }
        if carry != 0 {
            return Err(CudaError::KernelLaunchFailed {
                reason: "640-bit unsigned addition overflow",
            });
        }
        Ok(())
    }

    fn sub_assign(&mut self, rhs: &Self) -> Result<(), CudaError> {
        let mut borrow = 0u128;
        for (a, &b) in self.0.iter_mut().zip(&rhs.0) {
            let av = u128::from(*a);
            let bv = u128::from(b) + borrow;
            if av >= bv {
                *a = (av - bv) as u64;
                borrow = 0;
            } else {
                *a = ((1u128 << 64) + av - bv) as u64;
                borrow = 1;
            }
        }
        if borrow != 0 {
            return Err(CudaError::KernelLaunchFailed {
                reason: "640-bit unsigned subtraction underflow",
            });
        }
        Ok(())
    }

    fn from_shifted_u64(val: u64, shift: u32) -> Result<Self, CudaError> {
        if val == 0 {
            return Ok(Self::ZERO);
        }
        let widx = (shift / 64) as usize;
        let boff = shift % 64;
        if widx >= 10 {
            return Err(CudaError::KernelLaunchFailed {
                reason: "640-bit shift overflow",
            });
        }
        let mut out = [0u64; 10];
        let lo = val << boff;
        let hi = if boff == 0 { 0 } else { val >> (64 - boff) };
        if hi != 0 && widx + 1 >= 10 {
            return Err(CudaError::KernelLaunchFailed {
                reason: "640-bit shift overflow",
            });
        }
        out[widx] = lo;
        if hi != 0 {
            out[widx + 1] = hi;
        }
        Ok(Self(out))
    }

    fn shr14_assign(&mut self) {
        for i in 0..9 {
            self.0[i] = (self.0[i] >> 14) | (self.0[i + 1] << 50);
        }
        self.0[9] >>= 14;
    }

    fn mul_u64(&self, factor: u64) -> Result<Self, CudaError> {
        let mut out = [0u64; 10];
        let mut carry = 0u128;
        for (dst, &w) in out.iter_mut().zip(&self.0) {
            let prod = u128::from(w) * u128::from(factor) + carry;
            *dst = prod as u64;
            carry = prod >> 64;
        }
        if carry != 0 {
            return Err(CudaError::KernelLaunchFailed {
                reason: "640-bit multiply overflow",
            });
        }
        Ok(Self(out))
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct I640 {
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

    fn from_shifted_i64(v: i64, shift: u32) -> Result<Self, CudaError> {
        if v == 0 {
            return Ok(Self::ZERO);
        }
        Ok(Self {
            neg: v < 0,
            mag: U640::from_shifted_u64(v.unsigned_abs(), shift)?,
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

    fn add(self, rhs: Self) -> Result<Self, CudaError> {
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

    fn sub(self, rhs: Self) -> Result<Self, CudaError> {
        self.add(rhs.neg())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    ClosedClosed,
    OpenOpen,
    ClosedOpen,
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    l_start: usize,
    l_digits: [i8; 3],
    u_top: usize,
    m_top: u32,
    mode: Mode,
}

impl Cell {
    fn l_digit_at(&self, s: usize) -> i64 {
        if s >= self.l_start && s < self.l_start + 3 {
            i64::from(self.l_digits[s - self.l_start])
        } else {
            0
        }
    }

    fn l_max_index(&self) -> usize {
        for off in (0..3).rev() {
            if self.l_digits[off] != 0 {
                return self.l_start + off;
            }
        }
        0
    }
}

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

fn div_pow2_ceil(x: i64, sh: u32) -> i64 {
    -div_pow2_floor(-x, sh)
}

fn round_bf16_exact(exact_i: I640, e0: i32) -> Result<u16, CudaError> {
    if exact_i.mag.is_zero() {
        return Ok(0);
    }
    let sign = if exact_i.neg { 0x8000u16 } else { 0u16 };
    let leading = (exact_i.mag.bit_len() - 1) as i32;
    let mut unit = (e0 + leading - 7).max(-133);
    let shift = unit - e0;

    let mut kept = if shift <= 0 {
        (exact_i.mag.0[0] << (-shift) as u32) as u16
    } else if shift > leading + 1 {
        0u16
    } else {
        let s = shift as u32;
        let guard = s - 1;
        let sw = (s / 64) as usize;
        let sb = s % 64;
        let gw = (guard / 64) as usize;
        let gb = guard % 64;
        let shifted = if sw >= 10 {
            0u64
        } else if sb == 0 {
            exact_i.mag.0[sw]
        } else {
            let hi = if sw + 1 < 10 {
                exact_i.mag.0[sw + 1] << (64 - sb)
            } else {
                0
            };
            (exact_i.mag.0[sw] >> sb) | hi
        };
        let mut h = (shifted & 0xFF) as u16;
        let w_guard = exact_i.mag.0[gw];
        let half = ((w_guard >> gb) & 1) != 0;
        let low_mask = if gb == 0 { 0 } else { (1u64 << gb) - 1 };
        let any_below = exact_i.mag.0[..gw].iter().any(|&w| w != 0);
        let sticky = any_below || ((w_guard & low_mask) != 0);
        if half && ((h & 1) != 0 || sticky) {
            h += 1;
        }
        h
    };

    if kept < 128 {
        return Ok(sign | kept);
    }
    if kept == 256 {
        kept = 128;
        unit += 1;
    }
    let biased = unit + 134;
    if biased >= 255 {
        return Err(CudaError::KernelLaunchFailed {
            reason: "exact BF16 single-rounding overflowed to infinity",
        });
    }
    Ok(sign | ((biased as u16) << 7) | (kept - 128))
}

fn resolve_and_check_cell(
    word: u16,
    e0: i32,
    i_max: U640,
    k_cap: u32,
    exact_i: I640,
) -> Result<(Cell, I640), CudaError> {
    if !(-266..=254).contains(&e0) {
        return Err(CudaError::InvalidKernelShape {
            reason: "carry-collapse e0 outside -266..=254",
        });
    }
    let mag_bits = word & 0x7FFF;
    let neg = (word & 0x8000) != 0;
    let exp = (mag_bits >> 7) & 0xFF;
    let frac = mag_bits & 0x7F;
    if exp == 0xFF {
        return Err(CudaError::KernelLaunchFailed {
            reason: "non-finite BF16 output word rejected",
        });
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
            return Err(CudaError::KernelLaunchFailed {
                reason: "served BF16 word unreachable by contraction bound",
            });
        }
        if mag_bits == 0 {
            let cap = U640::from_shifted_u64(1, k_cap)?;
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
                let clamped_u = I640 {
                    neg: false,
                    mag: u_clamped,
                };
                if exact_i.cmp_signed(&I640::ZERO).is_lt() || exact_i.cmp_signed(&clamped_u).is_gt()
                {
                    return Err(CudaError::KernelLaunchFailed {
                        reason: "exact diagonal sum outside clamped +0 rounding cell",
                    });
                }
                return Ok((
                    Cell {
                        l_start: 0,
                        l_digits: [0; 3],
                        u_top: u_cap,
                        m_top: m_cap,
                        mode: Mode::ClosedOpen,
                    },
                    I640::ZERO,
                ));
            }
            if neg && l_int.cmp_signed(&cap_neg).is_lt() {
                if exact_i.cmp_signed(&cap_neg).is_lt()
                    || exact_i.cmp_signed(&I640::from_i64(-1)).is_gt()
                {
                    return Err(CudaError::KernelLaunchFailed {
                        reason: "exact diagonal sum outside clamped -0 rounding cell",
                    });
                }
                return Ok((
                    Cell {
                        l_start: (k_cap / 7) as usize,
                        l_digits: [-(1i8 << (k_cap % 7)), 0, 0],
                        u_top: u_cap,
                        m_top: m_cap,
                        mode: Mode::ClosedOpen,
                    },
                    cap_neg,
                ));
            }
        }
        if exact_i.cmp_signed(&l_int).is_lt() || exact_i.cmp_signed(&u_int).is_gt() {
            return Err(CudaError::KernelLaunchFailed {
                reason: "served BF16 word disagrees with exact diagonal single-rounding",
            });
        }
        let l_start = (sh / 7) as usize;
        let shifted_mag = (l_num.unsigned_abs() as u32) << (sh % 7);
        let sgn = if l_num < 0 { -1i8 } else { 1i8 };
        let l_digits = [
            sgn * (shifted_mag & 127) as i8,
            sgn * ((shifted_mag >> 7) & 127) as i8,
            sgn * ((shifted_mag >> 14) & 127) as i8,
        ];
        let (u_top, m_top) = match u_num - l_num {
            2 => (((sh + 1) / 14) as usize, 1u32 << ((sh + 1) % 14)),
            4 => (((sh + 2) / 14) as usize, 1u32 << ((sh + 2) % 14)),
            3 => ((sh / 14) as usize, 3u32 << (sh % 14)),
            _ => {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "unexpected BF16 cell width",
                })
            }
        };
        let mode = match (closed_l, closed_u) {
            (true, true) => Mode::ClosedClosed,
            (false, false) => Mode::OpenOpen,
            (true, false) => Mode::ClosedOpen,
            (false, true) => {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "unsupported BF16 cell boundary mode",
                })
            }
        };
        Ok((
            Cell {
                l_start,
                l_digits,
                u_top,
                m_top,
                mode,
            },
            l_scaled,
        ))
    } else {
        let sh = (e0 - grid_exp) as u32;
        let l_int_s = if closed_l {
            div_pow2_ceil(l_num, sh)
        } else {
            div_pow2_floor(l_num, sh) + 1
        };
        let u_int_s = if closed_u {
            div_pow2_floor(u_num, sh)
        } else {
            div_pow2_ceil(u_num, sh) - 1
        };
        if l_int_s > u_int_s {
            return Err(CudaError::KernelLaunchFailed {
                reason: "served BF16 word infeasible on coarse e0 grid",
            });
        }
        let l_int = I640::from_i64(l_int_s);
        let u_int = I640::from_i64(u_int_s);
        if u_int.cmp_signed(&neg_max).is_lt() || l_int.cmp_signed(&pos_max).is_gt() {
            return Err(CudaError::KernelLaunchFailed {
                reason: "served BF16 word unreachable by contraction bound",
            });
        }
        if exact_i.cmp_signed(&l_int).is_lt() || exact_i.cmp_signed(&u_int).is_gt() {
            return Err(CudaError::KernelLaunchFailed {
                reason: "served BF16 word disagrees with exact diagonal single-rounding",
            });
        }
        let m_top = (u_int_s - l_int_s + 1) as u32;
        let mag = l_int_s.unsigned_abs() as u32;
        let sgn = if l_int_s < 0 { -1i8 } else { 1i8 };
        Ok((
            Cell {
                l_start: 0,
                l_digits: [sgn * (mag & 127) as i8, sgn * ((mag >> 7) & 127) as i8, 0],
                u_top: 0,
                m_top,
                mode: Mode::ClosedOpen,
            },
            l_int,
        ))
    }
}

/// Deterministic CPU reference matching `oboro_carry_collapse_sm90` and
/// `oboro_ir::native_fp::carry_collapse::build_carry_collapse_witness` bit-for-bit.
pub fn cpu_carry_collapse_witness(
    diagonals: &[i32],
    e0_per_row: &[i32],
    served_words_in: Option<&[u16]>,
    k_width: usize,
    s_p: usize,
    force_wide23: bool,
) -> Result<CarryCollapseWitnessBatch, CudaError> {
    let live_rows = e0_per_row.len();
    if live_rows == 0
        || !(1..=CARRY_COLLAPSE_MAX_K).contains(&k_width)
        || !(1..=CARRY_COLLAPSE_MAX_DIAGONALS).contains(&s_p)
        || diagonals.len()
            != live_rows
                .checked_mul(s_p)
                .ok_or(CudaError::InvalidKernelShape {
                    reason: "carry-collapse diagonals length overflow",
                })?
        || served_words_in.is_some_and(|w| w.len() != live_rows)
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "carry-collapse input shape mismatch",
        });
    }
    CarryCollapseRegime::Wide23.check_span(k_width)?;

    let mut pow = U640::from_shifted_u64(1, (7 * s_p) as u32)?;
    pow.sub_assign(&U640::from_u64(1))?;
    let i_max = pow.mul_u64(2u64 * (k_width as u64) * (DIGIT_MAX as u64))?;
    let k_cap = i_max.bit_len();
    let diag_bound = 2i64 * (k_width as i64) * DIGIT_MAX * DIGIT_MAX;

    // Pass 1: exact I, served BF16 word, cell resolution, and geometry probe.
    let mut served_words = reserved_vec(live_rows)?;
    let mut exact_rows: Vec<(I640, Cell, I640)> = reserved_vec(live_rows)?;
    let mut max_u_top = 0usize;
    let mut max_l_idx = 0usize;
    let mut fixed_depth = 2usize;

    for (r, &e0) in e0_per_row.iter().enumerate() {
        let row = &diagonals[r * s_p..(r + 1) * s_p];
        let mut pos = U640::ZERO;
        let mut neg = U640::ZERO;
        for (s, &c) in row.iter().enumerate() {
            let c64 = i64::from(c);
            if !(-diag_bound..=diag_bound).contains(&c64) {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "diagonal coefficient exceeds 2 * K * 127^2",
                });
            }
            if c64 > 0 {
                pos.add_assign(&U640::from_shifted_u64(c64 as u64, (7 * s) as u32)?)?;
            } else if c64 < 0 {
                neg.add_assign(&U640::from_shifted_u64((-c64) as u64, (7 * s) as u32)?)?;
            }
        }
        let exact_i = match pos.cmp_mag(&neg) {
            core::cmp::Ordering::Equal => I640::ZERO,
            core::cmp::Ordering::Greater => {
                pos.sub_assign(&neg)?;
                I640 {
                    neg: false,
                    mag: pos,
                }
            }
            core::cmp::Ordering::Less => {
                neg.sub_assign(&pos)?;
                I640 {
                    neg: true,
                    mag: neg,
                }
            }
        };
        let word = match served_words_in {
            Some(words) => words[r],
            None => round_bf16_exact(exact_i, e0)?,
        };
        let (cell, l_base) = resolve_and_check_cell(word, e0, i_max, k_cap, exact_i)?;
        max_u_top = max_u_top.max(cell.u_top);
        max_l_idx = max_l_idx.max(cell.l_max_index());
        let row_min_depth = (s_p + 4)
            .max(2 * cell.u_top + 1)
            .max(cell.l_max_index() + 1)
            .min(CARRY_COLLAPSE_MAX_DEPTH);
        fixed_depth = fixed_depth.max(row_min_depth);
        served_words.push(word);
        exact_rows.push((exact_i, cell, l_base));
    }

    // Pass 1b: probe tight carry depth and Wide23 escalation.
    let u_limbs = max_u_top;
    let mut needs_wide23 = force_wide23;
    let mut max_tight_depth = 0usize;
    for (r, &(exact_i, cell, l_base)) in exact_rows.iter().enumerate() {
        let row = &diagonals[r * s_p..(r + 1) * s_p];
        let delta = exact_i.sub(l_base)?;
        if delta.neg {
            return Err(CudaError::KernelLaunchFailed {
                reason: "negative rounding offset Delta",
            });
        }
        let mut rem_d = delta.mag;
        let w_raw = U640::from_shifted_u64(u64::from(cell.m_top), (14 * cell.u_top) as u32)?;
        let is_cc_mid = cell.mode == Mode::ClosedClosed && rem_d == w_raw;
        let mut q_prev = 0i64;
        for s in 0..fixed_depth {
            let c_s = row.get(s).map_or(0i64, |&v| i64::from(v));
            let l_s = cell.l_digit_at(s);
            let d_val = if s % 2 == 0 {
                let u = s / 2;
                if u < cell.u_top {
                    if is_cc_mid {
                        0
                    } else {
                        let du = (rem_d.0[0] & RESIDUAL_MASK) as i64;
                        rem_d.shr14_assign();
                        du
                    }
                } else if u == cell.u_top {
                    if is_cc_mid {
                        i64::from(cell.m_top)
                    } else {
                        if rem_d.0[1..].iter().any(|&w| w != 0)
                            || rem_d.0[0] >= u64::from(cell.m_top)
                        {
                            return Err(CudaError::KernelLaunchFailed {
                                reason: "top residual limb exceeds M_top - 1",
                            });
                        }
                        rem_d.0[0] as i64
                    }
                } else {
                    0
                }
            } else {
                0
            };
            let rhs = c_s - l_s - d_val + q_prev;
            if rhs.rem_euclid(CARRY_RADIX) != 0 {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "carry-collapse residual not divisible by 128",
                });
            }
            let q_cur = rhs / CARRY_RADIX;
            if s + 1 < fixed_depth {
                if !(-WIDE23_BIAS..WIDE23_BIAS).contains(&q_cur) {
                    return Err(CudaError::KernelLaunchFailed {
                        reason: "carry exceeds Wide23 [-2^22, 2^22 - 1] bound",
                    });
                }
                if !(-NARROW16_BIAS..NARROW16_BIAS).contains(&q_cur) {
                    needs_wide23 = true;
                }
                if q_cur != 0 {
                    max_tight_depth = max_tight_depth.max(s + 2);
                }
                q_prev = q_cur;
            } else if q_cur != 0 {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "nonzero terminal carry q_{M-1}",
                });
            }
        }
    }

    let carry_depth = if force_wide23 {
        fixed_depth
    } else {
        let min_depth = 2usize.max(2 * u_limbs + 1).max(max_l_idx + 1);
        fixed_depth.min(min_depth.max(max_tight_depth))
    };
    let regime = if needs_wide23 {
        CarryCollapseRegime::Wide23
    } else {
        CarryCollapseRegime::Narrow16
    };
    regime.check_span(k_width)?;

    let padded_rows =
        live_rows
            .checked_next_power_of_two()
            .ok_or(CudaError::InvalidKernelShape {
                reason: "carry-collapse padded_rows overflow",
            })?;
    let num_carries = carry_depth - 1;
    let cols_16 = num_carries + 2;
    let padded_cols_16 = cols_16.next_power_of_two();
    let cols_14 = match regime {
        CarryCollapseRegime::Narrow16 => u_limbs,
        CarryCollapseRegime::Wide23 => u_limbs + 2 * num_carries,
    };
    let padded_cols_14 = if cols_14 > 0 {
        cols_14.next_power_of_two()
    } else {
        0
    };
    if padded_cols_16
        .checked_mul(padded_rows)
        .map_or(true, |n| n > CARRY_COLLAPSE_MAX_PARTITION)
        || padded_cols_14
            .checked_mul(padded_rows)
            .map_or(true, |n| n > CARRY_COLLAPSE_MAX_PARTITION)
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "carry-collapse lookup query partition exceeds 2^27 cap",
        });
    }

    let carry_cols = match regime {
        CarryCollapseRegime::Narrow16 => num_carries,
        CarryCollapseRegime::Wide23 => 2 * num_carries,
    };
    let num_cols = u_limbs + 2 + carry_cols;
    let total_cells = num_cols
        .checked_mul(padded_rows)
        .ok_or(CudaError::AllocationFailed)?;
    let mut witness_cols = reserved_vec(total_cells)?;
    witness_cols.resize(total_cells, M31::ZERO);
    let mut mu_16 = vec![0u32; CARRY_COLLAPSE_RANGE16_LEN];
    let mut mu_14 = vec![0u32; CARRY_COLLAPSE_RANGE14_LEN];

    // Analytical padded-row and padded-column histogram totals (exact match with GPU).
    let pad_rows = (padded_rows - live_rows) as u32;
    mu_16[0] += ((padded_cols_16 - cols_16) * padded_rows) as u32 + 2 * pad_rows;
    match regime {
        CarryCollapseRegime::Narrow16 => {
            mu_16[NARROW16_BIAS as usize] += (num_carries as u32) * pad_rows;
        }
        CarryCollapseRegime::Wide23 => {
            mu_16[0] += (num_carries as u32) * pad_rows;
        }
    }
    if cols_14 > 0 {
        mu_14[0] += ((padded_cols_14 - cols_14) * padded_rows) as u32 + (u_limbs as u32) * pad_rows;
        if regime == CarryCollapseRegime::Wide23 {
            mu_14[64] += (num_carries as u32) * pad_rows;
            mu_14[63] += (num_carries as u32) * pad_rows;
        }
    }

    // Padded rows in witness_cols.
    for r in live_rows..padded_rows {
        match regime {
            CarryCollapseRegime::Narrow16 => {
                for s in 0..num_carries {
                    witness_cols[(u_limbs + 2 + s) * padded_rows + r] =
                        M31::new(NARROW16_BIAS as u32);
                }
            }
            CarryCollapseRegime::Wide23 => {
                for s in 0..num_carries {
                    witness_cols[(u_limbs + 2 + num_carries + s) * padded_rows + r] = M31::new(64);
                }
            }
        }
    }

    // Pass 2: emit live witness rows and exact histograms.
    for (r, &(exact_i, cell, l_base)) in exact_rows.iter().enumerate() {
        let row = &diagonals[r * s_p..(r + 1) * s_p];
        let delta = exact_i.sub(l_base)?;
        let mut rem_d = delta.mag;
        let w_raw = U640::from_shifted_u64(u64::from(cell.m_top), (14 * cell.u_top) as u32)?;
        let is_cc_mid = cell.mode == Mode::ClosedClosed && rem_d == w_raw;
        let mut s_low = 0u32;
        let mut q_prev = 0i64;
        for s in 0..carry_depth {
            let c_s = row.get(s).map_or(0i64, |&v| i64::from(v));
            let l_s = cell.l_digit_at(s);
            let d_val = if s % 2 == 0 {
                let u = s / 2;
                if u < cell.u_top {
                    let du = if is_cc_mid {
                        0u32
                    } else {
                        let v = (rem_d.0[0] & RESIDUAL_MASK) as u32;
                        rem_d.shr14_assign();
                        s_low += v;
                        v
                    };
                    witness_cols[u * padded_rows + r] = M31::new(du);
                    mu_14[du as usize] += 1;
                    i64::from(du)
                } else if u == cell.u_top {
                    if u < u_limbs {
                        witness_cols[u * padded_rows + r] = M31::ZERO;
                        mu_14[0] += 1;
                    }
                    let (row_d_top, row_aux, d_emit) = if is_cc_mid {
                        (0u32, M31::ONE, i64::from(cell.m_top))
                    } else {
                        let dt = rem_d.0[0] as u32;
                        s_low += dt;
                        let aux_val = match cell.mode {
                            Mode::ClosedClosed | Mode::ClosedOpen => M31::ZERO,
                            Mode::OpenOpen => {
                                if s_low == 0 || s_low >= M31_PRIME {
                                    return Err(CudaError::KernelLaunchFailed {
                                        reason: "OpenOpen cell requires strictly positive Delta",
                                    });
                                }
                                M31::new(s_low).inv().ok_or(CudaError::KernelLaunchFailed {
                                    reason: "OpenOpen S_low lacks M31 inverse",
                                })?
                            }
                        };
                        (dt, aux_val, i64::from(dt))
                    };
                    witness_cols[u_limbs * padded_rows + r] = M31::new(row_d_top);
                    witness_cols[(u_limbs + 1) * padded_rows + r] = row_aux;
                    mu_16[row_d_top as usize] += 1;
                    mu_16[(cell.m_top - 1 - row_d_top) as usize] += 1;
                    d_emit
                } else {
                    if u < u_limbs {
                        witness_cols[u * padded_rows + r] = M31::ZERO;
                        mu_14[0] += 1;
                    }
                    0
                }
            } else {
                0
            };
            let rhs = c_s - l_s - d_val + q_prev;
            let q_cur = rhs / CARRY_RADIX;
            if s + 1 < carry_depth {
                match regime {
                    CarryCollapseRegime::Narrow16 => {
                        let q_lo = (q_cur + NARROW16_BIAS) as u32;
                        witness_cols[(u_limbs + 2 + s) * padded_rows + r] = M31::new(q_lo);
                        mu_16[q_lo as usize] += 1;
                    }
                    CarryCollapseRegime::Wide23 => {
                        let shifted = (q_cur + WIDE23_BIAS) as u32;
                        let q_lo = shifted & 0xFFFF;
                        let q_hi = shifted >> 16;
                        witness_cols[(u_limbs + 2 + s) * padded_rows + r] = M31::new(q_lo);
                        witness_cols[(u_limbs + 2 + num_carries + s) * padded_rows + r] =
                            M31::new(q_hi);
                        mu_16[q_lo as usize] += 1;
                        mu_14[q_hi as usize] += 1;
                        mu_14[(127 - q_hi) as usize] += 1;
                    }
                }
                q_prev = q_cur;
            } else if q_cur != 0 {
                return Err(CudaError::KernelLaunchFailed {
                    reason: "nonzero terminal carry q_{M-1}",
                });
            }
        }
    }

    Ok(CarryCollapseWitnessBatch {
        live_rows,
        padded_rows,
        k_width,
        s_p,
        u_limbs,
        carry_depth,
        regime,
        served_words,
        witness_cols,
        mu_16: mu_16.into_iter().map(M31::new).collect(),
        mu_14: mu_14.into_iter().map(M31::new).collect(),
    })
}

/// Deterministic CPU reference for RFC-0015 Stage B committed-`Y` Carry-Collapse
/// (`[inner_cols..., y_words]` with `y_words == 0` on padded rows and `y_words`
/// included in `range_16` `mu_16`), matching `oboro_carry_collapse_sm90` with
/// `REGIME_FLAG_COMMIT_Y_COL` and `oboro_ir::native_fp::carry_collapse::StageBWitness`.
pub fn cpu_stage_b_carry_collapse_witness(
    diagonals: &[i32],
    e0_per_row: &[i32],
    served_words_in: Option<&[u16]>,
    k_width: usize,
    s_p: usize,
    force_wide23: bool,
) -> Result<StageBWitnessBatch, CudaError> {
    let inner = cpu_carry_collapse_witness(
        diagonals,
        e0_per_row,
        served_words_in,
        k_width,
        s_p,
        force_wide23,
    )?;
    let num_carries = inner.num_carries();
    let inner_cols_16 = num_carries + 2;
    let sb_cols_16 = num_carries + 3;
    let inner_pow2 = inner_cols_16.next_power_of_two();
    let sb_pow2 = sb_cols_16.next_power_of_two();
    if sb_pow2
        .checked_mul(inner.padded_rows)
        .map_or(true, |n| n > CARRY_COLLAPSE_MAX_PARTITION)
    {
        return Err(CudaError::InvalidKernelShape {
            reason: "Stage B range_16 lookup query partition exceeds 2^27 cap",
        });
    }

    let y_col_index = inner.num_cols();
    let mut witness_cols = reserved_vec((y_col_index + 1) * inner.padded_rows)?;
    witness_cols.extend_from_slice(&inner.witness_cols);
    for &w in &inner.served_words {
        witness_cols.push(M31::new(u32::from(w)));
    }
    witness_cols.resize((y_col_index + 1) * inner.padded_rows, M31::ZERO);

    let mut mu_16 = inner.mu_16;
    let old_pad = ((inner_pow2 - inner_cols_16) * inner.padded_rows) as u32;
    let new_pad = ((sb_pow2 - sb_cols_16) * inner.padded_rows) as u32;
    let pad_rows = (inner.padded_rows - inner.live_rows) as u32;
    let adj_zero = mu_16[0]
        .value()
        .checked_sub(old_pad)
        .and_then(|v| v.checked_add(new_pad))
        .and_then(|v| v.checked_add(pad_rows))
        .ok_or(CudaError::InvalidKernelShape {
            reason: "Stage B mu_16 padding adjustment overflow",
        })?;
    mu_16[0] = M31::new(adj_zero);
    for &w in &inner.served_words {
        mu_16[usize::from(w)] = M31::new(mu_16[usize::from(w)].value() + 1);
    }

    Ok(StageBWitnessBatch {
        live_rows: inner.live_rows,
        padded_rows: inner.padded_rows,
        k_width: inner.k_width,
        s_p: inner.s_p,
        u_limbs: inner.u_limbs,
        carry_depth: inner.carry_depth,
        y_col_index,
        regime: inner.regime,
        served_words: inner.served_words,
        witness_cols,
        mu_16,
        mu_14: inner.mu_14,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcie_roofline_carries_derived_evidence_and_large_reduction() {
        // 5 replies of Llama 3.1 8B (7,695,578,880 outputs, ~9.35 avg diagonals, ~13.8 avg witness cols).
        let r = CarryCollapsePcieRoofline::estimate(7_695_578_880, 9, 14, 1_000_000_000);
        assert_eq!(
            r.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );
        assert!(r.total_unfused_pcie_bytes > 40 * r.fused_hbm_pcie_bytes);

        let sb = CarryCollapsePcieRoofline::estimate_stage_b(7_695_578_880, 9, 15, 1_000_000_000);
        assert_eq!(
            sb.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );
        assert!(sb.total_unfused_pcie_bytes > 700 * sb.fused_hbm_pcie_bytes);
    }

    #[test]
    fn cpu_carry_collapse_derives_bf16_and_escalates_wide23() {
        let c0 = 2 * 16_384 * 127 * 127;
        let diags = [c0, -c0];
        let e0s = [-40, -40];
        let batch = cpu_carry_collapse_witness(&diags, &e0s, None, 16_384, 1, false).unwrap();
        assert_eq!(batch.regime, CarryCollapseRegime::Wide23);
        assert_eq!(batch.served_words[0] ^ 0x8000, batch.served_words[1]);
        assert_eq!(batch.padded_rows, 2);
        // Verify served_words_in validation rejects tampered BF16 word.
        let bad_words = [batch.served_words[0] ^ 1, batch.served_words[1]];
        assert!(
            cpu_carry_collapse_witness(&diags, &e0s, Some(&bad_words), 16_384, 1, false).is_err()
        );
    }
}
