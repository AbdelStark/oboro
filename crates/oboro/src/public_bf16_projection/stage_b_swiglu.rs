//! RFC-0015 Stage B committed BF16 elementwise product link (`OBRP` v1: `Z[i] = R_CR(A[i] * B[i])`).
//!
//! Closes the full Llama 3.1 8B / Llama 4 Maverick SwiGLU MLP block
//! (`X -> {Gate, Up} -> SiLU(Gate) [OBRU] -> SiLU(Gate) * Up [OBRP] -> Down [OBRL]`)
//! end-to-end with **ZERO hidden-layer `OBRY` frames and ZERO `OBPC` diagonal frames**!
//!
//! ### Cryptographic Design (`OBRP` v1)
//! Given two verified [`StageBVerifiedCommitment`]s (`a_commit` and `b_commit`, sharing
//! `(live_rows, padded_rows)` where every padded row `i >= live_rows` holds `0x0000`),
//! `OBRP` commits to a 16-column (`2^4`, zero L0 column padding) witness matrix `wit_root_z`
//! whose **last column (`y_col_index = 15`)** holds `z_word[i] = bf16_mul_exact(a[i], b[i])`,
//! matching `public_bf16_singleton::arithmetic::product` bit-for-bit across all `65,280^2`
//! finite BF16 pairs (exact IEEE-754 single rounding, ties-to-even, subnormals, exact signed-zero
//! `sign(z) = sign(a) ^ sign(b)`, underflow to `±0`, and fail-closed overflow/non-finite rejection):
//!
//! 1. **`T_dec_mag` (`32,640`-entry `LogUp` GKR over `2 * padded_rows` leaves)**:
//!    Decodes both `mag_a = a_i - 32_768 * sign_a` and `mag_b = b_i - 32_768 * sign_b` into
//!    `(norm_sig in {0} U [128, 255], eb_sent in {0} U [500, 760])`, rejecting all non-finite words
//!    and invalid sign splits fail-closed. Opening both `wit_root_a` and `wit_root_b` at the single
//!    shared GKR row coordinate `r_dec_low` requires one compact `OBPO` v3 opening per input.
//! 2. **`T_exp` (`909` valid entries, `key <= 2,786`, `LogUp` GKR over `padded_rows` leaves)**:
//!    Maps `(eb_sent_a + eb_sent_b, top_bit)` directly to `(is_active, re, sh_half)` — cleanly
//!    separating `{both zero: 0}`, `{one zero: 500..=760}`, `{strict underflow: 1000..=1130}`,
//!    `{subnormal: 1131..=1139}`, and `{normal: 1140..=1393, E_sum + top_bit <= 1393}`, while
//!    rejecting exponent overflows (`E_sum + top_bit >= 1394`) by absence from the table!
//! 3. **`range_16` (`[0, 65_535]` `LogUp` GKR over `8 * padded_rows` leaves)**:
//!    Simultaneously enforces 7 affine-linear range bounds per row (`q_hi in [0, 127]`,
//!    `top_bit == 1 => q_hi >= 64`, `rem in [0, 2 * sh_half - 1]` when active,
//!    `round_margin >= 0` for exact tie-to-even rounding, and `z_mag <= 0x7F7F` rejecting
//!    carry-out overflow to `0x7F80`!).
//! 4. **Degree-4 Algebraic Zerocheck Sumcheck + 4-Point Quadratic Folding**:
//!    Enforces exact quotient-remainder `P = q_raw * (2 * sh_half) + rem` (`|expr| <= 16,777,215 << HALF_M31`),
//!    exact tie-to-even `round_margin`, binary flags, inactive zeroing, and exact output word
//!    `z_word = 32_768 * (sign_a ^ sign_b) + 128 * (re - 1) + q_raw + round_up`, then folds all
//!    4 evaluation points across all 16 columns into ONE compact Circle-Ligerito opening on
//!    `wit_root_z`!
//! 5. **Compact Wire Profile**: Uses 31-bit packed `Ext16M31` (`62 B/scalar`), `g(1)`-omitted
//!    quartic/cubic/quadratic sumcheck & GKR rounds, canonical bijective sparse multiplicity tables
//!    (`encode_mu_sparse_compact_into`), and compact `OBPO` v3 PCS openings (`CompactL0Layout`).

use super::obrs_packed::{
    read_ext16_packed31, read_mu_sparse_compact, write_ext16_packed31, CompactQuadRound,
    CompactRangeLookupGkrProof, EXT16_PACKED_BYTES,
};
use super::stage_b::StageBVerifiedCommitment;
#[cfg(feature = "proving")]
use super::stage_b_chain::StageBCommittedLayerState;
#[cfg(feature = "proving")]
use super::succinct::WitnessCommitment;
use super::succinct::{witness_compact_l0_layout, witness_pcs_weights};
#[cfg(feature = "proving")]
use super::wire::{begin_frame, check_size};
use super::wire::{invalid, open_frame, HEADER_BYTES};
use super::*;
use oboro_core::{
    check_integer_span, transcript::round_error_up, ChallengePhase, ExtensionField, WireCursor,
    WireLimits,
};
use oboro_ir::native_fp::carry_collapse::{
    build_eq_table_lsb, eval_eq_point, powers, reject_table_pole, FractionPair,
    MAX_LOOKUP_PARTITION_SIZE, RANGE16_TABLE_LEN,
};
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::{FractionLayerProof, RangeLookupGkrProof};
use oboro_ir::native_fp::NativeFpError;
#[cfg(feature = "proving")]
use oboro_pcs::interlevel::BatchedL0RecursiveProof;
use oboro_pcs::interlevel::{
    batched_recursive_error, composed_recursive_error, validate_batched_recursive_geometry_compact,
    validate_recursive_geometry, validate_recursive_geometry_compact, BatchedL0RecursiveClaim,
    BatchedL0TileClaim, RunningWeights,
};
use oboro_pcs::udr::{
    optimal_q44_cap_depth, optimal_recursive_tail_schedule, require_policy3_security,
    L0CodewordMode, PcsQuerySchedule, PcsSoundnessRegime, RecursivePcsSchedule,
};
use oboro_pcs::wire::MAX_OPENINGS;
#[cfg(feature = "proving")]
use oboro_pcs::{CircleFftPlan, CompactL0Layout};

const OBRP_MAGIC: [u8; 4] = *b"OBRP";
/// Canonical wire version for `OBRP` v2 (3-tile batched uncertified PCS opening).
pub const OBRP_V2_VERSION: u8 = 2;
const OBRP_V2_TAIL_ENTRY_BYTES: usize = 4 + 5 + 2; // source_id(u32) + 5*u8 + q_queries(u16)
const MAX_FRAME_BYTES: usize = 32 << 20;

/// Number of committed `M31` columns in `wit_root_z` (`16 = 2^4`, zero L0 column padding).
pub const OBRP_NUM_COLS: usize = 16;

/// Column index of the authenticated BF16 output `z_word` inside `wit_root_z` (last column so
/// downstream `OBRL` and `OBRU` compute `in_num_cols = y_col_index + 1 = OBRP_NUM_COLS` natively).
pub const OBRP_Y_COL_INDEX: usize = OBRP_NUM_COLS - 1;

/// Maximum `padded_rows` supported in a single `OBRP` receipt (`2^24 = 16,777,216`, ensuring
/// `8 * padded_rows <= 2^27 = MAX_LOOKUP_PARTITION_SIZE < M31_PRIME`).
pub const MAX_OBRP_PADDED_ROWS: usize = MAX_LOOKUP_PARTITION_SIZE / 8;

/// Number of finite BF16 magnitudes `0x0000..=0x7F7F`.
pub const BF16_MAG_TABLE_LEN: usize = 0x7F80; // 32,640

/// Table domain extent for `T_exp` keys `key = (e_sum << 1) | top_bit` (`0..=2,786`).
pub const EXP_TABLE_LEN: usize = (1393usize << 1) + 1; // 2,787

/// Exact count of valid `(e_sum, top_bit)` entries in `T_exp` (`1 + 261 + 131 + 9 + 507 = 909`).
pub const EXP_TABLE_VALID_ENTRIES: usize = 909;

// Column layout inside `wit_root_z` (`0..16`, `z_word` at `15`).
const COL_SIGN_A: usize = 0;
const COL_NORM_SIG_A: usize = 1;
const COL_EB_SENT_A: usize = 2;
const COL_SIGN_B: usize = 3;
const COL_NORM_SIG_B: usize = 4;
const COL_EB_SENT_B: usize = 5;
const COL_TOP_BIT: usize = 6;
const COL_IS_ACTIVE: usize = 7;
const COL_RE: usize = 8;
const COL_SH_HALF: usize = 9;
const COL_Q_HI: usize = 10;
const COL_Q_LSB: usize = 11;
const COL_REM: usize = 12;
const COL_ROUND_UP: usize = 13;
const COL_ROUND_MARGIN: usize = 14;
const COL_Z_WORD: usize = 15;

/// Complete Stage B committed elementwise BF16 product receipt (`OBRP` v1):
/// ZERO hidden `OBRY` bytes and ZERO `OBPC` diagonal bytes on disk!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBSwigluReceipt {
    pub obrp: Vec<u8>,
}

/// Compact degree-4 sumcheck round storing `[g(0), g(2), g(3), g(4)]` (`248 B` packed vs `320 B`
/// raw, `-22.5%`). `g(1) = claim - g(0)` is reconstructed deterministically during replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactQuarticRound(pub [F; 4]);

impl CompactQuarticRound {
    pub const PACKED_BYTES: usize = 4 * EXT16_PACKED_BYTES;

    #[inline]
    pub fn from_full_checked(round: [F; 5], claim: F) -> Result<Self, OboroError> {
        if round[0] + round[1] != claim {
            return Err(invalid(
                "quartic sumcheck round violates g(0) + g(1) == claim",
            ));
        }
        Ok(Self([round[0], round[2], round[3], round[4]]))
    }

    #[inline]
    pub fn to_full(self, claim: F) -> [F; 5] {
        [
            self.0[0],
            claim - self.0[0],
            self.0[1],
            self.0[2],
            self.0[3],
        ]
    }

    #[inline]
    pub fn write_packed31(self, out: &mut Vec<u8>) {
        for v in self.0 {
            write_ext16_packed31(v, out);
        }
    }

    #[inline]
    pub fn read_packed31(cur: &mut WireCursor<'_>) -> Result<Self, OboroError> {
        Ok(Self([
            read_ext16_packed31(cur)?,
            read_ext16_packed31(cur)?,
            read_ext16_packed31(cur)?,
            read_ext16_packed31(cur)?,
        ]))
    }
}

/// Decoded `OBRP` v1 frame components (exposed for wire testing and inspection).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedObrpV1<'a> {
    pub flags: RegimeFlags,
    pub live_rows: usize,
    pub wit_root_z: [u8; 64],
    pub lut_mu_root: [u8; 64],
    pub dec_mu: Vec<(u16, u32)>,
    pub exp_mu: Vec<(u16, u32)>,
    pub r16_mu: Vec<(u16, u32)>,
    pub dec_gkr: CompactRangeLookupGkrProof,
    pub exp_gkr: CompactRangeLookupGkrProof,
    pub r16_gkr: CompactRangeLookupGkrProof,
    pub zero_rounds: Vec<CompactQuarticRound>,
    pub a_at_r_dec: F,
    pub b_at_r_dec: F,
    pub z_cols_at_z: [F; OBRP_NUM_COLS],
    pub z_cols_at_dec: [F; OBRP_NUM_COLS],
    pub z_cols_at_exp: [F; OBRP_NUM_COLS],
    pub z_cols_at_r16: [F; OBRP_NUM_COLS],
    pub fold_rounds: Vec<CompactQuadRound>,
    pub z_pcs_body: &'a [u8],
    pub a_pcs_body: &'a [u8],
    pub b_pcs_body: &'a [u8],
}

/// Enforces `AGENTS.md §3.1` exact `M31` integer faithfulness (`|expr| <= HALF_M31`) on every
/// worst-case algebraic identity and range margin in `OBRP` v1.
pub fn verify_swiglu_integer_spans() -> Result<(), OboroError> {
    let bounds: [i128; 6] = [
        65_408 + 65_535,       // Slot 1: 65_408 + q_hi (forces q_hi in [0, 127])
        65_536,                // Slot 4: 2 * sh_half - is_active - rem
        32_640,                // Slot 6: 32_639 - z_mag (forces z_mag <= 0x7F7F)
        255 * 65_536 + 65_535, // C_8: P - q_raw * (2 * sh_half) - rem (16,777,215 << HALF_M31)
        65_535 + 65_536,       // C_9: round_margin tie-to-even identity (131,071 << HALF_M31)
        32_768 + 32_639,       // C_10: output BF16 word composition (65,407 << HALF_M31)
    ];
    for bound in bounds {
        check_integer_span(bound)
            .map_err(|_| invalid("Stage B SwiGLU integer span exceeded HALF_M31"))?;
    }
    Ok(())
}

/// Deterministic decode of a finite BF16 magnitude `mag in 0..=0x7F7F` into `(norm_sig, eb_sent)`:
/// - `mag == 0`: `(0, 0)`
/// - `mag in 1..=127` (subnormal): `norm_sig = mag << shift in [128, 254]`, `eb_sent = (7 - shift) + 500 in [500, 506]`
/// - `mag in 128..=0x7F7F` (normal): `norm_sig = 128 + (mag & 0x7F) in [128, 255]`, `eb_sent = (mag >> 7) + 506 in [507, 760]`
///
/// Exact identity for every nonzero finite magnitude: `|val(mag)| == norm_sig * 2^{eb_sent - 640}`.
#[inline]
pub fn decode_bf16_mag_entry(mag: u16) -> Option<(u16, u16)> {
    if mag >= BF16_MAG_TABLE_LEN as u16 {
        return None;
    }
    if mag == 0 {
        return Some((0, 0));
    }
    if mag < 128 {
        let shift = 7 - mag.ilog2();
        let norm_sig = mag << shift;
        let eb_sent = (7 - shift as u16) + 500;
        Some((norm_sig, eb_sent))
    } else {
        let raw_exp = mag >> 7;
        let frac = mag & 0x7F;
        Some((128 + frac, raw_exp + 506))
    }
}

/// Deterministic lookup table `T_exp` decoding `key = (e_sum << 1) | top_bit` (`0..=2,786`) into
/// `(e_sum, top_bit, is_active, re, sh_half)`, returning `None` for any invalid or overflowing key
/// (`e_sum + top_bit >= 1394`).
#[inline]
pub fn decode_exp_table_key(key: u16) -> Option<(u16, u16, u16, u16, u32)> {
    let e_sum = key >> 1;
    let top_bit = key & 1;
    if e_sum == 0 && top_bit == 0 {
        return Some((0, 0, 0, 1, 0));
    }
    if ((500..=760).contains(&e_sum) || (1000..=1130).contains(&e_sum)) && top_bit == 0 {
        return Some((e_sum, 0, 0, 1, 0));
    }
    if (1131..=1139).contains(&e_sum) && top_bit == 0 {
        let sh_half = 1u32 << (1146 - e_sum);
        return Some((e_sum, 0, 1, 1, sh_half));
    }
    if (1140..=1393).contains(&e_sum) && e_sum + top_bit <= 1393 {
        let re = e_sum + top_bit - 1139;
        let sh_half = 64u32 << top_bit;
        return Some((e_sum, top_bit, 1, re, sh_half));
    }
    None
}

/// Single-row witness values for `bf16_mul_exact(a, b)` matching all 16 committed columns of `wit_root_z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SwigluRowWitness {
    cols: [M31; OBRP_NUM_COLS],
    mag_a: u16,
    mag_b: u16,
    exp_key: u16,
    r16_slots: [u16; 8],
    z_word: u16,
}

fn build_swiglu_row(a: u16, b: u16) -> Result<SwigluRowWitness, NativeFpError> {
    if (a & 0x7F80) == 0x7F80 || (b & 0x7F80) == 0x7F80 {
        return Err(NativeFpError::NonFinite);
    }
    let sign_a = (a >> 15) & 1;
    let sign_b = (b >> 15) & 1;
    let sign_z = sign_a ^ sign_b;
    let mag_a = a & 0x7FFF;
    let mag_b = b & 0x7FFF;
    let (norm_sig_a, eb_sent_a) = decode_bf16_mag_entry(mag_a).ok_or(NativeFpError::NonFinite)?;
    let (norm_sig_b, eb_sent_b) = decode_bf16_mag_entry(mag_b).ok_or(NativeFpError::NonFinite)?;

    let p = u32::from(norm_sig_a) * u32::from(norm_sig_b);
    let e_sum = eb_sent_a + eb_sent_b;
    let top_bit = u16::from(e_sum >= 1140 && p >= 32_768);
    let exp_key = (e_sum << 1) | top_bit;
    let (_, _, is_active, re, sh_half) =
        decode_exp_table_key(exp_key).ok_or(NativeFpError::Overflow)?;

    let (q_hi, q_lsb, rem, round_up, round_margin, z_mag) = if is_active == 0 {
        (0u32, 0u32, 0u32, 0u32, 0u32, 0u32)
    } else {
        let sh_scale = 2 * sh_half;
        let q_raw = p / sh_scale;
        let rem = p % sh_scale;
        let q_hi = q_raw >> 1;
        let q_lsb = q_raw & 1;
        let round_up = u32::from(rem > sh_half || (rem == sh_half && q_lsb == 1));
        let round_margin = if round_up == 0 {
            sh_half - q_lsb - rem
        } else {
            (rem + q_lsb) - sh_half - 1
        };
        let z_mag = 128 * u32::from(re - 1) + q_raw + round_up;
        if z_mag > 0x7F7F {
            return Err(NativeFpError::Overflow);
        }
        (q_hi, q_lsb, rem, round_up, round_margin, z_mag)
    };

    let z_word = (sign_z << 15) | (z_mag as u16);
    let r16_slots = [
        q_hi as u16,
        (65_408 + q_hi) as u16,
        (q_hi - 64 * u32::from(top_bit)) as u16,
        rem as u16,
        (2 * sh_half - u32::from(is_active) - rem) as u16,
        round_margin as u16,
        (32_639 - z_mag) as u16,
        0u16,
    ];
    let cols = [
        M31::new(u32::from(sign_a)),
        M31::new(u32::from(norm_sig_a)),
        M31::new(u32::from(eb_sent_a)),
        M31::new(u32::from(sign_b)),
        M31::new(u32::from(norm_sig_b)),
        M31::new(u32::from(eb_sent_b)),
        M31::new(u32::from(top_bit)),
        M31::new(u32::from(is_active)),
        M31::new(u32::from(re)),
        M31::new(sh_half),
        M31::new(q_hi),
        M31::new(q_lsb),
        M31::new(rem),
        M31::new(round_up),
        M31::new(round_margin),
        M31::new(u32::from(z_word)),
    ];
    Ok(SwigluRowWitness {
        cols,
        mag_a,
        mag_b,
        exp_key,
        r16_slots,
        z_word,
    })
}

/// Exact integer single-rounded IEEE-754 BF16 product `R_CR(a * b)` (ties-to-even, exact signed
/// zero `sign(a) ^ sign(b)`, subnormals, underflow, fail-closed overflow & non-finite rejection).
/// Matches `public_bf16_singleton::arithmetic::product` bit-for-bit across all `65,280^2` pairs.
pub fn bf16_mul_exact(a: u16, b: u16) -> Result<u16, NativeFpError> {
    build_swiglu_row(a, b).map(|row| row.z_word)
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a Stage B committed SwiGLU
/// elementwise product (`OBRP` v1), union-bounding all three Circle-Ligerito PCS openings
/// (`wit_root_a`, `wit_root_b`, `wit_root_z`), all three `LogUp` GKR trees (`T_dec_mag`, `T_exp`,
/// `range_16`), both tuple-compression collision bounds, the degree-4 algebraic zerocheck, and the
/// 4-point quadratic folding sumcheck over `Ext16M31`.
pub fn stage_b_swiglu_interactive_error(
    live_rows: usize,
    a_wit_levels: &[LigeritoLevelSpec],
    b_wit_levels: &[LigeritoLevelSpec],
    z_wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if live_rows == 0 || live_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("Stage B SwiGLU live_rows out of range"));
    }
    let padded_rows = live_rows.next_power_of_two();
    if padded_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("Stage B SwiGLU padded_rows exceeds 2^24 cap"));
    }
    let n = padded_rows.ilog2();
    // Upper bound on rational/GKR/sumcheck degrees folded into the three PCS openings.
    let gkr_depth_bound = |d: u32| 3 * d * (d + 1) / 2 + d + 2;
    let dec_deg = (2 * padded_rows as u32) + (BF16_MAG_TABLE_LEN as u32) + gkr_depth_bound(n + 1);
    let exp_deg = (padded_rows as u32) + (EXP_TABLE_VALID_ENTRIES as u32) + gkr_depth_bound(n);
    let r16_deg = (8 * padded_rows as u32) + (RANGE16_TABLE_LEN as u32) + gkr_depth_bound(n + 3);
    let zero_and_fold_deg = 10 + 4 * n + (OBRP_NUM_COLS as u32 - 1) + 3 + 2 * n;
    let z_deg = exp_deg
        .saturating_add(r16_deg)
        .saturating_add(zero_and_fold_deg);

    let err_a = composed_recursive_error::<F>(a_wit_levels, dec_deg)?;
    let err_b = composed_recursive_error::<F>(b_wit_levels, 4)?;
    let err_z = composed_recursive_error::<F>(z_wit_levels, z_deg)?;

    // Tuple compression Schwartz-Zippel bounds over Ext16M31:
    // - T_dec_mag: degree-2 tuple across (2 * padded_rows) x 32_640 entries
    // - T_exp: degree-4 tuple across padded_rows x 909 entries
    let f16_card = (f64::from(oboro_core::M31_PRIME)).powi(16);
    let tuple_dec =
        round_error_up(2.0 * (2.0 * padded_rows as f64) * (BF16_MAG_TABLE_LEN as f64) / f16_card);
    let tuple_exp =
        round_error_up(4.0 * (padded_rows as f64) * (EXP_TABLE_VALID_ENTRIES as f64) / f16_card);
    let pcs_sum = round_error_up(round_error_up(err_a + err_b) + err_z);
    let total = round_error_up(pcs_sum + round_error_up(tuple_dec + tuple_exp));
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

fn scalars_bytes<const K: usize>(vals: [F; K]) -> Vec<u8> {
    let mut out = Vec::with_capacity(K * F::WIRE_BYTES);
    for v in vals {
        v.write_le_bytes(&mut out);
    }
    out
}

fn eval_quad(msg: [F; 3], r: F) -> F {
    let inv2 = F::from_m31(M31::new(2)).inv().expect("2 invertible in M31");
    let d1 = msg[1] - msg[0];
    let d2 = (msg[2] - msg[1]) - d1;
    msg[0] + r * d1 + r * (r - F::ONE) * inv2 * d2
}

fn eval_cubic(msg: [F; 4], r: F) -> F {
    let inv2 = F::from_m31(M31::new(2)).inv().expect("2 invertible in M31");
    let inv6 = F::from_m31(M31::new(6)).inv().expect("6 invertible in M31");
    let d1 = msg[1] - msg[0];
    let d2 = msg[2] - msg[1];
    let d3 = msg[3] - msg[2];
    let dd1 = d2 - d1;
    let dd2 = d3 - d2;
    let ddd = dd2 - dd1;
    let a3 = ddd * inv6;
    let a2 = dd1 * inv2 - F::from_m31(M31::new(3)) * a3;
    let a1 = d1 - a2 - a3;
    msg[0] + r * (a1 + r * (a2 + r * a3))
}

fn eval_quartic(msg: [F; 5], r: F) -> F {
    let inv2 = F::from_m31(M31::new(2)).inv().expect("2 invertible in M31");
    let inv6 = F::from_m31(M31::new(6)).inv().expect("6 invertible in M31");
    let inv24 = F::from_m31(M31::new(24))
        .inv()
        .expect("24 invertible in M31");
    let two = F::from_m31(M31::new(2));
    let three = F::from_m31(M31::new(3));
    let d1_0 = msg[1] - msg[0];
    let d1_1 = msg[2] - msg[1];
    let d1_2 = msg[3] - msg[2];
    let d1_3 = msg[4] - msg[3];
    let d2_0 = d1_1 - d1_0;
    let d2_1 = d1_2 - d1_1;
    let d2_2 = d1_3 - d1_2;
    let d3_0 = d2_1 - d2_0;
    let d3_1 = d2_2 - d2_1;
    let d4 = d3_1 - d3_0;
    let r1 = r - F::ONE;
    let r2 = r - two;
    let r3 = r - three;
    msg[0]
        + d1_0 * r
        + d2_0 * (r * r1 * inv2)
        + d3_0 * (r * r1 * r2 * inv6)
        + d4 * (r * r1 * r2 * r3 * inv24)
}

fn join_pair(a: FractionPair, b: FractionPair) -> FractionPair {
    FractionPair {
        num: a.num * b.den + b.num * a.den,
        den: a.den * b.den,
    }
}

fn mix_pair(a: FractionPair, b: FractionPair, branch: F) -> FractionPair {
    FractionPair {
        num: a.num + (b.num - a.num) * branch,
        den: a.den + (b.den - a.den) * branch,
    }
}

fn combine_pair(p: FractionPair, eta: F) -> F {
    p.num + eta * p.den
}

#[cfg(feature = "proving")]
fn fold_ext_lsb(v: &mut Vec<F>, r: F) {
    let half = v.len() / 2;
    for j in 0..half {
        let a = v[2 * j];
        let b = v[2 * j + 1];
        v[j] = a + (b - a) * r;
    }
    v.truncate(half);
}

#[cfg(feature = "proving")]
#[inline]
fn interp02(a: F, b: F) -> [F; 2] {
    let d = b - a;
    [a, b + d]
}

#[cfg(feature = "proving")]
#[inline]
fn interp023(a: F, b: F) -> [F; 3] {
    let d = b - a;
    let v2 = b + d;
    [a, v2, v2 + d]
}

#[cfg(feature = "proving")]
#[inline]
fn interp0234(a: F, b: F) -> [F; 4] {
    let d = b - a;
    let v2 = b + d;
    let v3 = v2 + d;
    [a, v2, v3, v3 + d]
}

/// Evaluates the combined 11 algebraic constraints `sum_{k=0}^{10} lambda^k * C_k(c)` at any
/// 16-column evaluation point `c` (used identically in zerocheck prover inner loop and verifier
/// terminal check).
#[inline]
fn eval_swiglu_constraints(c: &[F; OBRP_NUM_COLS], lam: &[F; 11]) -> F {
    let one = F::ONE;
    let two = F::from_m31(M31::new(2));
    let sign_a = c[COL_SIGN_A];
    let norm_sig_a = c[COL_NORM_SIG_A];
    let sign_b = c[COL_SIGN_B];
    let norm_sig_b = c[COL_NORM_SIG_B];
    let is_active = c[COL_IS_ACTIVE];
    let re = c[COL_RE];
    let sh_half = c[COL_SH_HALF];
    let q_hi = c[COL_Q_HI];
    let q_lsb = c[COL_Q_LSB];
    let rem = c[COL_REM];
    let round_up = c[COL_ROUND_UP];
    let round_margin = c[COL_ROUND_MARGIN];
    let z_word = c[COL_Z_WORD];

    let inactive = one - is_active;
    let q_raw = two * q_hi + q_lsb;
    let sh_scale = two * sh_half;

    let c0 = sign_a * (sign_a - one);
    let c1 = sign_b * (sign_b - one);
    let c2 = q_lsb * (q_lsb - one);
    let c3 = round_up * (round_up - one);
    let c4 = inactive * q_hi;
    let c5 = inactive * q_lsb;
    let c6 = inactive * rem;
    let c7 = inactive * round_up;
    let c8 = is_active * (norm_sig_a * norm_sig_b - q_raw * sh_scale - rem);
    let expected_margin =
        (one - round_up) * (sh_half - q_lsb - rem) + round_up * (rem - sh_half - one + q_lsb);
    let c9 = round_margin - expected_margin;
    let sign_z = sign_a + sign_b - two * sign_a * sign_b;
    let expected_z =
        sign_z.scale_m31(M31::new(32_768)) + (re - one).scale_m31(M31::new(128)) + q_raw + round_up;
    let c10 = z_word - expected_z;

    lam[0] * c0
        + lam[1] * c1
        + lam[2] * c2
        + lam[3] * c3
        + lam[4] * c4
        + lam[5] * c5
        + lam[6] * c6
        + lam[7] * c7
        + lam[8] * c8
        + lam[9] * c9
        + lam[10] * c10
}

#[cfg(feature = "proving")]
fn prove_unit_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    denoms: &[F],
) -> Result<(CompactRangeLookupGkrProof, Vec<F>), OboroError> {
    let len = denoms.len();
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid(
            "SwiGLU fraction tree length must be a power of two",
        ));
    }
    let depth = len.ilog2() as usize;
    let leaves: Vec<FractionPair> = denoms
        .iter()
        .map(|&den| FractionPair { num: F::ONE, den })
        .collect();
    if depth == 0 {
        let root = leaves[0];
        tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;
        return Ok((
            CompactRangeLookupGkrProof {
                root,
                layers: Vec::new(),
            },
            Vec::new(),
        ));
    }

    let mut levels: Vec<Vec<FractionPair>> = Vec::with_capacity(depth + 1);
    levels.push(leaves);
    while levels.last().expect("nonempty").len() > 1 {
        let prev = levels.last().expect("nonempty");
        let next: Vec<FractionPair> = prev
            .chunks_exact(2)
            .map(|pair| join_pair(pair[0], pair[1]))
            .collect();
        levels.push(next);
    }
    levels.reverse();
    let root = levels[0][0];
    tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut layers = Vec::with_capacity(depth);
    let mut parent = root;

    for d in 0..depth {
        let children_level = &levels[d + 1];
        let (rounds, end_children, next_point) = if d == 0 {
            let pair = [children_level[0], children_level[1]];
            if join_pair(pair[0], pair[1]) != parent {
                return Err(invalid("SwiGLU fraction tree root join mismatch"));
            }
            (Vec::new(), pair, Vec::new())
        } else {
            tr.absorb_bytes(
                b"swiglu-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-gkr-eta")?;
            let mut eq_tbl = build_eq_table_lsb(&point_lsb);
            let mut claim = combine_pair(parent, eta);
            let mut layer_rounds = Vec::with_capacity(d);
            let mut next_pt = Vec::with_capacity(d);
            let mut state: Vec<[F; 4]> = children_level
                .chunks_exact(2)
                .map(|c| [c[0].num, c[0].den, c[1].den, c[1].num + eta * c[1].den])
                .collect();
            for _ in 0..d {
                let mut m023 = [F::ZERO; 3];
                for (eq_pair, cp) in eq_tbl.chunks_exact(2).zip(state.chunks_exact(2)) {
                    let eq_v = interp023(eq_pair[0], eq_pair[1]);
                    let ln = interp023(cp[0][0], cp[1][0]);
                    let ld = interp023(cp[0][1], cp[1][1]);
                    let rd = interp023(cp[0][2], cp[1][2]);
                    let rc = interp023(cp[0][3], cp[1][3]);
                    for t in 0..3 {
                        m023[t] += eq_v[t] * (ln[t] * rd[t] + ld[t] * rc[t]);
                    }
                }
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                tr.absorb_bytes(b"swiglu-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-gkr-coord")?;
                claim = eval_cubic(msg, r);
                layer_rounds.push(msg);
                next_pt.push(r);
                fold_ext_lsb(&mut eq_tbl, r);
                let half = state.len() / 2;
                for j in 0..half {
                    let a = state[2 * j];
                    let b = state[2 * j + 1];
                    state[j] = [
                        a[0] + (b[0] - a[0]) * r,
                        a[1] + (b[1] - a[1]) * r,
                        a[2] + (b[2] - a[2]) * r,
                        a[3] + (b[3] - a[3]) * r,
                    ];
                }
                state.truncate(half);
            }
            let s = state[0];
            let end_pair = [
                FractionPair {
                    num: s[0],
                    den: s[1],
                },
                FractionPair {
                    num: s[3] - eta * s[2],
                    den: s[2],
                },
            ];
            if eq_tbl[0] * combine_pair(join_pair(end_pair[0], end_pair[1]), eta) != claim {
                return Err(invalid("SwiGLU fraction GKR terminal gate mismatch"));
            }
            (layer_rounds, end_pair, next_pt)
        };

        tr.absorb_bytes(
            b"swiglu-gkr-children",
            &scalars_bytes([
                end_children[0].num,
                end_children[0].den,
                end_children[1].num,
                end_children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = mix_pair(end_children[0], end_children[1], branch);
        layers.push(FractionLayerProof {
            rounds,
            children: end_children,
        });
    }

    let full = RangeLookupGkrProof { root, layers };
    let compact = CompactRangeLookupGkrProof::from_full(&full)?;
    Ok((compact, point_lsb))
}

fn verify_unit_fraction_tree_compact(
    tr: &mut Transcript512,
    label: &[u8],
    len: usize,
    expected_sum: F,
    proof: &CompactRangeLookupGkrProof,
) -> Result<(Vec<F>, FractionPair), OboroError> {
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid(
            "SwiGLU fraction tree length must be a power of two",
        ));
    }
    let depth = len.ilog2() as usize;
    if proof.layers.len() != depth {
        return Err(invalid("SwiGLU fraction tree depth mismatch"));
    }
    if proof.root.den == F::ZERO {
        return Err(invalid("SwiGLU fraction tree root denominator vanished"));
    }
    if proof.root.num != expected_sum * proof.root.den {
        return Err(invalid(
            "SwiGLU fraction tree root disagrees with lookup table sum",
        ));
    }
    tr.absorb_bytes(label, &scalars_bytes([proof.root.num, proof.root.den]))?;
    if depth == 0 {
        return Ok((Vec::new(), proof.root));
    }

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut parent = proof.root;

    for (d, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != d {
            return Err(invalid("SwiGLU fraction GKR round count mismatch"));
        }
        let next_point = if d == 0 {
            if join_pair(layer.children[0], layer.children[1]) != parent {
                return Err(invalid("SwiGLU fraction GKR root join failed"));
            }
            Vec::new()
        } else {
            tr.absorb_bytes(
                b"swiglu-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-gkr-eta")?;
            let mut claim = combine_pair(parent, eta);
            let mut next_pt = Vec::with_capacity(d);
            for &compact_round in &layer.rounds {
                let msg = compact_round.to_full(claim);
                tr.absorb_bytes(b"swiglu-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-gkr-coord")?;
                claim = eval_cubic(msg, r);
                next_pt.push(r);
            }
            let eq_val = eval_eq_point(&point_lsb, &next_pt);
            let gate = combine_pair(join_pair(layer.children[0], layer.children[1]), eta);
            if eq_val * gate != claim {
                return Err(invalid("SwiGLU fraction GKR terminal gate failed"));
            }
            next_pt
        };

        tr.absorb_bytes(
            b"swiglu-gkr-children",
            &scalars_bytes([
                layer.children[0].num,
                layer.children[0].den,
                layer.children[1].num,
                layer.children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = mix_pair(layer.children[0], layer.children[1], branch);
    }

    Ok((point_lsb, parent))
}

fn hash_swiglu_lut_mu(
    live_rows: usize,
    dec_mu: &[(u16, u32)],
    exp_mu: &[(u16, u32)],
    r16_mu: &[(u16, u32)],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-stage-b-swiglu-lut-mu-v1");
    h.update(&(live_rows as u64).to_le_bytes());
    for (tag, table) in [
        (b"dec".as_slice(), dec_mu),
        (b"exp".as_slice(), exp_mu),
        (b"r16".as_slice(), r16_mu),
    ] {
        h.update(tag);
        h.update(&(table.len() as u32).to_le_bytes());
        for &(k, c) in table {
            h.update(&k.to_le_bytes());
            h.update(&c.to_le_bytes());
        }
    }
    h.finalize()
}

fn batch_weighted_inverses(denoms: &[F], counts: &[u32]) -> Result<F, OboroError> {
    if denoms.is_empty() || denoms.len() != counts.len() {
        return Err(invalid("empty or mismatched SwiGLU lookup denominators"));
    }
    let mut prefixes = Vec::with_capacity(denoms.len());
    let mut acc = F::ONE;
    for &d in denoms {
        prefixes.push(acc);
        acc *= d;
    }
    let mut inv_all = acc
        .inv()
        .ok_or_else(|| invalid("Stage B SwiGLU lookup challenge hit a table pole"))?;
    let mut total = F::ZERO;
    for ((&cnt, &d), &pref) in counts.iter().zip(denoms).zip(&prefixes).rev() {
        let inv_d = inv_all * pref;
        inv_all *= d;
        total += inv_d.scale_m31(M31::new(cnt));
    }
    Ok(total)
}

fn eval_dec_rhs_sum(
    padded_rows: usize,
    dec_mu: &[(u16, u32)],
    gamma_d: F,
    alpha_d: F,
) -> Result<F, OboroError> {
    if dec_mu.is_empty() || dec_mu.len() > BF16_MAG_TABLE_LEN {
        return Err(invalid("OBRP dec_mu count out of range"));
    }
    let g2 = gamma_d * gamma_d;
    let mut prev: Option<u16> = None;
    let mut sum = 0u64;
    let mut denoms = Vec::with_capacity(dec_mu.len());
    let mut counts = Vec::with_capacity(dec_mu.len());
    for &(mag, cnt) in dec_mu {
        if prev.is_some_and(|p| mag <= p) || cnt == 0 {
            return Err(invalid("OBRP dec_mu non-ascending or zero count"));
        }
        prev = Some(mag);
        let (norm_sig, eb_sent) = decode_bf16_mag_entry(mag)
            .ok_or_else(|| invalid("OBRP dec_mu non-finite magnitude"))?;
        sum = sum.saturating_add(u64::from(cnt));
        let tuple = F::from_m31(M31::new(u32::from(mag)))
            + gamma_d.scale_m31(M31::new(u32::from(norm_sig)))
            + g2.scale_m31(M31::new(u32::from(eb_sent)));
        denoms.push(alpha_d - tuple);
        counts.push(cnt);
    }
    if sum != (2 * padded_rows) as u64 {
        return Err(invalid(
            "OBRP dec_mu multiplicity sum disagrees with 2 * padded_rows",
        ));
    }
    batch_weighted_inverses(&denoms, &counts)
}

fn eval_exp_rhs_sum(
    padded_rows: usize,
    exp_mu: &[(u16, u32)],
    gamma_e: F,
    alpha_e: F,
) -> Result<F, OboroError> {
    if exp_mu.is_empty() || exp_mu.len() > EXP_TABLE_VALID_ENTRIES {
        return Err(invalid("OBRP exp_mu count out of range"));
    }
    let g2 = gamma_e * gamma_e;
    let g3 = g2 * gamma_e;
    let g4 = g3 * gamma_e;
    let mut prev: Option<u16> = None;
    let mut sum = 0u64;
    let mut denoms = Vec::with_capacity(exp_mu.len());
    let mut counts = Vec::with_capacity(exp_mu.len());
    for &(key, cnt) in exp_mu {
        if prev.is_some_and(|p| key <= p) || cnt == 0 {
            return Err(invalid("OBRP exp_mu non-ascending or zero count"));
        }
        prev = Some(key);
        let (e_sum, top_bit, is_active, re, sh_half) =
            decode_exp_table_key(key).ok_or_else(|| invalid("OBRP exp_mu invalid/overflow key"))?;
        sum = sum.saturating_add(u64::from(cnt));
        let tuple = F::from_m31(M31::new(u32::from(e_sum)))
            + gamma_e.scale_m31(M31::new(u32::from(top_bit)))
            + g2.scale_m31(M31::new(u32::from(is_active)))
            + g3.scale_m31(M31::new(u32::from(re)))
            + g4.scale_m31(M31::new(sh_half));
        denoms.push(alpha_e - tuple);
        counts.push(cnt);
    }
    if sum != padded_rows as u64 {
        return Err(invalid(
            "OBRP exp_mu multiplicity sum disagrees with padded_rows",
        ));
    }
    batch_weighted_inverses(&denoms, &counts)
}

fn eval_r16_rhs_sum(
    padded_rows: usize,
    r16_mu: &[(u16, u32)],
    alpha_r16: F,
) -> Result<F, OboroError> {
    if r16_mu.is_empty() || r16_mu.len() > RANGE16_TABLE_LEN {
        return Err(invalid("OBRP r16_mu count out of range"));
    }
    reject_table_pole(alpha_r16, RANGE16_TABLE_LEN)
        .map_err(|_| invalid("OBRP range_16 challenge hit table pole"))?;
    let mut prev: Option<u16> = None;
    let mut sum = 0u64;
    let mut denoms = Vec::with_capacity(r16_mu.len());
    let mut counts = Vec::with_capacity(r16_mu.len());
    for &(val, cnt) in r16_mu {
        if prev.is_some_and(|p| val <= p) || cnt == 0 {
            return Err(invalid("OBRP r16_mu non-ascending or zero count"));
        }
        prev = Some(val);
        sum = sum.saturating_add(u64::from(cnt));
        denoms.push(alpha_r16 - F::from_m31(M31::new(u32::from(val))));
        counts.push(cnt);
    }
    if sum != (8 * padded_rows) as u64 {
        return Err(invalid(
            "OBRP r16_mu multiplicity sum disagrees with 8 * padded_rows",
        ));
    }
    batch_weighted_inverses(&denoms, &counts)
}

fn eval_r16_slots_at_point(c: &[F; OBRP_NUM_COLS]) -> [F; 8] {
    let q_hi = c[COL_Q_HI];
    let q_lsb = c[COL_Q_LSB];
    let top_bit = c[COL_TOP_BIT];
    let rem = c[COL_REM];
    let sh_half = c[COL_SH_HALF];
    let is_active = c[COL_IS_ACTIVE];
    let re = c[COL_RE];
    let round_up = c[COL_ROUND_UP];
    let round_margin = c[COL_ROUND_MARGIN];
    let two = F::from_m31(M31::new(2));

    [
        q_hi,
        F::from_m31(M31::new(65_408)) + q_hi,
        q_hi - top_bit.scale_m31(M31::new(64)),
        rem,
        two * sh_half - is_active - rem,
        round_margin,
        F::from_m31(M31::new(32_767)) - re.scale_m31(M31::new(128)) - two * q_hi - q_lsb - round_up,
        F::ZERO,
    ]
}

fn single_column_pcs_weights(
    num_cols: usize,
    col_index: usize,
    padded_rows: usize,
    r_pt: &[F],
    wit_levels: &[LigeritoLevelSpec],
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    if col_index >= num_cols || !padded_rows.is_power_of_two() {
        return Err(invalid("invalid Stage B SwiGLU single-column PCS geometry"));
    }
    let n = padded_rows.ilog2() as usize;
    if r_pt.len() != n {
        return Err(invalid(
            "Stage B SwiGLU r_dec_low length disagrees with padded_rows",
        ));
    }
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    if wit_levels[0].log_rows as usize != col_bits + high_bits {
        return Err(invalid(
            "Stage B SwiGLU input witness PCS log_rows mismatch",
        ));
    }
    let phys_rows = 1usize << (col_bits + high_bits);
    let phys_cols = 1usize << low_bits;
    let h_len = 1usize << high_bits;
    let low_active = n.min(low_bits);
    let low_eq = build_eq_table_lsb(&r_pt[..low_active]);
    let mut col_weights = vec![F::ZERO; phys_cols];
    col_weights[..low_eq.len()].copy_from_slice(&low_eq);
    let hi_eq = build_eq_table_lsb(&r_pt[low_active..]);
    let mut row_weights = vec![F::ZERO; phys_rows];
    row_weights[col_index * h_len..col_index * h_len + h_len].copy_from_slice(&hi_eq);
    Ok((row_weights, col_weights))
}

#[cfg(feature = "proving")]
fn commit_swiglu_witness_matrix(
    cols: &[Vec<M31>; OBRP_NUM_COLS],
    padded_rows: usize,
    wit_levels: &[LigeritoLevelSpec],
    source_id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    if padded_rows == 0 || !padded_rows.is_power_of_two() {
        return Err(invalid("Stage B SwiGLU padded_rows must be a power of two"));
    }
    let n = padded_rows.ilog2() as usize;
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = OBRP_NUM_COLS.ilog2() as usize; // 4
    if wit_levels[0].log_rows as usize != col_bits + high_bits {
        return Err(invalid(
            "Stage B SwiGLU z_wit_levels log_rows disagrees with 16-column witness geometry",
        ));
    }
    let h_len = 1usize << high_bits;
    let phys_rows = OBRP_NUM_COLS * h_len;
    let phys_cols = 1usize << low_bits;
    let mut coeff_rows = vec![vec![M31::ZERO; phys_cols]; phys_rows];
    for (c, col) in cols.iter().enumerate() {
        if col.len() != padded_rows {
            return Err(invalid("Stage B SwiGLU column length mismatch"));
        }
        for h in 0..h_len {
            let dst = &mut coeff_rows[c * h_len + h];
            let base = h << low_bits;
            let take = padded_rows.saturating_sub(base).min(phys_cols);
            dst[..take].copy_from_slice(&col[base..base + take]);
        }
    }
    let depth = wit_levels[0].log_cols + wit_levels[0].blowup_bits;
    let fft = CircleFftPlan::new(depth).map_err(VerifyError::from)?;
    let domain = fft.domain_size();
    let mut encoded_columns: Vec<Vec<M31>> =
        (0..domain).map(|_| vec![M31::ZERO; phys_rows]).collect();
    // phys_rows = 16 * h_len is ALWAYS a multiple of 8 -> full SIMD batch8 Circle-FFT!
    let mut batch = vec![M31::ZERO; 8 * domain];
    let mut row_idx = 0usize;
    while row_idx + 8 <= phys_rows {
        batch.fill(M31::ZERO);
        for lane in 0..8 {
            let src = &coeff_rows[row_idx + lane];
            batch[lane * domain..lane * domain + src.len()].copy_from_slice(src);
        }
        fft.forward_eval_m31_batch8(&mut batch)
            .map_err(VerifyError::from)?;
        for (col_i, dst_col) in encoded_columns.iter_mut().enumerate() {
            for lane in 0..8 {
                dst_col[row_idx + lane] = batch[lane * domain + col_i];
            }
        }
        row_idx += 8;
    }
    let tree = SaltedMerkleTree512::build(source_id, &encoded_columns, base_salts)
        .map_err(VerifyError::from)?;
    Ok(WitnessCommitment {
        coeff_rows,
        tree,
        encoded_columns,
    })
}

fn init_swiglu_transcript(
    a_commit: &StageBVerifiedCommitment,
    b_commit: &StageBVerifiedCommitment,
    wit_root_z: &[u8; 64],
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-swiglu-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_u64(b"swiglu-live-rows", a_commit.live_rows as u64)?;
    tr.absorb_u64(b"swiglu-a-y-col", a_commit.y_col_index as u64)?;
    tr.absorb_u64(b"swiglu-b-y-col", b_commit.y_col_index as u64)?;
    tr.absorb_u64(b"swiglu-z-y-col", OBRP_Y_COL_INDEX as u64)?;
    tr.absorb_phase1_root(b"swiglu-a-witness-root", &a_commit.wit_root)?;
    tr.absorb_phase1_root(b"swiglu-b-witness-root", &b_commit.wit_root)?;
    tr.absorb_phase1_root(b"swiglu-z-witness-root", wit_root_z)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_input_opening_transcript(
    domain: &'static [u8],
    target_root: &[u8; 64],
    target_y_col_index: usize,
    other_root: &[u8; 64],
    wit_root_z: &[u8; 64],
    lut_mu_root: &[u8; 64],
    r_dec_low: &[F],
    val_at_r_dec: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(domain);
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_u64(b"swiglu-target-y-col", target_y_col_index as u64)?;
    tr.absorb_phase1_root(b"swiglu-target-witness-root", target_root)?;
    tr.absorb_digest(b"swiglu-other-witness-root", other_root)?;
    tr.absorb_digest(b"swiglu-z-witness-root", wit_root_z)?;
    tr.absorb_digest(b"swiglu-lut-mu-root", lut_mu_root)?;
    let mut bytes = Vec::with_capacity((r_dec_low.len() + 1) * F::WIRE_BYTES);
    for &c in r_dec_low {
        c.write_le_bytes(&mut bytes);
    }
    val_at_r_dec.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"swiglu-in-eval-statement", &bytes)?;
    Ok(tr)
}

#[cfg(feature = "proving")]
fn eval_cols_at_point(cols: &[Vec<M31>; OBRP_NUM_COLS], point_lsb: &[F]) -> [F; OBRP_NUM_COLS] {
    let eq = build_eq_table_lsb(point_lsb);
    let mut out = [F::ZERO; OBRP_NUM_COLS];
    for (dst, col) in out.iter_mut().zip(cols.iter()) {
        let mut acc = F::ZERO;
        for (&v, &e) in col.iter().zip(&eq) {
            if v != M31::ZERO {
                acc += e.scale_m31(v);
            }
        }
        *dst = acc;
    }
    out
}

#[cfg(feature = "proving")]
fn eval_col_at_point(col: &[M31], point_lsb: &[F]) -> F {
    let eq = build_eq_table_lsb(point_lsb);
    let mut acc = F::ZERO;
    for (&v, &e) in col.iter().zip(&eq) {
        if v != M31::ZERO {
            acc += e.scale_m31(v);
        }
    }
    acc
}

fn absorb_swiglu_evals(
    tr: &mut Transcript512,
    a_at_r_dec: F,
    b_at_r_dec: F,
    z_cols_at_z: &[F; OBRP_NUM_COLS],
    z_cols_at_dec: &[F; OBRP_NUM_COLS],
    z_cols_at_exp: &[F; OBRP_NUM_COLS],
    z_cols_at_r16: &[F; OBRP_NUM_COLS],
) -> Result<(), OboroError> {
    let mut bytes = Vec::with_capacity((2 + 4 * OBRP_NUM_COLS) * F::WIRE_BYTES);
    a_at_r_dec.write_le_bytes(&mut bytes);
    b_at_r_dec.write_le_bytes(&mut bytes);
    for arr in [z_cols_at_z, z_cols_at_dec, z_cols_at_exp, z_cols_at_r16] {
        for &v in arr {
            v.write_le_bytes(&mut bytes);
        }
    }
    tr.absorb_bytes(b"swiglu-claimed-evals", &bytes)?;
    Ok(())
}

#[cfg(feature = "proving")]
type ZerocheckOutput = (Vec<CompactQuarticRound>, Vec<F>, [F; OBRP_NUM_COLS]);

#[cfg(feature = "proving")]
fn prove_swiglu_zerocheck(
    tr: &mut Transcript512,
    cols: &[Vec<M31>; OBRP_NUM_COLS],
    r_z: &[F],
    lam: &[F; 11],
) -> Result<ZerocheckOutput, OboroError> {
    let n = r_z.len();
    let padded_rows = 1usize << n;
    let mut eq_tbl = build_eq_table_lsb(r_z);
    let mut cur: Vec<[F; OBRP_NUM_COLS]> = (0..padded_rows)
        .map(|i| {
            let mut row = [F::ZERO; OBRP_NUM_COLS];
            for c in 0..OBRP_NUM_COLS {
                row[c] = F::from_m31(cols[c][i]);
            }
            row
        })
        .collect();
    let mut claim = F::ZERO;
    let mut rounds = Vec::with_capacity(n);
    let mut r_end = Vec::with_capacity(n);

    for _ in 0..n {
        let mut m0234 = [F::ZERO; 4];
        for (eq_p, row_p) in eq_tbl.chunks_exact(2).zip(cur.chunks_exact(2)) {
            let eq_v = interp0234(eq_p[0], eq_p[1]);
            let mut col_v = [[F::ZERO; 4]; OBRP_NUM_COLS];
            for c in 0..OBRP_NUM_COLS {
                col_v[c] = interp0234(row_p[0][c], row_p[1][c]);
            }
            for t in 0..4 {
                let mut pt = [F::ZERO; OBRP_NUM_COLS];
                for c in 0..OBRP_NUM_COLS {
                    pt[c] = col_v[c][t];
                }
                m0234[t] += eq_v[t] * eval_swiglu_constraints(&pt, lam);
            }
        }
        let full = [m0234[0], claim - m0234[0], m0234[1], m0234[2], m0234[3]];
        let compact = CompactQuarticRound::from_full_checked(full, claim)?;
        tr.absorb_bytes(b"swiglu-zero-quartic", &scalars_bytes(full))?;
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-zero-coord")?;
        claim = eval_quartic(full, r);
        rounds.push(compact);
        r_end.push(r);
        fold_ext_lsb(&mut eq_tbl, r);
        let half = cur.len() / 2;
        for j in 0..half {
            let a = cur[2 * j];
            let b = cur[2 * j + 1];
            let mut folded = [F::ZERO; OBRP_NUM_COLS];
            for c in 0..OBRP_NUM_COLS {
                folded[c] = a[c] + (b[c] - a[c]) * r;
            }
            cur[j] = folded;
        }
        cur.truncate(half);
    }

    let z_cols_at_z = cur[0];
    let expected = eq_tbl[0] * eval_swiglu_constraints(&z_cols_at_z, lam);
    if expected != claim {
        return Err(invalid(
            "Stage B SwiGLU zerocheck terminal evaluation mismatch",
        ));
    }
    Ok((rounds, r_end, z_cols_at_z))
}

fn verify_swiglu_zerocheck(
    tr: &mut Transcript512,
    r_z: &[F],
    lam: &[F; 11],
    rounds: &[CompactQuarticRound],
    z_cols_at_z: &[F; OBRP_NUM_COLS],
) -> Result<Vec<F>, OboroError> {
    let n = r_z.len();
    if rounds.len() != n {
        return Err(invalid("Stage B SwiGLU zerocheck round count mismatch"));
    }
    let mut claim = F::ZERO;
    let mut r_end = Vec::with_capacity(n);
    for &compact in rounds {
        let full = compact.to_full(claim);
        tr.absorb_bytes(b"swiglu-zero-quartic", &scalars_bytes(full))?;
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-zero-coord")?;
        claim = eval_quartic(full, r);
        r_end.push(r);
    }
    let expected = eval_eq_point(r_z, &r_end) * eval_swiglu_constraints(z_cols_at_z, lam);
    if expected != claim {
        return Err(invalid("Stage B SwiGLU zerocheck terminal claim failed"));
    }
    Ok(r_end)
}

#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
fn prove_swiglu_fold_sumcheck(
    tr: &mut Transcript512,
    cols: &[Vec<M31>; OBRP_NUM_COLS],
    r_z_end: &[F],
    r_dec_low: &[F],
    r_exp: &[F],
    r_r16_low: &[F],
    beta_col: F,
    beta_pt: F,
    initial_claim: F,
) -> Result<(Vec<CompactQuadRound>, Vec<F>, F), OboroError> {
    let n = r_z_end.len();
    let padded_rows = 1usize << n;
    let col_pows = powers(beta_col, OBRP_NUM_COLS);
    let mut w_comb = vec![F::ZERO; padded_rows];
    for (col, &cp) in cols.iter().zip(&col_pows) {
        for (dst, &v) in w_comb.iter_mut().zip(col.iter()) {
            if v != M31::ZERO {
                *dst += cp.scale_m31(v);
            }
        }
    }
    let eq_z = build_eq_table_lsb(r_z_end);
    let eq_dec = build_eq_table_lsb(r_dec_low);
    let eq_exp = build_eq_table_lsb(r_exp);
    let eq_r16 = build_eq_table_lsb(r_r16_low);
    let bp2 = beta_pt * beta_pt;
    let bp3 = bp2 * beta_pt;
    let mut q_comb: Vec<F> = (0..padded_rows)
        .map(|i| eq_z[i] + beta_pt * eq_dec[i] + bp2 * eq_exp[i] + bp3 * eq_r16[i])
        .collect();

    let mut claim = initial_claim;
    let mut rounds = Vec::with_capacity(n);
    let mut r_open = Vec::with_capacity(n);

    for _ in 0..n {
        let mut m02 = [F::ZERO; 2];
        for (wp, qp) in w_comb.chunks_exact(2).zip(q_comb.chunks_exact(2)) {
            let wv = interp02(wp[0], wp[1]);
            let qv = interp02(qp[0], qp[1]);
            m02[0] += wv[0] * qv[0];
            m02[1] += wv[1] * qv[1];
        }
        let full = [m02[0], claim - m02[0], m02[1]];
        let compact = CompactQuadRound::from_full_checked(full, claim)?;
        tr.absorb_bytes(b"swiglu-fold-quad", &scalars_bytes(full))?;
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-coord")?;
        claim = eval_quad(full, r);
        rounds.push(compact);
        r_open.push(r);
        fold_ext_lsb(&mut w_comb, r);
        fold_ext_lsb(&mut q_comb, r);
    }

    if w_comb[0] * q_comb[0] != claim {
        return Err(invalid("Stage B SwiGLU fold sumcheck terminal mismatch"));
    }
    Ok((rounds, r_open, w_comb[0]))
}

#[allow(clippy::too_many_arguments)]
fn verify_swiglu_fold_sumcheck(
    tr: &mut Transcript512,
    r_z_end: &[F],
    r_dec_low: &[F],
    r_exp: &[F],
    r_r16_low: &[F],
    beta_pt: F,
    initial_claim: F,
    rounds: &[CompactQuadRound],
) -> Result<(Vec<F>, F), OboroError> {
    let n = r_z_end.len();
    if rounds.len() != n {
        return Err(invalid("Stage B SwiGLU fold sumcheck round count mismatch"));
    }
    let mut claim = initial_claim;
    let mut r_open = Vec::with_capacity(n);
    for &compact in rounds {
        let full = compact.to_full(claim);
        tr.absorb_bytes(b"swiglu-fold-quad", &scalars_bytes(full))?;
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-coord")?;
        claim = eval_quad(full, r);
        r_open.push(r);
    }
    let bp2 = beta_pt * beta_pt;
    let bp3 = bp2 * beta_pt;
    let q_at_r_open = eval_eq_point(r_z_end, &r_open)
        + beta_pt * eval_eq_point(r_dec_low, &r_open)
        + bp2 * eval_eq_point(r_exp, &r_open)
        + bp3 * eval_eq_point(r_r16_low, &r_open);
    let inv_q = q_at_r_open
        .inv()
        .ok_or_else(|| invalid("Stage B SwiGLU fold query weight vanished"))?;
    Ok((r_open, claim * inv_q))
}

fn dot_col_pows(col_pows: &[F], evals: &[F; OBRP_NUM_COLS]) -> F {
    col_pows
        .iter()
        .zip(evals.iter())
        .fold(F::ZERO, |acc, (&cp, &v)| acc + cp * v)
}

/// Encodes `OBRP` v1 canonical compact fail-closed wire envelope.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrp_v1(
    flags: RegimeFlags,
    live_rows: usize,
    wit_root_z: &[u8; 64],
    lut_mu_root: &[u8; 64],
    dec_mu: &[(u16, u32)],
    exp_mu: &[(u16, u32)],
    r16_mu: &[(u16, u32)],
    dec_gkr: &CompactRangeLookupGkrProof,
    exp_gkr: &CompactRangeLookupGkrProof,
    r16_gkr: &CompactRangeLookupGkrProof,
    zero_rounds: &[CompactQuarticRound],
    a_at_r_dec: F,
    b_at_r_dec: F,
    z_cols_at_z: &[F; OBRP_NUM_COLS],
    z_cols_at_dec: &[F; OBRP_NUM_COLS],
    z_cols_at_exp: &[F; OBRP_NUM_COLS],
    z_cols_at_r16: &[F; OBRP_NUM_COLS],
    fold_rounds: &[CompactQuadRound],
    z_wit_levels: &[LigeritoLevelSpec],
    z_wit_source_ids: &[u32],
    z_wit_l0_layout: CompactL0Layout,
    z_pcs: &PublicRecursiveProof<F>,
    a_wit_levels: &[LigeritoLevelSpec],
    a_wit_source_ids: &[u32],
    a_wit_l0_layout: CompactL0Layout,
    a_pcs: &PublicRecursiveProof<F>,
    b_wit_levels: &[LigeritoLevelSpec],
    b_wit_source_ids: &[u32],
    b_wit_l0_layout: CompactL0Layout,
    b_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    if live_rows == 0 || live_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("OBRP live_rows out of range"));
    }
    let padded_rows = live_rows.next_power_of_two();
    let n = padded_rows.ilog2() as usize;
    if zero_rounds.len() != n || fold_rounds.len() != n {
        return Err(invalid(
            "OBRP sumcheck round count differs from log2(padded_rows)",
        ));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![flags.bits(), 0, 0, 0];
    payload.extend_from_slice(&(live_rows as u32).to_le_bytes());
    payload.extend_from_slice(wit_root_z);
    payload.extend_from_slice(lut_mu_root);

    encode_mu_sparse_compact_into(
        dec_mu,
        BF16_MAG_TABLE_LEN,
        (2 * padded_rows) as u64,
        cap,
        &mut payload,
    )?;
    encode_mu_sparse_compact_into(exp_mu, EXP_TABLE_LEN, padded_rows as u64, cap, &mut payload)?;
    encode_mu_sparse_compact_into(
        r16_mu,
        RANGE16_TABLE_LEN,
        (8 * padded_rows) as u64,
        cap,
        &mut payload,
    )?;

    dec_gkr.write_packed31(&mut payload)?;
    exp_gkr.write_packed31(&mut payload)?;
    r16_gkr.write_packed31(&mut payload)?;

    payload.push(n as u8);
    for &round in zero_rounds {
        round.write_packed31(&mut payload);
    }
    write_ext16_packed31(a_at_r_dec, &mut payload);
    write_ext16_packed31(b_at_r_dec, &mut payload);
    for arr in [z_cols_at_z, z_cols_at_dec, z_cols_at_exp, z_cols_at_r16] {
        for &v in arr {
            write_ext16_packed31(v, &mut payload);
        }
    }
    for &round in fold_rounds {
        round.write_packed31(&mut payload);
    }

    for (pcs, levels, source_ids, layout) in [
        (z_pcs, z_wit_levels, z_wit_source_ids, z_wit_l0_layout),
        (a_pcs, a_wit_levels, a_wit_source_ids, a_wit_l0_layout),
        (b_pcs, b_wit_levels, b_wit_source_ids, b_wit_l0_layout),
    ] {
        check_size(HEADER_BYTES + payload.len() + 4, cap)?;
        let len_at = payload.len();
        payload.extend_from_slice(&0u32.to_le_bytes());
        let start = payload.len();
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES - payload.len(),
            ..*limits
        };
        pcs.encode_compact_into(
            levels,
            source_ids,
            SourceKind::M31,
            Some(layout),
            &nested,
            &mut payload,
        )?;
        let pcs_len = payload.len() - start;
        payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());
    }

    let mut frame = begin_frame(OBRP_MAGIC, 1, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRP` v1 frame fail-closed.
pub fn decode_obrp_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<DecodedObrpV1<'a>, OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRP_MAGIC, 1, cap)?;
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    for &b in cur.read_exact(3)? {
        if b != 0 {
            return Err(invalid("OBRP reserved body padding bytes must be zero"));
        }
    }
    let live_rows = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("OBRP live_rows out of range"));
    }
    let padded_rows = live_rows.next_power_of_two();
    let expected_n = padded_rows.ilog2() as usize;
    let wit_root_z = cur.read_digest512()?;
    let lut_mu_root = cur.read_digest512()?;

    let dec_mu = read_mu_sparse_compact(&mut cur, BF16_MAG_TABLE_LEN, (2 * padded_rows) as u64)?;
    let exp_mu = read_mu_sparse_compact(&mut cur, EXP_TABLE_LEN, padded_rows as u64)?;
    let r16_mu = read_mu_sparse_compact(&mut cur, RANGE16_TABLE_LEN, (8 * padded_rows) as u64)?;
    if dec_mu.is_empty() || exp_mu.is_empty() || r16_mu.is_empty() {
        return Err(invalid("OBRP lookup multiplicity table cannot be empty"));
    }

    let dec_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    let exp_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    let r16_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    if dec_gkr.layers.len() != expected_n + 1
        || exp_gkr.layers.len() != expected_n
        || r16_gkr.layers.len() != expected_n + 3
    {
        return Err(invalid(
            "OBRP GKR layer depth disagrees with log2(padded_rows)",
        ));
    }

    let n = usize::from(cur.read_u8()?);
    if n != expected_n {
        return Err(invalid(
            "OBRP sumcheck variable count disagrees with log2(padded_rows)",
        ));
    }
    let needed_algebraic = n * CompactQuarticRound::PACKED_BYTES
        + (2 + 4 * OBRP_NUM_COLS) * EXT16_PACKED_BYTES
        + n * CompactQuadRound::PACKED_BYTES
        + 12;
    if cur.remaining() < needed_algebraic {
        return Err(invalid("OBRP truncated algebraic proof payload"));
    }
    let mut zero_rounds = Vec::with_capacity(n);
    for _ in 0..n {
        zero_rounds.push(CompactQuarticRound::read_packed31(&mut cur)?);
    }
    let a_at_r_dec = read_ext16_packed31(&mut cur)?;
    let b_at_r_dec = read_ext16_packed31(&mut cur)?;
    let read_cols = |c: &mut WireCursor<'_>| -> Result<[F; OBRP_NUM_COLS], OboroError> {
        let mut out = [F::ZERO; OBRP_NUM_COLS];
        for slot in &mut out {
            *slot = read_ext16_packed31(c)?;
        }
        Ok(out)
    };
    let z_cols_at_z = read_cols(&mut cur)?;
    let z_cols_at_dec = read_cols(&mut cur)?;
    let z_cols_at_exp = read_cols(&mut cur)?;
    let z_cols_at_r16 = read_cols(&mut cur)?;

    let mut fold_rounds = Vec::with_capacity(n);
    for _ in 0..n {
        fold_rounds.push(CompactQuadRound::read_packed31(&mut cur)?);
    }

    let z_pcs_len = cur.read_u32()? as usize;
    if z_pcs_len == 0 || z_pcs_len > cur.remaining() {
        return Err(invalid("OBRP z witness PCS opening length out of bounds"));
    }
    let z_pcs_body = cur.read_exact(z_pcs_len)?;

    let a_pcs_len = cur.read_u32()? as usize;
    if a_pcs_len == 0 || a_pcs_len > cur.remaining() {
        return Err(invalid("OBRP a witness PCS opening length out of bounds"));
    }
    let a_pcs_body = cur.read_exact(a_pcs_len)?;

    let b_pcs_len = cur.read_u32()? as usize;
    if b_pcs_len == 0 || b_pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRP b witness PCS opening length mismatch or trailing bytes",
        ));
    }
    let b_pcs_body = cur.read_exact(b_pcs_len)?;
    cur.ensure_empty(None)?;

    Ok(DecodedObrpV1 {
        flags,
        live_rows,
        wit_root_z,
        lut_mu_root,
        dec_mu,
        exp_mu,
        r16_mu,
        dec_gkr,
        exp_gkr,
        r16_gkr,
        zero_rounds,
        a_at_r_dec,
        b_at_r_dec,
        z_cols_at_z,
        z_cols_at_dec,
        z_cols_at_exp,
        z_cols_at_r16,
        fold_rounds,
        z_pcs_body,
        a_pcs_body,
        b_pcs_body,
    })
}

#[cfg(feature = "proving")]
fn open_single_column_witness(
    tr: &mut Transcript512,
    state: &StageBCommittedLayerState,
    r_pt: &[F],
    val: F,
    successor_salts: Vec<Vec<[u8; 64]>>,
    limits: &WireLimits,
) -> Result<(CompactL0Layout, PublicRecursiveProof<F>), OboroError> {
    let padded_rows = state.commitment.padded_rows;
    let num_cols = state.commitment.y_col_index + 1;
    let l0_layout = witness_compact_l0_layout(num_cols, padded_rows, &state.wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        &state.wit_levels,
        &state.wit_source_ids,
        SourceKind::M31,
        Some(l0_layout),
        limits,
    )?;
    let (row_w, col_w) = single_column_pcs_weights(
        num_cols,
        state.commitment.y_col_index,
        padded_rows,
        r_pt,
        &state.wit_levels,
    )?;
    let phys_cols = 1usize << state.wit_levels[0].log_cols;
    let mut folded = vec![F::ZERO; phys_cols];
    for (row, &rw) in state.wit_commit.coeff_rows.iter().zip(&row_w) {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
    let claim = PublicRecursiveClaim {
        levels: &state.wit_levels,
        source_ids: &state.wit_source_ids,
        source_kind: SourceKind::M31,
        root: state.commitment.wit_root,
        row_weights: &row_w,
        running_weights: &col_w,
        value: val,
    };
    let pcs = claim.open(
        tr,
        &folded,
        &state.wit_commit.tree,
        &state.wit_commit.encoded_columns,
        successor_salts,
    )?;
    Ok((l0_layout, pcs))
}

/// Proves a Stage B committed BF16 elementwise product `Z[i] = R_CR(A[i] * B[i])` directly
/// between `a_state` (e.g., `SiLU(Gate)`) and `b_state` (e.g., `Up`), returning both the compact
/// `OBRP` v1 receipt and the new [`StageBCommittedLayerState`] (`wit_root_z`, `y_col_index = 15`)
/// directly consumable by downstream `Down` projection (`OBRL`) with ZERO hidden `OBRY` frames!
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_swiglu_product(
    a_state: &StageBCommittedLayerState,
    b_state: &StageBCommittedLayerState,
    a_wit_successor_salts: Vec<Vec<[u8; 64]>>,
    b_wit_successor_salts: Vec<Vec<[u8; 64]>>,
    z_wit_levels: &[LigeritoLevelSpec],
    z_wit_source_ids: &[u32],
    z_wit_base_salts: Vec<[u8; 64]>,
    z_wit_successor_salts: Vec<Vec<[u8; 64]>>,
    limits: &WireLimits,
) -> Result<(StageBSwigluReceipt, StageBCommittedLayerState), OboroError> {
    verify_swiglu_integer_spans()?;
    let live_rows = a_state.commitment.live_rows;
    let padded_rows = a_state.commitment.padded_rows;
    if b_state.commitment.live_rows != live_rows
        || b_state.commitment.padded_rows != padded_rows
        || a_state.rows != b_state.rows
        || a_state.positions != b_state.positions
        || padded_rows != live_rows.next_power_of_two()
    {
        return Err(invalid(
            "Stage B SwiGLU a_state and b_state dimensions disagree",
        ));
    }
    stage_b_swiglu_interactive_error(
        live_rows,
        &a_state.wit_levels,
        &b_state.wit_levels,
        z_wit_levels,
    )?;
    validate_recursive_geometry::<F>(
        &a_state.wit_levels,
        &a_state.wit_source_ids,
        SourceKind::M31,
        limits,
    )?;
    validate_recursive_geometry::<F>(
        &b_state.wit_levels,
        &b_state.wit_source_ids,
        SourceKind::M31,
        limits,
    )?;
    validate_recursive_geometry::<F>(z_wit_levels, z_wit_source_ids, SourceKind::M31, limits)?;

    // Build all 16 committed witness columns and exact sparse lookup multiplicities.
    let mut cols: [Vec<M31>; OBRP_NUM_COLS] = std::array::from_fn(|_| vec![M31::ZERO; padded_rows]);
    let mut dec_counts = vec![0u32; BF16_MAG_TABLE_LEN];
    let mut exp_counts = vec![0u32; EXP_TABLE_LEN];
    let mut r16_counts = vec![0u32; RANGE16_TABLE_LEN];
    let mut dec_mag_a = Vec::with_capacity(padded_rows);
    let mut dec_mag_b = Vec::with_capacity(padded_rows);
    let mut r16_slot_vals = vec![0u16; 8 * padded_rows];

    for i in 0..padded_rows {
        let a_raw = a_state.y_words[i].value();
        let b_raw = b_state.y_words[i].value();
        if a_raw > u32::from(u16::MAX) || b_raw > u32::from(u16::MAX) {
            return Err(invalid("Stage B SwiGLU input word outside u16 range"));
        }
        let a_w = a_raw as u16;
        let b_w = b_raw as u16;
        if i >= live_rows && (a_w != 0 || b_w != 0) {
            return Err(invalid("Stage B SwiGLU padded input row must be zero"));
        }
        let row = build_swiglu_row(a_w, b_w)?;
        for c in 0..OBRP_NUM_COLS {
            cols[c][i] = row.cols[c];
        }
        dec_counts[usize::from(row.mag_a)] += 1;
        dec_counts[usize::from(row.mag_b)] += 1;
        exp_counts[usize::from(row.exp_key)] += 1;
        dec_mag_a.push(row.mag_a);
        dec_mag_b.push(row.mag_b);
        for (slot, &val) in row.r16_slots.iter().enumerate() {
            r16_counts[usize::from(val)] += 1;
            r16_slot_vals[slot * padded_rows + i] = val;
        }
    }

    let collect_sparse = |counts: &[u32]| -> Vec<(u16, u32)> {
        counts
            .iter()
            .enumerate()
            .filter_map(|(k, &c)| (c > 0).then_some((k as u16, c)))
            .collect()
    };
    let dec_mu = collect_sparse(&dec_counts);
    let exp_mu = collect_sparse(&exp_counts);
    let r16_mu = collect_sparse(&r16_counts);
    let lut_mu_root = hash_swiglu_lut_mu(live_rows, &dec_mu, &exp_mu, &r16_mu);

    let z_wit_l0_layout = witness_compact_l0_layout(OBRP_NUM_COLS, padded_rows, z_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        z_wit_levels,
        z_wit_source_ids,
        SourceKind::M31,
        Some(z_wit_l0_layout),
        limits,
    )?;
    let z_commit = commit_swiglu_witness_matrix(
        &cols,
        padded_rows,
        z_wit_levels,
        z_wit_source_ids[0],
        z_wit_base_salts,
    )?;
    let wit_root_z = z_commit.tree.root();

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B SwiGLU public flags");
    let mut tr =
        init_swiglu_transcript(&a_state.commitment, &b_state.commitment, &wit_root_z, flags)?;
    tr.begin_lookup_phase(&lut_mu_root, 0)?;

    let gamma_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-gamma")?;
    let alpha_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-alpha")?;
    let gamma_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-gamma")?;
    let alpha_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-alpha")?;
    let alpha_r16: F = tr.squeeze_lookup_challenge(b"swiglu-r16-alpha")?;

    let n = padded_rows.ilog2() as usize;
    let mut r_z = Vec::with_capacity(n);
    for _ in 0..n {
        r_z.push(tr.squeeze_lookup_challenge(b"swiglu-zero-rz")?);
    }
    let lambda: F = tr.squeeze_lookup_challenge(b"swiglu-zero-lambda")?;
    let lam_vec = powers(lambda, 11);
    let lam: [F; 11] = lam_vec.try_into().expect("11 powers");

    // Pre-check pole-freeness for all three lookup tables.
    let _dec_rhs = eval_dec_rhs_sum(padded_rows, &dec_mu, gamma_d, alpha_d)?;
    let _exp_rhs = eval_exp_rhs_sum(padded_rows, &exp_mu, gamma_e, alpha_e)?;
    let _r16_rhs = eval_r16_rhs_sum(padded_rows, &r16_mu, alpha_r16)?;

    // 1. T_dec_mag GKR (2 * padded_rows leaves: [0..P) = a_tuple, [P..2P) = b_tuple).
    let gd2 = gamma_d * gamma_d;
    let mut dec_denoms = Vec::with_capacity(2 * padded_rows);
    for i in 0..padded_rows {
        let t_a = F::from_m31(M31::new(u32::from(dec_mag_a[i])))
            + gamma_d.scale_m31(cols[COL_NORM_SIG_A][i])
            + gd2.scale_m31(cols[COL_EB_SENT_A][i]);
        dec_denoms.push(alpha_d - t_a);
    }
    for i in 0..padded_rows {
        let t_b = F::from_m31(M31::new(u32::from(dec_mag_b[i])))
            + gamma_d.scale_m31(cols[COL_NORM_SIG_B][i])
            + gd2.scale_m31(cols[COL_EB_SENT_B][i]);
        dec_denoms.push(alpha_d - t_b);
    }
    let (dec_gkr, r_dec) = prove_unit_fraction_tree(&mut tr, b"swiglu-dec-gkr-root", &dec_denoms)?;
    let r_dec_low = &r_dec[..n];

    // 2. T_exp GKR (padded_rows leaves).
    let ge2 = gamma_e * gamma_e;
    let ge3 = ge2 * gamma_e;
    let ge4 = ge3 * gamma_e;
    let mut exp_denoms = Vec::with_capacity(padded_rows);
    for i in 0..padded_rows {
        let e_sum = F::from_m31(cols[COL_EB_SENT_A][i]) + F::from_m31(cols[COL_EB_SENT_B][i]);
        let t_e = e_sum
            + gamma_e.scale_m31(cols[COL_TOP_BIT][i])
            + ge2.scale_m31(cols[COL_IS_ACTIVE][i])
            + ge3.scale_m31(cols[COL_RE][i])
            + ge4.scale_m31(cols[COL_SH_HALF][i]);
        exp_denoms.push(alpha_e - t_e);
    }
    let (exp_gkr, r_exp) = prove_unit_fraction_tree(&mut tr, b"swiglu-exp-gkr-root", &exp_denoms)?;

    // 3. range_16 GKR (8 * padded_rows leaves, slot-major).
    let r16_denoms: Vec<F> = r16_slot_vals
        .iter()
        .map(|&v| alpha_r16 - F::from_m31(M31::new(u32::from(v))))
        .collect();
    let (r16_gkr, r_r16) = prove_unit_fraction_tree(&mut tr, b"swiglu-r16-gkr-root", &r16_denoms)?;
    let r_r16_low = &r_r16[..n];

    // 4. Degree-4 algebraic zerocheck over 0..padded_rows.
    let (zero_rounds, r_z_end, z_cols_at_z) = prove_swiglu_zerocheck(&mut tr, &cols, &r_z, &lam)?;

    // 5. Evaluate inputs and witness columns at all lookup points and absorb before folding!
    let a_at_r_dec = eval_col_at_point(&a_state.y_words, r_dec_low);
    let b_at_r_dec = eval_col_at_point(&b_state.y_words, r_dec_low);
    let z_cols_at_dec = eval_cols_at_point(&cols, r_dec_low);
    let z_cols_at_exp = eval_cols_at_point(&cols, &r_exp);
    let z_cols_at_r16 = eval_cols_at_point(&cols, r_r16_low);

    absorb_swiglu_evals(
        &mut tr,
        a_at_r_dec,
        b_at_r_dec,
        &z_cols_at_z,
        &z_cols_at_dec,
        &z_cols_at_exp,
        &z_cols_at_r16,
    )?;

    let beta_col: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-col")?;
    let beta_pt: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-pt")?;
    let col_pows = powers(beta_col, OBRP_NUM_COLS);
    let bp2 = beta_pt * beta_pt;
    let bp3 = bp2 * beta_pt;
    let fold_claim = dot_col_pows(&col_pows, &z_cols_at_z)
        + beta_pt * dot_col_pows(&col_pows, &z_cols_at_dec)
        + bp2 * dot_col_pows(&col_pows, &z_cols_at_exp)
        + bp3 * dot_col_pows(&col_pows, &z_cols_at_r16);

    let (fold_rounds, r_open, w_comb_at_r_open) = prove_swiglu_fold_sumcheck(
        &mut tr, &cols, &r_z_end, r_dec_low, &r_exp, r_r16_low, beta_col, beta_pt, fold_claim,
    )?;

    // 6. Single compact Circle-Ligerito opening of `wit_root_z` directly on `tr`!
    let (z_row_w, z_col_w) = witness_pcs_weights(
        OBRP_NUM_COLS,
        padded_rows,
        &r_open,
        beta_col,
        z_wit_levels,
        z_wit_source_ids,
        limits,
    )?;
    let z_phys_cols = 1usize << z_wit_levels[0].log_cols;
    let mut z_folded = vec![F::ZERO; z_phys_cols];
    for (row, &rw) in z_commit.coeff_rows.iter().zip(&z_row_w) {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in z_folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
    let z_claim = PublicRecursiveClaim {
        levels: z_wit_levels,
        source_ids: z_wit_source_ids,
        source_kind: SourceKind::M31,
        root: wit_root_z,
        row_weights: &z_row_w,
        running_weights: &z_col_w,
        value: w_comb_at_r_open,
    };
    let z_pcs = z_claim.open(
        &mut tr,
        &z_folded,
        &z_commit.tree,
        &z_commit.encoded_columns,
        z_wit_successor_salts,
    )?;

    // 7. Single-column compact Circle-Ligerito openings of `wit_root_a` and `wit_root_b`.
    let mut a_tr = init_input_opening_transcript(
        b"OBORO-stage-b-swiglu-a-opening-ext16-v1",
        &a_state.commitment.wit_root,
        a_state.commitment.y_col_index,
        &b_state.commitment.wit_root,
        &wit_root_z,
        &lut_mu_root,
        r_dec_low,
        a_at_r_dec,
        flags,
    )?;
    let (a_wit_l0_layout, a_pcs) = open_single_column_witness(
        &mut a_tr,
        a_state,
        r_dec_low,
        a_at_r_dec,
        a_wit_successor_salts,
        limits,
    )?;

    let mut b_tr = init_input_opening_transcript(
        b"OBORO-stage-b-swiglu-b-opening-ext16-v1",
        &b_state.commitment.wit_root,
        b_state.commitment.y_col_index,
        &a_state.commitment.wit_root,
        &wit_root_z,
        &lut_mu_root,
        r_dec_low,
        b_at_r_dec,
        flags,
    )?;
    let (b_wit_l0_layout, b_pcs) = open_single_column_witness(
        &mut b_tr,
        b_state,
        r_dec_low,
        b_at_r_dec,
        b_wit_successor_salts,
        limits,
    )?;

    let obrp = encode_obrp_v1(
        flags,
        live_rows,
        &wit_root_z,
        &lut_mu_root,
        &dec_mu,
        &exp_mu,
        &r16_mu,
        &dec_gkr,
        &exp_gkr,
        &r16_gkr,
        &zero_rounds,
        a_at_r_dec,
        b_at_r_dec,
        &z_cols_at_z,
        &z_cols_at_dec,
        &z_cols_at_exp,
        &z_cols_at_r16,
        &fold_rounds,
        z_wit_levels,
        z_wit_source_ids,
        z_wit_l0_layout,
        &z_pcs,
        &a_state.wit_levels,
        &a_state.wit_source_ids,
        a_wit_l0_layout,
        &a_pcs,
        &b_state.wit_levels,
        &b_state.wit_source_ids,
        b_wit_l0_layout,
        &b_pcs,
        limits,
    )?;

    let z_verified = StageBVerifiedCommitment {
        wit_root: wit_root_z,
        pushforward_root: lut_mu_root,
        y_col_index: OBRP_Y_COL_INDEX,
        live_rows,
        padded_rows,
    };
    let z_words = cols[COL_Z_WORD].clone();
    let z_state = StageBCommittedLayerState {
        commitment: z_verified,
        wit_commit: z_commit,
        y_words: z_words,
        rows: a_state.rows,
        positions: a_state.positions,
        wit_levels: z_wit_levels.to_vec(),
        wit_source_ids: z_wit_source_ids.to_vec(),
    };
    Ok((StageBSwigluReceipt { obrp }, z_state))
}

/// Verifies a Stage B committed BF16 elementwise product (`OBRP` v1) directly against
/// `(a_commit, b_commit)` WITHOUT reading any hidden activations or outputs (`0 B` `OBRY`),
/// returning the authenticated [`StageBVerifiedCommitment`] (`wit_root_z`, `y_col_index = 15`)
/// directly consumable by downstream `Down` projection (`OBRL`)!
#[allow(clippy::too_many_arguments)]
pub fn verify_stage_b_swiglu_product(
    a_commit: &StageBVerifiedCommitment,
    a_wit_levels: &[LigeritoLevelSpec],
    a_wit_source_ids: &[u32],
    b_commit: &StageBVerifiedCommitment,
    b_wit_levels: &[LigeritoLevelSpec],
    b_wit_source_ids: &[u32],
    receipt: &StageBSwigluReceipt,
    z_wit_levels: &[LigeritoLevelSpec],
    z_wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<StageBVerifiedCommitment, OboroError> {
    verify_swiglu_integer_spans()?;
    let dec = decode_obrp_v1(&receipt.obrp, limits)?;
    if dec.live_rows != a_commit.live_rows
        || dec.live_rows != b_commit.live_rows
        || a_commit.padded_rows != a_commit.live_rows.next_power_of_two()
        || b_commit.padded_rows != a_commit.padded_rows
    {
        return Err(invalid(
            "OBRP live_rows or padded_rows disagrees with input commitments",
        ));
    }
    let live_rows = a_commit.live_rows;
    let padded_rows = a_commit.padded_rows;
    let n = padded_rows.ilog2() as usize;

    stage_b_swiglu_interactive_error(live_rows, a_wit_levels, b_wit_levels, z_wit_levels)?;
    validate_recursive_geometry::<F>(a_wit_levels, a_wit_source_ids, SourceKind::M31, limits)?;
    validate_recursive_geometry::<F>(b_wit_levels, b_wit_source_ids, SourceKind::M31, limits)?;
    validate_recursive_geometry::<F>(z_wit_levels, z_wit_source_ids, SourceKind::M31, limits)?;

    if hash_swiglu_lut_mu(live_rows, &dec.dec_mu, &dec.exp_mu, &dec.r16_mu) != dec.lut_mu_root {
        return Err(invalid("OBRP lut_mu digest disagrees with lut_mu_root"));
    }

    let mut tr = init_swiglu_transcript(a_commit, b_commit, &dec.wit_root_z, dec.flags)?;
    tr.begin_lookup_phase(&dec.lut_mu_root, 0)?;

    let gamma_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-gamma")?;
    let alpha_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-alpha")?;
    let gamma_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-gamma")?;
    let alpha_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-alpha")?;
    let alpha_r16: F = tr.squeeze_lookup_challenge(b"swiglu-r16-alpha")?;

    let mut r_z = Vec::with_capacity(n);
    for _ in 0..n {
        r_z.push(tr.squeeze_lookup_challenge(b"swiglu-zero-rz")?);
    }
    let lambda: F = tr.squeeze_lookup_challenge(b"swiglu-zero-lambda")?;
    let lam_vec = powers(lambda, 11);
    let lam: [F; 11] = lam_vec.try_into().expect("11 powers");

    // 1. Verify T_dec_mag GKR + leaf check against a_at_r_dec, b_at_r_dec, z_cols_at_dec.
    let dec_rhs = eval_dec_rhs_sum(padded_rows, &dec.dec_mu, gamma_d, alpha_d)?;
    let (r_dec, dec_leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"swiglu-dec-gkr-root",
        2 * padded_rows,
        dec_rhs,
        &dec.dec_gkr,
    )?;
    let r_dec_low = &r_dec[..n];
    let r_side = r_dec[n];
    let gd2 = gamma_d * gamma_d;
    let mag_a_eval = dec.a_at_r_dec - dec.z_cols_at_dec[COL_SIGN_A].scale_m31(M31::new(32_768));
    let mag_b_eval = dec.b_at_r_dec - dec.z_cols_at_dec[COL_SIGN_B].scale_m31(M31::new(32_768));
    let tuple_a_eval = mag_a_eval
        + gamma_d * dec.z_cols_at_dec[COL_NORM_SIG_A]
        + gd2 * dec.z_cols_at_dec[COL_EB_SENT_A];
    let tuple_b_eval = mag_b_eval
        + gamma_d * dec.z_cols_at_dec[COL_NORM_SIG_B]
        + gd2 * dec.z_cols_at_dec[COL_EB_SENT_B];
    let expected_dec_tuple = (F::ONE - r_side) * tuple_a_eval + r_side * tuple_b_eval;
    if dec_leaf.num != F::ONE || dec_leaf.den != alpha_d - expected_dec_tuple {
        return Err(invalid("Stage B SwiGLU T_dec_mag GKR leaf mismatch"));
    }

    // 2. Verify T_exp GKR + leaf check against z_cols_at_exp.
    let exp_rhs = eval_exp_rhs_sum(padded_rows, &dec.exp_mu, gamma_e, alpha_e)?;
    let (r_exp, exp_leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"swiglu-exp-gkr-root",
        padded_rows,
        exp_rhs,
        &dec.exp_gkr,
    )?;
    let ge2 = gamma_e * gamma_e;
    let ge3 = ge2 * gamma_e;
    let ge4 = ge3 * gamma_e;
    let expected_exp_tuple = dec.z_cols_at_exp[COL_EB_SENT_A]
        + dec.z_cols_at_exp[COL_EB_SENT_B]
        + gamma_e * dec.z_cols_at_exp[COL_TOP_BIT]
        + ge2 * dec.z_cols_at_exp[COL_IS_ACTIVE]
        + ge3 * dec.z_cols_at_exp[COL_RE]
        + ge4 * dec.z_cols_at_exp[COL_SH_HALF];
    if exp_leaf.num != F::ONE || exp_leaf.den != alpha_e - expected_exp_tuple {
        return Err(invalid("Stage B SwiGLU T_exp GKR leaf mismatch"));
    }

    // 3. Verify range_16 GKR + leaf check against z_cols_at_r16.
    let r16_rhs = eval_r16_rhs_sum(padded_rows, &dec.r16_mu, alpha_r16)?;
    let (r_r16, r16_leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"swiglu-r16-gkr-root",
        8 * padded_rows,
        r16_rhs,
        &dec.r16_gkr,
    )?;
    let r_r16_low = &r_r16[..n];
    let slot_w = build_eq_table_lsb(&r_r16[n..n + 3]);
    let slot_evals = eval_r16_slots_at_point(&dec.z_cols_at_r16);
    let expected_r16_val = slot_w
        .iter()
        .zip(slot_evals.iter())
        .fold(F::ZERO, |acc, (&w, &v)| acc + w * v);
    if r16_leaf.num != F::ONE || r16_leaf.den != alpha_r16 - expected_r16_val {
        return Err(invalid("Stage B SwiGLU range_16 GKR leaf mismatch"));
    }

    // 4. Verify degree-4 algebraic zerocheck.
    let r_z_end = verify_swiglu_zerocheck(&mut tr, &r_z, &lam, &dec.zero_rounds, &dec.z_cols_at_z)?;

    // 5. Absorb claimed evaluations and verify 4-point quadratic folding sumcheck.
    absorb_swiglu_evals(
        &mut tr,
        dec.a_at_r_dec,
        dec.b_at_r_dec,
        &dec.z_cols_at_z,
        &dec.z_cols_at_dec,
        &dec.z_cols_at_exp,
        &dec.z_cols_at_r16,
    )?;
    let beta_col: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-col")?;
    let beta_pt: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-pt")?;
    let col_pows = powers(beta_col, OBRP_NUM_COLS);
    let bp2 = beta_pt * beta_pt;
    let bp3 = bp2 * beta_pt;
    let fold_claim = dot_col_pows(&col_pows, &dec.z_cols_at_z)
        + beta_pt * dot_col_pows(&col_pows, &dec.z_cols_at_dec)
        + bp2 * dot_col_pows(&col_pows, &dec.z_cols_at_exp)
        + bp3 * dot_col_pows(&col_pows, &dec.z_cols_at_r16);
    let (r_open, w_comb_at_r_open) = verify_swiglu_fold_sumcheck(
        &mut tr,
        &r_z_end,
        r_dec_low,
        &r_exp,
        r_r16_low,
        beta_pt,
        fold_claim,
        &dec.fold_rounds,
    )?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };

    // 6. Verify compact Circle-Ligerito opening of `wit_root_z` on `tr`.
    let z_wit_l0_layout = witness_compact_l0_layout(OBRP_NUM_COLS, padded_rows, z_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        z_wit_levels,
        z_wit_source_ids,
        SourceKind::M31,
        Some(z_wit_l0_layout),
        limits,
    )?;
    let (z_row_w, z_col_w) = witness_pcs_weights(
        OBRP_NUM_COLS,
        padded_rows,
        &r_open,
        beta_col,
        z_wit_levels,
        z_wit_source_ids,
        limits,
    )?;
    let z_claim = PublicRecursiveClaim {
        levels: z_wit_levels,
        source_ids: z_wit_source_ids,
        source_kind: SourceKind::M31,
        root: dec.wit_root_z,
        row_weights: &z_row_w,
        running_weights: &z_col_w,
        value: w_comb_at_r_open,
    };
    z_claim.verify_encoded_compact(&mut tr, dec.z_pcs_body, Some(z_wit_l0_layout), &nested)?;

    // 7. Verify compact single-column opening of `wit_root_a` at `r_dec_low`.
    let a_num_cols = a_commit.y_col_index + 1;
    let a_wit_l0_layout = witness_compact_l0_layout(a_num_cols, padded_rows, a_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        a_wit_levels,
        a_wit_source_ids,
        SourceKind::M31,
        Some(a_wit_l0_layout),
        limits,
    )?;
    let (a_row_w, a_col_w) = single_column_pcs_weights(
        a_num_cols,
        a_commit.y_col_index,
        padded_rows,
        r_dec_low,
        a_wit_levels,
    )?;
    let mut a_tr = init_input_opening_transcript(
        b"OBORO-stage-b-swiglu-a-opening-ext16-v1",
        &a_commit.wit_root,
        a_commit.y_col_index,
        &b_commit.wit_root,
        &dec.wit_root_z,
        &dec.lut_mu_root,
        r_dec_low,
        dec.a_at_r_dec,
        dec.flags,
    )?;
    let a_claim = PublicRecursiveClaim {
        levels: a_wit_levels,
        source_ids: a_wit_source_ids,
        source_kind: SourceKind::M31,
        root: a_commit.wit_root,
        row_weights: &a_row_w,
        running_weights: &a_col_w,
        value: dec.a_at_r_dec,
    };
    a_claim.verify_encoded_compact(&mut a_tr, dec.a_pcs_body, Some(a_wit_l0_layout), &nested)?;

    // 8. Verify compact single-column opening of `wit_root_b` at `r_dec_low`.
    let b_num_cols = b_commit.y_col_index + 1;
    let b_wit_l0_layout = witness_compact_l0_layout(b_num_cols, padded_rows, b_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        b_wit_levels,
        b_wit_source_ids,
        SourceKind::M31,
        Some(b_wit_l0_layout),
        limits,
    )?;
    let (b_row_w, b_col_w) = single_column_pcs_weights(
        b_num_cols,
        b_commit.y_col_index,
        padded_rows,
        r_dec_low,
        b_wit_levels,
    )?;
    let mut b_tr = init_input_opening_transcript(
        b"OBORO-stage-b-swiglu-b-opening-ext16-v1",
        &b_commit.wit_root,
        b_commit.y_col_index,
        &a_commit.wit_root,
        &dec.wit_root_z,
        &dec.lut_mu_root,
        r_dec_low,
        dec.b_at_r_dec,
        dec.flags,
    )?;
    let b_claim = PublicRecursiveClaim {
        levels: b_wit_levels,
        source_ids: b_wit_source_ids,
        source_kind: SourceKind::M31,
        root: b_commit.wit_root,
        row_weights: &b_row_w,
        running_weights: &b_col_w,
        value: dec.b_at_r_dec,
    };
    b_claim.verify_encoded_compact(&mut b_tr, dec.b_pcs_body, Some(b_wit_l0_layout), &nested)?;

    Ok(StageBVerifiedCommitment {
        wit_root: dec.wit_root_z,
        pushforward_root: dec.lut_mu_root,
        y_col_index: OBRP_Y_COL_INDEX,
        live_rows,
        padded_rows,
    })
}

// ===========================================================================
// `OBRP` v2: 3-tile batched uncertified Circle-Ligerito PCS opening (`z, a, b`
// share ONE DP-optimal uncertified `L1..L_k` recursive tail on ONE linear
// `Transcript512`, strictly enforcing `L0CodewordMode::Uncertified`!)
// ===========================================================================

/// Decoded `OBRP` v2 frame components (3-tile batched uncertified witness PCS opening).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedObrpV2<'a> {
    pub flags: RegimeFlags,
    pub live_rows: usize,
    pub wit_root_z: [u8; 64],
    pub lut_mu_root: [u8; 64],
    pub dec_mu: Vec<(u16, u32)>,
    pub exp_mu: Vec<(u16, u32)>,
    pub r16_mu: Vec<(u16, u32)>,
    pub dec_gkr: CompactRangeLookupGkrProof,
    pub exp_gkr: CompactRangeLookupGkrProof,
    pub r16_gkr: CompactRangeLookupGkrProof,
    pub zero_rounds: Vec<CompactQuarticRound>,
    pub a_at_r_dec: F,
    pub b_at_r_dec: F,
    pub z_cols_at_z: [F; OBRP_NUM_COLS],
    pub z_cols_at_dec: [F; OBRP_NUM_COLS],
    pub z_cols_at_exp: [F; OBRP_NUM_COLS],
    pub z_cols_at_r16: [F; OBRP_NUM_COLS],
    pub fold_rounds: Vec<CompactQuadRound>,
    pub tail_levels: Vec<LigeritoLevelSpec>,
    pub tail_source_ids: Vec<u32>,
    pub batched_pcs_body: &'a [u8],
}

/// Builds a strictly **UNCERTIFIED** (`L0CodewordMode::Uncertified`, `e < D/3`, Policy 3)
/// Circle-Ligerito witness PCS schedule for `(num_cols, padded_rows)` pinned to a caller-chosen
/// Level-0 `(shared_log_cols, shared_blowup_bits)` so `OBRU` (`a`), `OBRB`/`OBRC` (`b`), and
/// `OBRP` v2 (`z`) align on identical Level-0 `(log_cols, blowup_bits, q_queries)` while sharing
/// ONE DP-optimal uncertified `L1..L_k` recursive tail.
pub fn aligned_uncertified_witness_pcs_schedule(
    num_cols: usize,
    padded_rows: usize,
    shared_log_cols: u32,
    shared_blowup_bits: u32,
    per_tile_target_bits: u32,
    base_source_id: u32,
) -> Result<(Vec<LigeritoLevelSpec>, Vec<u32>), OboroError> {
    if num_cols == 0 || padded_rows == 0 || !padded_rows.is_power_of_two() {
        return Err(invalid(
            "aligned witness PCS dimensions must be nonzero power-of-two rows",
        ));
    }
    if per_tile_target_bits < 360 {
        return Err(invalid(
            "aligned witness PCS target_bits must be at least 360 (Policy 3 floor)",
        ));
    }
    if !(3..=20).contains(&shared_log_cols) || !(1..=3).contains(&shared_blowup_bits) {
        return Err(invalid(
            "aligned witness PCS L0 log_cols or blowup_bits out of bounds",
        ));
    }
    let depth0 = shared_log_cols
        .checked_add(shared_blowup_bits)
        .filter(|&d| d <= 26)
        .ok_or_else(|| invalid("aligned witness PCS L0 depth exceeds 26"))?;
    let n = padded_rows.ilog2();
    let hi_bits = n.saturating_sub(shared_log_cols);
    let col_bits = num_cols.next_power_of_two().ilog2();
    let r0 = col_bits.saturating_add(hi_bits);
    let max_active_rows = WireLimits::default().max_active_rows as usize;
    if 1usize
        .checked_shl(r0)
        .map_or(true, |rows| rows > max_active_rows)
    {
        return Err(invalid(
            "aligned witness PCS L0 physical row count exceeds WireLimits",
        ));
    }
    let level_target = per_tile_target_bits.saturating_add(4);
    let q0 = PcsQuerySchedule::policy3_queries_for_mode(
        1usize << shared_log_cols,
        1usize << depth0,
        level_target,
        L0CodewordMode::Uncertified,
    )
    .map_err(VerifyError::from)?;
    if q0 > MAX_OPENINGS {
        return Err(invalid(
            "aligned witness PCS L0 q_queries exceeds MAX_OPENINGS",
        ));
    }
    let l0 = LigeritoLevelSpec {
        level: 0,
        log_rows: r0,
        log_cols: shared_log_cols,
        blowup_bits: shared_blowup_bits,
        q_queries: q0,
        cap_depth: optimal_q44_cap_depth(depth0),
    };
    let tail = optimal_recursive_tail_schedule::<F>(shared_log_cols, 3, level_target)
        .map_err(VerifyError::from)?;
    let mut levels = Vec::with_capacity(1 + tail.len());
    levels.push(l0);
    levels.extend(tail);
    let check = RecursivePcsSchedule {
        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
        target_bits: per_tile_target_bits,
        levels: levels.clone(),
    };
    check.validate::<F>().map_err(VerifyError::from)?;
    let source_ids = (0..levels.len())
        .map(|i| base_source_id.wrapping_add(i as u32))
        .collect();
    Ok((levels, source_ids))
}

fn expected_obrp_v2_l0_bytes(num_cols: usize, h_len: usize, depth: u32, q: usize) -> f64 {
    let n = (1u64 << depth) as f64;
    let leaves = n * (1.0 - (1.0 - 1.0 / n).powi(q as i32));
    let cd = optimal_q44_cap_depth(depth);
    let mut siblings = 0.0;
    for h in 0..(depth - cd) {
        let s = (1u64 << h) as f64;
        let p0 = (1.0 - s / n).powi(q as i32);
        let p00 = (1.0 - (2.0 * s) / n).powi(q as i32);
        siblings += ((1u64 << (depth - h)) as f64) * (p0 - p00);
    }
    let col_bytes = (num_cols * h_len * 31).div_ceil(8);
    leaves * (col_bytes + 64) as f64 + siblings * 64.0 + ((1usize << cd) * 64) as f64
}

fn expected_obrp_v2_tail_bytes(tail: &[LigeritoLevelSpec]) -> f64 {
    let mut total = 0.0;
    for l in tail {
        let depth = l.log_cols + l.blowup_bits;
        let n = (1u64 << depth) as f64;
        let q = l.q_queries as i32;
        let leaves = n * (1.0 - (1.0 - 1.0 / n).powi(q));
        let cd = l.cap_depth;
        let mut siblings = 0.0;
        for h in 0..(depth - cd) {
            let s = (1u64 << h) as f64;
            let p0 = (1.0 - s / n).powi(q);
            let p00 = (1.0 - (2.0 * s) / n).powi(q);
            siblings += ((1u64 << (depth - h)) as f64) * (p0 - p00);
        }
        let col_bytes = ((1usize << l.log_rows) * 16 * 31).div_ceil(8);
        total += leaves * (col_bytes + 64) as f64
            + siblings * 64.0
            + ((1usize << cd) * 64) as f64
            + 64.0
            + (l.log_rows as usize * 124) as f64;
    }
    if let Some(last) = tail.last() {
        total += ((1usize << last.log_cols) * EXT16_PACKED_BYTES) as f64;
    }
    total
}

/// Selects the minimum-expected-byte shared Level-0 `(log_cols, blowup_bits)` and DP-optimal
/// uncertified `L1..L_k` tail for `OBRP` v2 across `[z (16 cols), a (a_num_cols), b (b_num_cols)]`,
/// enforcing unconditional Policy 3 (`L0CodewordMode::Uncertified`, `<= 2^-360`).
pub fn optimal_swiglu_v2_l0_params(
    padded_rows: usize,
    a_num_cols: usize,
    b_num_cols: usize,
    max_l0_log_cols: u32,
    max_l0_blowup_bits: u32,
    per_tile_target_bits: u32,
) -> Result<(u32, u32, Vec<LigeritoLevelSpec>), OboroError> {
    if padded_rows == 0
        || !padded_rows.is_power_of_two()
        || padded_rows > MAX_OBRP_PADDED_ROWS
        || a_num_cols == 0
        || b_num_cols == 0
        || per_tile_target_bits < 360
        || !(3..=20).contains(&max_l0_log_cols)
        || !(1..=3).contains(&max_l0_blowup_bits)
    {
        return Err(invalid("invalid OBRP v2 optimizer parameters"));
    }
    let n = padded_rows.ilog2();
    let max_active_rows = WireLimits::default().max_active_rows as usize;
    let level_target = per_tile_target_bits.saturating_add(4);
    let c0_lo = n.saturating_sub(6).clamp(3, max_l0_log_cols);
    let c0_hi = n.min(max_l0_log_cols).max(3);
    let mut best: Option<(f64, u32, u32, Vec<LigeritoLevelSpec>)> = None;

    for c0 in c0_lo..=c0_hi {
        let hi_bits = n.saturating_sub(c0);
        let h_len = 1usize << hi_bits;
        let max_col_bits = OBRP_NUM_COLS
            .max(a_num_cols)
            .max(b_num_cols)
            .next_power_of_two()
            .ilog2();
        if 1usize
            .checked_shl(max_col_bits.saturating_add(hi_bits))
            .map_or(true, |rows| rows > max_active_rows)
        {
            continue;
        }
        let Ok(tail) = optimal_recursive_tail_schedule::<F>(c0, 3, level_target) else {
            continue;
        };
        let tail_bytes = expected_obrp_v2_tail_bytes(&tail);
        for b0 in 1..=max_l0_blowup_bits {
            if c0 + b0 > 24 {
                continue;
            }
            let Ok(q0) = PcsQuerySchedule::policy3_queries_for_mode(
                1usize << c0,
                1usize << (c0 + b0),
                level_target,
                L0CodewordMode::Uncertified,
            ) else {
                continue;
            };
            if q0 > MAX_OPENINGS {
                continue;
            }
            let z_l0 = LigeritoLevelSpec {
                level: 0,
                log_rows: OBRP_NUM_COLS.ilog2() + hi_bits,
                log_cols: c0,
                blowup_bits: b0,
                q_queries: q0,
                cap_depth: optimal_q44_cap_depth(c0 + b0),
            };
            let a_l0 = LigeritoLevelSpec {
                log_rows: a_num_cols.next_power_of_two().ilog2() + hi_bits,
                ..z_l0.clone()
            };
            let b_l0 = LigeritoLevelSpec {
                log_rows: b_num_cols.next_power_of_two().ilog2() + hi_bits,
                ..z_l0.clone()
            };
            if stage_b_swiglu_v2_interactive_error(padded_rows, &z_l0, &a_l0, &b_l0, &tail).is_err()
            {
                continue;
            }
            let l0_bytes = expected_obrp_v2_l0_bytes(OBRP_NUM_COLS, h_len, c0 + b0, q0)
                + expected_obrp_v2_l0_bytes(a_num_cols, h_len, c0 + b0, q0)
                + expected_obrp_v2_l0_bytes(b_num_cols, h_len, c0 + b0, q0);
            let total = l0_bytes + tail_bytes + (c0 as usize * 124 + 3 * EXT16_PACKED_BYTES) as f64;
            if best.as_ref().map_or(true, |b| total + 1e-6 < b.0) {
                best = Some((total, c0, b0, tail.clone()));
            }
        }
    }

    best.map(|(_, c0, b0, tail)| (c0, b0, tail))
        .ok_or_else(|| invalid("no valid Policy 3 OBRP v2 schedule exists for parameters"))
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for `OBRP` v2, union-bounding the
/// single 3-tile **UNCERTIFIED** batched recursive opening (`[wit_root_z, wit_root_a, wit_root_b]`
/// sharing `tail_levels`), all three `LogUp` GKR trees, both tuple-compression bounds, the
/// degree-4 algebraic zerocheck, and the 4-point quadratic folding sumcheck over `Ext16M31`.
///
/// Strictly hardcodes [`L0CodewordMode::Uncertified`] (witness commitments are NEVER certified
/// codewords and can NEVER use `near_ratio`).
pub fn stage_b_swiglu_v2_interactive_error(
    live_rows: usize,
    z_l0: &LigeritoLevelSpec,
    a_l0: &LigeritoLevelSpec,
    b_l0: &LigeritoLevelSpec,
    tail_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if live_rows == 0 || live_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("Stage B SwiGLU v2 live_rows out of range"));
    }
    let padded_rows = live_rows.next_power_of_two();
    if padded_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("Stage B SwiGLU v2 padded_rows exceeds 2^24 cap"));
    }
    let n = padded_rows.ilog2();
    let gkr_depth_bound = |d: u32| 3 * d * (d + 1) / 2 + d + 2;
    let dec_deg = (2 * padded_rows as u32) + (BF16_MAG_TABLE_LEN as u32) + gkr_depth_bound(n + 1);
    let exp_deg = (padded_rows as u32) + (EXP_TABLE_VALID_ENTRIES as u32) + gkr_depth_bound(n);
    let r16_deg = (8 * padded_rows as u32) + (RANGE16_TABLE_LEN as u32) + gkr_depth_bound(n + 3);
    let zero_and_fold_deg = 10 + 4 * n + (OBRP_NUM_COLS as u32 - 1) + 3 + 2 * n;
    let total_alg_deg = dec_deg
        .saturating_add(exp_deg)
        .saturating_add(r16_deg)
        .saturating_add(zero_and_fold_deg);

    let tile_l0s = [z_l0.clone(), a_l0.clone(), b_l0.clone()];
    let pcs_err = batched_recursive_error::<F>(
        L0CodewordMode::Uncertified,
        &tile_l0s,
        tail_levels,
        total_alg_deg,
    )?;

    let f16_card = (f64::from(oboro_core::M31_PRIME)).powi(16);
    let tuple_dec =
        round_error_up(2.0 * (2.0 * padded_rows as f64) * (BF16_MAG_TABLE_LEN as f64) / f16_card);
    let tuple_exp =
        round_error_up(4.0 * (padded_rows as f64) * (EXP_TABLE_VALID_ENTRIES as f64) / f16_card);
    let total = round_error_up(pcs_err + round_error_up(tuple_dec + tuple_exp));
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

fn swiglu_z_pcs_weights_l0(
    padded_rows: usize,
    r_open: &[F],
    beta_col: F,
    z_l0: &LigeritoLevelSpec,
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    if !padded_rows.is_power_of_two() {
        return Err(invalid(
            "Stage B SwiGLU v2 padded_rows must be power of two",
        ));
    }
    let n = padded_rows.ilog2() as usize;
    if r_open.len() != n {
        return Err(invalid("Stage B SwiGLU v2 r_open length mismatch"));
    }
    let low_bits = z_l0.log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = OBRP_NUM_COLS.ilog2() as usize;
    if z_l0.log_rows as usize != col_bits + high_bits {
        return Err(invalid(
            "Stage B SwiGLU v2 z_wit L0 log_rows disagrees with 16-column witness geometry",
        ));
    }
    let eq_lo = build_eq_table_lsb(&r_open[..n.min(low_bits)]);
    let mut col_weights = vec![F::ZERO; 1usize << low_bits];
    col_weights[..eq_lo.len()].copy_from_slice(&eq_lo);

    let eq_hi = if high_bits == 0 {
        vec![F::ONE]
    } else {
        build_eq_table_lsb(&r_open[low_bits..])
    };
    let col_pows = powers(beta_col, OBRP_NUM_COLS);
    let h_len = eq_hi.len();
    let mut row_weights = vec![F::ZERO; OBRP_NUM_COLS * h_len];
    for (c, &cp) in col_pows.iter().enumerate() {
        for (h, &eh) in eq_hi.iter().enumerate() {
            row_weights[c * h_len + h] = cp * eh;
        }
    }
    Ok((row_weights, col_weights))
}

#[cfg(feature = "proving")]
fn fold_m31_rows_by_weights(coeff_rows: &[Vec<M31>], row_w: &[F], phys_cols: usize) -> Vec<F> {
    let mut folded = vec![F::ZERO; phys_cols];
    for (row, &rw) in coeff_rows.iter().zip(row_w) {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
    folded
}

fn init_swiglu_v2_transcript(
    a_commit: &StageBVerifiedCommitment,
    b_commit: &StageBVerifiedCommitment,
    wit_root_z: &[u8; 64],
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-swiglu-ext16-v2");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_u64(b"swiglu-live-rows", a_commit.live_rows as u64)?;
    tr.absorb_u64(b"swiglu-a-y-col", a_commit.y_col_index as u64)?;
    tr.absorb_u64(b"swiglu-b-y-col", b_commit.y_col_index as u64)?;
    tr.absorb_u64(b"swiglu-z-y-col", OBRP_Y_COL_INDEX as u64)?;
    tr.absorb_phase1_root(b"swiglu-a-witness-root", &a_commit.wit_root)?;
    tr.absorb_phase1_root(b"swiglu-b-witness-root", &b_commit.wit_root)?;
    tr.absorb_phase1_root(b"swiglu-z-witness-root", wit_root_z)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn swiglu_v2_tile_context_digest(
    tile_tag: &[u8],
    a_commit: &StageBVerifiedCommitment,
    b_commit: &StageBVerifiedCommitment,
    wit_root_z: &[u8; 64],
    lut_mu_root: &[u8; 64],
    point_lsb: &[F],
    claimed_val: F,
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(tile_tag);
    h.update(&(a_commit.live_rows as u64).to_le_bytes());
    h.update(&(a_commit.y_col_index as u64).to_le_bytes());
    h.update(&a_commit.wit_root);
    h.update(&(b_commit.y_col_index as u64).to_le_bytes());
    h.update(&b_commit.wit_root);
    h.update(&(OBRP_Y_COL_INDEX as u64).to_le_bytes());
    h.update(wit_root_z);
    h.update(lut_mu_root);
    h.update(&(point_lsb.len() as u32).to_le_bytes());
    let mut buf = Vec::with_capacity((point_lsb.len() + 1) * F::WIRE_BYTES);
    for &c in point_lsb {
        c.write_le_bytes(&mut buf);
    }
    claimed_val.write_le_bytes(&mut buf);
    h.update(&buf);
    h.finalize()
}

/// Encodes `OBRP` v2 canonical compact fail-closed wire envelope with one batched 3-tile
/// uncertified recursive PCS opening.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrp_v2(
    flags: RegimeFlags,
    live_rows: usize,
    wit_root_z: &[u8; 64],
    lut_mu_root: &[u8; 64],
    dec_mu: &[(u16, u32)],
    exp_mu: &[(u16, u32)],
    r16_mu: &[(u16, u32)],
    dec_gkr: &CompactRangeLookupGkrProof,
    exp_gkr: &CompactRangeLookupGkrProof,
    r16_gkr: &CompactRangeLookupGkrProof,
    zero_rounds: &[CompactQuarticRound],
    a_at_r_dec: F,
    b_at_r_dec: F,
    z_cols_at_z: &[F; OBRP_NUM_COLS],
    z_cols_at_dec: &[F; OBRP_NUM_COLS],
    z_cols_at_exp: &[F; OBRP_NUM_COLS],
    z_cols_at_r16: &[F; OBRP_NUM_COLS],
    fold_rounds: &[CompactQuadRound],
    batched_claim: &BatchedL0RecursiveClaim<'_, F>,
    batched_pcs: &BatchedL0RecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    if live_rows == 0 || live_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("OBRP v2 live_rows out of range"));
    }
    if batched_claim.l0_mode != L0CodewordMode::Uncertified {
        return Err(invalid(
            "OBRP v2 witness PCS opening must strictly use L0CodewordMode::Uncertified",
        ));
    }
    if batched_claim.tiles.len() != 3
        || !(1..=8).contains(&batched_claim.tail_levels.len())
        || batched_claim.tail_levels.len() != batched_claim.tail_source_ids.len()
    {
        return Err(invalid("OBRP v2 invalid batched PCS tile or tail count"));
    }
    let padded_rows = live_rows.next_power_of_two();
    let n = padded_rows.ilog2() as usize;
    if zero_rounds.len() != n || fold_rounds.len() != n {
        return Err(invalid(
            "OBRP v2 sumcheck round count differs from log2(padded_rows)",
        ));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![flags.bits(), 0, 0, 0];
    payload.extend_from_slice(&(live_rows as u32).to_le_bytes());
    payload.extend_from_slice(wit_root_z);
    payload.extend_from_slice(lut_mu_root);

    encode_mu_sparse_compact_into(
        dec_mu,
        BF16_MAG_TABLE_LEN,
        (2 * padded_rows) as u64,
        cap,
        &mut payload,
    )?;
    encode_mu_sparse_compact_into(exp_mu, EXP_TABLE_LEN, padded_rows as u64, cap, &mut payload)?;
    encode_mu_sparse_compact_into(
        r16_mu,
        RANGE16_TABLE_LEN,
        (8 * padded_rows) as u64,
        cap,
        &mut payload,
    )?;

    dec_gkr.write_packed31(&mut payload)?;
    exp_gkr.write_packed31(&mut payload)?;
    r16_gkr.write_packed31(&mut payload)?;

    payload.push(n as u8);
    for &round in zero_rounds {
        round.write_packed31(&mut payload);
    }
    write_ext16_packed31(a_at_r_dec, &mut payload);
    write_ext16_packed31(b_at_r_dec, &mut payload);
    for arr in [z_cols_at_z, z_cols_at_dec, z_cols_at_exp, z_cols_at_r16] {
        for &v in arr {
            write_ext16_packed31(v, &mut payload);
        }
    }
    for &round in fold_rounds {
        round.write_packed31(&mut payload);
    }

    let tail_header_bytes = 1 + batched_claim.tail_levels.len() * OBRP_V2_TAIL_ENTRY_BYTES + 4;
    check_size(HEADER_BYTES + payload.len() + tail_header_bytes, cap)?;
    payload.push(batched_claim.tail_levels.len() as u8);
    for (l, &id) in batched_claim
        .tail_levels
        .iter()
        .zip(batched_claim.tail_source_ids)
    {
        if l.q_queries > usize::from(u16::MAX) {
            return Err(invalid("OBRP v2 tail q_queries exceeds u16"));
        }
        payload.extend_from_slice(&id.to_le_bytes());
        payload.push(l.level);
        payload.push(l.log_rows as u8);
        payload.push(l.log_cols as u8);
        payload.push(l.blowup_bits as u8);
        payload.push(l.cap_depth as u8);
        payload.extend_from_slice(&(l.q_queries as u16).to_le_bytes());
    }
    let pcs_len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let pcs_start = payload.len();
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len(),
        ..*limits
    };
    batched_pcs.encode_compact_into(batched_claim, &nested, &mut payload)?;
    let pcs_len = payload.len() - pcs_start;
    payload[pcs_len_at..pcs_len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRP_MAGIC, OBRP_V2_VERSION, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRP` v2 frame fail-closed.
pub fn decode_obrp_v2<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<DecodedObrpV2<'a>, OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRP_MAGIC, OBRP_V2_VERSION, cap)?;
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    for &b in cur.read_exact(3)? {
        if b != 0 {
            return Err(invalid("OBRP v2 reserved body padding bytes must be zero"));
        }
    }
    let live_rows = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_OBRP_PADDED_ROWS {
        return Err(invalid("OBRP v2 live_rows out of range"));
    }
    let padded_rows = live_rows.next_power_of_two();
    let expected_n = padded_rows.ilog2() as usize;
    let wit_root_z = cur.read_digest512()?;
    let lut_mu_root = cur.read_digest512()?;

    let dec_mu = read_mu_sparse_compact(&mut cur, BF16_MAG_TABLE_LEN, (2 * padded_rows) as u64)?;
    let exp_mu = read_mu_sparse_compact(&mut cur, EXP_TABLE_LEN, padded_rows as u64)?;
    let r16_mu = read_mu_sparse_compact(&mut cur, RANGE16_TABLE_LEN, (8 * padded_rows) as u64)?;
    if dec_mu.is_empty() || exp_mu.is_empty() || r16_mu.is_empty() {
        return Err(invalid("OBRP v2 lookup multiplicity table cannot be empty"));
    }

    let dec_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    let exp_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    let r16_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    if dec_gkr.layers.len() != expected_n + 1
        || exp_gkr.layers.len() != expected_n
        || r16_gkr.layers.len() != expected_n + 3
    {
        return Err(invalid(
            "OBRP v2 GKR layer depth disagrees with log2(padded_rows)",
        ));
    }

    let n = usize::from(cur.read_u8()?);
    if n != expected_n {
        return Err(invalid(
            "OBRP v2 sumcheck variable count disagrees with log2(padded_rows)",
        ));
    }
    let needed_algebraic = n * CompactQuarticRound::PACKED_BYTES
        + (2 + 4 * OBRP_NUM_COLS) * EXT16_PACKED_BYTES
        + n * CompactQuadRound::PACKED_BYTES
        + 1
        + OBRP_V2_TAIL_ENTRY_BYTES
        + 4;
    if cur.remaining() < needed_algebraic {
        return Err(invalid("OBRP v2 truncated algebraic or tail payload"));
    }
    let mut zero_rounds = Vec::with_capacity(n);
    for _ in 0..n {
        zero_rounds.push(CompactQuarticRound::read_packed31(&mut cur)?);
    }
    let a_at_r_dec = read_ext16_packed31(&mut cur)?;
    let b_at_r_dec = read_ext16_packed31(&mut cur)?;
    let read_cols = |c: &mut WireCursor<'_>| -> Result<[F; OBRP_NUM_COLS], OboroError> {
        let mut out = [F::ZERO; OBRP_NUM_COLS];
        for slot in &mut out {
            *slot = read_ext16_packed31(c)?;
        }
        Ok(out)
    };
    let z_cols_at_z = read_cols(&mut cur)?;
    let z_cols_at_dec = read_cols(&mut cur)?;
    let z_cols_at_exp = read_cols(&mut cur)?;
    let z_cols_at_r16 = read_cols(&mut cur)?;

    let mut fold_rounds = Vec::with_capacity(n);
    for _ in 0..n {
        fold_rounds.push(CompactQuadRound::read_packed31(&mut cur)?);
    }

    let tail_count = usize::from(cur.read_u8()?);
    if !(1..=8).contains(&tail_count) {
        return Err(invalid("OBRP v2 tail_level_count outside 1..=8"));
    }
    if cur.remaining() < tail_count * OBRP_V2_TAIL_ENTRY_BYTES + 4 {
        return Err(invalid("OBRP v2 truncated before tail levels or PCS body"));
    }
    let mut tail_levels = Vec::with_capacity(tail_count);
    let mut tail_source_ids = Vec::with_capacity(tail_count);
    for _ in 0..tail_count {
        let source_id = cur.read_u32()?;
        let level = cur.read_u8()?;
        let log_rows = u32::from(cur.read_u8()?);
        let log_cols = u32::from(cur.read_u8()?);
        let blowup_bits = u32::from(cur.read_u8()?);
        let cap_depth = u32::from(cur.read_u8()?);
        let q_queries = usize::from(u16::from_le_bytes(
            cur.read_exact(2)?.try_into().expect("two bytes"),
        ));
        tail_source_ids.push(source_id);
        tail_levels.push(LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            blowup_bits,
            q_queries,
            cap_depth,
        });
    }

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRP v2 batched PCS opening length mismatch or trailing bytes",
        ));
    }
    let batched_pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok(DecodedObrpV2 {
        flags,
        live_rows,
        wit_root_z,
        lut_mu_root,
        dec_mu,
        exp_mu,
        r16_mu,
        dec_gkr,
        exp_gkr,
        r16_gkr,
        zero_rounds,
        a_at_r_dec,
        b_at_r_dec,
        z_cols_at_z,
        z_cols_at_dec,
        z_cols_at_exp,
        z_cols_at_r16,
        fold_rounds,
        tail_levels,
        tail_source_ids,
        batched_pcs_body,
    })
}

/// Proves a Stage B committed BF16 elementwise product `Z[i] = R_CR(A[i] * B[i])` in compact
/// `OBRP` v2 format, collapsing all three witness PCS openings (`wit_root_z`, `wit_root_a`,
/// `wit_root_b`) into **ONE** shared uncertified `L1..L_k` recursive Circle-Ligerito proof on a
/// single linear `Transcript512` (cutting `OBRP` size by `~1.5x–2.4x` with zero soundness
/// relaxation and zero hidden `OBRY` frames).
///
/// Requires `z_wit_levels[0]`, `a_state.wit_levels[0]`, and `b_state.wit_levels[0]` to share
/// identical `(log_cols, blowup_bits, q_queries)` (constructible via
/// [`aligned_uncertified_witness_pcs_schedule`]).
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_swiglu_product_v2(
    a_state: &StageBCommittedLayerState,
    b_state: &StageBCommittedLayerState,
    z_wit_levels: &[LigeritoLevelSpec],
    z_wit_source_ids: &[u32],
    z_wit_base_salts: Vec<[u8; 64]>,
    tail_levels: &[LigeritoLevelSpec],
    tail_source_ids: &[u32],
    tail_salts: Vec<Vec<[u8; 64]>>,
    limits: &WireLimits,
) -> Result<(StageBSwigluReceipt, StageBCommittedLayerState), OboroError> {
    verify_swiglu_integer_spans()?;
    let live_rows = a_state.commitment.live_rows;
    let padded_rows = a_state.commitment.padded_rows;
    if b_state.commitment.live_rows != live_rows
        || b_state.commitment.padded_rows != padded_rows
        || a_state.rows != b_state.rows
        || a_state.positions != b_state.positions
        || padded_rows != live_rows.next_power_of_two()
    {
        return Err(invalid(
            "Stage B SwiGLU v2 a_state and b_state dimensions disagree",
        ));
    }
    if z_wit_levels.is_empty()
        || z_wit_source_ids.len() != z_wit_levels.len()
        || a_state.wit_levels.is_empty()
        || a_state.wit_source_ids.len() != a_state.wit_levels.len()
        || b_state.wit_levels.is_empty()
        || b_state.wit_source_ids.len() != b_state.wit_levels.len()
    {
        return Err(invalid("Stage B SwiGLU v2 missing witness PCS schedule"));
    }
    stage_b_swiglu_v2_interactive_error(
        live_rows,
        &z_wit_levels[0],
        &a_state.wit_levels[0],
        &b_state.wit_levels[0],
        tail_levels,
    )?;

    // Build all 16 committed witness columns and exact sparse lookup multiplicities.
    let mut cols: [Vec<M31>; OBRP_NUM_COLS] = std::array::from_fn(|_| vec![M31::ZERO; padded_rows]);
    let mut dec_counts = vec![0u32; BF16_MAG_TABLE_LEN];
    let mut exp_counts = vec![0u32; EXP_TABLE_LEN];
    let mut r16_counts = vec![0u32; RANGE16_TABLE_LEN];
    let mut dec_mag_a = Vec::with_capacity(padded_rows);
    let mut dec_mag_b = Vec::with_capacity(padded_rows);
    let mut r16_slot_vals = vec![0u16; 8 * padded_rows];

    for i in 0..padded_rows {
        let a_raw = a_state.y_words[i].value();
        let b_raw = b_state.y_words[i].value();
        if a_raw > u32::from(u16::MAX) || b_raw > u32::from(u16::MAX) {
            return Err(invalid("Stage B SwiGLU v2 input word outside u16 range"));
        }
        let a_w = a_raw as u16;
        let b_w = b_raw as u16;
        if i >= live_rows && (a_w != 0 || b_w != 0) {
            return Err(invalid("Stage B SwiGLU v2 padded input row must be zero"));
        }
        let row = build_swiglu_row(a_w, b_w)?;
        for c in 0..OBRP_NUM_COLS {
            cols[c][i] = row.cols[c];
        }
        dec_counts[usize::from(row.mag_a)] += 1;
        dec_counts[usize::from(row.mag_b)] += 1;
        exp_counts[usize::from(row.exp_key)] += 1;
        dec_mag_a.push(row.mag_a);
        dec_mag_b.push(row.mag_b);
        for (slot, &val) in row.r16_slots.iter().enumerate() {
            r16_counts[usize::from(val)] += 1;
            r16_slot_vals[slot * padded_rows + i] = val;
        }
    }

    let collect_sparse = |counts: &[u32]| -> Vec<(u16, u32)> {
        counts
            .iter()
            .enumerate()
            .filter_map(|(k, &c)| (c > 0).then_some((k as u16, c)))
            .collect()
    };
    let dec_mu = collect_sparse(&dec_counts);
    let exp_mu = collect_sparse(&exp_counts);
    let r16_mu = collect_sparse(&r16_counts);
    let lut_mu_root = hash_swiglu_lut_mu(live_rows, &dec_mu, &exp_mu, &r16_mu);

    let z_wit_l0_layout = witness_compact_l0_layout(OBRP_NUM_COLS, padded_rows, z_wit_levels)?;
    let a_num_cols = a_state.commitment.y_col_index + 1;
    let a_wit_l0_layout = witness_compact_l0_layout(a_num_cols, padded_rows, &a_state.wit_levels)?;
    let b_num_cols = b_state.commitment.y_col_index + 1;
    let b_wit_l0_layout = witness_compact_l0_layout(b_num_cols, padded_rows, &b_state.wit_levels)?;

    let z_commit = commit_swiglu_witness_matrix(
        &cols,
        padded_rows,
        z_wit_levels,
        z_wit_source_ids[0],
        z_wit_base_salts,
    )?;
    let wit_root_z = z_commit.tree.root();

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B SwiGLU v2 public flags");
    let mut tr =
        init_swiglu_v2_transcript(&a_state.commitment, &b_state.commitment, &wit_root_z, flags)?;
    tr.begin_lookup_phase(&lut_mu_root, 0)?;

    let gamma_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-gamma")?;
    let alpha_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-alpha")?;
    let gamma_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-gamma")?;
    let alpha_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-alpha")?;
    let alpha_r16: F = tr.squeeze_lookup_challenge(b"swiglu-r16-alpha")?;

    let n = padded_rows.ilog2() as usize;
    let mut r_z = Vec::with_capacity(n);
    for _ in 0..n {
        r_z.push(tr.squeeze_lookup_challenge(b"swiglu-zero-rz")?);
    }
    let lambda: F = tr.squeeze_lookup_challenge(b"swiglu-zero-lambda")?;
    let lam_vec = powers(lambda, 11);
    let lam: [F; 11] = lam_vec.try_into().expect("11 powers");

    let _dec_rhs = eval_dec_rhs_sum(padded_rows, &dec_mu, gamma_d, alpha_d)?;
    let _exp_rhs = eval_exp_rhs_sum(padded_rows, &exp_mu, gamma_e, alpha_e)?;
    let _r16_rhs = eval_r16_rhs_sum(padded_rows, &r16_mu, alpha_r16)?;

    // 1. T_dec_mag GKR (2 * padded_rows leaves).
    let gd2 = gamma_d * gamma_d;
    let mut dec_denoms = Vec::with_capacity(2 * padded_rows);
    for i in 0..padded_rows {
        let t_a = F::from_m31(M31::new(u32::from(dec_mag_a[i])))
            + gamma_d.scale_m31(cols[COL_NORM_SIG_A][i])
            + gd2.scale_m31(cols[COL_EB_SENT_A][i]);
        dec_denoms.push(alpha_d - t_a);
    }
    for i in 0..padded_rows {
        let t_b = F::from_m31(M31::new(u32::from(dec_mag_b[i])))
            + gamma_d.scale_m31(cols[COL_NORM_SIG_B][i])
            + gd2.scale_m31(cols[COL_EB_SENT_B][i]);
        dec_denoms.push(alpha_d - t_b);
    }
    let (dec_gkr, r_dec) = prove_unit_fraction_tree(&mut tr, b"swiglu-dec-gkr-root", &dec_denoms)?;
    let r_dec_low = &r_dec[..n];

    // 2. T_exp GKR (padded_rows leaves).
    let ge2 = gamma_e * gamma_e;
    let ge3 = ge2 * gamma_e;
    let ge4 = ge3 * gamma_e;
    let mut exp_denoms = Vec::with_capacity(padded_rows);
    for i in 0..padded_rows {
        let e_sum = F::from_m31(cols[COL_EB_SENT_A][i]) + F::from_m31(cols[COL_EB_SENT_B][i]);
        let t_e = e_sum
            + gamma_e.scale_m31(cols[COL_TOP_BIT][i])
            + ge2.scale_m31(cols[COL_IS_ACTIVE][i])
            + ge3.scale_m31(cols[COL_RE][i])
            + ge4.scale_m31(cols[COL_SH_HALF][i]);
        exp_denoms.push(alpha_e - t_e);
    }
    let (exp_gkr, r_exp) = prove_unit_fraction_tree(&mut tr, b"swiglu-exp-gkr-root", &exp_denoms)?;

    // 3. range_16 GKR (8 * padded_rows leaves).
    let r16_denoms: Vec<F> = r16_slot_vals
        .iter()
        .map(|&v| alpha_r16 - F::from_m31(M31::new(u32::from(v))))
        .collect();
    let (r16_gkr, r_r16) = prove_unit_fraction_tree(&mut tr, b"swiglu-r16-gkr-root", &r16_denoms)?;
    let r_r16_low = &r_r16[..n];

    // 4. Degree-4 algebraic zerocheck over 0..padded_rows.
    let (zero_rounds, r_z_end, z_cols_at_z) = prove_swiglu_zerocheck(&mut tr, &cols, &r_z, &lam)?;

    // 5. Absorb claimed evaluations strictly before folding challenges.
    let a_at_r_dec = eval_col_at_point(&a_state.y_words, r_dec_low);
    let b_at_r_dec = eval_col_at_point(&b_state.y_words, r_dec_low);
    let z_cols_at_dec = eval_cols_at_point(&cols, r_dec_low);
    let z_cols_at_exp = eval_cols_at_point(&cols, &r_exp);
    let z_cols_at_r16 = eval_cols_at_point(&cols, r_r16_low);

    absorb_swiglu_evals(
        &mut tr,
        a_at_r_dec,
        b_at_r_dec,
        &z_cols_at_z,
        &z_cols_at_dec,
        &z_cols_at_exp,
        &z_cols_at_r16,
    )?;

    let beta_col: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-col")?;
    let beta_pt: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-pt")?;
    let col_pows = powers(beta_col, OBRP_NUM_COLS);
    let bp2 = beta_pt * beta_pt;
    let bp3 = bp2 * beta_pt;
    let fold_claim = dot_col_pows(&col_pows, &z_cols_at_z)
        + beta_pt * dot_col_pows(&col_pows, &z_cols_at_dec)
        + bp2 * dot_col_pows(&col_pows, &z_cols_at_exp)
        + bp3 * dot_col_pows(&col_pows, &z_cols_at_r16);

    let (fold_rounds, r_open, w_comb_at_r_open) = prove_swiglu_fold_sumcheck(
        &mut tr, &cols, &r_z_end, r_dec_low, &r_exp, r_r16_low, beta_col, beta_pt, fold_claim,
    )?;

    // 6. ONE batched 3-tile UNCERTIFIED Circle-Ligerito opening over [z, a, b] on the SAME `tr`!
    let (z_row_w, z_col_w) =
        swiglu_z_pcs_weights_l0(padded_rows, &r_open, beta_col, &z_wit_levels[0])?;
    let (a_row_w, a_col_w) = single_column_pcs_weights(
        a_num_cols,
        a_state.commitment.y_col_index,
        padded_rows,
        r_dec_low,
        &a_state.wit_levels,
    )?;
    let (b_row_w, b_col_w) = single_column_pcs_weights(
        b_num_cols,
        b_state.commitment.y_col_index,
        padded_rows,
        r_dec_low,
        &b_state.wit_levels,
    )?;

    let phys_cols = 1usize << z_wit_levels[0].log_cols;
    let z_folded = fold_m31_rows_by_weights(&z_commit.coeff_rows, &z_row_w, phys_cols);
    let a_folded = fold_m31_rows_by_weights(&a_state.wit_commit.coeff_rows, &a_row_w, phys_cols);
    let b_folded = fold_m31_rows_by_weights(&b_state.wit_commit.coeff_rows, &b_row_w, phys_cols);

    let z_ctx = swiglu_v2_tile_context_digest(
        b"OBORO-obrp-v2-tile-z",
        &a_state.commitment,
        &b_state.commitment,
        &wit_root_z,
        &lut_mu_root,
        &r_open,
        w_comb_at_r_open,
    );
    let a_ctx = swiglu_v2_tile_context_digest(
        b"OBORO-obrp-v2-tile-a",
        &a_state.commitment,
        &b_state.commitment,
        &wit_root_z,
        &lut_mu_root,
        r_dec_low,
        a_at_r_dec,
    );
    let b_ctx = swiglu_v2_tile_context_digest(
        b"OBORO-obrp-v2-tile-b",
        &a_state.commitment,
        &b_state.commitment,
        &wit_root_z,
        &lut_mu_root,
        r_dec_low,
        b_at_r_dec,
    );

    let tile_claims = [
        BatchedL0TileClaim {
            source_id: z_wit_source_ids[0],
            level0: z_wit_levels[0].clone(),
            root: wit_root_z,
            context_digest: z_ctx,
            row_weights: &z_row_w,
            running_weights: RunningWeights::Dense(&z_col_w),
            value: w_comb_at_r_open,
            l0_layout: Some(z_wit_l0_layout),
        },
        BatchedL0TileClaim {
            source_id: a_state.wit_source_ids[0],
            level0: a_state.wit_levels[0].clone(),
            root: a_state.commitment.wit_root,
            context_digest: a_ctx,
            row_weights: &a_row_w,
            running_weights: RunningWeights::Dense(&a_col_w),
            value: a_at_r_dec,
            l0_layout: Some(a_wit_l0_layout),
        },
        BatchedL0TileClaim {
            source_id: b_state.wit_source_ids[0],
            level0: b_state.wit_levels[0].clone(),
            root: b_state.commitment.wit_root,
            context_digest: b_ctx,
            row_weights: &b_row_w,
            running_weights: RunningWeights::Dense(&b_col_w),
            value: b_at_r_dec,
            l0_layout: Some(b_wit_l0_layout),
        },
    ];
    let batched_claim = BatchedL0RecursiveClaim {
        l0_mode: L0CodewordMode::Uncertified,
        source_kind: SourceKind::M31,
        tiles: &tile_claims,
        tail_levels,
        tail_source_ids,
    };
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    validate_batched_recursive_geometry_compact::<F>(&batched_claim, &nested)?;

    let batched_pcs = batched_claim.open(
        &mut tr,
        &[&z_folded, &a_folded, &b_folded],
        &[
            &z_commit.tree,
            &a_state.wit_commit.tree,
            &b_state.wit_commit.tree,
        ],
        &[
            &z_commit.encoded_columns,
            &a_state.wit_commit.encoded_columns,
            &b_state.wit_commit.encoded_columns,
        ],
        tail_salts,
    )?;

    let obrp = encode_obrp_v2(
        flags,
        live_rows,
        &wit_root_z,
        &lut_mu_root,
        &dec_mu,
        &exp_mu,
        &r16_mu,
        &dec_gkr,
        &exp_gkr,
        &r16_gkr,
        &zero_rounds,
        a_at_r_dec,
        b_at_r_dec,
        &z_cols_at_z,
        &z_cols_at_dec,
        &z_cols_at_exp,
        &z_cols_at_r16,
        &fold_rounds,
        &batched_claim,
        &batched_pcs,
        limits,
    )?;

    let z_verified = StageBVerifiedCommitment {
        wit_root: wit_root_z,
        pushforward_root: lut_mu_root,
        y_col_index: OBRP_Y_COL_INDEX,
        live_rows,
        padded_rows,
    };
    let z_words = cols[COL_Z_WORD].clone();
    let z_state = StageBCommittedLayerState {
        commitment: z_verified,
        wit_commit: z_commit,
        y_words: z_words,
        rows: a_state.rows,
        positions: a_state.positions,
        wit_levels: z_wit_levels.to_vec(),
        wit_source_ids: z_wit_source_ids.to_vec(),
    };
    Ok((StageBSwigluReceipt { obrp }, z_state))
}

/// Verifies a Stage B committed BF16 elementwise product (`OBRP` v2) directly against
/// `(a_commit, b_commit)` with **ONE** shared uncertified 3-tile batched PCS opening on a single
/// linear `Transcript512` and ZERO hidden `OBRY` frames, returning the authenticated
/// [`StageBVerifiedCommitment`] (`wit_root_z`, `y_col_index = 15`).
#[allow(clippy::too_many_arguments)]
pub fn verify_stage_b_swiglu_product_v2(
    a_commit: &StageBVerifiedCommitment,
    a_wit_levels: &[LigeritoLevelSpec],
    a_wit_source_ids: &[u32],
    b_commit: &StageBVerifiedCommitment,
    b_wit_levels: &[LigeritoLevelSpec],
    b_wit_source_ids: &[u32],
    receipt: &StageBSwigluReceipt,
    z_wit_levels: &[LigeritoLevelSpec],
    z_wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<StageBVerifiedCommitment, OboroError> {
    verify_swiglu_integer_spans()?;
    let dec = decode_obrp_v2(&receipt.obrp, limits)?;
    if dec.live_rows != a_commit.live_rows
        || dec.live_rows != b_commit.live_rows
        || a_commit.padded_rows != a_commit.live_rows.next_power_of_two()
        || b_commit.padded_rows != a_commit.padded_rows
    {
        return Err(invalid(
            "OBRP v2 live_rows or padded_rows disagrees with input commitments",
        ));
    }
    if z_wit_levels.is_empty()
        || z_wit_source_ids.len() != z_wit_levels.len()
        || a_wit_levels.is_empty()
        || a_wit_source_ids.len() != a_wit_levels.len()
        || b_wit_levels.is_empty()
        || b_wit_source_ids.len() != b_wit_levels.len()
    {
        return Err(invalid("OBRP v2 missing witness PCS schedule"));
    }
    let live_rows = a_commit.live_rows;
    let padded_rows = a_commit.padded_rows;
    let n = padded_rows.ilog2() as usize;

    stage_b_swiglu_v2_interactive_error(
        live_rows,
        &z_wit_levels[0],
        &a_wit_levels[0],
        &b_wit_levels[0],
        &dec.tail_levels,
    )?;

    if hash_swiglu_lut_mu(live_rows, &dec.dec_mu, &dec.exp_mu, &dec.r16_mu) != dec.lut_mu_root {
        return Err(invalid("OBRP v2 lut_mu digest disagrees with lut_mu_root"));
    }

    let mut tr = init_swiglu_v2_transcript(a_commit, b_commit, &dec.wit_root_z, dec.flags)?;
    tr.begin_lookup_phase(&dec.lut_mu_root, 0)?;

    let gamma_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-gamma")?;
    let alpha_d: F = tr.squeeze_lookup_challenge(b"swiglu-dec-alpha")?;
    let gamma_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-gamma")?;
    let alpha_e: F = tr.squeeze_lookup_challenge(b"swiglu-exp-alpha")?;
    let alpha_r16: F = tr.squeeze_lookup_challenge(b"swiglu-r16-alpha")?;

    let mut r_z = Vec::with_capacity(n);
    for _ in 0..n {
        r_z.push(tr.squeeze_lookup_challenge(b"swiglu-zero-rz")?);
    }
    let lambda: F = tr.squeeze_lookup_challenge(b"swiglu-zero-lambda")?;
    let lam_vec = powers(lambda, 11);
    let lam: [F; 11] = lam_vec.try_into().expect("11 powers");

    // 1. Verify T_dec_mag GKR + leaf check.
    let dec_rhs = eval_dec_rhs_sum(padded_rows, &dec.dec_mu, gamma_d, alpha_d)?;
    let (r_dec, dec_leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"swiglu-dec-gkr-root",
        2 * padded_rows,
        dec_rhs,
        &dec.dec_gkr,
    )?;
    let r_dec_low = &r_dec[..n];
    let r_side = r_dec[n];
    let gd2 = gamma_d * gamma_d;
    let mag_a_eval = dec.a_at_r_dec - dec.z_cols_at_dec[COL_SIGN_A].scale_m31(M31::new(32_768));
    let mag_b_eval = dec.b_at_r_dec - dec.z_cols_at_dec[COL_SIGN_B].scale_m31(M31::new(32_768));
    let tuple_a_eval = mag_a_eval
        + gamma_d * dec.z_cols_at_dec[COL_NORM_SIG_A]
        + gd2 * dec.z_cols_at_dec[COL_EB_SENT_A];
    let tuple_b_eval = mag_b_eval
        + gamma_d * dec.z_cols_at_dec[COL_NORM_SIG_B]
        + gd2 * dec.z_cols_at_dec[COL_EB_SENT_B];
    let expected_dec_tuple = (F::ONE - r_side) * tuple_a_eval + r_side * tuple_b_eval;
    if dec_leaf.num != F::ONE || dec_leaf.den != alpha_d - expected_dec_tuple {
        return Err(invalid("Stage B SwiGLU v2 T_dec_mag GKR leaf mismatch"));
    }

    // 2. Verify T_exp GKR + leaf check.
    let exp_rhs = eval_exp_rhs_sum(padded_rows, &dec.exp_mu, gamma_e, alpha_e)?;
    let (r_exp, exp_leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"swiglu-exp-gkr-root",
        padded_rows,
        exp_rhs,
        &dec.exp_gkr,
    )?;
    let ge2 = gamma_e * gamma_e;
    let ge3 = ge2 * gamma_e;
    let ge4 = ge3 * gamma_e;
    let expected_exp_tuple = dec.z_cols_at_exp[COL_EB_SENT_A]
        + dec.z_cols_at_exp[COL_EB_SENT_B]
        + gamma_e * dec.z_cols_at_exp[COL_TOP_BIT]
        + ge2 * dec.z_cols_at_exp[COL_IS_ACTIVE]
        + ge3 * dec.z_cols_at_exp[COL_RE]
        + ge4 * dec.z_cols_at_exp[COL_SH_HALF];
    if exp_leaf.num != F::ONE || exp_leaf.den != alpha_e - expected_exp_tuple {
        return Err(invalid("Stage B SwiGLU v2 T_exp GKR leaf mismatch"));
    }

    // 3. Verify range_16 GKR + leaf check.
    let r16_rhs = eval_r16_rhs_sum(padded_rows, &dec.r16_mu, alpha_r16)?;
    let (r_r16, r16_leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"swiglu-r16-gkr-root",
        8 * padded_rows,
        r16_rhs,
        &dec.r16_gkr,
    )?;
    let r_r16_low = &r_r16[..n];
    let slot_w = build_eq_table_lsb(&r_r16[n..n + 3]);
    let slot_evals = eval_r16_slots_at_point(&dec.z_cols_at_r16);
    let expected_r16_val = slot_w
        .iter()
        .zip(slot_evals.iter())
        .fold(F::ZERO, |acc, (&w, &v)| acc + w * v);
    if r16_leaf.num != F::ONE || r16_leaf.den != alpha_r16 - expected_r16_val {
        return Err(invalid("Stage B SwiGLU v2 range_16 GKR leaf mismatch"));
    }

    // 4. Verify degree-4 algebraic zerocheck.
    let r_z_end = verify_swiglu_zerocheck(&mut tr, &r_z, &lam, &dec.zero_rounds, &dec.z_cols_at_z)?;

    // 5. Absorb claimed evaluations and verify 4-point quadratic folding sumcheck.
    absorb_swiglu_evals(
        &mut tr,
        dec.a_at_r_dec,
        dec.b_at_r_dec,
        &dec.z_cols_at_z,
        &dec.z_cols_at_dec,
        &dec.z_cols_at_exp,
        &dec.z_cols_at_r16,
    )?;
    let beta_col: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-col")?;
    let beta_pt: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"swiglu-fold-beta-pt")?;
    let col_pows = powers(beta_col, OBRP_NUM_COLS);
    let bp2 = beta_pt * beta_pt;
    let bp3 = bp2 * beta_pt;
    let fold_claim = dot_col_pows(&col_pows, &dec.z_cols_at_z)
        + beta_pt * dot_col_pows(&col_pows, &dec.z_cols_at_dec)
        + bp2 * dot_col_pows(&col_pows, &dec.z_cols_at_exp)
        + bp3 * dot_col_pows(&col_pows, &dec.z_cols_at_r16);
    let (r_open, w_comb_at_r_open) = verify_swiglu_fold_sumcheck(
        &mut tr,
        &r_z_end,
        r_dec_low,
        &r_exp,
        r_r16_low,
        beta_pt,
        fold_claim,
        &dec.fold_rounds,
    )?;

    // 6. Verify ONE batched 3-tile UNCERTIFIED Circle-Ligerito opening on the SAME `tr`.
    let z_wit_l0_layout = witness_compact_l0_layout(OBRP_NUM_COLS, padded_rows, z_wit_levels)?;
    let a_num_cols = a_commit.y_col_index + 1;
    let a_wit_l0_layout = witness_compact_l0_layout(a_num_cols, padded_rows, a_wit_levels)?;
    let b_num_cols = b_commit.y_col_index + 1;
    let b_wit_l0_layout = witness_compact_l0_layout(b_num_cols, padded_rows, b_wit_levels)?;

    let (z_row_w, z_col_w) =
        swiglu_z_pcs_weights_l0(padded_rows, &r_open, beta_col, &z_wit_levels[0])?;
    let (a_row_w, a_col_w) = single_column_pcs_weights(
        a_num_cols,
        a_commit.y_col_index,
        padded_rows,
        r_dec_low,
        a_wit_levels,
    )?;
    let (b_row_w, b_col_w) = single_column_pcs_weights(
        b_num_cols,
        b_commit.y_col_index,
        padded_rows,
        r_dec_low,
        b_wit_levels,
    )?;

    let z_ctx = swiglu_v2_tile_context_digest(
        b"OBORO-obrp-v2-tile-z",
        a_commit,
        b_commit,
        &dec.wit_root_z,
        &dec.lut_mu_root,
        &r_open,
        w_comb_at_r_open,
    );
    let a_ctx = swiglu_v2_tile_context_digest(
        b"OBORO-obrp-v2-tile-a",
        a_commit,
        b_commit,
        &dec.wit_root_z,
        &dec.lut_mu_root,
        r_dec_low,
        dec.a_at_r_dec,
    );
    let b_ctx = swiglu_v2_tile_context_digest(
        b"OBORO-obrp-v2-tile-b",
        a_commit,
        b_commit,
        &dec.wit_root_z,
        &dec.lut_mu_root,
        r_dec_low,
        dec.b_at_r_dec,
    );

    let tile_claims = [
        BatchedL0TileClaim {
            source_id: z_wit_source_ids[0],
            level0: z_wit_levels[0].clone(),
            root: dec.wit_root_z,
            context_digest: z_ctx,
            row_weights: &z_row_w,
            running_weights: RunningWeights::Dense(&z_col_w),
            value: w_comb_at_r_open,
            l0_layout: Some(z_wit_l0_layout),
        },
        BatchedL0TileClaim {
            source_id: a_wit_source_ids[0],
            level0: a_wit_levels[0].clone(),
            root: a_commit.wit_root,
            context_digest: a_ctx,
            row_weights: &a_row_w,
            running_weights: RunningWeights::Dense(&a_col_w),
            value: dec.a_at_r_dec,
            l0_layout: Some(a_wit_l0_layout),
        },
        BatchedL0TileClaim {
            source_id: b_wit_source_ids[0],
            level0: b_wit_levels[0].clone(),
            root: b_commit.wit_root,
            context_digest: b_ctx,
            row_weights: &b_row_w,
            running_weights: RunningWeights::Dense(&b_col_w),
            value: dec.b_at_r_dec,
            l0_layout: Some(b_wit_l0_layout),
        },
    ];
    let batched_claim = BatchedL0RecursiveClaim {
        l0_mode: L0CodewordMode::Uncertified,
        source_kind: SourceKind::M31,
        tiles: &tile_claims,
        tail_levels: &dec.tail_levels,
        tail_source_ids: &dec.tail_source_ids,
    };
    let body = dec.batched_pcs_body;
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let (wire, restored) = super::wire::compact_budgets(limits, cap, &receipt.obrp, body);
    validate_batched_recursive_geometry_compact::<F>(&batched_claim, &wire)?;
    batched_claim.verify_encoded_compact(&mut tr, body, &restored)?;

    Ok(StageBVerifiedCommitment {
        wit_root: dec.wit_root_z,
        pushforward_root: dec.lut_mu_root,
        y_col_index: OBRP_Y_COL_INDEX,
        live_rows,
        padded_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_f64_bf16_mul(a: u16, b: u16) -> Result<u16, NativeFpError> {
        if (a & 0x7F80) == 0x7F80 || (b & 0x7F80) == 0x7F80 {
            return Err(NativeFpError::NonFinite);
        }
        let va = f64::from(f32::from_bits(u32::from(a) << 16));
        let vb = f64::from(f32::from_bits(u32::from(b) << 16));
        let v = va * vb;
        let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
        let x = v.abs();
        let widened = |w: u16| f64::from(f32::from_bits(u32::from(w) << 16));
        let max = widened(0x7F7F);
        if x >= max + (max - widened(0x7F7E)) * 0.5 {
            return Err(NativeFpError::Overflow);
        }
        let mut lo = ((x as f32).to_bits() >> 16) as u16;
        if widened(lo) > x {
            lo -= 1;
        }
        if lo == 0x7F7F {
            return Ok(sign | 0x7F7F);
        }
        let mid = (widened(lo) + widened(lo + 1)) * 0.5;
        let up = x > mid || (x == mid && (lo & 1) != 0);
        Ok(sign | (lo + u16::from(up)))
    }

    #[test]
    fn exp_table_count_and_decode_invariants_exact() {
        verify_swiglu_integer_spans().unwrap();
        let mut valid = 0usize;
        for key in 0u16..(EXP_TABLE_LEN as u16) {
            if let Some((e_sum, top_bit, is_active, re, sh_half)) = decode_exp_table_key(key) {
                valid += 1;
                assert_eq!((e_sum << 1) | top_bit, key);
                assert!((1..=254).contains(&re));
                if is_active == 0 {
                    assert_eq!(sh_half, 0);
                    assert_eq!(re, 1);
                } else {
                    assert!(sh_half.is_power_of_two() && (64..=32_768).contains(&sh_half));
                }
            }
        }
        assert_eq!(valid, EXP_TABLE_VALID_ENTRIES);
        assert!(decode_exp_table_key((1393 << 1) | 1).is_none());
        assert!(decode_exp_table_key(1394 << 1).is_none());
    }

    #[test]
    fn bf16_mul_exact_matches_f64_reference_on_critical_grid_and_constraints_hold() {
        // Exhaustive cross-product of critical values covering ±0, all subnormal boundary bits,
        // normals across binades, midpoints, overflow razor edges, and non-finite rejections.
        let critical: Vec<u16> = vec![
            0x0000, 0x8000, // +0, -0
            0x0001, 0x8001, 0x0002, 0x0003, 0x003F, 0x0040, 0x007E, 0x007F,
            0x807F, // subnormals
            0x0080, 0x0081, 0x00FF, 0x0100, // lowest normals
            0x1F80, 0x1FFF, 0x2000, 0x207F, // mid-underflow ~2^-64
            0x3E80, 0x3F00, 0x3F01, 0x3F40, 0x3F7F, 0x3F80, 0x3F81, 0x3FC0,
            0x3FFF, // ~0.25..2.0
            0xBF80, 0xBF81, 0xBFC0, // negative normals
            0x5F00, 0x5F01, 0x5F53, 0x5F7F, 0x5F9B, 0x5FA0, 0x5FBA, 0x5FBF, 0x5FF6, 0x5FFE,
            0x5FFF, // ~2^63..2^64 overflow razor edge
            0x7F7E, 0x7F7F, 0xFF7F, // max finite
            0x7F80, 0xFF80, 0x7FC0, 0xFFFF, // non-finite
        ];
        let lam_vec = powers(F::from_m31(M31::new(13_337)), 11);
        let lam: [F; 11] = lam_vec.try_into().unwrap();
        for &a in &critical {
            for &b in &critical {
                let expected = reference_f64_bf16_mul(a, b);
                let got = bf16_mul_exact(a, b);
                assert_eq!(got, expected, "mismatch on a={a:#06x}, b={b:#06x}");
                if let Ok(row) = build_swiglu_row(a, b) {
                    let c_f: [F; OBRP_NUM_COLS] = std::array::from_fn(|k| F::from_m31(row.cols[k]));
                    assert_eq!(
                        eval_swiglu_constraints(&c_f, &lam),
                        F::ZERO,
                        "constraint residual nonzero on a={a:#06x}, b={b:#06x}"
                    );
                    let slots = eval_r16_slots_at_point(&c_f);
                    for s in 0..8 {
                        assert_eq!(
                            slots[s],
                            F::from_m31(M31::new(u32::from(row.r16_slots[s]))),
                            "r16 slot {s} mismatch on a={a:#06x}, b={b:#06x}"
                        );
                    }
                }
            }
        }
        // Razor-sharp 0x7F7F / 0x7F80 overflow boundary pairs (`e_sum = 1393, top_bit = 0`):
        // 150 * 218 = 32,700 -> q_raw = 255, rem = 60 < 64 -> 0x7F7F (valid finite!)
        assert_eq!(bf16_mul_exact(0x5F96, 0x5F5A), Ok(0x7F7F));
        // 155 * 211 = 32,705 -> q_raw = 255, rem = 65 > 64 -> rounds to 0x7F80 -> Overflow!
        assert_eq!(bf16_mul_exact(0x5F9B, 0x5F53), Err(NativeFpError::Overflow));
        // Exact subnormal underflow boundary (`E = 131, sh = 16`):
        // 0x207F (raw_exp=64, norm_sig=255, eb=70) * 0x1BF7? Check eb_a + eb_b = 131:
        // raw_exp=60 (eb=66) * raw_exp=59 (eb=65) -> E=131, norm_sig=255*255=65025 > 32768 -> 0x0001!
        assert_eq!(bf16_mul_exact(0x1E7F, 0x1DFF), Ok(0x0001));
        // One binade lower (E=130, sh=17): 65025 < 65536 -> strictly underflows to +0.0 / -0.0!
        assert_eq!(bf16_mul_exact(0x1DFF, 0x1DFF), Ok(0x0000));
        assert_eq!(bf16_mul_exact(0x9DFF, 0x1DFF), Ok(0x8000));
        // Exact signed zero rules:
        assert_eq!(bf16_mul_exact(0x8000, 0x3F80), Ok(0x8000));
        assert_eq!(bf16_mul_exact(0x8000, 0xBF80), Ok(0x0000));
        assert_eq!(bf16_mul_exact(0x8000, 0x8000), Ok(0x0000));
    }

    #[test]
    fn bf16_mul_exact_matches_f64_reference_on_all_32640_magnitudes_vs_anchor_set() {
        // Test ALL 32,640 finite magnitudes against a diverse set of multipliers covering
        // subnormals, exact midpoints, tie-to-even even/odd, and binade carry-outs.
        let multipliers = [
            0x0000u16, 0x8000, 0x0001, 0x007F, 0x0080, 0x3F00, 0x3F01, 0x3F80, 0x3F81, 0x3FC0,
            0x3FFF, 0xBF80, 0x5F53, 0x7F7F,
        ];
        for mag in 0u16..0x7F80 {
            for &b in &multipliers {
                assert_eq!(
                    bf16_mul_exact(mag, b),
                    reference_f64_bf16_mul(mag, b),
                    "mismatch on mag={mag:#06x}, b={b:#06x}"
                );
            }
        }
    }
}
