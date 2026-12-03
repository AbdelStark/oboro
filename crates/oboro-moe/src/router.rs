//! Bijective top-1 sigmoid router tie-break verifier (`64x` router witness reduction + monotone clamp).
//!
//! For `e in 0..128`, defines:
//! `D_tie(t, e) = 128 * (m_r(t) - lr_t[e]) + (e - e*(t))`.
//! Enforcing `0 <= D_tie(t, e) <= 2^22 - 1` (`range_16 + range_6`) + `m_r(t) == lr_t[e*(t)]`
//! uniquely pins both maximum attainment and lowest-index tie-breaking (`NC-MoE-3`).

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{check_integer_span, TranscriptError};

pub const NUM_MAVERICK_EXPERTS: usize = 128;
pub const ROUTER_LOGIT_MIN: i64 = -16_384;
pub const ROUTER_LOGIT_MAX: i64 = 16_383;
pub const ROUTER_TIE_MAX: i64 = (1 << 22) - 1; // 4,194,303
const SIGMOID_TABLE_LEN: usize = (ROUTER_LOGIT_MAX - ROUTER_LOGIT_MIN + 1) as usize;
const Q16_ONE: u32 = 1 << 16;

#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub enum MoeError {
    WinnerOutOfRange {
        winner: usize,
    },
    RouterAttainmentMismatch {
        winner: usize,
        claimed_max: i64,
        actual_logit: i64,
    },
    /// `NC-MoE-3`: Suboptimal winner or non-lowest tied expert index (`D_tie < 0`).
    RouterTieBreakViolation {
        challenger_e: usize,
        winner_e: usize,
        d_tie: i64,
    },
    /// An already clamped logit or maximum is outside the signed 15-bit domain.
    InvalidRouterDomain,
    /// The supplied sigmoid table or the claimed scale fails the Q16 lookup.
    InvalidRouterScale,
    InvalidPushforwardGeometry,
    InvalidExpertRoots,
    InvalidShoutSelector,
    InvalidVocabSelector,
    TokenOutOfVocabulary,
    VocabLookupPole,
    /// A public sub-vocabulary argmax has invalid score coverage, claims, or selectors.
    InvalidSubVocabArgmax,
    InvalidAttentionGeometry,
    InvalidPvLimb,
    InvalidPvClaim,
    InvalidRopeGeometry,
    InvalidRopeCoefficient,
    RopeOutputOutOfRange,
    RopeRootMismatch,
    InvalidNopeScale,
    UnsupportedRopeProfile,
    InvalidKvGeometry,
    KvLineageMismatch,
    /// `NC-MoE-1`: Skipping untouched expert Merkle roots in `MoE-Private-ZK` leaks `|S_touch|` (`TV = 1`).
    SparseTreeLeakInPrivateZk {
        committed_trees: usize,
        required_trees: usize,
    },
    /// `NC-MoE-2`: Tampered pushforward vector `p_l[0..127]` fails weighted `LogUp*` identity.
    PushforwardResidueMismatch,
    PoleCollisionInLogUpStar {
        expert: usize,
    },
    /// `NC-iRoPE-4`: Cross-chunk query/key pair `(query_i, key_j)` on an `iRoPE` chunked layer.
    CrossChunkIRoPeViolation {
        layer: usize,
        query_i: usize,
        key_j: usize,
    },
    /// `NC-0124`: Shifted KV block boundary when `T_ctx` is not aligned to absolute `1,024`-key blocks.
    MisalignedKvBlockBoundary {
        block_start_key: usize,
        alignment: usize,
    },
    Transcript(TranscriptError),
}

// Display omits witness-derived values; preserve that boundary in wrapped Debug output.
impl fmt::Debug for MoeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for MoeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WinnerOutOfRange { .. } => write!(f, "winning expert outside the {NUM_MAVERICK_EXPERTS}-expert range"),
            Self::RouterAttainmentMismatch { .. } => f.write_str("router maximum was not attained by the winning expert"),
            Self::RouterTieBreakViolation { .. } => f.write_str("NC-MoE-3 router tie-break violation"),
            Self::InvalidPushforwardGeometry => f.write_str("invalid public pushforward dimensions"),
            Self::InvalidVocabSelector => f.write_str("vocabulary selectors disagree with the expected token"),
            Self::TokenOutOfVocabulary => f.write_str("token outside the model vocabulary"),
            Self::VocabLookupPole => f.write_str("lookup challenge collided with a low-16 vocabulary ID"),
            Self::InvalidAttentionGeometry => f.write_str("invalid attention tile or head mapping"),
            Self::InvalidPvLimb => f.write_str("attention value limb outside its four-bit range"),
            Self::InvalidRopeGeometry => f.write_str("invalid rotary layout or table geometry"),
            Self::InvalidRopeCoefficient => f.write_str("rotary coefficient exceeds the Q14 bounds"),
            Self::RopeOutputOutOfRange => f.write_str("rotated lane outside the signed 16-bit range"),
            Self::RopeRootMismatch => f.write_str("rotary table disagrees with the expected statement"),
            Self::UnsupportedRopeProfile => f.write_str("Q14 rotation requires an exact CQIS arithmetic profile"),
            Self::InvalidKvGeometry => f.write_str("invalid KV or prefix-trie geometry"),
            Self::KvLineageMismatch => f.write_str("KV checkpoint lineage does not match the authorized source"),
            Self::InvalidNopeScale => f.write_str("invalid NoPE query-scale schedule"),
            Self::InvalidPvClaim => f.write_str("attention probability or projection claim mismatch"),
            Self::InvalidSubVocabArgmax => f.write_str("invalid sub-vocabulary argmax tournament"),
            Self::InvalidShoutSelector => f.write_str("Shout selector disagrees with the expected one-hot expert index"),
            Self::InvalidExpertRoots => f.write_str("routed expert commitments disagree with the registered projection or privacy mode"),
            Self::InvalidRouterDomain => f.write_str("router logit outside the signed 15-bit domain"),
            Self::InvalidRouterScale => f.write_str("invalid Q16 router table or scale"),
            Self::SparseTreeLeakInPrivateZk { required_trees, .. } => write!(f, "NC-MoE-1 violation: MoE-Private-ZK requires all {required_trees} expert commitments"),
            Self::PushforwardResidueMismatch => {
                f.write_str("public pushforward disagrees with the expected lookup contributions")
            }
            Self::PoleCollisionInLogUpStar { expert } => {
                write!(f, "LogUp* challenge collided with expert pole {expert}")
            }
            Self::CrossChunkIRoPeViolation {
                layer,
                query_i,
                key_j,
            } => write!(
                f,
                "NC-iRoPE-4 violation on layer {layer}: query {query_i} and key {key_j} cross 8,192-chunk boundary"
            ),
            Self::MisalignedKvBlockBoundary {
                block_start_key,
                alignment,
            } => write!(
                f,
                "NC-0124 violation: KV block start {block_start_key} is not a multiple of {alignment}"
            ),
            Self::Transcript(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MoeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transcript(inner) => Some(inner),
            _ => None,
        }
    }
}

impl OboroErrorCode for MoeError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::RouterTieBreakViolation { .. } => ErrorCode::MOE_001,
            Self::InvalidPushforwardGeometry => ErrorCode::MOE_011,
            Self::InvalidExpertRoots => ErrorCode::MOE_012,
            Self::InvalidShoutSelector => ErrorCode::MOE_013,
            Self::InvalidVocabSelector => ErrorCode::MOE_014,
            Self::TokenOutOfVocabulary => ErrorCode::MOE_015,
            Self::VocabLookupPole => ErrorCode::MOE_016,
            Self::InvalidSubVocabArgmax => ErrorCode::MOE_017,
            Self::InvalidAttentionGeometry => ErrorCode::MOE_018,
            Self::InvalidPvLimb => ErrorCode::MOE_019,
            Self::InvalidPvClaim => ErrorCode::MOE_020,
            Self::InvalidRopeGeometry => ErrorCode::MOE_021,
            Self::InvalidRopeCoefficient => ErrorCode::MOE_022,
            Self::RopeOutputOutOfRange => ErrorCode::MOE_023,
            Self::RopeRootMismatch => ErrorCode::MOE_024,
            Self::InvalidNopeScale => ErrorCode::MOE_025,
            Self::UnsupportedRopeProfile => ErrorCode::MOE_026,
            Self::InvalidKvGeometry => ErrorCode::MOE_027,
            Self::KvLineageMismatch => ErrorCode::MOE_028,
            Self::InvalidRouterDomain => ErrorCode::MOE_009,
            Self::InvalidRouterScale => ErrorCode::MOE_010,
            Self::SparseTreeLeakInPrivateZk { .. } => ErrorCode::MOE_002,
            Self::PushforwardResidueMismatch => ErrorCode::MOE_003,
            Self::CrossChunkIRoPeViolation { .. } => ErrorCode::MOE_004,
            Self::MisalignedKvBlockBoundary { .. } => ErrorCode::MOE_005,
            Self::WinnerOutOfRange { .. } => ErrorCode::MOE_006,
            Self::RouterAttainmentMismatch { .. } => ErrorCode::MOE_007,
            Self::PoleCollisionInLogUpStar { .. } => ErrorCode::MOE_008,
            Self::Transcript(inner) => inner.code(),
        }
    }
}

impl From<TranscriptError> for MoeError {
    fn from(value: TranscriptError) -> Self {
        Self::Transcript(value)
    }
}

/// Monotone router logit clamp to `[-16384, 16383]` (eliminating FlashProve's non-monotone
/// `8 * clamp(floor(lw/8), 2047) + (lw mod 8)` saturation wrap).
#[inline]
pub fn clamp_router_logit_monotone(raw_lw: i64) -> i64 {
    raw_lw.clamp(ROUTER_LOGIT_MIN, ROUTER_LOGIT_MAX)
}

/// Computes the exact top-1 expert `(e*, m_r)` with lowest-index tie-breaking.
pub fn select_top1_expert_lowest_tiebreak(
    clamped_logits: &[i64; NUM_MAVERICK_EXPERTS],
) -> (usize, i64) {
    let mut best_e = 0usize;
    let mut best_val = clamped_logits[0];
    for (e, &val) in clamped_logits.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_e = e;
        }
    }
    (best_e, best_val)
}

/// Verifies `m_r == lr[e*]` and `0 <= 128 * (m_r - lr[e]) + (e - e*) <= 2^22 - 1` (`range_16 + range_6`).
pub fn verify_top1_router_tiebreak(
    clamped_logits: &[i64; NUM_MAVERICK_EXPERTS],
    winner_e: usize,
    claimed_max: i64,
) -> Result<[u32; NUM_MAVERICK_EXPERTS], MoeError> {
    let mut d_ties = [0; NUM_MAVERICK_EXPERTS];
    check_top1(
        |e| clamped_logits[e],
        winner_e,
        claimed_max,
        |e, d| d_ties[e] = d,
    )?;
    Ok(d_ties)
}

fn check_top1(
    logit_at: impl Fn(usize) -> i64,
    winner_e: usize,
    claimed_max: i64,
    mut record: impl FnMut(usize, u32),
) -> Result<(), MoeError> {
    if winner_e >= NUM_MAVERICK_EXPERTS {
        return Err(MoeError::WinnerOutOfRange { winner: winner_e });
    }
    let domain = ROUTER_LOGIT_MIN..=ROUTER_LOGIT_MAX;
    if !domain.contains(&claimed_max) {
        return Err(MoeError::InvalidRouterDomain);
    }
    let actual_logit = logit_at(winner_e);
    if actual_logit != claimed_max {
        return Err(MoeError::RouterAttainmentMismatch {
            winner: winner_e,
            claimed_max,
            actual_logit,
        });
    }

    // Both logits lie in a 32,768-value interval, and |e - e*| <= 127.
    let span = (ROUTER_LOGIT_MAX - ROUTER_LOGIT_MIN) * NUM_MAVERICK_EXPERTS as i64
        + (NUM_MAVERICK_EXPERTS - 1) as i64;
    check_integer_span(i128::from(span)).map_err(|_| MoeError::InvalidRouterDomain)?;
    for e in 0..NUM_MAVERICK_EXPERTS {
        let lr_e = logit_at(e);
        if !domain.contains(&lr_e) {
            return Err(MoeError::InvalidRouterDomain);
        }
        let d_tie =
            NUM_MAVERICK_EXPERTS as i64 * (claimed_max - lr_e) + (e as i64 - winner_e as i64);
        // This integer range is exactly the image of low:u16 + 2^16 * high with high < 64.
        if !(0..=ROUTER_TIE_MAX).contains(&d_tie) {
            return Err(MoeError::RouterTieBreakViolation {
                challenger_e: e,
                winner_e,
                d_tie,
            });
        }
        record(e, d_tie as u32);
    }
    Ok(())
}

/// A caller-authenticated table of unsigned Q16 sigmoid scales in increasing signed
/// logit order. The first entry corresponds to -16,384. The caller must independently
/// establish the table's identity for the intended model before using this host check.
pub struct RouterSigmoidTable<'a> {
    entries: &'a [u32],
}

impl fmt::Debug for RouterSigmoidTable<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RouterSigmoidTable { .. }")
    }
}

impl<'a> RouterSigmoidTable<'a> {
    /// Checks the public table geometry, monotonicity and inclusive Q16 range [0, 65,536].
    pub fn from_trusted_q16_entries(entries: &'a [u32]) -> Result<Self, MoeError> {
        if entries.len() != SIGMOID_TABLE_LEN
            || entries.iter().any(|&s| s > Q16_ONE)
            || entries.windows(2).any(|s| s[0] > s[1])
        {
            return Err(MoeError::InvalidRouterScale);
        }
        Ok(Self { entries })
    }

    /// Check one token's already requantized router logits, maximum, lowest winning
    /// expert and corresponding table scale. The matrix multiplication and its
    /// layer-specific requantization are inputs to this local computation.
    pub fn verify_route(
        &self,
        raw_requantized_logits: &[i64; NUM_MAVERICK_EXPERTS],
        winner: usize,
        claimed_max: i64,
        claimed_scale_q16: u32,
    ) -> Result<CheckedRouterGate, MoeError> {
        check_top1(
            |e| clamp_router_logit_monotone(raw_requantized_logits[e]),
            winner,
            claimed_max,
            |_, _| {},
        )?;
        let scale_q16 = self.entries[(claimed_max - ROUTER_LOGIT_MIN) as usize];
        if claimed_scale_q16 != scale_q16 {
            return Err(MoeError::InvalidRouterScale);
        }
        Ok(CheckedRouterGate { winner, scale_q16 })
    }
}

/// Locally checked scale for one token's routed-expert input.
pub struct CheckedRouterGate {
    winner: usize,
    scale_q16: u32,
}

impl fmt::Debug for CheckedRouterGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CheckedRouterGate { .. }")
    }
}

impl CheckedRouterGate {
    /// Expert selected by the checked logits for this token.
    pub fn winner(&self) -> usize {
        self.winner
    }

    /// Compute rq(scale × m, 16) in signed host integers, rounding nearest with
    /// ties toward positive infinity. The residual product − 2^16 × result lies in
    /// [-32,768, 32,767]. The product fits i64 and a scale at most one leaves the
    /// rounded result within the input's i32 range, including its negative endpoint.
    pub fn scale_input(&self, m: i32) -> i32 {
        let product = i64::from(self.scale_q16) * i64::from(m);
        (product + i64::from(Q16_ONE / 2)).div_euclid(i64::from(Q16_ONE)) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_errors_preserve_source_and_witness_diagnostics_are_redacted() {
        use std::error::Error;

        let error = MoeError::from(TranscriptError::OpeningBeforePcsRoot { expected_level: 0 });
        assert!(error.source().unwrap().is::<TranscriptError>());
        assert_eq!(error.code(), ErrorCode::TRAN_002);

        let error = MoeError::RouterTieBreakViolation {
            challenger_e: 88,
            winner_e: 12,
            d_tie: -87158,
        };
        assert!(error.source().is_none());
        assert_eq!(error.code(), ErrorCode::MOE_001);
        for message in [error.to_string(), format!("{error:?}")] {
            for private in ["88", "12", "-87158"] {
                assert!(!message.contains(private));
            }
        }
    }

    #[test]
    fn router_tiebreak_accepts_lowest_index_and_rejects_tied_swap() {
        let mut lr = [-100i64; NUM_MAVERICK_EXPERTS];
        lr[19] = 4_200;
        lr[73] = 4_200; // exact tie!

        let (winner, max_val) = select_top1_expert_lowest_tiebreak(&lr);
        assert_eq!((winner, max_val), (19, 4_200));
        assert!(verify_top1_router_tiebreak(&lr, 19, 4_200).is_ok());

        // NC-MoE-3: Picking tied higher index e* = 73 gives D_tie(19) = 19 - 73 = -54 < 0 -> REJECT!
        assert_eq!(
            verify_top1_router_tiebreak(&lr, 73, 4_200),
            Err(MoeError::RouterTieBreakViolation {
                challenger_e: 19,
                winner_e: 73,
                d_tie: -54,
            })
        );
    }
}
