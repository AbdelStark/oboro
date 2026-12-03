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
            Self::SparseTreeLeakInPrivateZk { required_trees, .. } => write!(f, "NC-MoE-1 violation: MoE-Private-ZK requires all {required_trees} expert commitments"),
            Self::PushforwardResidueMismatch => {
                write!(f, "NC-MoE-2 violation: weighted LogUp* pushforward sum mismatch")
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
    if winner_e >= NUM_MAVERICK_EXPERTS {
        return Err(MoeError::WinnerOutOfRange { winner: winner_e });
    }
    let actual_logit = clamped_logits[winner_e];
    if actual_logit != claimed_max {
        return Err(MoeError::RouterAttainmentMismatch {
            winner: winner_e,
            claimed_max,
            actual_logit,
        });
    }

    let mut d_ties = [0u32; NUM_MAVERICK_EXPERTS];
    for (e, &lr_e) in clamped_logits.iter().enumerate() {
        let d_tie = 128i64 * (claimed_max - lr_e) + (e as i64 - winner_e as i64);
        check_integer_span(i128::from(d_tie.abs())).expect("router D_tie span fits M31");
        if !(0..=ROUTER_TIE_MAX).contains(&d_tie) {
            return Err(MoeError::RouterTieBreakViolation {
                challenger_e: e,
                winner_e,
                d_tie,
            });
        }
        let d_u32 = d_tie as u32;
        let d_lo_16 = d_u32 & 0xFFFF;
        let d_hi_6 = d_u32 >> 16;
        debug_assert!(d_lo_16 < 65_536 && d_hi_6 < 64);
        d_ties[e] = d_u32;
    }
    Ok(d_ties)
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
