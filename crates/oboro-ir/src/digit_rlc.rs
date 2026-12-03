//! `JointClaimBatch + DigitRlc` single-pass matmul folder over `12-M31` (`Cycle+24`),
//! narrow integer-pinning quotient verification (`R1` `+p` modular alias guard), post-absorb
//! `(r_b, beta)` Fiat-Shamir ordering (`R2` & `MF-3` guards), and causal `j*` attained-max guard.

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{check_integer_span, Ext12M31, Transcript512, TranscriptError, HALF_M31, M31};

mod bsync;
mod bsync_fold;
pub use bsync::BSyncClaimBatch;
pub use bsync_fold::{PublicBatchFold, PublicBatchMatrix};

/// Narrow `Width::signed(9)` digit range `[-256, 255]`.
pub const NARROW_DIGIT_MIN: i64 = -256;
pub const NARROW_DIGIT_MAX: i64 = 255;

/// Maximum narrow quotient `q_0 in [-128, 127]` for 16-bit signed activations `x = d_0 + 256 * d_1`
/// (defeats `R1` `+p` alias `255 + 256 * 8,388,607 == p == 0 mod p` where `8,388,607 >> 127`).
pub const NARROW_QUOTIENT_MAX: i64 = 127;

#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub enum IrError {
    DigitOutOfRange {
        digit: i64,
    },
    /// `R1`: `+p` modular alias (`d_0 + 256 * q_0 == x mod p` with out-of-range `q_0`, e.g. `8,388,607`).
    QuotientOutOfNarrowRange {
        quotient: i64,
    },
    DigitDecompositionMismatch {
        expected: M31,
        actual: M31,
    },
    /// The exact integer is different from the one reconstructed from its digits.
    IntegerDigitDecompositionMismatch,
    ContractionSpanOverflow {
        max_abs: i128,
    },
    /// `R2` / `MF-3`: Attempting to squeeze `(r_b, beta)` before absorbing all batch/digit claims.
    PreAbsorbChallengeOrderingViolation {
        absorbed_batches: usize,
        expected_batches: usize,
    },
    InvalidBatchGeometry {
        reason: &'static str,
    },
    InvalidGatherGeometry {
        reason: &'static str,
    },
    InvalidHeadGeometry {
        reason: &'static str,
    },
    InvalidWeightGeometry {
        reason: &'static str,
    },
    RlcClaimMismatch {
        lhs: Ext12M31,
        rhs: Ext12M31,
    },
    InvalidRmsNormOutRadix {
        out_radix: u32,
        zk_max: i128,
    },
    RmsNormCarryRangeOverflow {
        out_radix: u32,
        carry_max: u64,
    },
    BooleanZerocheckFailed {
        index: usize,
        value: u32,
    },
    InvalidAttentionRow,
    AttentionScoreOutOfRange,
    InvalidAttentionPartition,
    InvalidLookup {
        reason: &'static str,
    },
    Nc1342SelectorMismatch,
    F13CutWeightAccountMismatch,
    InvalidCqis {
        reason: &'static str,
    },
    NonCausalAttainedMax {
        query_i: usize,
        j_star: usize,
    },
    UnattainedAttentionMax {
        query_i: usize,
        claimed_max: i64,
        actual_at_j_star: i64,
    },
    SuboptimalAttentionMax {
        query_i: usize,
        claimed_max: i64,
        better_score: i64,
        at_j: usize,
    },
    Transcript(TranscriptError),
}

// Display omits witness-derived values; preserve that boundary in wrapped Debug output.
impl fmt::Debug for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DigitOutOfRange { .. } => f.write_str("digit outside narrow [-256, 255] range"),
            Self::QuotientOutOfNarrowRange { .. } => f.write_str("R1 modular alias rejected: quotient outside narrow [-128, 127] range"),
            Self::DigitDecompositionMismatch { .. } | Self::IntegerDigitDecompositionMismatch => f.write_str("digit decomposition mismatch"),
            Self::ContractionSpanOverflow { .. } => write!(f, "contraction span exceeds HALF_M31 ({HALF_M31})"),
            Self::PreAbsorbChallengeOrderingViolation {
                absorbed_batches,
                expected_batches,
            } => write!(
                f,
                "MF-3/R2 violation: squeezed (r_b, beta) after {absorbed_batches}/{expected_batches} absorbed batches"
            ),
            Self::InvalidGatherGeometry { reason } => write!(f, "invalid pre-head gather: {reason}"),
            Self::InvalidHeadGeometry { reason } => write!(f, "invalid output head: {reason}"),
            Self::InvalidWeightGeometry { reason } => write!(f, "invalid weight geometry: {reason}"),
            Self::InvalidBatchGeometry { reason } => write!(f, "invalid batch geometry: {reason}"),
            Self::RlcClaimMismatch { .. } => {
                write!(f, "JointClaimBatch Digit-RLC claim mismatch over 12-M31")
            }
            Self::InvalidRmsNormOutRadix { out_radix, zk_max } => write!(
                f,
                "RmsNorm OUT_RADIX={out_radix} invalid: Z_k max {zk_max} > HALF_M31 ({HALF_M31})"
            ),
            Self::RmsNormCarryRangeOverflow {
                out_radix,
                carry_max,
            } => write!(
                f,
                "RmsNorm OUT_RADIX={out_radix} carry_max={carry_max} overflows range_15 (< 32,768)"
            ),
            Self::BooleanZerocheckFailed { .. } => f.write_str("boolean zerocheck failed"),
            Self::InvalidLookup { reason } => write!(f, "invalid public lookup: {reason}"),
            Self::Nc1342SelectorMismatch => f.write_str("public selector endpoint mismatch"),
            Self::F13CutWeightAccountMismatch => f.write_str("cut-weight accounting differs from the registered plan"),
            Self::InvalidCqis { reason } => write!(f, "invalid Exact-CQIS input: {reason}"),
            Self::InvalidAttentionRow => f.write_str("invalid attention row geometry"),
            Self::AttentionScoreOutOfRange => f.write_str("attention score outside the declared interval"),
            Self::InvalidAttentionPartition => f.write_str("invalid attention probability, block sum or partition"),
            Self::NonCausalAttainedMax { .. } => f.write_str("non-causal attention maximum"),
            Self::UnattainedAttentionMax { .. } => f.write_str("claimed attention maximum was not attained"),
            Self::SuboptimalAttentionMax { .. } => f.write_str("claimed attention maximum was not maximal"),
            Self::Transcript(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for IrError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transcript(inner) => Some(inner),
            _ => None,
        }
    }
}

impl OboroErrorCode for IrError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::QuotientOutOfNarrowRange { .. } => ErrorCode::IR_001,
            Self::RlcClaimMismatch { .. } => ErrorCode::IR_002,
            Self::PreAbsorbChallengeOrderingViolation { .. } => ErrorCode::IR_003,
            Self::InvalidRmsNormOutRadix { .. } => ErrorCode::IR_004,
            Self::RmsNormCarryRangeOverflow { .. } => ErrorCode::IR_005,
            Self::BooleanZerocheckFailed { .. } => ErrorCode::IR_006,
            Self::InvalidLookup { .. } => ErrorCode::IR_023,
            Self::Nc1342SelectorMismatch => ErrorCode::IR_008,
            Self::F13CutWeightAccountMismatch => ErrorCode::IR_009,
            Self::InvalidCqis { .. } => ErrorCode::IR_024,
            Self::InvalidAttentionRow => ErrorCode::IR_020,
            Self::AttentionScoreOutOfRange => ErrorCode::IR_021,
            Self::InvalidAttentionPartition => ErrorCode::IR_022,
            Self::NonCausalAttainedMax { .. } => ErrorCode::IR_007,
            Self::DigitOutOfRange { .. } => ErrorCode::IR_012,
            Self::DigitDecompositionMismatch { .. } | Self::IntegerDigitDecompositionMismatch => {
                ErrorCode::IR_013
            }
            Self::ContractionSpanOverflow { .. } => ErrorCode::IR_014,
            Self::InvalidBatchGeometry { .. } => ErrorCode::IR_015,
            Self::InvalidWeightGeometry { .. } => ErrorCode::IR_017,
            Self::InvalidGatherGeometry { .. } => ErrorCode::IR_018,
            Self::InvalidHeadGeometry { .. } => ErrorCode::IR_019,
            Self::UnattainedAttentionMax { .. } | Self::SuboptimalAttentionMax { .. } => {
                ErrorCode::IR_016
            }
            Self::Transcript(inner) => inner.code(),
        }
    }
}

impl From<TranscriptError> for IrError {
    fn from(value: TranscriptError) -> Self {
        Self::Transcript(value)
    }
}

/// Decomposes a signed 16-bit integer `x in [-32768, 32767]` into `(d_0, q_0)` with
/// `d_0 in [-256, 255]`, `q_0 in [-128, 127]`, and `x == d_0 + 256 * q_0`,
/// and verifies a candidate `(d_0, q_0)` pair against `R1` `+p` modular aliasing!
pub fn decompose_signed_digits_narrow(x: i16) -> (i64, i64) {
    let xv = i64::from(x);
    let q0 = xv.div_euclid(256);
    let d0 = xv.rem_euclid(256); // in [0, 255] subset of [-256, 255]
    debug_assert!((NARROW_DIGIT_MIN..=NARROW_DIGIT_MAX).contains(&d0));
    debug_assert!((-128..=NARROW_QUOTIENT_MAX).contains(&q0));
    (d0, q0)
}

/// Verifies integer-pinned narrow digit decomposition `x == d_0 + 256 * q_0` in `Z` (not merely `mod p`).
pub fn verify_narrow_digit_pair(x_field: M31, d0: i64, q0: i64) -> Result<(), IrError> {
    if !(NARROW_DIGIT_MIN..=NARROW_DIGIT_MAX).contains(&d0) {
        return Err(IrError::DigitOutOfRange { digit: d0 });
    }
    if !(-128..=NARROW_QUOTIENT_MAX).contains(&q0) {
        return Err(IrError::QuotientOutOfNarrowRange { quotient: q0 });
    }
    let recon = M31::from_i64(d0 + 256 * q0);
    if recon != x_field {
        return Err(IrError::DigitDecompositionMismatch {
            expected: x_field,
            actual: recon,
        });
    }
    Ok(())
}

/// Checks the worst-case span `k_dim * 256 * 128 <= HALF_M31`.
pub fn check_digit_contraction_span(k_dim: usize) -> Result<i128, IrError> {
    let max_abs = (k_dim as i128) * 256 * 128;
    if check_integer_span(max_abs).is_err() {
        return Err(IrError::ContractionSpanOverflow { max_abs });
    }
    Ok(max_abs)
}

fn check_digit_contraction_width(k_dim: usize) -> Result<i128, IrError> {
    if k_dim == 0 {
        return Err(IrError::InvalidBatchGeometry {
            reason: "digit contraction requires at least one weight",
        });
    }
    check_digit_contraction_span(k_dim)
}

fn check_digit_count(count: usize) -> Result<(), IrError> {
    if !matches!(count, 2 | 4) {
        return Err(IrError::InvalidBatchGeometry {
            reason: "digit contraction requires two or four groups",
        });
    }
    Ok(())
}

/// Evaluates `sum_g beta^g * digits[g]` at one coordinate, in low-to-high group order.
/// The caller binds the appropriate claims and obtains the challenge before folding.
pub fn fold_digit_values(beta: Ext12M31, digits: &[Ext12M31]) -> Result<Ext12M31, IrError> {
    check_digit_count(digits.len())?;
    let high = digits.len() - 1;
    Ok(digits[..high]
        .iter()
        .rfold(digits[high], |acc, &digit| digit + beta * acc))
}

/// Public-input arithmetic reference for two or four digit contractions at a common output point.
/// Supplied claims and digit slices must already be public. The proof path binds PSC-blinded claims.
#[derive(Clone)]
pub struct JointClaimBatch {
    pub k_dim: usize,
    pub claims: Vec<Ext12M31>,
}

impl fmt::Debug for JointClaimBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JointClaimBatch")
            .field("k_dim", &self.k_dim)
            .field("digit_count", &self.claims.len())
            .finish_non_exhaustive()
    }
}

/// Public arithmetic intermediate for checking an explicit folded dot product.
#[derive(Clone)]
pub struct DigitRlcFold {
    pub beta: Ext12M31,
    pub combined_claim: Ext12M31,
    pub folded_activations: Vec<Ext12M31>,
}

impl fmt::Debug for DigitRlcFold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DigitRlcFold")
            .field("k_dim", &self.folded_activations.len())
            .finish_non_exhaustive()
    }
}

impl JointClaimBatch {
    pub fn new(k_dim: usize, claims: Vec<Ext12M31>) -> Result<Self, IrError> {
        check_digit_count(claims.len())?;
        check_digit_contraction_width(k_dim)?;
        Ok(Self { k_dim, claims })
    }

    /// Absorbs `(y_0, ..., y_{G-1})` into `Transcript512` **strictly before** squeezing `beta`
    /// (defeating `R2` `K`-basis kernel `y'_0 = y_0 + w, y'_1 = y_1 - 1`), then folds `A_RLC[k]` in SRAM.
    pub fn absorb_and_fold_sram(
        &self,
        transcript: &mut Transcript512,
        digit_slices_at_rt: &[Vec<Ext12M31>],
    ) -> Result<DigitRlcFold, IrError> {
        check_digit_count(self.claims.len())?;
        check_digit_contraction_width(self.k_dim)?;
        if digit_slices_at_rt.len() != self.claims.len()
            || digit_slices_at_rt
                .iter()
                .any(|slice| slice.len() != self.k_dim)
        {
            return Err(IrError::InvalidBatchGeometry {
                reason: "digit slice dimensions disagree with claims",
            });
        }
        transcript.begin_typed_claim_batch::<Ext12M31>(self.claims.len())?;
        let mut label = *b"digit_claim:\0";
        for (g, &y_g) in self.claims.iter().enumerate() {
            label[b"digit_claim:".len()] = g as u8;
            transcript.absorb_virtual_claim(&label, y_g)?;
        }
        let beta = transcript.squeeze_batch_rlc_challenge::<Ext12M31>(b"digit_rlc_beta")?;

        let combined_claim = fold_digit_values(beta, &self.claims)?;
        let mut folded_activations = vec![Ext12M31::ZERO; self.k_dim];
        let mut beta_pow = Ext12M31::ONE;

        for d_slice in digit_slices_at_rt {
            for (acc, &d_val) in folded_activations.iter_mut().zip(d_slice.iter()) {
                *acc += beta_pow * d_val;
            }
            beta_pow *= beta;
        }

        Ok(DigitRlcFold {
            beta,
            combined_claim,
            folded_activations,
        })
    }

    /// Verifies single-pass contraction `sum_{g=0}^{G-1} beta^g y_g == sum_{k=0}^{K-1} A_RLC[k] * W~(r_j*, k)`.
    pub fn verify_single_pass_contraction(
        fold: &DigitRlcFold,
        weight_slice_at_rj: &[Ext12M31],
    ) -> Result<(), IrError> {
        check_digit_contraction_width(fold.folded_activations.len())?;
        if fold.folded_activations.len() != weight_slice_at_rj.len() {
            return Err(IrError::InvalidBatchGeometry {
                reason: "folded activation width differs from weight width",
            });
        }
        let mut rhs = Ext12M31::ZERO;
        for (&a_k, &w_k) in fold
            .folded_activations
            .iter()
            .zip(weight_slice_at_rj.iter())
        {
            rhs += a_k * w_k;
        }
        if fold.combined_claim != rhs {
            return Err(IrError::RlcClaimMismatch {
                lhs: fold.combined_claim,
                rhs,
            });
        }
        Ok(())
    }
}

/// Reference helper for already available, public claim tables. It binds the roots and
/// claims before deriving the batch challenges. Use [`BSyncClaimBatch`] to derive a
/// shared output point from every request root before supplying the blinded claims.
pub struct BSyncBatchTranscript<'a> {
    transcript: &'a mut Transcript512,
    expected_batches: usize,
    groups_per_request: usize,
    requests: usize,
    claims: Vec<Ext12M31>,
}

impl fmt::Debug for BSyncBatchTranscript<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BSyncBatchTranscript")
            .field("expected_batches", &self.expected_batches)
            .field("requests", &self.requests)
            .field("groups_per_request", &self.groups_per_request)
            .finish_non_exhaustive()
    }
}

impl<'a> BSyncBatchTranscript<'a> {
    pub fn new(
        transcript: &'a mut Transcript512,
        expected_batches: usize,
    ) -> Result<Self, IrError> {
        bsync::check_bsync_header(transcript, expected_batches)?;
        Ok(Self {
            transcript,
            expected_batches,
            groups_per_request: 0,
            requests: 0,
            claims: Vec::new(),
        })
    }

    /// Bind each request root in order. Retain the public digit claims until all roots are fixed.
    pub fn absorb_request(
        &mut self,
        req_idx: usize,
        wit_root: &[u8; 64],
        claims: &[Ext12M31],
    ) -> Result<(), IrError> {
        if req_idx != self.requests || req_idx >= self.expected_batches {
            return Err(IrError::InvalidBatchGeometry {
                reason: "unexpected request index",
            });
        }
        if claims.is_empty() || (self.requests > 0 && claims.len() != self.groups_per_request) {
            return Err(IrError::InvalidBatchGeometry {
                reason: "each request must supply the same nonzero number of claims",
            });
        }
        self.transcript
            .absorb_phase1_root(b"bsync_wit_root", wit_root)?;
        self.groups_per_request = claims.len();
        self.claims.extend_from_slice(claims);
        self.requests += 1;
        Ok(())
    }

    /// Consume the batch after binding its complete, rectangular claim table.
    pub fn squeeze_rb_and_beta(
        self,
        log_batch: usize,
    ) -> Result<(Vec<Ext12M31>, Ext12M31), IrError> {
        if self.requests != self.expected_batches {
            return Err(IrError::PreAbsorbChallengeOrderingViolation {
                absorbed_batches: self.requests,
                expected_batches: self.expected_batches,
            });
        }
        if log_batch != self.expected_batches.next_power_of_two().ilog2() as usize {
            return Err(IrError::InvalidBatchGeometry {
                reason: "r_b width does not match the batch",
            });
        }
        let tr = self.transcript;
        tr.begin_claim_batch(self.claims.len())?;
        for claim in self.claims {
            tr.absorb_virtual_claim(b"bsync_claim", claim)?;
        }
        bsync::draw_batch_challenges(tr, log_batch)
    }
}

/// `Sound Q43` causal `j*` attained-max verifier: enforces `j* <= query_i`, exact attainment
/// `scores[j*] == claimed_max`, and maximality `scores[j] <= claimed_max` for all `j <= query_i`.
pub fn verify_causal_attained_max(
    query_i: usize,
    j_star: usize,
    claimed_max: i64,
    row_scores: &[i64],
) -> Result<(), IrError> {
    if query_i >= row_scores.len() {
        return Err(IrError::InvalidAttentionRow);
    }
    if j_star > query_i {
        return Err(IrError::NonCausalAttainedMax { query_i, j_star });
    }
    let actual = row_scores[j_star];
    if actual != claimed_max {
        return Err(IrError::UnattainedAttentionMax {
            query_i,
            claimed_max,
            actual_at_j_star: actual,
        });
    }
    for (j, &s) in row_scores[..=query_i].iter().enumerate() {
        let diff = i128::from(claimed_max) - i128::from(s);
        check_integer_span(diff.abs())
            .map_err(|e| IrError::ContractionSpanOverflow { max_abs: e.max_abs })?;
        if diff < 0 {
            return Err(IrError::SuboptimalAttentionMax {
                query_i,
                claimed_max,
                better_score: s,
                at_j: j,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transcript(domain: &[u8], flags: oboro_core::RegimeFlags) -> Transcript512 {
        use oboro_core::{ArithmeticProfile, ObroHeader};
        let mut tr = Transcript512::new(domain);
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
        tr.absorb_wire_header(&header.encode()).unwrap();
        tr.absorb_phase1_root(b"witness", &[1; 64]).unwrap();
        tr
    }

    #[test]
    fn transcript_errors_preserve_source_and_witness_diagnostics_are_redacted() {
        use std::error::Error;

        let error = IrError::from(TranscriptError::OpeningBeforePcsRoot { expected_level: 0 });
        assert!(error.source().unwrap().is::<TranscriptError>());
        assert_eq!(error.code(), ErrorCode::TRAN_002);

        let error = IrError::QuotientOutOfNarrowRange { quotient: 8388607 };
        assert!(error.source().is_none());
        assert_eq!(error.code(), ErrorCode::IR_001);
        for message in [error.to_string(), format!("{error:?}")] {
            assert!(!message.contains("8388607"));
        }
    }

    #[test]
    fn batch_binds_every_root_and_equal_width_claims_before_drawing() {
        fn draw(root: u8, last_claim: i64) -> (Vec<Ext12M31>, Ext12M31) {
            use oboro_core::RegimeFlags;
            let flags =
                RegimeFlags::from_bits_checked(RegimeFlags::B_SYNC | RegimeFlags::ZK_TV0).unwrap();
            let mut tr = transcript(b"sync-test", flags);
            let mut batch = BSyncBatchTranscript::new(&mut tr, 2).unwrap();
            batch.absorb_request(0, &[1; 64], &[Ext12M31::ONE]).unwrap();
            assert!(batch.absorb_request(1, &[root; 64], &[]).is_err());
            batch
                .absorb_request(1, &[root; 64], &[Ext12M31::from_i64(last_claim)])
                .unwrap();
            batch.squeeze_rb_and_beta(1).unwrap()
        }
        let mut single = transcript(b"single", oboro_core::RegimeFlags::default_zk_cached());
        assert!(BSyncBatchTranscript::new(&mut single, 2).is_err());
        let expected = draw(2, 1);
        assert_eq!(expected, draw(2, 1));
        assert_ne!(expected, draw(3, 1));
        assert_ne!(expected, draw(2, 2));
    }

    #[test]
    fn r1_plus_p_alias_rejected_and_honest_narrow_digits_pass() {
        let (d0, q0) = decompose_signed_digits_narrow(-12_345);
        assert!(verify_narrow_digit_pair(M31::from_i64(-12_345), d0, q0).is_ok());

        // R1 attack: 255 + 256 * 8,388,607 == 2^31 - 1 == 0 mod p!
        assert_eq!(M31::from_i64(255 + 256 * 8_388_607), M31::ZERO);
        assert_eq!(
            verify_narrow_digit_pair(M31::ZERO, 255, 8_388_607),
            Err(IrError::QuotientOutOfNarrowRange {
                quotient: 8_388_607
            })
        );
    }

    #[test]
    fn joint_claim_batch_single_pass_rlc_and_r2_kernel_rejection() {
        let k = 8usize;
        let w: Vec<Ext12M31> = (0..k)
            .map(|i| Ext12M31::from_i64((i as i64) * 3 - 5))
            .collect();
        let d0: Vec<Ext12M31> = (0..k).map(|i| Ext12M31::from_i64((i as i64) + 2)).collect();
        let d1: Vec<Ext12M31> = (0..k).map(|i| Ext12M31::from_i64(7 - (i as i64))).collect();

        let y0 = d0
            .iter()
            .zip(&w)
            .fold(Ext12M31::ZERO, |a, (&d, &wi)| a + d * wi);
        let y1 = d1
            .iter()
            .zip(&w)
            .fold(Ext12M31::ZERO, |a, (&d, &wi)| a + d * wi);

        let batch = JointClaimBatch::new(k, vec![y0, y1]).unwrap();
        let mut tr = transcript(b"rlc-test", oboro_core::RegimeFlags::default_zk_cached());
        let fold = batch
            .absorb_and_fold_sram(&mut tr, &[d0.clone(), d1.clone()])
            .unwrap();
        JointClaimBatch::verify_single_pass_contraction(&fold, &w).unwrap();

        // R2 forged claims y'_0 = y_0 + W, y'_1 = y_1 - 1 (valid ONLY if beta == W, which happens w.p. p^-12 after absorb).
        let bad_batch =
            JointClaimBatch::new(k, vec![y0 + Ext12M31::W, y1 - Ext12M31::ONE]).unwrap();
        let mut tr_bad = transcript(b"rlc-test", oboro_core::RegimeFlags::default_zk_cached());
        let bad_fold = bad_batch
            .absorb_and_fold_sram(&mut tr_bad, &[d0, d1])
            .unwrap();
        assert!(matches!(
            JointClaimBatch::verify_single_pass_contraction(&bad_fold, &w),
            Err(IrError::RlcClaimMismatch { .. })
        ));
    }

    #[test]
    fn grouped4_folds_public_claims_and_each_weight_coordinate_in_order() {
        let digits = [[1, -3], [4, 8], [2, -1], [-7, 0]];
        let weights = [5, -2];
        let claims: Vec<_> = digits
            .iter()
            .map(|&[a, b]| Ext12M31::from_i64(a * weights[0] + b * weights[1]))
            .collect();
        let slices = digits.map(|row| row.map(Ext12M31::from_i64).to_vec());
        let mut tr = transcript(b"grouped4", oboro_core::RegimeFlags::default_zk_cached());
        let batch = JointClaimBatch::new(2, claims.clone()).unwrap();
        let fold = batch.absorb_and_fold_sram(&mut tr, &slices).unwrap();
        // Independent replay with the reference helper's original binary group labels.
        let mut replay = transcript(b"grouped4", oboro_core::RegimeFlags::default_zk_cached());
        replay.begin_claim_batch(4).unwrap();
        for (&claim, label) in claims.iter().zip([
            b"digit_claim:\x00",
            b"digit_claim:\x01",
            b"digit_claim:\x02",
            b"digit_claim:\x03",
        ]) {
            replay.absorb_virtual_claim(label, claim).unwrap();
        }
        let beta = replay
            .squeeze_batch_rlc_challenge(b"digit_rlc_beta")
            .unwrap();
        assert_eq!(fold.beta, beta);
        let powers = [Ext12M31::ONE, beta, beta * beta, beta * beta * beta];
        for (k, &activation) in fold.folded_activations.iter().enumerate() {
            let expected = digits
                .iter()
                .zip(powers)
                .fold(Ext12M31::ZERO, |sum, (row, power)| {
                    sum + power * Ext12M31::from_i64(row[k])
                });
            assert_eq!(activation, expected);
        }
        JointClaimBatch::verify_single_pass_contraction(&fold, &weights.map(Ext12M31::from_i64))
            .unwrap();
    }

    #[test]
    fn unsupported_or_inconsistent_geometry_leaves_the_transcript_reusable() {
        let flags = oboro_core::RegimeFlags::default_zk_cached();
        let mut tr = transcript(b"shape-preflight", flags);
        let row = vec![Ext12M31::ONE];
        let valid = [row.clone(), row.clone()];
        let good = JointClaimBatch::new(1, vec![Ext12M31::ONE; 2]).unwrap();
        assert!(JointClaimBatch::new(32_767, good.claims.clone()).is_ok());
        for (k_dim, g, expected) in [
            (1, 0, ErrorCode::IR_015),
            (1, 1, ErrorCode::IR_015),
            (1, 3, ErrorCode::IR_015),
            (1, 5, ErrorCode::IR_015),
            (0, 2, ErrorCode::IR_015),
            (32_768, 2, ErrorCode::IR_014),
            (usize::MAX, 2, ErrorCode::IR_014),
        ] {
            let claims = vec![Ext12M31::ONE; g];
            assert_eq!(
                JointClaimBatch::new(k_dim, claims.clone())
                    .unwrap_err()
                    .code(),
                expected
            );
            if g != 2 {
                assert_eq!(
                    fold_digit_values(Ext12M31::W, &claims).unwrap_err().code(),
                    expected
                );
            }
            // Public fields permit changes between construction and transcript use.
            let mutated = JointClaimBatch { k_dim, claims };
            let rows = vec![if k_dim == 0 { Vec::new() } else { row.clone() }; g];
            assert_eq!(
                mutated
                    .absorb_and_fold_sram(&mut tr, &rows)
                    .unwrap_err()
                    .code(),
                expected
            );
        }
        for rows in [&valid[..1], &[row, vec![]]] {
            assert_eq!(
                good.absorb_and_fold_sram(&mut tr, rows).unwrap_err().code(),
                ErrorCode::IR_015
            );
        }
        let mut fresh = transcript(b"shape-preflight", flags);
        let mut fold = good.absorb_and_fold_sram(&mut tr, &valid).unwrap();
        assert_eq!(
            fold.beta,
            good.absorb_and_fold_sram(&mut fresh, &valid).unwrap().beta
        );
        assert!(matches!(
            JointClaimBatch::verify_single_pass_contraction(&fold, &[]),
            Err(IrError::InvalidBatchGeometry { .. })
        ));
        fold.folded_activations.clear();
        assert!(matches!(
            JointClaimBatch::verify_single_pass_contraction(&fold, &[]),
            Err(IrError::InvalidBatchGeometry { .. })
        ));
    }

    #[test]
    fn wrong_challenge_field_leaves_the_batch_available() {
        use oboro_core::{ArithmeticProfile, Ext16M31, ObroHeader, RegimeFlags};

        let mut tr = Transcript512::new(b"typed-digit-batch");
        let header = ObroHeader::new(
            ArithmeticProfile::ExactCqis16M31Td,
            RegimeFlags::default_zk_cached(),
            0,
        );
        tr.absorb_wire_header(&header.encode()).unwrap();
        tr.absorb_phase1_root(b"witness", &[1; 64]).unwrap();
        let batch = JointClaimBatch::new(1, vec![Ext12M31::ONE; 2]).unwrap();
        assert!(matches!(
            batch.absorb_and_fold_sram(&mut tr, &[vec![Ext12M31::ONE], vec![Ext12M31::ONE]]),
            Err(IrError::Transcript(
                TranscriptError::ChallengeFieldMismatch { .. }
            ))
        ));
        tr.begin_typed_claim_batch::<Ext16M31>(1).unwrap();
        tr.absorb_virtual_claim(b"td-claim", Ext16M31::ONE).unwrap();
        tr.squeeze_batch_rlc_challenge::<Ext16M31>(b"td-beta")
            .unwrap();
    }

    #[test]
    fn reference_debug_emits_only_geometry() {
        let value = Ext12M31::from_i64(123_456);
        let claims = vec![value; 2];
        let batch = JointClaimBatch::new(2, claims.clone()).unwrap();
        assert_eq!(
            format!("{batch:?}"),
            "JointClaimBatch { k_dim: 2, digit_count: 2, .. }"
        );
        let fold = DigitRlcFold {
            beta: value,
            combined_claim: value,
            folded_activations: claims.clone(),
        };
        assert_eq!(format!("{fold:?}"), "DigitRlcFold { k_dim: 2, .. }");
        let flags = oboro_core::RegimeFlags::from_bits_checked(
            oboro_core::RegimeFlags::B_SYNC | oboro_core::RegimeFlags::ZK_TV0,
        )
        .unwrap();
        let mut tr = transcript(b"debug", flags);
        let mut sync = BSyncBatchTranscript::new(&mut tr, 2).unwrap();
        sync.absorb_request(0, &[7; 64], &claims).unwrap();
        assert_eq!(
            format!("{sync:?}"),
            "BSyncBatchTranscript { expected_batches: 2, requests: 1, groups_per_request: 2, .. }"
        );
        assert_eq!(
            IrError::IntegerDigitDecompositionMismatch.code(),
            ErrorCode::IR_013
        );
    }
}
