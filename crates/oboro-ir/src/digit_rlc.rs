//! `JointClaimBatch + DigitRlc` single-pass matmul folder over `12-M31` (`Cycle+24`),
//! narrow integer-pinning quotient verification (`R1` `+p` modular alias guard), post-absorb
//! `(r_b, beta)` Fiat-Shamir ordering (`R2` & `MF-3` guards), and causal `j*` attained-max guard.

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::{
    check_integer_span, ChallengePhase, Ext12M31, Transcript512, TranscriptError, HALF_M31, M31,
};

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
            Self::DigitDecompositionMismatch { .. } => f.write_str("digit decomposition mismatch"),
            Self::ContractionSpanOverflow { .. } => write!(f, "contraction span exceeds HALF_M31 ({HALF_M31})"),
            Self::PreAbsorbChallengeOrderingViolation {
                absorbed_batches,
                expected_batches,
            } => write!(
                f,
                "MF-3/R2 violation: squeezed (r_b, beta) after {absorbed_batches}/{expected_batches} absorbed batches"
            ),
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
            Self::NonCausalAttainedMax { .. } => ErrorCode::IR_007,
            Self::DigitOutOfRange { .. } => ErrorCode::IR_012,
            Self::DigitDecompositionMismatch { .. } => ErrorCode::IR_013,
            Self::ContractionSpanOverflow { .. } => ErrorCode::IR_014,
            Self::InvalidBatchGeometry { .. } => ErrorCode::IR_015,
            Self::InvalidWeightGeometry { .. } => ErrorCode::IR_017,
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

/// Verifies worst-case dot-product span `k_dim * 256 * 128 <= HALF_M31` (`k_dim <= 32,767`; at `16,384` -> `2^29`).
pub fn check_digit_contraction_span(k_dim: usize) -> Result<i128, IrError> {
    let max_abs = (k_dim as i128) * 256 * 128;
    if check_integer_span(max_abs).is_err() {
        return Err(IrError::ContractionSpanOverflow { max_abs });
    }
    Ok(max_abs)
}

/// `JointClaimBatch` over `G` digit contractions sharing output challenge `z* = (r_t*, r_j*)`.
#[derive(Debug, Clone)]
pub struct JointClaimBatch {
    pub k_dim: usize,
    pub claims: Vec<Ext12M31>,
}

#[derive(Debug, Clone)]
pub struct DigitRlcFold {
    pub beta: Ext12M31,
    pub combined_claim: Ext12M31,
    pub folded_activations: Vec<Ext12M31>,
}

impl JointClaimBatch {
    pub fn new(k_dim: usize, claims: Vec<Ext12M31>) -> Result<Self, IrError> {
        check_digit_contraction_span(k_dim)?;
        Ok(Self { k_dim, claims })
    }

    /// Absorbs `(y_0, ..., y_{G-1})` into `Transcript512` **strictly before** squeezing `beta`
    /// (defeating `R2` `K`-basis kernel `y'_0 = y_0 + w, y'_1 = y_1 - 1`), then folds `A_RLC[k]` in SRAM.
    pub fn absorb_and_fold_sram(
        &self,
        transcript: &mut Transcript512,
        digit_slices_at_rt: &[Vec<Ext12M31>],
    ) -> Result<DigitRlcFold, IrError> {
        if self.claims.is_empty()
            || digit_slices_at_rt.len() != self.claims.len()
            || digit_slices_at_rt
                .iter()
                .any(|slice| slice.len() != self.k_dim)
        {
            return Err(IrError::InvalidBatchGeometry {
                reason: "digit slice dimensions disagree with claims",
            });
        }
        transcript.begin_claim_batch(self.claims.len())?;
        for (g, &y_g) in self.claims.iter().enumerate() {
            let mut label = Vec::from(&b"digit_claim:"[..]);
            label.push(g as u8);
            transcript.absorb_virtual_claim(&label, y_g)?;
        }
        let beta = transcript.squeeze_batch_rlc_challenge::<Ext12M31>(b"digit_rlc_beta")?;

        let mut combined_claim = Ext12M31::ZERO;
        let mut folded_activations = vec![Ext12M31::ZERO; self.k_dim];
        let mut beta_pow = Ext12M31::ONE;

        for (y_g, d_slice) in self.claims.iter().zip(digit_slices_at_rt.iter()) {
            combined_claim += beta_pow * (*y_g);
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
        assert_eq!(fold.folded_activations.len(), weight_slice_at_rj.len());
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

/// Fail-closed `Regime B-Sync` transcript coordinator enforcing `MF-3`:
/// all `B` request witness roots AND all `B * G` virtual digit claims MUST be absorbed
/// before `(r_b, beta)` can be squeezed.
#[derive(Debug)]
pub struct BSyncBatchTranscript<'a> {
    transcript: &'a mut Transcript512,
    expected_batches: usize,
    groups_per_request: usize,
    requests: usize,
    claims: Vec<Ext12M31>,
}

impl<'a> BSyncBatchTranscript<'a> {
    pub fn new(
        transcript: &'a mut Transcript512,
        expected_batches: usize,
    ) -> Result<Self, IrError> {
        if !transcript
            .regime_flags()
            .is_some_and(|f| f.contains(oboro_core::RegimeFlags::B_SYNC))
        {
            return Err(IrError::InvalidBatchGeometry {
                reason: "bound header must select B-Sync",
            });
        }
        if !(2..=64).contains(&expected_batches) {
            return Err(IrError::InvalidBatchGeometry {
                reason: "B-Sync needs 2..=64 requests",
            });
        }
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
        let mut r_b = Vec::with_capacity(log_batch);
        r_b.push(tr.squeeze_batch_rlc_challenge(&[b'r', b'b', 0])?);
        for bit in 1..log_batch {
            r_b.push(tr.squeeze_ext12(ChallengePhase::Rlc, &[b'r', b'b', bit as u8])?);
        }
        Ok((r_b, tr.squeeze_ext12(ChallengePhase::Rlc, b"bsync_beta")?))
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
    if j_star > query_i {
        return Err(IrError::NonCausalAttainedMax { query_i, j_star });
    }
    let actual = *row_scores
        .get(j_star)
        .ok_or(IrError::NonCausalAttainedMax { query_i, j_star })?;
    if actual != claimed_max {
        return Err(IrError::UnattainedAttentionMax {
            query_i,
            claimed_max,
            actual_at_j_star: actual,
        });
    }
    let causal_end = (query_i + 1).min(row_scores.len());
    for (j, &s) in row_scores[..causal_end].iter().enumerate() {
        let diff = claimed_max - s;
        check_integer_span(i128::from(diff.abs()))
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
}
