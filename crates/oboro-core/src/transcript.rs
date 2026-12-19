//! Linear, non-`Clone` `SHA-512` Fiat-Shamir transcript (`Transcript512`) and
//! `GR-4` World B (`Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `k = 0` Zero-PoW) accounting.

use core::fmt;

use crate::field::{Ext12M31, ExtensionField, M31_PRIME};
use crate::sha512::Sha512;
use crate::wire::{ArithmeticProfile, RegimeFlags};

/// RBR state-restoration factor `C_lift = 8` in `GR-4` World B.
pub const WORLD_B_C_LIFT: u64 = 8;

/// Maximum total algebraic numerator `N_max,tot = 520,191` clearing `>= 128`-bit World B
/// security at `Q_RO = 2^100, Q_sess = 2^20` over `12-M31` with `grind_bits == 0`.
pub const WORLD_B_MAX_TOTAL_NUMERATOR: u64 = 520_191;

/// Baseline non-lookup rounds `N_other = 107,048` in `Q49-1r`.
pub const WORLD_B_NON_LOOKUP_ROUNDS: u64 = 107_048;

/// Remaining lookup numerator budget `520,191 - 107,048 = 413,143`.
pub const WORLD_B_LOOKUP_BUDGET: u64 = WORLD_B_MAX_TOTAL_NUMERATOR - WORLD_B_NON_LOOKUP_ROUNDS;

/// Phase tag governing Proof-of-Work (`C4` zero-grind invariant) and causal ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChallengePhase {
    Sumcheck,
    Rlc,
    Sz,
    Mask,
    PcsOpening,
}

/// Monotonic barriers in one Fiat–Shamir transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TranscriptStage {
    Init,
    HeaderBound,
    Phase1Roots,
    Phase2Lookups,
    VirtualClaims,
    IopAndMasking,
    PcsFolding,
}

/// Errors emitted by the causal transcript or World B security check.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptError {
    HeaderNotBound,
    UnknownArithmeticProfile {
        byte: u8,
    },
    ChallengeFieldMismatch {
        profile: ArithmeticProfile,
        degree: usize,
    },
    InvalidStageTransition {
        current: TranscriptStage,
        expected: TranscriptStage,
    },
    UnknownRegimeFlags {
        byte: u8,
    },
    LookupChallengeBeforeMuStack,
    IncompletePushforwardRoots {
        remaining: usize,
    },
    UnexpectedPushforwardRoot,
    PrematureBatchRlcSqueeze {
        remaining: usize,
    },
    EmptyClaimBatch,
    EmptyRegistrationWindow,
    GrindForbiddenOnAlgebraicRound {
        phase: ChallengePhase,
        grind_bits: u8,
    },
    OpeningBeforePcsRoot {
        expected_level: u8,
    },
    InvalidPcsLevel {
        level: u8,
    },
    InvalidPcsInterlevel {
        reason: &'static str,
    },
    PublicPcsReductionRequired,
    DomainNotPowerOfTwo {
        domain_size: usize,
    },
    SamplingExhausted,
    WorldBBudgetExceeded {
        total_numerator: u64,
        max_allowed: u64,
    },
    InvalidPcsError {
        eps_pcs: f64,
    },
    InvalidLiftFactor {
        c_lift: u64,
    },
    InsufficientPqQromSecurity {
        achieved_bits: f64,
        required_bits: f64,
    },
}

impl fmt::Display for TranscriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownRegimeFlags { byte } => {
                write!(f, "unknown transcript regime flags {byte:#04x}")
            }
            Self::IncompletePushforwardRoots { remaining } => write!(
                f,
                "lookup phase requires {remaining} more pushforward roots"
            ),
            Self::UnexpectedPushforwardRoot => {
                write!(f, "pushforward root exceeds the declared count")
            }
            Self::UnknownArithmeticProfile { byte } => {
                write!(f, "unknown transcript arithmetic profile {byte:#04x}")
            }
            Self::ChallengeFieldMismatch { profile, degree } => {
                write!(f, "field degree {degree} is incompatible with {profile:?}")
            }
            Self::HeaderNotBound => write!(f, "the wire header must be absorbed first"),
            Self::InvalidStageTransition { current, expected } => {
                write!(f, "transcript stage {current:?}; expected {expected:?}")
            }
            Self::LookupChallengeBeforeMuStack => {
                write!(f, "lookup challenge before phase-2 commitments")
            }
            Self::PrematureBatchRlcSqueeze { remaining } => write!(
                f,
                "batch RLC requires a complete claim batch ({remaining} pending)"
            ),
            Self::EmptyRegistrationWindow => {
                f.write_str("registration requires a nonempty column window")
            }
            Self::EmptyClaimBatch => write!(f, "a claim batch must have at least one entry"),
            Self::GrindForbiddenOnAlgebraicRound { phase, grind_bits } => {
                write!(f, "C4 forbids grind_bits={grind_bits} on {phase:?} rounds")
            }
            Self::OpeningBeforePcsRoot { expected_level } => write!(
                f,
                "NC-0630 requires an unused PCS root at level {expected_level}"
            ),
            Self::InvalidPcsLevel { level } => {
                write!(f, "unexpected or repeated PCS level {level}")
            }
            Self::InvalidPcsInterlevel { reason } => {
                write!(f, "invalid PCS interlevel reduction: {reason}")
            }
            Self::PublicPcsReductionRequired => {
                f.write_str("public PCS reduction cannot open confidential data")
            }
            Self::DomainNotPowerOfTwo { domain_size } => {
                write!(f, "PCS domain size {domain_size} must be a power of two")
            }
            Self::SamplingExhausted => write!(f, "transcript sampling capacity exhausted"),
            Self::WorldBBudgetExceeded {
                total_numerator,
                max_allowed,
            } => write!(
                f,
                "GR-4 numerator {total_numerator} exceeds cap {max_allowed}"
            ),
            Self::InvalidPcsError { eps_pcs } => write!(f, "invalid PCS error bound {eps_pcs}"),
            Self::InvalidLiftFactor { c_lift } => write!(f, "invalid World B lift factor {c_lift}"),
            Self::InsufficientPqQromSecurity {
                achieved_bits,
                required_bits,
            } => write!(
                f,
                "World B achieved {achieved_bits} bits, requires {required_bits}"
            ),
        }
    }
}

impl std::error::Error for TranscriptError {}

#[derive(Debug)]
struct ArmedPcsBarrier {
    level: u8,
    root_seq: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum InterlevelState {
    Available,
    InProgress,
    Finished,
}

/// Linear replay of the public partial sumcheck between consecutive PCS levels.
/// Abandoning a reduction leaves the transcript unable to advance.
#[must_use]
pub struct PcsInterlevelReduction<'a, F> {
    transcript: &'a mut Transcript512,
    round_index: u32,
    row_rounds: u32,
    field: core::marker::PhantomData<F>,
}

impl<F: ExtensionField> PcsInterlevelReduction<'_, F> {
    /// Bind the quadratic round evaluations at 0, 1, 2 and draw its uniform challenge.
    /// Checking the round against the running claim belongs to the verifier.
    pub fn round(&mut self, evaluations: [F; 3]) -> Result<F, TranscriptError> {
        if self.round_index == self.row_rounds {
            return Err(TranscriptError::InvalidPcsInterlevel {
                reason: "all row rounds already consumed",
            });
        }
        let label = self.round_index.to_le_bytes();
        let mut bytes = Vec::with_capacity(3 * F::WIRE_BYTES);
        for value in evaluations {
            value.write_le_bytes(&mut bytes);
        }
        self.transcript
            .event(b"pcs-interlevel-round", &label, &bytes)?;
        let r = self
            .transcript
            .sample_field(b"pcs-interlevel-sumcheck", &label, 0)?;
        self.round_index += 1;
        Ok(r)
    }

    /// Release the successor barrier after exactly the declared number of rounds.
    pub fn finish(self) -> Result<(), TranscriptError> {
        if self.round_index != self.row_rounds {
            return Err(TranscriptError::InvalidPcsInterlevel {
                reason: "incomplete row rounds",
            });
        }
        self.transcript.interlevel = InterlevelState::Finished;
        Ok(())
    }
}

/// Linear one-source offline registration barrier. This state grants only one
/// post-response column draw; it cannot re-enter an inference claim batch.
///
/// ```compile_fail
/// use oboro_core::{Ext12M31, transcript::OriginalMatrixRegistrationCoin};
/// fn reuse(coin: OriginalMatrixRegistrationCoin<Ext12M31>) {
///     let _ = coin.columns(&[1; 64]);
///     let _ = coin.columns(&[2; 64]);
/// }
/// ```
pub struct OriginalMatrixRegistrationCoin<F: ExtensionField> {
    transcript: Transcript512,
    slope: F,
    domain_size: usize,
    count: usize,
}
impl<F: ExtensionField> OriginalMatrixRegistrationCoin<F> {
    pub fn slope(&self) -> F {
        self.slope
    }
    pub fn columns(mut self, response_root: &[u8; 64]) -> Result<Vec<usize>, TranscriptError> {
        self.transcript
            .absorb_pcs_level_root(0, b"complete-masked-response", response_root)?;
        self.transcript
            .squeeze_query_indices(0, b"original-columns", self.domain_size, self.count)
    }
}

/// A linear SHA-512 transcript. Header binding precedes all public data.
/// Phase-1 and optional phase-2 roots close at the first challenge. Batch
/// challenges require the declared number of claims, and each set of PCS
/// queries consumes a fresh, consecutive level commitment.
///
/// ```compile_fail
/// let tr = oboro_core::Transcript512::new(b"proof");
/// let fork = tr.clone();
/// ```
#[derive(Debug)]
pub struct Transcript512 {
    chain: [u8; 64],
    seq: u64,
    stage: TranscriptStage,
    profile: Option<ArithmeticProfile>,
    flags: Option<RegimeFlags>,
    pending_pushforwards: Option<usize>,
    pending_batch_claims: Option<usize>,
    armed_pcs_barrier: Option<ArmedPcsBarrier>,
    next_pcs_level: u16,
    interlevel: InterlevelState,
}

impl Transcript512 {
    /// Initializes a domain-separated chain. The header must be absorbed next.
    pub fn new(domain_separator: &[u8]) -> Self {
        let mut h = Sha512::new();
        h.update(b"OBORO-TRANSCRIPT512-V2:");
        h.update(&(domain_separator.len() as u64).to_le_bytes());
        h.update(domain_separator);
        Self {
            chain: h.finalize(),
            seq: 0,
            stage: TranscriptStage::Init,
            profile: None,
            flags: None,
            pending_pushforwards: None,
            pending_batch_claims: None,
            armed_pcs_barrier: None,
            next_pcs_level: 0,
            interlevel: InterlevelState::Available,
        }
    }

    pub const fn stage(&self) -> TranscriptStage {
        self.stage
    }
    /// Returns the arithmetic profile authenticated by the header barrier.
    pub const fn arithmetic_profile(&self) -> Option<ArithmeticProfile> {
        self.profile
    }

    /// Returns the regime flags authenticated by the header barrier.
    pub const fn regime_flags(&self) -> Option<RegimeFlags> {
        self.flags
    }

    pub const fn sequence(&self) -> u64 {
        self.seq
    }

    fn wrong_stage(&self, expected: TranscriptStage) -> TranscriptError {
        if self.stage == TranscriptStage::Init {
            TranscriptError::HeaderNotBound
        } else {
            TranscriptError::InvalidStageTransition {
                current: self.stage,
                expected,
            }
        }
    }

    // Length-prefix each variable input. Typed events use disjoint domain tags.
    fn event(
        &mut self,
        tag: &[u8],
        label: &[u8],
        bytes: &[u8],
    ) -> Result<[u8; 64], TranscriptError> {
        let seq = self
            .seq
            .checked_add(1)
            .ok_or(TranscriptError::SamplingExhausted)?;
        let mut h = Sha512::new();
        h.update(&self.chain);
        h.update(&seq.to_le_bytes());
        for part in [tag, label, bytes] {
            h.update(&(part.len() as u64).to_le_bytes());
            h.update(part);
        }
        self.chain = h.finalize();
        self.seq = seq;
        Ok(self.chain)
    }

    /// Absorbs the exact 16 bytes validated by the artifact decoder, exactly once.
    pub fn absorb_wire_header(&mut self, header: &[u8; 16]) -> Result<(), TranscriptError> {
        if self.stage != TranscriptStage::Init {
            return Err(self.wrong_stage(TranscriptStage::Init));
        }
        let profile = ArithmeticProfile::from_u8(header[5])
            .ok_or(TranscriptError::UnknownArithmeticProfile { byte: header[5] })?;
        let flags = RegimeFlags::from_bits_checked(header[6])
            .ok_or(TranscriptError::UnknownRegimeFlags { byte: header[6] })?;
        self.event(b"header", b"", header)?;
        self.flags = Some(flags);
        self.profile = Some(profile);
        self.stage = TranscriptStage::HeaderBound;
        Ok(())
    }

    /// Checks the bound header's challenge field before a multi-message operation starts.
    pub fn require_field<F: ExtensionField>(&self) -> Result<(), TranscriptError> {
        let profile = self.profile.ok_or(TranscriptError::HeaderNotBound)?;
        let degree = match profile {
            ArithmeticProfile::ExactCqis16M31Td => 16,
            ArithmeticProfile::ExactCqis12M31WorldB
            | ArithmeticProfile::NativeFp8Ziv
            | ArithmeticProfile::NativeBf16Ziv
            | ArithmeticProfile::NativeMxfp4Ziv => 12,
        };
        if F::DEGREE != degree {
            return Err(TranscriptError::ChallengeFieldMismatch {
                profile,
                degree: F::DEGREE,
            });
        }
        Ok(())
    }

    /// Absorbs a statement field or IOP message without satisfying any typed barrier.
    pub fn absorb_bytes(&mut self, label: &[u8], payload: &[u8]) -> Result<(), TranscriptError> {
        if self.stage == TranscriptStage::Init || self.stage == TranscriptStage::PcsFolding {
            return Err(self.wrong_stage(TranscriptStage::HeaderBound));
        }
        self.event(b"data", label, payload)?;
        Ok(())
    }

    pub fn absorb_u64(&mut self, label: &[u8], value: u64) -> Result<(), TranscriptError> {
        self.absorb_bytes(label, &value.to_le_bytes())
    }
    pub fn absorb_ext12(&mut self, label: &[u8], value: Ext12M31) -> Result<(), TranscriptError> {
        self.require_field::<Ext12M31>()?;
        self.absorb_bytes(label, &value.to_le_bytes())
    }
    pub fn absorb_digest(
        &mut self,
        label: &[u8],
        digest: &[u8; 64],
    ) -> Result<(), TranscriptError> {
        self.absorb_bytes(label, digest)
    }

    /// One nonzero algebraic draw with fixed zero grinding, for a standalone
    /// matrix registration. Absorbing the original root and sampling are atomic.
    pub fn begin_original_matrix_registration<F: ExtensionField>(
        mut self,
        root: &[u8; 64],
        domain_size: usize,
        count: usize,
    ) -> Result<OriginalMatrixRegistrationCoin<F>, TranscriptError> {
        if self.stage != TranscriptStage::HeaderBound {
            return Err(self.wrong_stage(TranscriptStage::HeaderBound));
        }
        self.require_field::<F>()?;
        if !domain_size.is_power_of_two() {
            return Err(TranscriptError::DomainNotPowerOfTwo { domain_size });
        }
        if count == 0 {
            return Err(TranscriptError::EmptyRegistrationWindow);
        }
        self.absorb_phase1_root(b"original-complete-matrix", root)?;
        let slope = retry_nonzero(|attempt| {
            self.sample_field(
                b"nonzero-original-matrix-registration-rlc",
                b"original-row-moment",
                attempt,
            )
        })?;
        Ok(OriginalMatrixRegistrationCoin {
            transcript: self,
            slope,
            domain_size,
            count,
        })
    }

    /// Binds a model, witness or other phase-1 root without arming a PCS opening.
    pub fn absorb_phase1_root(
        &mut self,
        label: &[u8],
        root: &[u8; 64],
    ) -> Result<(), TranscriptError> {
        if !matches!(
            self.stage,
            TranscriptStage::HeaderBound | TranscriptStage::Phase1Roots
        ) {
            return Err(self.wrong_stage(TranscriptStage::Phase1Roots));
        }
        self.event(b"phase1", label, root)?;
        self.stage = TranscriptStage::Phase1Roots;
        Ok(())
    }

    /// Commits the multiplicity root and the relation's prescribed number of
    /// additional pushforward roots. A lookup without pushforwards uses zero.
    pub fn begin_lookup_phase(
        &mut self,
        mu_stack_root: &[u8; 64],
        expected_pushforwards: usize,
    ) -> Result<(), TranscriptError> {
        if self.stage != TranscriptStage::Phase1Roots {
            return Err(self.wrong_stage(TranscriptStage::Phase1Roots));
        }
        self.event(
            b"mu-stack",
            &(expected_pushforwards as u64).to_le_bytes(),
            mu_stack_root,
        )?;
        self.stage = TranscriptStage::Phase2Lookups;
        self.pending_pushforwards = Some(expected_pushforwards);
        Ok(())
    }

    /// Binds one of the declared phase-2 pushforwards, after the multiplicity commitment.
    pub fn absorb_phase2_lookup_root(
        &mut self,
        label: &[u8],
        root: &[u8; 64],
    ) -> Result<(), TranscriptError> {
        if self.stage != TranscriptStage::Phase2Lookups {
            return Err(self.wrong_stage(TranscriptStage::Phase2Lookups));
        }
        let next = self
            .pending_pushforwards
            .and_then(|n| n.checked_sub(1))
            .ok_or(TranscriptError::UnexpectedPushforwardRoot)?;
        self.event(b"pushforward", label, root)?;
        self.pending_pushforwards = Some(next);
        Ok(())
    }

    fn ensure_pushforwards_complete(&self) -> Result<(), TranscriptError> {
        if let Some(remaining @ 1..) = self.pending_pushforwards {
            return Err(TranscriptError::IncompletePushforwardRoots { remaining });
        }
        Ok(())
    }

    /// Check the claim field before binding the batch size or advancing the transcript.
    pub fn begin_typed_claim_batch<F: ExtensionField>(
        &mut self,
        expected_count: usize,
    ) -> Result<(), TranscriptError> {
        self.require_field::<F>()?;
        self.begin_claim_batch(expected_count)
    }

    /// Starts a batch after all request witness roots have been bound. The
    /// caller derives `expected_count = B * G` from the public relation,
    /// including every digit claim from every batched request.
    pub fn begin_claim_batch(&mut self, expected_count: usize) -> Result<(), TranscriptError> {
        self.ensure_pushforwards_complete()?;
        if !matches!(
            self.stage,
            TranscriptStage::Phase1Roots
                | TranscriptStage::Phase2Lookups
                | TranscriptStage::VirtualClaims
        ) || self.pending_batch_claims.is_some()
        {
            return Err(self.wrong_stage(TranscriptStage::Phase1Roots));
        }
        if expected_count == 0 {
            return Err(TranscriptError::EmptyClaimBatch);
        }
        self.event(b"batch", b"", &(expected_count as u64).to_le_bytes())?;
        self.pending_batch_claims = Some(expected_count);
        self.stage = TranscriptStage::VirtualClaims;
        Ok(())
    }

    /// Absorbs exactly one canonical field element and consumes one claim obligation.
    pub fn absorb_virtual_claim<F: ExtensionField>(
        &mut self,
        label: &[u8],
        value: F,
    ) -> Result<(), TranscriptError> {
        let Some(next) = self.pending_batch_claims.and_then(|n| n.checked_sub(1)) else {
            return Err(self.wrong_stage(TranscriptStage::VirtualClaims));
        };
        self.require_field::<F>()?;
        let mut bytes = Vec::new();
        value.write_le_bytes(&mut bytes);
        self.event(b"claim", label, &bytes)?;
        self.pending_batch_claims = Some(next);
        Ok(())
    }

    fn require_complete_batch(&self) -> TranscriptError {
        TranscriptError::PrematureBatchRlcSqueeze {
            remaining: self.pending_batch_claims.unwrap_or(0),
        }
    }

    /// Closes a complete batch and draws the first batch-combination coefficient.
    pub fn squeeze_batch_rlc_challenge<F: ExtensionField>(
        &mut self,
        label: &[u8],
    ) -> Result<F, TranscriptError> {
        if self.stage == TranscriptStage::Init {
            return Err(TranscriptError::HeaderNotBound);
        }
        self.ensure_pushforwards_complete()?;
        if self.pending_batch_claims != Some(0) {
            return Err(self.require_complete_batch());
        }
        self.require_field::<F>()?;
        let value = self.sample_field(b"batch-rlc", label, 0)?;
        self.pending_batch_claims = None;
        self.stage = TranscriptStage::IopAndMasking;
        Ok(value)
    }

    /// Samples a lookup coefficient after the phase-2 root barrier.
    pub fn squeeze_lookup_challenge<F: ExtensionField>(
        &mut self,
        label: &[u8],
    ) -> Result<F, TranscriptError> {
        self.squeeze_ext(ChallengePhase::Sz, label)
    }

    /// Checks causal state and prohibits grinding on every algebraic challenge.
    pub fn validate_phase(
        &self,
        phase: ChallengePhase,
        grind_bits: u8,
    ) -> Result<(), TranscriptError> {
        if grind_bits != 0 && phase != ChallengePhase::PcsOpening {
            return Err(TranscriptError::GrindForbiddenOnAlgebraicRound { phase, grind_bits });
        }
        if self.stage == TranscriptStage::Init {
            return Err(TranscriptError::HeaderNotBound);
        }
        self.ensure_pushforwards_complete()?;
        match phase {
            ChallengePhase::PcsOpening => {
                if self.armed_pcs_barrier.is_none() {
                    return Err(TranscriptError::OpeningBeforePcsRoot {
                        expected_level: self.next_pcs_level.min(255) as u8,
                    });
                }
            }
            ChallengePhase::Rlc if self.stage != TranscriptStage::IopAndMasking => {
                return Err(self.require_complete_batch())
            }
            ChallengePhase::Sz if self.pending_pushforwards.is_none() => {
                return Err(TranscriptError::LookupChallengeBeforeMuStack)
            }
            ChallengePhase::Mask if self.stage != TranscriptStage::IopAndMasking => {
                return Err(self.wrong_stage(TranscriptStage::IopAndMasking))
            }
            _ if self.stage < TranscriptStage::Phase1Roots
                || self.stage == TranscriptStage::PcsFolding =>
            {
                return Err(self.wrong_stage(TranscriptStage::Phase1Roots))
            }
            _ if self.pending_batch_claims.is_some() => return Err(self.require_complete_batch()),
            _ => {}
        }
        Ok(())
    }

    fn field_domain<F: ExtensionField>(
        &mut self,
        phase: ChallengePhase,
        grind_bits: u8,
    ) -> Result<&'static [u8], TranscriptError> {
        self.validate_phase(phase, grind_bits)?;
        self.require_field::<F>()?;
        let domain: &[u8] = match phase {
            ChallengePhase::Sumcheck => b"sumcheck",
            ChallengePhase::Rlc => b"rlc",
            ChallengePhase::Sz => b"sz",
            ChallengePhase::Mask => b"mask",
            ChallengePhase::PcsOpening => {
                return Err(self.wrong_stage(TranscriptStage::IopAndMasking))
            }
        };
        // The row selector r_j precedes digit claims; drawing it closes phase-1 roots.
        self.stage = self.stage.max(TranscriptStage::VirtualClaims);
        Ok(domain)
    }

    // Each XOF block is a separately ratcheted SHA-512 query. Reject p on each
    // 31-bit word and include the degree and retry number in the query domain.
    fn sample_field<F: ExtensionField>(
        &mut self,
        domain: &[u8],
        label: &[u8],
        attempt: u64,
    ) -> Result<F, TranscriptError> {
        let mut context = Vec::from(domain);
        context.extend_from_slice(&(F::DEGREE as u64).to_le_bytes());
        context.extend_from_slice(&attempt.to_le_bytes());
        let mut bytes = Vec::new();
        while bytes.len() < F::WIRE_BYTES {
            let block = self.event(b"field", label, &context)?;
            for chunk in block.chunks_exact(4) {
                let candidate =
                    u32::from_le_bytes(chunk.try_into().expect("four-byte chunk")) & M31_PRIME;
                if candidate < M31_PRIME {
                    bytes.extend_from_slice(&candidate.to_le_bytes());
                    if bytes.len() == F::WIRE_BYTES {
                        break;
                    }
                }
            }
        }
        F::read_le_bytes(&bytes).ok_or(TranscriptError::SamplingExhausted)
    }

    /// Draws a uniform challenge from the protocol's selected extension field.
    pub fn squeeze_ext<F: ExtensionField>(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
    ) -> Result<F, TranscriptError> {
        let domain = self.field_domain::<F>(phase, 0)?;
        self.sample_field(domain, label, 0)
    }

    /// Draws a uniform nonzero challenge; the full extension candidate is resampled on zero.
    pub fn squeeze_nonzero_ext<F: ExtensionField>(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
    ) -> Result<F, TranscriptError> {
        let domain = self.field_domain::<F>(phase, 0)?;
        let mut nonzero_domain = Vec::from(b"nonzero-".as_slice());
        nonzero_domain.extend_from_slice(domain);
        retry_nonzero(|attempt| self.sample_field(&nonzero_domain, label, attempt))
    }

    pub fn squeeze_ext12(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
    ) -> Result<Ext12M31, TranscriptError> {
        self.squeeze_ext(phase, label)
    }

    pub fn squeeze_ext12_with_grind(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
        grind_bits: u8,
    ) -> Result<Ext12M31, TranscriptError> {
        let domain = self.field_domain::<Ext12M31>(phase, grind_bits)?;
        self.sample_field(domain, label, 0)
    }

    /// Batch already authenticated predecessor symbols in canonical query order.
    /// Bind all symbols before sampling an independent uniform multiplier for each.
    /// The separate running claim has fixed multiplier one and must already be bound.
    pub fn begin_pcs_interlevel<F: ExtensionField>(
        &mut self,
        level: u8,
        claims: &[F],
        row_rounds: u32,
    ) -> Result<(PcsInterlevelReduction<'_, F>, Vec<F>), TranscriptError> {
        self.require_field::<F>()?;
        if self
            .flags
            .is_some_and(|flags| flags.contains(RegimeFlags::ZK_TV0))
        {
            return Err(TranscriptError::PublicPcsReductionRequired);
        }
        if self.stage != TranscriptStage::PcsFolding
            || self.armed_pcs_barrier.is_some()
            || u16::from(level) + 1 != self.next_pcs_level
            || self.interlevel != InterlevelState::Available
        {
            return Err(TranscriptError::InvalidPcsLevel { level });
        }
        if claims.is_empty() || row_rounds == 0 {
            return Err(TranscriptError::InvalidPcsInterlevel {
                reason: "requires predecessor symbols and successor row rounds",
            });
        }
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(claims.len())
            .map_err(|_| TranscriptError::SamplingExhausted)?;
        let mut hash = Sha512::new();
        hash.update(&[level, F::DEGREE as u8]);
        hash.update(&row_rounds.to_le_bytes());
        hash.update(&(claims.len() as u64).to_le_bytes());
        let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
        for &claim in claims {
            bytes.clear();
            claim.write_le_bytes(&mut bytes);
            hash.update(&bytes);
        }
        self.interlevel = InterlevelState::InProgress;
        self.event(b"pcs-interlevel-symbols", b"", &hash.finalize())?;
        for index in 0..claims.len() {
            weights.push(self.sample_field(
                b"pcs-interlevel-rlc",
                &(index as u64).to_le_bytes(),
                0,
            )?);
        }
        Ok((
            PcsInterlevelReduction {
                transcript: self,
                round_index: 0,
                row_rounds,
                field: core::marker::PhantomData,
            },
            weights,
        ))
    }

    /// Arms exactly one PCS query at `level`. Levels start at zero and cannot be replayed.
    pub fn absorb_pcs_level_root(
        &mut self,
        level: u8,
        label: &[u8],
        root: &[u8; 64],
    ) -> Result<(), TranscriptError> {
        self.ensure_pushforwards_complete()?;
        if self.stage < TranscriptStage::Phase1Roots {
            return Err(self.wrong_stage(TranscriptStage::Phase1Roots));
        }
        if self.pending_batch_claims.is_some() {
            return Err(self.require_complete_batch());
        }
        if self.armed_pcs_barrier.is_some()
            || u16::from(level) != self.next_pcs_level
            || self.interlevel == InterlevelState::InProgress
        {
            return Err(TranscriptError::InvalidPcsLevel { level });
        }
        self.event(&[b'P', level], label, root)?;
        self.armed_pcs_barrier = Some(ArmedPcsBarrier {
            level,
            root_seq: self.seq,
        });
        self.stage = TranscriptStage::PcsFolding;
        Ok(())
    }

    /// Consumes the matching level barrier and samples indices uniformly with replacement.
    pub fn squeeze_query_indices(
        &mut self,
        level: u8,
        label: &[u8],
        domain_size: usize,
        count: usize,
    ) -> Result<Vec<usize>, TranscriptError> {
        if self.stage == TranscriptStage::Init {
            return Err(TranscriptError::HeaderNotBound);
        }
        if !self
            .armed_pcs_barrier
            .as_ref()
            .is_some_and(|b| b.level == level && b.root_seq == self.seq)
        {
            return Err(TranscriptError::OpeningBeforePcsRoot {
                expected_level: level,
            });
        }
        if !domain_size.is_power_of_two() {
            return Err(TranscriptError::DomainNotPowerOfTwo { domain_size });
        }
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| TranscriptError::SamplingExhausted)?;
        self.armed_pcs_barrier = None;
        self.next_pcs_level += 1;
        self.interlevel = InterlevelState::Available;
        let mut params = [0; 16];
        params[..8].copy_from_slice(&(domain_size as u64).to_le_bytes());
        params[8..].copy_from_slice(&(count as u64).to_le_bytes());
        self.event(b"pcs-queries", label, &params)?;
        while out.len() < count {
            let block = self.event(b"indices", label, &[level])?;
            for chunk in block.chunks_exact(8).take(count - out.len()) {
                let word = u64::from_le_bytes(chunk.try_into().expect("eight-byte chunk"));
                out.push((word as usize) & (domain_size - 1));
            }
        }
        Ok(out)
    }
}

fn retry_nonzero<F: ExtensionField>(
    mut sample: impl FnMut(u64) -> Result<F, TranscriptError>,
) -> Result<F, TranscriptError> {
    let mut attempt = 0u64;
    loop {
        let value = sample(attempt)?;
        if value != F::ZERO {
            return Ok(value);
        }
        attempt = attempt
            .checked_add(1)
            .ok_or(TranscriptError::SamplingExhausted)?;
    }
}

const WORLD_B_SECURITY_BITS: i32 = 128;
/// Required post-quantum security for the World B profile.
pub const WORLD_B_MIN_SECURITY_BITS: f64 = WORLD_B_SECURITY_BITS as f64;

/// Returns `2^exponent` as an IEEE 754 binary64 value. Exponents from
/// `-1074` through `1023` are represented exactly. Smaller exponents
/// round to positive zero (including the halfway case at `-1075`), and
/// larger exponents overflow to positive infinity.
pub fn binary64_power_of_two(exponent: i32) -> f64 {
    match exponent {
        ..=-1075 => 0.0,
        -1074..=-1023 => f64::from_bits(1 << (exponent + 1074)),
        -1022..=1023 => f64::from_bits(((exponent + 1023) as u64) << 52),
        _ => f64::INFINITY,
    }
}

/// One rounding step toward positive infinity for a nonnegative error bound.
/// Includes underflow to zero and overflow to infinity (MSRV 1.80).
pub fn round_error_up(value: f64) -> f64 {
    debug_assert!(value >= 0.0);
    if value.is_infinite() {
        value
    } else {
        f64::from_bits(value.abs().to_bits() + 1)
    }
}

/// Upper bound on `numerator / p^12` for a nonnegative numerator upper bound.
pub fn ext12_error_upper_bound(numerator: f64) -> f64 {
    if numerator == 0.0 {
        return 0.0;
    }
    // Bernoulli: (1 - 2^-31)^12 >= 1 - 12 * 2^-31. The RHS is exactly dyadic.
    let p12_lower = binary64_power_of_two(372) * (1.0 - 12.0 * binary64_power_of_two(-31));
    round_error_up(numerator / p12_lower)
}

/// Conservative `GR-4` World B multi-session PQ-QROM accounting for Zero-PoW.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QromWorldBBudget {
    pub total_numerator: u64,
    pub security_bits: f64,
}

impl QromWorldBBudget {
    /// Computes the conservative World B soundness-error bound for policy evaluation.
    /// The caller must enforce a security threshold before accepting a proof.
    pub fn zero_pow_error_bound(
        total_numerator: u64,
        eps_pcs: f64,
        c_lift: u64,
    ) -> Result<f64, TranscriptError> {
        if !eps_pcs.is_finite() || eps_pcs < 0.0 {
            return Err(TranscriptError::InvalidPcsError { eps_pcs });
        }
        if c_lift < WORLD_B_C_LIFT {
            return Err(TranscriptError::InvalidLiftFactor { c_lift });
        }
        if total_numerator > WORLD_B_MAX_TOTAL_NUMERATOR {
            return Err(TranscriptError::WorldBBudgetExceeded {
                total_numerator,
                max_allowed: WORLD_B_MAX_TOTAL_NUMERATOR,
            });
        }
        // (2^101 + 1)^2 <= 2^202 * (1 + 2^-99). The latter correction
        // rounds to 1 in binary64, so use the next representable value.
        let amplification = binary64_power_of_two(222) * round_error_up(1.0);
        let lift = round_error_up(round_error_up(c_lift as f64) * amplification);
        let algebraic = ext12_error_upper_bound(total_numerator as f64);
        let unlifted = algebraic + eps_pcs;
        let eps = if unlifted == 0.0 {
            0.0
        } else {
            round_error_up(lift * round_error_up(unlifted))
        };
        Ok(eps)
    }

    /// Accept only if the upper bound on
    /// `C_lift * 2^20 * (2^101 + 1)^2 * (total_numerator / p^12 + eps_pcs)`
    /// is at most `2^-128`. The caller supplies an upper bound on PCS error.
    /// The floating-point logarithm is for reporting only.
    pub fn evaluate_zero_pow_with_pcs(
        total_numerator: u64,
        eps_pcs: f64,
        c_lift: u64,
    ) -> Result<Self, TranscriptError> {
        let eps = Self::zero_pow_error_bound(total_numerator, eps_pcs, c_lift)?;
        let security_bits = -eps.log2();
        if !(eps.is_finite() && eps > 0.0 && eps <= binary64_power_of_two(-WORLD_B_SECURITY_BITS)) {
            return Err(TranscriptError::InsufficientPqQromSecurity {
                achieved_bits: security_bits,
                required_bits: WORLD_B_MIN_SECURITY_BITS,
            });
        }
        Ok(Self {
            total_numerator,
            security_bits,
        })
    }

    /// Check the canonical World B lift and the `2^-360` PCS allowance.
    pub fn evaluate_zero_pow(total_numerator: u64) -> Result<Self, TranscriptError> {
        Self::evaluate_zero_pow_with_pcs(
            total_numerator,
            binary64_power_of_two(-360),
            WORLD_B_C_LIFT,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind_header(tr: &mut Transcript512, profile: ArithmeticProfile) {
        use crate::{ObroHeader, RegimeFlags};
        let header = ObroHeader::new(profile, RegimeFlags::default_zk_cached(), 0);
        tr.absorb_wire_header(&header.encode()).unwrap();
    }

    #[test]
    fn original_matrix_registration_closes_the_original_root_then_the_response() {
        let header = || {
            let mut tr = Transcript512::new(b"original-matrix");
            bind_header(&mut tr, ArithmeticProfile::ExactCqis12M31WorldB);
            tr
        };
        let draw =
            |root| header().begin_original_matrix_registration::<Ext12M31>(&[root; 64], 1024, 17);
        assert!(Transcript512::new(b"original-matrix")
            .begin_original_matrix_registration::<Ext12M31>(&[1; 64], 1024, 17)
            .is_err());
        assert!(matches!(
            header().begin_original_matrix_registration::<crate::Ext16M31>(&[1; 64], 1024, 17),
            Err(TranscriptError::ChallengeFieldMismatch { .. })
        ));
        assert!(matches!(
            header().begin_original_matrix_registration::<Ext12M31>(&[1; 64], 1024, 0),
            Err(TranscriptError::EmptyRegistrationWindow)
        ));
        let mut late = header();
        late.absorb_phase1_root(b"already-committed", &[1; 64])
            .unwrap();
        assert!(late
            .begin_original_matrix_registration::<Ext12M31>(&[2; 64], 1024, 17)
            .is_err());
        let coin = draw(1).unwrap();
        assert_ne!(coin.slope(), Ext12M31::ZERO);
        assert_ne!(coin.slope(), draw(2).unwrap().slope());
        let first = coin.columns(&[3; 64]).unwrap();
        assert_eq!(first, draw(1).unwrap().columns(&[3; 64]).unwrap());
        assert_ne!(first, draw(1).unwrap().columns(&[4; 64]).unwrap());
        assert_eq!(first.len(), 17);
    }

    #[test]
    fn header_lookup_and_claim_barriers_are_monotonic() {
        let mut tr = Transcript512::new(b"proof");
        assert_eq!(
            tr.absorb_digest(b"public", &[1; 64]),
            Err(TranscriptError::HeaderNotBound)
        );
        assert_eq!(
            tr.squeeze_ext12(ChallengePhase::Sumcheck, b"r"),
            Err(TranscriptError::HeaderNotBound)
        );
        assert_eq!(tr.regime_flags(), None);
        let mut bad = [0; 16];
        bad[5] = ArithmeticProfile::ExactCqis12M31WorldB as u8;
        bad[6] = 0xff;
        assert_eq!(
            tr.absorb_wire_header(&bad),
            Err(TranscriptError::UnknownRegimeFlags { byte: 0xff })
        );
        bind_header(&mut tr, ArithmeticProfile::ExactCqis12M31WorldB);
        assert_eq!(tr.regime_flags(), Some(RegimeFlags::default_zk_cached()));
        assert!(tr.absorb_wire_header(&[0; 16]).is_err());
        assert!(tr.squeeze_ext12(ChallengePhase::Sumcheck, b"r").is_err());
        tr.absorb_phase1_root(b"wit_root", &[1; 64]).unwrap();
        tr.absorb_bytes(b"phase2", &[2; 64]).unwrap();
        assert_eq!(
            tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha"),
            Err(TranscriptError::LookupChallengeBeforeMuStack)
        );
        assert_eq!(
            tr.squeeze_ext12(ChallengePhase::Sz, b"alpha"),
            Err(TranscriptError::LookupChallengeBeforeMuStack)
        );
        assert!(tr
            .absorb_phase2_lookup_root(b"pushforward-only", &[2; 64])
            .is_err());
        assert_eq!(
            tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha"),
            Err(TranscriptError::LookupChallengeBeforeMuStack)
        );
        tr.begin_lookup_phase(&[2; 64], 2).unwrap();
        assert!(tr.begin_lookup_phase(&[0; 64], 0).is_err());
        tr.absorb_phase2_lookup_root(b"pushforward-0", &[3; 64])
            .unwrap();
        let incomplete = TranscriptError::IncompletePushforwardRoots { remaining: 1 };
        for phase in [
            ChallengePhase::Sumcheck,
            ChallengePhase::Sz,
            ChallengePhase::Mask,
            ChallengePhase::Rlc,
        ] {
            assert_eq!(tr.squeeze_ext12(phase, b"x"), Err(incomplete.clone()));
        }
        assert_eq!(
            tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha"),
            Err(incomplete.clone())
        );
        assert_eq!(tr.begin_claim_batch(1), Err(incomplete.clone()));
        assert_eq!(
            tr.absorb_pcs_level_root(0, b"root", &[0; 64]),
            Err(incomplete)
        );
        tr.absorb_phase2_lookup_root(b"M_mpush", &[3; 64]).unwrap();
        assert_eq!(
            tr.absorb_phase2_lookup_root(b"extra", &[4; 64]),
            Err(TranscriptError::UnexpectedPushforwardRoot)
        );
        tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha").unwrap();
        assert!(tr.absorb_phase2_lookup_root(b"late", &[4; 64]).is_err());
        assert!(tr.absorb_phase1_root(b"late", &[4; 64]).is_err());
        tr.squeeze_ext12(ChallengePhase::Sumcheck, b"r_j").unwrap();
        assert!(tr.squeeze_ext12(ChallengePhase::Rlc, b"beta").is_err());
        assert!(tr.begin_claim_batch(0).is_err());
        tr.begin_claim_batch(2).unwrap();
        tr.absorb_virtual_claim(b"y0", Ext12M31::W).unwrap();
        tr.absorb_ext12(b"y1", Ext12M31::ONE).unwrap();
        assert!(tr.begin_claim_batch(1).is_err());
        assert_eq!(
            tr.squeeze_batch_rlc_challenge::<Ext12M31>(b"beta"),
            Err(TranscriptError::PrematureBatchRlcSqueeze { remaining: 1 })
        );
        assert_eq!(
            tr.squeeze_ext12(ChallengePhase::Rlc, b"beta"),
            Err(TranscriptError::PrematureBatchRlcSqueeze { remaining: 1 })
        );
        assert!(tr.absorb_pcs_level_root(0, b"root", &[2; 64]).is_err());
        tr.absorb_virtual_claim(b"y1", Ext12M31::ONE).unwrap();
        assert!(tr.absorb_virtual_claim(b"extra", Ext12M31::ONE).is_err());
        tr.squeeze_batch_rlc_challenge::<Ext12M31>(b"beta").unwrap();
        assert!(tr.begin_claim_batch(2).is_err());
        assert!(tr
            .squeeze_batch_rlc_challenge::<Ext12M31>(b"again")
            .is_err());
        assert_eq!(tr.stage(), TranscriptStage::IopAndMasking);
    }

    #[test]
    fn zero_pushforward_lookup_still_binds_multiplicity_root() {
        let sample = |root| {
            let mut tr = Transcript512::new(b"lookup");
            bind_header(&mut tr, ArithmeticProfile::ExactCqis12M31WorldB);
            tr.absorb_phase1_root(b"wit_root", &[1; 64]).unwrap();
            tr.begin_lookup_phase(&root, 0).unwrap();
            tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha").unwrap()
        };
        assert_ne!(sample([2; 64]), sample([3; 64]));
    }

    #[test]
    fn c4_and_single_use_per_level_pcs_barriers() {
        let mut tr = Transcript512::new(b"pcs");
        bind_header(&mut tr, ArithmeticProfile::ExactCqis12M31WorldB);
        tr.absorb_phase1_root(b"model_root", &[1; 64]).unwrap();
        for phase in [
            ChallengePhase::Sumcheck,
            ChallengePhase::Rlc,
            ChallengePhase::Sz,
            ChallengePhase::Mask,
        ] {
            assert_eq!(
                tr.squeeze_ext12_with_grind(phase, b"x", 1),
                Err(TranscriptError::GrindForbiddenOnAlgebraicRound {
                    phase,
                    grind_bits: 1
                })
            );
        }
        let missing = |level| TranscriptError::OpeningBeforePcsRoot {
            expected_level: level,
        };
        assert_eq!(tr.squeeze_query_indices(0, b"q", 64, 10), Err(missing(0)));
        tr.absorb_pcs_level_root(0, b"root", &[1; 64]).unwrap();
        assert!(tr.squeeze_ext12(ChallengePhase::PcsOpening, b"q").is_err());
        assert_eq!(tr.squeeze_query_indices(1, b"q", 64, 10), Err(missing(1)));
        assert!(tr.absorb_pcs_level_root(1, b"root", &[1; 64]).is_err());
        let first = tr.squeeze_query_indices(0, b"q", 64, 10).unwrap();
        assert_eq!(tr.squeeze_query_indices(0, b"q", 64, 10), Err(missing(0)));
        assert!(tr.absorb_pcs_level_root(0, b"root", &[1; 64]).is_err());
        tr.absorb_pcs_level_root(1, b"root", &[1; 64]).unwrap();
        let second = tr.squeeze_query_indices(1, b"q", 64, 10).unwrap();
        assert_ne!(first, second);
        assert!(first.iter().chain(&second).all(|&x| x < 64));
    }

    #[test]
    fn interlevel_batch_binds_all_symbols_before_its_first_weight_and_each_round_before_its_draw() {
        fn run<F: ExtensionField>(
            profile: ArithmeticProfile,
            symbols: &[F],
            first_round: [F; 3],
        ) -> (Vec<F>, [F; 2]) {
            let mut tr = interlevel_transcript(profile, RegimeFlags::from_bits_checked(0).unwrap());
            tr.squeeze_query_indices(0, b"predecessor", 8, 2).unwrap();
            let (mut reduction, weights) = tr.begin_pcs_interlevel(0, symbols, 2).unwrap();
            let a = reduction.round(first_round).unwrap();
            let b = reduction.round([F::ONE; 3]).unwrap();
            assert!(reduction.round([F::ZERO; 3]).is_err());
            reduction.finish().unwrap();
            assert!(tr.begin_pcs_interlevel(0, symbols, 2).is_err());
            tr.absorb_pcs_level_root(1, b"terminal", &[1; 64]).unwrap();
            (weights, [a, b])
        }
        fn check<F: ExtensionField>(profile: ArithmeticProfile) {
            let symbols = [F::ONE, F::from_i64(2)];
            let first_round = [F::ONE; 3];
            let (weights, draws) = run(profile, &symbols, first_round);
            assert_eq!(weights.len(), symbols.len());
            assert_ne!(weights[0], weights[1]);
            assert_eq!(
                run(profile, &symbols, first_round),
                (weights.clone(), draws)
            );
            let (modified_weights, _) = run(profile, &[symbols[0], F::ZERO], first_round);
            assert_ne!(weights[0], modified_weights[0]);
            let (same_weights, modified_draws) = run(profile, &symbols, [F::ONE, F::ONE, F::ZERO]);
            assert_eq!(weights, same_weights);
            assert_ne!(draws[0], modified_draws[0]);
            assert_ne!(draws[1], modified_draws[1]);
        }
        check::<Ext12M31>(ArithmeticProfile::ExactCqis12M31WorldB);
        check::<crate::Ext16M31>(ArithmeticProfile::ExactCqis16M31Td);
    }

    fn interlevel_transcript(profile: ArithmeticProfile, flags: RegimeFlags) -> Transcript512 {
        let mut tr = Transcript512::new(b"interlevel");
        tr.absorb_wire_header(&crate::ObroHeader::new(profile, flags, 0).encode())
            .unwrap();
        tr.absorb_phase1_root(b"model", &[1; 64]).unwrap();
        tr.absorb_pcs_level_root(0, b"both-roots", &[7; 64])
            .unwrap();
        tr
    }

    #[test]
    fn abandoned_interlevel_reductions_block_the_successor() {
        let symbols = [Ext12M31::ONE];
        let profile = ArithmeticProfile::ExactCqis12M31WorldB;
        let flags = RegimeFlags::from_bits_checked(0).unwrap();
        for try_finish in [false, true] {
            let mut tr = interlevel_transcript(profile, flags);
            assert!(tr.begin_pcs_interlevel(0, &symbols, 2).is_err());
            tr.squeeze_query_indices(0, b"predecessor", 8, 1).unwrap();
            assert!(tr.begin_pcs_interlevel(1, &symbols, 2).is_err());
            assert!(tr.begin_pcs_interlevel::<Ext12M31>(0, &[], 2).is_err());
            assert!(tr.begin_pcs_interlevel(0, &symbols, 0).is_err());
            assert!(tr
                .begin_pcs_interlevel(0, &[crate::Ext16M31::ONE], 2)
                .is_err());
            {
                let (mut reduction, _) = tr.begin_pcs_interlevel(0, &symbols, 2).unwrap();
                reduction.round([Ext12M31::ZERO; 3]).unwrap();
                if try_finish {
                    assert!(reduction.finish().is_err());
                }
            }
            assert!(tr.begin_pcs_interlevel(0, &symbols, 2).is_err());
            assert!(tr.absorb_pcs_level_root(1, b"successor", &[3; 64]).is_err());
        }
        let mut tr = interlevel_transcript(profile, RegimeFlags::default_zk_cached());
        tr.squeeze_query_indices(0, b"predecessor", 8, 1).unwrap();
        assert!(matches!(
            tr.begin_pcs_interlevel(0, &symbols, 2),
            Err(TranscriptError::PublicPcsReductionRequired)
        ));
    }

    #[test]
    fn ext16_rejects_p_and_discards_the_unused_retry_words() {
        use crate::Ext16M31;
        let mut tr = Transcript512::new(b"sample");
        bind_header(&mut tr, ArithmeticProfile::ExactCqis16M31Td);
        tr.absorb_phase1_root(b"wit_root", &[7; 64]).unwrap();
        // Fixed SHA-512 vector. The second word in event 3 is 0x7fff_ffff.
        let label = 51_017_018_u64.to_le_bytes();
        let first = tr
            .squeeze_ext::<Ext16M31>(ChallengePhase::Sumcheck, &label)
            .unwrap();
        assert_eq!(tr.sequence(), 4);
        assert_eq!(
            first.to_m31_limbs().map(|x| x.value()),
            [
                0x1dc9_a99c,
                0x7158_a589,
                0x294a_ba93,
                0x5a3f_fd39,
                0x57e9_9d08,
                0x1302_c4a8,
                0x3f6b_c8c6,
                0x2624_b0ac,
                0x2954_c080,
                0x1118_3b55,
                0x1b82_d2ca,
                0x0d9e_28bf,
                0x14d6_b4dc,
                0x6c56_0a5b,
                0x7769_4a2f,
                0x205f_50dd,
            ]
        );
        let next = tr
            .squeeze_ext::<Ext16M31>(ChallengePhase::Sumcheck, &label)
            .unwrap();
        assert_eq!(tr.sequence(), 5);
        assert_eq!(next.to_m31_limbs()[0].value(), 0x79bf_2199);
    }

    #[test]
    fn nonzero_sampling_retries_with_a_fresh_counter_and_domain() {
        let mut seen = Vec::new();
        let sample = retry_nonzero(|attempt| {
            seen.push(attempt);
            Ok(if attempt < 2 {
                Ext12M31::ZERO
            } else {
                Ext12M31::W
            })
        })
        .unwrap();
        assert_eq!(seen, [0, 1, 2]);
        assert_eq!(sample, Ext12M31::W);
        let init = || {
            let mut tr = Transcript512::new(b"sample");
            bind_header(&mut tr, ArithmeticProfile::ExactCqis16M31Td);
            tr.absorb_phase1_root(b"wit_root", &[7; 64]).unwrap();
            tr
        };
        use crate::Ext16M31;
        let mut tr = init();
        assert!(matches!(
            tr.squeeze_ext12(ChallengePhase::Sumcheck, b"r"),
            Err(TranscriptError::ChallengeFieldMismatch { degree: 12, .. })
        ));
        assert_eq!(tr.stage(), TranscriptStage::Phase1Roots);
        let x = init()
            .squeeze_ext::<Ext16M31>(ChallengePhase::Sumcheck, b"r")
            .unwrap();
        let y = init()
            .squeeze_nonzero_ext::<Ext16M31>(ChallengePhase::Sumcheck, b"r")
            .unwrap();
        assert_ne!(x, y);
        assert_ne!(y, Ext16M31::ZERO);
        assert_eq!(
            y,
            init()
                .squeeze_nonzero_ext::<Ext16M31>(ChallengePhase::Sumcheck, b"r")
                .unwrap()
        );
    }

    #[test]
    fn q49_1r_world_b_zero_pow_margins() {
        // Base Q49-1r s=7: 264,742 -> 128.96b; B-Sync B=64 2-inst: 436,258 -> >= 128.24b.
        let base = QromWorldBBudget::evaluate_zero_pow(264_742).unwrap();
        assert!(base.security_bits > 128.95 && base.security_bits < 128.98);

        let bsync = QromWorldBBudget::evaluate_zero_pow(436_258).unwrap();
        assert!(bsync.security_bits > 128.20);

        let cap = QromWorldBBudget::evaluate_zero_pow(WORLD_B_MAX_TOTAL_NUMERATOR).unwrap();
        assert!(cap.security_bits >= 128.0);

        assert!(QromWorldBBudget::evaluate_zero_pow(WORLD_B_MAX_TOTAL_NUMERATOR + 1).is_err());
    }
}
