//! Single full-bucket digit projection, on the linear V2 witness-mask transcript.
use super::{
    eval_deg2_from_012, private_v2::PrivateManifestBinding, replay_private_witness_mask_prefix_v2,
    ObmCertificate, ObmDecodeMode, PrivateLookupPlanV2, VerifyError,
};
use oboro_core::{
    wire::PrivateInferenceInputV2, ArithmeticProfile, ChallengePhase, ExtensionField,
    Transcript512, TranscriptError, WireCursor, WireLimits,
};

/// Loaded from the authenticated compiled IR by the verifier. Physical registered
/// columns use (j_low,k), with k the fast axis and registered rows covering j_high.
/// Transposed embedding tables and ragged, clipped or multi-source gates require
/// different layouts. The OBRM carries the IR digest, not a decoded gate schedule.
#[derive(Clone, Copy, Debug)]
pub struct PrivateDigitProjectionV2 {
    pub source_id: u32,
    pub block_id: u32,
    pub groups: u8,
    pub input_width: u32,
    pub output_width: u32,
}

pub struct PrivateSingleDigitVerifierV2<'a> {
    expected: &'a PrivateInferenceInputV2,
    pub(super) gate: PrivateDigitProjectionV2,
    log_t: u8,
    log_j: u8,
    log_k: u8,
    limits: WireLimits,
}

/// Public verifier coins, in least-significant-coordinate-first order per axis.
pub struct PrivateDigitChallengesV2<F> {
    pub time: Vec<F>,
    pub output: Vec<F>,
    pub input: Vec<F>,
    pub digit_beta: F,
    pub psc_y: F,
    pub ood_gamma: F,
}

/// One quadratic projection reduced to its masked terminal evaluation. This
/// state cannot authorize a PCS draw. It exposes only verifier challenges.
#[must_use]
pub struct PrivateDigitReductionV2<'a, F> {
    transcript: Transcript512,
    coins: PrivateDigitChallengesV2<F>,
    groups: usize,
    coupled_target: F,
    pub(super) witness_root: [u8; 64],
    following: WireCursor<'a>,
}

impl<'a, F: ExtensionField> PrivateDigitReductionV2<'a, F> {
    pub(super) fn read_fold_section(&mut self) -> Result<WireCursor<'a>, VerifyError> {
        Ok(self.following.read_section(4)?.1)
    }

    pub(super) fn into_pcs_parts(
        self,
    ) -> (Transcript512, PrivateDigitChallengesV2<F>, WireCursor<'a>) {
        (self.transcript, self.coins, self.following)
    }

    pub fn challenges(&self) -> &PrivateDigitChallengesV2<F> {
        &self.coins
    }

    pub fn transcript(&self) -> &Transcript512 {
        &self.transcript
    }

    /// Byte count after Section 3, still awaiting PCS verification.
    pub fn remaining_bytes(&self) -> usize {
        self.following.remaining()
    }

    /// Check only the terminal field equation at the replayed coins, using
    /// already supplied PSC-masked digit/weight evaluations and the value of
    /// the coupled U + gamma*R_ood row. Authentication of all these evaluations,
    /// the Stele-U subspace, and their prescribed mask folding is still required.
    /// No consistency with registered columns follows from this equality alone.
    pub fn check_supplied_masked_endpoint(
        &self,
        digits: &[F],
        weight: F,
        stele_ood: F,
    ) -> Result<(), VerifyError> {
        if digits.len() != self.groups
            || fold(digits, self.coins.digit_beta) * weight + stele_ood != self.coupled_target
        {
            return Err(VerifyError::TerminalPscIdentityFailed);
        }
        Ok(())
    }
}

fn fold<F: ExtensionField>(values: &[F], beta: F) -> F {
    values.iter().rev().fold(F::ZERO, |sum, &x| sum * beta + x)
}

fn read_scalar<F: ExtensionField>(c: &mut WireCursor<'_>) -> Result<F, VerifyError> {
    F::read_le_bytes(c.read_exact(F::WIRE_BYTES)?).ok_or(VerifyError::MalformedPayload {
        reason: "non-canonical field word in private digit reduction",
    })
}

fn read_triple<F: ExtensionField>(c: &mut WireCursor<'_>) -> Result<[F; 3], VerifyError> {
    Ok([read_scalar(c)?, read_scalar(c)?, read_scalar(c)?])
}

fn absorb_scalar<F: ExtensionField>(
    tr: &mut Transcript512,
    label: &[u8],
    x: F,
) -> Result<(), TranscriptError> {
    let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
    x.write_le_bytes(&mut bytes);
    tr.absorb_bytes(label, &bytes)
}

impl<'a> PrivateSingleDigitVerifierV2<'a> {
    pub fn from_verifier_manifest(
        expected: &'a PrivateInferenceInputV2,
        manifest: &[u8],
        compiled_ir_static_digest: [u8; 64],
        gate: PrivateDigitProjectionV2,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let cert = ObmCertificate::from_obm_bytes_with_limits(
            manifest,
            ObmDecodeMode::VerifierOnly,
            limits,
        )?;
        Self::from_certificate(expected, &cert, compiled_ir_static_digest, gate, limits)
    }

    pub(super) fn from_certificate(
        expected: &'a PrivateInferenceInputV2,
        cert: &ObmCertificate,
        compiled_ir_static_digest: [u8; 64],
        gate: PrivateDigitProjectionV2,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        PrivateManifestBinding::new(cert, compiled_ir_static_digest, limits)?
            .check_unrotated(expected)?;
        let [request] = expected.checked_requests(limits)? else {
            return Err(VerifyError::InvalidPolicy {
                reason: "expected one private digit request",
            });
        };
        let source = cert
            .sources
            .iter()
            .find(|source| source.source_id == gate.source_id)
            .ok_or(VerifyError::InvalidPolicy {
                reason: "digit source absent from registered manifest",
            })?;
        if !matches!(
            expected.profile,
            ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td
        ) || !matches!(gate.groups, 2 | 4)
            || !gate.input_width.is_power_of_two()
            || !gate.output_width.is_power_of_two()
            || !source.rows_data.is_power_of_two()
            || !source.cols_msg.is_power_of_two()
            || source.cols_msg < gate.input_width
            || u64::from(source.rows_data) * u64::from(source.cols_msg)
                != u64::from(gate.output_width) * u64::from(gate.input_width)
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "unsupported digit projection layout, field profile or group count",
            });
        }
        let log_t = request.padded_t_act.ilog2() as u8;
        let log_j = gate.output_width.ilog2() as u8;
        let log_k = gate.input_width.ilog2() as u8;
        if !request.padded_t_act.is_power_of_two()
            || log_t > 20
            || log_t + log_j > 30
            || log_j + log_k > 30
            || log_t + log_k > 30
            || log_k > limits.max_sumcheck_rounds.min(30)
            || limits.max_sumcheck_blocks == 0
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "digit projection exceeds supported table or sumcheck limits",
            });
        }
        Ok(Self {
            expected,
            gate,
            log_t,
            log_j,
            log_k,
            limits: *limits,
        })
    }

    /// Replay one singleton IOP with exactly one virtual claim vector, one block
    /// and an empty BDT-GKR record. This check ends before any Section 4 roots.
    pub fn replay<'p, F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        proof: &'p [u8],
    ) -> Result<PrivateDigitReductionV2<'p, F>, VerifyError> {
        let masks = replay_private_witness_mask_prefix_v2::<F>(
            self.expected,
            lookups,
            proof,
            &self.limits,
        )?;
        let witness_root = masks.single_witness_root()?;
        let (mut tr, mut c, following) = masks.into_iop_parts();
        let mut geometry = Vec::with_capacity(12);
        geometry.extend_from_slice(&self.gate.source_id.to_le_bytes());
        geometry.extend_from_slice(&self.gate.block_id.to_le_bytes());
        geometry.extend([self.gate.groups, self.log_t, self.log_j, self.log_k]);
        tr.absorb_bytes(b"v2/single-digit-geometry", &geometry)?;
        let mut draw_axis = |axis, bits: u8| {
            (0..bits)
                .map(|i| tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, &[b'r', axis, i]))
                .collect::<Result<Vec<_>, _>>()
        };
        let time = draw_axis(b't', self.log_t)?;
        let output = draw_axis(b'j', self.log_j)?;

        let groups = usize::from(self.gate.groups);
        if c.read_u32()? != u32::from(self.gate.groups) {
            return Err(VerifyError::MalformedPayload {
                reason: "expected complete singleton digit claim vector",
            });
        }
        tr.begin_typed_claim_batch::<F>(groups)?;
        let mut claims = Vec::with_capacity(groups);
        for g in 0..self.gate.groups {
            let claim = read_scalar(&mut c)?;
            let mut label = *b"digit_claim:\0";
            label[b"digit_claim:".len()] = g;
            tr.absorb_virtual_claim(&label, claim)?;
            claims.push(claim);
        }
        let digit_beta = tr.squeeze_batch_rlc_challenge::<F>(b"digit_rlc_beta")?;
        let mut claim = fold(&claims, digit_beta);
        if c.read_u32()? != 1
            || c.read_u32()? != self.gate.block_id
            || c.read_u8()? != 2
            || c.read_u8()? != self.log_k
        {
            return Err(VerifyError::MalformedPayload {
                reason: "expected registered singleton quadratic block and input width",
            });
        }
        let mut input = Vec::with_capacity(self.log_k.into());
        for i in 0..self.log_k {
            let values = read_triple::<F>(&mut c)?;
            if values[0] + values[1] != claim {
                return Err(VerifyError::SumcheckRoundConsistencyFailed { round: i.into() });
            }
            for (label, x) in [b"sc_g0", b"sc_g1", b"sc_g2"].into_iter().zip(values) {
                absorb_scalar(&mut tr, label, x)?;
            }
            let r = tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, &[b'r', b'k', i])?;
            claim = eval_deg2_from_012(&values, r);
            input.push(r);
        }
        if c.read_u32()? != 3 {
            return Err(VerifyError::MalformedPayload {
                reason: "expected quadratic terminal PSC polynomial",
            });
        }
        let psc = read_triple::<F>(&mut c)?;
        if psc[0] != claim {
            return Err(VerifyError::PscAtZeroCheckFailed);
        }
        for (label, x) in [b"psc_y0", b"psc_y1", b"psc_y2"].into_iter().zip(psc) {
            absorb_scalar(&mut tr, label, x)?;
        }
        let psc_y = tr.squeeze_nonzero_ext::<F>(ChallengePhase::Mask, b"psc_r_y")?;
        let delta_ood = read_scalar::<F>(&mut c)?;
        absorb_scalar(&mut tr, b"delta_ood", delta_ood)?;
        let ood_gamma = tr.squeeze_nonzero_ext::<F>(ChallengePhase::Mask, b"u_ood_gamma")?;
        if c.read_exact(12)? != [0; 12] {
            return Err(VerifyError::MalformedPayload {
                reason: "unexpected private BDT-GKR record in singleton digit block",
            });
        }
        c.ensure_empty(Some(3))?;
        Ok(PrivateDigitReductionV2 {
            transcript: tr,
            witness_root,
            coins: PrivateDigitChallengesV2 {
                time,
                output,
                input,
                digit_beta,
                psc_y,
                ood_gamma,
            },
            groups,
            coupled_target: eval_deg2_from_012(&psc, psc_y) + ood_gamma * delta_ood,
            following,
        })
    }
}
