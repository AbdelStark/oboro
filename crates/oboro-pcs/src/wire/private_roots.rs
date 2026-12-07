//! V2 replay up to the one-stack lookup commitment barrier. No opening is produced.
use super::sections::{Phase1Roots, Phase2Roots};
use super::{
    begin_private_inference_v2, bind_private_inference_prefix_v2, ObmCertificate, ObmDecodeMode,
    VerifyError,
};
use oboro_core::wire::{PrivateInferenceInputV2, WireCursor};
use oboro_core::{
    ArithmeticProfile, RegimeFlags, Transcript512, WireError, WireLimits, WIRE_HEADER_LEN,
};

/// Expected root counts produced by the caller's authenticated compiled relation.
/// The wire section's declared vector lengths cannot supply these counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrivateLookupCountsV2 {
    pub kv_delta: u8,
    pub vocab_pushforward: u8,
    pub moe_pushforward: u8,
}

/// The bound manifest geometry and the independently supplied compiled lookup schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrivateLookupPlanV2 {
    model_manifest_digest: [u8; 64],
    ir_static_digest: [u8; 64],
    epochs_p: u32,
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    counts: PrivateLookupCountsV2,
}

impl PrivateLookupPlanV2 {
    /// Parse the verifier-only OBRM artifact and bind the compiled schedule to
    /// its IR digest. The caller supplies counts from that compiled relation.
    /// Issuer and verifier entry points check the resulting manifest SHA-512
    /// against the application-authenticated private statement on every use.
    /// Registration proof bytes are opaque at this boundary.
    pub fn from_verifier_manifest(
        bytes: &[u8],
        compiled_ir_static_digest: [u8; 64],
        counts: PrivateLookupCountsV2,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let cert =
            ObmCertificate::from_obm_bytes_with_limits(bytes, ObmDecodeMode::VerifierOnly, limits)?;
        if cert.blueprint.ir_static_digest != compiled_ir_static_digest {
            return Err(VerifyError::HeaderMismatchWithStatement);
        }
        Ok(Self {
            model_manifest_digest: cert.model_manifest_digest_with_limits(limits)?,
            ir_static_digest: compiled_ir_static_digest,
            epochs_p: cert.blueprint.epochs_p,
            profile: cert.profile,
            flags: cert.flags,
            counts,
        })
    }

    fn validate(&self, expected: &PrivateInferenceInputV2) -> Result<(), VerifyError> {
        let stmt = &expected.statement;
        if self.profile != expected.profile
            || self.flags != expected.flags
            || self.model_manifest_digest != stmt.model_manifest_digest
            || self.ir_static_digest != stmt.ir_static_digest
        {
            return Err(VerifyError::HeaderMismatchWithStatement);
        }
        if stmt.e_epoch >= u64::from(self.epochs_p) {
            return Err(VerifyError::InvalidPolicy {
                reason: "V2 lookup prelude requires an unrotated model",
            });
        }
        if expected.flags.contains(RegimeFlags::B_SYNC) {
            return Err(VerifyError::InvalidPolicy {
                reason: "V2 synchronized digit claims require their joint challenge schedule",
            });
        }
        Ok(())
    }

    fn bind(
        &self,
        mut tr: Transcript512,
        phase1: &Phase1Roots,
        phase2: &Phase2Roots,
    ) -> Result<Transcript512, VerifyError> {
        let [mu] = phase2.mu_stack_roots.as_slice() else {
            return Err(VerifyError::InvalidPolicy {
                reason: "V2 lookup prelude requires one multiplicity stack",
            });
        };
        if !phase1.rolling_weight_roots.is_empty()
            || phase1.kv_delta_roots.len() != usize::from(self.counts.kv_delta)
            || phase2.vocab_pushforward_roots.len() != usize::from(self.counts.vocab_pushforward)
            || phase2.moe_pushforward_roots.len() != usize::from(self.counts.moe_pushforward)
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "V2 commitment vectors differ from the trusted schedule",
            });
        }
        for root in &phase1.wit_roots {
            tr.absorb_phase1_root(b"wit_root", root)?;
        }
        for root in &phase1.kv_delta_roots {
            tr.absorb_phase1_root(b"kv_delta_root", root)?;
        }
        tr.begin_lookup_phase(
            mu,
            phase2.vocab_pushforward_roots.len() + phase2.moe_pushforward_roots.len(),
        )?;
        for root in &phase2.vocab_pushforward_roots {
            tr.absorb_phase2_lookup_root(b"vocab_pushforward_root", root)?;
        }
        for root in &phase2.moe_pushforward_roots {
            tr.absorb_phase2_lookup_root(b"moe_pushforward_root", root)?;
        }
        Ok(tr)
    }
}

/// Encode the three section bodies for an unrotated, one-stack V2 prelude and
/// bind their roots. The wire budget includes the OBRO header and all three
/// section envelopes. Later proof sections and their bytes remain the caller's responsibility.
pub fn begin_private_lookup_roots_v2(
    expected: &PrivateInferenceInputV2,
    plan: &PrivateLookupPlanV2,
    phase1: &Phase1Roots,
    phase2: &Phase2Roots,
    limits: &WireLimits,
) -> Result<([Vec<u8>; 3], Transcript512), VerifyError> {
    plan.validate(expected)?;
    let (anchor, transcript) = begin_private_inference_v2(expected, limits)?;
    let header = expected.header(0);
    let unrotated = WireLimits {
        max_sources: 0,
        ..*limits
    };
    let roots = phase1.encode_section_body(&header, &expected.statement, &unrotated)?;
    let lookups = phase2.encode_section_body(&header, &expected.statement, limits)?;
    let total = WIRE_HEADER_LEN + 3 * 8 + anchor.len() + roots.len() + lookups.len();
    if total > limits.max_obp_bytes {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: total as u64,
            max_allowed: limits.max_obp_bytes,
        }
        .into());
    }
    let transcript = plan.bind(transcript, phase1, phase2)?;
    Ok(([anchor, roots, lookups], transcript))
}

/// Match authenticated private inputs, parse complete Section 1 and Section 2,
/// and return the same linear transcript at the lookup barrier. The cursor
/// starts at Section 3. This authenticates neither a token evaluation nor an
/// inference. Policy 3, disclosure limits and the remaining IOP are separate.
pub fn bind_private_lookup_roots_v2<'a>(
    expected: &PrivateInferenceInputV2,
    plan: &PrivateLookupPlanV2,
    proof: &'a [u8],
    limits: &WireLimits,
) -> Result<(Transcript512, WireCursor<'a>), VerifyError> {
    plan.validate(expected)?;
    let (transcript, mut rest) = bind_private_inference_prefix_v2(expected, proof, limits)?;
    let header = expected.header(0);
    let unrotated = WireLimits {
        max_sources: 0,
        ..*limits
    };
    let roots = Phase1Roots::decode_section_body(
        rest.read_section(1)?.1,
        &header,
        &expected.statement,
        &unrotated,
    )?;
    let lookups = Phase2Roots::decode_section_body(
        rest.read_section(2)?.1,
        &header,
        &expected.statement,
        limits,
    )?;
    Ok((plan.bind(transcript, &roots, &lookups)?, rest))
}
