//! RFC-0001 private-token statement replay boundary.
use super::{ObmCertificate, VerifyError};
use oboro_core::wire::{PrivateInferenceInputV2, WireCursor};
use oboro_core::{ArithmeticProfile, ObroHeader, RegimeFlags, Transcript512, WireLimits};

/// Encode a private Section 0 and initialize the issuer's transcript before
/// the witness-root barrier. No proof phase or challenge is executed here.
pub fn begin_private_inference_v2(
    expected: &PrivateInferenceInputV2,
    limits: &WireLimits,
) -> Result<(Vec<u8>, Transcript512), VerifyError> {
    let section = expected.encode_section_body(limits)?;
    let transcript = bind(expected, &section)?;
    Ok((section, transcript))
}

fn bind(expected: &PrivateInferenceInputV2, body: &[u8]) -> Result<Transcript512, VerifyError> {
    let mut tr = Transcript512::new(b"OBRO-sectioned-proof-v2/normalized-length");
    tr.absorb_wire_header(&expected.header(0).encode())?;
    tr.absorb_bytes(b"relation", b"OBRO-private-token-inference-v2")?;
    tr.absorb_bytes(b"section-0", body)?;
    let mut rules = Vec::new();
    for source in &expected.token_sources {
        source.output_rule.encode(&mut rules);
    }
    tr.absorb_bytes(b"output-rules", &rules)?;
    Ok(tr)
}

/// Match the complete V2 header and Section 0 to independently authenticated
/// client inputs, then bind the statement and external rules before any squeeze.
/// The cursor starts at Section 1. This initializes replay and does not
/// authenticate a token opening or establish an inference proof.
pub fn bind_private_inference_prefix_v2<'a>(
    expected: &PrivateInferenceInputV2,
    proof_bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(Transcript512, WireCursor<'a>), VerifyError> {
    let (header, bytes) = ObroHeader::decode_private_v2_prefix(proof_bytes, limits)?;
    if header != expected.header(header.payload_len) {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }
    let mut payload = WireCursor::new(bytes);
    let (_, mut section) = payload.read_section(0)?;
    let body = section.read_exact(section.remaining())?;
    if body != expected.encode_section_body(limits)? {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }
    Ok((bind(expected, body)?, payload))
}

/// Describes the original verifier manifest for an unrotated V2 request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrivateManifestBinding {
    model_manifest_digest: [u8; 64],
    ir_static_digest: [u8; 64],
    epochs_p: u32,
    profile: ArithmeticProfile,
    flags: RegimeFlags,
}

impl PrivateManifestBinding {
    pub(super) fn new(
        cert: &ObmCertificate,
        compiled_ir_static_digest: [u8; 64],
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        if cert.blueprint.ir_static_digest != compiled_ir_static_digest {
            return Err(VerifyError::HeaderMismatchWithStatement);
        }
        Ok(Self {
            model_manifest_digest: cert.model_manifest_digest_with_limits(limits)?,
            ir_static_digest: compiled_ir_static_digest,
            epochs_p: cert.blueprint.epochs_p,
            profile: cert.profile,
            flags: cert.flags,
        })
    }

    pub(super) fn check_unrotated(
        &self,
        expected: &PrivateInferenceInputV2,
    ) -> Result<(), VerifyError> {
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
                reason: "V2 replay requires an unrotated model",
            });
        }
        Ok(())
    }
}
