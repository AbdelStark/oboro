//! Read-only authentication of a supplied RFC-0004 V2 token opening.
use super::{
    private_v2::PrivateManifestBinding, ObmCertificate, ObmDecodeMode, VerifyError, MAX_OPENINGS,
};
use crate::mask_prefix::MaskPrefixLayout;
use crate::merkle_q44::{
    Q44OpeningBundle, Q44QueryPlan, Q44SegmentGeometry, Q44VerificationScratch,
};
use oboro_core::{wire::PrivateInferenceInputV2, WireCursor, WireError, WireLimits};
use std::collections::BTreeSet;

/// One request's dedicated four-row source in the authenticated compiled IR.
/// The ordered source table and draw counts come from the verifier's compiler.
#[derive(Clone, Copy, Debug)]
pub struct PrivateTokenQ44SourceV2 {
    pub source_id: u32,
    pub layout: MaskPrefixLayout,
    pub cap_depth: u8,
    /// Number of raw draws in this opening, including repeats.
    pub draws: usize,
}

/// Checks Merkle membership for externally supplied masked columns. The
/// verifier borrows the authorized requests and compiled source assignments
/// together for its lifetime. It returns no column or private opening.
pub struct PrivateTokenQ44VerifierV2<'a> {
    expected: &'a PrivateInferenceInputV2,
    sources: &'a [PrivateTokenQ44SourceV2],
    limits: WireLimits,
}

impl<'a> PrivateTokenQ44VerifierV2<'a> {
    /// Match the canonical verifier OBRM and its IR to the authorized statement.
    /// The caller loads the ordered source assignments from its trusted compiled
    /// relation. The OBRM binds the IR digest, not a separately supplied table.
    pub fn from_verifier_manifest(
        expected: &'a PrivateInferenceInputV2,
        manifest: &[u8],
        compiled_ir_static_digest: [u8; 64],
        sources: &'a [PrivateTokenQ44SourceV2],
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let requests = expected.checked_requests(limits)?;
        let cert = ObmCertificate::from_obm_bytes_with_limits(
            manifest,
            ObmDecodeMode::VerifierOnly,
            limits,
        )?;
        PrivateManifestBinding::new(&cert, compiled_ir_static_digest, limits)?
            .check_unrotated(expected)?;
        if sources.len() != requests.len() {
            return Err(VerifyError::InvalidPolicy {
                reason: "expected one compiled token source per authorized request",
            });
        }
        let mut ids: BTreeSet<_> = cert.sources.iter().map(|s| s.source_id).collect();
        for (request, source) in requests.iter().zip(sources) {
            if !ids.insert(source.source_id)
                || source.layout.message_len() != request.padded_t_act as usize
                || !(1..=source.layout.query_budget().min(MAX_OPENINGS)).contains(&source.draws)
            {
                return Err(VerifyError::InvalidPolicy {
                    reason: "invalid private token source assignment, bucket or draw count",
                });
            }
            Q44QueryPlan::bitmap_len_for_geometry(
                source.layout.log_domain(),
                source.cap_depth.into(),
            )?;
        }
        Ok(Self {
            expected,
            sources,
            limits: *limits,
        })
    }

    /// Check exactly one segment against the root at the original request's
    /// position. The caller supplies raw coordinates from independent PCS
    /// replay. Membership alone does not establish their Fiat-Shamir origin,
    /// check the token relation, or certify any prover's lifetime disclosure budget.
    pub fn authenticate_segment(
        &self,
        request_index: usize,
        raw_draws: &[usize],
        bytes: &[u8],
    ) -> Result<(), VerifyError> {
        let source = self
            .sources
            .get(request_index)
            .ok_or(VerifyError::InvalidPolicy {
                reason: "unknown private token request",
            })?;
        if raw_draws.len() != source.draws {
            return Err(VerifyError::InvalidPolicy {
                reason: "private token opening requires the full raw draw count",
            });
        }
        if bytes.len() > self.limits.max_obp_bytes {
            return Err(WireError::PayloadExceedsMaxSize {
                declared: bytes.len() as u64,
                max_allowed: self.limits.max_obp_bytes,
            }
            .into());
        }
        let geometry = Q44SegmentGeometry {
            source_id: source.source_id,
            active_rows: 4,
            tree_depth: source.layout.log_domain() as u8,
            cap_depth: source.cap_depth,
        };
        let mut segment = WireCursor::new(bytes);
        let (bundle, traversal) =
            Q44OpeningBundle::decode_planned(&mut segment, geometry, raw_draws, &self.limits)
                .map_err(|error| match error {
                    // WireCursor's public decoder includes the offending word.
                    // A private segment's diagnostics carry structural metadata only.
                    VerifyError::Wire(WireError::NonCanonicalM31 { .. }) => {
                        VerifyError::MalformedPayload {
                            reason: "non-canonical field word in private token segment",
                        }
                    }
                    other => other,
                })?;
        segment.ensure_empty(Some(5))?;
        traversal.verify_segment(
            &bundle,
            geometry,
            &self.expected.token_sources[request_index].root,
            &self.limits,
            &mut Q44VerificationScratch::default(),
        )
    }
}
