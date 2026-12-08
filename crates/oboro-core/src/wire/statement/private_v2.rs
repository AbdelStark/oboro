//! Client-authenticated inputs of the RFC-0001 private token inference relation.
use super::{
    check_size, invalid, IoDescriptors, PrivateRequestIo, PublicStatement, FIXED_BODY_BYTES,
};
use crate::wire::{CheckedOutputRule, ObroHeader, WireError, WireLimits, PROTOCOL_VERSION_V2};
use crate::{ArithmeticProfile, RegimeFlags};

/// Per-request inputs authorized together with the corresponding escrow descriptor.
/// The application fixes the output rule before generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrivateTokenSourceV2 {
    pub root: [u8; 64],
    pub output_rule: CheckedOutputRule,
}

/// Independent application input to private inference replay. The statement carries
/// the public capacities and ordered escrow descriptors. Each source at the same
/// request index binds the private token roles, values and checked positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateInferenceInputV2 {
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub statement: PublicStatement,
    pub token_sources: Vec<PrivateTokenSourceV2>,
}

impl PrivateInferenceInputV2 {
    pub fn header(&self, payload_len: u64) -> ObroHeader {
        ObroHeader {
            version: PROTOCOL_VERSION_V2,
            profile: self.profile,
            flags: self.flags,
            payload_len,
        }
    }

    /// Validate the complete public V2 shape and byte budget and borrow its
    /// ordered private request descriptors, without encoding the section.
    pub fn checked_requests(&self, limits: &WireLimits) -> Result<&[PrivateRequestIo], WireError> {
        let IoDescriptors::PZk(requests) = &self.statement.io_descriptors else {
            return Err(invalid(
                "V2 token inference requires private IO descriptors",
            ));
        };
        let batch = requests.len();
        self.statement
            .validate_dimensions(batch, &self.header(0), limits)?;
        self.statement.validate_pzk_buckets()?;
        if batch != self.token_sources.len() {
            return Err(invalid(
                "expected one private token source and output rule per request",
            ));
        }
        let size = FIXED_BODY_BYTES + batch * 132;
        check_size(size as u64, limits)?;
        Ok(requests)
    }

    /// Canonical Section 0 bytes to compare with the proof. Only the root is
    /// on the wire. The subsequent transcript event binds the external rules.
    pub fn encode_section_body(&self, limits: &WireLimits) -> Result<Vec<u8>, WireError> {
        let requests = self.checked_requests(limits)?;
        let size = FIXED_BODY_BYTES + requests.len() * 132;
        let mut out = Vec::with_capacity(size);
        self.statement.encode_fixed_fields(&mut out);
        for (request, source) in requests.iter().zip(&self.token_sources) {
            out.extend_from_slice(&request.io_commitment);
            out.extend_from_slice(&request.padded_t_act.to_le_bytes());
            out.extend_from_slice(&source.root);
        }
        Ok(out)
    }
}
