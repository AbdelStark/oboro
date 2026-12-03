//! Six-section RFC-0001 proof container. Decoding validates its representation.
//! The verifier must also authenticate the statement, derive challenges, and check the relation.

use super::anchor::{ProofStatement, MATRIX_ANCHOR_FLAG};
use super::openings::Q44DeduplicatedProof;
use super::sections::{BlindedIop, Phase1Roots, Phase2Roots, RecursivePcs};
use super::VerifyError;
use oboro_core::wire::{WireCursor, WireError, WireLimits};
use oboro_core::{ArithmeticProfile, ObroHeader, RegimeFlags, WIRE_HEADER_LEN};

/// Start Fiat–Shamir for compact RFC-0001 proofs. The transport length depends on later
/// Q44 draws. Its wire value is checked independently by `ObroHeader::decode_prefix`.
pub fn begin_sectioned_proof_transcript(
    header: &ObroHeader,
    relation: &[u8],
) -> Result<oboro_core::Transcript512, oboro_core::TranscriptError> {
    let mut tr = oboro_core::Transcript512::new(b"OBRO-sectioned-proof-v1/normalized-length");
    let mut normalized = header.encode();
    normalized[8..].fill(0);
    tr.absorb_wire_header(&normalized)?;
    tr.absorb_bytes(b"relation", relation)?;
    Ok(tr)
}

/// A structurally decoded proof. Unimplemented relations can be inspected through this codec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObpProof {
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub statement: ProofStatement,
    pub phase1: Phase1Roots,
    pub phase2: Phase2Roots,
    pub iop: BlindedIop,
    pub pcs: RecursivePcs,
    pub openings: Q44DeduplicatedProof,
}

impl ObpProof {
    pub fn to_obp_bytes(&self) -> Result<Vec<u8>, VerifyError> {
        self.to_obp_bytes_with_limits(&WireLimits::default())
    }

    pub fn to_obp_bytes_with_limits(&self, limits: &WireLimits) -> Result<Vec<u8>, VerifyError> {
        let header = ObroHeader::new(self.profile, self.flags, 0);
        let mut bytes = vec![0; WIRE_HEADER_LEN];
        for id in 0..6 {
            let start = bytes.len() + 8;
            let remaining = limits.max_obp_bytes.checked_sub(start).ok_or(
                WireError::PayloadExceedsMaxSize {
                    declared: start as u64,
                    max_allowed: limits.max_obp_bytes,
                },
            )?;
            let body_limits = WireLimits {
                max_obp_bytes: remaining,
                ..*limits
            };
            let body = match id {
                // Section 0 accounts for its enclosing header and envelope itself.
                0 => self.statement.encode_section_body(&header, limits)?,
                1 => self
                    .phase1
                    .encode_section_body(&header, &self.statement, &body_limits)?,
                2 => self
                    .phase2
                    .encode_section_body(&header, &self.statement, &body_limits)?,
                3 => self
                    .iop
                    .encode_section_body(&header, &self.statement, &body_limits)?,
                4 => self
                    .pcs
                    .encode_section_body(&header, &self.statement, &body_limits)?,
                5 => self.openings.encode_section_body(&body_limits)?,
                _ => unreachable!(),
            };
            let body_len =
                u32::try_from(body.len()).map_err(|_| WireError::VectorLengthExceeded {
                    declared: body.len(),
                    max_allowed: u32::MAX as usize,
                })?;
            if body.len() > remaining {
                return Err(WireError::PayloadExceedsMaxSize {
                    declared: (start as u64).saturating_add(body.len() as u64),
                    max_allowed: limits.max_obp_bytes,
                }
                .into());
            }
            let flags = if id == 0 { self.statement.flag() } else { 0 };
            bytes.extend_from_slice(&[id, flags, 0, 0]);
            bytes.extend_from_slice(&body_len.to_le_bytes());
            bytes.extend_from_slice(&body);
        }
        let header = ObroHeader::new(
            self.profile,
            self.flags,
            (bytes.len() - WIRE_HEADER_LEN) as u64,
        );
        bytes[..WIRE_HEADER_LEN].copy_from_slice(&header.encode());
        Ok(bytes)
    }

    pub fn from_obp_bytes(bytes: &[u8], require_zk_tv0: bool) -> Result<Self, VerifyError> {
        Self::from_obp_bytes_with_limits(bytes, require_zk_tv0, &WireLimits::default())
    }

    pub fn from_obp_bytes_with_limits(
        bytes: &[u8],
        require_zk_tv0: bool,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let (header, bytes) = ObroHeader::decode_prefix_with_limits(bytes, require_zk_tv0, limits)?;
        let mut payload = WireCursor::new(bytes);
        let (kind, body) = payload.read_section_allowing_flags(0, MATRIX_ANCHOR_FLAG)?;
        let statement = ProofStatement::decode_section_body(kind, body, &header, limits)?;
        let mut section = |id| payload.read_section(id).map(|(_, body)| body);
        let phase1 = Phase1Roots::decode_section_body(section(1)?, &header, &statement, limits)?;
        let phase2 = Phase2Roots::decode_section_body(section(2)?, &header, &statement, limits)?;
        let iop = BlindedIop::decode_section_body(section(3)?, &header, &statement, limits)?;
        let pcs = RecursivePcs::decode_section_body(section(4)?, &header, &statement, limits)?;
        let openings = Q44DeduplicatedProof::decode_section_body(section(5)?, limits)?;
        payload.ensure_empty(None)?;
        Ok(Self {
            profile: header.profile,
            flags: header.flags,
            statement,
            phase1,
            phase2,
            iop,
            pcs,
            openings,
        })
    }
}
