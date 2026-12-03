//! Statement kinds for Section 0. Only CustomTestGeometry uses the public matrix form.

use super::{supports_single_matrix_mode, SingleMatrixStatement, VerifyError};
use oboro_core::wire::{MoeSubMode, PublicStatement, WireCursor, WireError, WireLimits};
use oboro_core::{sha512, ObroHeader};

pub(super) const MATRIX_ANCHOR_FLAG: u8 = 1;

/// Public inputs actually checked or bound by the single-matrix fixture.
/// The application digest is opaque and carries no inference-token semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicMatrixAnchor {
    pub model_manifest_digest: [u8; 64],
    pub epoch: u64,
    pub world_b_numerator: u64,
    pub public_io_digest: [u8; 64],
}

impl PublicMatrixAnchor {
    pub fn from_statement(stmt: &SingleMatrixStatement) -> Result<Self, VerifyError> {
        Ok(Self {
            model_manifest_digest: sha512(&stmt.model.to_obm_bytes()?),
            epoch: u64::from(stmt.epoch_index),
            world_b_numerator: stmt.world_b_numerator,
            public_io_digest: stmt.public_io_digest,
        })
    }

    fn check_numerator(&self) -> Result<(), WireError> {
        if self.world_b_numerator > oboro_core::WORLD_B_MAX_TOTAL_NUMERATOR {
            return Err(WireError::InvalidRegimeCombination {
                reason: "public matrix numerator exceeds the GR-4 cap",
            });
        }
        Ok(())
    }

    /// Fixed-width little-endian fixture statement body, in transcript order.
    pub fn encode(&self) -> [u8; 144] {
        let mut bytes = [0; 144];
        bytes[..64].copy_from_slice(&self.model_manifest_digest);
        bytes[64..72].copy_from_slice(&self.epoch.to_le_bytes());
        bytes[72..80].copy_from_slice(&self.world_b_numerator.to_le_bytes());
        bytes[80..].copy_from_slice(&self.public_io_digest);
        bytes
    }
}

/// Full inference and public matrix fixtures have different public statements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofStatement {
    Inference(Box<PublicStatement>),
    PublicMatrix(PublicMatrixAnchor),
}

impl From<PublicStatement> for ProofStatement {
    fn from(value: PublicStatement) -> Self {
        Self::Inference(Box::new(value))
    }
}

impl ProofStatement {
    pub(super) fn flag(&self) -> u8 {
        match self {
            Self::Inference(_) => 0,
            Self::PublicMatrix(_) => MATRIX_ANCHOR_FLAG,
        }
    }

    fn check_fixture_mode(header: &ObroHeader) -> Result<(), WireError> {
        if supports_single_matrix_mode(header.profile, header.flags) {
            Ok(())
        } else {
            Err(WireError::InvalidRegimeCombination {
                reason: "unsupported public matrix fixture mode",
            })
        }
    }

    pub(super) fn encode_section_body(
        &self,
        header: &ObroHeader,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        match self {
            Self::Inference(s) => s.encode_section_body(header, limits),
            Self::PublicMatrix(s) => {
                Self::check_fixture_mode(header)?;
                s.check_numerator()?;
                Ok(s.encode().to_vec())
            }
        }
    }

    pub(super) fn decode_section_body(
        flag: u8,
        mut body: WireCursor<'_>,
        header: &ObroHeader,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        if flag == 0 {
            return Ok(PublicStatement::decode_section_body(body, header, limits)?.into());
        }
        Self::check_fixture_mode(header)?;
        let anchor = PublicMatrixAnchor {
            model_manifest_digest: body.read_digest512()?,
            epoch: body.read_u64()?,
            world_b_numerator: body.read_u64()?,
            public_io_digest: body.read_digest512()?,
        };
        body.ensure_empty(Some(0))?;
        anchor.check_numerator()?;
        Ok(Self::PublicMatrix(anchor))
    }
}

/// The only statement fields shared by the structural validators for Sections 1–4.
pub(super) trait SectionContext {
    fn batch_size(&self) -> usize;
    fn epoch(&self) -> u64;
    fn moe_mode(&self) -> MoeSubMode;
}

impl SectionContext for PublicStatement {
    fn batch_size(&self) -> usize {
        self.batch_size()
    }
    fn epoch(&self) -> u64 {
        self.e_epoch
    }
    fn moe_mode(&self) -> MoeSubMode {
        self.moe_sub_mode
    }
}

impl SectionContext for ProofStatement {
    fn batch_size(&self) -> usize {
        match self {
            Self::Inference(s) => s.batch_size(),
            Self::PublicMatrix(_) => 1,
        }
    }
    fn epoch(&self) -> u64 {
        match self {
            Self::Inference(s) => s.e_epoch,
            Self::PublicMatrix(s) => s.epoch,
        }
    }
    fn moe_mode(&self) -> MoeSubMode {
        match self {
            Self::Inference(s) => s.moe_sub_mode,
            Self::PublicMatrix(_) => MoeSubMode::DenseNone,
        }
    }
}
