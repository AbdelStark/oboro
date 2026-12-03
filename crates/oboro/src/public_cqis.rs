//! Public SDK binding for the Llama 3.1 host weight layout.

use crate::core::wire::{IoDescriptors, MoeSubMode, PublicStatement};
use crate::core::{ArithmeticProfile, ObroHeader, RegimeFlags, Transcript512, WireLimits};
use crate::ir::{weights::dyadic::Llama3WeightLayout, IrError};
use crate::pcs::wire::proof::begin_sectioned_proof_transcript;
use crate::OboroError;

/// Start a public arithmetic audit against the independently expected V1 statement.
/// The application registers the base IR digest for the dense model. Section 0 must
/// authorize the derived digest of this exact logical-to-physical weight placement.
pub fn bind_public_cqis_layout(
    header: &ObroHeader,
    expected: &PublicStatement,
    base_ir: &[u8; 64],
    layout: &Llama3WeightLayout,
    limits: &WireLimits,
) -> Result<Transcript512, OboroError> {
    if !matches!(
        header.profile,
        ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td
    ) || header.flags.contains(RegimeFlags::ZK_TV0)
        || expected.moe_sub_mode != MoeSubMode::DenseNone
        || !matches!(expected.io_descriptors, IoDescriptors::PPub(_))
    {
        return Err(IrError::InvalidCqis {
            reason: "expected a public dense Exact-CQIS statement",
        }
        .into());
    }
    let body = expected.encode_section_body(header, limits)?;
    layout.verify_static_digest(base_ir, &expected.ir_static_digest)?;
    let mut tr = begin_sectioned_proof_transcript(header, b"public-dense-cqis-weight-layout-v1")?;
    tr.absorb_bytes(b"expected-inference-statement-v1", &body)?;
    tr.absorb_digest(b"registered-base-ir", base_ir)?;
    Ok(tr)
}
