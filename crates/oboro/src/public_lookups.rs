//! Statement-bound replay of a public scalar range lookup epoch.

use crate::core::wire::{IoDescriptors, PublicStatement};
use crate::core::{
    ArithmeticProfile, ExtensionField, ObroHeader, RegimeFlags, Transcript512, WireLimits,
};
use crate::ir::bdt_gkr::{
    check_public_lookup_epoch, PublicLookupEpoch, PublicRangeCheck, PublicRangeRows,
};
use crate::ir::IrError;
use crate::pcs::wire::proof::begin_sectioned_proof_transcript;
use crate::OboroError;

/// Recompute both stacks and one epoch-wide Q49 triplet from the authorized statement,
/// externally registered partition shapes, and all clear inputs. Counts and queries are
/// public. This checks scalar range membership for a supplied epoch in either CQIS field.
pub fn replay_public_range_epoch<F: ExtensionField>(
    header: &ObroHeader,
    statement: &PublicStatement,
    plan: &[PublicRangeCheck],
    rows: &[PublicRangeRows<'_>],
    limits: &WireLimits,
) -> Result<(Transcript512, PublicLookupEpoch<F>), OboroError> {
    if header.flags.contains(RegimeFlags::ZK_TV0)
        || !matches!(
            header.profile,
            ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td
        )
        || !matches!(statement.io_descriptors, IoDescriptors::PPub(_))
    {
        return Err(IrError::InvalidLookup {
            reason: "expected a public CQIS lookup statement",
        }
        .into());
    }
    let body = statement.encode_section_body(header, limits)?;
    let mut tr = begin_sectioned_proof_transcript(header, b"public-scalar-range-epoch-v1")?;
    tr.absorb_bytes(b"expected-inference-statement-v1", &body)?;
    Ok(check_public_lookup_epoch(
        tr,
        statement.e_epoch,
        plan,
        rows,
    )?)
}
