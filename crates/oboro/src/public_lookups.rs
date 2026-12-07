//! Statement-bound replay of a public scalar range lookup epoch.

use crate::core::wire::{IoDescriptors, PublicStatement};
use crate::core::{
    ArithmeticProfile, ExtensionField, ObroHeader, RegimeFlags, Transcript512, WireLimits,
};
use crate::ir::bdt_gkr::{
    check_public_lookup_epoch, PublicFractionSide, PublicFractionTree, PublicLookupEpoch,
    PublicRangeCheck, PublicRangeRows,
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
    Ok(check_public_lookup_epoch(
        public_range_transcript(header, statement, limits)?,
        statement.e_epoch,
        plan,
        rows,
    )?)
}

/// Bind an externally supplied public statement and ordered lookup stacks, then
/// select one query or multiplicity tree for the clear cubic GKR reference.
pub fn begin_public_range_fraction_tree<F: ExtensionField>(
    header: &ObroHeader,
    statement: &PublicStatement,
    plan: &[PublicRangeCheck],
    rows: &[PublicRangeRows<'_>],
    partition: usize,
    side: PublicFractionSide,
    limits: &WireLimits,
) -> Result<PublicFractionTree<F>, OboroError> {
    Ok(PublicFractionTree::begin(
        public_range_transcript(header, statement, limits)?,
        statement.e_epoch,
        plan,
        rows,
        partition,
        side,
    )?)
}

fn public_range_transcript(
    header: &ObroHeader,
    statement: &PublicStatement,
    limits: &WireLimits,
) -> Result<Transcript512, OboroError> {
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
    Ok(tr)
}
