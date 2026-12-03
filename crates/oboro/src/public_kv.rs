//! Statement binding for one clear, signed-i16 KV source. This checks a public
//! append transition; it does not admit a full or confidential inference proof.

use crate::core::wire::{IoDescriptors, PublicStatement};
use crate::core::{ArithmeticProfile, ObroHeader, RegimeFlags, Transcript512, WireLimits};
use crate::moe::{MoeError, PublicKvCheckpoint};
use crate::pcs::wire::proof::begin_sectioned_proof_transcript;
use crate::OboroError;

/// Bind an independently authorized Section 0 and three actual checkpoints.
/// The system root identifies shareable source contents. The previous and next roots
/// identify complete lineage states. The source ID is registered separately for this tensor.
pub fn bind_public_kv_append(
    header: &ObroHeader,
    expected: &PublicStatement,
    expected_source: &[u8; 64],
    system: &PublicKvCheckpoint,
    previous: &PublicKvCheckpoint,
    next: &PublicKvCheckpoint,
    limits: &WireLimits,
) -> Result<Transcript512, OboroError> {
    if !matches!(
        header.profile,
        ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td
    ) || header.flags.contains(RegimeFlags::ZK_TV0)
        || !matches!(&expected.io_descriptors,IoDescriptors::PPub(requests) if requests.len()==1)
    {
        return Err(MoeError::InvalidKvGeometry.into());
    }
    let encoded = expected.encode_section_body(header, limits)?;
    let final_len = expected
        .t_ctx
        .checked_add(expected.t_new)
        .ok_or(MoeError::InvalidKvGeometry)? as usize;
    let fresh = expected.t_ctx == 0;
    let previous_root = previous.root();
    let wire_previous = if fresh { [0; 64] } else { previous_root };
    let wire_system = if system.is_empty() {
        [0; 64]
    } else {
        system.content_root()
    };
    let prefix_source = if fresh { next } else { previous };
    if (fresh && (expected.trie_edge_id != [0; 32] || previous.parent_root().is_some()))
        || previous.len() != expected.t_ctx as usize
        || next.len() != final_len
        || previous.source_id() != *expected_source
        || next.source_id() != *expected_source
        || system.source_id() != *expected_source
        || expected.kv_sys_root != wire_system
        || expected.kv_prev_root != wire_previous
        || expected.kv_next_root != next.root()
        || next.parent_root() != Some(previous_root)
        || [previous, next].iter().any(|state| {
            state.session_id() != expected.session_id
                || state.edge_id() != expected.trie_edge_id
                || state.epoch() != expected.e_epoch
        })
        || !prefix_source.has_prefix(system)
    {
        return Err(MoeError::KvLineageMismatch.into());
    }
    let mut tr = begin_sectioned_proof_transcript(header, b"public-single-source-kv-append-v1")?;
    tr.absorb_bytes(b"expected-inference-statement-v1", &encoded)?;
    tr.absorb_bytes(b"registered-kv-source", expected_source)?;
    tr.absorb_phase1_root(b"public-kv-content/system", &expected.kv_sys_root)?;
    tr.absorb_phase1_root(b"public-kv-lineage/previous", &expected.kv_prev_root)?;
    tr.absorb_phase1_root(b"public-kv-lineage/next", &expected.kv_next_root)?;
    Ok(tr)
}
