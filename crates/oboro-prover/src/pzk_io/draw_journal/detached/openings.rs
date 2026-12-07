//! Sealed local selection of the original witness and escrow Q44 segments.
use super::{
    invalid, PrivateTokenDrawJournal, PrivateTokenPscBurn, PrivateTokenPscGeneration, ProverError,
};
use oboro_core::{ExtensionField, Redacted};
use oboro_pcs::{
    wire::{PrivateLookupPlanV2, PrivateTokenFoldEndpointsV2, PrivateTokenFoldVerifierV2},
    CommittedWitnessRows, Q44SegmentGeometry,
};
use std::ops::Range;

/// The exact source tree, salts and codeword used for the Phase 1 root, held
/// with their one-use projection. No witness columns or opening API is exposed.
#[must_use]
pub struct PrivateTokenOpeningGeneration<'v, 'a, F: ExtensionField> {
    pub(super) generation: PrivateTokenPscGeneration<'v, 'a, F>,
    pub(super) witness: CommittedWitnessRows,
}

/// A one-use, already charged private auxiliary artifact. The original matrix
/// slot is sized by the verifier's manifest and common query set. Other sections
/// contain custodied data and are zeroized on abandonment, error or completion.
/// No byte export, resalting or query override is available. The caller manages
/// authorization for the registered matrix opening separately.
///
/// ```compile_fail
/// use oboro_core::Ext12M31;
/// use oboro_prover::PrivateTokenAwaitingModelOpening;
/// fn reuse(pending:PrivateTokenAwaitingModelOpening<'_, '_, Ext12M31>, candidate:&[u8]) {
///     let _ = pending.verify(candidate);
///     let _ = pending.verify(candidate);
/// }
/// ```
#[must_use]
pub struct PrivateTokenAwaitingModelOpening<'v, 'a, F: ExtensionField> {
    verifier: &'v PrivateTokenFoldVerifierV2<'a>,
    lookups: PrivateLookupPlanV2,
    frame: Redacted<Vec<u8>>,
    model: Range<usize>,
    receipt: PrivateTokenPscBurn,
    field: std::marker::PhantomData<F>,
}

impl<'v, 'a, F: ExtensionField> PrivateTokenOpeningGeneration<'v, 'a, F> {
    pub fn witness_root(&self) -> &[u8; 64] {
        self.generation.witness_root()
    }

    /// Consume the generation. The original escrow WAL must have reserved the
    /// complete raw draw sequence before the first private Q44 opening is made.
    /// A subsequent error or drop consumes this attempt and the witness masks.
    pub fn select(
        self,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        prefix: &[u8],
        base_rows: &[Vec<F>],
    ) -> Result<PrivateTokenAwaitingModelOpening<'v, 'a, F>, ProverError> {
        let projection = self.generation.begin_projection(lookups, prefix)?;
        self.select_projected(journal, lookups, prefix, base_rows, projection)
    }

    pub(super) fn select_projected(
        self,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        prefix: &[u8],
        base_rows: &[Vec<F>],
        projection: oboro_pcs::wire::PrivateTokenPscProjectionV2<'v, 'a, '_, F>,
    ) -> Result<PrivateTokenAwaitingModelOpening<'v, 'a, F>, ProverError> {
        let verifier = self.generation.verifier;
        let limits = verifier.limits();
        let (geometry, _, source) = verifier.witness_layout::<F>()?;
        let (burned, client) =
            self.generation
                .project_and_burn(journal, projection, base_rows, limits, || {
                    let tree = journal.witness.committed_token_rows(
                        &journal.plan,
                        journal.prompt_len,
                        journal.checks,
                        &journal.opening,
                    )?;
                    Ok((tree.root(), tree))
                })?;
        let receipt = burned.receipt;
        let q = receipt.raw_draws();
        let model_bytes = verifier.model_geometry().planned_bytes(q, limits)?;
        let witness_bytes = geometry.planned_bytes(q, limits)?;
        let token_geometry = Q44SegmentGeometry {
            source_id: source.source_id,
            active_rows: 4,
            ..geometry
        };
        let token_bytes = token_geometry.planned_bytes(q, limits)?;
        let rows = base_rows.iter().chain(burned.folded.expose_secret());
        let four_bytes = rows
            .clone()
            .try_fold(74usize, |n, row| {
                n.checked_add(9 + row.len() * F::WIRE_BYTES)
            })
            .ok_or_else(oversize)?;
        let five_bytes = [model_bytes, witness_bytes, token_bytes]
            .into_iter()
            .try_fold(4usize, usize::checked_add)
            .ok_or_else(oversize)?;
        let size = [8, four_bytes, 8, five_bytes]
            .into_iter()
            .try_fold(prefix.len(), usize::checked_add)
            .filter(|&n| n <= limits.max_obp_bytes)
            .ok_or_else(oversize)?;
        let four_len = u32::try_from(four_bytes).map_err(|_| oversize())?;
        let five_len = u32::try_from(five_bytes).map_err(|_| oversize())?;
        let mut frame = Redacted::new(Vec::new());
        let out = frame.expose_secret_mut();
        out.try_reserve_exact(size).map_err(|_| oversize())?;
        out.extend_from_slice(prefix);
        out[..16].copy_from_slice(
            &verifier
                .authenticated_input()
                .header((size - 16) as u64)
                .encode(),
        );
        out.extend([4, 0, 0, 0]);
        out.extend(four_len.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend([0, geometry.tree_depth]);
        out.extend(receipt.row_root());
        out.extend(((base_rows.len() + 4) as u32).to_le_bytes());
        for (i, row) in rows.enumerate() {
            out.extend((i as u32).to_le_bytes());
            out.push(row.len().ilog2() as u8);
            out.extend((row.len() as u32).to_le_bytes());
            for &v in row {
                v.write_le_bytes(out);
            }
        }
        out.extend([5, 0, 0, 0]);
        out.extend(five_len.to_le_bytes());
        out.extend(3u32.to_le_bytes());
        let model = out.len()..out.len() + model_bytes;
        out.resize(model.end, 0);
        append_original(
            out,
            self.witness.open_q44(geometry.cap_depth, q)?,
            geometry,
            &receipt.witness_root,
            q,
            limits,
        )?;
        append_original(
            out,
            client.open(token_geometry.cap_depth, q)?,
            token_geometry,
            &receipt.token_root,
            q,
            limits,
        )?;
        if out.len() != size {
            return Err(invalid(
                "private auxiliary artifact differs from planned length",
            ));
        }
        Ok(PrivateTokenAwaitingModelOpening {
            verifier,
            frame,
            lookups: *lookups,
            model,
            receipt,
            field: std::marker::PhantomData,
        })
    }
}
fn oversize() -> ProverError {
    invalid("sealed auxiliary proof exceeds its framing or byte budget")
}

fn append_original(
    out: &mut Vec<u8>,
    opened: oboro_pcs::Q44OpeningBundle,
    geometry: Q44SegmentGeometry,
    root: &[u8; 64],
    q: &[usize],
    limits: &oboro_core::WireLimits,
) -> Result<(), ProverError> {
    let bundle = Redacted::new(opened);
    bundle
        .expose_secret()
        .verify_segment(geometry, q, root, limits)?;
    let bytes = Redacted::new(bundle.expose_secret().encode_segment(geometry, q, limits)?);
    out.extend_from_slice(bytes.expose_secret());
    Ok(())
}
impl<F: ExtensionField> PrivateTokenAwaitingModelOpening<'_, '_, F> {
    pub fn receipt(&self) -> &PrivateTokenPscBurn {
        &self.receipt
    }
    pub fn model_segment_bytes(&self) -> usize {
        self.model.len()
    }
    pub fn artifact_bytes(&self) -> usize {
        self.frame.expose_secret().len()
    }

    /// Fill the single missing segment and replay the complete canonical wire
    /// using the independently authenticated manifest and statement. The result
    /// is the ordinary singleton auxiliary endpoint. Full private inference,
    /// physical matrix custody, and multi-session rollback are separate gates.
    pub fn verify(
        mut self,
        registered_model_segment: &[u8],
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, ProverError> {
        if registered_model_segment.len() != self.model.len() {
            return Err(invalid(
                "registered model opening length differs from its common query geometry",
            ));
        }
        self.frame.expose_secret_mut()[self.model].copy_from_slice(registered_model_segment);
        Ok(self
            .verifier
            .verify_supplied_fold(&self.lookups, self.frame.expose_secret())?)
    }
}
