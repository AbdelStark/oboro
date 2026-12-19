//! Local, single-projection custody of the four detached witness PSC blocks.
mod model;
mod openings;
use super::{invalid, PrivateTokenDrawJournal};
use crate::{sample_leaf_salts, ProverError};
pub use model::{
    PrivateApprovedProjection, PrivateApprovedSingletonModel, PrivateMatrixReference,
    PrivateSelfRegisteredSingletonModel, PrivateSingletonModelGeneration,
    PrivateSingletonModelRegistration,
};
use oboro_core::{
    sample_uniform_ext, EntropySource, ExtensionField, OsCsprng, Redacted, WireLimits, M31,
};
use oboro_pcs::{
    mask_prefix::MaskPrefixLayout,
    wire::{PrivateLookupPlanV2, PrivateTokenFoldVerifierV2},
    CircleFftPlan, CommittedWitnessRows, MaskLedger, MaskPayload, MaskSlotId, Q44SegmentGeometry,
};
pub use openings::{PrivateTokenAwaitingModelOpening, PrivateTokenOpeningGeneration};

/// These four PSC blocks are created internally from fresh OS-seeded streams
/// and co-committed in the original all-rows witness. No import, resalting,
/// copy, serialization of secrets or second projection is provided. A crash
/// abandons the blocks. VM snapshots or copies of process memory require a
/// trusted rollback authority. This local reference path releases no rows.
///
/// ```compile_fail
/// use oboro_core::Ext16M31;
/// use oboro_prover::PrivateTokenPscGeneration;
/// fn duplicate<'v,'a>(g: PrivateTokenPscGeneration<'v,'a,Ext16M31>) {
///     let pair = (g, g);
/// }
/// ```
#[must_use]
pub struct PrivateTokenPscGeneration<'v, 'a, F: ExtensionField> {
    verifier: &'v PrivateTokenFoldVerifierV2<'a>,
    blocks: CommittedBlocks<F>,
}
struct CommittedBlocks<F: ExtensionField> {
    witness_root: [u8; 64],
    ledger: MaskLedger<F>,
    slots: [MaskSlotId; 4],
}

/// Receipt of local commitment, projection, and a durable escrow draw burn.
/// It contains public roots and coordinates only. The other witness blocks,
/// model epoch, registration, and original openings are outside this custody.
#[derive(Debug)]
pub struct PrivateTokenPscBurn {
    token_root: [u8; 64],
    witness_root: [u8; 64],
    row_root: [u8; 64],
    raw_draws: Vec<usize>,
    attempt: u32,
}
impl PrivateTokenPscBurn {
    pub fn token_root(&self) -> &[u8; 64] {
        &self.token_root
    }
    pub fn witness_root(&self) -> &[u8; 64] {
        &self.witness_root
    }
    pub fn row_root(&self) -> &[u8; 64] {
        &self.row_root
    }
    pub fn raw_draws(&self) -> &[usize] {
        &self.raw_draws
    }
    pub fn attempt(&self) -> u32 {
        self.attempt
    }
}

impl<'v, 'a, F: ExtensionField> PrivateTokenPscGeneration<'v, 'a, F> {
    /// `base` consists of the original digit, digit-mask and Stele/OOD base
    /// coefficient rows in registered order. The caller retains custody of
    /// those rows and their lifetime obligations. `max_witness_cells` bounds
    /// the dense reference commitment buffer, measured in base-field cells.
    pub fn fresh(
        verifier: &'v PrivateTokenFoldVerifierV2<'a>,
        base: &[Vec<M31>],
        max_witness_cells: usize,
    ) -> Result<Self, ProverError> {
        Ok(Self::fresh_retained(verifier, base, max_witness_cells)?.generation)
    }

    /// Keep the exact salted witness codeword behind a one-use opener. The
    /// preflight-only `fresh` constructor drops that extra state immediately.
    pub fn fresh_retained(
        verifier: &'v PrivateTokenFoldVerifierV2<'a>,
        base: &[Vec<M31>],
        max_witness_cells: usize,
    ) -> Result<PrivateTokenOpeningGeneration<'v, 'a, F>, ProverError> {
        let (geometry, base_width, source) = verifier.witness_layout::<F>()?;
        let count = geometry.active_rows as usize;
        let n = 1usize << geometry.tree_depth;
        if !count
            .checked_mul(n)
            .is_some_and(|cells| cells <= max_witness_cells)
            || base.len() != count - 4 * F::DEGREE
            || base.iter().any(|r| r.len() != base_width)
        {
            return Err(invalid(
                "detached original witness exceeds local cell budget or has wrong base rows",
            ));
        }
        let epoch = verifier.authenticated_input().statement.e_epoch;
        let (blocks, witness) =
            commit_blocks(geometry, source.layout, epoch, base, &mut OsCsprng::new()?)?;
        Ok(PrivateTokenOpeningGeneration {
            generation: Self { verifier, blocks },
            witness,
        })
    }

    pub fn witness_root(&self) -> &[u8; 64] {
        &self.blocks.witness_root
    }

    fn begin_projection<'p>(
        &self,
        lookups: &PrivateLookupPlanV2,
        prefix: &'p [u8],
    ) -> Result<oboro_pcs::wire::PrivateTokenPscProjectionV2<'v, 'a, 'p, F>, ProverError> {
        Ok(self
            .verifier
            .begin_local_projection::<F>(lookups, prefix, &self.blocks.witness_root)?)
    }

    /// Consume every role exactly once at the original Phase 1 witness's PSC
    /// challenge. The token source is reconstructed from its escrow words and
    /// original prefix tape. A fresh complete raw window is burned before the
    /// returned receipt. No coefficient, salt or authenticated opening leaves.
    pub fn burn(
        self,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        prefix: &[u8],
        base_rows: &[Vec<F>],
        limits: &WireLimits,
    ) -> Result<PrivateTokenPscBurn, ProverError> {
        let projection = self.begin_projection(lookups, prefix)?;
        Ok(self
            .project_and_burn(journal, projection, base_rows, limits, || {
                journal.recompute_root().map(|r| (r, ()))
            })?
            .0
            .receipt)
    }

    fn project_and_burn<R>(
        mut self,
        journal: &PrivateTokenDrawJournal<'_>,
        projection: oboro_pcs::wire::PrivateTokenPscProjectionV2<'v, 'a, '_, F>,
        base_rows: &[Vec<F>],
        limits: &WireLimits,
        original: impl FnOnce() -> Result<([u8; 64], R), ProverError>,
    ) -> Result<(BurnedRows<F>, R), ProverError> {
        let io = self.verifier.authenticated_input();
        let (_, _, source) = self.verifier.witness_layout::<F>()?;
        if journal.root != io.token_sources[0].root
            || journal.plan.source_id != source.source_id
            || journal.plan.layout != source.layout
            || journal.draws_per_attempt != source.draws
        {
            return Err(invalid(
                "detached fold requires original escrow generation and raw window",
            ));
        }
        let y = projection.psc_y();
        let client = journal.witness.physical_token_rows(
            &journal.plan,
            journal.prompt_len,
            journal.checks,
            &journal.opening,
        )?;
        let mut folded = Redacted::new(std::array::from_fn(|_| Vec::new()));
        for (i, slot) in self.blocks.slots.into_iter().enumerate() {
            let mut row = Redacted::new(self.blocks.ledger.consume_row_once(
                slot,
                io.statement.e_epoch,
                0,
            )?);
            for (c, &v) in row
                .expose_secret_mut()
                .iter_mut()
                .zip(&client.expose_secret()[i])
            {
                *c = F::from_m31(v) + y * *c;
            }
            folded.expose_secret_mut()[i] = std::mem::take(row.expose_secret_mut());
        }
        self.blocks.ledger.finalize_epoch()?;
        let draw = projection.derive_draw(base_rows, folded.expose_secret())?;
        let row_root = *draw.row_root();
        let (auth, raw) = draw.into_source_draws(journal.plan.source_id, journal.plan.layout)?;
        let (burn, material) = journal.reserve_material(auth, raw, limits, original)?;
        Ok((
            BurnedRows {
                folded,
                receipt: PrivateTokenPscBurn {
                    token_root: *burn.root(),
                    witness_root: self.blocks.witness_root,
                    row_root,
                    raw_draws: burn.raw_draws().to_vec(),
                    attempt: burn.attempt(),
                },
            },
            material,
        ))
    }
}

struct BurnedRows<F: ExtensionField> {
    folded: Redacted<[Vec<F>; 4]>,
    receipt: PrivateTokenPscBurn,
}

fn commit_blocks<F: ExtensionField>(
    geometry: Q44SegmentGeometry,
    layout: MaskPrefixLayout,
    epoch: u64,
    base: &[Vec<M31>],
    rng: &mut impl EntropySource,
) -> Result<(CommittedBlocks<F>, CommittedWitnessRows), ProverError> {
    let n = 1usize << geometry.tree_depth;
    let count = geometry.active_rows as usize;
    let fft = CircleFftPlan::new(layout.log_domain())?;
    let mut columns = Redacted::new(vec![vec![M31::ZERO; count]; n]);
    let mut eval = Redacted::new(vec![M31::ZERO; n]);
    for (i, row) in base.iter().enumerate() {
        fft.forward_eval_m31(row, eval.expose_secret_mut())?;
        for (col, &v) in columns
            .expose_secret_mut()
            .iter_mut()
            .zip(eval.expose_secret())
        {
            col[i] = v;
        }
    }
    let mut ledger = MaskLedger::new(epoch);
    let mut slots = Vec::with_capacity(4);
    let mut code = Redacted::new(vec![F::ZERO; n]);
    let occupied = layout.mask_len() + layout.message_len();
    for role in 0..4 {
        let mut row = Redacted::new(vec![F::ZERO; layout.width()]);
        for x in &mut row.expose_secret_mut()[..occupied] {
            *x = sample_uniform_ext(rng)?;
        }
        write_extension_codeword(
            &fft,
            row.expose_secret(),
            code.expose_secret_mut(),
            columns.expose_secret_mut(),
            base.len() + role * F::DEGREE,
        )?;
        slots.push(ledger.register(
            0,
            MaskPayload::CoeffRow(std::mem::take(row.expose_secret_mut())),
        ));
    }
    let salts = sample_leaf_salts(rng, n)?;
    let witness = CommittedWitnessRows::commit_columns(geometry.source_id, columns, salts)?;
    Ok((
        CommittedBlocks {
            witness_root: witness.root(),
            ledger,
            slots: slots.try_into().expect("four registered token roles"),
        },
        witness,
    ))
}

fn write_extension_codeword<F: ExtensionField>(
    fft: &CircleFftPlan,
    row: &[F],
    eval: &mut [F],
    columns: &mut [Vec<M31>],
    offset: usize,
) -> Result<(), ProverError> {
    fft.forward_eval_ext(row, eval)?;
    let mut bytes = Redacted::new(Vec::with_capacity(F::WIRE_BYTES));
    for (col, &v) in columns.iter_mut().zip(eval.iter()) {
        let buf = bytes.expose_secret_mut();
        buf.clear();
        v.write_le_bytes(buf);
        for (limb, out) in buf
            .chunks_exact(4)
            .zip(&mut col[offset..offset + F::DEGREE])
        {
            *out = M31::new(u32::from_le_bytes(
                limb.try_into().expect("one canonical limb"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
