//! One physical original matrix for the registered detached singleton only.
mod issuer;
mod reference;
mod self_registration;
pub use self_registration::PrivateSelfRegisteredSingletonModel;
const REGISTRATION_MASK_EPOCH: u64 = u64::MAX;
use super::{
    invalid, PrivateTokenAwaitingModelOpening, PrivateTokenDrawJournal,
    PrivateTokenOpeningGeneration,
};
use crate::{
    epoch::MAX_EPOCHS, sample_leaf_salts, EpochStore, EpochStorePolicy, FsWalEpochStore,
    ProverError,
};
use oboro_core::{
    observability::EpochBackend, sample_uniform_ext, EntropySource, ExtensionField, OsCsprng,
    Redacted, M31,
};
use oboro_pcs::{
    mask_prefix::MaskPrefixError,
    wire::{PrivateLookupPlanV2, PrivateSingletonModelPlanV2, PrivateTokenFoldEndpointsV2},
    CircleFftPlan, CommittedWitnessRows, MaskLedger, MaskPayload, MaskSlotId,
};
pub use reference::{
    PrivateApprovedProjection, PrivateApprovedSingletonModel, PrivateMatrixReference,
};
use std::path::Path;

fn sample_signed_source_rows(
    l: oboro_pcs::mask_prefix::MaskPrefixLayout,
    weights: &[Vec<i8>],
    fft: &CircleFftPlan,
    cols: &mut [Vec<M31>],
    rng: &mut impl EntropySource,
) -> Result<Redacted<Vec<Vec<M31>>>, ProverError> {
    let mut eval = Redacted::new(vec![M31::ZERO; cols.len()]);
    let mut data = Redacted::new(Vec::with_capacity(weights.len()));
    for (i, w) in weights.iter().enumerate() {
        let message = Redacted::new(
            w.iter()
                .map(|&x| M31::from_i64(i64::from(x)))
                .collect::<Vec<_>>(),
        );
        let mut row = l
            .encode_row(message.expose_secret(), rng)
            .map_err(|e| match e {
                MaskPrefixError::Entropy(e) => ProverError::EntropyFailure(e),
                _ => invalid("invalid matrix data prefix"),
            })?;
        fft.forward_eval_m31(row.expose_secret(), eval.expose_secret_mut())?;
        for (col, &v) in cols.iter_mut().zip(eval.expose_secret()) {
            col[i] = v;
        }
        data.expose_secret_mut()
            .push(std::mem::take(row.expose_secret_mut()));
    }
    Ok(data)
}
struct EpochMask<F: ExtensionField> {
    ledger: MaskLedger<F>,
    slot: MaskSlotId,
}
/// A freshly salted original signed-i8 source for one compiled detached
/// singleton. Each original data row gets independent hiding coefficients.
/// Registration and each online epoch have physically separate extension PSC
/// blocks. No data prefix, mask, salt, opening or import handle is exposed.
/// Local WAL handles process crashes on healthy storage. Process-memory or
/// VM snapshot rollback remains outside this backend's guarantee.
pub struct PrivateSingletonModelRegistration<F: ExtensionField> {
    plan: PrivateSingletonModelPlanV2,
    data: Redacted<Vec<Vec<M31>>>,
    epochs: Vec<Option<EpochMask<F>>>,
    registration_mask: Option<EpochMask<F>>,
    original: CommittedWitnessRows,
    store: FsWalEpochStore,
}
impl<F: ExtensionField> PrivateSingletonModelRegistration<F> {
    /// Register fresh physical tapes before constructing the final OBRM. The
    /// supplied weights are in the compiled high-row, `(j_low,k)` column order.
    /// `max_codeword_cells` caps the dense reference commitment buffer.
    pub fn fresh(
        plan: PrivateSingletonModelPlanV2,
        weights: &[Vec<i8>],
        path: impl AsRef<Path>,
        policy: EpochStorePolicy,
        max_codeword_cells: usize,
    ) -> Result<Self, ProverError> {
        policy.check(EpochBackend::FsWal)?;
        Self::sample(
            plan,
            weights,
            path.as_ref(),
            max_codeword_cells,
            &mut OsCsprng::new()?,
        )
    }

    fn sample(
        plan: PrivateSingletonModelPlanV2,
        weights: &[Vec<i8>],
        path: &Path,
        max_codeword_cells: usize,
        rng: &mut impl EntropySource,
    ) -> Result<Self, ProverError> {
        let l = plan.coefficients;
        if !(1..=MAX_EPOCHS).contains(&plan.epochs) {
            return Err(invalid("matrix epoch count exceeds local WAL capacity"));
        }
        let rows = plan.rows_data as usize;
        let n = 1usize << l.log_domain();
        let total = rows
            .checked_add((plan.epochs as usize + 1) * F::DEGREE)
            .ok_or_else(|| invalid("model row count overflows"))?;
        if !rows.is_power_of_two()
            || !l.message_len().is_power_of_two()
            || l.width().ilog2() > 22
            || !(1..=oboro_pcs::wire::MAX_OPENINGS).contains(&plan.raw_draws)
            || !plan
                .raw_draws
                .checked_mul(plan.epochs as usize)
                .is_some_and(|x| x <= l.query_budget())
            || !total
                .checked_mul(n)
                .is_some_and(|c| c <= max_codeword_cells)
            || total > u32::MAX as usize
            || weights.len() != rows
            || weights.iter().any(|w| w.len() != l.message_len())
        {
            return Err(invalid(
                "matrix source rows, raw lifetime or cell budget differ from the physical plan",
            ));
        }
        let fft = CircleFftPlan::new(l.log_domain())?;
        let mut cols = Redacted::new(vec![vec![M31::ZERO; total]; n]);
        let data = sample_signed_source_rows(l, weights, &fft, cols.expose_secret_mut(), rng)?;
        let mut registration_mask = None;
        let mut epochs = Vec::with_capacity(plan.epochs as usize);
        let mut code = Redacted::new(vec![F::ZERO; n]);
        for block in 0..=plan.epochs {
            let mut row = Redacted::new(vec![F::ZERO; l.width()]);
            for v in &mut row.expose_secret_mut()[..l.mask_len() + l.message_len()] {
                *v = sample_uniform_ext(rng)?;
            }
            super::write_extension_codeword(
                &fft,
                row.expose_secret(),
                code.expose_secret_mut(),
                cols.expose_secret_mut(),
                rows + block as usize * F::DEGREE,
            )?;
            // The one-shot registration block shares no epoch authority with
            // online slots. A center-only registration never projects this block.
            let epoch = if block == 0 {
                REGISTRATION_MASK_EPOCH
            } else {
                u64::from(block - 1)
            };
            let mut ledger = MaskLedger::new(epoch);
            let slot = ledger.register(
                0,
                MaskPayload::CoeffRow(std::mem::take(row.expose_secret_mut())),
            );
            let block_mask = Some(EpochMask { ledger, slot });
            if block == 0 {
                registration_mask = block_mask;
            } else {
                epochs.push(block_mask);
            }
        }
        let original =
            CommittedWitnessRows::commit_columns(plan.source_id, cols, sample_leaf_salts(rng, n)?)?;
        let store = FsWalEpochStore::create(&original.root(), path, plan.epochs)?;
        Ok(Self {
            plan,
            data,
            epochs,
            registration_mask,
            original,
            store,
        })
    }

    /// Consume the pre-registration handle once the final verifier-only OBRM
    /// containing this root has been independently authenticated. A later
    /// manifest containing this same source cannot change the approved model.
    pub fn bind(
        self,
        verifier: &oboro_pcs::wire::PrivateTokenFoldVerifierV2<'_>,
    ) -> Result<PrivateSingletonModelGeneration<F>, ProverError> {
        verifier.witness_layout::<F>()?;
        let (plan, root) = verifier.registered_matrix();
        if plan != self.plan || root != self.root() {
            return Err(invalid(
                "matrix registration differs from authenticated original source and physical plan",
            ));
        }
        Ok(PrivateSingletonModelGeneration {
            source: self,
            manifest: verifier
                .authenticated_input()
                .statement
                .model_manifest_digest,
        })
    }

    /// Publish this original source root in the registered verifier OBRM.
    pub fn root(&self) -> [u8; 64] {
        self.original.root()
    }
}
/// A physical source and its immutable, authenticated final manifest. The
/// lifetime journal remains keyed to the original physical root.
pub struct PrivateSingletonModelGeneration<F: ExtensionField> {
    source: PrivateSingletonModelRegistration<F>,
    manifest: [u8; 64],
}

impl<F: ExtensionField> PrivateTokenOpeningGeneration<'_, '_, F> {
    /// Finish the detached singleton with its sealed physical registered
    /// matrix. Input digit folds and the Stele/OOD row come from their separate
    /// authority. The model slot and queried matrix columns are generated here.
    /// The original matrix WAL burns before its one allowed PSC read and binds
    /// the SHA-512 of the accepted auxiliary artifact before handoff. Any later
    /// failure consumes that matrix epoch, independently of the escrow charge.
    pub fn verify_with_registered_model(
        self,
        model: &mut PrivateSingletonModelGeneration<F>,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        prefix: &[u8],
        digits: &[Vec<F>],
        stele_ood: &[F],
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, ProverError> {
        let verifier = self.generation.verifier;
        let (plan, _) = verifier.registered_matrix();
        let width = plan.coefficients.width();
        if digits.len() != verifier.digit_groups()
            || digits.iter().any(|d| d.len() != width)
            || stele_ood.len() != width
        {
            return Err(invalid(
                "wrong original registered matrix, physical assignment, or coupled row geometry",
            ));
        }
        let projection = self.generation.begin_projection(lookups, prefix)?;
        let epoch = model.reserve(verifier)?;
        let eq = projection.matrix_row_weights();
        let data = model.source.projected_data(&eq);
        let row = mask_projection(
            data.expose_secret(),
            epoch.mask.expose_secret(),
            projection.psc_y(),
        );
        let mut rows = Redacted::new(Vec::with_capacity(digits.len() + 2));
        rows.expose_secret_mut().extend_from_slice(digits);
        rows.expose_secret_mut().push(row);
        rows.expose_secret_mut().push(stele_ood.to_vec());
        let selected =
            self.select_projected(journal, lookups, prefix, rows.expose_secret(), projection)?;
        model.finish(verifier, selected, epoch.lease)
    }
}

struct ReservedEpoch<F: ExtensionField> {
    lease: crate::EpochLease,
    mask: Redacted<Vec<F>>,
}
fn mask_projection<F: ExtensionField>(data: &[F], mask: &[F], y: F) -> Vec<F> {
    debug_assert_eq!(data.len(), mask.len());
    data.iter().zip(mask).map(|(&x, &p)| x + y * p).collect()
}
impl<F: ExtensionField> PrivateSingletonModelRegistration<F> {
    fn projected_data(&self, eq: &[F]) -> Redacted<Vec<F>> {
        let mut row = Redacted::new(vec![F::ZERO; self.plan.coefficients.width()]);
        for (&weight, source) in eq.iter().zip(self.data.expose_secret()) {
            for (v, &x) in row.expose_secret_mut().iter_mut().zip(source) {
                *v += weight.scale_m31(x);
            }
        }
        row
    }
}
impl<F: ExtensionField> PrivateSingletonModelGeneration<F> {
    fn reserve(
        &mut self,
        v: &oboro_pcs::wire::PrivateTokenFoldVerifierV2<'_>,
    ) -> Result<ReservedEpoch<F>, ProverError> {
        let (plan, root) = v.registered_matrix();
        if v.authenticated_input().statement.model_manifest_digest != self.manifest
            || plan != self.source.plan
            || root != self.source.root()
        {
            return Err(invalid("original model manifest, physical assignment or root differs from bound registration"));
        }
        let epoch = u32::try_from(v.authenticated_input().statement.e_epoch)
            .map_err(|_| invalid("matrix epoch exceeds local lifetime"))?;
        let lease = self
            .source
            .store
            .reserve_expected_epoch(&root, plan.epochs, epoch)?;
        let mut mask = self.source.epochs[epoch as usize]
            .take()
            .ok_or_else(|| invalid("matrix epoch PSC already consumed"))?;
        let row = Redacted::new(
            mask.ledger
                .consume_row_once(mask.slot, u64::from(epoch), 0)?,
        );
        mask.ledger.finalize_epoch()?;
        Ok(ReservedEpoch { lease, mask: row })
    }
    fn finish(
        &mut self,
        verifier: &oboro_pcs::wire::PrivateTokenFoldVerifierV2<'_>,
        selected: PrivateTokenAwaitingModelOpening<'_, '_, F>,
        lease: crate::EpochLease,
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, ProverError> {
        let geom = verifier.model_geometry();
        let q = selected.receipt().raw_draws();
        let opened = Redacted::new(self.source.original.open_q44(geom.cap_depth, q)?);
        let bytes = Redacted::new(opened.expose_secret().encode_segment(
            geom,
            q,
            verifier.limits(),
        )?);
        let checked = selected.verify(bytes.expose_secret())?;
        self.source
            .store
            .commit_epoch_consumed(&lease, checked.artifact_sha512())?;
        Ok(checked)
    }
}

#[cfg(test)]
mod tests;
