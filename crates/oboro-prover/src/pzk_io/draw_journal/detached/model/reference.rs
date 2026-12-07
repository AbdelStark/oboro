//! Exclusive one-pair custody for original matrix data equivalence.
use super::*;
use oboro_core::Sha512;
pub use oboro_pcs::wire::PrivateApprovedProjection;
use oboro_pcs::wire::PrivateMatrixCenterReceiptV1;
use oboro_pcs::wire::{
    sections::Phase2Roots, ApprovedMatrixCenterV1, PrivateMatrixCenterCheckV1,
    PrivateTokenFoldVerifierV2,
};

pub(super) fn journal_key(role: &[u8], root: &[u8; 64]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBRO-ORIGINAL-MATRIX-REGISTRATION-WAL-V1");
    h.update(role);
    h.update(root);
    h.finalize()
}
/// Independently generated data-only tree for the approved signed checkpoint.
/// Publish its source ID and root through the application's approval channel.
/// This non-clone owner offers no independent openings, exports or reuse.
pub struct PrivateMatrixReference {
    plan: PrivateSingletonModelPlanV2,
    pin: ApprovedMatrixCenterV1,
    prefixes: Redacted<Vec<Vec<M31>>>,
    tree: CommittedWitnessRows,
    store: FsWalEpochStore,
}
impl PrivateMatrixReference {
    pub fn fresh(
        plan: PrivateSingletonModelPlanV2,
        source_id: u32,
        weights: &[Vec<i8>],
        path: impl AsRef<Path>,
        policy: EpochStorePolicy,
        max_cells: usize,
    ) -> Result<Self, ProverError> {
        policy.check(EpochBackend::FsWal)?;
        let l = plan.coefficients;
        let n = 1usize << l.log_domain();
        let rows = plan.rows_data as usize;
        if source_id == plan.source_id
            || !rows.is_power_of_two()
            || !l.message_len().is_power_of_two()
            || l.width().ilog2() > 22
            || !rows.checked_mul(n).is_some_and(|c| c <= max_cells)
            || weights.len() != rows
            || weights.iter().any(|r| r.len() != l.message_len())
        {
            return Err(invalid(
                "wrong approved signed checkpoint dimensions, source ID or cell budget",
            ));
        }
        let mut rng = OsCsprng::new()?;
        let fft = CircleFftPlan::new(l.log_domain())?;
        let mut cols = Redacted::new(vec![vec![M31::ZERO; rows]; n]);
        let data = sample_signed_source_rows(l, weights, &fft, cols.expose_secret_mut(), &mut rng)?;
        let prefixes = Redacted::new(
            data.expose_secret()
                .iter()
                .map(|r| r[..l.mask_len()].to_vec())
                .collect(),
        );
        drop(data);
        let tree =
            CommittedWitnessRows::commit_columns(source_id, cols, sample_leaf_salts(&mut rng, n)?)?;
        let pin = ApprovedMatrixCenterV1 {
            source_id,
            root: tree.root(),
        };
        let store = FsWalEpochStore::create(&journal_key(b"center", &pin.root), path, 1)?;
        Ok(Self {
            plan,
            pin,
            prefixes,
            tree,
            store,
        })
    }
    pub fn pin(&self) -> ApprovedMatrixCenterV1 {
        self.pin
    }
}

/// Only a successful original registration check can produce this handle.
/// Each online projection executes the independent three-source verifier and
/// carries the digest of the actual accepted registration as provenance.
pub struct PrivateApprovedSingletonModel<F: ExtensionField> {
    model: PrivateSingletonModelGeneration<F>,
    certificate: PrivateMatrixCenterReceiptV1,
    approved: ApprovedMatrixCenterV1,
}

impl<F: ExtensionField> PrivateSingletonModelGeneration<F> {
    /// Consume both original owners. The independently supplied approved pin
    /// must match before either journal is burned. Both durable burns precede
    /// computation of ANY prefix differences or access to either opened column.
    /// No receipt is returned until both WALs bind the exact certificate digest.
    pub fn certify_against_reference(
        self,
        verifier: &PrivateTokenFoldVerifierV2<'_>,
        reference: PrivateMatrixReference,
        approved: ApprovedMatrixCenterV1,
        path: impl AsRef<Path>,
        policy: EpochStorePolicy,
        max_cells: usize,
    ) -> Result<PrivateApprovedSingletonModel<F>, ProverError> {
        policy.check(EpochBackend::FsWal)?;
        let (plan, root) = verifier.registered_matrix();
        if self.manifest
            != verifier
                .authenticated_input()
                .statement
                .model_manifest_digest
            || root != self.source.root()
            || plan != self.source.plan
            || reference.plan != plan
            || approved != reference.pin
        {
            return Err(invalid(
                "candidate, authenticated reference or exact original matrix plan differs",
            ));
        }
        let check = PrivateMatrixCenterCheckV1::new(verifier, approved, max_cells)?;
        let key = journal_key(b"candidate", &root);
        let store = FsWalEpochStore::create(&key, path, 1)?;
        let candidate_lease = store.reserve_expected_epoch(&key, 1, 0)?;
        let center_lease = reference.store.reserve_expected_epoch(
            &journal_key(b"center", &approved.root),
            1,
            0,
        )?;
        let mut diff = Redacted::new(Vec::new());
        for (c, a) in self
            .source
            .data
            .expose_secret()
            .iter()
            .zip(reference.prefixes.expose_secret())
        {
            for (&cv, &av) in c.iter().zip(a) {
                diff.expose_secret_mut()
                    .extend((cv - av).value().to_le_bytes());
            }
        }
        let draw = check.prepare_local_draw(diff.expose_secret())?;
        let cap = verifier.model_geometry().cap_depth;
        let original = Redacted::new(self.source.original.open_q44(cap, draw.raw_draws())?);
        let center = Redacted::new(reference.tree.open_q44(cap, draw.raw_draws())?);
        let receipt = draw.verify_openings(original.expose_secret(), center.expose_secret())?;
        let certificate = *receipt.artifact_sha512();
        receipt.check_source(verifier, approved)?;
        store.commit_epoch_consumed(&candidate_lease, &certificate)?;
        reference
            .store
            .commit_epoch_consumed(&center_lease, &certificate)?;
        Ok(PrivateApprovedSingletonModel {
            model: self,
            certificate: receipt,
            approved,
        })
    }
}
impl<F: ExtensionField> PrivateApprovedSingletonModel<F> {
    /// The immutable, accepted offline certificate may be composed with many
    /// online epochs; replaying it discloses no additional coordinates.
    pub fn registration(&self) -> &PrivateMatrixCenterReceiptV1 {
        &self.certificate
    }
    pub fn verify_signed_projection(
        &mut self,
        verifier: &PrivateTokenFoldVerifierV2<'_>,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        phase2: &Phase2Roots,
        digits: &[Vec<i16>],
        max_witness_cells: usize,
    ) -> Result<PrivateApprovedProjection<F>, ProverError> {
        let endpoint = self.model.verify_signed_projection(
            verifier,
            journal,
            lookups,
            phase2,
            digits,
            max_witness_cells,
        )?;
        Ok(self
            .certificate
            .bind_projection(verifier, self.approved, endpoint)?)
    }
}
