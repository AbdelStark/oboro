use super::*;
use oboro_pcs::wire::{
    sections::Phase2Roots, PrivateMatrixSelfReceiptV1, PrivateMatrixSelfRegistrationV1,
    PrivateTokenFoldVerifierV2,
};

/// Original model, with joint codeword proximity checked independently of any
/// reference center. Signed-byte range and independent entropy are separate.
pub struct PrivateSelfRegisteredSingletonModel<F: ExtensionField> {
    model: PrivateSingletonModelGeneration<F>,
    registration: PrivateMatrixSelfReceiptV1,
}
impl<F: ExtensionField> PrivateSingletonModelGeneration<F> {
    /// This consumes the original owner instead of a center certification. One
    /// exact physical root funds one certification window. The registration
    /// mask never leaves the consuming in-process operation.
    pub fn certify_original_codeword(
        mut self,
        v: &PrivateTokenFoldVerifierV2<'_>,
        path: impl AsRef<Path>,
        policy: EpochStorePolicy,
        max_cells: usize,
    ) -> Result<PrivateSelfRegisteredSingletonModel<F>, ProverError> {
        policy.check(EpochBackend::FsWal)?;
        let (p, r) = v.registered_matrix();
        if self.manifest != v.authenticated_input().statement.model_manifest_digest
            || p != self.source.plan
            || r != self.source.root()
        {
            return Err(invalid(
                "self-registration must use the exact original model and OBRM",
            ));
        }
        let check = PrivateMatrixSelfRegistrationV1::<F>::new(v, max_cells)?;
        // Same certification authority as the alternative approved-center
        // profile, independent of manifest bytes, session and online epochs.
        let key = super::reference::journal_key(b"candidate", &r);
        let store = FsWalEpochStore::create(&key, path, 1)?;
        let lease = store.reserve_expected_epoch(&key, 1, 0)?;
        let mut mask = self
            .source
            .registration_mask
            .take()
            .ok_or_else(|| invalid("original registration PSC already consumed"))?;
        let coeff = Redacted::new(mask.ledger.consume_row_once(
            mask.slot,
            REGISTRATION_MASK_EPOCH,
            0,
        )?);
        mask.ledger.finalize_epoch()?;
        let registration =
            check.verify_original_tape(&self.source.original, coeff.expose_secret())?;
        registration.check_source(v)?;
        store.commit_epoch_consumed(&lease, registration.artifact_sha512())?;
        Ok(PrivateSelfRegisteredSingletonModel {
            model: self,
            registration,
        })
    }
}
impl<F: ExtensionField> PrivateSelfRegisteredSingletonModel<F> {
    pub fn registration(&self) -> &PrivateMatrixSelfReceiptV1 {
        &self.registration
    }
    pub fn verify_signed_projection(
        &mut self,
        v: &PrivateTokenFoldVerifierV2<'_>,
        journal: &PrivateTokenDrawJournal<'_>,
        lookups: &PrivateLookupPlanV2,
        phase2: &Phase2Roots,
        digits: &[Vec<i16>],
        max_witness_cells: usize,
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, ProverError> {
        self.registration.check_source(v)?;
        self.model
            .verify_signed_projection(v, journal, lookups, phase2, digits, max_witness_cells)
    }
}
