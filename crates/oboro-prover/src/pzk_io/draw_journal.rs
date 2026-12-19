//! Crash-durable accounting for one newly generated four-row token source.
mod detached;
use super::{PrivateOutputChecks, PrivateTokenOpening, PrivateTokenPlan, PzkIoWitness};
use crate::epoch::{EpochStore, EpochStorePolicy, FsWalEpochStore, MAX_EPOCHS};
use crate::ProverError;
pub use detached::{
    PrivateApprovedProjection, PrivateApprovedSingletonModel, PrivateMatrixReference,
    PrivateSelfRegisteredSingletonModel, PrivateSingletonModelGeneration,
    PrivateSingletonModelRegistration, PrivateTokenAwaitingModelOpening,
    PrivateTokenOpeningGeneration, PrivateTokenPscBurn, PrivateTokenPscGeneration,
};
use oboro_core::observability::EpochBackend;
use oboro_core::wire::PrivateInferenceInputV2;
use oboro_core::{EntropySource, OsCsprng, Sha512, WireLimits};
use std::path::Path;

fn invalid(reason: &'static str) -> ProverError {
    ProverError::InvalidGeometry { reason }
}

/// One immutable escrow source, its independent fresh mask tape and its single
/// authoritative local journal. Safe construction never imports an old tape or
/// changes its salts, message, selection, layout or journal. A process restart
/// loses this in-memory opening. A new source samples new randomness.
///
/// This backend protects against process crashes on healthy storage. A trusted
/// directory and one journal are required. Cloning a VM, restoring a coherent
/// snapshot or an operator rewriting the journal can reset its high-water mark.
/// The strict rollback policy rejects this backend. No source columns leave it.
pub struct PrivateTokenDrawJournal<'a> {
    witness: &'a PzkIoWitness,
    plan: PrivateTokenPlan,
    prompt_len: usize,
    checks: PrivateOutputChecks<'a>,
    opening: PrivateTokenOpening,
    root: [u8; 64],
    journal_key: [u8; 64],
    store: FsWalEpochStore,
    draws_per_attempt: usize,
    attempts: u32,
}

impl<'a> PrivateTokenDrawJournal<'a> {
    /// Register a fresh source for fixed-size raw Q44 queries. Each attempt
    /// costs `draws_per_attempt` even on abort, retry or repeated positions.
    /// Discard any final incomplete window and respect the WAL's 64-slot limit.
    /// Only previously undisclosed tapes may use this budget.
    pub fn create(
        witness: &'a PzkIoWitness,
        plan: PrivateTokenPlan,
        prompt_len: usize,
        checks: PrivateOutputChecks<'a>,
        draws_per_attempt: usize,
        path: impl AsRef<Path>,
        policy: EpochStorePolicy,
    ) -> Result<Self, ProverError> {
        policy.check(EpochBackend::FsWal)?;
        let attempts = plan
            .layout
            .query_budget()
            .checked_div(draws_per_attempt)
            .ok_or_else(|| invalid("token draw window must be positive"))?
            .min(MAX_EPOCHS as usize) as u32;
        if attempts == 0 {
            return Err(invalid("token draw window exceeds the mask-prefix budget"));
        }
        let opening = PrivateTokenOpening::fresh(&plan.layout)?;
        let root = witness.token_source_root(&plan, prompt_len, checks, &opening)?;
        // Independent of the tape and salts. No secret coefficients are hashed
        // into a filename, returned in an audit record, or accepted from a caller.
        let mut nonce = [0; 64];
        OsCsprng::new()?.fill_bytes(&mut nonce)?;
        let mut sha = Sha512::new();
        sha.update(b"OBORO/private-token-draw-generation/v2\0");
        sha.update(&nonce);
        sha.update(&root);
        sha.update(&witness.descriptor().io_commitment);
        sha.update(&plan.source_id.to_le_bytes());
        sha.update(&(draws_per_attempt as u64).to_le_bytes());
        let journal_key = sha.finalize();
        let store = FsWalEpochStore::create(&journal_key, path, attempts)?;
        Ok(Self {
            witness,
            plan,
            prompt_len,
            checks,
            opening,
            root,
            journal_key,
            store,
            draws_per_attempt,
            attempts,
        })
    }

    /// The client uses this root in its authenticated V2 request.
    pub fn root(&self) -> &[u8; 64] {
        &self.root
    }

    /// Burn the complete raw draw sequence derived at the detached-token fold
    /// barrier. The query token carries the original authenticated request.
    /// This charges only this escrow tape. The dedicated Phase 1 PSC blocks
    /// have their own single-use requirement. This method emits no opening.
    pub fn reserve_fold(
        &self,
        pending: oboro_pcs::wire::PrivateTokenFoldDrawV2<'_>,
        limits: &WireLimits,
    ) -> Result<PrivateTokenDrawReservation<'_>, ProverError> {
        let (authenticated, raw_draws) =
            pending.into_source_draws(self.plan.source_id, self.plan.layout)?;
        self.reserve(authenticated, raw_draws, limits)
    }

    /// Match the application's authenticated request and original opened root.
    /// The caller obtains the raw sequence from the appropriate PCS transcript
    /// barrier. This function checks its extent and budget, not its derivation.
    /// The store synchronizes the burn before returning the reservation.
    pub fn reserve(
        &self,
        authenticated: &PrivateInferenceInputV2,
        raw_draws: Vec<usize>,
        limits: &WireLimits,
    ) -> Result<PrivateTokenDrawReservation<'_>, ProverError> {
        self.reserve_material(authenticated, raw_draws, limits, || {
            self.recompute_root().map(|r| (r, ()))
        })
        .map(|(r, _)| r)
    }

    fn recompute_root(&self) -> Result<[u8; 64], ProverError> {
        self.witness
            .token_source_root(&self.plan, self.prompt_len, self.checks, &self.opening)
    }

    // Only private callers supply the original material constructor. The root
    // comparison is common to the digest-only and openable forms. Raw columns
    // are never selected until the successfully charged material returns.
    fn reserve_material<R>(
        &self,
        authenticated: &PrivateInferenceInputV2,
        raw_draws: Vec<usize>,
        limits: &WireLimits,
        original: impl FnOnce() -> Result<([u8; 64], R), ProverError>,
    ) -> Result<(PrivateTokenDrawReservation<'_>, R), ProverError> {
        let index = usize::from(self.plan.request_index);
        let requests = authenticated
            .checked_requests(limits)
            .map_err(oboro_pcs::wire::VerifyError::from)?;
        if authenticated.statement.session_id != *self.witness.session_id()
            || authenticated.statement.t_chk != self.plan.checked_capacity
            || requests.get(index) != Some(self.witness.descriptor())
            || authenticated.token_sources.get(index).map(|s| s.root) != Some(self.root)
        {
            return Err(invalid(
                "token draw differs from the original authenticated source",
            ));
        }
        let domain = 1usize << self.plan.layout.log_domain();
        if raw_draws.len() != self.draws_per_attempt || raw_draws.iter().any(|&x| x >= domain) {
            return Err(invalid(
                "token draw sequence differs from the configured window",
            ));
        }
        let (root, material) = original()?;
        if root != self.root {
            return Err(invalid("token tape no longer opens its original root"));
        }
        let lease = self
            .store
            .reserve_next_epoch(&self.journal_key, self.attempts)?;
        Ok((
            PrivateTokenDrawReservation {
                root: &self.root,
                raw_draws,
                attempt: lease.epoch_index,
            },
            material,
        ))
    }
}

/// An already-burned window. Dropping this value keeps the charge. It exposes
/// only public query coordinates and the original source root. No masked leaf,
/// salt, query derivation or confidential proof is certified by this receipt.
pub struct PrivateTokenDrawReservation<'a> {
    root: &'a [u8; 64],
    raw_draws: Vec<usize>,
    attempt: u32,
}

impl PrivateTokenDrawReservation<'_> {
    pub fn root(&self) -> &[u8; 64] {
        self.root
    }
    pub fn raw_draws(&self) -> &[usize] {
        &self.raw_draws
    }
    pub fn attempt(&self) -> u32 {
        self.attempt
    }
}

#[cfg(test)]
mod tests;
