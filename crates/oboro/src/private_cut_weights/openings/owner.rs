use super::super::{
    prover::{fresh_masks, PrivateFold},
    round,
};
use super::*;
use crate::core::{sample_uniform_ext, EntropySource, OsCsprng, Redacted, ZeroizeOnDrop};
use crate::pcs::{CircleFftPlan, MaskLedger, MaskPayload, SaltedMerkleTree512, LEAF_SALT_BYTES};
use crate::{EpochStore, ProverError};

/// Public output of a one-use source epoch. The matching initial aggregate and
/// mask root must also be carried by a preceding private BDT protocol.
pub struct CoupledCutProof<F> {
    pub mask_root: [u8; 64],
    pub messages: MaskedCutMessages<F>,
    pub evidence: CoupledCutEvidence<F>,
}

fn random_prefix<F: ExtensionField>(
    layout: MaskPrefixLayout,
    rng: &mut impl EntropySource,
) -> Result<Redacted<Vec<F>>, OboroError> {
    let mut row = Redacted::new(vec![F::ZERO; layout.width()]);
    for v in &mut row.expose_secret_mut()[..layout.mask_len()] {
        *v = sample_uniform_ext(rng).map_err(ProverError::from)?;
    }
    Ok(row)
}

fn pack<F: ExtensionField>(row: &mut [F], start: usize, u: &SteleUMask<F>, blinds: &[F; 2]) {
    let end = start + 3 * u.round_polys().len();
    for (&c, word) in u.round_polys().iter().flatten().zip(&mut row[start..end]) {
        *word = c;
    }
    row[end..end + 2].copy_from_slice(blinds);
}

struct CommittedMaskColumns {
    tree: SaltedMerkleTree512,
    columns: Redacted<Vec<Vec<M31>>>,
}

fn commit_masks<F: ExtensionField>(
    layout: MaskPrefixLayout,
    rows: [&[F]; 2],
    rng: &mut impl EntropySource,
) -> Result<CommittedMaskColumns, OboroError> {
    let n = 1 << layout.log_domain();
    let fft = CircleFftPlan::new(layout.log_domain()).map_err(PcsError::from)?;
    let mut columns = Redacted::new(vec![vec![M31::ZERO; 2 * F::DEGREE]; n]);
    let mut evals = Redacted::new(vec![F::ZERO; n]);
    let mut encoded = Redacted::new(Vec::with_capacity(F::WIRE_BYTES));
    for (i, row) in rows.into_iter().enumerate() {
        fft.forward_eval_ext(row, evals.expose_secret_mut())
            .map_err(PcsError::from)?;
        for (&value, col) in evals
            .expose_secret()
            .iter()
            .zip(columns.expose_secret_mut())
        {
            value.write_le_bytes(encoded.expose_secret_mut());
            for (dst, word) in col[i * F::DEGREE..(i + 1) * F::DEGREE]
                .iter_mut()
                .zip(encoded.expose_secret().chunks_exact(4))
            {
                *dst = M31::from_canonical_checked(u32::from_le_bytes(
                    word.try_into().expect("tower limb"),
                ))
                .expect("canonical field");
            }
            encoded.expose_secret_mut().zeroize_in_place();
            encoded.expose_secret_mut().clear();
        }
    }
    let mut salts = Redacted::new(vec![[0u8; LEAF_SALT_BYTES]; n]);
    for salt in salts.expose_secret_mut() {
        rng.fill_bytes(salt).map_err(ProverError::from)?;
    }
    let tree = SaltedMerkleTree512::build(
        MASK_SOURCE,
        columns.expose_secret(),
        std::mem::take(salts.expose_secret_mut()),
    )
    .map_err(PcsError::from)?;
    Ok(CommittedMaskColumns { tree, columns })
}

impl<F: ExtensionField> RegisteredCutOpenings<'_, '_, F> {
    /// Prove from the original registered coefficient rows and its registered,
    /// independent epoch mask. The source callback receives only the derived
    /// column indices. The trusted store burns this model epoch even if proving
    /// subsequently fails. Both original roots are checked before release.
    pub fn prove_with_original_source(
        &self,
        header: &ObroHeader,
        data: &Redacted<Vec<Vec<M31>>>,
        epoch_mask: Redacted<Vec<F>>,
        original_open: impl FnOnce(&[usize]) -> Result<Q44OpeningBundle, crate::pcs::MerkleError>,
        store: &impl EpochStore,
    ) -> Result<CoupledCutProof<F>, OboroError> {
        if self.flags != header.flags
            || self.profile != header.profile
            || data.expose_secret().len() != self.rows
            || epoch_mask.expose_secret().len() != self.model.width()
        {
            return Err(mismatch());
        }
        self.statement.checked_bits(header)?;
        let mut weights = Redacted::new(Vec::with_capacity(self.rows * self.model.message_len()));
        for row in data.expose_secret() {
            let end = self.model.mask_len() + self.model.message_len();
            if row.len() != self.model.width() || row[end..].iter().any(|&v| v != M31::ZERO) {
                return Err(mismatch());
            }
            for &w in &row[self.model.mask_len()..end] {
                weights
                    .expose_secret_mut()
                    .push(i8::try_from(w.to_centered_i64()).map_err(|_| mismatch())?);
            }
        }
        message(epoch_mask.expose_secret(), self.model)?;
        let lease =
            store.reserve_expected_epoch(&self.statement.source_root, self.epochs, self.epoch)?;
        if lease.model_root != self.statement.source_root
            || lease.epoch_index != self.epoch
            || lease.max_epochs_p != self.epochs
        {
            return Err(mismatch());
        }
        let mut rng = OsCsprng::new().map_err(ProverError::from)?;
        let n = self.statement.plan.source_bits(self.statement.source_id)?;
        let (u, blinds) = fresh_masks(n, &mut rng)?;
        let (ood, ood_blinds) = fresh_masks(n, &mut rng)?;
        let mut witness = random_prefix(self.masks, &mut rng)?;
        let mut independent = random_prefix(self.masks, &mut rng)?;
        pack(
            witness.expose_secret_mut(),
            self.masks.mask_len(),
            &u,
            blinds.expose_secret(),
        );
        pack(
            independent.expose_secret_mut(),
            self.masks.mask_len(),
            &ood,
            ood_blinds.expose_secret(),
        );
        let CommittedMaskColumns { tree, columns } = commit_masks(
            self.masks,
            [witness.expose_secret(), independent.expose_secret()],
            &mut rng,
        )?;
        let root = tree.root();
        // Keep only the committed prefix of the first row until its one
        // consuming read. The Stele and PSC slots own its logical contents.
        F::zeroize_slice(&mut witness.expose_secret_mut()[self.masks.mask_len()..]);
        let epoch = u64::from(self.epoch);
        let mut ledger = MaskLedger::new(epoch);
        let u_slot = ledger.register(0, MaskPayload::SteleU(u));
        let psc = ledger.register(
            0,
            MaskPayload::PscRow {
                claim_blind: blinds.expose_secret()[0],
                row: vec![blinds.expose_secret()[1]],
            },
        );
        let prefix = ledger.register(
            0,
            MaskPayload::CoeffRow(std::mem::take(witness.expose_secret_mut())),
        );
        let ood_slot = ledger.register(
            0,
            MaskPayload::OodRow(std::mem::take(independent.expose_secret_mut())),
        );
        let mut model_mask = epoch_mask;
        let model_slot = ledger.register(
            0,
            MaskPayload::CoeffRow(std::mem::take(model_mask.expose_secret_mut())),
        );
        let u = ledger
            .consume_stele_u_once(u_slot, epoch, 0)
            .map_err(ProverError::from)?;
        let (pads, t) = ledger
            .consume_psc_once(psc, epoch, 0)
            .map_err(ProverError::from)?;
        let pads = Redacted::new(pads);
        let blinds = Redacted::new([t, pads.expose_secret()[0]]);
        let mut kernel = vec![F::ZERO; weights.expose_secret().len()];
        self.statement.plan.fill_boolean_kernel(
            self.statement.source_id,
            self.statement.check_point_msb,
            &mut kernel,
        )?;
        let fold = PrivateFold::new(kernel, weights.expose_secret(), &u, blinds.expose_secret());
        let aggregate = fold.masked_aggregate();
        let (mut transcript, _, _) =
            self.statement
                .begin_bound(header, &root, aggregate, Some(&self.context))?;
        let messages =
            fold.messages(aggregate, |claim, poly| round(&mut transcript, claim, poly))?;
        let pending = self.statement.replay_bound(
            header,
            &root,
            aggregate,
            &messages,
            Some(&self.context),
        )?;
        let r = &pending.claims.source_point_msb;
        let (hi, lo) = r.split_at(self.rows.ilog2() as usize);
        let ood_row = Redacted::new(
            ledger
                .consume_ood_once(ood_slot, epoch, 0)
                .map_err(ProverError::from)?,
        );
        let model_mask = Redacted::new(
            ledger
                .consume_row_once(model_slot, epoch, 0)
                .map_err(ProverError::from)?,
        );
        let mut actual = Redacted::new(
            ledger
                .consume_row_once(prefix, epoch, 0)
                .map_err(ProverError::from)?,
        );
        ledger.finalize_epoch().map_err(ProverError::from)?;
        pack(
            actual.expose_secret_mut(),
            self.masks.mask_len(),
            &u,
            blinds.expose_secret(),
        );
        let [uo, to, po] = packed_functionals(message(ood_row.expose_secret(), self.masks)?, r)?;
        let delta_weight = eval_mle(message(model_mask.expose_secret(), self.model)?, lo) + po;
        let delta_masks = uo + to - pending.claims.kernel * po;
        let mut transcript = pending.transcript;
        let gamma = mix(&mut transcript, delta_weight, delta_masks)?;
        let mixed_masks: Vec<F> = actual
            .expose_secret()
            .iter()
            .zip(ood_row.expose_secret())
            .map(|(&a, &b)| a + gamma * b)
            .collect();
        let mut mixed_model: Vec<F> = model_mask
            .expose_secret()
            .iter()
            .map(|&v| gamma * v)
            .collect();
        for (row, w) in data.expose_secret().iter().zip(basis(hi)) {
            for (out, &v) in mixed_model.iter_mut().zip(row) {
                *out += w.scale_m31(v);
            }
        }
        let qs = self.queries(&mut transcript, &mixed_model, &mixed_masks)?;
        let evidence = CoupledCutEvidence {
            delta_weight,
            delta_masks,
            mixed_model,
            mixed_masks,
            model_opening: original_open(&qs).map_err(PcsError::from)?,
            mask_opening: tree
                .open_q44(self.cap, &qs, columns.expose_secret())
                .map_err(PcsError::from)?,
        };
        self.verify(header, &root, aggregate, &messages, &evidence)?;
        let proof = CoupledCutProof {
            mask_root: root,
            messages,
            evidence,
        };
        store.commit_epoch_consumed(&lease, &self.proof_digest(header, &proof, &qs)?)?;
        Ok(proof)
    }

    fn proof_digest(
        &self,
        header: &ObroHeader,
        proof: &CoupledCutProof<F>,
        queries: &[usize],
    ) -> Result<[u8; 64], OboroError> {
        let mut h = Sha512::new();
        h.update(EPOCH_RECORD_DOMAIN);
        h.update(&self.context);
        h.update(&header.encode());
        h.update(&proof.mask_root);
        h.update(&encode(self.statement.check_point_msb));
        h.update(&encode(&[
            proof.messages.masked_aggregate,
            proof.messages.masked_weight,
            proof.messages.mask_correction,
            proof.evidence.delta_weight,
            proof.evidence.delta_masks,
        ]));
        for round in &proof.messages.rounds {
            h.update(&encode(round));
        }
        for row in [&proof.evidence.mixed_model, &proof.evidence.mixed_masks] {
            for chunk in row.chunks(64) {
                h.update(&encode(chunk));
            }
        }
        for (bundle, source_id, active_rows) in [
            (
                &proof.evidence.model_opening,
                self.statement.source_id,
                self.active_model,
            ),
            (
                &proof.evidence.mask_opening,
                MASK_SOURCE,
                (2 * F::DEGREE) as u32,
            ),
        ] {
            h.update(&bundle.encode_segment(
                Q44SegmentGeometry {
                    source_id,
                    active_rows,
                    tree_depth: self.model.log_domain() as u8,
                    cap_depth: self.cap,
                },
                queries,
                &self.limits,
            )?);
        }
        Ok(h.finalize())
    }
}
