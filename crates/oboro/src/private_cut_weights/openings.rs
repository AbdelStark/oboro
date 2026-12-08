//! Two coupled linear openings for the prescribed F13 source point.
//! The caller authorizes the exact verifier manifest and compiled mask-first
//! registration. Authentication here checks the sampled original columns.
use super::{
    encode, mismatch, CutWeightOpeningClaims, CutWeightStatement, MaskedCutMessages,
    PendingCutWeightOpenings,
};
use crate::core::{
    sha512, ArithmeticProfile, ChallengePhase, ExtensionField, ObroHeader, RegimeFlags, Sha512,
    Transcript512, WireLimits, M31,
};
use crate::ir::bdt_gkr::PublicCutWeightPlan;
use crate::pcs::{
    circle::eval_circle_coeff_row_ext,
    mask_prefix::MaskPrefixLayout,
    merkle_q44::{Q44SegmentGeometry, Q44VerificationPlan, Q44VerificationScratch},
    udr::{compute_policy3_udr_pcs_error_for, require_policy3_security},
    wire::{ObmCertificate, ObmDecodeMode, MAX_OPENINGS},
    CirclePoint, Q44OpeningBundle, SteleUMask,
};
use crate::{OboroError, PcsError};

#[cfg(feature = "proving")]
mod owner;
#[cfg(feature = "proving")]
pub use owner::CoupledCutProof;

const EPOCH_RECORD_DOMAIN: &[u8] = b"oboro:f13:registered-source-epoch-record:v1";
const MASK_SOURCE: u32 = 0xf1300001;

/// The externally authorized manifest and compiled static IR prescribe the
/// original model. The same epoch mask may be used for only this one proof.
#[derive(Clone, Copy, Debug)]
pub struct CutOpeningAuthorization {
    pub manifest_sha512: [u8; 64],
    pub compiled_base_ir: [u8; 64],
    pub source_id: u32,
    pub epoch: u32,
    pub cap_depth: u8,
}

impl CutOpeningAuthorization {
    /// Domain for a registered source with independent random prefix words, a
    /// logical row-major message and zero padding, plus one online mask per epoch.
    pub fn registered_ir(
        base: &[u8; 64],
        plan: &PublicCutWeightPlan<'_>,
        source_id: u32,
        cap_depth: u8,
    ) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"oboro:f13:mask-first-model-and-ood-tape:v1");
        h.update(base);
        h.update(&plan.schedule_digest());
        h.update(&source_id.to_le_bytes());
        h.update(&MASK_SOURCE.to_le_bytes());
        h.update(&[cap_depth]);
        h.finalize()
    }
}

/// Both delta claims precede the common nonzero challenge. The two mixed
/// coefficient rows precede the opening indices. Bundles open the original roots.
#[derive(Clone, Debug)]
pub struct CoupledCutEvidence<F> {
    pub delta_weight: F,
    pub delta_masks: F,
    pub mixed_model: Vec<F>,
    pub mixed_masks: Vec<F>,
    pub model_opening: Q44OpeningBundle,
    pub mask_opening: Q44OpeningBundle,
}

/// Only sampled equality and authentication counts. Registration proximity,
/// the previous BDT aggregate, privacy composition and inference remain external.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CutOpeningCounts {
    pub raw_draws: usize,
    pub distinct_columns_per_root: usize,
    /// Canonical input bytes hashed into the source epoch journal.
    pub epoch_record_input_bytes: usize,
}

pub struct RegisteredCutOpenings<'a, 's, F> {
    statement: CutWeightStatement<'a, 's, F>,
    context: [u8; 64],
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    model: MaskPrefixLayout,
    masks: MaskPrefixLayout,
    rows: usize,
    mask_offset: usize,
    active_model: u32,
    q: usize,
    cap: u8,
    limits: WireLimits,
    #[cfg(feature = "proving")]
    epochs: u32,
    #[cfg(feature = "proving")]
    epoch: u32,
}

impl<'a, 's, F: ExtensionField> RegisteredCutOpenings<'a, 's, F> {
    pub fn from_verifier_manifest(
        plan: &'a PublicCutWeightPlan<'s>,
        check_point_msb: &'a [F],
        auth: &CutOpeningAuthorization,
        manifest: &[u8],
        limits: &WireLimits,
    ) -> Result<Self, OboroError> {
        if manifest.len() > limits.max_obm_bytes || sha512(manifest) != auth.manifest_sha512 {
            return Err(mismatch());
        }
        let cert = ObmCertificate::from_obm_bytes_with_limits(
            manifest,
            ObmDecodeMode::VerifierOnly,
            limits,
        )?;
        let b = cert.blueprint;
        let s = cert
            .sources
            .iter()
            .find(|s| s.source_id == auth.source_id)
            .ok_or_else(mismatch)?;
        let bits = usize::from(plan.source_bits(auth.source_id)?);
        let q = b.q_open as usize;
        let depth = u32::from(b.uniform_log_cols_m0) + u32::from(b.blowup_bits);
        if !matches!(
            (cert.profile, F::DEGREE),
            (ArithmeticProfile::ExactCqis12M31WorldB, 12)
                | (ArithmeticProfile::ExactCqis16M31Td, 16)
        ) || !cert.flags.contains(RegimeFlags::ZK_TV0)
            || cert.flags.contains(RegimeFlags::B_SYNC)
            || cert.flags.contains(RegimeFlags::ACTIVE_MOE)
            || s.expert_idx != u16::MAX
            || b.ir_static_digest
                != CutOpeningAuthorization::registered_ir(
                    &auth.compiled_base_ir,
                    plan,
                    auth.source_id,
                    auth.cap_depth,
                )
            || cert.sources.iter().any(|s| s.source_id == MASK_SOURCE)
            || auth.epoch >= b.epochs_p
            || !(1..=MAX_OPENINGS).contains(&q)
            || !s.rows_data.is_power_of_two()
            || !s.cols_msg.is_power_of_two()
            || bits == 0
            || bits > limits.max_sumcheck_rounds as usize
            || s.rows_data.ilog2() + s.cols_msg.ilog2() != bits as u32
            || check_point_msb.len() != usize::from(plan.check_bits())
        {
            return Err(mismatch());
        }
        let log_cols = u32::from(b.uniform_log_cols_m0);
        SteleUMask::<F>::validate_packing(log_cols).map_err(PcsError::from)?;
        Q44VerificationPlan::validate_geometry(depth as u8, auth.cap_depth)?;
        let model = MaskPrefixLayout::new(
            s.cols_msg as usize,
            log_cols,
            depth,
            b.q_cert as usize,
            b.epochs_p as usize,
            q,
        )
        .map_err(|_| mismatch())?;
        let masks = MaskPrefixLayout::new(3 * bits + 2, log_cols, depth, 0, 1, q)
            .map_err(|_| mismatch())?;
        if model.mask_len() != b.r_rand as usize
            || model.width() > limits.max_obp_bytes / (2 * F::WIRE_BYTES)
        {
            return Err(mismatch());
        }
        let active_model = s.rows_data + s.rows_mask;
        // Registered-field numerical opening schedule guard, for both source
        // trees. Actual codeword proximity remains a registration obligation.
        let error = |rows: u32| {
            compute_policy3_udr_pcs_error_for::<F>(
                model.width(),
                1 << depth,
                u32::BITS - (rows - 1).leading_zeros(),
                q,
            )
            .map_err(PcsError::from)
        };
        let total = crate::core::transcript::round_error_up(
            error(active_model)? + error((2 * F::DEGREE) as u32)?,
        );
        require_policy3_security(total).map_err(PcsError::from)?;
        let mut hash = Sha512::new();
        hash.update(b"oboro:f13:online-source-epoch:v1");
        hash.update(&auth.manifest_sha512);
        hash.update(&b.ir_static_digest);
        hash.update(&auth.epoch.to_le_bytes());
        Ok(Self {
            statement: CutWeightStatement {
                plan,
                source_id: auth.source_id,
                source_root: s.root,
                check_point_msb,
            },
            context: hash.finalize(),
            profile: cert.profile,
            flags: cert.flags,
            model,
            masks,
            rows: s.rows_data as usize,
            mask_offset: s.rows_data as usize + (auth.epoch as usize + 1) * F::DEGREE,
            active_model,
            q,
            cap: auth.cap_depth,
            limits: *limits,
            #[cfg(feature = "proving")]
            epochs: b.epochs_p,
            #[cfg(feature = "proving")]
            epoch: auth.epoch,
        })
    }

    pub fn replay_arithmetic(
        &self,
        header: &ObroHeader,
        mask_root: &[u8; 64],
        expected_masked_aggregate: F,
        messages: &MaskedCutMessages<F>,
    ) -> Result<PendingCutWeightOpenings<F>, OboroError> {
        if header.profile != self.profile || header.flags != self.flags {
            return Err(mismatch());
        }
        self.statement.replay_bound(
            header,
            mask_root,
            expected_masked_aggregate,
            messages,
            Some(&self.context),
        )
    }

    /// The caller obtains the mask root and blinded aggregate from the earlier
    /// protocol. The verifier derives the source point, mixing challenge and
    /// every sampled column; none are caller-provided coordinates.
    pub fn verify(
        &self,
        header: &ObroHeader,
        mask_root: &[u8; 64],
        expected_masked_aggregate: F,
        messages: &MaskedCutMessages<F>,
        evidence: &CoupledCutEvidence<F>,
    ) -> Result<CutOpeningCounts, OboroError> {
        let sumcheck_bits = usize::from(self.statement.plan.source_bits(self.statement.source_id)?);
        if messages.rounds.len() != sumcheck_bits
            || evidence.mixed_model.len() != self.model.width()
            || evidence.mixed_masks.len() != self.masks.width()
        {
            return Err(mismatch());
        }
        let field_scalars = self.statement.check_point_msb.len()
            + 5
            + 3 * sumcheck_bits
            + self.model.width()
            + self.masks.width();
        let base = EPOCH_RECORD_DOMAIN.len() + 64 + 16 + 64 + field_scalars * F::WIRE_BYTES;
        let model_bytes = evidence.model_opening.structural_bytes(&self.limits)?;
        let mask_bytes = evidence.mask_opening.structural_bytes(&self.limits)?;
        let evidence_bytes = base
            .checked_add(model_bytes)
            .and_then(|v| v.checked_add(mask_bytes))
            .ok_or_else(mismatch)?;
        if evidence_bytes > self.limits.max_obp_bytes {
            return Err(mismatch());
        }
        let pending =
            self.replay_arithmetic(header, mask_root, expected_masked_aggregate, messages)?;
        let mut transcript = pending.transcript;
        let gamma = mix(&mut transcript, evidence.delta_weight, evidence.delta_masks)?;
        let c = &pending.claims;
        let (hi, lo) = c.source_point_msb.split_at(self.rows.ilog2() as usize);
        let model = message(&evidence.mixed_model, self.model)?;
        let masks = message(&evidence.mixed_masks, self.masks)?;
        let [stele, blind, pad] = packed_functionals(masks, &c.source_point_msb)?;
        if eval_mle(model, lo) + pad != c.masked_weight + gamma * evidence.delta_weight
            || stele + blind - c.kernel * pad != c.mask_correction + gamma * evidence.delta_masks
        {
            return Err(mismatch());
        }
        let queries = self.queries(
            &mut transcript,
            &evidence.mixed_model,
            &evidence.mixed_masks,
        )?;
        let distinct = self.authenticate(c, evidence, &queries, gamma, hi)?;
        Ok(CutOpeningCounts {
            raw_draws: self.q,
            distinct_columns_per_root: distinct,
            epoch_record_input_bytes: evidence_bytes,
        })
    }

    fn queries(
        &self,
        tr: &mut Transcript512,
        model: &[F],
        masks: &[F],
    ) -> Result<Vec<usize>, OboroError> {
        let mut hash = Sha512::new();
        hash.update(b"oboro:f13:coupled-model-and-mask-rows:v1");
        for (role, row) in [(self.statement.source_id, model), (MASK_SOURCE, masks)] {
            hash.update(&role.to_le_bytes());
            hash.update(&(row.len() as u64).to_le_bytes());
            for chunk in row.chunks(64) {
                hash.update(&encode(chunk));
            }
        }
        tr.absorb_pcs_level_root(0, b"f13-coupled-rows", &hash.finalize())?;
        Ok(tr.squeeze_query_indices(
            0,
            b"joint-source-and-mask-columns",
            1 << self.model.log_domain(),
            self.q,
        )?)
    }

    fn authenticate(
        &self,
        c: &CutWeightOpeningClaims<F>,
        proof: &CoupledCutEvidence<F>,
        queries: &[usize],
        gamma: F,
        hi: &[F],
    ) -> Result<usize, OboroError> {
        let depth = self.model.log_domain() as u8;
        let traversal = Q44VerificationPlan::new(depth, self.cap, queries)?;
        let mut scratch = Q44VerificationScratch::default();
        for (bundle, root, role, rows) in [
            (
                &proof.model_opening,
                &c.source_root,
                c.source_id,
                self.active_model,
            ),
            (
                &proof.mask_opening,
                &c.mask_root,
                MASK_SOURCE,
                (2 * F::DEGREE) as u32,
            ),
        ] {
            let geometry = Q44SegmentGeometry {
                source_id: role,
                active_rows: rows,
                tree_depth: depth,
                cap_depth: self.cap,
            };
            traversal.verify_segment(bundle, geometry, root, &self.limits, &mut scratch)?;
        }
        let indices = traversal.indices();
        let generator =
            CirclePoint::subgroup_generator(u32::from(depth) + 1).map_err(PcsError::from)?;
        let high = basis(hi);
        for ((&q, model), mask) in indices
            .iter()
            .zip(&proof.model_opening.opened_columns)
            .zip(&proof.mask_opening.opened_columns)
        {
            let at = generator.mul_scalar(2 * q as u64 + 1);
            let weight = model
                .iter()
                .zip(&high)
                .fold(F::ZERO, |s, (&value, &a)| s + a.scale_m31(value));
            let original_mask =
                from_limbs::<F>(&model[self.mask_offset..self.mask_offset + F::DEGREE])?;
            let actual_weight =
                eval_circle_coeff_row_ext(&proof.mixed_model, self.model.width().ilog2(), at);
            let actual_mask =
                eval_circle_coeff_row_ext(&proof.mixed_masks, self.masks.width().ilog2(), at);
            if actual_weight != weight + gamma * original_mask
                || actual_mask
                    != from_limbs::<F>(&mask[..F::DEGREE])?
                        + gamma * from_limbs::<F>(&mask[F::DEGREE..])?
            {
                return Err(mismatch());
            }
        }
        Ok(indices.len())
    }
}

fn mix<F: ExtensionField>(tr: &mut Transcript512, a: F, d: F) -> Result<F, OboroError> {
    tr.begin_typed_claim_batch::<F>(2)?;
    tr.absorb_virtual_claim(b"f13-ood-original-plus-pad", a)?;
    tr.absorb_virtual_claim(b"f13-ood-mask-functional", d)?;
    let first = tr.squeeze_batch_rlc_challenge(b"f13-common-row-mix")?;
    if first == F::ZERO {
        Ok(tr.squeeze_nonzero_ext(ChallengePhase::Mask, b"f13-common-row-mix-retry")?)
    } else {
        Ok(first)
    }
}

fn message<F: ExtensionField>(row: &[F], layout: MaskPrefixLayout) -> Result<&[F], OboroError> {
    let end = layout.mask_len() + layout.message_len();
    if row.len() != layout.width() || row[end..].iter().any(|&v| v != F::ZERO) {
        return Err(mismatch());
    }
    Ok(&row[layout.mask_len()..end])
}

fn packed_functionals<F: ExtensionField>(tape: &[F], r: &[F]) -> Result<[F; 3], OboroError> {
    if tape.len() != 3 * r.len() + 2 || r.is_empty() {
        return Err(mismatch());
    }
    let mut total = F::ZERO;
    let mut scale = F::ONE;
    let mut at = F::ZERO;
    let mut product = F::ONE;
    for (i, (row, &x)) in tape.chunks_exact(3).zip(r).enumerate() {
        if i + 1 < r.len() && row[0] != F::ZERO {
            return Err(mismatch());
        }
        total += scale * (row[0] + row[0] + row[1] + row[2]);
        scale += scale;
        at = at * x + row[0] + x * (row[1] + x * row[2]);
        product *= x;
    }
    if total != F::ZERO {
        return Err(mismatch());
    }
    Ok([at, tape[3 * r.len()] * product, tape[3 * r.len() + 1]])
}

fn from_limbs<F: ExtensionField>(words: &[M31]) -> Result<F, OboroError> {
    if words.len() != F::DEGREE {
        return Err(mismatch());
    }
    let mut bytes = [0u8; 64];
    for (&value, slot) in words.iter().zip(bytes.chunks_exact_mut(4)) {
        slot.copy_from_slice(&value.value().to_le_bytes());
    }
    F::read_le_bytes(&bytes[..F::WIRE_BYTES]).ok_or_else(mismatch)
}

fn basis<F: ExtensionField>(point: &[F]) -> Vec<F> {
    let mut weights = vec![F::ONE; 1 << point.len()];
    let mut used = 1;
    for &r in point {
        for i in (0..used).rev() {
            let v = weights[i];
            weights[2 * i] = v * (F::ONE - r);
            weights[2 * i + 1] = v * r;
        }
        used *= 2;
    }
    weights
}

fn eval_mle<F: ExtensionField>(row: &[F], point: &[F]) -> F {
    if let Some((&x, rest)) = point.split_first() {
        let (lo, hi) = row.split_at(row.len() / 2);
        let a = eval_mle(lo, rest);
        a + x * (eval_mle(hi, rest) - a)
    } else {
        row[0]
    }
}

#[cfg(test)]
mod privacy_tests;
