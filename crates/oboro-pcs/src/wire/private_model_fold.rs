//! Verifier-only sampled check for one registered, mask-prefix model projection.
//! This auxiliary layout has its own registered IR, level barrier and single segment.
mod registration;
mod self_proximity;
pub use registration::{
    ApprovedMatrixCenterV1, PrivateApprovedProjection, PrivateMatrixCenterCheckV1,
    PrivateMatrixCenterDrawV1, PrivateMatrixCenterReceiptV1,
};
pub use self_proximity::{PrivateMatrixSelfReceiptV1, PrivateMatrixSelfRegistrationV1};
mod witness;
use super::{
    ObmCertificate, ObmDecodeMode, PrivateDigitProjectionV2, PrivateLookupPlanV2,
    PrivateSingleDigitVerifierV2, VerifyError, MAX_OPENINGS,
};
use crate::{
    circle::eval_circle_coeff_row_ext,
    mask_prefix::MaskPrefixLayout,
    merkle_q44::{Q44VerificationPlan, Q44VerificationScratch},
    CirclePoint, Q44OpeningBundle, Q44SegmentGeometry,
};
use oboro_core::{
    wire::PrivateInferenceInputV2, ExtensionField, Redacted, Sha512, WireCursor, WireError,
    WireLimits, M31,
};
pub use witness::{
    PrivateSingletonModelPlanV2, PrivateTokenFoldDrawV2, PrivateTokenFoldEndpointsV2,
    PrivateTokenFoldVerifierV2, PrivateTokenPscProjectionV2, PrivateWitnessFoldVerifierV2,
};

/// Counts describe sampled equalities only. Repeated raw draws use one Merkle leaf.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PrivateModelFoldCountsV2 {
    pub raw_draws: usize,
    pub distinct_leaves: usize,
}

/// Checks previously supplied evidence. No private model material, sampled
/// columns, issuer state, query list or masked coefficient evaluation is returned.
pub struct PrivateModelFoldVerifierV2<'a> {
    digit: PrivateSingleDigitVerifierV2<'a>,
    layout: MaskPrefixLayout,
    geometry: Q44SegmentGeometry,
    rows_data: usize,
    epoch: usize,
    epochs: u32,
    root: [u8; 64],
    draws: usize,
    limits: WireLimits,
}

impl<'a> PrivateModelFoldVerifierV2<'a> {
    /// Registration domain for this auxiliary mask-first, single-source direct fold.
    /// The caller's authenticated base IR fixes the gate assignment and physical
    /// order: fresh random coefficients first, message next, then zero padding.
    pub fn registered_ir(base_ir: &[u8; 64]) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"OBRO-V2-SINGLE-DIGIT-MODEL-FOLD-MASK-PREFIX-IR-1");
        h.update(base_ir);
        h.finalize()
    }

    pub fn from_verifier_manifest(
        expected: &'a PrivateInferenceInputV2,
        manifest: &[u8],
        compiled_base_ir: [u8; 64],
        gate: PrivateDigitProjectionV2,
        cap_depth: u8,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let cert = ObmCertificate::from_obm_bytes_with_limits(
            manifest,
            ObmDecodeMode::VerifierOnly,
            limits,
        )?;
        Self::from_certificate(
            expected,
            &cert,
            Self::registered_ir(&compiled_base_ir),
            gate,
            cap_depth,
            limits,
        )
    }

    fn from_certificate(
        expected: &'a PrivateInferenceInputV2,
        cert: &ObmCertificate,
        registered_ir: [u8; 64],
        gate: PrivateDigitProjectionV2,
        cap_depth: u8,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let digit = PrivateSingleDigitVerifierV2::from_certificate(
            expected,
            cert,
            registered_ir,
            gate,
            limits,
        )?;
        let source = cert
            .sources
            .iter()
            .find(|x| x.source_id == gate.source_id)
            .ok_or(VerifyError::InvalidPolicy {
                reason: "missing registered fold source",
            })?;
        let b = &cert.blueprint;
        let log_domain = u32::from(b.uniform_log_cols_m0) + u32::from(b.blowup_bits);
        let draws = b.q_open as usize;
        let layout = MaskPrefixLayout::new(
            source.cols_msg as usize,
            b.uniform_log_cols_m0.into(),
            log_domain,
            b.q_cert as usize,
            b.epochs_p as usize,
            draws,
        )
        .map_err(|_| VerifyError::InvalidPolicy {
            reason: "registered fold requires cumulative mask-prefix capacity",
        })?;
        if layout.mask_len() != b.r_rand as usize
            || !(1..=MAX_OPENINGS).contains(&draws)
            || b.uniform_log_cols_m0 > 22
            || cap_depth as u32 > log_domain
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "unsupported direct fold depth, draws or registered mask length",
            });
        }
        let geometry = Q44SegmentGeometry {
            source_id: source.source_id,
            active_rows: source.rows_data + source.rows_mask,
            tree_depth: log_domain as u8,
            cap_depth,
        };
        Ok(Self {
            digit,
            layout,
            geometry,
            rows_data: source.rows_data as usize,
            epoch: expected.statement.e_epoch as usize,
            epochs: b.epochs_p,
            root: source.root,
            draws,
            limits: *limits,
        })
    }

    /// Parse the same proof through Section 5, bind the canonical coupled row
    /// before the level-zero draws and authenticate every sampled original
    /// model column. This checks only the model-side fold at the sampled points.
    /// Neither a verifier nor this artifact attests to the producer's mask reuse,
    /// entropy, lifetime opening budget, registration proximity or inference.
    pub fn verify_supplied_fold<F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        proof: &[u8],
    ) -> Result<PrivateModelFoldCountsV2, VerifyError> {
        let (mut transcript, coins, mut rest) =
            self.digit.replay::<F>(lookups, proof)?.into_pcs_parts();
        let (_, mut level) = rest.read_section(4)?;
        let depth = self.geometry.tree_depth;
        if level.read_u32()? != 1 || level.read_u8()? != 0 || level.read_u8()? != depth {
            return Err(VerifyError::MalformedPayload {
                reason: "expected one registered direct model fold level",
            });
        }
        let declared = level.read_digest512()?;
        let log_cols = self.layout.width().ilog2() as u8;
        if level.read_u32()? != 1
            || level.read_u32()? != self.geometry.source_id
            || level.read_u8()? != log_cols
            || level.read_u32()? as usize != self.layout.width()
        {
            return Err(VerifyError::MalformedPayload {
                reason: "expected one coupled row at registered model width",
            });
        }
        let bytes = level.read_exact(self.layout.width() * F::WIRE_BYTES)?;
        level.ensure_empty(Some(4))?;
        let mut hash = Sha512::new();
        hash.update(b"OBRO-V2-DIRECT-MODEL-FOLD-ROW-1");
        hash.update(&self.geometry.source_id.to_le_bytes());
        hash.update(&[log_cols]);
        hash.update(&(self.layout.width() as u32).to_le_bytes());
        hash.update(bytes);
        if hash.finalize() != declared {
            return Err(VerifyError::MalformedPayload {
                reason: "coupled model row differs from declared level-zero root",
            });
        }
        let row = decode_row::<F>(bytes, self.layout.mask_len() + self.layout.message_len())?;
        // Depth and draw count also come from the registered OBRM. The Q44
        // subtree cap is compiler metadata and must be fixed before sampling.
        transcript.absorb_bytes(b"v2/model-fold-plan", &[depth, self.geometry.cap_depth])?;
        transcript.absorb_pcs_level_root(0, b"v2/model-fold-u1", &declared)?;
        let queries = transcript.squeeze_query_indices(
            0,
            b"v2/model-fold-columns",
            1usize << depth,
            self.draws,
        )?;
        let (_, mut openings) = rest.read_section(5)?;
        rest.ensure_empty(None)?;
        if openings.read_u32()? != 1 {
            return Err(VerifyError::MalformedPayload {
                reason: "expected exactly one registered model segment",
            });
        }
        let distinct = self.check_model_columns(&mut openings, &queries, &row, &coins)?;
        openings.ensure_empty(Some(5))?;
        Ok(PrivateModelFoldCountsV2 {
            raw_draws: queries.len(),
            distinct_leaves: distinct,
        })
    }

    fn matrix_row_weights<F: ExtensionField>(&self, output: &[F]) -> Vec<F> {
        let high_bits = self.rows_data.ilog2() as usize;
        crate::interlevel::row_equality(&output[output.len() - high_bits..])
    }

    fn check_model_columns<F: ExtensionField>(
        &self,
        c: &mut WireCursor<'_>,
        queries: &[usize],
        row: &[F],
        coins: &super::PrivateDigitChallengesV2<F>,
    ) -> Result<usize, VerifyError> {
        let (bundle, traversal) =
            authenticate_columns(c, self.geometry, queries, &self.root, &self.limits)?;
        // Rows carry j_high, physical columns carry (j_low,k). The epoch-zero
        // block of D limbs is reserved for registration; online epoch e uses e+1.
        let eq = self.matrix_row_weights(&coins.output);
        let mask_offset = self.rows_data + (self.epoch + 1) * F::DEGREE;
        let generator = CirclePoint::subgroup_generator(u32::from(self.geometry.tree_depth) + 1)?;
        let log_cols = self.layout.width().ilog2();
        for (&q, column) in traversal
            .indices()
            .iter()
            .zip(&bundle.expose_secret().opened_columns)
        {
            let model = eq
                .iter()
                .zip(column)
                .fold(F::ZERO, |s, (&w, &x)| s + w.scale_m31(x));
            let mask = read_mask_limbs(&column[mask_offset..mask_offset + F::DEGREE])?;
            let point = generator.mul_scalar(2 * q as u64 + 1);
            if model + coins.psc_y * mask != eval_circle_coeff_row_ext(row, log_cols, point) {
                return Err(VerifyError::ModelCodewordConsistencyFailed { query_index: q });
            }
        }
        Ok(traversal.indices().len())
    }
}

fn read_mask_limbs<F: ExtensionField>(limbs: &[M31]) -> Result<F, VerifyError> {
    let mut bytes = [0u8; 64];
    for (&limb, word) in limbs.iter().zip(bytes.chunks_exact_mut(4)) {
        word.copy_from_slice(&limb.value().to_le_bytes());
    }
    F::read_le_bytes(&bytes[..F::WIRE_BYTES]).ok_or(VerifyError::MalformedPayload {
        reason: "invalid epoch mask representation",
    })
}

fn decode_row<F: ExtensionField>(bytes: &[u8], used: usize) -> Result<Vec<F>, VerifyError> {
    let mut row = Redacted::new(Vec::with_capacity(bytes.len() / F::WIRE_BYTES));
    for (i, encoded) in bytes.chunks_exact(F::WIRE_BYTES).enumerate() {
        let v = F::read_le_bytes(encoded).ok_or(VerifyError::MalformedPayload {
            reason: "non-canonical field word in direct model fold",
        })?;
        if i >= used && v != F::ZERO {
            return Err(VerifyError::MalformedPayload {
                reason: "nonzero padding in direct model fold",
            });
        }
        row.expose_secret_mut().push(v);
    }
    Ok(std::mem::take(row.expose_secret_mut()))
}

fn authenticate_columns(
    c: &mut WireCursor<'_>,
    geometry: Q44SegmentGeometry,
    queries: &[usize],
    root: &[u8; 64],
    limits: &WireLimits,
) -> Result<(Redacted<Q44OpeningBundle>, Q44VerificationPlan), VerifyError> {
    let (bundle, traversal) = Q44OpeningBundle::decode_planned(c, geometry, queries, limits)
        .map_err(|e| match e {
            VerifyError::Wire(WireError::NonCanonicalM31 { .. }) => VerifyError::MalformedPayload {
                reason: "non-canonical field word in direct model fold",
            },
            other => other,
        })?;
    let bundle = Redacted::new(bundle);
    traversal.verify_segment(
        bundle.expose_secret(),
        geometry,
        root,
        limits,
        &mut Q44VerificationScratch::default(),
    )?;
    Ok((bundle, traversal))
}
