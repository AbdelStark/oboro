//! Terminal digit, model, and Stele/OOD folds against both original roots.
use super::{
    authenticate_columns, decode_row, read_mask_limbs, PrivateModelFoldCountsV2,
    PrivateModelFoldVerifierV2,
};
use crate::circle::eval_circle_coeff_row_ext;
use crate::interlevel::row_equality;
use crate::wire::{
    eval_stele_psc, verify_stele_subspace, ObmCertificate, ObmDecodeMode, PrivateDigitChallengesV2,
    PrivateDigitProjectionV2, PrivateDigitReductionV2, PrivateLookupPlanV2, VerifyError,
};
use crate::{CirclePoint, Q44SegmentGeometry};
use oboro_core::{wire::PrivateInferenceInputV2, ExtensionField, Sha512, WireCursor, WireLimits};

/// Verifies a single dyadic projection at sampled columns of the original
/// registered model and the Section 1 witness tree. No proof producer or
/// confidential inference admission is associated with this auxiliary layout.
pub struct PrivateWitnessFoldVerifierV2<'a> {
    model: PrivateModelFoldVerifierV2<'a>,
    witness_id: u32,
    times: usize,
    groups: usize,
    input_width: usize,
}

impl<'a> PrivateWitnessFoldVerifierV2<'a> {
    /// The domain binds this explicit all-rows packing, the distinct witness
    /// source ID and the verifier's externally authenticated compiled base IR.
    pub fn registered_ir(base_ir: &[u8; 64], witness_id: u32) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"OBRO-V2-SINGLE-DIGIT-ALL-ROWS-MASK-PREFIX-IR-1");
        h.update(base_ir);
        h.update(&witness_id.to_le_bytes());
        h.finalize()
    }
    pub fn from_verifier_manifest(
        expected: &'a PrivateInferenceInputV2,
        manifest: &[u8],
        compiled_base_ir: [u8; 64],
        gate: PrivateDigitProjectionV2,
        witness_id: u32,
        cap_depth: u8,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let cert = ObmCertificate::from_obm_bytes_with_limits(
            manifest,
            ObmDecodeMode::VerifierOnly,
            limits,
        )?;
        if cert.sources.iter().any(|s| s.source_id == witness_id) {
            return Err(VerifyError::InvalidPolicy {
                reason: "witness fold source collides with registered model source",
            });
        }
        let model = PrivateModelFoldVerifierV2::from_certificate(
            expected,
            &cert,
            Self::registered_ir(&compiled_base_ir, witness_id),
            gate,
            cap_depth,
            limits,
        )?;
        // A packed Stele/OOD row follows the same minimum code-domain rate
        // and nonempty-round contract as the committed Stele mask constructor.
        crate::SteleUMask::<oboro_core::Ext12M31>::validate_packing(model.layout.log_domain())?;
        if gate.input_width == 1 {
            return Err(VerifyError::InvalidPolicy {
                reason: "packed Stele fold requires an input round",
            });
        }
        let times = expected.checked_requests(limits)?[0].padded_t_act as usize;
        let groups = usize::from(gate.groups);
        let input_width = gate.input_width as usize;
        let stele_len = 3 * input_width.ilog2() as usize + 2 + groups;
        if model.layout.mask_len() + stele_len > model.layout.width() {
            return Err(VerifyError::InvalidPolicy {
                reason: "registered width cannot contain packed Stele/PSC row",
            });
        }
        Ok(Self {
            model,
            witness_id,
            times,
            groups,
            input_width,
        })
    }

    pub fn verify_supplied_fold<F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        proof: &[u8],
    ) -> Result<PrivateModelFoldCountsV2, VerifyError> {
        let m = &self.model;
        let active = self.groups * self.times + (self.groups + 2) * F::DEGREE;
        if active > m.limits.max_active_rows as usize {
            return Err(VerifyError::InvalidPolicy {
                reason: "all-rows digit witness exceeds active-row limit",
            });
        }
        let geometry = Q44SegmentGeometry {
            source_id: self.witness_id,
            active_rows: active as u32,
            ..m.geometry
        };
        let mut state = m.digit.replay::<F>(lookups, proof)?;
        let witness_root = state.witness_root;
        let mut c = state.read_fold_section()?;
        if c.read_u32()? != 1 || c.read_u8()? != 0 || c.read_u8()? != geometry.tree_depth {
            return Err(VerifyError::MalformedPayload {
                reason: "expected one all-rows digit fold level",
            });
        }
        let claimed = c.read_digest512()?;
        if c.read_u32()? as usize != self.groups + 2 {
            return Err(VerifyError::MalformedPayload {
                reason: "expected all digit, model and Stele/OOD coefficient rows",
            });
        }
        let mut h = Sha512::new();
        h.update(b"OBRO-V2-DIRECT-ALL-ROWS-FOLD-1");
        h.update(&((self.groups + 2) as u32).to_le_bytes());
        let mut rows = Vec::with_capacity(self.groups + 2);
        let length = m.layout.width();
        let log_cols = length.ilog2() as u8;
        let rk_len = state.challenges().input.len();
        for tag in 0..self.groups + 2 {
            if c.read_u32()? as usize != tag
                || c.read_u8()? != log_cols
                || c.read_u32()? as usize != length
            {
                return Err(VerifyError::MalformedPayload {
                    reason: "unexpected coupled digit row order or physical width",
                });
            }
            let message = match tag {
                x if x < self.groups => self.input_width,
                x if x == self.groups => m.layout.message_len(),
                _ => 3 * rk_len + 2 + self.groups,
            };
            let body = c.read_exact(length * F::WIRE_BYTES)?;
            h.update(&(tag as u32).to_le_bytes());
            h.update(&[log_cols]);
            h.update(&(length as u32).to_le_bytes());
            h.update(body);
            rows.push(decode_row::<F>(body, m.layout.mask_len() + message)?);
        }
        c.ensure_empty(Some(4))?;
        if h.finalize() != claimed {
            return Err(VerifyError::MalformedPayload {
                reason: "declared level root differs from ordered coupled rows",
            });
        }
        self.check_terminal(&state, &rows)?;
        let (mut tr, coins, mut rest) = state.into_pcs_parts();
        tr.absorb_bytes(
            b"v2/all-rows-fold-plan",
            &[geometry.tree_depth, geometry.cap_depth],
        )?;
        tr.absorb_pcs_level_root(0, b"v2/all-rows-fold-u1", &claimed)?;
        let q = tr.squeeze_query_indices(
            0,
            b"v2/all-rows-fold-columns",
            1usize << geometry.tree_depth,
            m.draws,
        )?;
        let (_, mut openings) = rest.read_section(5)?;
        rest.ensure_empty(None)?;
        if openings.read_u32()? != 2 {
            return Err(VerifyError::MalformedPayload {
                reason: "expected original model and witness opening segments",
            });
        }
        let distinct = m.check_model_columns(&mut openings, &q, &rows[self.groups], &coins)?;
        self.check_witness_columns(&mut openings, &q, &rows, &coins, geometry, &witness_root)?;
        openings.ensure_empty(Some(5))?;
        Ok(PrivateModelFoldCountsV2 {
            raw_draws: q.len(),
            distinct_leaves: distinct,
        })
    }

    fn check_terminal<F: ExtensionField>(
        &self,
        state: &PrivateDigitReductionV2<'_, F>,
        rows: &[Vec<F>],
    ) -> Result<(), VerifyError> {
        let c = state.challenges();
        let prefix = self.model.layout.mask_len();
        let eq_k = row_equality(&c.input);
        let mle = |row: &[F], eq: &[F]| {
            row[prefix..]
                .iter()
                .zip(eq)
                .fold(F::ZERO, |s, (&x, &w)| s + x * w)
        };
        let digits: Vec<_> = rows[..self.groups].iter().map(|r| mle(r, &eq_k)).collect();
        let low = c.output.len() - self.model.rows_data.ilog2() as usize;
        let weight = mle(
            &rows[self.groups],
            &row_equality(&[&c.input[..], &c.output[..low]].concat()),
        );
        let packed = &rows[self.groups + 1][prefix..];
        verify_stele_subspace(packed, c.input.len())?;
        let stele_ood = eval_stele_psc(packed, &c.input, c.psc_y, c.digit_beta, self.groups);
        state.check_supplied_masked_endpoint(&digits, weight, stele_ood)
    }

    fn check_witness_columns<F: ExtensionField>(
        &self,
        c: &mut WireCursor<'_>,
        q: &[usize],
        rows: &[Vec<F>],
        coins: &PrivateDigitChallengesV2<F>,
        geom: Q44SegmentGeometry,
        root: &[u8; 64],
    ) -> Result<(), VerifyError> {
        let (bundle, plan) = authenticate_columns(c, geom, q, root, &self.model.limits)?;
        let eq = row_equality(&coins.time);
        let log_cols = self.model.layout.width().ilog2();
        let generator = CirclePoint::subgroup_generator(u32::from(geom.tree_depth) + 1)?;
        let mask_base = self.groups * self.times;
        for (&q, col) in plan.indices().iter().zip(&bundle.opened_columns) {
            let point = generator.mul_scalar(2 * q as u64 + 1);
            let limb_row = |i: usize| {
                read_mask_limbs::<F>(
                    &col[mask_base + i * F::DEGREE..mask_base + (i + 1) * F::DEGREE],
                )
            };
            for (g, row) in rows[..self.groups].iter().enumerate() {
                let digits = &col[g * self.times..(g + 1) * self.times];
                let projected = eq
                    .iter()
                    .zip(digits)
                    .fold(F::ZERO, |s, (&w, &x)| s + w.scale_m31(x));
                if projected + coins.psc_y * limb_row(g)?
                    != eval_circle_coeff_row_ext(row, log_cols, point)
                {
                    return Err(VerifyError::WitnessCodewordConsistencyFailed { query_index: q });
                }
            }
            if limb_row(self.groups)? + coins.ood_gamma * limb_row(self.groups + 1)?
                != eval_circle_coeff_row_ext(&rows[self.groups + 1], log_cols, point)
            {
                return Err(VerifyError::WitnessCodewordConsistencyFailed { query_index: q });
            }
        }
        Ok(())
    }
}
