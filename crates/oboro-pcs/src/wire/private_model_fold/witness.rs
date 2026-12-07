//! Terminal digit, model, and Stele/OOD folds against both original roots.
mod token;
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
use crate::{merkle_q44::Q44VerificationPlan, CirclePoint, Q44OpeningBundle, Q44SegmentGeometry};
use oboro_core::{
    wire::PrivateInferenceInputV2, ExtensionField, Redacted, Sha512, WireCursor, WireLimits,
};
use token::TokenFoldPlan;
pub use token::{
    PrivateSingletonModelPlanV2, PrivateTokenFoldDrawV2, PrivateTokenFoldEndpointsV2,
    PrivateTokenFoldVerifierV2, PrivateTokenPscProjectionV2,
};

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
        Self::from_certificate(
            expected,
            &cert,
            Self::registered_ir(&compiled_base_ir, witness_id),
            gate,
            witness_id,
            cap_depth,
            limits,
        )
    }

    fn from_certificate(
        expected: &'a PrivateInferenceInputV2,
        cert: &ObmCertificate,
        registered_ir: [u8; 64],
        gate: PrivateDigitProjectionV2,
        witness_id: u32,
        cap_depth: u8,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        if cert.sources.iter().any(|s| s.source_id == witness_id) {
            return Err(VerifyError::InvalidPolicy {
                reason: "witness fold source collides with registered model source",
            });
        }
        let model = PrivateModelFoldVerifierV2::from_certificate(
            expected,
            cert,
            registered_ir,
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
        Ok(self.replay::<F>(lookups, proof, None)?.counts)
    }

    fn replay<F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        proof: &[u8],
        token: Option<&TokenFoldPlan>,
    ) -> Result<FoldResult<F>, VerifyError> {
        let m = &self.model;
        let PreparedFold {
            geometry,
            witness_root,
            rows,
            coins,
            draws: q,
            mut rest,
            ..
        } = self.prepare::<F>(lookups, proof, token)?;
        let rows = rows.expose_secret();
        let (_, mut openings) = rest.read_section(5)?;
        rest.ensure_empty(None)?;
        if openings.read_u32()? != if token.is_some() { 3 } else { 2 } {
            return Err(VerifyError::MalformedPayload {
                reason: "expected original model and witness opening segments",
            });
        }
        let distinct = m.check_model_columns(&mut openings, &q, &rows[self.groups], &coins)?;
        let (witness, plan) =
            authenticate_columns(&mut openings, geometry, &q, &witness_root, &m.limits)?;
        self.check_witness_columns(witness.expose_secret(), &plan, rows, &coins, geometry)?;
        let counts = PrivateModelFoldCountsV2 {
            raw_draws: q.len(),
            distinct_leaves: distinct,
        };
        let endpoints = match token {
            Some(t) => {
                let start = self.groups + 2;
                let mask_base = self.groups * self.times + start * F::DEGREE;
                let input = token::TokenOpening {
                    witness: witness.expose_secret(),
                    mask_base,
                    rows: &rows[start..],
                    psc_y: coins.psc_y,
                };
                t.check_columns(&mut openings, &q, &m.limits, input)?;
                Some(t.endpoints(proof, counts, coins.time, &rows[start..])?)
            }
            None => None,
        };
        openings.ensure_empty(Some(5))?;
        Ok(FoldResult { counts, endpoints })
    }

    fn prepare<'p, F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        proof: &'p [u8],
        token: Option<&TokenFoldPlan>,
    ) -> Result<PreparedFold<'p, F>, VerifyError> {
        let m = &self.model;
        let token_rows = if token.is_some() { 4 } else { 0 };
        let row_count = self.groups + 2 + token_rows;
        let geometry = self.witness_geometry::<F>(row_count)?;
        let mut state = m.digit.replay::<F>(lookups, proof)?;
        let witness_root = state.witness_root;
        if let Some(t) = token {
            t.check_roots(witness_root, m.root)?;
        }
        let domains = if token.is_some() {
            TOKEN_DOMAINS
        } else {
            WITNESS_DOMAINS
        };
        let mut c = state.read_fold_section()?;
        if c.read_u32()? != 1 || c.read_u8()? != 0 || c.read_u8()? != geometry.tree_depth {
            return Err(VerifyError::MalformedPayload {
                reason: "expected one all-rows digit fold level",
            });
        }
        let claimed = c.read_digest512()?;
        if c.read_u32()? as usize != row_count {
            return Err(VerifyError::MalformedPayload {
                reason: "expected all digit, model and Stele/OOD coefficient rows",
            });
        }
        let mut h = Sha512::new();
        h.update(domains.rows);
        h.update(&(row_count as u32).to_le_bytes());
        let mut rows = Redacted::new(Vec::with_capacity(row_count));
        let rk_len = state.challenges().input.len();
        for tag in 0..row_count {
            let (layout, message) = self.row_layout(tag, rk_len, token);
            let length = layout.width();
            let log_cols = length.ilog2() as u8;
            if c.read_u32()? as usize != tag
                || c.read_u8()? != log_cols
                || c.read_u32()? as usize != length
            {
                return Err(VerifyError::MalformedPayload {
                    reason: "unexpected coupled digit row order or physical width",
                });
            }
            let body = c.read_exact(length * F::WIRE_BYTES)?;
            h.update(&(tag as u32).to_le_bytes());
            h.update(&[log_cols]);
            h.update(&(length as u32).to_le_bytes());
            h.update(body);
            rows.expose_secret_mut()
                .push(decode_row::<F>(body, layout.mask_len() + message)?);
        }
        c.ensure_empty(Some(4))?;
        if h.finalize() != claimed {
            return Err(VerifyError::MalformedPayload {
                reason: "declared level root differs from ordered coupled rows",
            });
        }
        self.check_terminal(&state, rows.expose_secret())?;
        let (mut tr, coins, rest) = state.into_pcs_parts();
        let q = domains.draws(&mut tr, geometry, &claimed, m.draws)?;
        Ok(PreparedFold {
            geometry,
            witness_root,
            rows,
            coins,
            draws: q,
            row_root: claimed,
            rest,
        })
    }

    fn witness_geometry<F: ExtensionField>(
        &self,
        row_count: usize,
    ) -> Result<Q44SegmentGeometry, VerifyError> {
        let active = self.groups * self.times + row_count * F::DEGREE;
        if active > self.model.limits.max_active_rows as usize {
            return Err(VerifyError::InvalidPolicy {
                reason: "all-rows digit witness exceeds active-row limit",
            });
        }
        Ok(Q44SegmentGeometry {
            source_id: self.witness_id,
            active_rows: active as u32,
            ..self.model.geometry
        })
    }

    fn row_layout(
        &self,
        tag: usize,
        rk_len: usize,
        token: Option<&TokenFoldPlan>,
    ) -> (crate::mask_prefix::MaskPrefixLayout, usize) {
        if let Some(t) = token.filter(|_| tag >= self.groups + 2) {
            (t.source.layout, self.times)
        } else {
            let message = match tag {
                x if x < self.groups => self.input_width,
                x if x == self.groups => self.model.layout.message_len(),
                _ => 3 * rk_len + 2 + self.groups,
            };
            (self.model.layout, message)
        }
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
        bundle: &Q44OpeningBundle,
        plan: &Q44VerificationPlan,
        rows: &[Vec<F>],
        coins: &PrivateDigitChallengesV2<F>,
        geom: Q44SegmentGeometry,
    ) -> Result<(), VerifyError> {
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

struct PreparedFold<'a, F: ExtensionField> {
    geometry: Q44SegmentGeometry,
    witness_root: [u8; 64],
    rows: Redacted<Vec<Vec<F>>>,
    coins: PrivateDigitChallengesV2<F>,
    draws: Vec<usize>,
    row_root: [u8; 64],
    rest: WireCursor<'a>,
}

struct FoldResult<F: ExtensionField> {
    counts: PrivateModelFoldCountsV2,
    endpoints: Option<PrivateTokenFoldEndpointsV2<F>>,
}

#[derive(Clone, Copy)]
struct FoldDomains {
    rows: &'static [u8],
    plan: &'static [u8],
    barrier: &'static [u8],
    queries: &'static [u8],
}
impl FoldDomains {
    fn draws(
        &self,
        tr: &mut oboro_core::Transcript512,
        geometry: Q44SegmentGeometry,
        root: &[u8; 64],
        count: usize,
    ) -> Result<Vec<usize>, VerifyError> {
        tr.absorb_bytes(self.plan, &[geometry.tree_depth, geometry.cap_depth])?;
        tr.absorb_pcs_level_root(0, self.barrier, root)?;
        Ok(tr.squeeze_query_indices(0, self.queries, 1usize << geometry.tree_depth, count)?)
    }
}
const WITNESS_DOMAINS: FoldDomains = FoldDomains {
    rows: b"OBRO-V2-DIRECT-ALL-ROWS-FOLD-1",
    plan: b"v2/all-rows-fold-plan",
    barrier: b"v2/all-rows-fold-u1",
    queries: b"v2/all-rows-fold-columns",
};
const TOKEN_DOMAINS: FoldDomains = FoldDomains {
    rows: b"OBRO-V2-DIRECT-TOKEN-PSC-FOLD-1",
    plan: b"v2/token-psc-1/plan",
    barrier: b"v2/token-psc-1/u1",
    queries: b"v2/token-psc-1/columns",
};
