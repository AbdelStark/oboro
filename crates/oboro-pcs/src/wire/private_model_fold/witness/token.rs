//! Version-one detached token PSC layout in the V2 private proof container.
use super::{
    authenticate_columns, read_mask_limbs, PrivateModelFoldCountsV2, PrivateWitnessFoldVerifierV2,
};
use crate::wire::{
    ObmCertificate, ObmDecodeMode, PrivateDigitProjectionV2, PrivateLookupPlanV2,
    PrivateTokenQ44SourceV2, VerifyError, MAX_OPENINGS,
};
use crate::{
    circle::eval_circle_coeff_row_ext, interlevel::row_equality, CirclePoint, Q44OpeningBundle,
    Q44SegmentGeometry,
};
use oboro_core::{
    sha512, wire::PrivateInferenceInputV2, ExtensionField, Redacted, Sha512, WireCursor, WireLimits,
};

/// Four (active, completion, checked, token ID) *masked* MLEs at the time
/// point of one exact checked artifact. The handoff can be consumed once.
/// It provides no raw row, clear MLE, private issuance or inference verdict.
#[must_use]
pub struct PrivateTokenFoldEndpointsV2<F: ExtensionField> {
    counts: PrivateModelFoldCountsV2,
    proof_sha512: [u8; 64],
    original: [u8; 64],
    time: Vec<F>,
    masked: Redacted<[F; 4]>,
}
impl<F: ExtensionField> PrivateTokenFoldEndpointsV2<F> {
    /// Digest for the successor that binds this exact auxiliary artifact.
    pub fn artifact_sha512(&self) -> &[u8; 64] {
        &self.proof_sha512
    }

    pub fn counts(&self) -> PrivateModelFoldCountsV2 {
        self.counts
    }
    pub fn time_point(&self) -> &[F] {
        &self.time
    }

    /// The successor must bind this proof digest, point, and its own ordered,
    /// identically masked claims before drawing its relation challenges. This
    /// method checks equality only; it cannot establish that successor's proof.
    ///
    /// ```compile_fail
    /// use oboro_core::Ext12M31;
    /// use oboro_pcs::wire::PrivateTokenFoldEndpointsV2;
    /// fn reuse(x: PrivateTokenFoldEndpointsV2<Ext12M31>, claims: [Ext12M31; 4]) {
    ///     let time = x.time_point().to_vec();
    ///     let _ = x.check_successor_claims(&[1; 64], &time, claims);
    ///     let _ = x.check_successor_claims(&[2; 64], &time, claims);
    /// }
    /// ```
    pub fn check_successor_claims(
        self,
        proof_sha512: &[u8; 64],
        time: &[F],
        masked: [F; 4],
    ) -> Result<(), VerifyError> {
        if self.proof_sha512 != *proof_sha512
            || self.time != time
            || *self.masked.expose_secret() != masked
        {
            return Err(VerifyError::MalformedPayload {
                reason: "private masked token endpoint, point or artifact differs",
            });
        }
        Ok(())
    }
}

/// Static physical matrix assignment for the detached singleton. The model
/// tree exists before the final OBRM digest, and its original root is checked
/// separately against that OBRM before any model epoch is reserved.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PrivateSingletonModelPlanV2 {
    pub registered_ir: [u8; 64],
    pub source_id: u32,
    pub rows_data: u32,
    pub epochs: u32,
    pub raw_draws: usize,
    pub coefficients: crate::mask_prefix::MaskPrefixLayout,
}

/// A separately registered singleton layout. All digit, model, Stele and
/// token coefficients are bound before one shared level-zero query barrier.
pub struct PrivateTokenFoldVerifierV2<'a> {
    expected: &'a PrivateInferenceInputV2,
    witness: PrivateWitnessFoldVerifierV2<'a>,
    token: TokenFoldPlan,
}
pub(super) struct TokenFoldPlan {
    original: [u8; 64],
    pub(super) source: PrivateTokenQ44SourceV2,
    pub(super) root: [u8; 64],
}

impl<'a> PrivateTokenFoldVerifierV2<'a> {
    /// Includes the common-query requirement and every token input that affects
    /// registration, interpretation, disclosure capacity or Q44 serialization.
    pub fn registered_ir(
        base_ir: &[u8; 64],
        witness_id: u32,
        token: PrivateTokenQ44SourceV2,
    ) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"OBRO-V2-SINGLE-DIGIT-DETACHED-TOKEN-PSC-IR-1");
        h.update(base_ir);
        h.update(&witness_id.to_le_bytes());
        h.update(&token.source_id.to_le_bytes());
        for v in [
            token.layout.width(),
            token.layout.message_len(),
            token.layout.mask_len(),
            token.layout.query_budget(),
            token.draws,
        ] {
            h.update(&(v as u64).to_le_bytes());
        }
        h.update(&token.layout.log_domain().to_le_bytes());
        h.update(&[token.cap_depth]);
        h.finalize()
    }

    pub fn from_verifier_manifest(
        expected: &'a PrivateInferenceInputV2,
        manifest: &[u8],
        compiled_base_ir: [u8; 64],
        gate: PrivateDigitProjectionV2,
        witness_id: u32,
        token: PrivateTokenQ44SourceV2,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let cert = ObmCertificate::from_obm_bytes_with_limits(
            manifest,
            ObmDecodeMode::VerifierOnly,
            limits,
        )?;
        // This profile deliberately uses the same Q44 subtree cap for all
        // three sources, and the same odd coset and raw draws with replacement.
        let witness = PrivateWitnessFoldVerifierV2::from_certificate(
            expected,
            &cert,
            Self::registered_ir(&compiled_base_ir, witness_id, token),
            gate,
            witness_id,
            token.cap_depth,
            limits,
        )?;
        if token.source_id == witness_id
            || cert.sources.iter().any(|s| s.source_id == token.source_id)
            || token.layout.log_domain() != witness.model.layout.log_domain()
            || token.layout.width().ilog2() > 22
            || token.layout.message_len() != witness.times
            || token.draws != witness.model.draws
            || token.draws > token.layout.query_budget().min(MAX_OPENINGS)
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "incompatible token source ID, bucket, domain or raw opening budget",
            });
        }
        let mut scope = Sha512::new();
        scope.update(b"OBRO-DETACHED-TOKEN-CHECKED-PROJECTION-V1");
        scope.update(&expected.header(0).encode());
        scope.update(&sha512(&expected.encode_section_body(limits)?));
        for v in [
            gate.source_id,
            gate.block_id,
            gate.input_width,
            gate.output_width,
            witness_id,
        ] {
            scope.update(&v.to_le_bytes());
        }
        scope.update(&[gate.groups]);
        Ok(Self {
            expected,
            witness,
            token: TokenFoldPlan {
                original: scope.finalize(),
                source: token,
                root: expected.token_sources[0].root,
            },
        })
    }

    pub fn authenticated_input(&self) -> &'a PrivateInferenceInputV2 {
        self.expected
    }

    pub(in super::super) fn owns_endpoint<F: ExtensionField>(
        &self,
        endpoint: &PrivateTokenFoldEndpointsV2<F>,
    ) -> bool {
        self.token.original == endpoint.original
    }
    pub fn registered_matrix(&self) -> (PrivateSingletonModelPlanV2, [u8; 64]) {
        let m = &self.witness.model;
        (
            PrivateSingletonModelPlanV2 {
                registered_ir: self.expected.statement.ir_static_digest,
                source_id: m.geometry.source_id,
                rows_data: m.rows_data as u32,
                epochs: m.epochs,
                raw_draws: m.draws,
                coefficients: m.layout,
            },
            m.root,
        )
    }
    /// Exact singleton geometry from the authenticated compiled relation.
    pub fn digit_gate(&self) -> PrivateDigitProjectionV2 {
        self.witness.model.digit.gate
    }

    pub fn digit_groups(&self) -> usize {
        self.witness.groups
    }

    pub fn model_geometry(&self) -> Q44SegmentGeometry {
        self.witness.model.geometry
    }
    pub fn limits(&self) -> &WireLimits {
        &self.witness.model.limits
    }

    /// Local custody uses this same registered layout to commit one complete
    /// original witness and its four detached blocks before Section 3.
    pub fn witness_layout<F: ExtensionField>(
        &self,
    ) -> Result<(Q44SegmentGeometry, usize, PrivateTokenQ44SourceV2), VerifyError> {
        let model = &self.witness.model;
        let (_, tr) = crate::wire::begin_private_inference_v2(self.expected, &model.limits)?;
        tr.require_field::<F>()?;
        let geometry = self
            .witness
            .witness_geometry::<F>(self.witness.groups + 6)?;
        Ok((geometry, model.layout.width(), self.token.source))
    }

    /// Replay one exact Sections 0–3 prefix tied to the original witness.
    /// Moving this state carries its linear transcript through the row barrier.
    pub fn begin_local_projection<'v, 'p, F: ExtensionField>(
        &'v self,
        lookups: &PrivateLookupPlanV2,
        prefix: &'p [u8],
        witness_root: &[u8; 64],
    ) -> Result<PrivateTokenPscProjectionV2<'v, 'a, 'p, F>, VerifyError> {
        let state = self.witness.model.digit.replay::<F>(lookups, prefix)?;
        self.token
            .check_roots(state.witness_root, self.witness.model.root)?;
        if state.remaining_bytes() != 0 || state.witness_root != *witness_root {
            return Err(VerifyError::InvalidPolicy {
                reason:
                    "local detached projection requires the original roots and exact IOP prefix",
            });
        }
        Ok(PrivateTokenPscProjectionV2 {
            registered: self,
            state,
            prefix_len: prefix.len(),
        })
    }

    /// Replays an exact header plus Sections 0 through 4, while every original
    /// opening is still absent. The normalized-length transcript gives the
    /// same coordinates when Section 5 is appended with the corrected length.
    /// Supplied masked Section 4 rows are local input. This derives public
    /// query coordinates and does not issue, open or authenticate any column.
    pub fn prepare_draw<F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        prefix: &[u8],
    ) -> Result<PrivateTokenFoldDrawV2<'a>, VerifyError> {
        let prepared = self
            .witness
            .prepare::<F>(lookups, prefix, Some(&self.token))?;
        prepared.rest.ensure_empty(None)?;
        Ok(PrivateTokenFoldDrawV2 {
            expected: self.expected,
            source: self.token.source,
            witness_root: prepared.witness_root,
            row_root: prepared.row_root,
            draws: prepared.draws,
        })
    }

    pub fn verify_supplied_fold<F: ExtensionField>(
        &self,
        lookups: &PrivateLookupPlanV2,
        proof: &[u8],
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, VerifyError> {
        self.witness
            .replay::<F>(lookups, proof, Some(&self.token))?
            .endpoints
            .ok_or(VerifyError::InvalidPolicy {
                reason: "missing detached token fold",
            })
    }
}

/// Local linear continuation of a fully replayed singleton through the
/// level-zero coefficient barrier. Only its already derived PSC coin is public.
#[must_use]
pub struct PrivateTokenPscProjectionV2<'v, 'a, 'p, F> {
    registered: &'v PrivateTokenFoldVerifierV2<'a>,
    state: crate::wire::PrivateDigitReductionV2<'p, F>,
    prefix_len: usize,
}
impl<'a, F: ExtensionField> PrivateTokenPscProjectionV2<'_, 'a, '_, F> {
    /// High output coordinates in the physical row order of the original matrix.
    pub fn matrix_row_weights(&self) -> Vec<F> {
        self.registered
            .witness
            .model
            .matrix_row_weights(&self.state.challenges().output)
    }

    pub fn psc_y(&self) -> F {
        self.state.challenges().psc_y
    }

    /// Compute the same common query directly from the canonical coefficient
    /// table in local custody. No Section 4 or column serialization is returned.
    pub fn derive_draw(
        self,
        base: &[Vec<F>],
        tokens: &[Vec<F>; 4],
    ) -> Result<PrivateTokenFoldDrawV2<'a>, VerifyError> {
        let registered = self.registered;
        let state = self.state;
        let witness_root = state.witness_root;
        let (geometry, _, _) = registered.witness_layout::<F>()?;
        if base.len() != registered.witness.groups + 2 {
            return Err(VerifyError::MalformedPayload {
                reason: "wrong number of original masked singleton rows",
            });
        }
        let mut h = Sha512::new();
        h.update(super::TOKEN_DOMAINS.rows);
        h.update(&((base.len() + 4) as u32).to_le_bytes());
        // 8-byte section envelope, count + level/depth + 64-byte root + row count.
        let mut framed_bytes = self.prefix_len.checked_add(8 + 4 + 2 + 64 + 4);
        let mut scalar = Redacted::new(Vec::with_capacity(F::WIRE_BYTES));
        for (i, row) in base.iter().chain(tokens).enumerate() {
            let (layout, msg) = registered.witness.row_layout(
                i,
                state.challenges().input.len(),
                Some(&registered.token),
            );
            if row.len() != layout.width()
                || row[layout.mask_len() + msg..].iter().any(|&v| v != F::ZERO)
            {
                return Err(VerifyError::MalformedPayload {
                    reason: "local detached row has wrong width or padding",
                });
            }
            framed_bytes = framed_bytes.and_then(|n| n.checked_add(9 + row.len() * F::WIRE_BYTES));
            if !framed_bytes.is_some_and(|n| n <= registered.witness.model.limits.max_obp_bytes) {
                return Err(VerifyError::InvalidPolicy {
                    reason: "local detached coefficient frame exceeds proof limit",
                });
            }
            h.update(&(i as u32).to_le_bytes());
            h.update(&[row.len().ilog2() as u8]);
            h.update(&(row.len() as u32).to_le_bytes());
            for &v in row {
                let buf = scalar.expose_secret_mut();
                buf.clear();
                v.write_le_bytes(buf);
                h.update(buf);
            }
        }
        registered.witness.check_terminal(&state, base)?;
        let (mut transcript, _, _) = state.into_pcs_parts();
        let row_root = h.finalize();
        let draws = super::TOKEN_DOMAINS.draws(
            &mut transcript,
            geometry,
            &row_root,
            registered.token.source.draws,
        )?;
        Ok(PrivateTokenFoldDrawV2 {
            expected: registered.expected,
            source: registered.token.source,
            witness_root,
            row_root,
            draws,
        })
    }
}

/// An exact pre-opening query from a replayed token-fold barrier. Consuming
/// this in a producer's journal charges a fresh window even on repeated proofs.
#[must_use]
pub struct PrivateTokenFoldDrawV2<'a> {
    expected: &'a PrivateInferenceInputV2,
    source: PrivateTokenQ44SourceV2,
    witness_root: [u8; 64],
    row_root: [u8; 64],
    draws: Vec<usize>,
}
impl<'a> PrivateTokenFoldDrawV2<'a> {
    pub fn witness_root(&self) -> &[u8; 64] {
        &self.witness_root
    }
    pub fn row_root(&self) -> &[u8; 64] {
        &self.row_root
    }
    /// Match the escrow journal's immutable local source layout before
    /// moving the raw query sequence together with its authenticated statement.
    pub fn into_source_draws(
        self,
        source_id: u32,
        layout: crate::mask_prefix::MaskPrefixLayout,
    ) -> Result<(&'a PrivateInferenceInputV2, Vec<usize>), VerifyError> {
        if self.source.source_id != source_id || self.source.layout != layout {
            return Err(VerifyError::InvalidPolicy {
                reason: "token draw journal uses a different original source or physical layout",
            });
        }
        Ok((self.expected, self.draws))
    }
}

pub(super) struct TokenOpening<'a, F> {
    pub(super) witness: &'a Q44OpeningBundle,
    pub(super) mask_base: usize,
    pub(super) rows: &'a [Vec<F>],
    pub(super) psc_y: F,
}
impl TokenFoldPlan {
    pub(super) fn check_roots(
        &self,
        witness: [u8; 64],
        model: [u8; 64],
    ) -> Result<(), VerifyError> {
        if self.root == witness || self.root == model || witness == model {
            return Err(VerifyError::InvalidPolicy {
                reason: "token fold requires distinct original model, witness and client roots",
            });
        }
        Ok(())
    }
    pub(super) fn check_columns<F: ExtensionField>(
        &self,
        c: &mut WireCursor<'_>,
        q: &[usize],
        limits: &WireLimits,
        input: TokenOpening<'_, F>,
    ) -> Result<(), VerifyError> {
        let depth = self.source.layout.log_domain();
        let geometry = Q44SegmentGeometry {
            source_id: self.source.source_id,
            active_rows: 4,
            tree_depth: depth as u8,
            cap_depth: self.source.cap_depth,
        };
        let (token, plan) = authenticate_columns(c, geometry, q, &self.root, limits)?;
        let generator = CirclePoint::subgroup_generator(depth + 1)?;
        let width_log = self.source.layout.width().ilog2();
        for ((&q, tc), wc) in plan
            .indices()
            .iter()
            .zip(&token.expose_secret().opened_columns)
            .zip(&input.witness.opened_columns)
        {
            let point = generator.mul_scalar(2 * q as u64 + 1);
            for (i, (row, &symbol)) in input.rows.iter().zip(tc).enumerate() {
                let start = input.mask_base + i * F::DEGREE;
                let mask = read_mask_limbs::<F>(&wc[start..start + F::DEGREE])?;
                if F::from_m31(symbol) + input.psc_y * mask
                    != eval_circle_coeff_row_ext(row, width_log, point)
                {
                    return Err(VerifyError::WitnessCodewordConsistencyFailed { query_index: q });
                }
            }
        }
        Ok(())
    }

    pub(super) fn endpoints<F: ExtensionField>(
        &self,
        proof: &[u8],
        counts: PrivateModelFoldCountsV2,
        time: Vec<F>,
        rows: &[Vec<F>],
    ) -> Result<PrivateTokenFoldEndpointsV2<F>, VerifyError> {
        let rows: &[Vec<F>; 4] = rows.try_into().map_err(|_| VerifyError::MalformedPayload {
            reason: "expected four ordered masked token rows",
        })?;
        let eq = row_equality(&time);
        let start = self.source.layout.mask_len();
        let masked = std::array::from_fn(|i| {
            rows[i][start..start + eq.len()]
                .iter()
                .zip(&eq)
                .fold(F::ZERO, |s, (&v, &w)| s + v * w)
        });
        Ok(PrivateTokenFoldEndpointsV2 {
            counts,
            proof_sha512: sha512(proof),
            original: self.original,
            time,
            masked: Redacted::new(masked),
        })
    }
}
