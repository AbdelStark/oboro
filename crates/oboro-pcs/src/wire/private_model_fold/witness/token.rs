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
    sha512, wire::PrivateInferenceInputV2, ExtensionField, Sha512, WireCursor, WireLimits,
};

/// Four (active, completion, checked, token ID) *masked* MLEs at the time
/// point of one exact checked artifact. The handoff can be consumed once.
/// It provides no raw row, clear MLE, private issuance or inference verdict.
#[must_use]
pub struct PrivateTokenFoldEndpointsV2<F> {
    counts: PrivateModelFoldCountsV2,
    proof_sha512: [u8; 64],
    time: Vec<F>,
    masked: [F; 4],
}
impl<F: ExtensionField> PrivateTokenFoldEndpointsV2<F> {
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
        if self.proof_sha512 != *proof_sha512 || self.time != time || self.masked != masked {
            return Err(VerifyError::MalformedPayload {
                reason: "private masked token endpoint, point or artifact differs",
            });
        }
        Ok(())
    }
}

/// A separately registered singleton layout. All digit, model, Stele and
/// token coefficients are bound before one shared level-zero query barrier.
pub struct PrivateTokenFoldVerifierV2<'a> {
    expected: &'a PrivateInferenceInputV2,
    witness: PrivateWitnessFoldVerifierV2<'a>,
    token: TokenFoldPlan,
}
pub(super) struct TokenFoldPlan {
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
        Ok(Self {
            expected,
            witness,
            token: TokenFoldPlan {
                source: token,
                root: expected.token_sources[0].root,
            },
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
            .zip(&token.opened_columns)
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
            time,
            masked,
        })
    }
}
