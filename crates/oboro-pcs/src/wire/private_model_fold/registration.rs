//! Detached reference-center check for original signed matrix DATA rows.
//! A verifier must independently authenticate an exact, data-only codeword
//! for its approved weights. Its masking prefix is exclusive to this pairing.
use super::{
    authenticate_columns, PrivateSingletonModelPlanV2, PrivateTokenFoldVerifierV2, VerifyError,
    MAX_OPENINGS,
};
use crate::{CircleFftPlan, PcsQuerySchedule, PcsSoundnessRegime, Q44SegmentGeometry};
use oboro_core::ExtensionField;
use oboro_core::{sha512, Redacted, Sha512, Transcript512, WireCursor, WireLimits, M31};

const MARKER: &[u8; 8] = b"OBEQ\x01\x00\x00\x00";
/// Application-authenticated root of a separately salted, exact data-only
/// encoding of the approved original matrix in the same coefficient order.
/// The registrar is trusted for the signed values, codeword, salts, independent
/// prefixes, and exclusive lifetime. The certificate cannot establish them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ApprovedMatrixCenterV1 {
    pub source_id: u32,
    pub root: [u8; 64],
}

pub struct PrivateMatrixCenterCheckV1 {
    header: [u8; 16],
    manifest: [u8; 64],
    plan: PrivateSingletonModelPlanV2,
    root: [u8; 64],
    center: ApprovedMatrixCenterV1,
    geometry: Q44SegmentGeometry,
    limits: WireLimits,
    draws: usize,
    radius: usize,
}
/// Accepted auxiliary record. It binds the approved center and candidate model.
/// Only the conditional model-data proximity game is checked.
pub struct PrivateMatrixCenterReceiptV1 {
    manifest: [u8; 64],
    plan: PrivateSingletonModelPlanV2,
    geometry: Q44SegmentGeometry,
    root: [u8; 64],
    center: ApprovedMatrixCenterV1,
    digest: [u8; 64],
    radius: usize,
}
impl PrivateMatrixCenterReceiptV1 {
    pub fn artifact_sha512(&self) -> &[u8; 64] {
        &self.digest
    }
    pub fn radius(&self) -> usize {
        self.radius
    }
    /// Bind an independent receiver's checked registration to the exact
    /// inference source and independently authenticated reference center.
    pub fn check_source(
        &self,
        v: &PrivateTokenFoldVerifierV2<'_>,
        approved: ApprovedMatrixCenterV1,
    ) -> Result<(), VerifyError> {
        let (p, r) = v.registered_matrix();
        if self.manifest != v.authenticated_input().statement.model_manifest_digest
            || p != self.plan
            || self.geometry != v.model_geometry()
            || r != self.root
            || self.center != approved
        {
            return Err(invalid("approved reference or registered matrix differs"));
        }
        Ok(())
    }
    /// Compose two independently verified results. The endpoint must come
    /// from this exact original statement and compiled matrix source.
    pub fn bind_projection<F: ExtensionField>(
        &self,
        v: &PrivateTokenFoldVerifierV2<'_>,
        approved: ApprovedMatrixCenterV1,
        endpoint: super::PrivateTokenFoldEndpointsV2<F>,
    ) -> Result<PrivateApprovedProjection<F>, VerifyError> {
        self.check_source(v, approved)?;
        if !v.owns_endpoint(&endpoint) {
            return Err(invalid(
                "projection was verified for a different original statement or matrix",
            ));
        }
        Ok(PrivateApprovedProjection {
            certificate: self.digest,
            endpoint,
        })
    }
}
/// A conditional registration receipt and masked token endpoint bound to the
/// same model and online statement. This auxiliary type confers no inference verdict.
pub struct PrivateApprovedProjection<F: ExtensionField> {
    certificate: [u8; 64],
    endpoint: super::PrivateTokenFoldEndpointsV2<F>,
}
impl<F: ExtensionField> PrivateApprovedProjection<F> {
    pub fn registration_sha512(&self) -> &[u8; 64] {
        &self.certificate
    }
    pub fn into_endpoints(self) -> super::PrivateTokenFoldEndpointsV2<F> {
        self.endpoint
    }
}

fn invalid(reason: &'static str) -> VerifyError {
    VerifyError::InvalidPolicy { reason }
}
impl PrivateMatrixCenterCheckV1 {
    /// The caller sets its CPU budget in data-row × domain cells. The approved
    /// center uses the same physical prefix including the entire online lifetime.
    pub fn new(
        v: &PrivateTokenFoldVerifierV2<'_>,
        center: ApprovedMatrixCenterV1,
        max_codeword_cells: usize,
    ) -> Result<Self, VerifyError> {
        let (plan, root) = v.registered_matrix();
        let l = plan.coefficients;
        let geom = v.model_geometry();
        let n = 1usize << geom.tree_depth;
        let limits = *v.limits();
        let draws = plan
            .raw_draws
            .checked_mul(plan.epochs as usize)
            .and_then(|online| l.query_budget().checked_sub(online))
            .ok_or_else(|| invalid("invalid registered certification allocation"))?;
        let schedule = PcsQuerySchedule::compute(
            PcsSoundnessRegime::UnconditionalPolicy3Udr,
            l.width(),
            n,
            360,
        )?;
        let rows = plan.rows_data as usize;
        if center.source_id == plan.source_id
            || center.root == root
            || !(schedule.q_cert..=MAX_OPENINGS).contains(&draws)
            || !rows.checked_mul(n).is_some_and(|x| x <= max_codeword_cells)
            || geom.active_rows > limits.max_active_rows
            || !rows
                .checked_mul(l.mask_len())
                .and_then(|x| x.checked_mul(4))
                .is_some_and(|x| x <= limits.max_obp_bytes.saturating_sub(MARKER.len()))
        {
            return Err(invalid(
                "reference-center geometry, certification draws or verification budget rejected",
            ));
        }
        Ok(Self {
            header: v.authenticated_input().header(0).encode(),
            manifest: v.authenticated_input().statement.model_manifest_digest,
            plan,
            root,
            center,
            geometry: geom,
            limits,
            draws,
            radius: schedule.udr_radius_e,
        })
    }
    fn center_geometry(&self) -> Q44SegmentGeometry {
        Q44SegmentGeometry {
            source_id: self.center.source_id,
            active_rows: self.plan.rows_data,
            ..self.geometry
        }
    }
    fn queries(&self, prefix: &[u8]) -> Result<Vec<usize>, VerifyError> {
        let mut tr = Transcript512::new(b"OBRO-ORIGINAL-MATRIX-APPROVED-CENTER-V1");
        tr.absorb_wire_header(&self.header)?;
        tr.absorb_digest(b"complete-verifier-obrm", &self.manifest)?;
        tr.absorb_digest(b"compiled-ir", &self.plan.registered_ir)?;
        let l = self.plan.coefficients;
        for (label, v) in [
            (b"model-id".as_slice(), u64::from(self.plan.source_id)),
            (b"center-id", u64::from(self.center.source_id)),
            (b"data-rows", u64::from(self.plan.rows_data)),
            (b"model-rows", u64::from(self.geometry.active_rows)),
            (b"domain-bits", u64::from(self.geometry.tree_depth)),
            (b"subtree-cap", u64::from(self.geometry.cap_depth)),
            (b"message", l.message_len() as u64),
            (b"width", l.width() as u64),
            (b"mask", l.mask_len() as u64),
            (b"q-cert", self.draws as u64),
        ] {
            tr.absorb_u64(label, v)?;
        }
        tr.absorb_phase1_root(b"original-model", &self.root)?;
        tr.absorb_phase1_root(b"approved-center", &self.center.root)?;
        let mut h = Sha512::new();
        h.update(b"OBRO-ORIGINAL-MATRIX-PREFIX-DIFFERENCES-V1");
        h.update(prefix);
        tr.absorb_pcs_level_root(0, b"all-data-prefix-differences", &h.finalize())?;
        Ok(tr.squeeze_query_indices(
            0,
            b"common-certification-columns",
            1usize << self.geometry.tree_depth,
            self.draws,
        )?)
    }
    /// Reproduce the public columns after binding exactly the canonical prefix
    /// differences. This stateless query computation grants no opening authority.
    pub fn prepare_local_draw<'c, 'p>(
        &'c self,
        prefix: &'p [u8],
    ) -> Result<PrivateMatrixCenterDrawV1<'c, 'p>, VerifyError> {
        let cells = self.plan.rows_data as usize * self.plan.coefficients.mask_len();
        if prefix.len() != cells * 4 {
            return Err(invalid("wrong registration difference count"));
        }
        let mut words = WireCursor::new(prefix);
        while words.remaining() != 0 {
            words.read_m31()?;
        }
        let raw = self.queries(prefix)?;
        let sizes = [
            self.geometry.planned_bytes(&raw, &self.limits)?,
            self.center_geometry().planned_bytes(&raw, &self.limits)?,
        ];
        let size = sizes
            .into_iter()
            .try_fold(MARKER.len() + prefix.len(), usize::checked_add)
            .filter(|&n| n <= self.limits.max_obp_bytes)
            .ok_or_else(|| invalid("reference-center proof exceeds wire budget"))?;
        Ok(PrivateMatrixCenterDrawV1 {
            check: self,
            prefix,
            raw,
            size,
        })
    }
    /// Parse one detached record, check both original Q44 trees at the common
    /// post-difference coordinates and check every data row in each opened column.
    /// No source-opening API is introduced here.
    pub fn verify(&self, bytes: &[u8]) -> Result<PrivateMatrixCenterReceiptV1, VerifyError> {
        if bytes.len() > self.limits.max_obp_bytes {
            return Err(invalid("reference-center artifact exceeds byte limit"));
        }
        let mut c = WireCursor::new(bytes);
        if c.read_exact(MARKER.len())? != MARKER {
            return Err(invalid(
                "unsupported reference-center version or reserved bytes",
            ));
        }
        let l = self.plan.coefficients;
        let stride = l.mask_len() * 4;
        let prefixes = c.read_exact(self.plan.rows_data as usize * stride)?;
        let draw = self.prepare_local_draw(prefixes)?;
        if draw.size != bytes.len() {
            return Err(invalid("incorrect complete reference-center proof length"));
        }
        let q = draw.raw;
        let (candidate, traversal) =
            authenticate_columns(&mut c, self.geometry, &q, &self.root, &self.limits)?;
        let (approved, _) = authenticate_columns(
            &mut c,
            self.center_geometry(),
            &q,
            &self.center.root,
            &self.limits,
        )?;
        c.ensure_empty(None)?;
        let fft = CircleFftPlan::new(u32::from(self.geometry.tree_depth))?;
        let mut values = Redacted::new(vec![M31::ZERO; 1usize << self.geometry.tree_depth]);
        let mut row = Redacted::new(vec![M31::ZERO; l.mask_len()]);
        for (i, buf) in prefixes.chunks_exact(stride).enumerate() {
            let mut r = WireCursor::new(buf);
            for v in row.expose_secret_mut() {
                *v = r.read_m31()?;
            }
            fft.forward_eval_m31(row.expose_secret(), values.expose_secret_mut())?;
            for ((&j, a), b) in traversal
                .indices()
                .iter()
                .zip(&candidate.expose_secret().opened_columns)
                .zip(&approved.expose_secret().opened_columns)
            {
                if a[i] - b[i] != values.expose_secret()[j] {
                    return Err(VerifyError::ModelCodewordConsistencyFailed { query_index: j });
                }
            }
        }
        Ok(PrivateMatrixCenterReceiptV1 {
            manifest: self.manifest,
            plan: self.plan,
            geometry: self.geometry,
            root: self.root,
            center: self.center,
            digest: sha512(bytes),
            radius: self.radius,
        })
    }
}

/// Public coordinates bound to the exact prefix bytes. The local issuer owns
/// both source guards and must spend them before this phase.
pub struct PrivateMatrixCenterDrawV1<'c, 'p> {
    check: &'c PrivateMatrixCenterCheckV1,
    prefix: &'p [u8],
    raw: Vec<usize>,
    size: usize,
}
impl PrivateMatrixCenterDrawV1<'_, '_> {
    pub fn raw_draws(&self) -> &[usize] {
        &self.raw
    }
    /// Verify the actual canonical detached frame without exporting its rows,
    /// salts, prefix differences or private leaf openings.
    pub fn verify_openings(
        self,
        model: &crate::Q44OpeningBundle,
        center: &crate::Q44OpeningBundle,
    ) -> Result<PrivateMatrixCenterReceiptV1, VerifyError> {
        let mut frame = Redacted::new(Vec::new());
        frame
            .expose_secret_mut()
            .try_reserve_exact(self.size)
            .map_err(|_| invalid("cannot allocate bounded certificate"))?;
        frame.expose_secret_mut().extend(MARKER);
        frame.expose_secret_mut().extend(self.prefix);
        for (bundle, g) in [
            (model, self.check.geometry),
            (center, self.check.center_geometry()),
        ] {
            let bytes = Redacted::new(bundle.encode_segment(g, &self.raw, &self.check.limits)?);
            frame.expose_secret_mut().extend(bytes.expose_secret());
        }
        self.check.verify(frame.expose_secret())
    }
}
#[cfg(test)]
mod tests;
