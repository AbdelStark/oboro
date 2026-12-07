//! Detached original-root-only registration experiment for all physical rows.
use super::{
    authenticate_columns, read_mask_limbs, PrivateSingletonModelPlanV2, PrivateTokenFoldVerifierV2,
    VerifyError, MAX_OPENINGS,
};
use crate::{CircleFftPlan, Q44SegmentGeometry};
use oboro_core::{
    sha512, ExtensionField, Redacted, Sha512, Transcript512, WireCursor, WireLimits, M31,
};

const MARKER: &[u8; 8] = b"OBSP\x01\x00\x00\x00";
fn invalid(reason: &'static str) -> VerifyError {
    VerifyError::InvalidPolicy { reason }
}

/// The radius and both interactive error terms are checked before parsing an
/// artifact. This profile covers the complete one-source, original matrix tuple.
pub struct PrivateMatrixSelfRegistrationV1<F: ExtensionField> {
    header: [u8; 16],
    manifest: [u8; 64],
    plan: PrivateSingletonModelPlanV2,
    geometry: Q44SegmentGeometry,
    root: [u8; 64],
    limits: WireLimits,
    draws: usize,
    radius: usize,
    error: f64,
    field: std::marker::PhantomData<F>,
}
pub struct PrivateMatrixSelfReceiptV1 {
    manifest: [u8; 64],
    plan: PrivateSingletonModelPlanV2,
    geometry: Q44SegmentGeometry,
    root: [u8; 64],
    digest: [u8; 64],
    radius: usize,
    error: f64,
}
impl PrivateMatrixSelfReceiptV1 {
    pub fn artifact_sha512(&self) -> &[u8; 64] {
        &self.digest
    }
    pub fn radius(&self) -> usize {
        self.radius
    }
    pub fn interactive_error_bound(&self) -> f64 {
        self.error
    }
    pub fn check_source(&self, v: &PrivateTokenFoldVerifierV2<'_>) -> Result<(), VerifyError> {
        if self.manifest != v.authenticated_input().statement.model_manifest_digest
            || (self.plan, self.root) != v.registered_matrix()
            || self.geometry != v.model_geometry()
        {
            return Err(invalid(
                "self-registration refers to another original matrix",
            ));
        }
        Ok(())
    }
}
impl<F: ExtensionField> PrivateMatrixSelfRegistrationV1<F> {
    pub fn new(
        v: &PrivateTokenFoldVerifierV2<'_>,
        max_source_cells: usize,
    ) -> Result<Self, VerifyError> {
        v.witness_layout::<F>()?;
        let (plan, root) = v.registered_matrix();
        let l = plan.coefficients;
        let geometry = v.model_geometry();
        let n = 1usize << geometry.tree_depth;
        let degree = (plan.rows_data as usize)
            .checked_add(plan.epochs as usize)
            .ok_or_else(|| invalid("registration degree exceeds host bounds"))?;
        let draws = plan
            .raw_draws
            .checked_mul(plan.epochs as usize)
            .and_then(|online| l.query_budget().checked_sub(online))
            .ok_or_else(|| invalid("invalid original registration window"))?;
        let limits = *v.limits();
        if !(1..=MAX_OPENINGS).contains(&draws)
            || geometry.active_rows > limits.max_active_rows
            || !(geometry.active_rows as usize)
                .checked_mul(n)
                .is_some_and(|x| x <= max_source_cells)
            || !(l.mask_len() + l.message_len())
                .checked_mul(F::WIRE_BYTES)
                .is_some_and(|x| x <= limits.max_obp_bytes.saturating_sub(MARKER.len()))
        {
            return Err(invalid(
                "original self-registration exceeds source or proof budget",
            ));
        }
        let (radius, error) = crate::udr::matrix_tuple_bound::<F>(l.width(), n, degree, draws)?;
        Ok(Self {
            header: v.authenticated_input().header(0).encode(),
            manifest: v.authenticated_input().statement.model_manifest_digest,
            plan,
            geometry,
            root,
            limits,
            draws,
            radius,
            error,
            field: std::marker::PhantomData,
        })
    }
    fn begin(
        &self,
    ) -> Result<oboro_core::transcript::OriginalMatrixRegistrationCoin<F>, VerifyError> {
        let mut tr = Transcript512::new(b"OBRO-ORIGINAL-MATRIX-SELF-PROXIMITY-MOMENT-V1");
        tr.absorb_wire_header(&self.header)?;
        tr.absorb_digest(b"complete-verifier-obrm", &self.manifest)?;
        tr.absorb_digest(b"compiled-ir", &self.plan.registered_ir)?;
        let l = self.plan.coefficients;
        for (label, v) in [
            (b"source".as_slice(), u64::from(self.plan.source_id)),
            (b"data", u64::from(self.plan.rows_data)),
            (b"epochs", u64::from(self.plan.epochs)),
            (b"physical", u64::from(self.geometry.active_rows)),
            (b"cap", u64::from(self.geometry.cap_depth)),
            (b"depth", u64::from(self.geometry.tree_depth)),
            (b"width", l.width() as u64),
            (b"prefix", l.mask_len() as u64),
            (b"message", l.message_len() as u64),
            (b"raw-cert", self.draws as u64),
        ] {
            tr.absorb_u64(label, v)?;
        }
        Ok(tr.begin_original_matrix_registration::<F>(
            &self.root,
            1usize << self.geometry.tree_depth,
            self.draws,
        )?)
    }
    fn queries(
        &self,
        tr: oboro_core::transcript::OriginalMatrixRegistrationCoin<F>,
        response: &[u8],
    ) -> Result<Vec<usize>, VerifyError> {
        let mut h = Sha512::new();
        h.update(b"OBRO-ORIGINAL-MATRIX-SELF-PROXIMITY-COEFFICIENTS-V1");
        h.update(response);
        Ok(tr.columns(&h.finalize())?)
    }
    fn symbol(&self, col: &[M31], s: F, reg: F) -> Result<F, VerifyError> {
        let data = self.plan.rows_data as usize;
        let mut value = reg;
        // Physical order is data, registration PSC, online PSCs. In the
        // moment polynomial the single-use registration PSC is highest degree.
        for block in col[data + F::DEGREE..].rchunks_exact(F::DEGREE) {
            value = value * s + read_mask_limbs::<F>(block)?;
        }
        for &x in col[..data].iter().rev() {
            value = value * s + F::from_m31(x);
        }
        Ok(value)
    }
    /// Reconstruct and verify the exact masked proof in process. Callers with
    /// independent custody of a raw committed tree already possess its contents.
    /// The registered model owner spends its unique certification window and
    /// consumes the original registration PSC before entering this operation.
    pub fn verify_original_tape(
        &self,
        tree: &crate::CommittedWitnessRows,
        registration_mask: &[F],
    ) -> Result<PrivateMatrixSelfReceiptV1, VerifyError> {
        let l = self.plan.coefficients;
        if tree.root() != self.root
            || tree.domain_size() != 1usize << self.geometry.tree_depth
            || tree
                .committed_columns()
                .iter()
                .any(|c| c.len() != self.geometry.active_rows as usize)
            || registration_mask.len() != l.width()
        {
            return Err(invalid(
                "wrong original complete codeword or registration mask dimensions",
            ));
        }
        let tr = self.begin()?;
        let s = tr.slope();
        let fft = CircleFftPlan::new(l.log_domain())?;
        let mut response = Redacted::new(vec![F::ZERO; tree.domain_size()]);
        fft.forward_eval_ext(registration_mask, response.expose_secret_mut())?;
        for (r, col) in response
            .expose_secret_mut()
            .iter_mut()
            .zip(tree.committed_columns())
        {
            *r = self.symbol(col, s, *r)?;
        }
        fft.inverse_coeff_ext_in_place(response.expose_secret_mut())?;
        let occupied = l.mask_len() + l.message_len();
        if response.expose_secret()[occupied..]
            .iter()
            .any(|&v| v != F::ZERO)
        {
            return Err(invalid("original encoded response has nonzero padding"));
        }
        let mut frame = Redacted::new(Vec::new());
        frame.expose_secret_mut().extend(MARKER);
        for &x in &response.expose_secret()[..occupied] {
            x.write_le_bytes(frame.expose_secret_mut());
        }
        let q = self.queries(tr, &frame.expose_secret()[MARKER.len()..])?;
        let size = self.geometry.planned_bytes(&q, &self.limits)?;
        if !frame
            .expose_secret()
            .len()
            .checked_add(size)
            .is_some_and(|n| n <= self.limits.max_obp_bytes)
        {
            return Err(invalid("self-registration exceeds complete wire budget"));
        }
        let opening = Redacted::new(tree.open_q44(self.geometry.cap_depth, &q)?);
        let wire = Redacted::new(opening.expose_secret().encode_segment(
            self.geometry,
            &q,
            &self.limits,
        )?);
        frame.expose_secret_mut().extend(wire.expose_secret());
        self.verify(frame.expose_secret())
    }

    pub fn verify(&self, bytes: &[u8]) -> Result<PrivateMatrixSelfReceiptV1, VerifyError> {
        if bytes.len() > self.limits.max_obp_bytes {
            return Err(invalid("self-registration record exceeds wire budget"));
        }
        let tr = self.begin()?;
        let s = tr.slope();
        let mut c = WireCursor::new(bytes);
        if c.read_exact(MARKER.len())? != MARKER {
            return Err(invalid("wrong self-registration version or reserved bytes"));
        }
        let l = self.plan.coefficients;
        let response = c.read_exact((l.mask_len() + l.message_len()) * F::WIRE_BYTES)?;
        let mut coeff = Redacted::new(Vec::with_capacity(response.len() / F::WIRE_BYTES));
        for w in response.chunks_exact(F::WIRE_BYTES) {
            coeff.expose_secret_mut().push(
                F::read_le_bytes(w)
                    .ok_or_else(|| invalid("noncanonical self-registration coefficient"))?,
            );
        }
        let q = self.queries(tr, response)?;
        let (bundle, plan) =
            authenticate_columns(&mut c, self.geometry, &q, &self.root, &self.limits)?;
        c.ensure_empty(None)?;
        let fft = CircleFftPlan::new(l.log_domain())?;
        let mut evaluated = Redacted::new(vec![F::ZERO; fft.domain_size()]);
        fft.forward_eval_ext(coeff.expose_secret(), evaluated.expose_secret_mut())?;
        let data = self.plan.rows_data as usize;
        for (&q, col) in plan
            .indices()
            .iter()
            .zip(&bundle.expose_secret().opened_columns)
        {
            let reg = read_mask_limbs::<F>(&col[data..data + F::DEGREE])?;
            if self.symbol(col, s, reg)? != evaluated.expose_secret()[q] {
                return Err(VerifyError::ModelCodewordConsistencyFailed { query_index: q });
            }
        }
        Ok(PrivateMatrixSelfReceiptV1 {
            manifest: self.manifest,
            plan: self.plan,
            geometry: self.geometry,
            root: self.root,
            digest: sha512(bytes),
            radius: self.radius,
            error: self.error,
        })
    }
}

#[cfg(test)]
mod tests;
