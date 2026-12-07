//! Sampled authentication of the original parent-mask bridge for one private
//! fraction root. The source contains eight scalar-mask rows and no virtual
//! tree nodes. It is an isolated final PCS stage, outside strict inference.
use crate::{
    core::{ExtensionField, Sha512, Transcript512, WireLimits},
    ir::{
        bdt_gkr::masked_root::{PendingRootOpenings, RootOpeningClaims},
        IrError,
    },
    pcs::{
        circle::eval_circle_coeff_row_ext,
        mask_prefix::MaskPrefixLayout,
        merkle_q44::{Q44SegmentGeometry, Q44VerificationPlan, Q44VerificationScratch},
        CirclePoint, Q44OpeningBundle,
    },
    OboroError, PcsError,
};

pub const SOURCE: u32 = 0xbd740001;
pub const WIDTH_LOG: u8 = 8;
pub const DOMAIN_LOG: u8 = 10;
pub const CAP: u8 = 3;
pub const DRAWS: usize = 181;
const ROWS: usize = 8;
const ROW_ORDER: &[u8] =
    b"parent-N,parent-D,left-N,left-D,right-N,right-D,linear-pad,quadratic-pad";

fn invalid() -> OboroError {
    IrError::InvalidLookup {
        reason: "original fraction mask bridge or layout mismatch",
    }
    .into()
}

/// Canonical digest to bind as FractionRootBinding.mask_source before eta.
/// The externally authorized physical root is salted Q44 over these eight
/// extension-valued rows, in the order specified here. Each logical mask
/// occupies one coefficient immediately after its independent odd prefix.
pub fn source_digest<F: ExtensionField>(physical_root: &[u8; 64]) -> [u8; 64] {
    let mut hash = Sha512::new();
    hash.update(b"oboro:private-fraction-root:singleton-mask-source:v1");
    hash.update(&SOURCE.to_le_bytes());
    hash.update(&[F::DEGREE as u8, WIDTH_LOG, DOMAIN_LOG, CAP]);
    hash.update(&(DRAWS as u32).to_le_bytes());
    hash.update(ROW_ORDER);
    hash.update(physical_root);
    hash.finalize()
}

/// A sealed post-response plan. Its query indices derive from the same
/// non-clonable transcript as the arithmetic and the complete mixed row.
pub struct FractionMaskQueries<'a, F> {
    transcript: Transcript512,
    claims: RootOpeningClaims<F>,
    physical_root: [u8; 64],
    row: &'a [F],
    queries: Vec<usize>,
    limits: WireLimits,
}

/// The registered original mask shares matched at every sampled column.
/// The two ordered virtual child openings and a preceding lookup handoff remain.
pub struct SampledFractionMask<F> {
    transcript: Transcript512,
    claims: RootOpeningClaims<F>,
    distinct_columns: usize,
}

impl<F> SampledFractionMask<F> {
    pub fn transcript(&self) -> &Transcript512 {
        &self.transcript
    }
    pub fn claims(&self) -> &RootOpeningClaims<F> {
        &self.claims
    }
    pub fn distinct_columns(&self) -> usize {
        self.distinct_columns
    }
}

impl<'a, F: ExtensionField> FractionMaskQueries<'a, F> {
    /// Check the exact singleton layout and arithmetic terminal before
    /// consuming the PCS level-zero query barrier for this stand-alone test.
    pub fn prepare(
        pending: PendingRootOpenings<F>,
        physical_root: [u8; 64],
        row: &'a [F],
        limits: &WireLimits,
    ) -> Result<Self, OboroError> {
        let (claims, mut tr) = pending.into_parts();
        let layout =
            MaskPrefixLayout::new(1, u32::from(WIDTH_LOG), u32::from(DOMAIN_LOG), 0, 1, DRAWS)
                .map_err(|_| invalid())?;
        if claims.binding.mask_source != source_digest::<F>(&physical_root)
            || row.len() != layout.width()
            || 64 + row.len() * F::WIRE_BYTES > limits.max_obp_bytes
            || row[layout.mask_len()] != claims.response.parent_mask
            || row[layout.mask_len() + 1..].iter().any(|&v| v != F::ZERO)
        {
            return Err(invalid());
        }
        let mut hash = Sha512::new();
        hash.update(b"oboro:private-fraction-root:complete-parent-mask-row:v1");
        let mut word = Vec::with_capacity(F::WIRE_BYTES);
        for &coefficient in row {
            word.clear();
            coefficient.write_le_bytes(&mut word);
            hash.update(&word);
        }
        tr.absorb_pcs_level_root(0, b"fraction-parent-mask-row", &hash.finalize())?;
        let queries =
            tr.squeeze_query_indices(0, b"fraction-original-mask-columns", 1 << DOMAIN_LOG, DRAWS)?;
        Ok(Self {
            transcript: tr,
            claims,
            physical_root,
            row,
            queries,
            limits: *limits,
        })
    }

    pub fn indices(&self) -> &[usize] {
        &self.queries
    }

    pub fn verify(self, opening: &Q44OpeningBundle) -> Result<SampledFractionMask<F>, OboroError> {
        let root_and_row_bytes = 64 + self.row.len() * F::WIRE_BYTES;
        if opening.structural_bytes(&self.limits)? > self.limits.max_obp_bytes - root_and_row_bytes
        {
            return Err(invalid());
        }
        let plan = Q44VerificationPlan::new(DOMAIN_LOG, CAP, &self.queries)?;
        let geometry = Q44SegmentGeometry {
            source_id: SOURCE,
            active_rows: (ROWS * F::DEGREE) as u32,
            tree_depth: DOMAIN_LOG,
            cap_depth: CAP,
        };
        plan.verify_segment(
            opening,
            geometry,
            &self.physical_root,
            &self.limits,
            &mut Q44VerificationScratch::default(),
        )?;
        let gen =
            CirclePoint::subgroup_generator(u32::from(DOMAIN_LOG) + 1).map_err(PcsError::from)?;
        for (&q, column) in plan.indices().iter().zip(&opening.opened_columns) {
            let at = |i: usize| {
                F::from_canonical_limbs(&column[i * F::DEGREE..(i + 1) * F::DEGREE])
                    .ok_or_else(invalid)
            };
            let g = self.claims.slope;
            let actual = -at(0)? - self.claims.eta * at(1)? + g * (at(6)? + g * at(7)?);
            let point = gen.mul_scalar(2 * q as u64 + 1);
            if actual != eval_circle_coeff_row_ext(self.row, u32::from(WIDTH_LOG), point) {
                return Err(invalid());
            }
        }
        Ok(SampledFractionMask {
            transcript: self.transcript,
            claims: self.claims,
            distinct_columns: plan.indices().len(),
        })
    }
}
