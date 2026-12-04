//! Terminal step of a public Circle inner-product reduction (RFC-0003 §2).
//! The caller supplies the predecessor root, geometry, fold weights and running
//! claim from its own protocol replay. This component authenticates the final
//! vector under those inputs. The caller owns the preceding reductions, their
//! privacy obligations and the aggregate Policy 3 soundness check.
mod column;
pub use column::encode_terminal_column;
pub(crate) use column::{append_scalar, fold_column};

use crate::circle::eval_circle_coeff_row_ext;
use crate::merkle_q44::{Q44QueryPlan, Q44VerificationPlan, Q44VerificationScratch};
use crate::wire::{VerifyError, MAX_OPENINGS};
use crate::{
    CirclePoint, LigeritoLevelSpec, Q44OpeningBundle, Q44SegmentGeometry, SaltedMerkleTree512,
};
use oboro_core::{ExtensionField, RegimeFlags, Sha512, Transcript512, WireLimits, M31};

/// Verifier-owned public inputs for the last matrix in a reduction. Its
/// columns contain consecutive tower limbs of each extension-valued row.
pub struct TerminalClaim<'a, F> {
    pub level: LigeritoLevelSpec,
    pub source_id: u32,
    pub root: [u8; 64],
    /// Equality weights at the post-commitment row challenges from protocol replay.
    pub row_weights: &'a [F],
    pub running_weights: &'a [F],
    pub value: F,
}

impl<F: ExtensionField> TerminalClaim<'_, F> {
    fn geometry(&self, limits: &WireLimits) -> Result<Q44SegmentGeometry, VerifyError> {
        let l = &self.level;
        let invalid = VerifyError::InvalidPolicy {
            reason: "invalid terminal Circle dimensions",
        };
        let depth = l.log_cols.checked_add(l.blowup_bits).ok_or(invalid)?;
        if l.level > 8
            || l.log_cols > 8
            || l.blowup_bits == 0
            || depth > 30
            || !(1..=MAX_OPENINGS).contains(&l.q_queries)
            || Some(self.row_weights.len()) != 1usize.checked_shl(l.log_rows)
            || self.running_weights.len() != 1usize << l.log_cols
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "invalid terminal Circle dimensions",
            });
        }
        crate::udr::require_policy3_security(crate::udr::level_error::<F>(
            self.running_weights.len(),
            1usize << depth,
            l.log_rows,
            l.q_queries,
        )?)?;
        let physical_rows = self
            .row_weights
            .len()
            .checked_mul(F::DEGREE)
            .filter(|&n| n <= limits.max_active_rows as usize)
            .ok_or(VerifyError::InvalidPolicy {
                reason: "terminal column exceeds row limit",
            })?;
        if Q44QueryPlan::bitmap_len_for_geometry(depth, l.cap_depth)? > limits.max_obp_bytes {
            return Err(VerifyError::InvalidPolicy {
                reason: "terminal frontier exceeds byte limit",
            });
        }
        Ok(Q44SegmentGeometry {
            source_id: self.source_id,
            active_rows: physical_rows as u32,
            tree_depth: depth as u8,
            cap_depth: l.cap_depth as u8,
        })
    }

    fn queries(
        &self,
        tr: &mut Transcript512,
        coefficients: &[F],
        geometry: Q44SegmentGeometry,
    ) -> Result<Vec<usize>, VerifyError> {
        tr.require_field::<F>()?;
        if tr
            .regime_flags()
            .is_some_and(|flags| flags.contains(RegimeFlags::ZK_TV0))
        {
            return Err(VerifyError::ConfidentialProfileUnavailable);
        }
        if coefficients.len() != self.running_weights.len()
            || coefficients
                .iter()
                .zip(self.running_weights)
                .fold(F::ZERO, |s, (&u, &w)| s + u * w)
                != self.value
        {
            return Err(VerifyError::MalformedPayload {
                reason: "terminal vector differs from running inner product",
            });
        }
        let l = &self.level;
        let mut hash = Sha512::new();
        hash.update(b"OBORO-PUBLIC-CIRCLE-TERMINAL-V1");
        hash.update(&[
            F::DEGREE as u8,
            l.level,
            geometry.tree_depth,
            geometry.cap_depth,
        ]);
        hash.update(&self.source_id.to_le_bytes());
        hash.update(&l.log_rows.to_le_bytes());
        hash.update(&l.log_cols.to_le_bytes());
        hash.update(&(l.q_queries as u32).to_le_bytes());
        hash.update(&self.root);
        let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
        for &scalar in self
            .row_weights
            .iter()
            .chain(self.running_weights)
            .chain([&self.value])
            .chain(coefficients)
        {
            bytes.clear();
            scalar.write_le_bytes(&mut bytes);
            hash.update(&bytes);
        }
        tr.absorb_pcs_level_root(l.level, b"terminal-fold", &hash.finalize())?;
        Ok(tr.squeeze_query_indices(
            l.level,
            b"terminal-predecessor",
            1usize << geometry.tree_depth,
            l.q_queries,
        )?)
    }

    /// Open the predecessor tree at positions drawn after binding the vector.
    pub fn open(
        &self,
        tr: &mut Transcript512,
        coefficients: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
    ) -> Result<Q44OpeningBundle, VerifyError> {
        let geometry = self.geometry(&WireLimits::default())?;
        if tree.root() != self.root
            || tree.source_id() != self.source_id
            || tree.active_rows() != geometry.active_rows
            || tree.depth() != u32::from(geometry.tree_depth)
            || columns.len() != 1usize << geometry.tree_depth
        {
            return Err(VerifyError::HeaderMismatchWithStatement);
        }
        let queries = self.queries(tr, coefficients, geometry)?;
        let (plan, _) = geometry.layout(&queries, &WireLimits::default(), None)?;
        Ok(tree.open_q44_columns(plan, geometry.cap_depth, |_, idx| &columns[idx])?)
    }

    /// Check the running inner product and each distinct authenticated folded symbol.
    pub fn verify(
        &self,
        tr: &mut Transcript512,
        coefficients: &[F],
        opening: &Q44OpeningBundle,
    ) -> Result<(), VerifyError> {
        self.verify_with_opening(tr, coefficients, &WireLimits::default(), |g, draws| {
            Ok((
                std::borrow::Cow::Borrowed(opening),
                Q44VerificationPlan::new(g.tree_depth, g.cap_depth, draws)?,
            ))
        })
    }

    pub(crate) fn verify_with_opening<'p>(
        &self,
        tr: &mut Transcript512,
        coefficients: &[F],
        limits: &WireLimits,
        opening_after_draws: impl FnOnce(
            Q44SegmentGeometry,
            &[usize],
        ) -> Result<
            (std::borrow::Cow<'p, Q44OpeningBundle>, Q44VerificationPlan),
            VerifyError,
        >,
    ) -> Result<(), VerifyError> {
        let geometry = self.geometry(limits)?;
        let queries = self.queries(tr, coefficients, geometry)?;
        let (opening, plan) = opening_after_draws(geometry, &queries)?;
        plan.verify_segment(
            &opening,
            geometry,
            &self.root,
            limits,
            &mut Q44VerificationScratch::default(),
        )?;
        let generator = CirclePoint::subgroup_generator(u32::from(geometry.tree_depth) + 1)?;
        for (&idx, column) in plan.indices().iter().zip(&opening.opened_columns) {
            let pt = generator.mul_scalar(2 * idx as u64 + 1);
            let symbol = eval_circle_coeff_row_ext(coefficients, self.level.log_cols, pt);
            if column::fold_column(column, self.row_weights) != Some(symbol) {
                return Err(VerifyError::MalformedPayload {
                    reason: "terminal fold differs from authenticated predecessor column",
                });
            }
        }
        Ok(())
    }
}
