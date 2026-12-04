//! Two-level public opening with a predecessor-generator partial sumcheck.
//! The caller fixes the first root before deriving its row challenges, and
//! obtains the expected running claim independently of the opening. The
//! successor matrix reshapes the folded coefficients in row-major order.
mod algebra;
#[cfg(test)]
mod budget_tests;

use crate::merkle_q44::{Q44VerificationPlan, Q44VerificationScratch};
use crate::terminal::{append_scalar, fold_column, TerminalClaim};
use crate::udr::{require_policy3_security, PcsSoundnessRegime};
use crate::wire::{VerifyError, MAX_OPENINGS};
use crate::{
    CircleFftPlan, LigeritoLevelSpec, Q44OpeningBundle, Q44SegmentGeometry, RecursivePcsSchedule,
    SaltedMerkleTree512,
};
use oboro_core::transcript::round_error_up;
use oboro_core::{ExtensionField, RegimeFlags, Sha512, Transcript512, WireLimits, M31};

/// Expected predecessor identity and reduced inner product from the enclosing protocol.
/// The row weights are the equality table at post-commitment row challenges.
pub struct PublicInterlevelClaim<'a, F> {
    pub levels: [LigeritoLevelSpec; 2],
    pub source_ids: [u32; 2],
    pub root: [u8; 64],
    pub row_weights: &'a [F],
    pub running_weights: &'a [F],
    pub value: F,
}

/// Public messages, including Q44 openings in sorted distinct position order.
#[derive(Clone, Debug)]
pub struct PublicInterlevelProof<F> {
    pub successor_root: [u8; 64],
    pub predecessor_opening: Q44OpeningBundle,
    pub rounds: Vec<[F; 3]>,
    pub terminal: Vec<F>,
    pub terminal_opening: Q44OpeningBundle,
}

fn invalid(reason: &'static str) -> VerifyError {
    VerifyError::MalformedPayload { reason }
}

impl<F: ExtensionField> PublicInterlevelClaim<'_, F> {
    fn geometry(&self, tr: &Transcript512) -> Result<[Q44SegmentGeometry; 2], VerifyError> {
        tr.require_field::<F>()?;
        if tr
            .regime_flags()
            .is_some_and(|f| f.contains(RegimeFlags::ZK_TV0))
        {
            return Err(VerifyError::ConfidentialProfileUnavailable);
        }
        let [a, b] = &self.levels;
        let schedule = RecursivePcsSchedule {
            regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
            target_bits: 360,
            levels: self.levels.to_vec(),
        };
        let level_errors = schedule.soundness_error::<F>()?;
        // One independent linear batch and one degree-two test per successor row bit.
        let reduction = crate::udr::field_error::<F>(f64::from(1 + 2 * b.log_rows));
        require_policy3_security(round_error_up(level_errors + reduction))?;
        let limits = WireLimits::default();
        let geometry = |level: &LigeritoLevelSpec, source_id| {
            let rows = (1usize << level.log_rows)
                .checked_mul(F::DEGREE)
                .filter(|&n| n <= limits.max_active_rows as usize)
                .ok_or_else(|| invalid("too many extension row limbs"))?;
            if level.q_queries > MAX_OPENINGS {
                return Err(invalid("too many PCS queries"));
            }
            Ok(Q44SegmentGeometry {
                source_id,
                active_rows: rows as u32,
                tree_depth: (level.log_cols + level.blowup_bits) as u8,
                cap_depth: level.cap_depth as u8,
            })
        };
        if self.running_weights.len() != 1usize << a.log_cols
            || self.row_weights.len() != 1usize << a.log_rows
        {
            return Err(invalid(
                "expected weights do not match predecessor dimensions",
            ));
        }
        Ok([
            geometry(a, self.source_ids[0])?,
            geometry(b, self.source_ids[1])?,
        ])
    }

    fn predecessor_queries(
        &self,
        tr: &mut Transcript512,
        successor_root: &[u8; 64],
        geom: Q44SegmentGeometry,
    ) -> Result<Vec<usize>, VerifyError> {
        let mut h = Sha512::new();
        h.update(b"OBORO-PUBLIC-INTERLEVEL-V1");
        h.update(&[F::DEGREE as u8]);
        for (l, id) in self.levels.iter().zip(self.source_ids) {
            h.update(&id.to_le_bytes());
            h.update(&[
                l.level,
                l.log_rows as u8,
                l.log_cols as u8,
                l.blowup_bits as u8,
                l.cap_depth as u8,
            ]);
            h.update(&(l.q_queries as u32).to_le_bytes());
        }
        h.update(&self.root);
        h.update(successor_root);
        let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
        for &v in self
            .row_weights
            .iter()
            .chain(self.running_weights)
            .chain([&self.value])
        {
            bytes.clear();
            v.write_le_bytes(&mut bytes);
            h.update(&bytes);
        }
        tr.absorb_pcs_level_root(0, b"interlevel-successor", &h.finalize())?;
        Ok(tr.squeeze_query_indices(
            0,
            b"predecessor-symbols",
            1usize << geom.tree_depth,
            self.levels[0].q_queries,
        )?)
    }

    fn symbols(&self, opening: &Q44OpeningBundle) -> Result<Vec<F>, VerifyError> {
        opening
            .opened_columns
            .iter()
            .map(|column| {
                fold_column(column, self.row_weights)
                    .ok_or_else(|| invalid("invalid predecessor tower limbs"))
            })
            .collect()
    }

    fn terminal<'a>(
        &self,
        root: [u8; 64],
        row_weights: &'a [F],
        running_weights: &'a [F],
        value: F,
    ) -> TerminalClaim<'a, F> {
        TerminalClaim {
            level: self.levels[1].clone(),
            source_id: self.source_ids[1],
            root,
            row_weights,
            running_weights,
            value,
        }
    }

    /// Build the successor commitment from the first folded row. The caller
    /// provides fresh independent 64-byte CSPRNG salts for all successor leaves.
    pub fn open(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<[u8; 64]>,
    ) -> Result<PublicInterlevelProof<F>, VerifyError> {
        self.open_with_encoder(
            tr,
            folded,
            tree,
            columns,
            successor_salts,
            |log_domain, width, data| {
                let fft = CircleFftPlan::new(log_domain)?;
                let n = fft.domain_size();
                let physical_rows = data.len() / width * F::DEGREE;
                let mut columns: Vec<_> =
                    (0..n).map(|_| Vec::with_capacity(physical_rows)).collect();
                let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
                let mut evals = vec![F::ZERO; n];
                for row in data.chunks_exact(width) {
                    fft.forward_eval_ext(row, &mut evals)?;
                    for (&v, col) in evals.iter().zip(&mut columns) {
                        append_scalar(col, v, &mut bytes);
                    }
                }
                Ok(columns)
            },
        )
    }

    /// Use a supplied row encoder for the successor commitment. It receives
    /// the log domain size, row width and row-major coefficient matrix, and
    /// returns Q44 columns of consecutive tower limbs.
    pub fn open_with_encoder<E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<[u8; 64]>,
        encode: impl FnOnce(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
    ) -> Result<PublicInterlevelProof<F>, E> {
        let [g0, g1] = self.geometry(tr)?;
        let b = &self.levels[1];
        let n = 1usize << g1.tree_depth;
        let width = 1usize << b.log_cols;
        if columns.len() != 1usize << g0.tree_depth
            || tree.root() != self.root
            || tree.source_id() != g0.source_id
            || tree.depth() != u32::from(g0.tree_depth)
            || tree.active_rows() != g0.active_rows
            || successor_salts.len() != n
            || folded.len() != self.running_weights.len()
        {
            return Err(invalid("inconsistent predecessor data or successor salt count").into());
        }
        let successor_columns = encode(u32::from(g1.tree_depth), width, folded)?;
        if successor_columns.len() != n
            || successor_columns
                .iter()
                .any(|c| c.len() != g1.active_rows as usize)
        {
            return Err(invalid("successor encoder returned incorrect dimensions").into());
        }
        let next = SaltedMerkleTree512::build(g1.source_id, &successor_columns, successor_salts)
            .map_err(VerifyError::from)?;
        Ok(self.prove_reduction(tr, folded, tree, columns, next, successor_columns)?)
    }

    fn prove_reduction(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        next: SaltedMerkleTree512,
        successor_columns: Vec<Vec<M31>>,
    ) -> Result<PublicInterlevelProof<F>, VerifyError> {
        let g0 = Q44SegmentGeometry {
            source_id: tree.source_id(),
            tree_depth: tree.depth() as u8,
            active_rows: tree.active_rows(),
            cap_depth: self.levels[0].cap_depth as u8,
        };
        let b = &self.levels[1];
        let width = 1usize << b.log_cols;
        let root = next.root();
        let draws = self.predecessor_queries(tr, &root, g0)?;
        let (plan, _) = g0.layout(&draws, &WireLimits::default(), None)?;
        let indices = plan.indices().to_vec();
        let opening = tree.open_q44_columns(plan, g0.cap_depth, |_, idx| &columns[idx])?;
        let symbols = self.symbols(&opening)?;
        let (mut transcript, betas) = tr.begin_pcs_interlevel(0, &symbols, b.log_rows)?;
        let mut weights = algebra::batched_weights(
            u32::from(g0.tree_depth),
            self.running_weights,
            &indices,
            &betas,
        )?;
        let mut running = symbols
            .iter()
            .zip(&betas)
            .fold(self.value, |s, (&v, &k)| s + v * k);
        let mut data = folded.to_vec();
        let mut point = Vec::new();
        let mut rounds = Vec::new();
        for i in 0..b.log_rows {
            let polys = algebra::row_round(&data, &weights, width);
            if polys[0] + polys[1] != running {
                return Err(VerifyError::SumcheckRoundConsistencyFailed { round: i as usize });
            }
            let r = transcript.round(polys)?;
            running = algebra::eval_round(polys, r);
            algebra::fold_rows(&mut data, width, r);
            algebra::fold_rows(&mut weights, width, r);
            rounds.push(polys);
            point.push(r);
        }
        transcript.finish()?;
        let rows = algebra::row_equality(&point);
        let terminal_opening = self.terminal(root, &rows, &weights, running).open(
            tr,
            &data,
            &next,
            &successor_columns,
        )?;
        Ok(PublicInterlevelProof {
            successor_root: root,
            predecessor_opening: opening,
            rounds,
            terminal: data,
            terminal_opening,
        })
    }

    /// Authenticate both roots and replay every degree-two message. The proof
    /// supplies neither indices nor row challenges.
    pub fn verify(
        &self,
        tr: &mut Transcript512,
        proof: &PublicInterlevelProof<F>,
    ) -> Result<(), VerifyError> {
        let [g0, _] = self.geometry(tr)?;
        let b = &self.levels[1];
        if proof.rounds.len() != b.log_rows as usize || proof.terminal.len() != 1usize << b.log_cols
        {
            return Err(invalid("interlevel proof dimensions differ from schedule"));
        }
        let draws = self.predecessor_queries(tr, &proof.successor_root, g0)?;
        let plan = Q44VerificationPlan::new(g0.tree_depth, g0.cap_depth, &draws)?;
        plan.verify_segment(
            &proof.predecessor_opening,
            g0,
            &self.root,
            &WireLimits::default(),
            &mut Q44VerificationScratch::default(),
        )?;
        let symbols = self.symbols(&proof.predecessor_opening)?;
        let (mut transcript, betas) = tr.begin_pcs_interlevel(0, &symbols, b.log_rows)?;
        let mut running = symbols
            .iter()
            .zip(&betas)
            .fold(self.value, |s, (&v, &k)| s + v * k);
        let mut point = Vec::new();
        for (i, &poly) in proof.rounds.iter().enumerate() {
            if poly[0] + poly[1] != running {
                return Err(VerifyError::SumcheckRoundConsistencyFailed { round: i });
            }
            let r = transcript.round(poly)?;
            running = algebra::eval_round(poly, r);
            point.push(r);
        }
        transcript.finish()?;
        let weights = algebra::reduced_weights(
            u32::from(g0.tree_depth),
            self.running_weights,
            plan.indices(),
            &betas,
            &point,
        )?;
        self.terminal(
            proof.successor_root,
            &algebra::row_equality(&point),
            &weights,
            running,
        )
        .verify(tr, &proof.terminal, &proof.terminal_opening)
    }
}
