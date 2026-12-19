//! Recursive public Circle openings with predecessor-generator partial sumchecks.
//! The caller fixes the first root before deriving its row challenges, and
//! obtains the expected running claim independently of the opening. The
//! successor matrix reshapes the folded coefficients in row-major order.
mod algebra;
pub use algebra::row_equality;
mod codec;
pub use codec::batched::{
    batched_recursive_error, packed_ext_wire_bytes, require_batched_recursive_budget,
    validate_batched_recursive_geometry_compact, BatchedL0RecursiveClaim, BatchedL0RecursiveProof,
    BatchedL0TileClaim, RunningWeights, MAX_BATCHED_L0_TILES,
};
use codec::{segment_geometries, ProofBody};
pub use codec::{validate_recursive_geometry, validate_recursive_geometry_compact};
#[cfg(test)]
mod budget_tests;

use crate::merkle_q44::{CompactL0Layout, Q44VerificationScratch};
use crate::public_profile as profile;
use crate::terminal::{fold_column, TerminalClaim};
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

/// Physical representation of a cell in the initial committed matrix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceKind {
    M31,
    Extension,
}

/// Verifier-owned schedule, source identity and opening claim. Successors
/// always hold extension-valued cells in canonical row/limb order.
pub struct PublicRecursiveClaim<'a, F> {
    pub levels: &'a [LigeritoLevelSpec],
    pub source_ids: &'a [u32],
    pub source_kind: SourceKind,
    pub root: [u8; 64],
    pub row_weights: &'a [F],
    pub running_weights: &'a [F],
    pub value: F,
}

#[derive(Clone, Debug)]
pub struct PublicReduction<F> {
    pub successor_root: [u8; 64],
    pub predecessor_opening: Q44OpeningBundle,
    pub rounds: Vec<[F; 3]>,
}

#[derive(Clone, Debug)]
pub struct PublicRecursiveProof<F> {
    pub reductions: Vec<PublicReduction<F>>,
    pub terminal: Vec<F>,
    pub terminal_opening: Q44OpeningBundle,
}

/// A nonterminal successor whose codeword need not be retained. Commit
/// with the supplied per-column salts and source identity, then recover
/// only the columns selected after the next root barrier. The opening
/// rehashes them against this same tree before releasing any salts.
pub trait DeferredSuccessor<E> {
    fn commit(&self, source_id: u32, salts: Vec<[u8; 64]>) -> Result<SaltedMerkleTree512, E>;
    fn select(&self, indices: &[usize]) -> Result<Vec<Vec<M31>>, E>;
}

enum SuccessorColumns<'a, E> {
    Stored(Vec<Vec<M31>>),
    Deferred(Box<dyn DeferredSuccessor<E> + 'a>),
}

/// Check the combined interactive Policy 3 budget, including the enclosing
/// relation's polynomial identity of total degree `additional_degree` in F.
pub fn require_composed_recursive_budget<F: ExtensionField>(
    levels: &[LigeritoLevelSpec],
    additional_degree: u32,
) -> Result<(), VerifyError> {
    Ok(require_policy3_security(composed_recursive_error::<F>(
        levels,
        additional_degree,
    )?)?)
}

/// Upward-rounded interactive error for a full recursive opening and its
/// enclosing degree test. Independent public openings may be union-bounded
/// even when their statements depend on preceding authenticated outputs.
pub fn composed_recursive_error<F: ExtensionField>(
    levels: &[LigeritoLevelSpec],
    additional_degree: u32,
) -> Result<f64, VerifyError> {
    if !(2..=9).contains(&levels.len()) {
        return Err(invalid("invalid number of recursive levels"));
    }
    let schedule = RecursivePcsSchedule {
        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
        target_bits: 360,
        levels: levels.to_vec(),
    };
    let level_errors = schedule.soundness_error::<F>()?;
    // One random linear batch and a quadratic test per successor row bit.
    let charges: u32 = levels[1..].iter().map(|l| 1 + 2 * l.log_rows).sum();
    let reductions =
        crate::udr::field_error::<F>(f64::from(charges) + f64::from(additional_degree));
    Ok(round_error_up(level_errors + reductions))
}

use std::borrow::Cow;

struct RunningClaim<'a, F: ExtensionField> {
    root: [u8; 64],
    rows: Cow<'a, [F]>,
    weights: Cow<'a, [F]>,
    value: F,
}

impl<F: ExtensionField> RunningClaim<'_, F> {
    fn terminal(&self, level: &LigeritoLevelSpec, source_id: u32) -> TerminalClaim<'_, F> {
        TerminalClaim {
            level: level.clone(),
            source_id,
            root: self.root,
            row_weights: &self.rows,
            running_weights: &self.weights,
            value: self.value,
        }
    }

    fn symbols(&self, kind: SourceKind, opening: &Q44OpeningBundle) -> Result<Vec<F>, VerifyError> {
        opening
            .opened_columns
            .iter()
            .map(|column| {
                let symbol = match kind {
                    SourceKind::M31 if column.len() == self.rows.len() => {
                        Some(F::scale_dot_m31(&self.rows, column))
                    }
                    SourceKind::M31 => None,
                    SourceKind::Extension => fold_column(column, &self.rows),
                };
                symbol.ok_or_else(|| invalid("invalid predecessor column width"))
            })
            .collect()
    }
}

// Both parties replay the same transcript. Only the prover holds the full
// coefficient table and produces the messages that the verifier consumes.
enum RoundMessages<'a, F> {
    Prove {
        data: &'a mut Vec<F>,
        rounds: &'a mut Vec<[F; 3]>,
    },
    Verify(&'a [[F; 3]]),
}

impl<F: ExtensionField> PublicRecursiveClaim<'_, F> {
    fn source_kind_at(&self, i: usize) -> SourceKind {
        if i == 0 {
            self.source_kind
        } else {
            SourceKind::Extension
        }
    }

    fn initial(&self) -> RunningClaim<'_, F> {
        RunningClaim {
            root: self.root,
            rows: Cow::Borrowed(self.row_weights),
            weights: Cow::Borrowed(self.running_weights),
            value: self.value,
        }
    }

    fn geometry(
        &self,
        tr: &Transcript512,
        limits: &WireLimits,
    ) -> Result<Vec<Q44SegmentGeometry>, VerifyError> {
        tr.require_field::<F>()?;
        if tr
            .regime_flags()
            .is_some_and(|f| f.contains(RegimeFlags::ZK_TV0))
        {
            return Err(VerifyError::ConfidentialProfileUnavailable);
        }
        let geometry =
            segment_geometries::<F>(self.levels, self.source_ids, self.source_kind, limits)?;
        // The restored frontier and columns must fit before drawing any queries.
        for segment in &geometry {
            segment.minimum_extent(limits)?;
        }
        let a = &self.levels[0];
        if self.running_weights.len() != 1usize << a.log_cols
            || self.row_weights.len() != 1usize << a.log_rows
        {
            return Err(invalid(
                "expected weights do not match predecessor dimensions",
            ));
        }
        Ok(geometry)
    }

    fn predecessor_queries(
        &self,
        tr: &mut Transcript512,
        i: usize,
        state: &RunningClaim<'_, F>,
        successor_root: &[u8; 64],
        geom: Q44SegmentGeometry,
    ) -> Result<Vec<usize>, VerifyError> {
        let mut h = Sha512::new();
        if self.source_kind == SourceKind::Extension && self.levels.len() == 2 {
            h.update(b"OBORO-PUBLIC-INTERLEVEL-V1");
        } else {
            h.update(b"OBORO-PUBLIC-RECURSIVE-V1");
            let kind = match self.source_kind {
                SourceKind::M31 => 0,
                SourceKind::Extension => 1,
            };
            h.update(&[kind, self.levels.len() as u8, i as u8]);
        }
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
        h.update(&state.root);
        h.update(successor_root);
        let mut buf = Vec::with_capacity(4096);
        for &v in state
            .rows
            .iter()
            .chain(state.weights.iter())
            .chain([&state.value])
        {
            if buf.len() + F::WIRE_BYTES > 4096 {
                h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
                buf.clear();
            }
            v.write_le_bytes(&mut buf);
        }
        if !buf.is_empty() {
            h.update_with::<crate::merkle_q44::MerkleCompressor>(&buf);
        }
        let level = self.levels[i].level;
        tr.absorb_pcs_level_root(level, b"interlevel-successor", &h.finalize())?;
        Ok(tr.squeeze_query_indices(
            level,
            b"predecessor-symbols",
            1usize << geom.tree_depth,
            self.levels[i].q_queries,
        )?)
    }

    fn reduce(
        &self,
        tr: &mut Transcript512,
        i: usize,
        state: &mut RunningClaim<'_, F>,
        indices: &[usize],
        symbols: &[F],
        mut messages: RoundMessages<'_, F>,
    ) -> Result<(), VerifyError> {
        let pred = &self.levels[i];
        let succ = &self.levels[i + 1];
        let width = 1 << succ.log_cols;
        let depth = pred.log_cols + pred.blowup_bits;
        let (mut transcript, betas) =
            tr.begin_pcs_interlevel(pred.level, symbols, succ.log_rows)?;
        let mut running = symbols
            .iter()
            .zip(&betas)
            .fold(state.value, |s, (&v, &k)| s + v * k);
        let mut weights = match messages {
            RoundMessages::Prove { .. } => profile::timed(profile::BATCHED_WEIGHTS, || {
                algebra::batched_weights(depth, &state.weights, indices, &betas)
            })?,
            RoundMessages::Verify(_) => Vec::new(),
        };
        let mut point = Vec::with_capacity(succ.log_rows as usize);
        for j in 0..succ.log_rows as usize {
            let poly = match &mut messages {
                RoundMessages::Prove { data, .. } => profile::timed(profile::ROW_POLY, || {
                    algebra::row_round(data, &weights, width)
                }),
                RoundMessages::Verify(rounds) => rounds[j],
            };
            if poly[0] + poly[1] != running {
                return Err(VerifyError::SumcheckRoundConsistencyFailed { round: j });
            }
            let r = transcript.round(poly)?;
            running = algebra::eval_round(poly, r);
            point.push(r);
            if let RoundMessages::Prove { data, rounds } = &mut messages {
                rounds.push(poly);
                profile::timed(profile::FOLD_ROWS, || {
                    algebra::fold_rows(data, width, r);
                    algebra::fold_rows(&mut weights, width, r);
                });
            }
        }
        transcript.finish()?;
        if matches!(messages, RoundMessages::Verify(_)) {
            weights = algebra::reduced_weights(depth, &state.weights, indices, &betas, &point)?;
        }
        state.rows = Cow::Owned(algebra::row_equality(&point));
        state.weights = Cow::Owned(weights);
        state.value = running;
        Ok(())
    }

    pub fn open(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<PublicRecursiveProof<F>, VerifyError> {
        self.open_with_encoder(tr, folded, tree, columns, successor_salts, encode_rows)
    }

    /// Build successive roots from row-major folded coefficients. Supply one
    /// independent salt per successor leaf, in level order.
    pub fn open_with_encoder<E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
        encode: impl FnMut(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
    ) -> Result<PublicRecursiveProof<F>, E> {
        if columns.len() != 1usize << tree.depth() {
            return Err(invalid("inconsistent predecessor data or successor salt count").into());
        }
        self.open_selected_with_encoder(
            tr,
            folded,
            tree,
            |indices| Ok(indices.iter().map(|&i| columns[i].clone()).collect()),
            successor_salts,
            encode,
        )
    }

    /// As [`Self::open_with_encoder`] for a prover that holds the source tree
    /// without its codeword. `select` returns the source columns at the opened
    /// indices, in the given order, once those are fixed. The tree rehashes each
    /// against its registered leaf before any opening is released.
    pub fn open_selected_with_encoder<E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        select: impl FnMut(&[usize]) -> Result<Vec<Vec<M31>>, E>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        encode: impl FnMut(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
    ) -> Result<PublicRecursiveProof<F>, E> {
        self.open_selected_with_sources(
            tr,
            folded,
            tree,
            select,
            successor_salts,
            encode,
            |_, _| Ok(None),
        )
    }

    /// As [`Self::open_selected_with_encoder`] with optional on-demand
    /// columns for nonterminal successors. A source must own a snapshot of
    /// the pre-reduction coefficients. `None` uses the ordinary full encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn open_selected_with_sources<'a, E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        mut select: impl FnMut(&[usize]) -> Result<Vec<Vec<M31>>, E>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        mut encode: impl FnMut(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
        mut defer: impl FnMut(
            &LigeritoLevelSpec,
            &[F],
        ) -> Result<Option<Box<dyn DeferredSuccessor<E> + 'a>>, E>,
    ) -> Result<PublicRecursiveProof<F>, E> {
        let mut pending = oboro_core::Redacted::new(successor_salts);
        let successor_salts = pending.expose_secret_mut();
        let geometry = self.geometry(tr, &WireLimits::default())?;
        let first = geometry[0];
        if tree.root() != self.root
            || tree.source_id() != first.source_id
            || tree.depth() != u32::from(first.tree_depth)
            || tree.active_rows() != first.active_rows
            || folded.len() != self.running_weights.len()
            || successor_salts.len() != geometry.len() - 1
            || successor_salts
                .iter()
                .zip(&geometry[1..])
                .any(|(s, g)| s.len() != 1usize << g.tree_depth)
        {
            return Err(invalid("inconsistent predecessor data or successor salt count").into());
        }
        let mut state = self.initial();
        let mut data = folded.to_vec();
        let mut reductions = Vec::with_capacity(successor_salts.len());
        let mut successor: Option<(SaltedMerkleTree512, SuccessorColumns<'a, E>)> = None;
        for (i, salts) in successor_salts.iter_mut().enumerate() {
            let g0 = geometry[i];
            let g1 = geometry[i + 1];
            let level = &self.levels[i + 1];
            let commit = profile::start();
            let deferred = if i + 2 < geometry.len() {
                defer(level, &data)?
            } else {
                None
            };
            let (next, next_columns) = if let Some(source) = deferred {
                let tree = source.commit(g1.source_id, core::mem::take(salts))?;
                if tree.source_id() != g1.source_id
                    || tree.depth() != u32::from(g1.tree_depth)
                    || tree.active_rows() != g1.active_rows
                {
                    return Err(invalid("incorrect successor commitment geometry").into());
                }
                (tree, SuccessorColumns::Deferred(source))
            } else {
                let columns = encode(u32::from(g1.tree_depth), 1 << level.log_cols, &data)?;
                if columns.len() != 1usize << g1.tree_depth
                    || columns.iter().any(|c| c.len() != g1.active_rows as usize)
                {
                    return Err(invalid("successor encoder returned incorrect dimensions").into());
                }
                let tree =
                    SaltedMerkleTree512::build(g1.source_id, &columns, core::mem::take(salts))
                        .map_err(VerifyError::from)?;
                (tree, SuccessorColumns::Stored(columns))
            };
            let root = next.root();
            profile::add(profile::COMMIT_SUCCESSOR, commit);
            let challenge = profile::start();
            let draws = self.predecessor_queries(tr, i, &state, &root, g0)?;
            let (plan, _) = g0.layout(&draws, &WireLimits::default(), None)?;
            let indices = plan.indices().to_vec();
            profile::add(profile::DRAW_COLUMNS, challenge);
            let opened = profile::start();
            let selected_opening = |prev: &SaltedMerkleTree512, plan, selected: Vec<Vec<M31>>| {
                if selected.len() != indices.len() {
                    return Err(invalid("source returned an incorrect column count"));
                }
                prev.open_q44_columns(plan, g0.cap_depth, |rank, _| &selected[rank])
                    .map_err(VerifyError::from)
            };
            let opening = match &successor {
                Some((prev, SuccessorColumns::Stored(columns))) => prev
                    .open_q44_columns(plan, g0.cap_depth, |_, idx| &columns[idx])
                    .map_err(VerifyError::from)?,
                Some((prev, SuccessorColumns::Deferred(source))) => {
                    selected_opening(prev, plan, source.select(&indices)?)?
                }
                None => selected_opening(
                    tree,
                    plan,
                    profile::timed(profile::FETCH_BASE, || select(&indices))?,
                )?,
            };
            profile::add(profile::OPEN_PREDECESSOR, opened);
            let symbols = profile::timed(profile::SYMBOLS, || {
                state.symbols(self.source_kind_at(i), &opening)
            })?;
            let reduction = profile::start();
            let mut rounds = Vec::new();
            self.reduce(
                tr,
                i,
                &mut state,
                &indices,
                &symbols,
                RoundMessages::Prove {
                    data: &mut data,
                    rounds: &mut rounds,
                },
            )?;
            profile::add(profile::REDUCE, reduction);
            state.root = root;
            reductions.push(PublicReduction {
                successor_root: root,
                predecessor_opening: opening,
                rounds,
            });
            successor = Some((next, next_columns));
        }
        let Some((last_tree, SuccessorColumns::Stored(last_cols))) = successor else {
            return Err(invalid("missing terminal successor columns").into());
        };
        let last = reductions.len();
        let started = profile::start();
        let terminal_opening = state
            .terminal(&self.levels[last], self.source_ids[last])
            .open(tr, &data, &last_tree, &last_cols)?;
        profile::add(profile::LAST, started);
        Ok(PublicRecursiveProof {
            reductions,
            terminal: data,
            terminal_opening,
        })
    }

    pub fn verify(
        &self,
        tr: &mut Transcript512,
        proof: &PublicRecursiveProof<F>,
    ) -> Result<(), VerifyError> {
        self.verify_chain(
            tr,
            proof.reductions.iter().map(|r| {
                (
                    &r.successor_root,
                    &r.predecessor_opening,
                    r.rounds.as_slice(),
                )
            }),
            &proof.terminal,
            &proof.terminal_opening,
        )
    }

    fn verify_chain<'p>(
        &self,
        tr: &mut Transcript512,
        reductions: impl ExactSizeIterator<Item = (&'p [u8; 64], &'p Q44OpeningBundle, &'p [[F; 3]])>,
        terminal: &[F],
        terminal_opening: &Q44OpeningBundle,
    ) -> Result<(), VerifyError>
    where
        F: 'p,
    {
        if reductions.len() >= 9 || Some(self.levels.len()) != reductions.len().checked_add(1) {
            return Err(invalid("recursive proof dimensions differ from schedule"));
        }
        let source = ProofBody::Typed {
            reductions: reductions.collect(),
            terminal,
            terminal_opening,
        };
        self.replay(tr, source, &WireLimits::default())
    }

    /// Authenticate a compact lossless recursive proof body against this claim.
    ///
    /// `l0_layout` may be supplied only for public `SourceKind::M31` sources;
    /// `ZK_TV0` transcripts are rejected fail-closed before decoding.
    pub fn verify_encoded_compact(
        &self,
        tr: &mut Transcript512,
        bytes: &[u8],
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<(), VerifyError> {
        if l0_layout.is_some() && self.source_kind != SourceKind::M31 {
            return Err(invalid(
                "compact L0 zero-row omission requires public M31 source",
            ));
        }
        codec::check_size(bytes.len() as u64, limits)?;
        self.replay(
            tr,
            ProofBody::EncodedCompact {
                cur: oboro_core::wire::WireCursor::new(bytes),
                l0_layout,
            },
            limits,
        )
    }

    /// Authenticate a complete recursive proof body against this claim. The
    /// enclosing protocol supplies its version and independent public inputs.
    pub fn verify_encoded(
        &self,
        tr: &mut Transcript512,
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<(), VerifyError> {
        codec::check_size(bytes.len() as u64, limits)?;
        self.replay(
            tr,
            ProofBody::Encoded(oboro_core::wire::WireCursor::new(bytes)),
            limits,
        )
    }

    fn replay(
        &self,
        tr: &mut Transcript512,
        mut body: ProofBody<'_, F>,
        limits: &WireLimits,
    ) -> Result<(), VerifyError> {
        let geometry = self.geometry(tr, limits)?;
        let last = geometry.len() - 1;
        body.validate_typed_dimensions(self.levels)?;
        let mut state = self.initial();
        let mut scratch = Q44VerificationScratch::default();
        for (i, &g) in geometry[..last].iter().enumerate() {
            let root = body.root(i)?;
            let draws = self.predecessor_queries(tr, i, &state, &root, g)?;
            let (opening, plan) = body.opening(i, g, &draws, limits)?;
            plan.verify_segment(&opening, g, &state.root, limits, &mut scratch)?;
            let symbols = state.symbols(self.source_kind_at(i), &opening)?;
            let rounds = body.rounds(i, self.levels[i + 1].log_rows as usize)?;
            self.reduce(
                tr,
                i,
                &mut state,
                plan.indices(),
                &symbols,
                RoundMessages::Verify(&rounds),
            )?;
            state.root = root;
        }
        let coefficients = body.terminal(1usize << self.levels[last].log_cols)?;
        state
            .terminal(&self.levels[last], self.source_ids[last])
            .verify_with_opening(tr, &coefficients, limits, |g, draws| {
                body.opening(last, g, draws, limits)
            })?;
        body.finish()
    }
}

fn encode_rows<F: ExtensionField>(
    log_domain: u32,
    width: usize,
    data: &[F],
) -> Result<Vec<Vec<M31>>, VerifyError> {
    let fft = CircleFftPlan::cached(log_domain)?;
    let n = fft.domain_size();
    let num_rows = data.len() / width;
    let physical_rows = num_rows * F::DEGREE;
    let degree = F::DEGREE;
    let workers = if cfg!(miri) || n < 256 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |w| w.get())
            .min(16)
    };
    if workers <= 1 || num_rows < 2 {
        let mut columns: Vec<_> = (0..n).map(|_| Vec::with_capacity(physical_rows)).collect();
        let max_batch = (16 * 1024 * 1024 / (n * F::WIRE_BYTES).max(1)).clamp(1, 8);
        let batch_rows = num_rows.min(max_batch);
        let mut evals = vec![F::ZERO; batch_rows * n];
        let mut limbs = [M31::ZERO; 16];
        for chunk in data.chunks(batch_rows * width) {
            let rows_in_batch = chunk.len() / width;
            for (r, row) in chunk.chunks_exact(width).enumerate() {
                fft.forward_eval_ext(row, &mut evals[r * n..(r + 1) * n])?;
            }
            for (col_idx, col) in columns.iter_mut().enumerate() {
                for r in 0..rows_in_batch {
                    evals[r * n + col_idx].write_m31_limbs(&mut limbs[..degree]);
                    col.extend_from_slice(&limbs[..degree]);
                }
            }
        }
        return Ok(columns);
    }

    let mut columns: Vec<_> = (0..n).map(|_| Vec::with_capacity(physical_rows)).collect();
    let max_batch = (64 * 1024 * 1024 / (n * F::WIRE_BYTES).max(1)).clamp(1, 32);
    let batch_rows = num_rows.min(max_batch);
    let mut evals = vec![F::ZERO; batch_rows * n];
    for chunk in data.chunks(batch_rows * width) {
        let rows_in_batch = chunk.len() / width;
        let eval_slice = &mut evals[..rows_in_batch * n];
        let fft_workers = workers.min(rows_in_batch);
        if fft_workers <= 1 {
            for (r, row) in chunk.chunks_exact(width).enumerate() {
                fft.forward_eval_ext(row, &mut eval_slice[r * n..(r + 1) * n])?;
            }
        } else {
            let rpw = rows_in_batch.div_ceil(fft_workers);
            let fft_ref = &fft;
            std::thread::scope(|scope| {
                let handles: Vec<_> = chunk
                    .chunks(rpw * width)
                    .zip(eval_slice.chunks_mut(rpw * n))
                    .map(|(in_c, out_c)| {
                        scope.spawn(move || -> Result<(), VerifyError> {
                            for (r, row) in in_c.chunks_exact(width).enumerate() {
                                fft_ref.forward_eval_ext(row, &mut out_c[r * n..(r + 1) * n])?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for h in handles {
                    h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                }
                Ok::<(), VerifyError>(())
            })?;
        }
        let col_workers = workers.min((n / 256).max(1));
        let cpw = n.div_ceil(col_workers);
        let eval_ref: &[F] = eval_slice;
        std::thread::scope(|scope| {
            for (ci, col_chunk) in columns.chunks_mut(cpw).enumerate() {
                let c0 = ci * cpw;
                scope.spawn(move || {
                    let mut limbs = [M31::ZERO; 16];
                    for (off, col) in col_chunk.iter_mut().enumerate() {
                        let col_idx = c0 + off;
                        for r in 0..rows_in_batch {
                            eval_ref[r * n + col_idx].write_m31_limbs(&mut limbs[..degree]);
                            col.extend_from_slice(&limbs[..degree]);
                        }
                    }
                });
            }
        });
    }
    Ok(columns)
}

impl<F: ExtensionField> PublicInterlevelClaim<'_, F> {
    fn recursive(&self) -> PublicRecursiveClaim<'_, F> {
        PublicRecursiveClaim {
            levels: &self.levels,
            source_ids: &self.source_ids,
            source_kind: SourceKind::Extension,
            root: self.root,
            row_weights: self.row_weights,
            running_weights: self.running_weights,
            value: self.value,
        }
    }
    pub fn open(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<[u8; 64]>,
    ) -> Result<PublicInterlevelProof<F>, VerifyError> {
        self.open_with_encoder(tr, folded, tree, columns, successor_salts, encode_rows)
    }
    pub fn open_with_encoder<E: From<VerifyError>>(
        &self,
        tr: &mut Transcript512,
        folded: &[F],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<[u8; 64]>,
        encode: impl FnOnce(u32, usize, &[F]) -> Result<Vec<Vec<M31>>, E>,
    ) -> Result<PublicInterlevelProof<F>, E> {
        let mut encode = Some(encode);
        let mut proof = self.recursive().open_with_encoder(
            tr,
            folded,
            tree,
            columns,
            vec![successor_salts],
            |log, width, data| encode.take().expect("single successor")(log, width, data),
        )?;
        let r = proof.reductions.pop().expect("single reduction");
        Ok(PublicInterlevelProof {
            successor_root: r.successor_root,
            predecessor_opening: r.predecessor_opening,
            rounds: r.rounds,
            terminal: proof.terminal,
            terminal_opening: proof.terminal_opening,
        })
    }
    pub fn verify(
        &self,
        tr: &mut Transcript512,
        proof: &PublicInterlevelProof<F>,
    ) -> Result<(), VerifyError> {
        self.recursive().verify_chain(
            tr,
            std::iter::once((
                &proof.successor_root,
                &proof.predecessor_opening,
                proof.rounds.as_slice(),
            )),
            &proof.terminal,
            &proof.terminal_opening,
        )
    }
}
