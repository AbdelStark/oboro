//! RFC-0015 Stage A and RFC-0017 lockstep window reduction.
//! One linear transcript, one weight claim, one stacked witness claim.

use super::cell::{
    invalid, CarryCollapseWitness, CarryRegime, RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};
use super::product::ProductEvaluator;
use super::range::{Lookup, RangeTree};
use super::sumcheck::*;
use crate::IrError;
use oboro_core::{ChallengePhase, Ext16M31 as F, Sha512, Transcript512, M31};

/// One device-resident public cubic sumcheck. Rust retains the only transcript.
pub trait UnifiedEvaluator {
    fn v_l(&self) -> F;
    /// Base, ge, co, cc and oo contributions at 0, 2 and 3.
    fn round(&mut self) -> Result<[[F; 3]; 5], IrError>;
    fn fold(&mut self, r: F) -> Result<(), IrError>;
    fn terminal(&mut self) -> Result<CellMleEvals, IrError>;
}

/// Equal-height windows sharing every fold coordinate. The retained
/// batched witness is consumed once by the stacked PCS opening.
pub trait QuadEvaluator {
    fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, IrError>;
    fn terminals(&mut self, last: F) -> Result<Vec<F>, IrError>;
    fn combine(&mut self, weights: &[F]) -> Result<Vec<F>, IrError>;
}

pub trait RoundingProver {
    /// Evaluate [point][column] in one read of the witness. The last
    /// column is the virtual G_top, needed at the range16 point only.
    fn evaluate_m31_columns(
        &self,
        _columns: &[&[M31]],
        _points: &[&[F]],
    ) -> Result<Option<Vec<Vec<F>>>, IrError> {
        Ok(None)
    }

    /// Only the checked live prefix is supplied. The remaining queries up to
    /// `padded_len` are zero. Absence before the first message selects the host.
    fn product(
        &self,
        _queries: &[M31],
        _padded_len: usize,
        _alpha: F,
    ) -> Result<Option<Box<dyn ProductEvaluator + '_>>, IrError> {
        Ok(None)
    }

    fn quad(
        &self,
        _windows: &[CarryCollapseWitness],
        _points: &[RoundingPoints],
        _col_powers: &[F],
        _eta16: F,
        _eta14: F,
    ) -> Result<Option<Box<dyn QuadEvaluator + '_>>, IrError> {
        Ok(None)
    }

    /// Only absence before the first message permits the host algorithm.
    fn unified(
        &self,
        _witness: &CarryCollapseWitness,
        _r: &[F],
        _tau: &[F],
        _z_pows: &[F],
        _linear: &[F],
        _bias: F,
    ) -> Result<Option<Box<dyn UnifiedEvaluator + '_>>, IrError> {
        Ok(None)
    }

    /// Return the unweighted fraction tree and LSB-first leaf point.
    fn prove_range(
        &self,
        tr: &mut Transcript512,
        label: &[u8],
        queries: &[M31],
        live_len: usize,
        alpha: F,
    ) -> Result<(RangeLookupGkrProof, Vec<F>), IrError>;
}

/// Parallel host reference. Padding after `live_len` consists of zero queries.
pub struct HostRoundingProver;

impl RoundingProver for HostRoundingProver {
    fn prove_range(
        &self,
        tr: &mut Transcript512,
        label: &[u8],
        queries: &[M31],
        live_len: usize,
        alpha: F,
    ) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
        if live_len == 0
            || live_len > queries.len()
            || queries.len() > super::cell::MAX_LOOKUP_PARTITION_SIZE
            || queries[live_len..].iter().any(|&v| v != M31::ZERO)
        {
            return Err(invalid("invalid padded range queries"));
        }
        prove_fraction_tree_padded(tr, label, queries, live_len, alpha)
    }
}

/// Maximum number of lookup partitions in one public projection opening.
pub const MAX_ROUNDING_WINDOWS: usize = 128;

/// Ordered algebraic records. The public statement fixes each window's dimensions.
pub struct WindowedRoundingProof<R = RangeLookupGkrProof> {
    pub windows: Vec<SuccinctRoundingProof<R>>,
    pub weight_values: Vec<F>,
}

/// Powers of lambda combine the weight columns. Powers of gamma combine
/// the stacked witness rows at the shared low coordinates of `claim.r_pcs`.
#[derive(Debug, PartialEq, Eq)]
pub struct WindowedRoundingOpening {
    pub claim: SuccinctRoundingOpeningClaim,
    pub lambda: F,
    pub gamma: F,
}

struct Geometry {
    live: usize,
    k: usize,
    regime: CarryRegime,
    depth: usize,
    limbs: usize,
    root: [u8; 64],
    mu: [u8; 64],
}

struct Challenges {
    alpha_16: F,
    alpha_14: F,
    r_idx: Vec<F>,
    z: F,
}

fn begin(tr: &mut Transcript512, windows: &[Geometry]) -> Result<Challenges, IrError> {
    tr.require_field::<F>()?;
    let count = windows.len();
    if !(1..=MAX_ROUNDING_WINDOWS).contains(&count) {
        return Err(invalid("invalid rounding window count"));
    }
    let mut mu = Sha512::new();
    if count > 1 {
        tr.absorb_u64(b"rfc0017-windows", count as u64)?;
        mu.update(b"OBORO-RFC0017-mu-stack");
        mu.update(&(count as u32).to_le_bytes());
    }
    let mut n = 0;
    for w in windows {
        if w.root != windows[0].root || w.k != windows[0].k {
            return Err(invalid("inconsistent window root or contraction width"));
        }
        w.regime.check_span(w.k)?;
        w.regime.lookup_lengths(w.live, w.depth, w.limbs)?;
        n = n.max(w.live.next_power_of_two().ilog2() as usize);
        absorb_rounding_geometry(tr, w.live, w.k, w.regime, w.depth, w.limbs)?;
        if count > 1 {
            mu.update(&w.mu);
        }
    }
    tr.absorb_phase1_root(b"rounding-witness-root", &windows[0].root)?;
    let root = if count == 1 {
        windows[0].mu
    } else {
        mu.finalize()
    };
    tr.begin_lookup_phase(&root, 0)?;

    let alpha_16 = tr.squeeze_lookup_challenge(b"rfc0015-alpha-16")?;
    reject_table_pole(alpha_16, RANGE16_TABLE_LEN)?;
    let alpha_14 = tr.squeeze_lookup_challenge(b"rfc0015-alpha-14")?;
    reject_table_pole(alpha_14, RANGE14_TABLE_LEN)?;
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")?);
    }
    let z = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")?;
    Ok(Challenges {
        alpha_16,
        alpha_14,
        r_idx,
        z,
    })
}

/// Row coordinates from the unified, range16 and optional range14 descents.
pub struct RoundingPoints {
    pub s: Vec<F>,
    pub lut16: Vec<F>,
    pub lut14: Option<Vec<F>>,
}

struct Combiners {
    eta_col: F,
    eta_16: F,
    eta_14: F,
    lambda: F,
}

fn bind_columns<R>(
    tr: &mut Transcript512,
    proofs: &[SuccinctRoundingProof<R>],
) -> Result<Combiners, IrError> {
    let count = proofs
        .iter()
        .map(|p| p.col_evals_at_s.len() + p.col_evals_at_lut16.len() + p.col_evals_at_lut14.len())
        .sum();
    tr.begin_typed_claim_batch::<F>(count)?;
    for p in proofs {
        for &v in &p.col_evals_at_s {
            tr.absorb_virtual_claim(b"rfc0015-col-at-s", v)?;
        }
        for &v in &p.col_evals_at_lut16 {
            tr.absorb_virtual_claim(b"rfc0015-col-at-lut16", v)?;
        }
        for &v in &p.col_evals_at_lut14 {
            tr.absorb_virtual_claim(b"rfc0015-col-at-lut14", v)?;
        }
    }
    let eta_col = tr.squeeze_batch_rlc_challenge(b"rfc0015-col-rlc")?;
    let eta_16 = tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-point-16-rlc")?;
    let eta_14 = if proofs.iter().any(|p| p.range14_gkr.is_some()) {
        tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-point-14-rlc")?
    } else {
        F::ZERO
    };
    let lambda = if proofs.len() > 1 {
        tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0017-weight-rlc")?
    } else {
        F::ONE
    };
    Ok(Combiners {
        eta_col,
        eta_16,
        eta_14,
        lambda,
    })
}

fn finish(
    tr: &mut Transcript512,
    ch: Challenges,
    c: Combiners,
    r_pcs: Vec<F>,
    values: &[F],
) -> Result<WindowedRoundingOpening, IrError> {
    let gamma = if values.len() > 1 {
        tr.absorb_bytes(
            b"rfc0017-witness-claims",
            &scalars_bytes(values.iter().copied()),
        )?;
        tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0017-witness-rlc")?
    } else {
        F::ONE
    };
    let value = F::dot(values, &powers(gamma, values.len()));
    let claim = SuccinctRoundingOpeningClaim {
        r_idx: ch.r_idx,
        z: ch.z,
        r_pcs,
        eta_col: c.eta_col,
        value,
    };
    Ok(WindowedRoundingOpening {
        claim,
        lambda: c.lambda,
        gamma,
    })
}

/// Proves the complete RFC-0015 succinct rounding argument over a statement-bound linear
/// `Transcript512` (which MUST already have absorbed the wire header and any Phase-1 weight
/// roots, context digests, and served-output digests before calling this function).
///
/// The caller supplies `wit_root` (committed over `witness.committed_columns()`), and a
/// closure `compute_v_w(r_idx, z)` returning the weight-side claim `V_W = sum_{p,o} eq(r_idx) C(z)`
/// once `(r_idx, z)` are squeezed after all Phase-1 and Phase-2 root barriers.
///
/// Leaves `transcript` in `IopAndMasking`, ready for the witness Circle-Ligerito opening.
pub fn prove_succinct_bf16_rounding(
    transcript: &mut Transcript512,
    witness: &CarryCollapseWitness,
    oracle: &dyn RoundingOutputOracle,
    wit_root: [u8; 64],
    compute_v_w: impl FnOnce(&[F], F) -> Result<F, IrError>,
) -> Result<(F, SuccinctRoundingProof, SuccinctRoundingOpeningClaim), IrError> {
    if oracle.padded_rows() != witness.padded_rows || oracle.u_limbs() != witness.u_limbs {
        return Err(invalid("witness and oracle geometry mismatch"));
    }
    let (mut batch, opening, _) = prove_windowed_bf16_rounding(
        transcript,
        std::slice::from_ref(witness),
        wit_root,
        0,
        &HostRoundingProver,
        |r, z| compute_v_w(r, z).map(|v| vec![v]),
    )?;
    Ok((
        batch.weight_values[0],
        batch.windows.remove(0),
        opening.claim,
    ))
}

pub type WindowedResult<R> = (
    WindowedRoundingProof<R>,
    WindowedRoundingOpening,
    Option<Vec<F>>,
);
type EqTables = [Vec<F>; 3];
type WindowResult<R> = (SuccinctRoundingProof<R>, RoundingPoints, Option<EqTables>);

/// Proves all windows under a single salted root. The caller must bind the
/// public partition, contexts, served outputs and PCS schedule first.
/// The optional third result contains prover-only folded L0 coefficients,
/// never part of the proof. The host fallback computes these at opening.
pub fn prove_windowed_bf16_rounding<R: RangeTree>(
    transcript: &mut Transcript512,
    witnesses: &[CarryCollapseWitness],
    root: [u8; 64],
    log_cols: usize,
    prover: &dyn RoundingProver,
    compute_values: impl FnOnce(&[F], F) -> Result<Vec<F>, IrError>,
) -> Result<WindowedResult<R>, IrError> {
    if !(1..=MAX_ROUNDING_WINDOWS).contains(&witnesses.len()) {
        return Err(invalid("invalid rounding window count"));
    }
    let started = std::time::Instant::now();
    let mut windows = Vec::with_capacity(witnesses.len());
    for w in witnesses {
        w.check_public_shape()?;
        if log_cols > w.padded_rows.ilog2() as usize {
            return Err(invalid("witness width exceeds window"));
        }
        windows.push(Geometry {
            live: w.live_rows,
            k: w.k_width,
            regime: w.regime,
            depth: w.carry_depth,
            limbs: w.u_limbs,
            root,
            mu: hash_mu_stack(&w.mu_16, &w.mu_14),
        });
    }
    R::bind(transcript)?;
    let ch = begin(transcript, &windows)?;
    let begin_us = started.elapsed().as_micros();
    let values = compute_values(&ch.r_idx, ch.z)?;
    if values.len() != windows.len() {
        return Err(invalid("missing window weight claim"));
    }
    transcript.absorb_bytes(
        b"rfc0015-weight-claim-vw",
        &scalars_bytes(values.iter().copied()),
    )?;

    let mut proofs = Vec::with_capacity(windows.len());
    let mut points = Vec::with_capacity(windows.len());
    let mut cached = None;
    let mut queries = Vec::new();
    for ((w, geom), &v) in witnesses.iter().zip(&windows).zip(&values) {
        let (proof, pts, tables) = prove_window(transcript, w, geom, v, &ch, prover, &mut queries)?;
        if windows.len() == 1 {
            cached = tables;
        }
        proofs.push(proof);
        points.push(pts);
    }
    let started = std::time::Instant::now();
    drop(queries);
    let c = bind_columns(transcript, &proofs)?;
    let mut device = if ch.r_idx.is_empty() || points.iter().any(|pt| pt.s.len() != ch.r_idx.len())
    {
        None
    } else {
        let cols = witnesses
            .iter()
            .map(CarryCollapseWitness::committed_column_count)
            .max()
            .unwrap();
        prover.quad(
            witnesses,
            &points,
            &powers(c.eta_col, cols),
            c.eta_16,
            c.eta_14,
        )?
    };
    let quad_start = started.elapsed().as_micros();
    let (r_pcs, terminals) = if let Some(session) = device.as_mut() {
        let claims = initial_fold_claims(&proofs, &c);
        let (r, values) = fold_transcript(transcript, &points, &c, claims, |prefix, claims| {
            let base = session.round(prefix.last().copied())?;
            if base.len() != proofs.len() {
                return Err(invalid("wrong quadratic window count"));
            }
            Ok(proofs
                .iter_mut()
                .zip(claims)
                .zip(base)
                .map(|((p, &claim), [m0, m2])| {
                    let msg = [m0, claim - m0, m2];
                    p.fold_rounds.push(msg);
                    msg
                })
                .collect())
        })?;
        if session.terminals(*r.last().expect("nonempty coordinate"))? != values {
            return Err(invalid("inconsistent device fold terminals"));
        }
        (r, values)
    } else {
        fold_on_host(transcript, witnesses, &mut proofs, &points, &c, cached)?
    };
    let quad_end = started.elapsed().as_micros();
    let opening = finish(transcript, ch, c, r_pcs, &terminals)?;
    let coefficients = if let Some(mut session) = device {
        // The original column combination is still resident. Combine only
        // its high coordinates after all terminal claims have fixed gamma.
        let high = build_eq_table_lsb(&opening.claim.r_pcs[log_cols..]);
        let mut weights = Vec::with_capacity(high.len() * windows.len());
        let mut gamma = F::ONE;
        for _ in &windows {
            weights.extend(high.iter().map(|&x| gamma * x));
            gamma *= opening.gamma;
        }
        let folded = session.combine(&weights)?;
        if folded.len() != 1 << log_cols {
            return Err(invalid("wrong folded witness extent"));
        }
        Some(folded)
    } else {
        None
    };
    eprintln!(
        "tile_us {begin_us} {quad_start} {} {}",
        quad_end - quad_start,
        started.elapsed().as_micros() - quad_end
    );
    Ok((
        WindowedRoundingProof {
            windows: proofs,
            weight_values: values,
        },
        opening,
        coefficients,
    ))
}

fn fold_on_host<R>(
    transcript: &mut Transcript512,
    witnesses: &[CarryCollapseWitness],
    proofs: &mut [SuccinctRoundingProof<R>],
    points: &[RoundingPoints],
    c: &Combiners,
    mut cached: Option<EqTables>,
) -> Result<(Vec<F>, Vec<F>), IrError> {
    let mut states = Vec::with_capacity(proofs.len());
    for ((w, p), pts) in witnesses.iter().zip(proofs.iter()).zip(points) {
        // Regenerate window-local eq tables instead of retaining three whole tiles.
        let [eq_s, eq_16, eq_14] = cached.take().unwrap_or_else(|| {
            [
                build_eq_table_lsb(&pts.s),
                build_eq_table_lsb(&pts.lut16),
                pts.lut14
                    .as_deref()
                    .map(build_eq_table_lsb)
                    .unwrap_or_default(),
            ]
        });
        let mut fp = vec![
            FoldPoint {
                weight: F::ONE,
                point: &pts.s,
                eq_table: &eq_s,
                col_evals: &p.col_evals_at_s,
            },
            FoldPoint {
                weight: c.eta_16,
                point: &pts.lut16,
                eq_table: &eq_16,
                col_evals: &p.col_evals_at_lut16,
            },
        ];
        if let Some(point) = &pts.lut14 {
            fp.push(FoldPoint {
                weight: c.eta_14,
                point,
                eq_table: &eq_14,
                col_evals: &p.col_evals_at_lut14,
            });
        }
        states.push(FoldState::new(
            &w.committed_columns(),
            c.eta_col,
            &fp,
            pts.s.len(),
        ));
    }
    let r_pcs = prove_fold_states(transcript, &mut states)?;
    let mut terminals = Vec::with_capacity(states.len());
    for (state, p) in states.into_iter().zip(proofs) {
        terminals.push(state.terminal()?);
        p.fold_rounds = state.rounds;
    }
    Ok((r_pcs, terminals))
}

fn terminal_columns(
    prover: &dyn RoundingProver,
    columns: &[&[M31]],
    points: &[&[F]],
) -> Result<(Vec<Vec<F>>, Option<EqTables>), IrError> {
    if let Some(mut rows) = prover.evaluate_m31_columns(columns, points)? {
        if rows.len() != points.len() || rows.iter().any(|r| r.len() != columns.len()) {
            return Err(invalid("wrong device column extent"));
        }
        for (i, row) in rows.iter_mut().enumerate() {
            if i != 1 {
                row.pop();
            }
        }
        return Ok((rows, None));
    }
    let mut tables = EqTables::default();
    let mut rows = Vec::with_capacity(points.len());
    for (i, &point) in points.iter().enumerate() {
        tables[i] = build_eq_table_lsb(point);
        let count = columns.len() - usize::from(i != 1);
        rows.push(eval_committed_cols_with_eq(&columns[..count], &tables[i]));
    }
    Ok((rows, Some(tables)))
}

fn prove_window<R: RangeTree>(
    transcript: &mut Transcript512,
    witness: &CarryCollapseWitness,
    geom: &Geometry,
    v_w: F,
    ch: &Challenges,
    prover: &dyn RoundingProver,
    queries: &mut Vec<M31>,
) -> Result<WindowResult<R>, IrError> {
    let started = std::time::Instant::now();
    let n = witness.padded_rows.ilog2() as usize;
    let num_carries = witness.num_carries();
    let r_idx = &ch.r_idx[..n];
    let (alpha_16, alpha_14, z) = (ch.alpha_16, ch.alpha_14, ch.z);
    let mut tau = Vec::with_capacity(n);
    for _ in 0..n {
        tau.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-tau-coord")?);
    }
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 6. Unified degree-3 rounding sumcheck over n variables.
    let unified =
        run_unified_rounding_sumcheck(transcript, witness, r_idx, z, v_w, &tau, rho, Some(prover))?;
    let unified_rounds = unified.unified_rounds;
    let s_star = unified.s_star;

    let unified_us = started.elapsed().as_micros();
    witness.fill_range16_queries(queries)?;
    let live16 = witness.range16_column_count() * witness.padded_rows;
    let mu_16_sparse = encode_sparse_mu(&witness.mu_16);
    let mu_14_sparse = encode_sparse_mu(&witness.mu_14);
    let q16_us = started.elapsed().as_micros();
    let (range16_gkr, leaf16) = R::prove(
        transcript,
        Lookup {
            table: RANGE16_TABLE_LEN,
            alpha: alpha_16,
            mu: &mu_16_sparse,
        },
        queries,
        live16,
        prover,
    )?;
    let r16_us = started.elapsed().as_micros();
    let (r_lut_16_row, r_lut_16_col) = leaf16.point.split_at(n);
    // Retain only the virtual column across the second tree.
    let g_column = queries[live16 - witness.padded_rows..live16].to_vec();
    witness.fill_range14_queries(queries)?;
    let q14_us = started.elapsed().as_micros();
    let (range14_gkr, leaf14) = if queries.is_empty() {
        (None, None)
    } else {
        let (proof, leaf) = R::prove(
            transcript,
            Lookup {
                table: RANGE14_TABLE_LEN,
                alpha: alpha_14,
                mu: &mu_14_sparse,
            },
            queries,
            witness.range14_column_count() * witness.padded_rows,
            prover,
        )?;
        (Some(proof), Some(leaf))
    };

    let r14_us = started.elapsed().as_micros();
    // All points are fixed before the first column claim. Only the local
    // evaluation moves past the second tree, never a transcript operation.
    let r_lut_14_row = leaf14.as_ref().map(|leaf| &leaf.point[..n]);
    let mut points = vec![s_star.as_slice(), r_lut_16_row];
    points.extend(r_lut_14_row);
    let mut columns = witness.committed_columns();
    columns.push(&g_column);
    let (mut evals, tables) = terminal_columns(prover, &columns, &points)?;
    let terminal_us = started.elapsed().as_micros();
    drop(g_column);
    let col_evals_at_lut14 = if let Some(leaf) = &leaf14 {
        let values = evals.pop().expect("checked range14 point");
        let mle = eval_range14_leaf_mle(
            witness.regime,
            witness.u_limbs,
            num_carries,
            &leaf.point[n..],
            &values,
        );
        leaf.check(alpha_14, mle)?;
        values
    } else {
        Vec::new()
    };
    let mut col_evals_at_lut16 = evals.pop().expect("checked range16 point");
    let col_evals_at_s = evals.pop().expect("checked unified point");
    let g_top = col_evals_at_lut16.pop().expect("checked virtual column");
    let mle16 = eval_range16_leaf_mle(
        witness.u_limbs,
        num_carries,
        r_lut_16_col,
        &col_evals_at_lut16,
        g_top + col_evals_at_lut16[witness.u_limbs],
    );
    leaf16.check(alpha_16, mle16)?;

    // A device can preserve the Boolean sum while changing a selector off
    // the cube. Authenticate its folded values against the original cells.
    if unified.device_selectors {
        let mut expected = PublicServedOutputOracle::evaluate_points(
            &witness.cells,
            witness.live_rows,
            witness.u_limbs,
            witness.carry_depth,
            z,
            [r_idx, &tau, &s_star, r_lut_16_row],
        )?;
        if expected.m_top_minus_one_at_lut16 != g_top + col_evals_at_lut16[witness.u_limbs] {
            return Err(invalid("inconsistent range16 cell bound"));
        }
        // The unified descent precedes the range challenge.
        expected.m_top_minus_one_at_lut16 = F::ZERO;
        if expected != unified.folded_oracle {
            return Err(invalid("inconsistent device rounding selectors"));
        }
    }
    let terminal_g = evaluate_unified_terminal(
        witness.regime,
        witness.u_limbs,
        num_carries,
        z,
        &tau,
        &s_star,
        rho,
        &col_evals_at_s,
        &unified.folded_oracle,
    )?;
    if terminal_g != unified.terminal_claim {
        return Err(invalid(
            "unified rounding sumcheck terminal evaluation mismatch",
        ));
    }

    eprintln!(
        "win_us {} {} {} {} {} {} {} {} {} {} {} {}",
        witness.padded_rows,
        witness.u_limbs,
        witness.num_carries(),
        witness.range16_column_count(),
        witness.range14_column_count(),
        unified_us,
        q16_us - unified_us,
        r16_us - q16_us,
        q14_us - r16_us,
        r14_us - q14_us,
        terminal_us - r14_us,
        started.elapsed().as_micros() - terminal_us
    );
    let proof = SuccinctRoundingProof {
        live_rows: witness.live_rows,
        k_width: witness.k_width,
        regime: witness.regime,
        carry_depth: witness.carry_depth,
        u_limbs: witness.u_limbs,
        wit_root: geom.root,
        mu_stack_root: geom.mu,
        mu_16_sparse,
        mu_14_sparse,
        unified_rounds,
        col_evals_at_s,
        range16_gkr,
        col_evals_at_lut16,
        range14_gkr,
        col_evals_at_lut14,
        fold_rounds: Vec::new(),
    };

    let pts = RoundingPoints {
        s: s_star,
        lut16: r_lut_16_row.to_vec(),
        lut14: r_lut_14_row.map(<[F]>::to_vec),
    };
    Ok((proof, pts, tables))
}

/// Verifies the complete RFC-0015 succinct rounding proof over a statement-bound linear
/// `Transcript512`, returning the terminal witness opening claim for Circle-Ligerito.
pub fn verify_succinct_bf16_rounding(
    transcript: &mut Transcript512,
    proof: &SuccinctRoundingProof,
    oracle: &dyn RoundingOutputOracle,
    v_w: F,
) -> Result<SuccinctRoundingOpeningClaim, IrError> {
    Ok(
        verify_windowed_bf16_rounding(transcript, std::slice::from_ref(proof), &[v_w], &[oracle])?
            .claim,
    )
}

/// Authenticates every algebraic window and derives the two aggregate
/// opening claims. Both PCS proofs remain mandatory.
pub fn verify_windowed_bf16_rounding<R: RangeTree>(
    transcript: &mut Transcript512,
    proofs: &[SuccinctRoundingProof<R>],
    values: &[F],
    oracles: &[&dyn RoundingOutputOracle],
) -> Result<WindowedRoundingOpening, IrError> {
    if !(1..=MAX_ROUNDING_WINDOWS).contains(&proofs.len())
        || proofs.len() != values.len()
        || proofs.len() != oracles.len()
    {
        return Err(invalid("invalid window proof count"));
    }
    let mut geometries = Vec::with_capacity(proofs.len());
    for (proof, &oracle) in proofs.iter().zip(oracles) {
        validate_window(proof, oracle)?;
        geometries.push(Geometry {
            live: proof.live_rows,
            k: proof.k_width,
            regime: proof.regime,
            depth: proof.carry_depth,
            limbs: proof.u_limbs,
            root: proof.wit_root,
            mu: proof.mu_stack_root,
        });
    }
    R::bind(transcript)?;
    let ch = begin(transcript, &geometries)?;
    transcript.absorb_bytes(
        b"rfc0015-weight-claim-vw",
        &scalars_bytes(values.iter().copied()),
    )?;
    let mut points = Vec::with_capacity(proofs.len());
    for ((p, &v), &oracle) in proofs.iter().zip(values).zip(oracles) {
        points.push(verify_window(transcript, p, oracle, v, &ch)?);
    }
    let c = bind_columns(transcript, proofs)?;
    let claims = initial_fold_claims(proofs, &c);
    let (r_pcs, claims) = fold_transcript(transcript, &points, &c, claims, |prefix, _| {
        Ok(proofs
            .iter()
            .filter_map(|p| p.fold_rounds.get(prefix.len()).copied())
            .collect())
    })?;
    finish(transcript, ch, c, r_pcs, &claims)
}

fn initial_fold_claims<R>(proofs: &[SuccinctRoundingProof<R>], c: &Combiners) -> Vec<F> {
    let mut claims = Vec::with_capacity(proofs.len());
    for p in proofs {
        let cp = powers(c.eta_col, p.col_evals_at_s.len());
        let mut claim =
            F::dot(&p.col_evals_at_s, &cp) + c.eta_16 * F::dot(&p.col_evals_at_lut16, &cp);
        if p.range14_gkr.is_some() {
            claim += c.eta_14 * F::dot(&p.col_evals_at_lut14, &cp);
        }
        claims.push(claim);
    }
    claims
}

// The device and verifier share the same active-window order, barriers
// and denominator computation. The device never chooses a coordinate.
fn fold_transcript(
    transcript: &mut Transcript512,
    points: &[RoundingPoints],
    c: &Combiners,
    mut claims: Vec<F>,
    mut messages: impl FnMut(&[F], &[F]) -> Result<Vec<[F; 3]>, IrError>,
) -> Result<(Vec<F>, Vec<F>), IrError> {
    let n = points.iter().map(|p| p.s.len()).max().unwrap_or(0);
    let mut r_pcs = Vec::with_capacity(n);
    for bit in 0..n {
        let active = || {
            points
                .iter()
                .enumerate()
                .filter(|(_, p)| p.s.len() > bit)
                .map(|(i, _)| i)
        };
        let round = messages(&r_pcs, &claims)?;
        if round.len() != active().count() {
            return Err(invalid("missing quadratic round"));
        }
        for (i, &msg) in active().zip(&round) {
            if msg[0] + msg[1] != claims[i] {
                return Err(invalid(
                    "multi-point fold sumcheck round consistency failed",
                ));
            }
            transcript.absorb_bytes(b"rfc0015-fold-quad", &scalars_bytes(msg))?;
        }
        let r = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")?;
        r_pcs.push(r);
        for (i, msg) in active().zip(round) {
            claims[i] = eval_quad(msg, r);
        }
    }
    for (pts, claim) in points.iter().zip(&mut claims) {
        let r = &r_pcs[..pts.s.len()];
        let mut denom = eval_eq_point(&pts.s, r) + c.eta_16 * eval_eq_point(&pts.lut16, r);
        if let Some(p) = &pts.lut14 {
            denom += c.eta_14 * eval_eq_point(p, r);
        }
        *claim *= denom
            .inv()
            .ok_or_else(|| invalid("multi-point folding denominator vanished"))?;
    }
    Ok((r_pcs, claims))
}

impl<R: RangeTree> SuccinctRoundingProof<R> {
    /// Check all variable-sized algebraic records before constructing output
    /// tables. Returns the implied number of committed witness columns.
    pub fn checked_column_count(&self) -> Result<usize, IrError> {
        self.regime.check_span(self.k_width)?;
        let (q16_len, q14_len) =
            self.regime
                .lookup_lengths(self.live_rows, self.carry_depth, self.u_limbs)?;
        let padded_rows = self.live_rows.next_power_of_two();
        let n = padded_rows.ilog2() as usize;
        let num_carries = self.carry_depth - 1;
        let expected_cols = self.u_limbs
            + 2
            + match self.regime {
                CarryRegime::Narrow16 => num_carries,
                CarryRegime::Wide23 => 2 * num_carries,
            };
        if self.unified_rounds.len() != n
            || self.fold_rounds.len() != n
            || self.col_evals_at_s.len() != expected_cols
            || self.col_evals_at_lut16.len() != expected_cols
        {
            return Err(invalid("succinct rounding proof vector length mismatch"));
        }

        if (q14_len == 0) != self.range14_gkr.is_none() {
            return Err(invalid(
                "unexpected presence or absence of range_14 GKR proof",
            ));
        }
        if (q14_len == 0 && !self.col_evals_at_lut14.is_empty())
            || (q14_len > 0 && self.col_evals_at_lut14.len() != expected_cols)
        {
            return Err(invalid("range_14 column evaluation count mismatch"));
        }

        if !self.range16_gkr.valid(q16_len)
            || self
                .range14_gkr
                .as_ref()
                .is_some_and(|tree| !tree.valid(q14_len))
        {
            return Err(invalid("invalid rounding tree dimensions"));
        }
        Ok(expected_cols)
    }
}

fn validate_window<R: RangeTree>(
    proof: &SuccinctRoundingProof<R>,
    oracle: &dyn RoundingOutputOracle,
) -> Result<(), IrError> {
    proof.checked_column_count()?;
    let (q16_len, q14_len) =
        proof
            .regime
            .lookup_lengths(proof.live_rows, proof.carry_depth, proof.u_limbs)?;
    let padded_rows = proof.live_rows.next_power_of_two();
    if oracle.padded_rows() != padded_rows || oracle.u_limbs() != proof.u_limbs {
        return Err(invalid("proof and oracle geometry mismatch"));
    }
    // Reconstruct and authenticate committed multiplicity histograms before lookup challenges.
    let mu_16 = decode_sparse_mu(&proof.mu_16_sparse, RANGE16_TABLE_LEN, q16_len)?;
    let mu_14 = decode_sparse_mu(&proof.mu_14_sparse, RANGE14_TABLE_LEN, q14_len)?;
    if hash_mu_stack(&mu_16, &mu_14) != proof.mu_stack_root {
        return Err(IrError::InvalidLookup {
            reason: "multiplicity histogram digest disagrees with mu_stack_root",
        });
    }

    Ok(())
}

fn verify_window<R: RangeTree>(
    transcript: &mut Transcript512,
    proof: &SuccinctRoundingProof<R>,
    oracle: &dyn RoundingOutputOracle,
    v_w: F,
    ch: &Challenges,
) -> Result<RoundingPoints, IrError> {
    let n = proof.unified_rounds.len();
    let num_carries = proof.carry_depth - 1;
    let (q16_len, q14_len) =
        proof
            .regime
            .lookup_lengths(proof.live_rows, proof.carry_depth, proof.u_limbs)?;
    let (alpha_16, alpha_14, z) = (ch.alpha_16, ch.alpha_14, ch.z);
    let r_idx = &ch.r_idx[..n];
    let mut tau = Vec::with_capacity(n);
    for _ in 0..n {
        tau.push(transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-tau-coord")?);
    }
    let rho: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")?;

    // 5. Replay unified degree-3 sumcheck rounds (checking g(0)+g(1) after oracle gives V_L).
    // Note: round 0's g(0)+g(1) == v_w - v_l is checked once oracle returns v_l below;
    // every subsequent round's continuity is checked inline, and all round messages are bound.
    let mut s_star = Vec::with_capacity(n);
    let mut running_claim = F::ZERO;
    let mut round0_sum = F::ZERO;
    for (round_idx, &msg) in proof.unified_rounds.iter().enumerate() {
        if round_idx == 0 {
            round0_sum = msg[0] + msg[1];
        } else if msg[0] + msg[1] != running_claim {
            return Err(invalid(
                "unified rounding sumcheck round consistency failed",
            ));
        }
        transcript.absorb_bytes(b"rfc0015-unified-cubic", &scalars_bytes(msg))?;
        let r: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord")?;
        running_claim = eval_cubic(msg, r);
        s_star.push(r);
    }

    // 6. Verify range_16 GKR tree and obtain r_lut_16_row.
    let leaf16 = proof.range16_gkr.verify(
        transcript,
        Lookup {
            table: RANGE16_TABLE_LEN,
            alpha: alpha_16,
            mu: &proof.mu_16_sparse,
        },
        q16_len,
    )?;
    let (r_lut_16_row, r_lut_16_col) = leaf16.point.split_at(n);

    // 7. Single-pass oracle evaluation for V_L, all H_*(s*), and (M_top - 1)(r_lut_16_row).
    let oracle_evals = oracle.evaluate_cell_mles(r_idx, z, &tau, &s_star, r_lut_16_row)?;
    let expected_initial = v_w - oracle_evals.v_l;
    if n == 0 {
        running_claim = expected_initial;
    } else if round0_sum != expected_initial {
        return Err(invalid(
            "unified rounding sumcheck initial claim differs from V_W - V_L",
        ));
    }
    let expected_terminal = evaluate_unified_terminal(
        proof.regime,
        proof.u_limbs,
        num_carries,
        z,
        &tau,
        &s_star,
        rho,
        &proof.col_evals_at_s,
        &oracle_evals,
    )?;
    if running_claim != expected_terminal {
        return Err(invalid(
            "unified rounding sumcheck terminal identity failed",
        ));
    }

    // Verify range_16 leaf MLE: N_leaf == 1 and D_leaf == alpha_16 - Q_16(r_lut_16).
    let q16_mle = eval_range16_leaf_mle(
        proof.u_limbs,
        num_carries,
        r_lut_16_col,
        &proof.col_evals_at_lut16,
        oracle_evals.m_top_minus_one_at_lut16,
    );
    if leaf16.value != alpha_16 - q16_mle {
        return Err(IrError::InvalidLookup {
            reason: "range_16 GKR leaf MLE differs from witness column claims",
        });
    }

    // 8. Verify optional range_14 GKR tree and leaf MLE.
    let r_lut_14_row = if let Some(ref gkr14) = proof.range14_gkr {
        let leaf14 = gkr14.verify(
            transcript,
            Lookup {
                table: RANGE14_TABLE_LEN,
                alpha: alpha_14,
                mu: &proof.mu_14_sparse,
            },
            q14_len,
        )?;
        let (row_pt, col_pt) = leaf14.point.split_at(n);
        let q14_mle = eval_range14_leaf_mle(
            proof.regime,
            proof.u_limbs,
            num_carries,
            col_pt,
            &proof.col_evals_at_lut14,
        );
        if leaf14.value != alpha_14 - q14_mle {
            return Err(IrError::InvalidLookup {
                reason: "range_14 GKR leaf MLE differs from witness column claims",
            });
        }
        Some(row_pt.to_vec())
    } else {
        None
    };

    Ok(RoundingPoints {
        s: s_star,
        lut16: r_lut_16_row.to_vec(),
        lut14: r_lut_14_row,
    })
}
