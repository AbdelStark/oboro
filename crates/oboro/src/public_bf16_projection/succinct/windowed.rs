//! RFC-0017 through RFC-0020. Balanced lookup windows share one weight opening and one
//! salted witness opening. The receiver derives both shapes locally.

use super::super::obrs_packed::optimal_witness_pcs_schedule_with_l0_blowup;
use super::*;
use oboro_core::transcript::QromWorldBBudget;
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::{
    build_public_window_witness, prove_windowed_bf16_rounding,
};
use oboro_ir::native_fp::carry_collapse::{
    verify_windowed_bf16_rounding, CellMleEvals, ProductLayer, ProductProof,
    PublicCarryCorrections, WindowedRoundingOpening, WindowedRoundingProof, MAX_ROUNDING_WINDOWS,
};
use std::ops::Range;

const OBRS_VERSION: u8 = 6;
type SessionProof = WindowedRoundingProof<ProductProof>;
type WindowProof = SuccinctRoundingProof<ProductProof>;

/// Union bound for authenticated public tiles, including both uncertified PCSes.
/// One p^-12 unit covers the < 2^30 / p^16 algebraic error of each window.
#[must_use = "include the verified budget in the session union"]
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowedBudget {
    windows: u64,
    error: f64,
}

impl WindowedBudget {
    fn tile(anchor: &Bf16ProjectionAnchor, stack: &Stack) -> Result<Self, OboroError> {
        let windows = stack.shapes.len() as u64;
        let weight = composed_recursive_error::<F>(&anchor.levels, 0)?;
        let witness = composed_recursive_error::<F>(&stack.levels, 0)?;
        let error =
            round_error_up(round_error_up(weight + witness) + windows as f64 * 2f64.powi(-465));
        let result = Self { windows, error };
        result.check()?;
        Ok(result)
    }

    /// Reject a composition that exceeds either the Policy 3 or World B budget.
    pub fn include(&mut self, tile: Self) -> Result<(), OboroError> {
        let combined = Self {
            windows: self
                .windows
                .checked_add(tile.windows)
                .ok_or_else(|| invalid("window count overflow"))?,
            error: round_error_up(self.error + tile.error),
        };
        combined.check()?;
        *self = combined;
        Ok(())
    }

    fn check(&self) -> Result<(), OboroError> {
        require_policy3_security(self.error).map_err(VerifyError::from)?;
        QromWorldBBudget::evaluate_zero_pow(self.windows)?;
        Ok(())
    }

    pub fn windows(&self) -> u64 {
        self.windows
    }
    pub fn interactive_bits(&self) -> f64 {
        -self.error.log2()
    }
}

fn partition(
    positions: usize,
    row_bits: u32,
    log_window: u8,
) -> Result<Vec<Range<usize>>, OboroError> {
    let log = u32::from(log_window);
    if !(1..=MAX_SUCCINCT_POSITIONS).contains(&positions) || !(row_bits..=21).contains(&log) {
        return Err(invalid("invalid rounding window capacity"));
    }
    let count = positions.div_ceil(1 << (log - row_bits));
    if count > MAX_ROUNDING_WINDOWS {
        return Err(invalid("too many rounding windows"));
    }
    let boundary = |j: usize| j * (positions / count) + j.min(positions % count);
    Ok((0..count).map(|j| boundary(j)..boundary(j + 1)).collect())
}

struct Shape {
    padded: usize,
    columns: usize,
    corrections: PublicCarryCorrections,
}

struct Stack {
    shapes: Vec<Shape>,
    levels: Vec<LigeritoLevelSpec>,
    ids: Vec<u32>,
    layout: CompactL0Layout,
}

impl Stack {
    fn new(shapes: Vec<Shape>, limits: &WireLimits) -> Result<Self, OboroError> {
        let min = shapes.iter().map(|s| s.padded).min().unwrap_or(0);
        if min < 8
            || shapes
                .iter()
                .any(|s| !(1..=MAX_WITNESS_COLS).contains(&s.columns))
        {
            return Err(invalid("invalid stacked witness geometry"));
        }
        // Every dyadic column is an integral number of the shortest column.
        let columns = shapes.iter().map(|s| s.columns * (s.padded / min)).sum();
        let (levels, ids) = optimal_witness_pcs_schedule_with_l0_blowup(
            columns,
            min,
            0x1700_0000,
            min.ilog2().min(20),
            1,
            2,
            372,
        )?;
        let strips = columns * (min >> levels[0].log_cols);
        let layout = CompactL0Layout {
            logical_digits: strips,
            high_stride: 1,
            occupied_high: 1,
        };
        validate_recursive_geometry_compact::<F>(
            &levels,
            &ids,
            SourceKind::M31,
            Some(layout),
            limits,
        )?;
        Ok(Self {
            shapes,
            levels,
            ids,
            layout,
        })
    }

    // OBRS contains the algebraic blocks and the witness PCS. The weight
    // opening has its own frame and is checked separately by the PCS codec.
    fn check_blocks(&self, proof: &SessionProof, limits: &WireLimits) -> Result<(), OboroError> {
        let mut blocks = self.levels.len() - 1;
        for p in &proof.windows {
            let max = usize::from(limits.max_sumcheck_rounds);
            if p.unified_rounds.len() > max || p.fold_rounds.len() > max {
                return Err(invalid("windowed sumcheck exceeds round limit"));
            }
            blocks += 2;
            for gkr in std::iter::once(&p.range16_gkr).chain(&p.range14_gkr) {
                let nonempty = gkr.layers.len().saturating_sub(1);
                if nonempty > max {
                    return Err(invalid("windowed GKR exceeds round limit"));
                }
                blocks += nonempty;
            }
        }
        if blocks > limits.max_sumcheck_blocks {
            return Err(invalid("windowed sumcheck count exceeds block limit"));
        }
        Ok(())
    }

    fn transcript(
        &self,
        anchor: &Bf16ProjectionAnchor,
        inputs: &SessionInputs<'_>,
        log_window: u8,
        flags: RegimeFlags,
    ) -> Result<Transcript512, OboroError> {
        let mut tr = init_succinct_transcript(
            anchor,
            &inputs.hc,
            &inputs.hy,
            inputs.activations.len(),
            flags,
        )?;
        let mut bytes = vec![log_window, self.shapes.len() as u8, self.levels.len() as u8];
        for (l, id) in self.levels.iter().zip(&self.ids) {
            bytes.push(l.level);
            for v in [
                l.log_rows,
                l.log_cols,
                l.blowup_bits,
                l.cap_depth,
                l.q_queries as u32,
                *id,
            ] {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        tr.absorb_bytes(b"rfc0019-weight-geometry", &anchor.canonical_payload())?;
        tr.absorb_bytes(b"rfc0019-stacked-witness", &bytes)?;
        for shape in &self.shapes {
            tr.absorb_bytes(b"rfc0020-public-carries", shape.corrections.as_bytes())?;
        }
        Ok(tr)
    }

    fn weights(&self, opening: &WindowedRoundingOpening) -> (Vec<F>, Vec<F>) {
        let r = &opening.claim.r_pcs;
        let low = self.levels[0].log_cols as usize;
        let physical_rows = 1 << self.levels[0].log_rows;
        let mut rows = Vec::with_capacity(physical_rows);
        let mut gamma_power = F::ONE;
        for s in &self.shapes {
            let high = build_eq_table_lsb(&r[low..s.padded.ilog2() as usize]);
            let mut factor = gamma_power;
            for _ in 0..s.columns {
                rows.extend(high.iter().map(|&eq| factor * eq));
                factor *= opening.claim.eta_col;
            }
            gamma_power *= opening.gamma;
        }
        debug_assert_eq!(rows.len(), self.layout.logical_digits);
        rows.resize(physical_rows, F::ZERO);
        (rows, build_eq_table_lsb(&r[..low]))
    }

    fn claim<'a>(
        &'a self,
        root: [u8; 64],
        value: F,
        weights: &'a (Vec<F>, Vec<F>),
    ) -> PublicRecursiveClaim<'a, F> {
        PublicRecursiveClaim {
            levels: &self.levels,
            source_ids: &self.ids,
            source_kind: SourceKind::M31,
            root,
            row_weights: &weights.0,
            running_weights: &weights.1,
            value,
        }
    }
}

#[cfg(feature = "proving")]
fn write_product(proof: &ProductProof, out: &mut Vec<u8>) -> Result<(), OboroError> {
    if proof.layers.len() > MAX_LOOKUP_PARTITION_SIZE.ilog2() as usize {
        return Err(invalid("range product depth exceeds lookup cap"));
    }
    out.push(proof.layers.len() as u8);
    write_ext16_packed31(proof.root, out);
    for (d, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != d {
            return Err(invalid("range product round count differs from depth"));
        }
        for &[x, y] in layer.rounds.iter().chain([&layer.children]) {
            write_ext16_packed31(x, out);
            write_ext16_packed31(y, out);
        }
    }
    Ok(())
}

fn read_product(cur: &mut WireCursor<'_>, len: usize) -> Result<ProductProof, OboroError> {
    let h = usize::from(cur.read_u8()?);
    if !len.is_power_of_two()
        || len > MAX_LOOKUP_PARTITION_SIZE
        || h != len.ilog2() as usize
        || cur.remaining() < (1 + h * (h + 1)) * EXT16_PACKED_BYTES
    {
        return Err(invalid("invalid or truncated range product"));
    }
    let root = read_ext16_packed31(cur)?;
    let mut layers = Vec::with_capacity(h);
    let mut pair = || Ok::<_, OboroError>([read_ext16_packed31(cur)?, read_ext16_packed31(cur)?]);
    for d in 0..h {
        let mut rounds = Vec::with_capacity(d);
        for _ in 0..d {
            rounds.push(pair()?);
        }
        layers.push(ProductLayer {
            rounds,
            children: pair()?,
        });
    }
    Ok(ProductProof { root, layers })
}

#[cfg(feature = "proving")]
fn encode_obrs(
    log_window: u8,
    flags: RegimeFlags,
    proof: &SessionProof,
    stack: &Stack,
    pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    stack.check_blocks(proof, limits)?;
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![log_window, proof.windows.len() as u8, flags.bits(), 0];
    for ((p, &v), shape) in proof
        .windows
        .iter()
        .zip(&proof.weight_values)
        .zip(&stack.shapes)
    {
        let start = HEADER_BYTES + payload.len() + 4;
        check_size(start, cap)?;
        let record = encode_rounding_prefix(p, v, flags, cap - start, write_product)?;
        let list = shape.corrections.as_bytes();
        let len = record.len() + list.len();
        check_size(start + len, cap)?;
        payload.extend_from_slice(&(len as u32).to_le_bytes());
        payload.extend_from_slice(&record);
        payload.extend_from_slice(list);
    }
    finish_obrs(
        OBRS_VERSION,
        payload,
        &stack.levels,
        &stack.ids,
        stack.layout,
        pcs,
        limits,
    )
}

fn read_records<'a>(
    mut cur: WireCursor<'a>,
    ranges: &[Range<usize>],
    anchor: &Bf16ProjectionAnchor,
    flags: RegimeFlags,
    limits: &WireLimits,
) -> Result<(SessionProof, Stack, &'a [u8]), OboroError> {
    if usize::from(cur.read_u8()?) != ranges.len()
        || cur.read_u8()? != flags.bits()
        || cur.read_u8()? != 0
    {
        return Err(invalid("OBRS v6 partition or flags disagree with session"));
    }
    let mut shapes = Vec::with_capacity(ranges.len());
    let mut windows = Vec::with_capacity(ranges.len());
    let mut weight_values = Vec::with_capacity(ranges.len());
    let stride = anchor.rows.next_power_of_two();
    for r in ranges {
        let len = cur.read_u32()? as usize;
        let mut record = WireCursor::new(cur.read_exact(len)?);
        let (f, value, p) = decode_rounding_prefix(&mut record, read_product)?;
        if flags != f
            || p.live_rows != stride * r.len()
            || p.k_width != anchor.k
            || windows
                .first()
                .is_some_and(|first: &WindowProof| first.wit_root != p.wit_root)
        {
            return Err(invalid("inconsistent OBRS v6 window"));
        }
        shapes.push(Shape {
            columns: p.checked_column_count()?,
            padded: p.live_rows.next_power_of_two(),
            corrections: PublicCarryCorrections::decode(
                record.read_exact(record.remaining())?,
                p.live_rows,
                p.carry_depth,
                p.k_width,
                p.regime,
                anchor.rows,
            )?,
        });
        windows.push(p);
        weight_values.push(value);
    }
    Ok((
        WindowedRoundingProof {
            windows,
            weight_values,
        },
        Stack::new(shapes, limits)?,
        read_pcs_body(cur)?,
    ))
}

// Every window uses the same output coordinates and digit point. Only the
// input factor varies, so both the GEMV and the dense outer product run once.
struct Factors {
    rows: Vec<F>,
    outer: Vec<F>,
    inputs: Vec<Vec<F>>,
    deltas: Vec<F>,
}

impl Factors {
    fn new(
        anchor: &Bf16ProjectionAnchor,
        inputs: &SessionInputs<'_>,
        ranges: &[Range<usize>],
        stack: &Stack,
        r: &[F],
        z: F,
    ) -> Result<Self, OboroError> {
        let row_bits = anchor.row_bits()? as usize;
        let mut factors = ranges.iter().map(|range| {
            let n = row_bits + range.len().next_power_of_two().ilog2() as usize;
            build_weight_opening_factors(
                anchor,
                &inputs.activations[range.clone()],
                &inputs.grids[range.clone()],
                &r[..n],
                z,
            )
        });
        let first = factors
            .next()
            .ok_or_else(|| invalid("empty weight batch"))??;
        let mut inputs = vec![first.inner];
        for f in factors {
            let f = f?;
            if f.rows != first.rows || f.outer != first.outer || f.inner.len() != inputs[0].len() {
                return Err(invalid(
                    "window weight factors do not share an output point",
                ));
            }
            inputs.push(f.inner);
        }
        let deltas = stack
            .shapes
            .iter()
            .map(|shape| {
                shape
                    .corrections
                    .delta(&r[..shape.padded.ilog2() as usize], z)
            })
            .collect();
        Ok(Self {
            rows: first.rows,
            outer: first.outer,
            inputs,
            deltas,
        })
    }

    #[cfg(feature = "proving")]
    fn evaluate(
        &self,
        backend: &dyn GpuKernelBackend,
        packed: &[i8],
    ) -> Result<(Vec<F>, Vec<F>), OboroError> {
        let width = self.inputs[0].len();
        let cols = self.outer.len() * width;
        let folded = checked_weight_gemv(backend, &self.rows, packed, cols)
            .map_err(oboro_prover::ProverError::from)?;
        let mut projected = vec![F::ZERO; width];
        for (row, &factor) in folded.chunks_exact(width).zip(&self.outer) {
            F::add_scaled_slice(&mut projected, row, factor);
        }
        Ok((
            self.inputs
                .iter()
                .zip(&self.deltas)
                .map(|(x, &d)| F::dot(&projected, x) - d)
                .collect(),
            folded,
        ))
    }

    fn combine(self, lambda: F, values: &[F]) -> (Vec<F>, Vec<F>, F) {
        let mut inner = vec![F::ZERO; self.inputs[0].len()];
        let coefficients = powers(lambda, self.inputs.len());
        for (input, &coef) in self.inputs.iter().zip(&coefficients) {
            F::add_scaled_slice(&mut inner, input, coef);
        }
        let (rows, cols) = expand_weight_factors(WeightOpeningFactors {
            rows: self.rows,
            outer: self.outer,
            inner,
        });
        // The weight PCS authenticates the original V, not the low-carry V′.
        let value = F::dot(&coefficients, values) + F::dot(&coefficients, &self.deltas);
        (rows, cols, value)
    }
}

fn weight_transcript(
    anchor: &Bf16ProjectionAnchor,
    inputs: &SessionInputs<'_>,
    root: &[u8; 64],
    obrs: &[u8],
    opening: &WindowedRoundingOpening,
    value: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    let digest = oboro_core::sha512(obrs);
    let mut tr = init_obpo3_transcript(
        anchor,
        &inputs.hc,
        &inputs.hy,
        root,
        &digest,
        &opening.claim.r_idx,
        opening.claim.z,
        value,
        flags,
    )?;
    tr.absorb_bytes(b"rfc0019-weight-opening", &anchor.canonical_payload())?;
    Ok(tr)
}

#[cfg(feature = "proving")]
fn leaf_count(level: &LigeritoLevelSpec) -> usize {
    1 << (level.log_cols + level.blowup_bits)
}

// Defer cell expansion until every window has passed shape and histogram
// checks. Only one window of descriptors is live during verification.
struct ServedWindow<'a> {
    anchor: &'a Bf16ProjectionAnchor,
    served: &'a [Vec<u16>],
    grids: &'a [Bf16DigitGrid],
    proof: &'a WindowProof,
}

impl RoundingOutputOracle for ServedWindow<'_> {
    fn padded_rows(&self) -> usize {
        self.proof.live_rows.next_power_of_two()
    }
    fn u_limbs(&self) -> usize {
        self.proof.u_limbs
    }

    fn evaluate_cell_mles(
        &self,
        r_idx: &[F],
        z: F,
        tau: &[F],
        s: &[F],
        lut: &[F],
    ) -> Result<CellMleEvals, oboro_ir::IrError> {
        let (words, exponents, widths) = expand_served_for_tile(
            self.served,
            self.anchor.rows,
            self.grids,
            self.anchor.weight_grid,
        );
        PublicServedOutputOracle::from_served_words(
            &words,
            &exponents,
            self.anchor.k,
            &widths,
            self.proof.u_limbs,
            self.proof.carry_depth,
        )?
        .evaluate_cell_mles(r_idx, z, tau, s, lut)
    }
}

/// Split a single bounded indexed opening. Both frames retain their own
/// headers and the weight transcript authenticates the complete OBRS bytes.
pub fn split_windowed_opening<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(&'a [u8], &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    super::super::wire::check_size(bytes.len(), cap)?;
    let mut cur = WireCursor::new(bytes);
    cur.read_exact(8)?;
    let payload = cur.read_u64()?;
    if payload > cur.remaining() as u64 {
        return Err(invalid("truncated windowed opening"));
    }
    let (r, p) = bytes.split_at(HEADER_BYTES + payload as usize);
    open_frame(r, OBRS_MAGIC, OBRS_VERSION, cap)?;
    open_frame(p, OBPO_MAGIC, 3, cap)?;
    Ok((r, p))
}

impl Bf16ProjectionAnchor {
    // The joint context authenticates the original descriptor. Only the
    // fresh successors change. Validate both schedules under the same limits.
    fn windowed_weight(&self, limits: &WireLimits) -> Result<(Self, CompactL0Layout), OboroError> {
        self.validate_portable_compact(limits)?;
        let mut weight = self.clone();
        let tail =
            oboro_pcs::udr::optimal_recursive_tail_schedule::<F>(self.levels[0].log_cols, 2, 372)
                .map_err(VerifyError::from)?;
        weight.levels.truncate(1);
        weight.source_ids.truncate(1);
        for level in tail {
            weight.source_ids.push(
                self.source_ids[0]
                    .checked_add(u32::from(level.level))
                    .ok_or_else(|| invalid("weight source ID overflow"))?,
            );
            weight.levels.push(level);
        }
        let layout = weight.validate_portable_compact(limits)?;
        Ok((weight, layout))
    }

    /// Issue one public rounding proof across all cohorts, with at most
    /// 2^log_window padded output cells per lookup partition.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_windowed_session_tile<Y: AsRef<[u16]>, D: AsRef<[i32]>>(
        &self,
        cohorts: &[SuccinctSessionCohort<'_, Y, D>],
        replies: usize,
        log_window: u8,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        rng: &mut impl oboro_core::EntropySource,
        limits: &WireLimits,
    ) -> Result<SuccinctSessionTileReceipt, OboroError> {
        let started = profile::start();
        let PreparedTile {
            inputs,
            served,
            diagonals,
            obry_frames,
        } = self.prepare_tile(cohorts, replies, limits)?;
        let ranges = partition(inputs.activations.len(), self.row_bits()?, log_window)?;
        let flags = session_flags(replies);
        let (weight_anchor, weight_layout) = self.windowed_weight(limits)?;
        let grid: Vec<_> = inputs
            .grids
            .iter()
            .map(|g| {
                (
                    self.weight_grid.exponent() + g.exponent(),
                    self.weight_grid.len() + g.len() - 1,
                )
            })
            .collect();
        profile::add(profile::CLAIMS_ENCODE, started);
        let started = profile::start();
        let mut witnesses = Vec::with_capacity(ranges.len());
        let mut shapes = Vec::with_capacity(ranges.len());
        for r in &ranges {
            let rows = r.clone().map(|i| (self.rows, served[i], diagonals[i]));
            let ((w, corrections), _) = with_witness_rows(
                self.rows.next_power_of_two(),
                &grid[r.clone()],
                rows,
                |d, e, y| build_public_window_witness(d, e, self.k, y),
            )?;
            shapes.push(Shape {
                padded: w.padded_rows,
                columns: w.committed_column_count(),
                corrections,
            });
            witnesses.push(w);
        }
        let stack = Stack::new(shapes, limits)?;
        let _budget = WindowedBudget::tile(&weight_anchor, &stack)?;
        profile::add(profile::ROUNDING_CHECK, started);
        let started = profile::start();
        let width = 1 << stack.levels[0].log_cols;
        let strips: Vec<_> = witnesses
            .iter()
            .flat_map(CarryCollapseWitness::committed_columns)
            .flat_map(|column| column.chunks_exact(width))
            .collect();
        let commit = WitnessSource::commit(
            backend,
            &strips,
            width,
            &stack.levels[0],
            stack.ids[0],
            oboro_prover::sample_leaf_salts(rng, leaf_count(&stack.levels[0]))
                .map_err(oboro_prover::ProverError::from)?,
        )?;
        let root = commit.tree.root();
        profile::add(profile::WITNESS_COMMIT, started);
        let started = profile::start();
        let mut tr = stack.transcript(&weight_anchor, &inputs, log_window, flags)?;
        let mut weight = None;
        let (proof, opening, folded_witness) = prove_windowed_bf16_rounding(
            &mut tr,
            &witnesses,
            root,
            stack.levels[0].log_cols as usize,
            &oboro_prover::BackendRoundingProver(backend),
            |r, z| {
                profile::add(profile::ROUNDING_PROOF, started);
                let started = profile::start();
                let factors = Factors::new(self, &inputs, &ranges, &stack, r, z).map_err(|_| {
                    oboro_ir::IrError::InvalidCqis {
                        reason: "invalid windowed weight factors",
                    }
                })?;
                let (values, folded) = factors.evaluate(backend, packed_weights).map_err(|_| {
                    oboro_ir::IrError::InvalidCqis {
                        reason: "windowed weight GEMV failed",
                    }
                })?;
                profile::add(profile::WEIGHT_GEMV, started);
                weight = Some((factors, folded, profile::start()));
                Ok(values)
            },
        )?;

        let (factors, folded, started) = weight.expect("weight values computed");
        profile::add(profile::ROUNDING_PROOF, started);
        let started = profile::start();
        let weights = stack.weights(&opening);
        let pcs = commit.open_with_fold(
            &stack.claim(root, opening.claim.value, &weights),
            folded_witness,
            &mut tr,
            oboro_prover::sample_salt_levels(rng, stack.levels[1..].iter().map(leaf_count))
                .map_err(oboro_prover::ProverError::from)?,
            backend,
        )?;
        drop(witnesses);
        let obrs = encode_obrs(log_window, flags, &proof, &stack, &pcs, limits)?;

        profile::add(profile::WITNESS_OPEN, started);
        let started = profile::start();
        let (rows, cols, value) = factors.combine(opening.lambda, &proof.weight_values);
        let mut tr = weight_transcript(
            &weight_anchor,
            &inputs,
            &root,
            &obrs,
            &opening,
            value,
            flags,
        )?;
        let pcs = open_with_backend(
            &weight_anchor.claim(&rows, &cols, value),
            &mut tr,
            &folded,
            weight_tree,
            |ids| weight_source.select(ids),
            oboro_prover::sample_salt_levels(rng, weight_anchor.levels[1..].iter().map(leaf_count))
                .map_err(oboro_prover::ProverError::from)?,
            backend,
        )?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let cap = cap.saturating_sub(obrs.len());
        let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        pcs.encode_compact_into(
            &weight_anchor.levels,
            &weight_anchor.source_ids,
            SourceKind::M31,
            Some(weight_layout),
            &nested,
            &mut obpo,
        )?;
        let len = (obpo.len() - HEADER_BYTES) as u64;
        obpo[8..16].copy_from_slice(&len.to_le_bytes());
        profile::add(profile::WEIGHT_OPEN, started);
        Ok(SuccinctSessionTileReceipt {
            obry_frames,
            obrs,
            obpo,
        })
    }

    /// Verify all windows and both compact PCS openings against pinned OBRY frames.
    /// The caller must include each returned budget in the session union.
    pub fn verify_windowed_session_tile(
        &self,
        cohorts: &[SuccinctVerifyCohort<'_>],
        replies: usize,
        obrs: &[u8],
        obpo: &[u8],
        limits: &WireLimits,
    ) -> Result<WindowedBudget, OboroError> {
        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        super::super::wire::check_size(obrs.len().saturating_add(obpo.len()), cap)?;
        let mut cur = open_frame(obrs, OBRS_MAGIC, OBRS_VERSION, cap)?;
        let log_window = cur.read_u8()?;
        let mut wcur = open_frame(obpo, OBPO_MAGIC, 3, cap)?;
        let weight_body = wcur.read_exact(wcur.remaining())?;
        if weight_body.is_empty() {
            return Err(invalid("empty weight opening"));
        }
        let (inputs, served) = self.prepare_verification(cohorts, replies, limits)?;
        let flags = session_flags(replies);
        let ranges = partition(inputs.activations.len(), self.row_bits()?, log_window)?;
        let (proof, stack, pcs_body) = read_records(cur, &ranges, self, flags, limits)?;
        stack.check_blocks(&proof, limits)?;
        let (weight_anchor, weight_layout) = self.windowed_weight(limits)?;
        let budget = WindowedBudget::tile(&weight_anchor, &stack)?;
        let mut tr = stack.transcript(&weight_anchor, &inputs, log_window, flags)?;
        let cells: Vec<_> = ranges
            .iter()
            .zip(&proof.windows)
            .map(|(r, p)| ServedWindow {
                anchor: self,
                served: &served[r.clone()],
                grids: &inputs.grids[r.clone()],
                proof: p,
            })
            .collect();
        let oracles: Vec<_> = cells
            .iter()
            .map(|c| c as &dyn RoundingOutputOracle)
            .collect();
        let opening =
            verify_windowed_bf16_rounding(&mut tr, &proof.windows, &proof.weight_values, &oracles)?;
        drop(served);
        let root = proof.windows[0].wit_root;
        let weights = stack.weights(&opening);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        stack
            .claim(root, opening.claim.value, &weights)
            .verify_encoded_compact(&mut tr, pcs_body, Some(stack.layout), &nested)?;
        let factors = Factors::new(
            self,
            &inputs,
            &ranges,
            &stack,
            &opening.claim.r_idx,
            opening.claim.z,
        )?;
        let (rows, cols, value) = factors.combine(opening.lambda, &proof.weight_values);
        let mut tr =
            weight_transcript(&weight_anchor, &inputs, &root, obrs, &opening, value, flags)?;
        weight_anchor
            .claim(&rows, &cols, value)
            .verify_encoded_compact(&mut tr, weight_body, Some(weight_layout), &nested)?;
        Ok(budget)
    }
}

#[test]
#[cfg(feature = "proving")]
fn exact_product_extent_precedes_allocation_and_untrusted_depth() {
    for h in [0, 1, 7, 27] {
        let proof = ProductProof {
            root: F::Z,
            layers: (0..h)
                .map(|d| ProductLayer {
                    rounds: vec![[F::ONE, F::Z]; d],
                    children: [F::ZERO, F::ONE],
                })
                .collect(),
        };
        let mut bytes = Vec::new();
        write_product(&proof, &mut bytes).unwrap();
        assert_eq!(bytes.len(), 1 + 62 * (1 + h * (h + 1)));
        let read = |b: &[u8], len| {
            let mut c = WireCursor::new(b);
            let p = read_product(&mut c, len)?;
            c.ensure_empty(None)?;
            Ok::<_, OboroError>(p)
        };
        assert_eq!(read(&bytes, 1 << h).unwrap(), proof);
        for n in [0, 3, 2 << h, 1 << 28] {
            assert!(read(&bytes, n).is_err());
        }
        assert!(read(&bytes[..bytes.len() - 1], 1 << h).is_err());
        bytes.push(0);
        assert!(read(&bytes, 1 << h).is_err());
        bytes.pop();
        bytes[0] = 255;
        assert!(read(&bytes, 1 << h).is_err());
        bytes[0] = h as u8;
        bytes[1..5].fill(0xff);
        assert!(read(&bytes, 1 << h).is_err());
    }
}

#[test]
fn second_window_corrections_bind_the_first_lookup_challenge() {
    use crate::public_bf16_model::{projection_role, tile_templates};
    let limits = WireLimits::default();
    let grid = Bf16DigitGrid::from_words(&[0x2f01, 0x3f80]).unwrap();
    let (anchor, _) = tile_templates(projection_role(0).unwrap(), grid, [0x53; 64]).unwrap()[0]
        .windowed_weight(&limits)
        .unwrap();
    let inputs = SessionInputs {
        activations: vec![&[]; 2],
        grids: vec![grid; 2],
        hc: [0x11; 64],
        hy: [0x22; 64],
    };
    let challenge = |lists: [&[u8]; 2]| -> F {
        let shapes = lists.map(|bytes| Shape {
            padded: anchor.rows,
            columns: 8,
            corrections: PublicCarryCorrections::decode(
                bytes,
                anchor.rows,
                5,
                anchor.k,
                CarryRegime::Narrow16,
                anchor.rows,
            )
            .unwrap(),
        });
        let stack = Stack::new(shapes.into(), &limits).unwrap();
        let mut tr = stack
            .transcript(&anchor, &inputs, 12, session_flags(1))
            .unwrap();
        tr.absorb_phase1_root(b"rounding-witness-root", &[3; 64])
            .unwrap();
        tr.begin_lookup_phase(&[4; 64], 0).unwrap();
        tr.squeeze_lookup_challenge(b"rfc0015-alpha-16").unwrap()
    };
    let plus = &1u32.to_le_bytes();
    let minus = &(1u32 | 1 << 31).to_le_bytes();
    let expected = challenge([&[], plus]);
    assert_ne!(expected, challenge([&[], minus]));
    assert_ne!(expected, challenge([plus, &[]]));
    assert_ne!(expected, challenge([&[], &[]]));
}

#[test]
fn registered_domain_survives_the_windowed_schedule_change() {
    use crate::public_bf16_model::{projection_role, tile_templates};
    let limits = WireLimits::default();
    let grid = Bf16DigitGrid::from_words(&[0x2f01, 0x3f80]).unwrap();
    let mut registered = tile_templates(projection_role(0).unwrap(), grid, [0x53; 64])
        .unwrap()
        .remove(0);
    registered.root = [0x31; 64];
    let (weight, layout) = registered.windowed_weight(&limits).unwrap();
    assert_eq!(weight.root, registered.root);
    assert_eq!(weight.levels[0], registered.levels[0]);
    assert_eq!(weight.source_ids, [16, 17, 18, 19, 20]);
    assert_eq!(layout, registered.compact_l0_layout().unwrap());
    assert_eq!(
        weight
            .levels
            .iter()
            .map(|l| (l.log_cols, l.blowup_bits, l.q_queries))
            .collect::<Vec<_>>(),
        [
            (18, 1, 1500),
            (15, 2, 906),
            (12, 2, 906),
            (10, 2, 906),
            (2, 1, 906)
        ]
    );
    let shapes = (0..20)
        .map(|_| Shape {
            padded: 1 << 21,
            columns: 29,
            corrections: PublicCarryCorrections::default(),
        })
        .collect();
    let stack = Stack::new(shapes, &limits).unwrap();
    let first = &stack.levels[0];
    assert_eq!(
        (first.log_cols, first.blowup_bits, first.q_queries),
        (20, 1, 1430)
    );
    let budget = WindowedBudget::tile(&weight, &stack).unwrap();
    let mut total = WindowedBudget::default();
    for _ in 0..336 {
        total.include(budget).unwrap();
    }
    assert!(total.interactive_bits() > 364.0);
    registered.source_ids[0] = u32::MAX - 3;
    assert!(registered.validate_portable_compact(&limits).is_ok());
    assert!(registered.windowed_weight(&limits).is_err());
}
