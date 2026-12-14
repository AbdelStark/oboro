//! OBORO-RFC-0021 CPU reference with a real Policy 3 opening.
//! Test-only typed messages use a distinct transcript domain. There is no
//! public wire decoder or session mode. The receiver has no weight rows.
use oboro::core::{
    sha512, ArithmeticProfile, ChallengePhase, Ext16M31 as F, ObroHeader, RegimeFlags,
    Transcript512, WireLimits,
};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::{
    bf16_dot,
    input_slices::{InputSlices, PlaneNorm},
    Bf16DigitGrid,
};
use oboro::pcs::{
    interlevel::{
        require_composed_recursive_budget, PublicRecursiveClaim, PublicRecursiveProof, SourceKind,
    },
    LigeritoLevelSpec,
};
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::Bf16ProjectionAnchor;

const K: usize = 7;
const ROWS: usize = 5;
const REPLIES: usize = 2;
const COHORTS: usize = 2;
const POSITIONS: usize = REPLIES * COHORTS; // One position per test cohort.

struct Registry {
    anchor: Bf16ProjectionAnchor,
    norms: Vec<PlaneNorm>,
    pin: [u8; 64],
}
struct Statement {
    context: [u8; 64],
    input: [u16; K],
}
#[derive(Clone)]
struct Report {
    cut: u8,
    widths: Vec<u8>,
    claims: Vec<i32>,
}

struct Fixture {
    registry: Registry,
    source: Bf16DigitSource,
    statements: [Statement; POSITIONS],
    reports: [Report; POSITIONS],
    expected: Vec<Vec<u16>>,
}

fn pin(anchor: &Bf16ProjectionAnchor, norms: &[PlaneNorm]) -> [u8; 64] {
    let mut bytes = anchor.encode(&WireLimits::default()).unwrap();
    for n in norms {
        bytes.push(n.max);
        bytes.extend(n.one.to_le_bytes());
        bytes.extend(n.squared.to_le_bytes());
    }
    sha512(&bytes)
}

fn fixture(d: usize) -> Fixture {
    fixture_with_negative_row(d, 1)
}

fn fixture_weights(d: usize, negative_row: usize) -> Vec<u16> {
    // Independent padding on all three axes for d=3.
    let mut w = vec![0x3f80; ROWS * K];
    w[0] = ((127 - 7 * (d - 1)) as u16) << 7;
    w[negative_row * K + 2] = 0xbf80;
    w
}

fn fixture_with_negative_row(d: usize, negative_row: usize) -> Fixture {
    let w = fixture_weights(d, negative_row);
    let grid = Bf16DigitGrid::from_words(&w).unwrap();
    assert_eq!(grid.len(), d);
    let level = |level, log_rows, log_cols| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: 1800,
        cap_depth: 2,
        blowup_bits: 1,
    };
    let levels = vec![
        level(0, 2 + d.next_power_of_two().ilog2(), 4),
        level(1, 2, 2),
    ];
    // Deterministic, distinct salts only for these constructive test vectors.
    let salts = (0..32u8).map(|i| sha512(&[16, i])).collect();
    let source =
        Bf16DigitSource::build(&CpuReferenceGpuBackend, &w, K, grid, &levels[0], 16, salts)
            .unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: source.tree.root(),
        raw_sha512: sha512(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()),
        rows: ROWS,
        k: K,
        low_output_bits: 1,
        weight_grid: grid,
        levels,
        source_ids: vec![16, 17],
    };
    let norms = PlaneNorm::from_tile(grid, &w, K).unwrap();
    let registry = Registry {
        pin: pin(&anchor, &norms),
        anchor,
        norms,
    };
    let statements = std::array::from_fn(|p| {
        let mut input = [0x3f80; K];
        input[1] = 0x3880; // 2^-14
        if p % COHORTS != 0 {
            input[K - 1] = 0xbf80;
        }
        Statement {
            context: sha512(&[(p / COHORTS) as u8, (p % COHORTS) as u8]),
            input,
        }
    });
    let reports = std::array::from_fn(|p| {
        let (cut, widths) = if p == POSITIONS - 1 {
            (0, vec![])
        } else if p % COHORTS == 0 {
            (0, vec![10; 7])
        } else {
            (2, vec![9; 8])
        };
        let plan = if widths.is_empty() {
            InputSlices::diagonals(grid, &statements[p].input)
        } else {
            InputSlices::new(grid, &registry.norms, &statements[p].input, cut, &widths)
        }
        .unwrap();
        let mut claims = Vec::new();
        for row in w.chunks_exact(K) {
            for group in plan.groups() {
                let mut sum = 0;
                for (j, &word) in row.iter().enumerate() {
                    for (i, digit) in grid.nonzero_digits(word).unwrap() {
                        sum += i32::from(digit) * i32::from(group[i * K + j]);
                    }
                }
                claims.push(sum);
            }
        }
        Report {
            cut,
            widths,
            claims,
        }
    });
    let expected = statements
        .iter()
        .map(|s| {
            w.chunks_exact(K)
                .map(|row| bf16_dot(row, &s.input).unwrap().bits)
                .collect()
        })
        .collect();
    Fixture {
        registry,
        source,
        statements,
        reports,
        expected,
    }
}

fn equality(tr: &mut Transcript512, bits: u32, label: &[u8]) -> Vec<F> {
    let mut table = vec![F::ONE];
    for _ in 0..bits {
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, label).unwrap();
        let n = table.len();
        for i in 0..n {
            let w = table[i] * r;
            table[i] -= w;
            table.push(w);
        }
    }
    table
}

// At a node this product formula needs no division by a challenge difference.
fn basis(n: usize, r: F) -> Vec<F> {
    (0..n)
        .map(|i| {
            let (mut numerator, mut denominator) = (F::ONE, F::ONE);
            for j in 0..n {
                if i != j {
                    numerator *= r - F::from_i64(j as i64);
                    denominator *= F::from_i64(i as i64 - j as i64);
                }
            }
            numerator * denominator.inv().unwrap()
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
enum Reject {
    Pin,
    Arithmetic,
    Length,
    Sum,
    Opening,
}

struct Fold {
    tr: Transcript512,
    lo: Vec<F>,
    hi: Vec<F>,
    inputs: Vec<Vec<F>>,
    value: F,
    outputs: Vec<Vec<u16>>,
}

// The entire fixture, including all reports, is immutably borrowed
// through the reduction. Production streaming also needs a second-read pin.
fn fold(
    reg: &Registry,
    statements: &[Statement; POSITIONS],
    reports: &[Report; POSITIONS],
) -> Result<Fold, Reject> {
    let a = &reg.anchor;
    if reg.pin != pin(a, &reg.norms) {
        return Err(Reject::Pin);
    }
    let d = a.weight_grid.len();
    let row_bits = ROWS.next_power_of_two().ilog2();
    require_composed_recursive_budget::<F>(&a.levels, row_bits + 15 + 2 * (d as u32 - 1)).unwrap();
    let mut tr = Transcript512::new(b"OBORO-nc30-typed-slices-ext16-v1");
    let flags = RegimeFlags::from_bits_checked(RegimeFlags::B_SYNC).unwrap();
    tr.absorb_wire_header(&ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode())
        .unwrap();
    tr.absorb_bytes(
        b"public-arithmetic",
        &[ArithmeticProfile::NativeBf16Ziv as u8],
    )
    .unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", &a.root)
        .unwrap();
    tr.absorb_digest(b"norm-catalog", &reg.pin).unwrap();
    tr.absorb_u64(b"session-replies", REPLIES as u64).unwrap();
    tr.absorb_u64(b"reply-cohorts", POSITIONS as u64).unwrap();
    let mut outputs = Vec::new();
    let mut plans = Vec::new();
    for (p, (s, report)) in statements.iter().zip(reports).enumerate() {
        let plan = if report.widths.is_empty() && report.cut == 0 {
            InputSlices::diagonals(a.weight_grid, &s.input)
        } else {
            InputSlices::new(
                a.weight_grid,
                &reg.norms,
                &s.input,
                report.cut,
                &report.widths,
            )
        }
        .map_err(|_| Reject::Arithmetic)?;
        outputs.push(
            plan.unverified_outputs(ROWS, &report.claims)
                .map_err(|_| Reject::Arithmetic)?,
        );
        tr.absorb_u64(b"global-index", p as u64).unwrap();
        tr.absorb_digest(b"context", &s.context).unwrap();
        let words: Vec<_> = s.input.iter().flat_map(|x| x.to_le_bytes()).collect();
        tr.absorb_digest(b"input", &sha512(&words)).unwrap();
        let mut bytes = vec![report.cut, report.widths.len() as u8];
        bytes.extend(&report.widths);
        bytes.extend(report.claims.iter().flat_map(|x| x.to_le_bytes()));
        tr.absorb_digest(b"claims", &sha512(&bytes)).unwrap();
        plans.push(plan);
    }
    let lo = equality(&mut tr, a.low_output_bits, b"low-output-coordinate");
    let hi = equality(
        &mut tr,
        row_bits - a.low_output_bits,
        b"high-output-coordinate",
    );
    let alpha = F::outer_product(&hi, &lo);
    let z: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"group").unwrap();
    let mut value = F::ZERO;
    let mut inputs = vec![vec![F::ZERO; K]; d];
    for (p, (plan, report)) in plans.iter().zip(reports).enumerate() {
        // Only position zero of the whole statement has a fixed coefficient.
        let mut scalar = if p == 0 {
            F::ONE
        } else {
            tr.squeeze_ext(ChallengePhase::Sumcheck, b"position")
                .unwrap()
        };
        let stride = plan.groups().len();
        for (g, group) in plan.groups().enumerate() {
            for (row, &weight) in report.claims.chunks_exact(stride).zip(&alpha) {
                value += scalar * weight * F::from_i64(i64::from(row[g]));
            }
            for (dst, terms) in inputs.iter_mut().zip(group.chunks_exact(K)) {
                for (acc, &digit) in dst.iter_mut().zip(terms) {
                    *acc += scalar * F::from_i64(i64::from(digit))
                }
            }
            scalar *= z;
        }
    }
    Ok(Fold {
        tr,
        lo,
        hi,
        inputs,
        value,
        outputs,
    })
}

fn interpolate_columns(rows: &[Vec<F>], coefficients: &[F]) -> Vec<F> {
    assert_eq!(rows.len(), coefficients.len());
    let mut out = vec![F::ZERO; K];
    for (row, &w) in rows.iter().zip(coefficients) {
        for (dst, &term) in out.iter_mut().zip(row) {
            *dst += w * term;
        }
    }
    out
}

impl Fold {
    fn message(&self, packed: &[i8]) -> Vec<F> {
        let d = self.inputs.len();
        let alpha = F::outer_product(&self.hi, &self.lo);
        let mut weights = vec![vec![F::ZERO; K]; d];
        for (i, dst) in weights.iter_mut().enumerate() {
            for (o, &w) in alpha.iter().enumerate().take(ROWS) {
                let first = (i * alpha.len() + o) * K.next_power_of_two();
                for (term, &digit) in dst.iter_mut().zip(&packed[first..first + K]) {
                    *term += w * F::from_i64(i64::from(digit));
                }
            }
        }
        (0..2 * d - 1)
            .map(|j| {
                let coeffs = basis(d, F::from_i64(j as i64));
                F::dot(
                    &interpolate_columns(&weights, &coeffs),
                    &interpolate_columns(&self.inputs, &coeffs),
                )
            })
            .collect()
    }

    fn plane_point(&mut self, message: &[F]) -> Result<F, Reject> {
        let d = self.inputs.len();
        if message.len() != 2 * d - 1 {
            return Err(Reject::Length);
        }
        if message[..d].iter().fold(F::ZERO, |s, &v| s + v) != self.value {
            return Err(Reject::Sum);
        }
        let bytes: Vec<_> = message.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tr.absorb_bytes(b"plane-sumcheck", &bytes).unwrap();
        let r = self
            .tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"plane-point")
            .unwrap();
        Ok(r)
    }

    fn reduce(&mut self, message: &[F]) -> Result<(Vec<F>, Vec<F>, F), Reject> {
        let r = self.plane_point(message)?;
        let coeffs = basis(self.inputs.len(), r);
        let mut rows = F::outer_product(&coeffs, &self.hi);
        rows.resize(rows.len().next_power_of_two(), F::ZERO);
        let mut input = interpolate_columns(&self.inputs, &coeffs);
        input.resize(K.next_power_of_two(), F::ZERO);
        let cols = F::outer_product(&self.lo, &input);
        let y = F::dot(&basis(message.len(), r), message);
        Ok((rows, cols, y))
    }
}

fn claim<'a>(
    reg: &'a Registry,
    rows: &'a [F],
    columns: &'a [F],
    value: F,
) -> PublicRecursiveClaim<'a, F> {
    PublicRecursiveClaim {
        levels: &reg.anchor.levels,
        source_ids: &reg.anchor.source_ids,
        source_kind: SourceKind::M31,
        root: reg.anchor.root,
        row_weights: rows,
        running_weights: columns,
        value,
    }
}

struct Proof {
    message: Vec<F>,
    opening: PublicRecursiveProof<F>,
}

fn prove(f: &Fixture, reports: &[Report; POSITIONS], alter_g: bool) -> Proof {
    let state = fold(&f.registry, &f.statements, reports).unwrap();
    let mut message = state.message(&f.source.packed);
    let d = f.registry.anchor.weight_grid.len();
    let actual = message[..d].iter().fold(F::ZERO, |s, &v| s + v);
    if alter_g {
        // Satisfy the verifier's sum with a forged polynomial, even
        // after changing the claims and recomputing the transcript.
        message[0] += state.value - actual + F::ONE;
        message[1] -= F::ONE;
    }
    open_for_message(f, state, message, alter_g)
}

fn open_for_message(f: &Fixture, mut state: Fold, message: Vec<F>, alter_g: bool) -> Proof {
    let (rows, columns, y) = state.reduce(&message).unwrap();
    let mut folded = vec![F::ZERO; columns.len()];
    for (row, &w) in f.source.packed.chunks_exact(columns.len()).zip(&rows) {
        for (dst, &v) in folded.iter_mut().zip(row) {
            *dst += w * F::from_i64(i64::from(v));
        }
    }
    let truth = F::dot(&folded, &columns);
    if alter_g {
        assert_ne!(truth, y)
    } else {
        assert_eq!(truth, y)
    }
    // Give the adversary an authentic opening at the point induced by
    // the forged G. The receiver checks the interpolated value itself.
    let salts = (0..8u8).map(|i| sha512(&[17, i])).collect();
    let opening = claim(&f.registry, &rows, &columns, truth)
        .open(
            &mut state.tr,
            &folded,
            &f.source.tree,
            &f.source.columns,
            vec![salts],
        )
        .unwrap();
    Proof { message, opening }
}

fn verify(
    reg: &Registry,
    statements: &[Statement; POSITIONS],
    reports: &[Report; POSITIONS],
    proof: &Proof,
) -> Result<Vec<Vec<u16>>, Reject> {
    let mut state = fold(reg, statements, reports)?;
    let (rows, cols, value) = state.reduce(&proof.message)?;
    claim(reg, &rows, &cols, value)
        .verify(&mut state.tr, &proof.opening)
        .map_err(|_| Reject::Opening)?;
    Ok(state.outputs)
}

#[test]
fn single_plane_and_non_dyadic_plane_counts_match_full_dots() {
    for d in [1, 3, 8] {
        let f = fixture(d);
        let proof = prove(&f, &f.reports, false);
        assert_eq!(proof.message.len(), 2 * d - 1);
        assert_eq!(
            verify(&f.registry, &f.statements, &f.reports, &proof).unwrap(),
            f.expected
        );
        for i in 0..d {
            for (j, &v) in basis(d, F::from_i64(i as i64)).iter().enumerate() {
                assert_eq!(v, if i == j { F::ONE } else { F::ZERO });
            }
        }
    }
}

pub(crate) use wire::reset_worker_coefficient;

pub(super) fn shifted_cohorts() {
    let f = fixture(3);
    let mut forged = f.reports.clone();
    assert_eq!(forged[0].claims[0], 0);
    assert_eq!(forged[0].claims, forged[COHORTS].claims);
    forged[0].claims[0] += 1;
    forged[COHORTS].claims[0] -= 1;
    // Resetting the position coefficient to one for each reply would
    // cancel these two errors exactly, for every row and group challenge.
    let state = fold(&f.registry, &f.statements, &forged).unwrap();
    assert_eq!(state.outputs, f.expected);
    let d = f.registry.anchor.weight_grid.len();
    let actual = state.message(&f.source.packed)[..d]
        .iter()
        .fold(F::ZERO, |s, &v| s + v);
    assert_ne!(state.value, actual);
    let proof = prove(&f, &forged, true);
    assert_eq!(
        verify(&f.registry, &f.statements, &forged, &proof),
        Err(Reject::Opening)
    );
}

#[test]
fn nc30_3_changed_polynomial_with_unchanged_sum_and_fresh_opening() {
    let f = fixture(3);
    let proof = prove(&f, &f.reports, true);
    assert_eq!(
        verify(&f.registry, &f.statements, &f.reports, &proof),
        Err(Reject::Opening)
    );
}

#[test]
fn nc30_4_pins_schedules_message_extent_and_actual_opening() {
    let mut f = fixture(3);
    let mut proof = prove(&f, &f.reports, false);
    f.registry.norms[0].one += 1;
    assert_eq!(
        verify(&f.registry, &f.statements, &f.reports, &proof),
        Err(Reject::Pin)
    );
    f.registry.norms[0].one -= 1;
    let mut truncated = f.reports.clone();
    truncated[0].widths.pop();
    assert_eq!(
        verify(&f.registry, &f.statements, &truncated, &proof),
        Err(Reject::Arithmetic)
    );
    let mut swapped = f.reports.clone();
    swapped.swap(0, 1);
    assert!(verify(&f.registry, &f.statements, &swapped, &proof).is_err());
    f.statements[POSITIONS - 1].context[0] ^= 1;
    assert!(verify(&f.registry, &f.statements, &f.reports, &proof).is_err());
    f.statements[POSITIONS - 1].context[0] ^= 1;
    proof.message.push(F::ZERO);
    assert_eq!(
        verify(&f.registry, &f.statements, &f.reports, &proof),
        Err(Reject::Length)
    );
    proof.message.pop();
    proof.opening.terminal[0] += F::ONE;
    assert_eq!(
        verify(&f.registry, &f.statements, &f.reports, &proof),
        Err(Reject::Opening)
    );
}

#[test]
fn nc30_5_cannot_substitute_a_complete_diagonal_mode() {
    // At five weight planes and three input planes the complete diagonal
    // mode has the same number of coefficients as the first seven groups.
    let f = fixture(5);
    let proof = prove(&f, &f.reports, false);
    let mut reports = f.reports.clone();
    let last = reports.last_mut().unwrap();
    assert_eq!(last.claims.len(), ROWS * 7);
    assert!(last.widths.is_empty());
    last.cut = 1;
    assert_eq!(
        verify(&f.registry, &f.statements, &reports, &proof),
        Err(Reject::Arithmetic)
    );
    let mut changed = f.reports.clone();
    changed[0].widths.clear();
    assert_eq!(changed[0].claims.len(), ROWS * 7);
    // The alternate shape is admissible and its reports are in range.
    // The transcript and reduction must still authenticate the choice.
    fold(&f.registry, &f.statements, &changed).unwrap();
    assert_eq!(
        verify(&f.registry, &f.statements, &changed, &proof),
        Err(Reject::Sum)
    );
    let mut changed = f.reports.clone();
    let last = changed.last_mut().unwrap();
    last.claims[0] = i32::MIN;
    assert_eq!(
        verify(&f.registry, &f.statements, &changed, &proof),
        Err(Reject::Arithmetic)
    );
}

#[test]
fn nc30_6_adaptive_plane_polynomial_cannot_keep_a_presampled_challenge() {
    let f = fixture(3);
    let bind = || fold(&f.registry, &f.statements, &f.reports).unwrap();
    let mut state = bind();
    let original = state.message(&f.source.packed);
    let r = state.plane_point(&original).unwrap();
    // With d=3 the four roots are legal. The correction preserves
    // G(0), G(1), G(2) and the evaluation at the already known point.
    let mut forged = original.clone();
    for (i, y) in forged.iter_mut().enumerate() {
        let t = F::from_i64(i as i64);
        *y += (t - r) * t * (t - F::ONE) * (t - F::from_i64(2));
    }
    assert_eq!(forged[..3], original[..3]);
    assert_ne!(forged, original);
    let evaluate = |point, values: &[F]| F::dot(&basis(values.len(), point), values);
    assert_eq!(evaluate(r, &forged), evaluate(r, &original));
    let fresh = bind().plane_point(&forged).unwrap();
    assert_ne!(fresh, r, "the plane point must bind the entire polynomial");
    assert_ne!(evaluate(fresh, &forged), evaluate(fresh, &original));
    let proof = open_for_message(&f, bind(), forged, true);
    assert_eq!(
        verify(&f.registry, &f.statements, &f.reports, &proof),
        Err(Reject::Opening)
    );
}

#[path = "input_slice_opening/wire.rs"]
mod wire;
pub(crate) use wire::{
    forged_final_retry, forged_norm_pin, omitted_signed_correction, stale_streamed_source,
    swapped_batched_frames, unsigned_midpoint,
};
pub(crate) use wire::{grouped, indexed};
