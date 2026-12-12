//! RFC-0015 public rounding. The device holds the unified sumcheck tables
//! and the fraction or product trees. Only the Rust prover owns the transcript and proof messages.

use oboro_core::{ChallengePhase, Ext16M31 as F, Transcript512, M31};
use oboro_cuda::{
    CarryCollapseGkrSession, CudaError, GpuKernelBackend, ProductSession, QuadSession, QuadWindow,
    UnifiedCell, UnifiedInput, UnifiedSession,
};
use oboro_ir::native_fp::carry_collapse::{
    eval_cubic, eval_eq_point, CarryCollapseWitness, CellMleEvals, FractionLayerProof,
    FractionPair, HostRoundingProver, ProductEvaluator, QuadEvaluator, RangeLookupGkrProof,
    RoundingPoints, RoundingProver, UnifiedEvaluator, MAX_LOOKUP_PARTITION_SIZE,
};
use oboro_ir::IrError;

// Keep small trees on the host to avoid a device handshake for every round.
// This is a dispatch policy, independent of the witness and transcript.
const MIN_RESIDENT_QUERIES: usize = 1 << 12;

/// Prove public rounding with a resident backend when available. Once a session
/// is requested, only an explicit `Ok(None)` permits host fallback.
pub struct BackendRoundingProver<'a>(pub &'a dyn GpuKernelBackend);

impl RoundingProver for BackendRoundingProver<'_> {
    fn evaluate_m31_columns(
        &self,
        columns: &[&[M31]],
        points: &[&[F]],
    ) -> Result<Option<Vec<Vec<F>>>, IrError> {
        if columns.first().map_or(0, |col| col.len()) < MIN_RESIDENT_QUERIES {
            return Ok(None);
        }
        self.0
            .evaluate_m31_columns(columns, points)
            .map_err(device_error)
    }

    fn product(
        &self,
        queries: &[M31],
        padded_len: usize,
        alpha: F,
    ) -> Result<Option<Box<dyn ProductEvaluator + '_>>, IrError> {
        if padded_len < MIN_RESIDENT_QUERIES {
            return Ok(None);
        }
        let session = self
            .0
            .product_session(queries, padded_len, alpha)
            .map_err(device_error)?;
        Ok(session.map(|s| Box::new(Product(s)) as Box<dyn ProductEvaluator>))
    }

    fn quad(
        &self,
        witnesses: &[CarryCollapseWitness],
        points: &[RoundingPoints],
        col_powers: &[F],
        eta16: F,
        eta14: F,
    ) -> Result<Option<Box<dyn QuadEvaluator + '_>>, IrError> {
        if witnesses.len() != points.len() {
            return Err(invalid("wrong quadratic point count"));
        }
        let columns: Vec<_> = witnesses
            .iter()
            .map(CarryCollapseWitness::committed_columns)
            .collect();
        let windows: Vec<_> = columns
            .iter()
            .zip(points)
            .map(|(columns, p)| QuadWindow {
                columns,
                s: &p.s,
                lut16: &p.lut16,
                lut14: p.lut14.as_deref(),
            })
            .collect();
        let session = self
            .0
            .quad_session(&windows, col_powers, eta16, eta14)
            .map_err(device_error)?;
        Ok(session.map(|s| Box::new(Quad(s)) as Box<dyn QuadEvaluator>))
    }

    fn unified(
        &self,
        witness: &CarryCollapseWitness,
        r: &[F],
        tau: &[F],
        z_pows: &[F],
        linear: &[F],
        bias: F,
    ) -> Result<Option<Box<dyn UnifiedEvaluator + '_>>, IrError> {
        if witness.padded_rows < MIN_RESIDENT_QUERIES {
            return Ok(None);
        }
        let started = std::time::Instant::now();
        let cells = witness
            .cells
            .get(..witness.live_rows)
            .ok_or_else(|| invalid("missing public rounding cells"))?
            .iter()
            .map(|c| {
                Ok(UnifiedCell {
                    l_start: u8::try_from(c.l_start)
                        .map_err(|_| invalid("invalid lower digit offset"))?,
                    l_digits: c.l_digits,
                    u_top: u8::try_from(c.u_top).map_err(|_| invalid("invalid top limb"))?,
                    mode: c.mode as u8,
                    m_top: u16::try_from(c.m_top).map_err(|_| invalid("invalid top bound"))?,
                })
            })
            .collect::<Result<Vec<_>, IrError>>()?;
        let input = UnifiedInput {
            cells: &cells,
            columns: &witness.committed_columns(),
            r,
            tau,
            z_pows,
            linear,
            bias,
            u_limbs: witness.u_limbs,
        };
        let cells_us = started.elapsed().as_micros();
        let Some(session) = self.0.unified_session(input).map_err(device_error)? else {
            return Ok(None);
        };
        Ok(Some(Box::new(Unified {
            session,
            limbs: witness.u_limbs,
            cells_us,
            init_us: started.elapsed().as_micros() - cells_us,
            round_us: Vec::new(),
            fold_us: Vec::new(),
        })))
    }

    fn prove_range(
        &self,
        tr: &mut Transcript512,
        label: &[u8],
        queries: &[M31],
        live_len: usize,
        alpha: F,
    ) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
        let len = queries.len();
        if !(MIN_RESIDENT_QUERIES..=MAX_LOOKUP_PARTITION_SIZE).contains(&len)
            || !len.is_power_of_two()
        {
            return HostRoundingProver.prove_range(tr, label, queries, live_len, alpha);
        }
        if !(1..=len).contains(&live_len) || queries[live_len..].iter().any(|&v| v != M31::ZERO) {
            return Err(invalid("invalid padded range queries"));
        }
        let Some(mut session) = self
            .0
            .carry_collapse_gkr_session(queries, alpha)
            .map_err(device_error)?
        else {
            return HostRoundingProver.prove_range(tr, label, queries, live_len, alpha);
        };
        prove_resident(tr, label, len.ilog2() as usize, session.as_mut())
    }
}

struct Product<'a>(Box<dyn ProductSession + 'a>);

impl ProductEvaluator for Product<'_> {
    fn root(&self) -> F {
        self.0.root()
    }
    fn begin_layer(&mut self, point: &[F]) -> Result<(), IrError> {
        self.0.begin_layer(point).map_err(device_error)
    }
    fn round(&mut self, previous: Option<F>) -> Result<[F; 2], IrError> {
        self.0.round(previous).map_err(device_error)
    }
    fn children(&mut self, last: Option<F>) -> Result<[F; 2], IrError> {
        self.0.children(last).map_err(device_error)
    }
}

struct Quad<'a>(Box<dyn QuadSession + 'a>);

impl QuadEvaluator for Quad<'_> {
    fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, IrError> {
        self.0.round(previous).map_err(device_error)
    }

    fn terminals(&mut self, last: F) -> Result<Vec<F>, IrError> {
        self.0.terminals(last).map_err(device_error)
    }

    fn combine(&mut self, weights: &[F]) -> Result<Vec<F>, IrError> {
        self.0.combine(weights).map_err(device_error)
    }
}

struct Unified<'a> {
    session: Box<dyn UnifiedSession + 'a>,
    limbs: usize,
    cells_us: u128,
    init_us: u128,
    round_us: Vec<u128>,
    fold_us: Vec<u128>,
}

impl UnifiedEvaluator for Unified<'_> {
    fn v_l(&self) -> F {
        self.session.v_l()
    }

    fn round(&mut self) -> Result<[[F; 3]; 5], IrError> {
        let started = std::time::Instant::now();
        let result = self.session.round().map_err(device_error);
        self.round_us.push(started.elapsed().as_micros());
        result
    }

    fn fold(&mut self, r: F) -> Result<(), IrError> {
        let started = std::time::Instant::now();
        let result = self.session.fold(r).map_err(device_error);
        self.fold_us.push(started.elapsed().as_micros());
        result
    }

    fn terminal(&mut self) -> Result<CellMleEvals, IrError> {
        let v_l = self.v_l();
        let started = std::time::Instant::now();
        let v = self.session.terminal().map_err(device_error)?;
        eprintln!(
            "unified_us {} {} {} {:?} {:?}",
            self.cells_us,
            self.init_us,
            started.elapsed().as_micros(),
            self.round_us,
            self.fold_us
        );
        if v.len() != 8 + 2 * self.limbs {
            return Err(invalid("wrong unified terminal extent"));
        }
        let (ge, lt) = v[8..].split_at(self.limbs);
        if v[4] + v[5] + v[6] != v[7] || ge.iter().zip(lt).any(|(&a, &b)| a + b != v[7]) {
            return Err(invalid("inconsistent folded rounding selectors"));
        }
        // w_lin and eq_tau are independently recomputed from authenticated columns and challenges.
        Ok(CellMleEvals {
            v_l,
            eq_live: v[0],
            h_dtop: v[2],
            h_aux: v[3],
            h_co: v[4],
            h_cc: v[5],
            h_oo: v[6],
            h_ge_u: ge.to_vec(),
            h_lt_u: lt.to_vec(),
            m_top_minus_one_at_lut16: F::ZERO,
        })
    }
}

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidLookup { reason }
}

fn device_error(error: CudaError) -> IrError {
    invalid(match error {
        CudaError::InvalidKernelShape { reason } | CudaError::KernelLaunchFailed { reason } => {
            reason
        }
        CudaError::HbmBudgetExceeded { .. } => "resident rounding exceeds the HBM budget",
        CudaError::AllocationFailed => "resident rounding allocation failed",
        CudaError::HostDmaTransferFailed => "resident rounding transfer failed",
        _ => "resident rounding session failed",
    })
}

fn absorb<const N: usize>(
    tr: &mut Transcript512,
    label: &[u8],
    values: [F; N],
) -> Result<(), IrError> {
    tr.absorb_bytes(label, values.map(F::to_le_bytes).as_flattened())?;
    Ok(())
}

fn prove_resident(
    tr: &mut Transcript512,
    label: &[u8],
    depth: usize,
    session: &mut dyn CarryCollapseGkrSession,
) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
    let (num, den) = session.root();
    if den == F::ZERO {
        return Err(invalid("zero range lookup root denominator"));
    }
    let root = FractionPair { num, den };
    absorb(tr, label, [num, den])?;
    let mut parent = root;
    let mut layers = Vec::with_capacity(depth);
    let mut point_lsb = Vec::with_capacity(depth);
    let mut next = Vec::with_capacity(depth);

    for d in 0..depth {
        let mut rounds = Vec::with_capacity(d);
        next.clear();
        let terminal = if d == 0 {
            None
        } else {
            absorb(tr, b"rfc0015-gkr-parent", [parent.num, parent.den])?;
            let eta = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")?;
            session.begin_layer(&point_lsb, eta).map_err(device_error)?;
            let mut claim = parent.combine(eta);
            for _ in 0..d {
                let [m0, m2, m3] = session.round().map_err(device_error)?;
                let msg = [m0, claim - m0, m2, m3];
                absorb(tr, b"rfc0015-gkr-cubic", msg)?;
                let r = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")?;
                session.fold(r).map_err(device_error)?;
                claim = eval_cubic(msg, r);
                rounds.push(msg);
                next.push(r);
            }
            Some((eta, claim))
        };

        let [left, right] = session
            .children()
            .map_err(device_error)?
            .map(|(num, den)| FractionPair { num, den });
        let joined = left.join(right);
        if let Some((eta, claim)) = terminal {
            if claim != eval_eq_point(&point_lsb, &next) * joined.combine(eta) {
                return Err(invalid("fraction GKR terminal gate mismatch"));
            }
        } else if joined != root {
            return Err(invalid("fraction tree root join mismatch"));
        }
        // The verifier independently checks the mixed denominator against the
        // committed columns. Re-evaluating the query MLE here would rescan N rows.
        if d + 1 == depth && (left.num != F::ONE || right.num != F::ONE) {
            return Err(invalid(
                "unweighted fraction leaves must have unit numerators",
            ));
        }
        absorb(
            tr,
            b"rfc0015-gkr-children",
            [left.num, left.den, right.num, right.den],
        )?;
        let branch = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-branch")?;
        parent = left.mix(right, branch);
        next.insert(0, branch);
        core::mem::swap(&mut point_lsb, &mut next);
        layers.push(FractionLayerProof {
            rounds,
            children: [left, right],
        });
    }
    Ok((RangeLookupGkrProof { root, layers }, point_lsb))
}

#[cfg(test)]
mod tests;
