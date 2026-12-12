//! Evaluate the public Stage A selectors independently of the prover backend.
//! At Boolean row (lo, hi), each equality and each pointwise product
//! of equalities factors as weight_lo[lo] * weight_hi[hi]. Accumulate
//! the low weights into cell buckets first, then scale each bucket once.
//! No inversions are needed, including at coordinates zero and one.

use super::{
    build_eq_table_lsb, cc_workers, invalid, powers, Bf16RoundingCell, CellBoundaryMode,
    CellMleEvals, IrError, PublicServedOutputOracle, F, M31,
};
use std::ops::Range;

// Factoring pays for the per-block bucket scales starting around 512 rows.
const DENSE_ROWS: usize = 1 << 8;

struct Weights {
    r: F,
    rs: F,
    ts: F,
    lut: F,
}

fn weights([r, tau, s, lut]: [&[F]; 4]) -> Vec<Weights> {
    let mut rs = vec![F::ZERO; r.len()];
    let mut ts = vec![F::ZERO; r.len()];
    F::mul_slices_into(r, s, &mut rs);
    F::mul_slices_into(tau, s, &mut ts);
    (0..r.len())
        .map(|i| Weights {
            r: r[i],
            rs: rs[i],
            ts: ts[i],
            lut: lut[i],
        })
        .collect()
}

fn point_weights(points: [&[F]; 4]) -> Vec<Weights> {
    let tables = points.map(build_eq_table_lsb);
    weights(tables.each_ref().map(Vec::as_slice))
}

impl PublicServedOutputOracle {
    /// Cells have already passed from_cells or witness.check_public_shape.
    pub(in super::super) fn evaluate_points(
        cells: &[Bf16RoundingCell],
        live_rows: usize,
        u_limbs: usize,
        carry_depth: usize,
        z: F,
        points: [&[F]; 4],
    ) -> Result<CellMleEvals, IrError> {
        if live_rows == 0
            || live_rows.checked_next_power_of_two() != Some(cells.len())
            || points
                .iter()
                .any(|p| p.len() != cells.len().ilog2() as usize)
        {
            return Err(invalid("oracle evaluation point dimension mismatch"));
        }
        if cells.len() <= DENSE_ROWS {
            let tables = points.map(build_eq_table_lsb);
            return Self::evaluate_tables(
                cells,
                live_rows,
                u_limbs,
                carry_depth,
                z,
                tables.each_ref().map(Vec::as_slice),
            );
        }

        // LSB-first points: a contiguous block varies exactly the low bits.
        let bits = points[0].len().div_ceil(2);
        let low = point_weights(points.map(|p| &p[..bits]));
        let high = point_weights(points.map(|p| &p[bits..]));
        let workers = cc_workers(cells.len(), 4096).min(high.len());
        let sum = reduce(high.len(), workers, |range| {
            let mut sum = Buckets::new(u_limbs, carry_depth);
            let mut local = Buckets::new(u_limbs, carry_depth);
            for h in range {
                let start = h * low.len();
                let block = &cells[start..start + low.len()];
                local.clear();
                local.accumulate(block, live_rows.saturating_sub(start), &low);
                sum.add_scaled(&local, &high[h]);
            }
            sum
        });
        Ok(sum.finish(z))
    }

    /// Existing full-table caller and the small-domain path. Bound temporary
    /// products per worker even when the caller supplied large dense tables.
    pub(in super::super) fn evaluate_tables(
        cells: &[Bf16RoundingCell],
        live_rows: usize,
        u_limbs: usize,
        carry_depth: usize,
        z: F,
        tables: [&[F]; 4],
    ) -> Result<CellMleEvals, IrError> {
        if live_rows == 0
            || live_rows.checked_next_power_of_two() != Some(cells.len())
            || tables.iter().any(|t| t.len() != cells.len())
        {
            return Err(invalid("oracle evaluation table dimension mismatch"));
        }
        let sum = reduce(cells.len(), cc_workers(cells.len(), 2048), |range| {
            let mut sum = Buckets::new(u_limbs, carry_depth);
            let stop = range.end;
            for start in range.step_by(DENSE_ROWS) {
                let end = (start + DENSE_ROWS).min(stop);
                let block = weights(tables.map(|t| &t[start..end]));
                sum.accumulate(&cells[start..end], live_rows.saturating_sub(start), &block);
            }
            sum
        });
        Ok(sum.finish(z))
    }
}

#[derive(Default)]
struct Buckets {
    l: Vec<F>,
    dtop: Vec<F>,
    aux: Vec<F>,
    utop: Vec<F>,
    cc: F,
    oo: F,
    m_top: F,
}

impl Buckets {
    fn new(limbs: usize, depth: usize) -> Self {
        Self {
            l: vec![F::ZERO; depth],
            dtop: vec![F::ZERO; limbs + 1],
            aux: vec![F::ZERO; limbs + 1],
            utop: vec![F::ZERO; limbs + 1],
            ..Self::default()
        }
    }

    fn clear(&mut self) {
        self.l.fill(F::ZERO);
        self.dtop.fill(F::ZERO);
        self.aux.fill(F::ZERO);
        self.utop.fill(F::ZERO);
        self.cc = F::ZERO;
        self.oo = F::ZERO;
        self.m_top = F::ZERO;
    }

    fn accumulate(&mut self, cells: &[Bf16RoundingCell], live: usize, weights: &[Weights]) {
        debug_assert_eq!(cells.len(), weights.len());
        for (i, (cell, w)) in cells.iter().zip(weights).enumerate() {
            self.utop[cell.u_top] += w.ts;
            if cell.m_top > 1 {
                self.m_top += w.lut.scale_m31(M31::new(cell.m_top - 1));
            }
            if i >= live {
                continue;
            }
            self.dtop[cell.u_top] += w.rs;
            for (off, &digit) in cell.l_digits.iter().enumerate() {
                if digit != 0 {
                    self.l[cell.l_start + off] += w.r.scale_m31(M31::from_i64(i64::from(digit)));
                }
            }
            match cell.mode {
                CellBoundaryMode::ClosedClosed => {
                    self.cc += w.ts;
                    self.aux[cell.u_top] += w.rs.scale_m31(M31::new(cell.m_top));
                }
                CellBoundaryMode::OpenOpen => self.oo += w.ts,
                CellBoundaryMode::ClosedOpen => {}
            }
        }
    }

    fn add_scaled(&mut self, other: &Self, w: &Weights) {
        F::add_scaled_slice(&mut self.l, &other.l, w.r);
        F::add_scaled_slice(&mut self.dtop, &other.dtop, w.rs);
        F::add_scaled_slice(&mut self.aux, &other.aux, w.rs);
        F::add_scaled_slice(&mut self.utop, &other.utop, w.ts);
        self.cc += other.cc * w.ts;
        self.oo += other.oo * w.ts;
        self.m_top += other.m_top * w.lut;
    }

    fn finish(self, z: F) -> CellMleEvals {
        let limbs = self.utop.len() - 1;
        let z2_pows = powers(z * z, limbs + 1);
        // The dtop buckets partition live rows. The utop buckets cover
        // all rows, with every padding row assigned to the CO mode.
        let eq_live = self.dtop.iter().fold(F::ZERO, |a, b| a + *b);
        let total = self.utop.iter().fold(F::ZERO, |a, b| a + *b);
        let mut prefix = F::ZERO;
        let mut h_ge_u = Vec::with_capacity(limbs);
        let mut h_lt_u = Vec::with_capacity(limbs);
        for &weight in &self.utop[..limbs] {
            prefix += weight;
            h_ge_u.push(prefix);
            h_lt_u.push(total - prefix);
        }
        CellMleEvals {
            v_l: F::dot(&self.l, &powers(z, self.l.len())),
            eq_live,
            h_dtop: F::dot(&self.dtop, &z2_pows),
            h_aux: F::dot(&self.aux, &z2_pows),
            h_co: total - self.cc - self.oo,
            h_cc: self.cc,
            h_oo: self.oo,
            h_ge_u,
            h_lt_u,
            m_top_minus_one_at_lut16: self.m_top,
        }
    }
}

fn reduce(len: usize, workers: usize, part: impl Fn(Range<usize>) -> Buckets + Sync) -> Buckets {
    if workers <= 1 {
        return part(0..len);
    }
    let per = len.div_ceil(workers);
    let part = &part;
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for start in (per..len).step_by(per) {
            jobs.push(scope.spawn(move || part(start..(start + per).min(len))));
        }
        let mut sum = part(0..per);
        let one = Weights {
            r: F::ONE,
            rs: F::ONE,
            ts: F::ONE,
            lut: F::ONE,
        };
        for job in jobs {
            sum.add_scaled(
                &job.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                &one,
            );
        }
        sum
    })
}

#[cfg(test)]
mod tests;
