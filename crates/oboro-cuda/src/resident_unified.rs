//! RFC-0015 Stage A unified sumcheck. The host owns the transcript and
//! combines the five evaluation triples only after each device reduction.

use crate::carry_collapse_sumcheck::expand_eq_bounded;
use crate::gemv_tc::reserved_vec;
use crate::{
    cpu_cc_unified_cubic_round_n, CudaError, CARRY_COLLAPSE_MAX_DEPTH, CARRY_COLLAPSE_MAX_PARTITION,
};
use oboro_core::{Ext16M31 as F, Redacted, ZeroizeOnDrop, M31};

/// Eight-byte description of one live public rounding cell.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct UnifiedCell {
    pub l_start: u8,
    pub l_digits: [i8; 3],
    pub u_top: u8,
    /// 1 = closed/closed, 2 = open/open, 3 = closed/open.
    pub mode: u8,
    pub m_top: u16,
}

/// Compact input. The committed columns retain their canonical padded order
/// [d_limbs, d_top, aux, q_lo, optional q_hi]. The coefficients of d_top
/// and aux are zero. The signed bias is added to the linear combination.
#[derive(Clone, Copy)]
pub struct UnifiedInput<'a> {
    pub cells: &'a [UnifiedCell],
    pub columns: &'a [&'a [M31]],
    pub r: &'a [F],
    pub tau: &'a [F],
    pub z_pows: &'a [F],
    pub linear: &'a [F],
    pub bias: F,
    pub u_limbs: usize,
}

const BAD_INPUT: CudaError = CudaError::InvalidKernelShape {
    reason: "invalid public unified sumcheck input",
};
const BAD_ORDER: CudaError = CudaError::InvalidKernelShape {
    reason: "out-of-order unified sumcheck operation",
};

impl UnifiedInput<'_> {
    pub(crate) fn validate(&self) -> Result<usize, CudaError> {
        let depth = self.z_pows.len();
        let u = self.u_limbs;
        if !(2..=CARRY_COLLAPSE_MAX_DEPTH).contains(&depth)
            || u > (depth - 1) / 2
            || !(2..=CARRY_COLLAPSE_MAX_PARTITION).contains(&self.cells.len())
            || self.z_pows[0] != F::ONE
        {
            return Err(BAD_INPUT);
        }
        let rows = self.cells.len().next_power_of_two();
        let n = rows.ilog2() as usize;
        let narrow_cols = u + 2 + depth - 1;
        let wide_cols = narrow_cols + depth - 1;
        let cols = self.columns.len();
        let q14 = if cols == wide_cols {
            u + 2 * (depth - 1)
        } else {
            u
        };
        let largest_query = (depth + 1).max(q14).next_power_of_two();
        if (cols != narrow_cols && cols != wide_cols)
            || self.linear.len() != cols
            || self.linear[u] != F::ZERO
            || self.linear[u + 1] != F::ZERO
            || self.r.len() != n
            || self.tau.len() != n
            || self.columns.iter().any(|c| c.len() != rows)
            || largest_query > CARRY_COLLAPSE_MAX_PARTITION / rows
        {
            return Err(BAD_INPUT);
        }
        for cell in self.cells {
            if usize::from(cell.u_top) > u
                || !(1..=3).contains(&cell.mode)
                || !(1..=24_576).contains(&cell.m_top)
                || cell.l_digits.iter().enumerate().any(|(j, &digit)| {
                    digit == i8::MIN || (digit != 0 && usize::from(cell.l_start) + j >= depth)
                })
            {
                return Err(BAD_INPUT);
            }
        }
        Ok(rows)
    }
}

/// A checked Stage A descent. Exactly one message precedes each fold.
pub trait UnifiedSession {
    /// L_base evaluated at (r, z).
    fn v_l(&self) -> F;
    /// [base, ge, co, cc, oo] each evaluated at 0, 2 and 3.
    fn round(&mut self) -> Result<[[F; 3]; 5], CudaError>;
    /// Bind one low coordinate to the host transcript's challenge.
    fn fold(&mut self, r: F) -> Result<(), CudaError>;
    /// Consume the folded [eq_live, w_lin, h_dtop, h_aux, h_co, h_cc,
    /// h_oo, eq_tau, h_ge_u..., h_lt_u...] in kernel order.
    fn terminal(&mut self) -> Result<Vec<F>, CudaError>;
}

#[derive(PartialEq)]
enum Phase {
    Message,
    Fold,
    Terminal,
    Done,
}

/// Standalone test oracle. It expands even the round-zero witness into
/// extension coordinates, independently of the device's base-field fast path.
pub struct CpuUnifiedSession {
    tables: Redacted<Vec<F>>,
    rows: usize,
    u: usize,
    v_l: F,
    phase: Phase,
}

impl CpuUnifiedSession {
    pub fn new(input: UnifiedInput<'_>) -> Result<Self, CudaError> {
        let rows = input.validate()?;
        let u = input.u_limbs;
        let ext_count = 8 + 2 * u;
        let count = ext_count + 2 + u;
        let mut tables = Redacted::new(reserved_vec(count * rows)?);
        let all = tables.expose_secret_mut();
        all.resize(ext_count * rows, F::ZERO);
        for col in [u, u + 1].into_iter().chain(0..u) {
            all.extend(input.columns[col].iter().copied().map(F::from_m31));
        }
        let eq_r = Redacted::new(expand_eq_bounded(input.r)?);
        let eq_tau = Redacted::new(expand_eq_bounded(input.tau)?);
        let mut v_l = F::ZERO;
        for i in 0..rows {
            let eqt = eq_tau.expose_secret()[i];
            let mut lin = input.bias;
            for (&c, col) in input.linear.iter().zip(input.columns) {
                lin += c.scale_m31(col[i]);
            }
            all[rows + i] = lin;
            all[7 * rows + i] = eqt;
            let mut top = 0;
            if let Some(cell) = input.cells.get(i) {
                top = usize::from(cell.u_top);
                let eqr = eq_r.expose_secret()[i];
                let hd = eqr * input.z_pows[2 * top];
                all[i] = eqr;
                all[2 * rows + i] = hd;
                for (j, &digit) in cell.l_digits.iter().enumerate() {
                    if digit != 0 {
                        v_l += eqr
                            * input.z_pows[usize::from(cell.l_start) + j]
                                .scale_m31(M31::from_i64(i64::from(digit)));
                    }
                }
                match cell.mode {
                    1 => {
                        all[3 * rows + i] = hd.scale_m31(M31::new(u32::from(cell.m_top)));
                        all[5 * rows + i] = eqt;
                    }
                    2 => all[6 * rows + i] = eqt,
                    _ => all[4 * rows + i] = eqt,
                }
            } else {
                all[4 * rows + i] = eqt;
            }
            for j in 0..u {
                let col = if j >= top { 8 + j } else { 8 + u + j };
                all[col * rows + i] = eqt;
            }
        }
        Ok(Self {
            tables,
            rows,
            u,
            v_l,
            phase: Phase::Message,
        })
    }
}

impl UnifiedSession for CpuUnifiedSession {
    fn v_l(&self) -> F {
        self.v_l
    }

    fn round(&mut self) -> Result<[[F; 3]; 5], CudaError> {
        if self.phase != Phase::Message {
            return Err(BAD_ORDER);
        }
        let (ext, witness) = self
            .tables
            .expose_secret()
            .split_at((8 + 2 * self.u) * self.rows);
        let msg = cpu_cc_unified_cubic_round_n(ext, witness, self.rows / 2, self.u)?;
        self.phase = Phase::Fold;
        Ok(msg)
    }

    fn fold(&mut self, r: F) -> Result<(), CudaError> {
        if self.phase != Phase::Fold {
            return Err(BAD_ORDER);
        }
        // Each table has even length, so adjacent pairs never cross a column.
        let tables = self.tables.expose_secret_mut();
        let half = tables.len() / 2;
        for i in 0..half {
            let x = tables[2 * i];
            tables[i] = x + (tables[2 * i + 1] - x) * r;
        }
        F::zeroize_slice(&mut tables[half..]);
        tables.truncate(half);
        self.rows /= 2;
        self.phase = if self.rows == 1 {
            Phase::Terminal
        } else {
            Phase::Message
        };
        Ok(())
    }

    fn terminal(&mut self) -> Result<Vec<F>, CudaError> {
        if self.phase != Phase::Terminal {
            return Err(BAD_ORDER);
        }
        let count = 8 + 2 * self.u;
        let mut out = reserved_vec(count)?;
        out.extend_from_slice(&self.tables.expose_secret()[..count]);
        self.phase = Phase::Done;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuReferenceGpuBackend, GpuKernelBackend};

    #[test]
    fn checks_order_and_signs_at_smallest_depth() {
        let q = [M31::new(2), M31::new(3)];
        let cells = [
            UnifiedCell {
                l_start: 1,
                l_digits: [-127, 0, 0],
                u_top: 0,
                m_top: 9,
                mode: 1,
            },
            UnifiedCell {
                l_start: 0,
                l_digits: [0; 3],
                u_top: 0,
                m_top: 1,
                mode: 3,
            },
        ];
        let input = UnifiedInput {
            cells: &cells,
            columns: &[&q, &q, &q],
            r: &[F::ZERO],
            tau: &[F::ONE],
            z_pows: &[F::ONE, F::Z],
            linear: &[F::ZERO, F::ZERO, F::ONE],
            bias: -F::ONE,
            u_limbs: 0,
        };
        let backend: &dyn GpuKernelBackend = &CpuReferenceGpuBackend;
        assert!(backend.unified_session(input).unwrap().is_none());
        let mut session = CpuUnifiedSession::new(input).unwrap();
        assert_eq!(session.v_l(), F::from_i64(-127) * F::Z);
        assert!(session.fold(F::ZERO).is_err());
        assert!(session.terminal().is_err());
        let msg = session.round().unwrap();
        assert_eq!(msg[0][0], F::from_i64(21));
        assert!(session.round().is_err());
        session.fold(F::ZERO).unwrap();
        assert!(session.fold(F::ZERO).is_err());
        assert_eq!(
            session.terminal().unwrap(),
            vec![
                F::ONE,
                F::ONE,
                F::ONE,
                F::from_i64(9),
                F::ZERO,
                F::ZERO,
                F::ZERO,
                F::ZERO
            ]
        );
        assert!(session.terminal().is_err());
        assert!(session.round().is_err());

        let mut bad = cells;
        bad[0].l_digits[1] = 1;
        assert!(CpuUnifiedSession::new(UnifiedInput {
            cells: &bad,
            ..input
        })
        .is_err());
        assert!(CpuUnifiedSession::new(UnifiedInput {
            linear: &[F::ONE; 3],
            ..input
        })
        .is_err());
        assert!(CpuUnifiedSession::new(UnifiedInput { r: &[], ..input }).is_err());
    }
}
