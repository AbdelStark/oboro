//! Arithmetic for one unweighted binary fraction tree. The prover owns all
//! transcript operations and supplies a challenge only after absorbing a message.

use crate::carry_collapse_sumcheck::expand_eq_bounded;
use crate::gemv_tc::reserved_vec;
use crate::{cpu_cc_gkr_internal_cubic, CudaError};
use oboro_core::{Ext16M31 as F, Redacted, M31};

/// A single root-to-leaf descent for a power-of-two query count in [2, 2^27].
/// Layer zero has no rounds. Read its children directly after the root.
/// For each subsequent layer d, begin with d coordinates, then alternate
/// `round` and `fold` d times before consuming its children.
pub trait CarryCollapseGkrSession {
    /// Numerator and denominator of the root fraction.
    fn root(&self) -> (F, F);
    /// Initialize eq(point_lsb, .) and the numerator + eta * denominator claim.
    fn begin_layer(&mut self, point_lsb: &[F], eta: F) -> Result<(), CudaError>;
    /// Cubic evaluations at 0, 2 and 3. The host infers m(1) from the claim.
    fn round(&mut self) -> Result<[F; 3], CudaError>;
    /// Bind the low coordinate to the host transcript's challenge.
    fn fold(&mut self, r: F) -> Result<(), CudaError>;
    /// Consume both child fractions and advance to the next layer.
    fn children(&mut self) -> Result<[(F, F); 2], CudaError>;
}

#[derive(PartialEq)]
enum Phase {
    Layer,
    Message,
    Fold,
    Children,
    Done,
}

/// Standalone CPU oracle for testing a resident issuer. The default CPU
/// backend still delegates to the native prover. Here even the leaves are
/// explicit fractions, so the oracle is independent of the CUDA leaf fast path.
pub struct CpuCarryCollapseGkrSession {
    tree: Redacted<Vec<[F; 2]>>,
    eq: Redacted<Vec<F>>,
    state: Redacted<Vec<[F; 4]>>,
    eta: F,
    layer: usize,
    active: usize,
    phase: Phase,
}

impl CpuCarryCollapseGkrSession {
    /// Build a binary heap with root at index one and leaves at indices N..2N.
    pub fn new(queries: &[M31], alpha: F) -> Result<Self, CudaError> {
        let n = queries.len();
        if !(2..=1 << 27).contains(&n) || !n.is_power_of_two() {
            return Err(CudaError::InvalidKernelShape {
                reason: "resident GKR requires 2..=2^27 power-of-two queries",
            });
        }
        let mut tree = Redacted::new(reserved_vec(2 * n)?);
        let nodes = tree.expose_secret_mut();
        nodes.resize(n, [F::ZERO; 2]);
        nodes.extend(queries.iter().map(|&q| [F::ONE, alpha - F::from_m31(q)]));
        for i in (1..n).rev() {
            let [ln, ld] = nodes[2 * i];
            let [rn, rd] = nodes[2 * i + 1];
            nodes[i] = [ln * rd + rn * ld, ld * rd];
        }
        Ok(Self {
            tree,
            eq: Redacted::new(Vec::new()),
            state: Redacted::new(Vec::new()),
            eta: F::ZERO,
            layer: 0,
            active: 1,
            phase: Phase::Children,
        })
    }

    fn require(&self, phase: Phase) -> Result<(), CudaError> {
        if self.phase != phase {
            return Err(CudaError::InvalidKernelShape {
                reason: "out-of-order resident GKR operation",
            });
        }
        Ok(())
    }
}

impl CarryCollapseGkrSession for CpuCarryCollapseGkrSession {
    fn root(&self) -> (F, F) {
        self.tree.expose_secret()[1].into()
    }

    fn begin_layer(&mut self, point_lsb: &[F], eta: F) -> Result<(), CudaError> {
        self.require(Phase::Layer)?;
        if point_lsb.len() != self.layer {
            return Err(CudaError::InvalidKernelShape {
                reason: "resident GKR layer point has incorrect dimension",
            });
        }
        let width = 1 << self.layer;
        let mut state = Redacted::new(reserved_vec(width)?);
        let children = &self.tree.expose_secret()[2 * width..4 * width];
        for pair in children.chunks_exact(2) {
            let [[ln, ld], [rn, rd]] = [pair[0], pair[1]];
            state.expose_secret_mut().push([ln, ld, rd, rn + eta * rd]);
        }
        self.eq = Redacted::new(expand_eq_bounded(point_lsb)?);
        self.state = state;
        self.eta = eta;
        self.active = width;
        self.phase = Phase::Message;
        Ok(())
    }

    fn round(&mut self) -> Result<[F; 3], CudaError> {
        self.require(Phase::Message)?;
        let msg = cpu_cc_gkr_internal_cubic(
            &self.eq.expose_secret()[..self.active],
            &self.state.expose_secret()[..self.active],
        )?;
        self.phase = Phase::Fold;
        Ok(msg)
    }

    fn fold(&mut self, r: F) -> Result<(), CudaError> {
        self.require(Phase::Fold)?;
        self.active /= 2;
        let eq = self.eq.expose_secret_mut();
        let state = self.state.expose_secret_mut();
        let interp = |a: F, b: F| a + (b - a) * r;
        for i in 0..self.active {
            eq[i] = interp(eq[2 * i], eq[2 * i + 1]);
            state[i] = core::array::from_fn(|j| interp(state[2 * i][j], state[2 * i + 1][j]));
        }
        self.phase = if self.active == 1 {
            Phase::Children
        } else {
            Phase::Message
        };
        Ok(())
    }

    fn children(&mut self) -> Result<[(F, F); 2], CudaError> {
        self.require(Phase::Children)?;
        let out = if self.layer == 0 {
            let nodes = self.tree.expose_secret();
            [nodes[2].into(), nodes[3].into()]
        } else {
            let [ln, ld, rd, rc] = self.state.expose_secret()[0];
            [(ln, ld), (rc - self.eta * rd, rd)]
        };
        self.layer += 1;
        self.phase = if 2 << self.layer == self.tree.expose_secret().len() {
            Phase::Done
        } else {
            Phase::Layer
        };
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuReferenceGpuBackend, GpuKernelBackend};

    #[test]
    fn rejects_bad_shapes_and_replayed_steps() {
        let q = [M31::ZERO; 4];
        let backend: &dyn GpuKernelBackend = &CpuReferenceGpuBackend;
        assert!(backend
            .carry_collapse_gkr_session(&q, F::ONE)
            .unwrap()
            .is_none());
        for len in [0, 1, 3] {
            assert!(CpuCarryCollapseGkrSession::new(&q[..len], F::ONE).is_err());
        }
        let mut s = CpuCarryCollapseGkrSession::new(&q, F::ONE).unwrap();
        assert!(s.round().is_err());
        assert!(s.begin_layer(&[], F::ONE).is_err());
        s.children().unwrap();
        assert!(s.children().is_err());
        assert!(s.begin_layer(&[], F::ONE).is_err());
        s.begin_layer(&[F::ZERO], F::ONE).unwrap();
        assert!(s.fold(F::ZERO).is_err());
        s.round().unwrap();
        assert!(s.round().is_err());
        assert!(s.children().is_err());
        s.fold(F::ZERO).unwrap();
        assert!(s.fold(F::ZERO).is_err());
        s.children().unwrap();
        assert!(s.children().is_err());
        assert!(s.begin_layer(&[F::ONE; 2], F::ONE).is_err());
    }

    #[test]
    fn unweighted_leaf_messages_reproduce_query_accumulators() {
        let q = [M31::ZERO, M31::ONE, M31::from_i64(-1), M31::new(827)];
        let f = |k| F::from_m31_limbs(core::array::from_fn(|i| M31::new(i as u32 + k)));
        let (alpha, eta, p, r) = (f(17), f(923), f(25), f(1109));
        let tree = crate::cpu_cc_gkr_build_tree(&q, None, alpha, true).unwrap();
        let mut s = CpuCarryCollapseGkrSession::new(&q, alpha).unwrap();
        assert_eq!(s.root(), tree[2]);
        assert_eq!(s.children().unwrap(), [tree[0], tree[1]]);
        s.begin_layer(&[p], eta).unwrap();
        let [a, b, c] = crate::cpu_cc_gkr_leaf_round0(&[F::ONE - p, p], &q).unwrap();
        assert_eq!(
            s.round().unwrap(),
            core::array::from_fn(|i| {
                (alpha + alpha + eta * alpha * alpha) * a[i] - (F::ONE + eta * alpha) * b[i]
                    + eta * c[i]
            })
        );
        s.fold(r).unwrap();
        let [ld, rd, _] = crate::cpu_cc_gkr_leaf_fold0(&q, alpha, r, eta).unwrap()[0];
        assert_eq!(s.children().unwrap(), [(F::ONE, ld), (F::ONE, rd)]);
    }
}
