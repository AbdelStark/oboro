//! Public RFC-0018 adjacent products. The host checks each gate and owns
//! the linear transcript, including the branch after the ordered children.

use crate::carry_collapse_sumcheck::expand_eq_bounded;
use crate::gemv_tc::reserved_vec;
use crate::CudaError;
use oboro_core::{Ext16M31 as F, Redacted, M31};

/// A single root-to-leaf descent over dyadic queries. Read the root, then
/// take children(None) at depth zero. For each d > 0, begin at a d-coordinate
/// point, request d messages and bind the last coordinate to get the children.
pub trait ProductSession {
    /// Product of (alpha - query) including padded zeros.
    fn root(&self) -> F;
    /// Start a positive-depth layer. Only suffix equality weights enter h.
    fn begin_layer(&mut self, point_lsb: &[F]) -> Result<(), CudaError>;
    /// Return [h(1)-h(0), quadratic coefficient of h]. The first message
    /// takes None, each following message binds the previous coordinate.
    fn round(&mut self, previous: Option<F>) -> Result<[F; 2], CudaError>;
    /// Return [even, odd] after the last coordinate. Advance one layer.
    fn children(&mut self, last: Option<F>) -> Result<[F; 2], CudaError>;
}

const BAD_STEP: CudaError = CudaError::InvalidKernelShape {
    reason: "out-of-order product tree operation or incorrect point",
};

#[derive(PartialEq)]
enum Phase {
    Layer,
    Rounds,
    Children,
    Done,
}

/// Independent test oracle. Store all leaves explicitly, then recompute
/// each suffix equality table directly, including the empty suffix.
pub struct CpuProductSession {
    tree: Redacted<Vec<F>>,
    point: Redacted<Vec<F>>,
    pairs: Redacted<Vec<[F; 2]>>,
    depth: usize,
    round: usize,
    phase: Phase,
}

impl CpuProductSession {
    pub fn new(queries: &[M31], padded_len: usize, alpha: F) -> Result<Self, CudaError> {
        let n = padded_len;
        if !(2..=1 << 27).contains(&n) || !n.is_power_of_two() || !(1..=n).contains(&queries.len())
        {
            return Err(CudaError::InvalidKernelShape {
                reason: "product tree requires a nonempty prefix of 2..=2^27 dyadic queries",
            });
        }
        let mut tree = Redacted::new(reserved_vec(2 * n)?);
        let nodes = tree.expose_secret_mut();
        nodes.resize(n, F::ZERO);
        nodes.extend(queries.iter().map(|&q| alpha - F::from_m31(q)));
        nodes.resize(2 * n, alpha);
        for i in (1..n).rev() {
            nodes[i] = nodes[2 * i] * nodes[2 * i + 1];
        }
        Ok(Self {
            tree,
            point: Redacted::new(Vec::new()),
            pairs: Redacted::new(Vec::new()),
            depth: 0,
            round: 0,
            phase: Phase::Children,
        })
    }

    fn fold(&mut self, r: F) {
        let pairs = self.pairs.expose_secret_mut();
        for j in 0..1 << (self.depth - self.round) {
            let (a, b) = (pairs[2 * j], pairs[2 * j + 1]);
            pairs[j] = core::array::from_fn(|k| a[k] + r * (b[k] - a[k]));
        }
    }
}

impl ProductSession for CpuProductSession {
    fn root(&self) -> F {
        self.tree.expose_secret()[1]
    }

    fn begin_layer(&mut self, point_lsb: &[F]) -> Result<(), CudaError> {
        if self.phase != Phase::Layer || point_lsb.len() != self.depth {
            return Err(BAD_STEP);
        }
        let n = 1 << self.depth;
        let mut pairs = Redacted::new(reserved_vec(n)?);
        pairs.expose_secret_mut().extend(
            self.tree.expose_secret()[2 * n..4 * n]
                .chunks_exact(2)
                .map(|p| [p[0], p[1]]),
        );
        let mut point = Redacted::new(reserved_vec(self.depth)?);
        point.expose_secret_mut().extend_from_slice(point_lsb);
        self.point = point;
        self.pairs = pairs;
        self.round = 0;
        self.phase = Phase::Rounds;
        Ok(())
    }

    fn round(&mut self, previous: Option<F>) -> Result<[F; 2], CudaError> {
        if self.phase != Phase::Rounds || previous.is_some() != (self.round != 0) {
            return Err(BAD_STEP);
        }
        let suffix = Redacted::new(expand_eq_bounded(
            &self.point.expose_secret()[self.round + 1..],
        )?);
        if let Some(r) = previous {
            self.fold(r);
        }
        let mut msg = [F::ZERO; 2];
        for (&eq, terms) in suffix
            .expose_secret()
            .iter()
            .zip(self.pairs.expose_secret().chunks_exact(2))
        {
            let [[l0, r0], [l1, r1]] = [terms[0], terms[1]];
            msg[0] += eq * (l1 * r1 - l0 * r0);
            msg[1] += eq * ((l1 - l0) * (r1 - r0));
        }
        self.round += 1;
        if self.round == self.depth {
            self.phase = Phase::Children;
        }
        Ok(msg)
    }

    fn children(&mut self, last: Option<F>) -> Result<[F; 2], CudaError> {
        if self.phase != Phase::Children || last.is_some() != (self.depth != 0) {
            return Err(BAD_STEP);
        }
        let result = if let Some(r) = last {
            self.fold(r);
            self.pairs.expose_secret()[0]
        } else {
            [self.tree.expose_secret()[2], self.tree.expose_secret()[3]]
        };
        self.depth += 1;
        self.phase = if 2 << self.depth == self.tree.expose_secret().len() {
            Phase::Done
        } else {
            Phase::Layer
        };
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuReferenceGpuBackend, GpuKernelBackend};

    #[test]
    fn implicit_queries_contribute_alpha_per_missing_leaf() {
        let q = [2, 4, 6].map(M31::new);
        let a = F::from_i64(7);
        for (prefix, n) in [(&q[..0], 4), (&q[..], 2), (&q[..], 5), (&q[..], 1 << 28)] {
            assert!(CpuProductSession::new(prefix, n, a).is_err());
        }
        let mut tree = CpuProductSession::new(&q, 4, a).unwrap();
        assert_eq!(tree.root(), F::from_i64(105));
        assert_eq!(tree.children(None).unwrap(), [F::from_i64(15), a]);
    }

    #[test]
    fn exact_endpoints_and_transition_order() {
        let q = [0, 1, 2, 3].map(M31::new);
        let f = F::from_i64;
        for n in [0, 1, 3] {
            assert!(CpuProductSession::new(&q[..n], n, f(5)).is_err());
        }
        assert!(CpuReferenceGpuBackend
            .product_session(&q, q.len(), f(5))
            .unwrap()
            .is_none());
        let mut tree = CpuProductSession::new(&q, q.len(), f(5)).unwrap();
        assert_eq!(tree.root(), f(120));
        assert!(tree.round(None).is_err());
        assert!(tree.children(Some(f(7))).is_err());
        assert_eq!(tree.children(None).unwrap(), [f(20), f(6)]);
        assert!(tree.children(None).is_err());
        assert!(tree.begin_layer(&[]).is_err());
        tree.begin_layer(&[F::ONE]).unwrap();
        assert!(tree.begin_layer(&[F::ONE]).is_err());
        assert!(tree.round(Some(f(7))).is_err());
        assert_eq!(tree.round(None).unwrap(), [f(-14), f(4)]);
        assert!(tree.round(None).is_err());
        assert!(tree.children(None).is_err());
        assert_eq!(tree.children(Some(f(7))).unwrap(), [f(-9), f(-10)]);
        assert!(tree.begin_layer(&[F::ONE; 2]).is_err());
    }

    #[test]
    fn suffix_only_equality_ignores_zero_prefix() {
        let q = [0, 1, 2, 3, 4, 5, 6, 7].map(M31::new);
        let f = F::from_i64;
        let mut tree = CpuProductSession::new(&q, q.len(), f(10)).unwrap();
        tree.children(None).unwrap();
        tree.begin_layer(&[F::ZERO]).unwrap();
        tree.round(None).unwrap();
        tree.children(Some(F::ONE)).unwrap();
        tree.begin_layer(&[F::ZERO, F::ONE]).unwrap();
        // Suffix selects only (6,5),(4,3). Fold the zero prefix at one.
        assert_eq!(tree.round(None).unwrap(), [f(-18), f(4)]);
        assert!(tree.round(None).is_err());
        assert_eq!(tree.round(Some(F::ONE)).unwrap(), [f(-44), f(16)]);
        assert_eq!(tree.children(Some(F::ONE)).unwrap(), [f(4), f(3)]);
    }
}
