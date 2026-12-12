//! RFC-0018 public range products. A single transcript drives issuance and replay.

mod host;

use super::cell::{invalid, MAX_LOOKUP_PARTITION_SIZE, RANGE16_TABLE_LEN};
use super::range::{Leaf, Lookup, RangeTree};
use super::rounding::RoundingProver;
use super::sumcheck::scalars_bytes;
use crate::IrError;
use oboro_core::{ChallengePhase, Ext16M31 as F, Transcript512, M31};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductLayer {
    /// Each pair is [h(1) - h(0), quadratic coefficient of h].
    pub rounds: Vec<[F; 2]>,
    pub children: [F; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductProof {
    pub root: F,
    pub layers: Vec<ProductLayer>,
}

/// Evaluates the tree from root to leaves. Only the Rust transcript chooses coordinates.
pub trait ProductEvaluator {
    fn root(&self) -> F;
    /// Called only at positive depth, before its first round.
    fn begin_layer(&mut self, point_lsb: &[F]) -> Result<(), IrError>;
    fn round(&mut self, previous: Option<F>) -> Result<[F; 2], IrError>;
    fn children(&mut self, last: Option<F>) -> Result<[F; 2], IrError>;
}

impl RangeTree for ProductProof {
    fn bind(tr: &mut Transcript512) -> Result<(), IrError> {
        tr.absorb_bytes(b"rfc0018-public-products", &[])?;
        Ok(())
    }

    fn valid(&self, length: usize) -> bool {
        self.layers.len() == length.ilog2() as usize
            && self
                .layers
                .iter()
                .enumerate()
                .all(|(d, l)| l.rounds.len() == d)
    }

    fn prove(
        tr: &mut Transcript512,
        lookup: Lookup<'_>,
        queries: &[M31],
        live: usize,
        prover: &dyn RoundingProver,
    ) -> Result<(Self, Leaf), IrError> {
        let n = queries.len();
        if !n.is_power_of_two()
            || n > MAX_LOOKUP_PARTITION_SIZE
            || !(1..=n).contains(&live)
            || queries[live..].iter().any(|&v| v != M31::ZERO)
        {
            return Err(invalid("invalid product query shape"));
        }
        let depth = n.ilog2() as usize;
        let mut engine: Box<dyn ProductEvaluator + '_> =
            match prover.product(queries, lookup.alpha)? {
                Some(device) => device,
                None => Box::new(host::HostProduct::new(queries, live, lookup.alpha)),
            };
        let root = engine.root();
        let mut layers = Vec::with_capacity(depth);
        let leaf = descend(tr, lookup, root, depth, |point, prefix| {
            if prefix.is_empty() {
                if !point.is_empty() {
                    engine.begin_layer(point)?;
                }
                layers.push(ProductLayer {
                    rounds: Vec::with_capacity(point.len()),
                    children: [F::ZERO; 2],
                });
            }
            let layer = &mut layers[point.len()];
            let last = prefix.last().copied();
            if prefix.len() == point.len() {
                layer.children = engine.children(last)?;
                Ok(layer.children)
            } else {
                let message = engine.round(last)?;
                layer.rounds.push(message);
                Ok(message)
            }
        })?;
        Ok((Self { root, layers }, leaf))
    }

    fn verify(
        &self,
        tr: &mut Transcript512,
        lookup: Lookup<'_>,
        length: usize,
    ) -> Result<Leaf, IrError> {
        if !self.valid(length) {
            return Err(invalid("invalid range product dimensions"));
        }
        descend(tr, lookup, self.root, self.layers.len(), |point, prefix| {
            let layer = &self.layers[point.len()];
            Ok(if prefix.len() == point.len() {
                layer.children
            } else {
                layer.rounds[prefix.len()]
            })
        })
    }
}

fn descend(
    tr: &mut Transcript512,
    lookup: Lookup<'_>,
    root: F,
    depth: usize,
    mut send: impl FnMut(&[F], &[F]) -> Result<[F; 2], IrError>,
) -> Result<Leaf, IrError> {
    // Integer totals and table poles were checked before the descent.
    if root == F::ZERO || root != host::table_product(lookup.alpha, lookup.mu) {
        return Err(IrError::InvalidLookup {
            reason: "range product differs from histogram",
        });
    }
    let label = if lookup.table == RANGE16_TABLE_LEN {
        b"rfc0018-range16-root"
    } else {
        b"rfc0018-range14-root"
    };
    tr.absorb_bytes(label, &scalars_bytes([root]))?;
    let mut point = Vec::with_capacity(depth);
    let mut prefix = Vec::with_capacity(depth);
    let mut value = root;
    for _ in 0..depth {
        prefix.clear();
        for &a in &point {
            let [d, e] = send(&point, &prefix)?;
            tr.absorb_bytes(b"rfc0018-quadratic", &scalars_bytes([d, e]))?;
            let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0018-coordinate")?;
            // h(0) = value - a*D, also when a is zero or one.
            value += (r - a) * d + r * (r - F::ONE) * e;
            prefix.push(r);
        }
        let [left, right] = send(&point, &prefix)?;
        if left * right != value {
            return Err(IrError::InvalidLookup {
                reason: "range product gate mismatch",
            });
        }
        tr.absorb_bytes(b"rfc0018-children", &scalars_bytes([left, right]))?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0018-branch")?;
        value = left + (right - left) * branch;
        point.clear();
        point.push(branch);
        point.extend_from_slice(&prefix);
    }
    Ok(Leaf { point, value })
}
