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
        let started = std::time::Instant::now();
        let n = queries.len();
        if !n.is_power_of_two()
            || n > MAX_LOOKUP_PARTITION_SIZE
            || !(1..=n).contains(&live)
            || queries[live..].iter().any(|&v| v != M31::ZERO)
        {
            return Err(invalid("invalid product query shape"));
        }
        let depth = n.ilog2() as usize;
        let validate_us = started.elapsed().as_micros();
        let mut engine: Box<dyn ProductEvaluator + '_> =
            match prover.product(&queries[..live], n, lookup.alpha)? {
                Some(device) => device,
                None => Box::new(host::HostProduct::new(queries, live, lookup.alpha)),
            };
        let build_us = started.elapsed().as_micros();
        let root = engine.root();
        let mut layers = Vec::with_capacity(depth);
        let mut layer_us = [0u64; 32];
        let mut round_us = [0u64; 32];
        let leaf = descend(tr, lookup, root, depth, |point, prefix| {
            let call = std::time::Instant::now();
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
                layer_us[point.len()] += call.elapsed().as_micros() as u64;
                Ok(layer.children)
            } else {
                let message = engine.round(last)?;
                layer.rounds.push(message);
                let elapsed = call.elapsed().as_micros() as u64;
                layer_us[point.len()] += elapsed;
                round_us[point.len() - prefix.len()] += elapsed;
                Ok(message)
            }
        })?;
        eprintln!(
            "tree_us {n} {live} {validate_us} {} {}",
            build_us - validate_us,
            started.elapsed().as_micros() - build_us
        );
        eprintln!(
            "tree_depth_us {depth} {:?} {:?}",
            &layer_us[..depth],
            &round_us[..depth]
        );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_fp::carry_collapse::{eval_mle_m31_lsb, HostRoundingProver};
    use oboro_core::{ArithmeticProfile, ObroHeader, RegimeFlags};

    #[test]
    fn nonzero_tail_is_rejected_before_taking_the_prefix() {
        let lookup = Lookup {
            table: RANGE16_TABLE_LEN,
            alpha: F::Z,
            mu: &[(0, 3), (1, 1)],
        };
        let mut tr = Transcript512::new(b"product-forged-tail");
        let q = [M31::ONE, M31::ZERO, M31::ZERO, M31::ONE];
        assert!(matches!(
            ProductProof::prove(&mut tr, lookup, &q, 1, &HostRoundingProver),
            Err(IrError::InvalidCqis {
                reason: "invalid product query shape"
            })
        ));
    }

    #[test]
    fn padded_product_matches_dense_mle_and_integer_powers() {
        let alpha = F::Z + F::from_i64(31);
        let transcript = || {
            let mut tr = Transcript512::new(b"product-test");
            let flags = RegimeFlags::from_bits_checked(0).unwrap();
            tr.absorb_wire_header(
                &ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode(),
            )
            .unwrap();
            tr.absorb_phase1_root(b"tree", &[5; 64]).unwrap();
            tr.begin_lookup_phase(&[4; 64], 0).unwrap();
            let _: F = tr.squeeze_lookup_challenge(b"alpha").unwrap();
            tr
        };
        for (n, live) in [
            (1, 1),
            (2, 1),
            (2, 2),
            (4, 1),
            (8, 5),
            (16, 11),
            (64, 19),
            (128, 115),
            (1024, 601),
            (65536, 49153),
        ] {
            let mut counts = [0u32; 41];
            let queries: Vec<_> = (0..n)
                .map(|i| {
                    let v = if i < live {
                        (i * 11 + 3) % counts.len()
                    } else {
                        0
                    };
                    counts[v] += 1;
                    M31::new(v as u32)
                })
                .collect();
            let mu: Vec<_> = counts
                .iter()
                .enumerate()
                .filter(|(_, c)| **c > 0)
                .map(|(i, &c)| (i as u16, c))
                .collect();
            let lookup = || Lookup {
                table: RANGE16_TABLE_LEN,
                alpha,
                mu: &mu,
            };
            let mut pt = transcript();
            let (proof, leaf) =
                ProductProof::prove(&mut pt, lookup(), &queries, live, &HostRoundingProver)
                    .unwrap();
            assert_eq!(
                proof.root,
                queries
                    .iter()
                    .fold(F::ONE, |p, &q| p * (alpha - F::from_m31(q)))
            );
            assert_eq!(leaf.value, alpha - eval_mle_m31_lsb(&queries, &leaf.point));
            let mut vt = transcript();
            let checked = proof.verify(&mut vt, lookup(), n).unwrap();
            assert_eq!((checked.point, checked.value), (leaf.point, leaf.value));
            let next = |tr: &mut Transcript512| {
                tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, b"after")
                    .unwrap()
            };
            assert_eq!(next(&mut pt), next(&mut vt));
        }
        let count = MAX_LOOKUP_PARTITION_SIZE as u32;
        assert_eq!(
            host::table_product(alpha, &[(65535, count)]),
            (alpha - F::from_i64(65535)).pow(u64::from(count))
        );
    }
}
