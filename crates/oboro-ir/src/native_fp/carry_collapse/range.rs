//! Sealed choice of the range proof. A wire version fixes the type before replay.
use super::cell::{invalid, RANGE16_TABLE_LEN};
use super::rounding::RoundingProver;
use super::sumcheck::{eval_table_fraction_sum, verify_fraction_tree, RangeLookupGkrProof};
use crate::IrError;
use oboro_core::{Ext16M31 as F, Transcript512, M31};

pub struct Lookup<'a> {
    pub table: usize,
    pub alpha: F,
    pub mu: &'a [(u16, u32)],
}

pub struct Leaf {
    pub point: Vec<F>,
    pub value: F,
}

impl Leaf {
    // The last gate is symmetric, but an ordered opening must reject swapped children.
    pub fn check(&self, alpha: F, mle: F) -> Result<(), IrError> {
        if self.value != alpha - mle {
            return Err(invalid(
                "range prover returned an inconsistent terminal leaf",
            ));
        }
        Ok(())
    }
}

pub trait RangeTree: Sized {
    fn bind(tr: &mut Transcript512) -> Result<(), IrError>;
    fn valid(&self, length: usize) -> bool;
    fn prove(
        tr: &mut Transcript512,
        lookup: Lookup<'_>,
        queries: &[M31],
        live: usize,
        prover: &dyn RoundingProver,
    ) -> Result<(Self, Leaf), IrError>;
    fn verify(
        &self,
        tr: &mut Transcript512,
        lookup: Lookup<'_>,
        length: usize,
    ) -> Result<Leaf, IrError>;
}

fn fraction_label(table: usize) -> &'static [u8] {
    if table == RANGE16_TABLE_LEN {
        b"rfc0015-range16-root"
    } else {
        b"rfc0015-range14-root"
    }
}

impl RangeTree for RangeLookupGkrProof {
    fn bind(_: &mut Transcript512) -> Result<(), IrError> {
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
        let (proof, point) = prover.prove_range(
            tr,
            fraction_label(lookup.table),
            queries,
            live,
            lookup.alpha,
        )?;
        if !proof.valid(queries.len()) || point.len() != proof.layers.len() {
            return Err(invalid("fraction tree depth mismatch"));
        }
        let leaf = match proof.layers.last() {
            None => proof.root,
            Some(last) => last.children[0].mix(last.children[1], point[0]),
        };
        if leaf.num != F::ONE {
            return Err(invalid("inconsistent range leaf numerator"));
        }
        Ok((
            proof,
            Leaf {
                point,
                value: leaf.den,
            },
        ))
    }

    fn verify(
        &self,
        tr: &mut Transcript512,
        lookup: Lookup<'_>,
        length: usize,
    ) -> Result<Leaf, IrError> {
        let sum = eval_table_fraction_sum(lookup.alpha, lookup.mu, lookup.table)?;
        let (point, leaf) =
            verify_fraction_tree(tr, fraction_label(lookup.table), length, sum, self)?;
        if leaf.num != F::ONE {
            return Err(IrError::InvalidLookup {
                reason: "inconsistent range leaf numerator",
            });
        }
        Ok(Leaf {
            point,
            value: leaf.den,
        })
    }
}
