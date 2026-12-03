//! Public CPU reference for the five value contractions in RFC-0007 §2.

use super::{kv_group_for_head, AttentionTileCoord, AttentionTileGraph};
use crate::{pushforward::visit_basis, MoeError, CAUSAL_TILE_DIM};
use core::ops::Range;
use oboro_core::{check_integer_span, Ext12M31 as F, Sha512, Transcript512, M31};

pub const PV_LIMB_COUNT_4BIT: usize = 5;
const CHANNELS: usize = 128;
const KV_GROUPS: usize = 8;
const MAX_TENSOR_CELLS: usize = KV_GROUPS * (1 << 20) * CHANNELS;
const LABELS: [&[u8]; PV_LIMB_COUNT_4BIT] = [
    b"value/sum/0",
    b"value/sum/1",
    b"value/sum/2",
    b"value/sum/3",
    b"value/sum/4",
];

fn fold(beta: F, limbs: &[F; PV_LIMB_COUNT_4BIT]) -> F {
    limbs[..4]
        .iter()
        .rfold(limbs[4], |acc, &limb| acc * beta + limb)
}

fn bind_claims(
    tr: &mut Transcript512,
    claims: &[F; PV_LIMB_COUNT_4BIT],
    context: Option<&[u8; 64]>,
) -> Result<F, MoeError> {
    tr.begin_typed_claim_batch::<F>(PV_LIMB_COUNT_4BIT)?;
    if let Some(context) = context {
        tr.absorb_digest(b"public/PV/tile-statement", context)?;
    }
    for (label, &claim) in LABELS.iter().zip(claims) {
        tr.absorb_virtual_claim(label, claim)?;
    }
    Ok(tr.squeeze_batch_rlc_challenge::<F>(b"beta_pv")?)
}

/// Absorb the five ordered claims before drawing beta. Return (beta, folded claim, folded V).
/// Each input column contains physical, unsigned four-bit digits in the base field.
///
/// This arithmetic helper assumes prior source, point and role binding. For a private proof
/// the caller must supply PSC-blinded claims, prove their coupled mask opening and keep the
/// folded V local. This signature cannot enforce those obligations. For a standalone check on
/// public inputs use [`PublicPvTile::check`].
pub fn fold_pv_value_limbs_rlc(
    transcript: &mut Transcript512,
    limb_claims: &[F; PV_LIMB_COUNT_4BIT],
    v_limbs: &[Vec<F>; PV_LIMB_COUNT_4BIT],
) -> Result<(F, F, Vec<F>), MoeError> {
    let len = v_limbs[0].len();
    if !(1..=MAX_TENSOR_CELLS).contains(&len) || v_limbs.iter().any(|column| column.len() != len) {
        return Err(MoeError::InvalidAttentionGeometry);
    }
    for &value in v_limbs.iter().flatten() {
        let digit = value.to_m31_limbs()[0];
        if digit.value() > 15 || value != F::from_m31(digit) {
            return Err(MoeError::InvalidPvLimb);
        }
    }
    let mut folded = Vec::new();
    folded
        .try_reserve_exact(len)
        .map_err(|_| MoeError::InvalidAttentionGeometry)?;
    let beta = bind_claims(transcript, limb_claims, None)?;
    let powers = powers(beta);
    for i in 0..len {
        folded.push(
            v_limbs
                .iter()
                .zip(powers.iter())
                .fold(F::ZERO, |sum, (column, power)| {
                    sum + power.scale_m31(column[i].to_m31_limbs()[0])
                }),
        );
    }
    Ok((beta, fold(beta, limb_claims), folded))
}

fn powers(beta: F) -> [F; PV_LIMB_COUNT_4BIT] {
    let square = beta * beta;
    [F::ONE, beta, square, square * beta, square * square]
}

fn basis(point: &[F], len: usize) -> Vec<F> {
    let mut result = Vec::with_capacity(len);
    visit_basis(point, 0, len, F::ONE, &mut |_, weight| result.push(weight));
    result
}

/// One physical prefill tile at a fixed public output point. All three axes use little-endian
/// bit coordinates. The query point addresses the local 1,024-row cube, including tail padding.
pub struct PublicPvTile<'a> {
    graph: AttentionTileGraph,
    layer: usize,
    queries: Range<usize>,
    keys: Range<usize>,
    head_point: &'a [F],
    query_point: &'a [F],
    channel_point: &'a [F],
}

impl<'a> PublicPvTile<'a> {
    pub fn new(
        graph: &AttentionTileGraph,
        coord: &AttentionTileCoord,
        head_point: &'a [F],
        query_point: &'a [F],
        channel_point: &'a [F],
    ) -> Result<Self, MoeError> {
        let (queries, keys) = graph.tile_ranges(coord)?;
        if head_point.len() != graph.query_heads().next_power_of_two().ilog2() as usize
            || query_point.len() != CAUSAL_TILE_DIM.ilog2() as usize
            || channel_point.len() != CHANNELS.ilog2() as usize
        {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        // Each physical product is in [0, 65535 * 15]. The block is at most 1024 keys.
        check_integer_span((CAUSAL_TILE_DIM as i128) * i128::from(u16::MAX) * 15)
            .map_err(|_| MoeError::InvalidAttentionGeometry)?;
        Ok(Self {
            graph: *graph,
            layer: coord.layer_idx,
            queries,
            keys,
            head_point,
            query_point,
            channel_point,
        })
    }

    fn source_prefix(&self, values: &[[u8; PV_LIMB_COUNT_4BIT]]) -> Result<Sha512, MoeError> {
        if values.len() != KV_GROUPS * self.keys.len() * CHANNELS {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        let mut hash = Sha512::new();
        hash.update(b"oboro/public/PV/source/v1");
        for scalar in [
            self.graph.query_heads(),
            self.graph.tokens(),
            self.layer,
            self.queries.start,
            self.queries.end,
            self.keys.start,
            self.keys.end,
        ] {
            hash.update(&(scalar as u64).to_le_bytes());
        }
        for digits in values {
            if digits.iter().any(|&v| v > 15) {
                return Err(MoeError::InvalidPvLimb);
            }
            hash.update(digits);
        }
        Ok(hash)
    }

    /// Compute the expected SHA-512 digest from independently trusted public sources.
    /// The preimage is domain-tagged and includes the schedule and ranges as little-endian
    /// u64s, then V[group, key, channel, limb] as bytes and P[head, query, key] as LE u16s.
    /// This digest serves the clear reference checker and has no inference wire role.
    pub fn source_digest(
        &self,
        values: &[[u8; PV_LIMB_COUNT_4BIT]],
        probabilities: &[u16],
    ) -> Result<[u8; 64], MoeError> {
        if probabilities.len() != self.graph.query_heads() * self.queries.len() * self.keys.len() {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        let mut h = self.source_prefix(values)?;
        for p in probabilities {
            h.update(&p.to_le_bytes());
        }
        Ok(h.finalize())
    }

    /// Check public PV claims and the integer partition contribution from this block for
    /// every (head, query). The caller supplies the authorized point, five clear claims, and
    /// independent expected source digest and block sums. Whole-row carries, exponential
    /// lookup correctness and reciprocal normalization are separate relations.
    ///
    /// Consumes the probability source once. Only successful replay returns the advanced transcript.
    pub fn check(
        &self,
        mut transcript: Transcript512,
        expected_source_digest: &[u8; 64],
        values: &[[u8; PV_LIMB_COUNT_4BIT]],
        probabilities: impl IntoIterator<Item = u16>,
        expected_block_sums: &[u32],
        public_claims: &[F; PV_LIMB_COUNT_4BIT],
    ) -> Result<Transcript512, MoeError> {
        if expected_block_sums.len() != self.graph.query_heads() * self.queries.len() {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        if expected_block_sums
            .iter()
            .any(|&sum| sum > self.keys.len() as u32 * u32::from(u16::MAX))
        {
            return Err(MoeError::InvalidPvClaim);
        }
        let mut source = self.source_prefix(values)?;
        let mut statement = Sha512::new();
        statement.update(b"oboro/public/PV/statement/v1");
        statement.update(expected_source_digest);
        for r in self
            .head_point
            .iter()
            .chain(self.query_point)
            .chain(self.channel_point)
        {
            statement.update(&r.to_le_bytes());
        }
        for sum in expected_block_sums {
            statement.update(&sum.to_le_bytes());
        }
        let beta = bind_claims(&mut transcript, public_claims, Some(&statement.finalize()))?;
        let folded = self.project_values(beta, values);
        let head_basis = basis(self.head_point, self.graph.query_heads());
        let query_basis = basis(self.query_point, self.queries.len());
        let mut probabilities = probabilities.into_iter();
        let mut dot = F::ZERO;
        for (h, head_mass) in head_basis.into_iter().enumerate() {
            let g = kv_group_for_head(self.graph.model(), h)?;
            let group = &folded[g * self.keys.len()..(g + 1) * self.keys.len()];
            let mut rows = F::ZERO;
            for (i, &query_mass) in query_basis.iter().enumerate() {
                let mut row_dot = F::ZERO;
                let mut partition = 0u32;
                for (j, &v) in group.iter().enumerate() {
                    let p = probabilities
                        .next()
                        .ok_or(MoeError::InvalidAttentionGeometry)?;
                    if self.keys.start + j > self.queries.start + i && p != 0 {
                        return Err(MoeError::InvalidPvClaim);
                    }
                    source.update(&p.to_le_bytes());
                    partition += u32::from(p);
                    row_dot += v.scale_m31(M31::from_u64(u64::from(p)));
                }
                if partition != expected_block_sums[h * self.queries.len() + i] {
                    return Err(MoeError::InvalidPvClaim);
                }
                rows += query_mass * row_dot;
            }
            dot += head_mass * rows;
        }
        if probabilities.next().is_some() {
            return Err(MoeError::InvalidAttentionGeometry);
        }
        if &source.finalize() != expected_source_digest || dot != fold(beta, public_claims) {
            return Err(MoeError::InvalidPvClaim);
        }
        Ok(transcript)
    }

    // Contract the channel axis on the linear KV tensor once. Linearity allows the five
    // beta powers to be applied after that contraction, once per physical (group, key).
    fn project_values(&self, beta: F, values: &[[u8; PV_LIMB_COUNT_4BIT]]) -> Vec<F> {
        let channel_basis = basis(self.channel_point, CHANNELS);
        values
            .chunks_exact(CHANNELS)
            .map(|row| {
                let mut projected = [F::ZERO; PV_LIMB_COUNT_4BIT];
                for (&mass, digits) in channel_basis.iter().zip(row) {
                    for (acc, &digit) in projected.iter_mut().zip(digits) {
                        *acc += mass.scale_m31(M31::from_u64(u64::from(digit)));
                    }
                }
                fold(beta, &projected)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
