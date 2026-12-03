use super::{advance_round, PublicAsyncError, PublicAsyncProof, PublicAsyncStatement};
use crate::wire::{build_eq_table, eval_deg2_from_012};
use oboro_core::{Ext12M31, Transcript512, M31};
use std::ops::Range;

const TILE_COLS: usize = 64;

// Factor eq(r,j) over the low and high bits so all B sets of row weights
// remain available to both stages with O(B sqrt(J)) stored field elements.
struct RowEquality {
    low: Vec<Ext12M31>,
    high: Vec<Ext12M31>,
}

impl RowEquality {
    fn new(point: &[Ext12M31]) -> Self {
        let (low, high) = point.split_at(point.len() / 2);
        Self {
            low: build_eq_table(low),
            high: build_eq_table(high),
        }
    }

    fn at(&self, row: usize) -> Ext12M31 {
        self.low[row % self.low.len()] * self.high[row / self.low.len()]
    }
}

/// Scan each signed weight once to form P_b(k) = Σ_j eq(r_b,j) W(j,k).
fn project_requests<'a>(
    rows: usize,
    k: usize,
    bases: &[RowEquality],
    read: &mut impl FnMut(Range<usize>) -> &'a [i8],
) -> Vec<Vec<Ext12M31>> {
    let mut projections = vec![vec![Ext12M31::ZERO; k]; bases.len()];
    let tile_cols = k.min(TILE_COLS);
    let mut sums = vec![Ext12M31::ZERO; bases.len() * tile_cols];
    for start in (0..k).step_by(tile_cols) {
        // k is a power of two, so every tile here has the same width.
        sums.fill(Ext12M31::ZERO);
        for j in 0..rows {
            let offset = j * k + start;
            let mut cells = [M31::ZERO; TILE_COLS];
            for (cell, &w) in cells.iter_mut().zip(read(offset..offset + tile_cols)) {
                *cell = M31::from_i64(i64::from(w));
            }
            for (basis, request_sums) in bases.iter().zip(sums.chunks_exact_mut(tile_cols)) {
                let eq = basis.at(j);
                for (sum, &w) in request_sums.iter_mut().zip(&cells) {
                    *sum += eq.scale_m31(w);
                }
            }
        }
        for (dest, block) in projections.iter_mut().zip(sums.chunks_exact(tile_cols)) {
            dest[start..start + tile_cols].copy_from_slice(block);
        }
    }
    projections
}

struct Product {
    coefficient: Ext12M31,
    left: Vec<Ext12M31>,
    right: Vec<Ext12M31>,
}

impl Product {
    fn round_values(&self) -> [Ext12M31; 3] {
        let mut values = [Ext12M31::ZERO; 3];
        for (a, b) in self.left.chunks_exact(2).zip(self.right.chunks_exact(2)) {
            values[0] += a[0] * b[0];
            values[1] += a[1] * b[1];
            values[2] += (a[1] + a[1] - a[0]) * (b[1] + b[1] - b[0]);
        }
        values.map(|v| self.coefficient * v)
    }
}

fn fix_low_bit(table: &mut Vec<Ext12M31>, point: Ext12M31) {
    let half = table.len() / 2;
    for i in 0..half {
        let a = table[2 * i];
        let b = table[2 * i + 1];
        table[i] = a + point * (b - a);
    }
    table.truncate(half);
}

fn prove_stage(
    tr: &mut Transcript512,
    stage: u8,
    log_size: u8,
    products: &mut [Product],
    claim: &mut Ext12M31,
    rounds: &mut Vec<[Ext12M31; 3]>,
) -> Result<Vec<Ext12M31>, PublicAsyncError> {
    let mut point = Vec::with_capacity(usize::from(log_size));
    for index in 0..usize::from(log_size) {
        let mut values = [Ext12M31::ZERO; 3];
        for product in products.iter() {
            for (sum, term) in values.iter_mut().zip(product.round_values()) {
                *sum += term;
            }
        }
        if values[0] + values[1] != *claim {
            return Err(PublicAsyncError::ClaimMismatch);
        }
        let r = advance_round(tr, stage, index, values)?;
        rounds.push(values);
        point.push(r);
        *claim = eval_deg2_from_012(&values, r);
        for product in products.iter_mut() {
            fix_low_bit(&mut product.left, r);
            fix_low_bit(&mut product.right, r);
        }
    }
    Ok(point)
}

/// Prove the two clear sumchecks for explicitly public inputs, returning a
/// terminal weight evaluation for separate authentication. The two scans count
/// systematic weights read by this reduction. Its first stage stores B×K
/// projected values and B×K activation factors outside the B×64 accumulator
/// tile. The second stage folds two J-element tables after the k challenges.
pub fn prove_public_async(
    statement: &PublicAsyncStatement,
    weights: &[i8],
) -> Result<PublicAsyncProof, PublicAsyncError> {
    prove_from_tiles(statement, weights.len(), |range| &weights[range])
}

pub(super) fn prove_from_tiles<'a>(
    statement: &PublicAsyncStatement,
    cell_count: usize,
    mut read: impl FnMut(Range<usize>) -> &'a [i8],
) -> Result<PublicAsyncProof, PublicAsyncError> {
    let log_cells = u32::from(statement.log_j) + u32::from(statement.log_k);
    if 1usize.checked_shl(log_cells) != Some(cell_count) {
        return Err(PublicAsyncError::InvalidGeometry);
    }
    let (mut transcript, eta) = statement.start()?;
    let j = 1usize << statement.log_j;
    let k = 1usize << statement.log_k;
    let bases: Vec<_> = statement
        .requests
        .iter()
        .map(|r| RowEquality::new(&r.output_point))
        .collect();
    let projections = project_requests(j, k, &bases, &mut read);
    let mut claim = Ext12M31::ZERO;
    let mut terms = Vec::with_capacity(statement.requests.len());
    for ((request, projection), coefficient) in statement.requests.iter().zip(projections).zip(eta)
    {
        let dot = request
            .activations
            .iter()
            .zip(&projection)
            .fold(Ext12M31::ZERO, |sum, (&a, &p)| sum + a * p);
        if dot != request.claim {
            return Err(PublicAsyncError::ClaimMismatch);
        }
        claim += coefficient * request.claim;
        terms.push(Product {
            coefficient,
            left: request.activations.clone(),
            right: projection,
        });
    }
    let mut rounds =
        Vec::with_capacity(usize::from(statement.log_k) + usize::from(statement.log_j));
    let rk = prove_stage(
        &mut transcript,
        0,
        statement.log_k,
        &mut terms,
        &mut claim,
        &mut rounds,
    )?;
    let weighted_activations: Vec<_> = terms.iter().map(|t| t.coefficient * t.left[0]).collect();
    drop(terms);

    // At this barrier rk is fixed. Scan W a second time for W(j,rk).
    let eq_k = build_eq_table(&rk);
    let mut weight_at_k = Vec::with_capacity(j);
    for row in 0..j {
        let mut value = Ext12M31::ZERO;
        for (index, eq_tile) in eq_k.chunks(TILE_COLS).enumerate() {
            let offset = row * k + index * TILE_COLS;
            for (&w, &eq) in read(offset..offset + eq_tile.len()).iter().zip(eq_tile) {
                value += eq.scale_m31(M31::from_i64(i64::from(w)));
            }
        }
        weight_at_k.push(value);
    }
    let mut output_factors = vec![Ext12M31::ZERO; j];
    for (basis, scale) in bases.iter().zip(weighted_activations) {
        for (j, factor) in output_factors.iter_mut().enumerate() {
            *factor += scale * basis.at(j);
        }
    }
    let mut product = Product {
        coefficient: Ext12M31::ONE,
        left: output_factors,
        right: weight_at_k,
    };
    prove_stage(
        &mut transcript,
        1,
        statement.log_j,
        std::slice::from_mut(&mut product),
        &mut claim,
        &mut rounds,
    )?;
    let weight_value = product.right[0];
    if claim != product.left[0] * weight_value {
        return Err(PublicAsyncError::ClaimMismatch);
    }
    Ok(PublicAsyncProof {
        rounds,
        weight_value,
    })
}
