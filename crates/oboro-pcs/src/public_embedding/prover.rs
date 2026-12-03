use super::{advance_round, PublicEmbeddingError, PublicEmbeddingProof, PublicEmbeddingStatement};
use crate::public_sumcheck::{fix_low_bit, product_round, SplitEquality};
use crate::wire::build_eq_table;
use oboro_core::{Ext12M31, Transcript512, M31};

/// Reduce a public embedding claim with one traversal of the physical signed-byte
/// matrix, in vocabulary-major order. The scratch tables contain two extension
/// scalars per padded vocabulary entry, independent of the token count.
pub fn prove_public_embedding(
    statement: &PublicEmbeddingStatement,
    cells: &[i8],
) -> Result<PublicEmbeddingProof, PublicEmbeddingError> {
    if statement
        .vocabulary
        .size()
        .checked_mul(statement.hidden_width)
        != Some(cells.len())
    {
        return Err(PublicEmbeddingError::InvalidGeometry);
    }
    let width = statement.hidden_width;
    prove_from_rows(statement, |v| &cells[v * width..(v + 1) * width])
}

pub(super) fn prove_from_rows<'a>(
    statement: &PublicEmbeddingStatement,
    mut read: impl FnMut(usize) -> &'a [i8],
) -> Result<PublicEmbeddingProof, PublicEmbeddingError> {
    let mut tr = statement.start()?;
    let size = statement.vocabulary.size();
    let padded = statement.vocabulary.padded();
    let mut multiplicities = vec![Ext12M31::ZERO; padded];
    let eq_t = SplitEquality::new(&statement.token_point);
    for (t, &id) in statement.tokens.iter().enumerate() {
        multiplicities[id as usize] += eq_t.at(t);
    }
    let eq_d = build_eq_table(&statement.hidden_point);
    let mut projected = vec![Ext12M31::ZERO; padded];
    for (v, value) in projected[..size].iter_mut().enumerate() {
        let row = read(v);
        if row.len() != statement.hidden_width {
            return Err(PublicEmbeddingError::InvalidGeometry);
        }
        for (&basis, &cell) in eq_d.iter().zip(row) {
            *value += basis.scale_m31(M31::from_i64(i64::from(cell)));
        }
    }

    prove_sumcheck(&mut tr, statement.claim, multiplicities, projected)
}

pub(super) fn prove_sumcheck(
    tr: &mut Transcript512,
    mut claim: Ext12M31,
    mut multiplicities: Vec<Ext12M31>,
    mut projected: Vec<Ext12M31>,
) -> Result<PublicEmbeddingProof, PublicEmbeddingError> {
    debug_assert_eq!(multiplicities.len(), projected.len());
    debug_assert!(projected.len().is_power_of_two());
    let bits = projected.len().ilog2() as usize;
    let mut rounds = Vec::with_capacity(bits);
    for index in 0..bits {
        let values = product_round(&multiplicities, &projected);
        let r = advance_round(tr, index, values, &mut claim)?;
        rounds.push(values);
        fix_low_bit(&mut multiplicities, r);
        fix_low_bit(&mut projected, r);
    }
    let embedding_value = projected[0];
    Ok(PublicEmbeddingProof {
        rounds,
        embedding_value,
    })
}
