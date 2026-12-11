use oboro_core::{ExtensionField, M31};

/// Encodes one predecessor column in row order, with each row's canonical tower limbs contiguous.
pub fn encode_terminal_column<F: ExtensionField>(rows: &[F]) -> Vec<M31> {
    let mut column = vec![M31::ZERO; rows.len() * F::DEGREE];
    for (dst, &row) in column.chunks_exact_mut(F::DEGREE).zip(rows) {
        row.write_m31_limbs(dst);
    }
    column
}

pub(crate) fn fold_column<F: ExtensionField>(column: &[M31], row_weights: &[F]) -> Option<F> {
    if column.len() != row_weights.len().checked_mul(F::DEGREE)? {
        return None;
    }
    if row_weights.len() <= 16 {
        let mut rows = [F::ZERO; 16];
        for (dst, chunk) in rows[..row_weights.len()]
            .iter_mut()
            .zip(column.chunks_exact(F::DEGREE))
        {
            *dst = F::from_m31_limbs_slice(chunk)?;
        }
        return Some(F::dot(&rows[..row_weights.len()], row_weights));
    }
    let mut rows = Vec::with_capacity(row_weights.len());
    for chunk in column.chunks_exact(F::DEGREE) {
        rows.push(F::from_m31_limbs_slice(chunk)?);
    }
    Some(F::dot(&rows, row_weights))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{Ext12M31, Ext16M31};

    fn check<F: ExtensionField>(a: F, b: F) {
        let expected: Vec<_> = (1..=2 * F::DEGREE).map(|i| M31::new(i as u32)).collect();
        assert_eq!(encode_terminal_column(&[a, b]), expected);
        let weights = [b, F::from_i64(-3)];
        assert_eq!(
            fold_column(&expected, &weights),
            Some(a * b + b * weights[1])
        );
        assert_eq!(fold_column(&expected[1..], &weights), None);
        assert_eq!(fold_column(&expected, &weights[..1]), None);
    }

    #[test]
    fn canonical_tower_limbs_and_exact_row_count() {
        let row = |offset, i| M31::new((offset + i + 1) as u32);
        check(
            Ext12M31::from_m31_limbs(std::array::from_fn(|i| row(0, i))),
            Ext12M31::from_m31_limbs(std::array::from_fn(|i| row(12, i))),
        );
        check(
            Ext16M31::from_m31_limbs(std::array::from_fn(|i| row(0, i))),
            Ext16M31::from_m31_limbs(std::array::from_fn(|i| row(16, i))),
        );
    }
}
