use oboro_core::{ExtensionField, M31};

/// Encodes one predecessor column in row order, with each row's canonical tower limbs contiguous.
pub fn encode_terminal_column<F: ExtensionField>(rows: &[F]) -> Vec<M31> {
    let mut column = Vec::with_capacity(rows.len() * F::DEGREE);
    let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
    for row in rows {
        append_scalar(&mut column, *row, &mut bytes);
    }
    column
}

pub(crate) fn append_scalar<F: ExtensionField>(
    column: &mut Vec<M31>,
    value: F,
    bytes: &mut Vec<u8>,
) {
    bytes.clear();
    value.write_le_bytes(bytes);
    for word in bytes.chunks_exact(4) {
        let limb = u32::from_le_bytes(word.try_into().expect("four-byte limb"));
        column.push(M31::from_canonical_checked(limb).expect("canonical field encoding"));
    }
}

pub(crate) fn fold_column<F: ExtensionField>(column: &[M31], row_weights: &[F]) -> Option<F> {
    if column.len() != row_weights.len().checked_mul(F::DEGREE)? {
        return None;
    }
    let mut bytes = Vec::with_capacity(F::WIRE_BYTES);
    let mut folded = F::ZERO;
    for (row, &weight) in column.chunks_exact(F::DEGREE).zip(row_weights) {
        bytes.clear();
        for limb in row {
            bytes.extend_from_slice(&limb.value().to_le_bytes());
        }
        folded += F::read_le_bytes(&bytes)? * weight;
    }
    Some(folded)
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
