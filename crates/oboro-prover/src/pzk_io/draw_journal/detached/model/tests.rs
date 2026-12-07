use super::*;
use crate::pzk_io::draw_journal::detached::tests::Words;
use oboro_core::{Ext12M31, Ext16M31};
use oboro_pcs::{
    circle::eval_circle_coeff_row, mask_prefix::MaskPrefixLayout, CirclePoint, SaltedMerkleTree512,
};

// Direct evaluations of every physical row, independent of the issuer's FFT
// and extension serialization. Synthetic entropy fixes the complete original.
fn original_matrix<F: ExtensionField>() {
    let layout = MaskPrefixLayout::new(4, 4, 7, 1, 2, 2).unwrap();
    let plan = PrivateSingletonModelPlanV2 {
        registered_ir: [17; 64],
        source_id: 47,
        rows_data: 2,
        epochs: 2,
        raw_draws: 2,
        coefficients: layout,
    };
    let n = 1 << layout.log_domain();
    let path = std::env::temp_dir().join(format!(
        "oboro-original-matrix-kat-{}-{}",
        std::process::id(),
        F::DEGREE
    ));
    let weights = [vec![-128, 0, 127, -1], vec![17, -3, 9, 55]];
    let mut m = PrivateSingletonModelRegistration::<F>::sample(
        plan,
        &weights,
        &path,
        n * (2 + 3 * F::DEGREE),
        &mut Words(0),
    )
    .unwrap();
    let occupied = layout.mask_len() + 4;
    let mut word = 0u32;
    let mut next = || {
        word += 1;
        M31::new(word)
    };
    let mut rows = Vec::new();
    for (i, w) in weights.iter().enumerate() {
        let mut row = vec![M31::ZERO; layout.width()];
        for v in &mut row[..layout.mask_len()] {
            *v = next();
        }
        for (&v, c) in w.iter().zip(&mut row[layout.mask_len()..]) {
            *c = M31::from_i64(i64::from(v));
        }
        assert_eq!(row, m.data.expose_secret()[i]);
        rows.push(row);
    }
    for block in 0..=2 {
        let mut limbs = vec![vec![M31::ZERO; layout.width()]; F::DEGREE];
        for i in 0..occupied {
            for r in &mut limbs {
                r[i] = next();
            }
        }
        if block > 0 {
            let epoch = block - 1;
            let mut mask = m.epochs[epoch].take().unwrap();
            let online = mask
                .ledger
                .consume_row_once(mask.slot, epoch as u64, 0)
                .unwrap();
            for (i, v) in online.iter().enumerate() {
                let mut bytes = Vec::new();
                v.write_le_bytes(&mut bytes);
                for (j, w) in bytes.chunks_exact(4).enumerate() {
                    assert_eq!(
                        u32::from_le_bytes(w.try_into().unwrap()),
                        limbs[j][i].value()
                    );
                }
            }
            assert!(mask
                .ledger
                .consume_row_once(mask.slot, epoch as u64, 0)
                .is_err());
            mask.ledger.finalize_epoch().unwrap();
        }
        rows.extend(limbs);
    }
    let gen = CirclePoint::subgroup_generator(layout.log_domain() + 1).unwrap();
    let columns = (0..n)
        .map(|q| {
            let p = gen.mul_scalar(2 * q as u64 + 1);
            rows.iter()
                .map(|r| eval_circle_coeff_row(r, 4, p))
                .collect()
        })
        .collect::<Vec<Vec<M31>>>();
    let mut salts = vec![[0; 64]; n];
    for s in &mut salts {
        for w in s.chunks_exact_mut(4) {
            w.copy_from_slice(&next().value().to_le_bytes());
        }
    }
    let tree = SaltedMerkleTree512::build(plan.source_id, &columns, salts).unwrap();
    assert_eq!(tree.root(), m.root());
    let queries = [7, 5, 7];
    let actual = m.original.open_q44(2, &queries).unwrap();
    let expected = tree.open_q44(2, &queries, &columns).unwrap();
    assert_eq!(actual, expected);
    // Registration and both online PSCs are distinct authenticated rows.
    for col in &actual.opened_columns {
        let blocks = &col[2..];
        for a in 0..3 {
            for b in a + 1..3 {
                assert_ne!(
                    &blocks[a * F::DEGREE..(a + 1) * F::DEGREE],
                    &blocks[b * F::DEGREE..(b + 1) * F::DEGREE]
                );
            }
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn signed_matrix_and_all_registration_epoch_blocks_match_original_salted_source() {
    original_matrix::<Ext12M31>();
    original_matrix::<Ext16M31>();
}
