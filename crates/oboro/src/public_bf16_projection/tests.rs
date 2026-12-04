use super::*;
use oboro_core::Ext12M31;
use oboro_pcs::{CircleFftPlan, SaltedMerkleTree512, UdrError};

fn level(level: u8, rows: u32, cols: u32, blowup: u32, q: usize) -> LigeritoLevelSpec {
    LigeritoLevelSpec {
        level,
        log_rows: rows,
        log_cols: cols,
        blowup_bits: blowup,
        cap_depth: 2,
        q_queries: q,
    }
}

#[test]
fn aggregate_degree_is_charged_on_top_of_both_levels_and_the_reduction() {
    // At this Ext12 boundary only 1261 further field terms fit. The public
    // projection uses Ext16, but its budget function is field-generic.
    let levels = [level(0, 4, 2, 1, 885), level(1, 1, 1, 3, 667)];
    require_composed_recursive_budget::<Ext12M31>(&levels, 1261).unwrap();
    assert!(matches!(
        require_composed_recursive_budget::<Ext12M31>(&levels, 1262),
        Err(VerifyError::Udr(UdrError::InsufficientPolicy3Security))
    ));
}

#[test]
fn verifies_public_integer_projection_with_only_core_ir_and_pcs() {
    // One finite row [1,-2,3,4], with public activation [1,1,+0,1].
    // Its exact integer dot is 3. This test also runs in verifier-only builds.
    let w = [0x3f80u16, 0xc000, 0x4040, 0x4080];
    let x = [0x3f80, 0x3f80, 0, 0x3f80];
    let w_grid = Bf16DigitGrid::from_words(&w).unwrap();
    let row = [1, -2, 3, 4].map(M31::from_i64);
    let mut encoded = vec![M31::ZERO; 8];
    CircleFftPlan::new(3)
        .unwrap()
        .forward_eval_m31(&row, &mut encoded)
        .unwrap();
    let columns: Vec<_> = encoded.into_iter().map(|word| vec![word]).collect();
    let tree = SaltedMerkleTree512::build(19, &columns, vec![[19; 64]; 8]).unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: digest(w.iter().map(|v| v.to_le_bytes())),
        weight_grid: w_grid,
        rows: 1,
        k: 4,
        low_output_bits: 0,
        levels: vec![level(0, 0, 2, 1, 1800), level(1, 1, 1, 1, 1800)],
        source_ids: vec![19, 20],
    };
    let statement = PublicBf16Projection {
        anchor: &anchor,
        activation: &x,
        output_bits: &[0x4040],
        pair_sums: &[3],
    };
    let Prepared {
        mut transcript,
        rows,
        columns: weights,
        value,
    } = statement.prepare().unwrap();
    assert_eq!(rows, [F::ONE]);
    assert_eq!(weights, [F::ONE, F::ONE, F::ZERO, F::ONE]);
    assert_eq!(value, F::from_i64(3));
    let proof = anchor
        .claim(&rows, &weights, value)
        .open(
            &mut transcript,
            &row.map(|v| F::ONE.scale_m31(v)),
            &tree,
            &columns,
            vec![vec![[20; 64]; 4]],
        )
        .unwrap();
    statement.verify(&proof).unwrap();
    // Signed zero leaves every contraction and rounded output unchanged, but
    // its original bits are bound as part of the serving input.
    let negative_zero = [0x3f80, 0x3f80, 0x8000, 0x3f80];
    assert!(PublicBf16Projection {
        activation: &negative_zero,
        ..statement
    }
    .verify(&proof)
    .is_err());
}
