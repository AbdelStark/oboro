use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext12M31, Ext16M31, ExtensionField, ObroHeader, RegimeFlags,
    Transcript512, M31,
};
use oboro_pcs::{
    circle::eval_circle_coeff_row_ext,
    interlevel::{PublicRecursiveClaim, SourceKind},
    terminal::encode_terminal_column,
    CircleFftPlan, CirclePoint, LigeritoLevelSpec, SaltedMerkleTree512,
};

fn salts(id: u32, count: usize) -> Vec<[u8; 64]> {
    (0..count)
        .map(|index| {
            let mut salt = [0; 64];
            salt[..4].copy_from_slice(&id.to_le_bytes());
            salt[4..12].copy_from_slice(&(index as u64).to_le_bytes());
            salt
        })
        .collect()
}

fn extension_value<F: ExtensionField>(index: usize) -> F {
    let bytes = (0..F::DEGREE)
        .flat_map(|limb| ((index + 1 + limb * (index + 3)) as u32).to_le_bytes())
        .collect::<Vec<_>>();
    F::read_le_bytes(&bytes).unwrap()
}

fn level(number: u8, rows: u32, cols: u32, depth: u32) -> LigeritoLevelSpec {
    LigeritoLevelSpec {
        level: number,
        log_rows: rows,
        log_cols: cols,
        blowup_bits: depth - cols,
        q_queries: 1200,
        cap_depth: 4,
    }
}

// Independently encode every scalar with the Circle basis at each point.
fn direct_columns<F: ExtensionField>(log_domain: u32, width: usize, rows: &[F]) -> Vec<Vec<M31>> {
    CirclePoint::standard_coset_domain(log_domain)
        .unwrap()
        .into_iter()
        .map(|point| {
            let column: Vec<F> = rows
                .chunks_exact(width)
                .map(|row| eval_circle_coeff_row_ext(row, width.ilog2(), point))
                .collect();
            encode_terminal_column(&column)
        })
        .collect()
}

fn check_three_levels<F: ExtensionField>(profile: ArithmeticProfile, kind: SourceKind) {
    // All three Circle domains are different. Each reduction fixes two row bits.
    let levels = [level(0, 1, 5, 7), level(1, 2, 3, 6), level(2, 2, 1, 5)];
    let ids = [5, 6, 7];
    let (width, domain) = (32, 128);
    let (coefficients, columns): (Vec<F>, _) = match kind {
        SourceKind::M31 => {
            let base: Vec<_> = (0..2 * width)
                .map(|i| M31::new((i * i + 13) as u32))
                .collect();
            let fft = CircleFftPlan::new(7).unwrap();
            let mut cols = vec![vec![]; domain];
            for row in base.chunks_exact(width) {
                let mut encoded = vec![M31::ZERO; domain];
                fft.forward_eval_m31(row, &mut encoded).unwrap();
                for (col, value) in cols.iter_mut().zip(encoded) {
                    col.push(value);
                }
            }
            (base.into_iter().map(F::from_m31).collect(), cols)
        }
        SourceKind::Extension => {
            let ext: Vec<_> = (0..2 * width).map(extension_value::<F>).collect();
            let cols = direct_columns(7, width, &ext);
            (ext, cols)
        }
    };
    let tree = SaltedMerkleTree512::build(ids[0], &columns, salts(ids[0], domain)).unwrap();
    let fresh = || {
        let mut tr = Transcript512::new(b"nc-three-level-circle");
        let header = ObroHeader::new(profile, RegimeFlags::from_bits_checked(0).unwrap(), 0);
        tr.absorb_wire_header(&header.encode()).unwrap();
        tr.absorb_phase1_root(b"predecessor", &tree.root()).unwrap();
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"row").unwrap();
        (tr, r)
    };
    let (mut prover_tr, r) = fresh();
    let row_weights = [F::ONE - r, r];
    let folded: Vec<_> = (0..width)
        .map(|i| coefficients[i] * row_weights[0] + coefficients[width + i] * r)
        .collect();
    let weights: Vec<_> = (0..width)
        .map(|i| extension_value::<F>(i + width))
        .collect();
    let value = weights
        .iter()
        .zip(&folded)
        .fold(F::ZERO, |s, (&w, &a)| s + a * w);
    let mut claim = PublicRecursiveClaim {
        levels: &levels,
        source_ids: &ids,
        source_kind: kind,
        root: tree.root(),
        row_weights: &row_weights,
        running_weights: &weights,
        value,
    };
    let mut proof = claim
        .open(
            &mut prover_tr,
            &folded,
            &tree,
            &columns,
            vec![salts(ids[1], 64), salts(ids[2], 32)],
        )
        .unwrap();
    let verify = |claim: &PublicRecursiveClaim<'_, F>, proof: &_| {
        let (mut tr, _) = fresh();
        claim.verify(&mut tr, proof)
    };
    verify(&claim, &proof).unwrap();
    assert_eq!(proof.reductions.len(), 2);
    let middle_columns = direct_columns(6, 8, &folded);
    let middle_tree =
        SaltedMerkleTree512::build(ids[1], &middle_columns, salts(ids[1], 64)).unwrap();
    assert_eq!(proof.reductions[0].successor_root, middle_tree.root());

    for i in 0..2 {
        proof.reductions[i].successor_root[0] ^= 1;
        assert!(verify(&claim, &proof).is_err());
        proof.reductions[i].successor_root[0] ^= 1;
        let rounds = &mut proof.reductions[i].rounds;
        assert_ne!(rounds[0], rounds[1]);
        rounds.swap(0, 1);
        assert!(verify(&claim, &proof).is_err());
        proof.reductions[i].rounds.swap(0, 1);
    }
    proof.reductions[1].predecessor_opening.opened_columns[0][1] += M31::ONE;
    assert!(verify(&claim, &proof).is_err());
    proof.reductions[1].predecessor_opening.opened_columns[0][1] -= M31::ONE;

    proof.reductions.swap(0, 1);
    assert!(verify(&claim, &proof).is_err());
    proof.reductions.swap(0, 1);
    let last = proof.reductions.pop().unwrap();
    assert!(verify(&claim, &proof).is_err());
    proof.reductions.push(last.clone());
    proof.reductions.push(last);
    assert!(verify(&claim, &proof).is_err());
    proof.reductions.pop();

    claim.source_kind = match kind {
        SourceKind::M31 => SourceKind::Extension,
        SourceKind::Extension => SourceKind::M31,
    };
    assert!(verify(&claim, &proof).is_err());
}

#[test]
fn nc_three_level_circle_chain_binds_source_layout_and_intermediate_reductions() {
    for kind in [SourceKind::M31, SourceKind::Extension] {
        check_three_levels::<Ext12M31>(ArithmeticProfile::ExactCqis12M31WorldB, kind);
        check_three_levels::<Ext16M31>(ArithmeticProfile::ExactCqis16M31Td, kind);
    }
}
