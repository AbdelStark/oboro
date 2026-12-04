use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext12M31, Ext16M31, ExtensionField, ObroHeader, RegimeFlags,
    Transcript512, M31,
};
use oboro_pcs::{
    terminal::{encode_terminal_column, TerminalClaim},
    CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512,
};

fn transcript<F: ExtensionField>(
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    root: &[u8; 64],
) -> (Transcript512, F) {
    let mut tr = Transcript512::new(b"nc-terminal-fold");
    let header = ObroHeader::new(profile, flags, 0);
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr.absorb_phase1_root(b"predecessor", root).unwrap();
    let challenge = tr.squeeze_ext(ChallengePhase::Sumcheck, b"row").unwrap();
    (tr, challenge)
}

fn scalar<F: ExtensionField>(seed: u32) -> F {
    let bytes = (0..F::DEGREE as u32)
        .flat_map(|i| (seed + i * (seed + 1)).to_le_bytes())
        .collect::<Vec<_>>();
    F::read_le_bytes(&bytes).unwrap()
}

fn check_terminal_fold<F: ExtensionField>(profile: ArithmeticProfile, wrong: ArithmeticProfile) {
    let level = LigeritoLevelSpec {
        level: 0,
        log_rows: 1,
        log_cols: 2,
        blowup_bits: 8,
        q_queries: 1600,
        cap_depth: 2,
    };
    let plan = CircleFftPlan::new(level.log_cols + level.blowup_bits).unwrap();
    let rows = [[1, 7, 3, 5], [2, 1, 8, 4]].map(|row| row.map(scalar::<F>));
    let evaluations = rows.map(|row| {
        let mut encoded = vec![F::ZERO; plan.domain_size()];
        plan.forward_eval_ext(&row, &mut encoded).unwrap();
        encoded
    });
    let columns = (0..plan.domain_size())
        .map(|j| encode_terminal_column(&[evaluations[0][j], evaluations[1][j]]))
        .collect::<Vec<_>>();
    let salts = (0..plan.domain_size()).map(|i| [i as u8; 64]).collect();
    let tree = SaltedMerkleTree512::build(9, &columns, salts).unwrap();
    let public = RegimeFlags::from_bits_checked(0).unwrap();
    let root = tree.root();
    let replay = || transcript::<F>(profile, public, &root).0;
    let (_, r) = transcript::<F>(profile, public, &root);
    let row_weights = [F::ONE - r, r];
    let folded: [F; 4] =
        std::array::from_fn(|j| rows[0][j] * row_weights[0] + rows[1][j] * row_weights[1]);
    let running_weights = [scalar::<F>(17), scalar::<F>(17), F::ONE, scalar::<F>(23)];
    let inner_product = |coefficients: &[F; 4]| {
        coefficients
            .iter()
            .zip(running_weights)
            .fold(F::ZERO, |sum, (&a, b)| sum + a * b)
    };
    let mut claim = TerminalClaim {
        level,
        source_id: tree.source_id(),
        root: tree.root(),
        row_weights: &row_weights,
        running_weights: &running_weights,
        value: inner_product(&folded),
    };
    let confidential = || transcript::<F>(profile, RegimeFlags::default_zk_cached(), &root).0;
    assert!(matches!(
        claim.open(&mut confidential(), &folded, &tree, &columns),
        Err(oboro_pcs::wire::VerifyError::ConfidentialProfileUnavailable)
    ));
    let proof = claim.open(&mut replay(), &folded, &tree, &columns).unwrap();
    claim.verify(&mut replay(), &folded, &proof).unwrap();

    assert!(matches!(
        claim.verify(&mut confidential(), &folded, &proof),
        Err(oboro_pcs::wire::VerifyError::ConfidentialProfileUnavailable)
    ));

    // Preserve the inner product and supply the *new* requested openings from the genuine tree.
    let mut changed = folded;
    changed[0] += F::ONE;
    changed[1] -= F::ONE;
    assert_eq!(inner_product(&changed), claim.value);
    let genuine_openings = claim
        .open(&mut replay(), &changed, &tree, &columns)
        .unwrap();
    assert_ne!(genuine_openings, proof);
    assert!(claim
        .verify(&mut replay(), &changed, &genuine_openings)
        .is_err());

    let rejects = |claim: &TerminalClaim<'_, F>| {
        assert!(claim.verify(&mut replay(), &folded, &proof).is_err());
    };
    claim.value += F::ONE;
    rejects(&claim);
    claim.value -= F::ONE;
    claim.root[0] ^= 1;
    rejects(&claim);
    claim.root[0] ^= 1;
    claim.source_id += 1;
    rejects(&claim);
    claim.source_id -= 1;
    let mut mismatched = Transcript512::new(b"nc-terminal-fold");
    let header = ObroHeader::new(wrong, public, 0);
    mismatched.absorb_wire_header(&header.encode()).unwrap();
    mismatched
        .absorb_phase1_root(b"predecessor", &root)
        .unwrap();
    assert!(matches!(
        claim.verify(&mut mismatched, &folded, &proof),
        Err(oboro_pcs::wire::VerifyError::Transcript(
            oboro_core::TranscriptError::ChallengeFieldMismatch { .. }
        ))
    ));

    let mut damaged = proof.clone();
    damaged.opened_columns[0][F::DEGREE] += M31::ONE;
    assert!(claim.verify(&mut replay(), &folded, &damaged).is_err());
    let mut damaged = proof.clone();
    damaged.dedup_siblings[0][0] ^= 1;
    assert!(claim.verify(&mut replay(), &folded, &damaged).is_err());

    claim.level.q_queries = 1;
    assert!(claim.open(&mut replay(), &folded, &tree, &columns).is_err());
    claim.level.q_queries = 1600;
    claim.level.log_rows += 1;
    rejects(&claim);
    claim.level.log_rows -= 1;
    claim.level.blowup_bits += 1;
    rejects(&claim);
}

#[test]
fn nc_terminal_circle_fold_authenticates_the_predecessor_and_running_claim() {
    use ArithmeticProfile::{ExactCqis12M31WorldB, ExactCqis16M31Td};
    check_terminal_fold::<Ext12M31>(ExactCqis12M31WorldB, ExactCqis16M31Td);
    check_terminal_fold::<Ext16M31>(ExactCqis16M31Td, ExactCqis12M31WorldB);
}
