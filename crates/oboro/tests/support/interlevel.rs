use oboro_core::{
    ArithmeticProfile, ChallengePhase, ExtensionField, ObroHeader, RegimeFlags, Transcript512, M31,
};
use oboro_pcs::{
    interlevel::PublicInterlevelClaim, terminal::encode_terminal_column, CircleFftPlan,
    LigeritoLevelSpec, SaltedMerkleTree512,
};

fn row_challenge<F: ExtensionField>(
    profile: ArithmeticProfile,
    root: &[u8; 64],
) -> (Transcript512, F) {
    let mut tr = Transcript512::new(b"nc-two-level-circle");
    let header = ObroHeader::new(profile, RegimeFlags::from_bits_checked(0).unwrap(), 0);
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr.absorb_phase1_root(b"predecessor", root).unwrap();
    let r = tr.squeeze_ext(ChallengePhase::Sumcheck, b"row").unwrap();
    (tr, r)
}

fn scalar<F: ExtensionField>(seed: u32) -> F {
    let bytes = (0..F::DEGREE as u32)
        .flat_map(|i| (seed + i * (seed + 1)).to_le_bytes())
        .collect::<Vec<_>>();
    F::read_le_bytes(&bytes).unwrap()
}

pub(super) fn cpu_columns<F: ExtensionField>(
    log_domain: u32,
    width: usize,
    coefficients: &[F],
) -> Vec<Vec<M31>> {
    let plan = CircleFftPlan::new(log_domain).unwrap();
    let mut columns = vec![vec![]; plan.domain_size()];
    for row in coefficients.chunks_exact(width) {
        let mut encoded = vec![F::ZERO; plan.domain_size()];
        plan.forward_eval_ext(row, &mut encoded).unwrap();
        for (col, value) in columns.iter_mut().zip(encoded) {
            col.extend(encode_terminal_column(&[value]));
        }
    }
    columns
}

fn salts(id: u32, leaves: usize) -> Vec<[u8; 64]> {
    (0..leaves)
        .map(|index| {
            let mut salt = [0; 64];
            salt[..4].copy_from_slice(&id.to_le_bytes());
            salt[4..12].copy_from_slice(&(index as u64).to_le_bytes());
            salt
        })
        .collect()
}

pub(super) fn check_two_levels<F: ExtensionField>(
    profile: ArithmeticProfile,
    next_row_bits: u32,
    next_depth: u32,
    encode: impl Fn(u32, usize, &[F]) -> Vec<Vec<M31>>,
) {
    let source = LigeritoLevelSpec {
        level: 0,
        log_rows: 1,
        log_cols: 3,
        blowup_bits: 5,
        q_queries: 1600,
        cap_depth: 4,
    };
    let successor = LigeritoLevelSpec {
        level: 1,
        log_rows: next_row_bits,
        log_cols: 3 - next_row_bits,
        blowup_bits: next_depth - (3 - next_row_bits),
        q_queries: 1600,
        cap_depth: 4,
    };
    let input: Vec<_> = (0..16).map(|i| scalar::<F>(1 + i * (i + 2))).collect();
    let columns = encode(
        source.log_cols + source.blowup_bits,
        1 << source.log_cols,
        &input,
    );
    let tree = SaltedMerkleTree512::build(71, &columns, salts(71, columns.len())).unwrap();
    let root = tree.root();
    let fresh = || row_challenge::<F>(profile, &root);
    let (mut prover_tr, r) = fresh();
    let row_weights = [F::ONE - r, r];
    let folded: Vec<_> = (0..8)
        .map(|j| row_weights[0] * input[j] + row_weights[1] * input[8 + j])
        .collect();
    let weights: Vec<_> = (0..8).map(|j| scalar::<F>(j + 13)).collect();
    let value = weights
        .iter()
        .zip(&folded)
        .fold(F::ZERO, |s, (&w, &a)| s + w * a);
    let successor_columns = cpu_columns(
        successor.log_cols + successor.blowup_bits,
        1 << successor.log_cols,
        &folded,
    );
    let successor_tree =
        SaltedMerkleTree512::build(72, &successor_columns, salts(72, successor_columns.len()))
            .unwrap();
    let n1 = 1 << (successor.log_cols + successor.blowup_bits);
    let mut statement = PublicInterlevelClaim {
        levels: [source, successor],
        source_ids: [71, 72],
        root,
        row_weights: &row_weights,
        running_weights: &weights,
        value,
    };
    let mut proof = statement
        .open_with_encoder::<oboro_pcs::wire::VerifyError>(
            &mut prover_tr,
            &folded,
            &tree,
            &columns,
            salts(72, n1),
            |log, width, data| Ok(encode(log, width, data)),
        )
        .unwrap();
    assert_eq!(proof.successor_root, successor_tree.root());
    let verify = |claim: &PublicInterlevelClaim<'_, F>, proof: &_| {
        let (mut tr, _) = fresh();
        claim.verify(&mut tr, proof)
    };
    verify(&statement, &proof).unwrap();

    // This successor still satisfies the input inner product. Its generator claims
    // must also match the openings from the trusted predecessor.
    let mut changed = folded.clone();
    changed[0] += weights[1];
    changed[1] -= weights[0];
    assert_eq!(
        changed
            .iter()
            .zip(&weights)
            .fold(F::ZERO, |s, (&a, &b)| s + a * b),
        value
    );
    let (mut tr, _) = fresh();
    assert!(matches!(
        statement.open(&mut tr, &changed, &tree, &columns, salts(72, n1)),
        Err(oboro_pcs::wire::VerifyError::SumcheckRoundConsistencyFailed { round: 0 })
    ));
    assert_eq!(proof.rounds.len(), next_row_bits as usize);
    for round in 0..proof.rounds.len() {
        proof.rounds[round][2] += F::ONE;
        assert!(verify(&statement, &proof).is_err());
        proof.rounds[round][2] -= F::ONE;
    }
    proof.successor_root[7] ^= 1;
    assert!(verify(&statement, &proof).is_err());
    proof.successor_root[7] ^= 1;
    statement.value += F::ONE;
    assert!(verify(&statement, &proof).is_err());
    statement.value -= F::ONE;
    statement.root[7] ^= 1;
    assert!(verify(&statement, &proof).is_err());
    statement.root[7] ^= 1;
    proof.predecessor_opening.opened_columns[0][F::DEGREE] += M31::ONE;
    assert!(verify(&statement, &proof).is_err());
    proof.predecessor_opening.opened_columns[0][F::DEGREE] -= M31::ONE;
    proof.terminal_opening.opened_columns[0][0] += M31::ONE;
    assert!(verify(&statement, &proof).is_err());
    proof.terminal_opening.opened_columns[0][0] -= M31::ONE;
    proof.terminal[0] += F::ONE;
    assert!(verify(&statement, &proof).is_err());
}
