use super::*;
type F = Ext12M31;

fn statement(vocabulary: Vocabulary) -> PublicEmbeddingStatement {
    PublicEmbeddingStatement {
        model_root: [21; 64],
        vocabulary,
        hidden_width: 2,
        tokens: vec![0, vocabulary.size() as u32 - 1, 1],
        token_point: vec![F::from_i64(-1), F::from_i64(2)],
        hidden_point: vec![F::W],
        claim: F::ZERO,
    }
}

fn eq_at(point: &[F], index: usize) -> F {
    point.iter().enumerate().fold(F::ONE, |value, (b, &r)| {
        value * if index >> b & 1 == 0 { F::ONE - r } else { r }
    })
}

// Sum the equality polynomial on [0,limit) without using any prover tables.
#[cfg(not(miri))]
fn prefix_mass(point: &[F], limit: usize) -> F {
    if limit == 0 {
        return F::ZERO;
    }
    if limit == 1 << point.len() {
        return F::ONE;
    }
    let (&r, rest) = point.split_last().unwrap();
    let half = 1 << rest.len();
    if limit < half {
        (F::ONE - r) * prefix_mass(rest, limit)
    } else {
        F::ONE - r + r * prefix_mass(rest, limit - half)
    }
}

// The mandatory native cases traverse the actual 17- and 18-bit domains. Miri
// exercises this same sumcheck loop on a small table and checks the public input guards.
#[cfg(not(miri))]
#[test]
fn both_production_vocabulary_domains_use_one_physical_scan() {
    for (vocab, bytes) in [
        (Vocabulary::Llama3_8B, 2_448),
        (Vocabulary::Maverick, 2_592),
    ] {
        let mut stmt = statement(vocab);
        let size = vocab.size();
        let rows: [[i8; 2]; 3] = [[-4, 6], [3, -5], [7, -8]];
        let rd = stmt.hidden_point[0];
        let at_d = rows.map(|[a, b]| {
            F::from_i64(i64::from(a)) + rd * F::from_i64(i64::from(b) - i64::from(a))
        });
        // For r_t=(-1,2), the physical token weights are [-2,1,4].
        stmt.claim = F::from_i64(-2) * at_d[0] + at_d[2] + F::from_i64(4) * at_d[1];
        let mut read_cells = 0;
        let proof = prover::prove_from_rows(&stmt, |v| {
            assert_eq!(v * 2, read_cells);
            read_cells += 2;
            &rows[if v + 1 == size { 2 } else { v % 2 }]
        })
        .unwrap();
        assert_eq!(read_cells, 2 * size);
        assert_eq!(proof.rounds.len() * 3 * 48, bytes);
        let opening = replay_public_embedding(&stmt, &proof).unwrap();
        let r = &opening.r_v;
        let even_odd = at_d[0] + r[0] * (at_d[1] - at_d[0]);
        let expected =
            prefix_mass(&r[1..], size / 2) * even_odd + eq_at(r, size - 1) * (at_d[2] - at_d[1]);
        assert_eq!(opening.value, expected);
        assert_eq!(opening.model_root, stmt.model_root);
        assert_eq!(opening.vocabulary, vocab);
        assert_eq!(opening.hidden_width, 2);
        assert_eq!(opening.r_d, stmt.hidden_point);
    }
}

#[test]
fn quadratic_rounds_match_direct_small_hypercube_sums() {
    let stmt = statement(Vocabulary::Maverick);
    let a = [2, -1, 0, 3, -4, 0, 2, 1].map(F::from_i64);
    let b = [-3, 2, 5, 0, 1, -1, 4, 3].map(F::from_i64);
    let initial = a.iter().zip(b).fold(F::ZERO, |s, (&x, y)| s + x * y);
    let proof = prover::prove_sumcheck(&mut stmt.start().unwrap(), initial, a.to_vec(), b.to_vec())
        .unwrap();
    let mut tr = stmt.start().unwrap();
    let mut prefix = Vec::new();
    let mut claim = initial;
    for (round, &values) in proof.rounds.iter().enumerate() {
        for (x, &value) in values.iter().enumerate() {
            let mut independent = F::ZERO;
            for suffix in 0..1 << (2 - round) {
                let mut point = prefix.clone();
                point.push(F::from_i64(x as i64));
                for bit in 0..2 - round {
                    point.push(F::from_i64((suffix >> bit & 1) as i64));
                }
                let eval = |table: &[F]| {
                    table
                        .iter()
                        .enumerate()
                        .fold(F::ZERO, |s, (i, &v)| s + v * eq_at(&point, i))
                };
                independent += eval(&a) * eval(&b);
            }
            assert_eq!(value, independent);
        }
        prefix.push(advance_round(&mut tr, round, values, &mut claim).unwrap());
    }
    assert_eq!(
        proof.embedding_value,
        b.iter()
            .enumerate()
            .fold(F::ZERO, |s, (i, &v)| s + v * eq_at(&prefix, i))
    );
}

#[cfg(not(miri))]
#[test]
fn repeated_tokens_and_a_nonpower_hidden_width_match_direct_embedding() {
    let mut stmt = statement(Vocabulary::Llama3_8B);
    stmt.tokens[2] = 0;
    stmt.hidden_width = 3;
    stmt.hidden_point = vec![F::from_i64(2), F::from_i64(-1)];
    let mut matrix = vec![0i8; stmt.vocabulary.size() * 3];
    matrix[..3].copy_from_slice(&[-6, 7, 9]);
    let last = matrix.len() - 3;
    matrix[last..].copy_from_slice(&[1, -2, 3]);
    // Hidden masses [-2,4,1] yield E(0,r_d)=49 and E(last,r_d)=-7.
    // The real tokens put masses -2+4=2 on ID zero and 1 on the final ID.
    stmt.claim = F::from_i64(91);
    let mut proof = prove_public_embedding(&stmt, &matrix).unwrap();
    let opening = replay_public_embedding(&stmt, &proof).unwrap();
    assert_eq!(
        opening.value,
        F::from_i64(49) * eq_at(&opening.r_v, 0)
            - F::from_i64(7) * eq_at(&opening.r_v, stmt.vocabulary.size() - 1)
    );
    proof.embedding_value += F::ONE;
    assert_eq!(
        replay_public_embedding(&stmt, &proof).unwrap_err(),
        PublicEmbeddingError::ClaimMismatch
    );
}

// Replaying a full 17-round transcript is covered by both native CI profiles.
#[cfg(not(miri))]
#[test]
fn replay_keeps_the_opening_when_the_tokens_have_zero_total_contribution() {
    let mut stmt = statement(Vocabulary::Llama3_8B);
    stmt.token_point = vec![F::ONE, F::ONE]; // The fourth token slot is empty.
    let proof = PublicEmbeddingProof {
        rounds: vec![[F::ZERO; 3]; 17],
        embedding_value: F::W,
    };
    let opening = replay_public_embedding(&stmt, &proof).unwrap();
    assert_eq!((opening.r_v.len(), opening.value), (17, F::W));
    // The root opening must still authenticate the claimed W when the product vanishes.
    // Statement fields must affect the very first coordinate.
    for edit in 0..4 {
        let mut changed = stmt.clone();
        match edit {
            0 => changed.model_root[0] ^= 1,
            1 => changed.tokens.swap(0, 1),
            2 => changed.token_point[0] = F::W,
            _ => changed.hidden_point[0] = F::ONE,
        }
        let changed_coordinate = advance_round(
            &mut changed.start().unwrap(),
            0,
            proof.rounds[0],
            &mut changed.claim,
        )
        .unwrap();
        assert_ne!(changed_coordinate, opening.r_v[0]);
    }
}

#[test]
fn validates_geometry_token_bounds_and_message_consistency() {
    for vocab in [Vocabulary::Llama3_8B, Vocabulary::Maverick] {
        let mut stmt = statement(vocab);
        let mut proof = PublicEmbeddingProof {
            rounds: vec![[F::ZERO; 3]; vocab.bits()],
            embedding_value: F::ZERO,
        };
        stmt.tokens[0] = vocab.size() as u32;
        assert_eq!(
            replay_public_embedding(&stmt, &proof).unwrap_err().code(),
            ErrorCode::MOE_015
        );
        stmt.tokens[0] = 0;
        stmt.hidden_width = usize::MAX;
        assert_eq!(
            prove_public_embedding(&stmt, &[]).unwrap_err(),
            PublicEmbeddingError::InvalidGeometry
        );
        stmt.hidden_width = 2;
        stmt.hidden_point.clear();
        assert_eq!(
            replay_public_embedding(&stmt, &proof).unwrap_err(),
            PublicEmbeddingError::InvalidGeometry
        );
        stmt.hidden_point.push(F::W);
        proof.rounds[0][0] = F::ONE;
        assert_eq!(
            replay_public_embedding(&stmt, &proof).unwrap_err(),
            PublicEmbeddingError::ClaimMismatch
        );
        proof.rounds.pop();
        assert_eq!(
            replay_public_embedding(&stmt, &proof).unwrap_err(),
            PublicEmbeddingError::InvalidGeometry
        );
    }
}
