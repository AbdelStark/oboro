use super::{prove_public_async, replay_public_async, PublicAsyncRequest, PublicAsyncStatement};
use oboro_core::{ErrorCode, Ext12M31 as F, OboroErrorCode};

// Evaluate the Boolean Lagrange basis directly, using bit 0 for point[0].
fn basis(point: &[F], index: usize) -> F {
    point.iter().enumerate().fold(F::ONE, |product, (bit, &r)| {
        product
            * if index & (1 << bit) == 0 {
                F::ONE - r
            } else {
                r
            }
    })
}

fn direct_weight_mle(weights: &[i8], r_j: &[F], r_k: &[F]) -> F {
    let columns = 1 << r_k.len();
    weights
        .iter()
        .enumerate()
        .fold(F::ZERO, |sum, (i, &weight)| {
            sum + basis(r_j, i / columns) * basis(r_k, i % columns) * F::from_i64(i64::from(weight))
        })
}

fn direct_request_claim(weights: &[i8], point: &[F], activations: &[F]) -> F {
    let mut claim = F::ZERO;
    for (j, row) in weights.chunks_exact(activations.len()).enumerate() {
        let row_dot = row
            .iter()
            .zip(activations)
            .fold(F::ZERO, |acc, (&w, &a)| acc + a * F::from_i64(i64::from(w)));
        claim += basis(point, j) * row_dot;
    }
    claim
}

fn fixture(log_j: u8, log_k: u8, batch: usize) -> (PublicAsyncStatement, Vec<i8>) {
    let rows = 1usize << log_j;
    let cols = 1usize << log_k;
    let weights: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (j, k) = (i / cols, i % cols);
            ((17 * j + 11 * k + 5 * j * k) % 31) as i8 - 15
        })
        .collect();
    let requests = (0..batch)
        .map(|b| {
            let output_point: Vec<_> = (0..usize::from(log_j))
                .map(|bit| F::W + F::from_i64((1 + bit + 3 * b) as i64))
                .collect();
            let activations: Vec<_> = (0..cols)
                .map(|k| F::from_i64((b + 2 * k + b * k) as i64) + F::W)
                .collect();
            let claim = direct_request_claim(&weights, &output_point, &activations);
            PublicAsyncRequest {
                output_point,
                activations,
                claim,
            }
        })
        .collect();
    (
        PublicAsyncStatement {
            weight_root: [0x51; 64],
            log_j,
            log_k,
            requests,
        },
        weights,
    )
}

fn check_opening(statement: &PublicAsyncStatement, weights: &[i8]) {
    let proof = prove_public_async(statement, weights).unwrap();
    assert_eq!(
        proof.rounds.len(),
        usize::from(statement.log_k + statement.log_j)
    );
    let opening = replay_public_async(statement, &proof).unwrap();
    assert_eq!(opening.weight_root, statement.weight_root);
    assert_eq!(opening.r_k.len(), usize::from(statement.log_k));
    assert_eq!(opening.r_j.len(), usize::from(statement.log_j));
    assert_eq!(
        opening.value,
        direct_weight_mle(weights, &opening.r_j, &opening.r_k)
    );
}

#[test]
fn terminal_weight_matches_direct_mle_for_public_batches() {
    for batch in [1, 2, 3, 8, 64] {
        let (log_j, log_k) = if batch == 64 { (1, 1) } else { (2, 3) };
        let (statement, weights) = fixture(log_j, log_k, batch);
        check_opening(&statement, &weights);
    }
}

#[test]
fn repeated_points_and_dependent_activation_rows_preserve_the_reduction() {
    let (mut statement, weights) = fixture(2, 1, 3);
    let first_point = statement.requests[0].output_point.clone();
    let first_activations = statement.requests[0].activations.clone();
    statement.requests[1].output_point = first_point;
    for (b, request) in statement.requests.iter_mut().enumerate() {
        request.activations = first_activations
            .iter()
            .map(|&x| x * F::from_i64(b as i64 + 1))
            .collect();
        request.claim = direct_request_claim(&weights, &request.output_point, &request.activations);
    }
    check_opening(&statement, &weights);
}

#[test]
fn singleton_matrix_dimensions_have_no_rounds_for_their_axis() {
    for (log_j, log_k) in [(0, 0), (0, 2), (2, 0)] {
        let (statement, weights) = fixture(log_j, log_k, 2);
        check_opening(&statement, &weights);
    }
}

#[test]
fn zero_activation_factors_still_return_the_model_opening() {
    let (mut statement, mut weights) = fixture(1, 2, 2);
    weights.fill(-9);
    for request in &mut statement.requests {
        request.activations.fill(F::ZERO);
        request.claim = F::ZERO;
    }
    let proof = prove_public_async(&statement, &weights).unwrap();
    assert!(proof.rounds.iter().all(|round| *round == [F::ZERO; 3]));
    let opening = replay_public_async(&statement, &proof).unwrap();
    assert_eq!(opening.weight_root, statement.weight_root);
    assert_eq!(opening.value, F::from_i64(-9));
    assert_eq!(
        opening.value,
        direct_weight_mle(&weights, &opening.r_j, &opening.r_k)
    );
}

#[test]
fn column_projection_crosses_the_64_column_tile_boundary() {
    let (statement, weights) = fixture(1, 7, 2);
    let mut reads = Vec::new();
    let proof = super::prover::prove_from_tiles(&statement, weights.len(), |range| {
        assert!((1..=64).contains(&range.len()));
        reads.extend(range.clone());
        &weights[range]
    })
    .unwrap();
    assert_eq!(reads.len(), 2 * weights.len());
    for pass in reads.chunks_exact_mut(weights.len()) {
        pass.sort_unstable();
        assert!(pass.iter().copied().eq(0..weights.len()));
    }
    let opening = replay_public_async(&statement, &proof).unwrap();
    assert_eq!(
        opening.value,
        direct_weight_mle(&weights, &opening.r_j, &opening.r_k)
    );
}

#[test]
fn invalid_statement_geometry_or_weight_count_is_rejected() {
    let (valid, weights) = fixture(2, 1, 2);
    let proof = prove_public_async(&valid, &weights).unwrap();
    let assert_invalid = |statement: &PublicAsyncStatement| {
        assert_eq!(
            prove_public_async(statement, &weights).unwrap_err().code(),
            ErrorCode::IR_015
        );
        assert_eq!(
            replay_public_async(statement, &proof).unwrap_err().code(),
            ErrorCode::IR_015
        );
    };

    for bad_batch in [0, 65] {
        let (bad, _) = fixture(2, 1, bad_batch);
        assert_invalid(&bad);
    }
    for (log_j, log_k) in [(15, 1), (2, 15), (u8::MAX, u8::MAX)] {
        let (mut bad, _) = fixture(2, 1, 2);
        bad.log_j = log_j;
        bad.log_k = log_k;
        assert_invalid(&bad);
    }
    let (mut bad_point, _) = fixture(2, 1, 2);
    bad_point.requests[1].output_point.pop();
    assert_invalid(&bad_point);
    let (mut bad_row, _) = fixture(2, 1, 2);
    bad_row.requests[1].activations.push(F::ONE);
    assert_invalid(&bad_row);
    assert!(prove_public_async(&valid, &weights[..weights.len() - 1]).is_err());
    let mut extra = weights;
    extra.push(0);
    assert!(prove_public_async(&valid, &extra).is_err());
}

#[test]
fn both_reduction_stages_and_the_terminal_value_are_checked() {
    let (statement, weights) = fixture(2, 3, 3);
    let mut proof = prove_public_async(&statement, &weights).unwrap();
    for stage_start in [0, usize::from(statement.log_k)] {
        // Changing g(2) leaves the incoming Boolean sum intact.
        proof.rounds[stage_start][2] += F::ONE;
        assert_eq!(
            replay_public_async(&statement, &proof).unwrap_err().code(),
            ErrorCode::VRFY_001
        );
        proof.rounds[stage_start][2] -= F::ONE;
    }
    proof.weight_value += F::ONE;
    assert!(replay_public_async(&statement, &proof).is_err());
    proof.weight_value -= F::ONE;
    let last = proof.rounds.pop().unwrap();
    assert!(replay_public_async(&statement, &proof).is_err());
    proof.rounds.extend([last, last]);
    assert!(replay_public_async(&statement, &proof).is_err());
}

#[test]
fn replay_binds_public_root_and_ordered_request_data() {
    let (mut statement, weights) = fixture(2, 3, 3);
    let proof = prove_public_async(&statement, &weights).unwrap();
    statement.weight_root[0] ^= 1;
    assert!(replay_public_async(&statement, &proof).is_err());
    statement.weight_root[0] ^= 1;
    statement.requests.swap(0, 1);
    assert!(replay_public_async(&statement, &proof).is_err());
    statement.requests.swap(0, 1);
    let original = statement.requests[1].clone();
    statement.requests[1] = statement.requests[0].clone();
    assert!(replay_public_async(&statement, &proof).is_err());
    statement.requests[1] = original;
    statement.requests[1].output_point[0] += F::ONE;
    assert!(replay_public_async(&statement, &proof).is_err());
    statement.requests[1].output_point[0] -= F::ONE;
    statement.requests[1].activations[0] += F::ONE;
    assert!(replay_public_async(&statement, &proof).is_err());
    statement.requests[1].activations[0] -= F::ONE;
    statement.requests[1].claim += F::ONE;
    assert!(prove_public_async(&statement, &weights).is_err());
    assert!(replay_public_async(&statement, &proof).is_err());
}
