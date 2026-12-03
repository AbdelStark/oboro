use super::*;
use oboro_core::{ErrorCode, OboroErrorCode};
use oboro_ir::DigitGrouping;

const CQIS: ArithmeticProfile = ArithmeticProfile::ExactCqis12M31WorldB;

fn captured_request(
    request_id: u64,
    position: u32,
    inputs: &[i16],
    scores: &[i64],
    winner: u32,
) -> CapturedRequest {
    CapturedRequest {
        request_id,
        position,
        trace: ProfileStepTrace::ExactCqis(ExactRequestTrace::new(
            inputs.to_vec(),
            scores.to_vec(),
            winner,
        )),
    }
}

fn drift(result: Result<(), ProverError>) {
    let err = result.unwrap_err();
    assert_eq!(err.code(), ErrorCode::PRVR_004);
    assert!(matches!(err, ProverError::ServingDriftDetected));
}

#[test]
fn in_process_four_token_head_matches_all_grouped_projections_and_greedy_ties() {
    let weights: [i8; 12] = [0, 0, 0, 1, -1, 1, -1, 1, 1, 0, 0, -1];
    let inputs: [[i16; 3]; 4] = [[-300, -300, 0], [300, 300, 1], [-513, 257, -4], [0, 0, -1]];
    let expected_requests: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, a)| ExpectedRequest {
            request_id: i as u64 + 40,
            position: 100 + i as u32,
            input: ExpectedInput::ExactCqis(a),
        })
        .collect();
    for profile in [CQIS, ArithmeticProfile::ExactCqis16M31Td] {
        let expected = ExpectedProjection {
            profile,
            source: ProjectionSource::ExactCqis {
                rows: 4,
                cols: 3,
                weights: &weights,
            },
            requests: &expected_requests,
        };
        for grouping in [DigitGrouping::Grouped2, DigitGrouping::Grouped4] {
            // This in-process numerical serving model computes each logit using digit
            // decomposition and integer recombination, independently of the guard's dot.
            let engine = || {
                let mut requests = Vec::new();
                for (i, &a) in inputs.iter().enumerate() {
                    let digits = a.map(i32::from);
                    let logits: Vec<i64> = weights
                        .chunks_exact(3)
                        .map(|w| {
                            i64::try_from(
                                grouping
                                    .contract(&digits, w.iter().copied())
                                    .unwrap()
                                    .recombine(),
                            )
                            .unwrap()
                        })
                        .collect();
                    let max = logits.iter().max().unwrap();
                    let winner = logits.iter().position(|v| v == max).unwrap();
                    assert_eq!(winner, [0, 1, 2, 3][i]);
                    requests.push(captured_request(
                        i as u64 + 40,
                        100 + i as u32,
                        &a,
                        &logits,
                        winner as u32,
                    ));
                }
                Ok(CapturedStepBundle { profile, requests })
            };
            let capture = capture_projection_batch(&engine, &expected).unwrap();
            assert_eq!(capture.requests.len(), 4);
        }
    }
}

#[test]
fn input_source_all_logits_and_declared_winner_are_checked_independently() {
    let inputs = [3, -4];
    let requests = [ExpectedRequest {
        request_id: 7,
        position: 2,
        input: ExpectedInput::ExactCqis(&inputs),
    }];
    let source = [2, 0, 2, 0, 0, 1];
    let check = |weights: &[i8], captured_inputs: &[i16], scores: &[i64], winner| {
        let trusted = ExpectedProjection {
            profile: CQIS,
            source: ProjectionSource::ExactCqis {
                rows: 3,
                cols: 2,
                weights,
            },
            requests: &requests,
        };
        let observed = CapturedStepBundle {
            profile: CQIS,
            requests: vec![captured_request(7, 2, captured_inputs, scores, winner)],
        };
        validate_projection_batch(&trusted, &observed)
    };
    check(&source, &inputs, &[6, 6, -4], 0).unwrap();
    drift(check(&source, &inputs, &[6, 6, -4], 1)); // higher tied winner
    drift(check(&source, &inputs, &[6, 6, -5], 0)); // nonwinning score
    drift(check(&source, &inputs, &[6, 6], 0));
    drift(check(&source, &inputs, &[6, 6, -4, -4], 0));
    drift(check(&source, &[4, -4], &[8, 8, -4], 0)); // consistent with a different input
    drift(check(&[1, 0, 2, 0, 0, 1], &inputs, &[6, 6, -4], 0)); // independently changed source
    drift(check(&source[..5], &inputs, &[6, 6, -4], 0));
}

#[test]
fn batch_requires_the_complete_ordered_set_of_request_positions() {
    let expected_request = |id, position| ExpectedRequest {
        request_id: id,
        position,
        input: ExpectedInput::ExactCqis(&[1]),
    };
    let original = [expected_request(5, 1), expected_request(4, 2)];
    let check = |requests: &[ExpectedRequest<'_>], keys: &[(u64, u32)], profile| {
        let expected = ExpectedProjection {
            profile: CQIS,
            requests,
            source: ProjectionSource::ExactCqis {
                rows: 1,
                cols: 1,
                weights: &[1],
            },
        };
        let observed = CapturedStepBundle {
            profile,
            requests: keys
                .iter()
                .map(|&(id, pos)| captured_request(id, pos, &[1], &[1], 0))
                .collect(),
        };
        validate_projection_batch(&expected, &observed)
    };
    let correct = [(5, 1), (4, 2)];
    check(&original, &correct, CQIS).unwrap();
    drift(check(&[], &[], CQIS));
    drift(check(&original, &correct[..1], CQIS));
    drift(check(&original, &[(5, 1), (4, 2), (4, 2)], CQIS));
    drift(check(&original, &[(4, 2), (5, 1)], CQIS));
    drift(check(&original, &[(5, 1), (4, 3)], CQIS));
    drift(check(&original, &[(5, 1), (5, 1)], CQIS));
    drift(check(
        &[expected_request(5, 1), expected_request(5, 1)],
        &[(5, 1), (5, 1)],
        CQIS,
    ));
    drift(check(&original, &correct, ArithmeticProfile::NativeBf16Ziv));
    let max: Vec<_> = (0..64).map(|i| expected_request(i, 1)).collect();
    let mut keys: Vec<_> = (0..64).map(|i| (i, 1)).collect();
    check(&max, &keys, CQIS).unwrap();
    let mut over = max;
    over.push(expected_request(64, 1));
    keys.push((64, 1));
    drift(check(&over, &keys, CQIS));
}

#[test]
fn signed_dot_reaches_the_full_supported_width_without_narrowing() {
    let x = vec![i16::MIN; MAX_PROJECTION_COLS];
    let weights = vec![i8::MIN; MAX_PROJECTION_COLS];
    let score = 1i64 << 36;
    for grouping in [DigitGrouping::Grouped2, DigitGrouping::Grouped4] {
        assert_eq!(
            grouping
                .contract(&vec![i32::from(i16::MIN); x.len()], weights.iter().copied())
                .unwrap()
                .recombine(),
            i128::from(score)
        );
    }
    let requests = [ExpectedRequest {
        request_id: 0,
        position: 0,
        input: ExpectedInput::ExactCqis(&x),
    }];
    let observed = CapturedStepBundle {
        profile: CQIS,
        requests: vec![captured_request(0, 0, &x, &[score], 0)],
    };
    let check = |rows, cols| {
        validate_projection_batch(
            &ExpectedProjection {
                profile: CQIS,
                requests: &requests,
                source: ProjectionSource::ExactCqis {
                    rows,
                    cols,
                    weights: &weights,
                },
            },
            &observed,
        )
    };
    check(1, MAX_PROJECTION_COLS).unwrap();
    drift(check(1, MAX_PROJECTION_COLS + 1));
    drift(check(MAX_PROJECTION_ROWS + 1, 1));
    drift(check(usize::MAX, 2));
    drift(check(0, MAX_PROJECTION_COLS));
}

#[test]
fn capture_rejects_bad_provider_data_and_formatting_hides_the_raw_trace() {
    let requests = [ExpectedRequest {
        request_id: 723841,
        position: 928734,
        input: ExpectedInput::ExactCqis(&[12345]),
    }];
    let expected = ExpectedProjection {
        profile: CQIS,
        requests: &requests,
        source: ProjectionSource::ExactCqis {
            rows: 1,
            cols: 1,
            weights: &[0],
        },
    };
    let provider = || {
        Ok(CapturedStepBundle {
            profile: CQIS,
            requests: vec![captured_request(723841, 928734, &[12345], &[67891], 54321)],
        })
    };
    let capture = provider().unwrap();
    let ProfileStepTrace::ExactCqis(row) = &capture.requests[0].trace else {
        unreachable!()
    };
    for formatted in [
        format!("{capture:?} {capture:#?}"),
        format!("{:?} {:#?}", capture.requests[0], capture.requests[0]),
        format!(
            "{:?} {:#?}",
            capture.requests[0].trace, capture.requests[0].trace
        ),
        format!("{row:?} {row:#?}"),
    ] {
        assert!(formatted.contains("redacted"));
        for marker in ["12345", "67891", "54321", "723841", "928734"] {
            assert!(!formatted.contains(marker));
        }
    }
    assert_eq!(
        capture_projection_batch(&provider, &expected)
            .unwrap_err()
            .code(),
        ErrorCode::PRVR_004
    );
}

#[test]
fn native_batch_guard_selects_from_served_unary_and_checks_profile() {
    use oboro_ir::native_fp::Bf16Unary;

    let weights = NativeOperand::Bf16(vec![0xbb80, 0xbb80, 0, 0]);
    let inputs = NativeOperand::Bf16(vec![0x3f80, 0x3f00]);
    let requests = [ExpectedRequest {
        request_id: 3,
        position: 2,
        input: ExpectedInput::NativeFp(&inputs),
    }];
    let check = |profile, winner| {
        let expected = ExpectedProjection {
            profile,
            source: ProjectionSource::NativeFp(NativeProjection {
                rows: 2,
                cols: 2,
                weights: &weights,
                unary: Some(Bf16Unary::Sigmoid),
            }),
            requests: &requests,
        };
        // The authorized sigmoid admits 1/2 for both rows; the raw projection
        // instead favors token 1 (0 > -3/512).
        let served = NativeRequestTrace::new(
            NativeOperand::Bf16(vec![0x3f80, 0x3f00]),
            vec![0xbbc0, 0],
            vec![0x3f00, 0x3f00],
            winner,
        );
        let captured = CapturedStepBundle {
            profile,
            requests: vec![CapturedRequest {
                request_id: 3,
                position: 2,
                trace: ProfileStepTrace::NativeFp(served),
            }],
        };
        validate_projection_batch(&expected, &captured)
    };
    check(ArithmeticProfile::NativeBf16Ziv, 0).unwrap();
    drift(check(ArithmeticProfile::NativeBf16Ziv, 1));
    drift(check(ArithmeticProfile::NativeFp8Ziv, 0));
    drift(check(CQIS, 0));
}
