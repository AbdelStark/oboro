//! Public slice frame tests, exercising the library rather than the
//! independent typed implementation in the parent module.
use super::*;
use oboro::public_bf16_projection::{
    slices::{Cohort, CohortInputs, PositionClaims, RegisteredTile},
    PublicProjectionContext,
};

fn catalog(f: &Fixture) -> Vec<u8> {
    let limits = WireLimits::default();
    let a = &f.registry.anchor;
    let registry = sha512(&a.encode(&limits).unwrap());
    let mut cat = b"OBNX\x01\0\0\0".to_vec();
    cat.extend(((64 + 9 * f.registry.norms.len()) as u64).to_le_bytes());
    cat.extend(registry);
    for n in &f.registry.norms {
        cat.push(n.max);
        cat.extend(n.one.to_le_bytes());
        cat.extend(n.squared.to_le_bytes());
    }
    cat
}

fn tile(f: &Fixture) -> RegisteredTile<'_> {
    let cat = catalog(f);
    RegisteredTile::single(
        &f.registry.anchor,
        &sha512(&cat),
        &cat,
        &WireLimits::default(),
    )
    .unwrap()
}

fn inputs(f: &Fixture) -> Vec<Vec<Vec<u16>>> {
    f.statements
        .iter()
        .map(|s| vec![s.input.to_vec()])
        .collect()
}
fn frames(tile: &RegisteredTile<'_>, inputs: &[Vec<Vec<u16>>], reports: &[Report]) -> Vec<Vec<u8>> {
    inputs
        .iter()
        .zip(reports)
        .map(|(input, r)| {
            tile.encode_claims(
                input,
                &[PositionClaims {
                    cut: r.cut,
                    widths: &r.widths,
                    sums: &r.claims,
                }],
                &WireLimits::default(),
            )
            .unwrap()
        })
        .collect()
}
fn cohorts<'a>(
    f: &Fixture,
    tile: &RegisteredTile<'_>,
    inputs: &'a [Vec<Vec<u16>>],
    frames: &'a [Vec<u8>],
) -> Vec<Cohort<'a>> {
    let (registry_sha512, source_slot, output_row_offset) = tile.location();
    inputs
        .iter()
        .zip(frames)
        .zip(&f.statements)
        .map(|((activations, frame), st)| Cohort {
            context: PublicProjectionContext {
                registry_sha512,
                source_slot,
                output_row_offset,
                request_sha512: st.context,
            },
            activations,
            frame,
        })
        .collect()
}
fn salts() -> Vec<Vec<[u8; 64]>> {
    // Fixed only for these independent deterministic test vectors.
    vec![(0..8u8).map(|i| sha512(&[44, i])).collect()]
}

#[test]
fn round_trip_public_frames_with_mixed_schedules() {
    for d in [1, 3, 7, 8] {
        let f = fixture(d);
        let tile = tile(&f);
        let inputs = inputs(&f);
        let frames = frames(&tile, &inputs, &f.reports);
        let c = cohorts(&f, &tile, &inputs, &frames);
        let limits = WireLimits::default();
        for replies in [vec![&c[..]], vec![&c[..COHORTS], &c[COHORTS..]]] {
            let proof = tile
                .prove_opening(
                    &replies,
                    &CpuReferenceGpuBackend,
                    &f.source,
                    salts(),
                    &limits,
                )
                .unwrap();
            assert_eq!(&proof[..8], b"OBXO\x01\0\0\0");
            let outputs = tile.verify_opening(&replies, &proof, &limits).unwrap();
            assert_eq!(outputs.len(), replies.len());
            assert_eq!(
                outputs.into_iter().flatten().flatten().collect::<Vec<_>>(),
                f.expected
            );
        }
    }
}

#[test]
fn nc30_8_pinned_opening_rejects_bad_envelopes_polynomials_and_budgets() {
    let f = fixture(3);
    let tile = tile(&f);
    let inputs = inputs(&f);
    let frames = frames(&tile, &inputs, &f.reports);
    let c = cohorts(&f, &tile, &inputs, &frames);
    let statements = [&c[..COHORTS], &c[COHORTS..]];
    let limits = WireLimits {
        max_sumcheck_blocks: 2,
        ..WireLimits::default()
    };
    let proof = tile
        .prove_opening(
            &statements,
            &CpuReferenceGpuBackend,
            &f.source,
            salts(),
            &limits,
        )
        .unwrap();
    tile.verify_opening(&statements, &proof, &limits).unwrap();
    let reject = |p: &[u8]| assert!(tile.verify_opening(&statements, p, &limits).is_err());
    for at in [0, 3, 4, 5, 6, 7, 8, 15, 16, 16 + 64 * 5, proof.len() - 1] {
        let mut bad = proof.clone();
        bad[at] ^= 1;
        reject(&bad);
    }
    for at in [16, 16 + 4 * 64 + 60] {
        let mut bad = proof.clone();
        bad[at..at + 4].copy_from_slice(&0x7fffffffu32.to_le_bytes());
        reject(&bad);
    }
    // Preserve all three summed evaluations. The last two nodes
    // determine the interpolation polynomial just as much as the first.
    let mut bad = proof.clone();
    let at = 16 + 4 * 64;
    let v = F::from_le_bytes(bad[at..at + 64].try_into().unwrap()).unwrap();
    for delta in [F::ONE, F::Z] {
        bad[at..at + 64].copy_from_slice(&(v + delta).to_le_bytes());
        reject(&bad);
    }
    // Keep a valid outer header on trailing or truncated proof bytes.
    for n in [
        16,
        16 + 64 * 5 - 1,
        16 + 64 * 5,
        proof.len() - 1,
        proof.len() + 1,
    ] {
        let mut changed = proof.clone();
        changed.resize(n, 0);
        changed[8..16].copy_from_slice(&((n - 16) as u64).to_le_bytes());
        reject(&changed);
    }
    for low in [
        WireLimits {
            max_obp_bytes: proof.len() - 1,
            ..limits
        },
        WireLimits {
            max_batch_size: 1,
            ..limits
        },
        WireLimits {
            max_sumcheck_blocks: 1,
            ..limits
        },
        WireLimits {
            max_sumcheck_rounds: 0,
            ..limits
        },
        WireLimits {
            max_q44_unique_leaves: 1,
            ..limits
        },
    ] {
        assert!(tile.verify_opening(&statements, &proof, &low).is_err());
        assert!(tile
            .prove_opening(
                &statements,
                &CpuReferenceGpuBackend,
                &f.source,
                salts(),
                &low
            )
            .is_err());
    }
}

#[test]
fn nc30_9_opening_binds_reply_boundaries_groups_and_rerounded_claims() {
    let f = fixture(5);
    let tile = tile(&f);
    let inputs = inputs(&f);
    let good = frames(&tile, &inputs, &f.reports);
    let mut c = cohorts(&f, &tile, &inputs, &good);
    let limits = WireLimits::default();
    let proof = tile
        .prove_opening(
            &[&c[..2], &c[2..]],
            &CpuReferenceGpuBackend,
            &f.source,
            salts(),
            &limits,
        )
        .unwrap();
    for replies in [
        vec![&c[..]],
        vec![&c[..1], &c[1..]],
        vec![&c[2..], &c[..2]],
        vec![&c[0..0], &c[..]],
    ] {
        assert!(tile.verify_opening(&replies, &proof, &limits).is_err());
    }
    let reject = |changed: &[Cohort<'_>]| {
        assert!(tile
            .verify_opening(&[&changed[..2], &changed[2..]], &proof, &limits)
            .is_err());
    };
    c.swap(0, 1);
    reject(&c);
    c.swap(0, 1);
    let ctx = c[1].context;
    c[1].context.request_sha512[0] ^= 1;
    reject(&c);
    c[1].context = ctx;
    for field in 0..3 {
        match field {
            0 => c[1].context.registry_sha512[0] ^= 1,
            1 => c[1].context.output_row_offset += 1,
            _ => c[1].context.source_slot += 1,
        }
        reject(&c);
        c[1].context = ctx;
    }
    let mut shifted = f.reports.clone();
    shifted[0].claims[0] += 1;
    shifted[2].claims[0] -= 1;
    let forged = frames(&tile, &inputs, &shifted);
    let changed = cohorts(&f, &tile, &inputs, &forged);
    for (x, y) in changed.iter().zip(&f.expected) {
        assert_eq!(
            &tile
                .unverified_outputs(x.activations, x.frame, &limits)
                .unwrap()[0],
            y
        );
    }
    reject(&changed);
    // A prover which tries to reseal these reports after the shifts
    // must also fail the polynomial sum, even with freshly derived challenges.
    assert!(tile
        .prove_opening(
            &[&changed[..2], &changed[2..]],
            &CpuReferenceGpuBackend,
            &f.source,
            salts(),
            &limits
        )
        .is_err());
    let mut alternative = f.reports.clone();
    alternative[0].widths.clear();
    let other = frames(&tile, &inputs, &alternative);
    reject(&cohorts(&f, &tile, &inputs, &other));
}

pub(crate) fn reset_worker_coefficient() {
    let f = fixture(3);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = inputs(&f);
    let good = frames(&tile, &x, &f.reports);
    let make = || {
        let mut c = cohorts(&f, &tile, &x, &good);
        c.extend(cohorts(&f, &tile, &x, &good));
        for (i, item) in c.iter_mut().enumerate() {
            item.context.request_sha512 = sha512(&[i as u8]);
        }
        c
    };
    let mut c = make();
    let proof = tile
        .prove_opening(&[&c], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .unwrap();
    let outputs = tile.verify_opening(&[&c], &proof, &limits).unwrap();
    assert_eq!(outputs[0].len(), 8);
    for (i, words) in outputs[0].iter().enumerate() {
        assert_eq!(words, std::slice::from_ref(&f.expected[i % POSITIONS]));
    }
    // Golden OBXO from the serial implementation at b034943.
    assert_eq!(
        sha512(&proof),
        [
            0x4f, 0x4a, 0x37, 0x31, 0x9f, 0xeb, 0x2a, 0xd3, 0xc5, 0x9f, 0x85, 0x55, 0x71, 0xee,
            0x1f, 0xaf, 0xff, 0x2c, 0x00, 0xab, 0x70, 0x13, 0x2e, 0xb2, 0x76, 0x22, 0x9e, 0x3d,
            0xff, 0xb5, 0x33, 0x92, 0x11, 0x31, 0x8b, 0xb2, 0x84, 0xae, 0x5e, 0xf5, 0xd3, 0x25,
            0x80, 0x11, 0x15, 0x1a, 0x6c, 0xb4, 0xe1, 0x8c, 0x37, 0x5d, 0x27, 0x21, 0x11, 0x93,
            0xe9, 0x5d, 0xde, 0x6f, 0xfe, 0xbc, 0xa6, 0x88
        ]
    );

    let reject = |items: &[Cohort<'_>]| {
        assert!(tile.verify_opening(&[items], &proof, &limits).is_err());
        assert!(tile
            .prove_opening(
                &[items],
                &CpuReferenceGpuBackend,
                &f.source,
                salts(),
                &limits
            )
            .is_err());
    };

    // The header passes absorption. Decoding the last cut must still fail.
    let mut bad = good[3].clone();
    bad[16] = u8::MAX;
    let mut late = make();
    late[7].frame = &bad;
    reject(&late);

    // Resetting both chunk starts to one cancels these errors.
    let mut plus = f.reports.clone();
    let mut minus = f.reports.clone();
    plus[0].claims[0] += 1;
    minus[0].claims[0] -= 1;
    let a = frames(&tile, &x, &plus);
    let b = frames(&tile, &x, &minus);
    c[0].frame = &a[0];
    c[4].frame = &b[0];
    for i in [0, 4] {
        assert_eq!(
            tile.unverified_outputs(c[i].activations, c[i].frame, &limits)
                .unwrap(),
            outputs[0][i]
        );
    }
    reject(&c); // Two or four workers start chunks at 0 and 4.
    c.remove(3);
    reject(&c); // Three workers start chunks at 0 and 3.
}

fn position_claims(f: &Fixture) -> (Vec<Vec<u16>>, Vec<PositionClaims<'_>>) {
    let inputs: Vec<_> = f.statements.iter().map(|s| s.input.to_vec()).collect();
    let reports: Vec<_> = f
        .reports
        .iter()
        .map(|r| PositionClaims {
            cut: r.cut,
            widths: &r.widths,
            sums: &r.claims,
        })
        .collect();
    (inputs, reports)
}

#[test]
fn one_cohort_can_mix_balanced_and_complete_positions() {
    let f = fixture(3);
    let tile = tile(&f);
    let (inputs, reports) = position_claims(&f);
    let limits = WireLimits::default();
    let frame = tile.encode_claims(&inputs, &reports, &limits).unwrap();
    let (registry_sha512, source_slot, output_row_offset) = tile.location();
    let context = PublicProjectionContext {
        registry_sha512,
        source_slot,
        output_row_offset,
        request_sha512: sha512(b"one ordered cohort"),
    };
    let c = [Cohort {
        context,
        activations: &inputs,
        frame: &frame,
    }];
    let proof = tile
        .prove_opening(&[&c], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .unwrap();
    assert_eq!(
        tile.verify_opening(&[&c], &proof, &limits).unwrap()[0][0],
        f.expected
    );
    let mut altered = inputs.clone();
    // Different signs at the same grid width. Keep claims and context unchanged.
    altered[0][0] ^= 0x8000;
    tile.unverified_outputs(&altered, &frame, &limits).unwrap();
    let c = [Cohort {
        context,
        activations: &altered,
        frame: &frame,
    }];
    assert!(tile.verify_opening(&[&c], &proof, &limits).is_err());
}

#[test]
fn nc30_10_one_raw_block_fits_the_exact_restored_and_transmitted_caps() {
    // Two honest coefficients need Raw26 (one tag and seven data
    // bytes). Their packed length equals their two-i32 restored size.
    let mut f = fixture(1);
    let weights = [0x42feu16; 16];
    let a = &mut f.registry.anchor;
    a.weight_grid = Bf16DigitGrid::from_words(&weights).unwrap();
    a.rows = 2;
    a.k = 8;
    a.low_output_bits = 0;
    a.levels[0].log_rows = 1;
    a.levels[0].log_cols = 3;
    a.levels[1].log_rows = 1;
    a.raw_sha512 = sha512(
        &weights
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    // This standalone descriptor is used only for the codec boundary.
    // No claim about its root is made and no opening is supplied.
    f.registry.norms = PlaneNorm::from_tile(a.weight_grid, &weights, 8).unwrap();
    let tile = tile(&f);
    let mut input = vec![0xc700; 8];
    input[7] = 0x3f80;
    let inputs = [input];
    let sums = [127 * (-32768 * 7 + 1); 2];
    let report = [PositionClaims {
        cut: 0,
        widths: &[16],
        sums: &sums,
    }];
    let exact = WireLimits {
        max_obp_bytes: 27,
        ..WireLimits::default()
    };
    let small = WireLimits {
        max_obp_bytes: 26,
        ..exact
    };
    let frame = tile
        .encode_claims(&inputs, &report, &WireLimits::default())
        .unwrap();
    assert_eq!(frame.len(), 27);
    assert_eq!(frame[19], 26);
    assert_eq!(
        tile.unverified_outputs(&inputs, &frame, &exact).unwrap(),
        [vec![bf16_dot(&weights[..8], &inputs[0]).unwrap().bits; 2]]
    );
    assert!(tile.unverified_outputs(&inputs, &frame, &small).is_err());
    assert!(tile.encode_claims(&inputs, &report, &small).is_err());
    assert_eq!(tile.encode_claims(&inputs, &report, &exact).unwrap(), frame);
}

#[test]
fn nc30_12_swapped_low_and_high_row_bits_cannot_change_a_registered_tile() {
    // At low_output_bits = 1, row 1 is (high 0, low 1) and row 2
    // is (high 1, low 0). Exchange them in every plane and every
    // public claim. The row-wise norms and all valid bounds survive.
    let f = fixture(3);
    let g = fixture_with_negative_row(3, 2);
    assert_eq!(f.registry.anchor.low_output_bits, 1);
    assert_eq!(f.registry.norms, g.registry.norms);
    assert_ne!(f.source.tree.root(), g.source.tree.root());
    let stride = K.next_power_of_two();
    let mut permuted = f.source.packed.clone();
    for plane in permuted.chunks_exact_mut(ROWS.next_power_of_two() * stride) {
        for j in 0..stride {
            plane.swap(stride + j, 2 * stride + j);
        }
    }
    assert_eq!(permuted, g.source.packed);
    let (a, b) = (tile(&f), tile(&g));
    let input = inputs(&f);
    let changed = frames(&b, &input, &g.reports);
    let limits = WireLimits::default();
    let new = cohorts(&g, &b, &input, &changed);
    let replies = [&new[..2], &new[2..]];
    let proof = b
        .prove_opening(
            &replies,
            &CpuReferenceGpuBackend,
            &g.source,
            salts(),
            &limits,
        )
        .unwrap();
    b.verify_opening(&replies, &proof, &limits).unwrap();

    // Relabel the well-formed reports with the original context.
    // Every local bound still passes. Only the authenticated opening
    // distinguishes this permutation from the intended weights.
    let old = cohorts(&f, &a, &input, &changed);
    for (c, y) in old.iter().zip(&f.expected) {
        let words = a
            .unverified_outputs(c.activations, c.frame, &limits)
            .unwrap();
        let mut expected = y.clone();
        expected.swap(1, 2);
        assert_ne!(&expected, y);
        assert_eq!(words, [expected]);
    }
    let forged = [&old[..2], &old[2..]];
    assert!(a.verify_opening(&forged, &proof, &limits).is_err());
    assert!(a
        .prove_opening(
            &forged,
            &CpuReferenceGpuBackend,
            &f.source,
            salts(),
            &limits
        )
        .is_err());
}

#[test]
fn nc30_14_moving_a_position_between_valid_cohorts_invalidates_the_opening() {
    let f = fixture(3);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let (inputs, reports) = position_claims(&f);
    let (registry_sha512, source_slot, output_row_offset) = tile.location();
    let mut previous: Option<Vec<u8>> = None;
    for split in [2, 1] {
        let spans = [0..split, split..POSITIONS];
        let frames: Vec<_> = spans
            .iter()
            .map(|s| {
                tile.encode_claims(&inputs[s.clone()], &reports[s.clone()], &limits)
                    .unwrap()
            })
            .collect();
        // Keep both contexts and every ordered input and claim unchanged.
        // The second grouping moves one genuine position into the next frame.
        let groups: Vec<_> = spans
            .iter()
            .enumerate()
            .map(|(i, s)| Cohort {
                context: PublicProjectionContext {
                    registry_sha512,
                    source_slot,
                    output_row_offset,
                    request_sha512: f.statements[i].context,
                },
                activations: &inputs[s.clone()],
                frame: &frames[i],
            })
            .collect();
        if let Some(ref proof) = previous {
            assert!(tile.verify_opening(&[&groups], proof, &limits).is_err());
        }
        let proof = tile
            .prove_opening(
                &[&groups],
                &CpuReferenceGpuBackend,
                &f.source,
                salts(),
                &limits,
            )
            .unwrap();
        let words = tile.verify_opening(&[&groups], &proof, &limits).unwrap();
        assert_eq!(
            words.into_iter().flatten().flatten().collect::<Vec<_>>(),
            f.expected
        );
        previous = Some(proof);
    }
}

/// Removing the unit correction adds 128 * sum(w) to the low digit.
/// At this scale both the honest and shifted products round to 16.
/// The registered opening must distinguish the two frames.
pub(crate) fn omitted_signed_correction() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let issuer = tile.issuer(&f.source).unwrap();
    // In units of 2^-16 this input is [2^20, -127, ..., -127].
    let mut x = vec![0xbafe; K];
    x[0] = 0x4180;
    let input = vec![x];
    let expected = vec![vec![0x4180; ROWS]];
    let issued = issuer
        .issue(&CpuReferenceGpuBackend, &input, &expected, &limits)
        .unwrap();
    assert_eq!(
        (issued.byte_lanes, issued.correction_lanes, issued.retries),
        (3, 1, 0)
    );
    let frame = |unbiased: bool| {
        let mut sums = vec![];
        for r in 0..ROWS {
            let w = if r == 1 { 5 } else { 7 };
            let bias = if unbiased { 0 } else { 128 * w };
            sums.extend([-127 * (w - 1) + bias, 16]);
        }
        tile.encode_claims(
            &input,
            &[PositionClaims {
                cut: 0,
                widths: &[16, 16],
                sums: &sums,
            }],
            &limits,
        )
        .unwrap()
    };
    assert_eq!(frame(true), issued.frames[0]);
    let forged = frame(false);
    reject_rounded_forgery(&f, input, expected, issued.frames, forged);
}

// The first activation is 32768 in grid units. Interpreting its low
// half as unsigned and suppressing the carry preserves the exact dot.
pub(crate) fn unsigned_midpoint() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let input = vec![vec![0x3f80, 0x3800, 0, 0, 0, 0, 0]];
    let expected = vec![vec![0x3f80; ROWS]];
    let issued = tile
        .issuer(&f.source)
        .unwrap()
        .issue(&CpuReferenceGpuBackend, &input, &expected, &limits)
        .unwrap();
    let frame = |pair: [i32; 2]| {
        tile.encode_claims(
            &input,
            &[PositionClaims {
                cut: 0,
                widths: &[16, 16],
                sums: &pair.repeat(ROWS),
            }],
            &limits,
        )
        .unwrap()
    };
    assert_eq!(frame([-32767, 1]), issued.frames[0]);
    let forged = frame([32769, 0]);
    reject_rounded_forgery(&f, input, expected, issued.frames, forged);
}

fn reject_rounded_forgery(
    f: &Fixture,
    input: Vec<Vec<u16>>,
    expected: Vec<Vec<u16>>,
    honest: Vec<Vec<u8>>,
    forged: Vec<u8>,
) {
    let limits = WireLimits::default();
    let tile = tile(f);
    assert_ne!(honest[0], forged);
    assert_eq!(
        tile.unverified_outputs(&input, &forged, &limits).unwrap(),
        expected
    );
    let inputs = [input];
    let bad = [forged];
    let a = cohorts(f, &tile, &inputs, &honest);
    let b = cohorts(f, &tile, &inputs, &bad);
    let proof = tile
        .prove_opening(&[&a], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .unwrap();
    assert_eq!(
        tile.verify_opening(&[&a], &proof, &limits).unwrap(),
        [vec![expected]]
    );
    assert!(tile.verify_opening(&[&b], &proof, &limits).is_err());
    assert!(tile
        .prove_opening(&[&b], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .is_err());
}

#[test]
fn retry_one_ambiguous_position_without_reordering_the_cohort() {
    let f = fixture(1);
    let t = tile(&f);
    let limits = WireLimits::default();
    let issuer = t.issuer(&f.source).unwrap();
    let tiny = (127 - 30) << 7;
    // The negative row cancels exactly except for a discarded word.
    let x = vec![
        f.statements[0].input.to_vec(),
        vec![0x3f80, 0, 0x3f80, tiny, 0, 0, 0],
        f.statements[1].input.to_vec(),
    ];
    let mut output = vec![
        f.expected[0].clone(),
        vec![0x4000; ROWS],
        f.expected[1].clone(),
    ];
    output[1][1] = tiny;
    let issued = issuer
        .issue(&CpuReferenceGpuBackend, &x, &output, &limits)
        .unwrap();
    assert_eq!(issued.retries, 1);
    assert_eq!(
        t.unverified_outputs(&x, &issued.frames[0], &limits)
            .unwrap(),
        output
    );
    let individual = x
        .iter()
        .zip(&output)
        .flat_map(|(a, e)| {
            issuer
                .issue(
                    &CpuReferenceGpuBackend,
                    std::slice::from_ref(a),
                    std::slice::from_ref(e),
                    &limits,
                )
                .unwrap()
                .frames
                .pop()
                .unwrap()
                .into_iter()
                .skip(16)
        })
        .collect::<Vec<_>>();
    assert_eq!(&issued.frames[0][16..], individual);
    output[2][ROWS - 1] ^= 1;
    assert!(issuer
        .issue(&CpuReferenceGpuBackend, &x, &output, &limits)
        .is_err());
    assert!(issuer
        .issue(&CpuReferenceGpuBackend, &x, &output[..2], &limits)
        .is_err());
    assert!(issuer
        .issue(&CpuReferenceGpuBackend, &[], &[], &limits)
        .is_err());
}

#[test]
fn provisional_products_match_all_rows_and_open_the_actual_source() {
    for d in [1, 3, 7, 8] {
        let mut f = fixture(d);
        let t = tile(&f);
        let limits = WireLimits::default();
        let x = f
            .statements
            .iter()
            .map(|s| s.input.to_vec())
            .collect::<Vec<_>>();
        let issued = t
            .issuer(&f.source)
            .unwrap()
            .issue(&CpuReferenceGpuBackend, &x, &f.expected, &limits)
            .unwrap();
        let input = [x];
        let raw = issued.frames;
        let c = cohorts(&f, &t, &input, &raw);
        let proof = t
            .prove_opening(&[&c], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
            .unwrap();
        assert_eq!(
            t.verify_opening(&[&c], &proof, &limits).unwrap(),
            [vec![f.expected.clone()]]
        );
        let other = fixture(if d == 1 { 3 } else { 1 });
        assert!(t.issuer(&other.source).is_err());
        f.source.packed[0] = i8::MIN;
        assert!(tile(&f).issuer(&f.source).is_err());
        f.source.packed[0] = 0;
        f.source.packed.pop();
        assert!(tile(&f).issuer(&f.source).is_err());
    }
}

pub(crate) fn swapped_batched_frames() {
    let f = fixture(1);
    let tile = tile(&f);
    let issuer = tile.issuer(&f.source).unwrap();
    let limits = WireLimits::default();
    let mut a = vec![0xbafe; K];
    a[0] = 0x4180;
    let mut b = a.clone();
    b[1] = 0x3afe;
    // The low dot changes by 254 and its norm bound stays fixed. Both results round to 16.
    let x = vec![vec![a; 32], vec![b; 32]];
    let expected = vec![vec![0x4180; ROWS]; 32];
    let groups = x
        .iter()
        .map(|activations| CohortInputs {
            activations,
            expected: &expected,
        })
        .collect::<Vec<_>>();
    let issued = issuer
        .issue_cohorts(&CpuReferenceGpuBackend, &groups, &limits)
        .unwrap();
    assert_eq!(
        (issued.frames.len(), issued.correction_lanes, issued.retries),
        (2, 1, 0)
    );
    assert_ne!(issued.frames[0], issued.frames[1]);
    let c = cohorts(&f, &tile, &x, &issued.frames);
    let proof = tile
        .prove_opening(&[&c], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .unwrap();
    let actual = tile.verify_opening(&[&c], &proof, &limits).unwrap();
    assert_eq!(actual[0], vec![expected.clone(); 2]);
    let mut swapped = c;
    let (left, right) = swapped.split_at_mut(1);
    std::mem::swap(&mut left[0].frame, &mut right[0].frame);
    for claim in &swapped {
        assert_eq!(
            tile.unverified_outputs(claim.activations, claim.frame, &limits)
                .unwrap(),
            expected
        );
    }
    assert!(tile.verify_opening(&[&swapped], &proof, &limits).is_err());
    assert!(tile
        .prove_opening(
            &[&swapped],
            &CpuReferenceGpuBackend,
            &f.source,
            salts(),
            &limits
        )
        .is_err());
}

#[test]
fn eight_cohorts_retry_across_boundaries_and_validate_every_frame() {
    let f = fixture(1);
    let tile = tile(&f);
    let issuer = tile.issuer(&f.source).unwrap();
    let limits = WireLimits::default();
    let tiny = (127 - 30) << 7;
    let mut x = Vec::new();
    let mut expected = Vec::new();
    for i in 0..256 {
        if [31, 32, 63, 176, 255].contains(&i) {
            x.push(vec![0x3f80, 0, 0x3f80, tiny, 0, 0, 0]);
            let mut out = vec![0x4000; ROWS];
            out[1] = tiny;
            expected.push(out);
        } else {
            x.push(f.statements[i % POSITIONS].input.to_vec());
            expected.push(f.expected[i % POSITIONS].clone());
        }
    }
    let mut groups = x
        .chunks_exact(32)
        .zip(expected.chunks_exact(32))
        .map(|(activations, expected)| CohortInputs {
            activations,
            expected,
        })
        .collect::<Vec<_>>();
    let joined = |cohorts: &[CohortInputs<'_>], limits: &WireLimits| {
        issuer
            .issue_cohorts(&CpuReferenceGpuBackend, cohorts, limits)
            .map_err(Box::new)
    };
    for len in [32, 31] {
        groups[7] = CohortInputs {
            activations: &x[224..224 + len],
            expected: &expected[224..224 + len],
        };
        let result = joined(&groups, &limits).unwrap();
        assert_eq!(result.frames.len(), 8);
        assert_eq!(result.correction_lanes, 2);
        assert_eq!(result.retries, if len == 32 { 5 } else { 4 });
        let mut lanes = 0;
        for (frame, group) in result.frames.iter().zip(&groups) {
            let one = issuer
                .issue(
                    &CpuReferenceGpuBackend,
                    group.activations,
                    group.expected,
                    &limits,
                )
                .unwrap();
            assert_eq!(one.frames[0], *frame);
            lanes += one.byte_lanes - one.correction_lanes;
        }
        assert_eq!(lanes, result.byte_lanes - result.correction_lanes);
    }
    let small = CohortInputs {
        activations: &x[..1],
        expected: &expected[..1],
    };
    // The smaller cap fails at preflight. The 720-byte cap admits
    // both lower bounds, then the actual second schedule is too large.
    for max_obp_bytes in [256, 16 + 32 * (2 + 4 * ROWS)] {
        let cap = WireLimits {
            max_obp_bytes,
            ..limits
        };
        assert!(joined(&[small], &cap).is_ok());
        assert!(joined(&[small, groups[0]], &cap).is_err());
        assert!(joined(&[groups[0], small], &cap).is_err());
    }
    let mut wrong = groups[4].expected.to_vec();
    wrong[31][ROWS - 1] ^= 1;
    groups[4].expected = &wrong;
    assert!(joined(&groups, &limits).is_err());
    assert!(joined(&[], &limits).is_err());
    assert!(joined(&[small; 9], &limits).is_err());
    assert!(joined(
        &[
            small,
            CohortInputs {
                activations: &x[..33],
                expected: &expected[..33]
            }
        ],
        &limits
    )
    .is_err());
}

pub(crate) fn forged_final_retry() {
    let f = fixture(1);
    let tile = tile(&f);
    let issuer = tile.issuer(&f.source).unwrap();
    let limits = WireLimits::default();
    let tiny = (127 - 30) << 7;
    let x = vec![vec![
        vec![0x3f80; K],
        vec![0x3f80, 0, 0x3f80, tiny, 0, 0, 0],
    ]];
    let mut expected = vec![vec![0x40e0; ROWS], vec![0x4000; ROWS]];
    expected[0][1] = 0x40a0;
    expected[1][1] = tiny;
    let issue = |l: &WireLimits| {
        issuer
            .issue(&CpuReferenceGpuBackend, &x[0], &expected, l)
            .map_err(Box::new)
    };
    let honest = issue(&limits).unwrap();
    assert_eq!(honest.retries, 1);
    // The last output uses five full diagonals in units of 2^-30.
    // The negative weight cancels the top digit only in row one.
    let mut dots = [1, 0, 0, 0, 8].repeat(ROWS);
    dots[9] = 0;
    let encode = |values: &[i32], l: &WireLimits| {
        tile.encode_claims(
            &x[0],
            &[
                PositionClaims {
                    cut: 0,
                    widths: &[16],
                    sums: &[7, 5, 7, 7, 7],
                },
                PositionClaims {
                    cut: 0,
                    widths: &[],
                    sums: values,
                },
            ],
            l,
        )
        .map_err(Box::new)
    };
    let exact = WireLimits {
        max_obp_bytes: 16 + 3 + 4 * ROWS + 2 + 4 * 5 * ROWS,
        ..limits
    };
    let short = WireLimits {
        max_obp_bytes: exact.max_obp_bytes - 1,
        ..exact
    };
    let frame = &honest.frames[0];
    assert!(frame.len() < short.max_obp_bytes);
    assert_eq!(encode(&dots, &exact).unwrap(), *frame);
    assert_eq!(issue(&exact).unwrap().frames, honest.frames);
    assert_eq!(
        tile.unverified_outputs(&x[0], frame, &exact).unwrap(),
        expected
    );
    assert!(encode(&dots, &short).is_err());
    assert!(issue(&short).is_err());
    assert!(tile.unverified_outputs(&x[0], frame, &short).is_err());
    let c = cohorts(&f, &tile, &x, &honest.frames);
    let proof = tile
        .prove_opening(&[&c], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .unwrap();
    tile.verify_opening(&[&c], &proof, &limits).unwrap();
    // Alter the least significant digit of the final row. The rounded
    // activation still agrees, so the opening must catch the change.
    dots[(ROWS - 1) * 5] += 1;
    let forged = vec![encode(&dots, &exact).unwrap()];
    assert_ne!(forged, honest.frames);
    assert_eq!(
        tile.unverified_outputs(&x[0], &forged[0], &limits).unwrap(),
        expected
    );
    let bad = cohorts(&f, &tile, &x, &forged);
    assert!(tile.verify_opening(&[&bad], &proof, &limits).is_err());
}

pub(crate) fn forged_norm_pin() {
    let f = fixture(2);
    let genuine = tile(&f);
    let limits = WireLimits::default();
    let mut fake = catalog(&f);
    // Plane zero has one unit. With cut 1 the two active inputs round
    // to zero on that plane, so all retained products are genuine.
    assert_eq!(&fake[80..89], &[1, 1, 0, 0, 0, 1, 0, 0, 0]);
    fake[80..89].fill(0);
    let a = &f.registry.anchor;
    assert!(RegisteredTile::single(a, &genuine.catalog_pin(), &fake, &limits).is_err());

    // Accepting an issuer's own pin would make an authentic opening
    // certify 1 instead of the exact 1 + 1/128 on the first row.
    let untrusted = RegisteredTile::single(a, &sha512(&fake), &fake, &limits).unwrap();
    let x = vec![vec![vec![0x3f80, 0x3f80, 0, 0, 0, 0, 0]]];
    let row = [0x3c00, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80];
    assert_eq!(bf16_dot(&row, &x[0][0]).unwrap().bits, 0x3f81);
    let frames = frames(
        &untrusted,
        &x,
        &[Report {
            cut: 1,
            widths: vec![8],
            claims: vec![64, 128, 128, 128, 128],
        }],
    );
    let c = cohorts(&f, &untrusted, &x, &frames);
    let proof = untrusted
        .prove_opening(&[&c], &CpuReferenceGpuBackend, &f.source, salts(), &limits)
        .unwrap();
    let forged = untrusted.verify_opening(&[&c], &proof, &limits).unwrap();
    assert_eq!(forged[0][0][0][0], 0x3f80);
    assert!(genuine
        .unverified_outputs(&x[0], &frames[0], &limits)
        .is_err());
    assert!(genuine.verify_opening(&[&c], &proof, &limits).is_err());
}

pub(crate) fn stale_streamed_source() {
    use oboro::core::{ErrorCode, OboroErrorCode};
    use oboro::prover::native_projection::Bf16ResidentSource;

    let f = fixture(3);
    let tile = tile(&f);
    let a = &f.registry.anchor;
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();
    let mut registration: Vec<_> = (0..32u8).map(|i| sha512(&[16, i])).collect();
    let build = |salts| {
        Bf16ResidentSource::from_planes(
            &backend,
            f.source.packed.clone(),
            &a.levels[0],
            a.source_ids[0],
            salts,
        )
        .unwrap()
    };
    let mut streamed = build(registration.clone());
    assert_eq!(streamed.tree.root(), a.root);
    let x = [f
        .statements
        .iter()
        .map(|s| s.input.to_vec())
        .collect::<Vec<_>>()];
    let issue = |issuer: oboro::public_bf16_projection::slices::SliceIssuer<'_>| {
        issuer
            .issue(&backend, &x[0], &f.expected, &limits)
            .unwrap()
            .frames
    };
    let frames = issue(tile.issuer(&f.source).unwrap());
    assert_eq!(issue(tile.streamed_issuer(&streamed).unwrap()), frames);
    let c = cohorts(&f, &tile, &x, &frames);
    let proof = tile
        .prove_streamed_opening(&[&c], &backend, &streamed, salts(), &limits)
        .unwrap();
    assert_eq!(
        proof,
        tile.prove_opening(&[&c], &backend, &f.source, salts(), &limits)
            .unwrap()
    );
    assert_eq!(
        tile.verify_opening(&[&c], &proof, &limits).unwrap(),
        [vec![f.expected.clone()]]
    );

    registration[31][63] ^= 1;
    let foreign = build(registration);
    assert_ne!(foreign.tree.root(), a.root);
    assert!(tile.streamed_issuer(&foreign).is_err());
    assert!(tile
        .prove_streamed_opening(&[&c], &backend, &foreign, salts(), &limits)
        .is_err());

    // A changed padding coefficient leaves every dot and the saved tree intact.
    // The second encoding must still authenticate against the first root.
    assert_eq!(streamed.packed[K], 0);
    streamed.packed[K] = 1;
    assert_eq!(issue(tile.streamed_issuer(&streamed).unwrap()), frames);
    let error = tile
        .prove_streamed_opening(&[&c], &backend, &streamed, salts(), &limits)
        .unwrap_err();
    assert_eq!(error.code(), ErrorCode::PCS_005);

    let column = streamed.columns(&backend, &[0]).unwrap();
    let path = streamed.tree.open(0).unwrap();
    let verify = |values: &[oboro::core::M31]| {
        oboro::pcs::SaltedMerkleTree512::verify_opening(
            &a.root,
            a.source_ids[0],
            streamed.tree.active_rows(),
            streamed.tree.depth(),
            values,
            &path,
        )
    };
    verify(&f.source.columns[0]).unwrap();
    assert!(matches!(
        verify(&column[0]),
        Err(oboro::pcs::MerkleError::RootMismatch)
    ));
}

#[path = "wire/grouped.rs"]
pub(crate) mod grouped;

#[path = "wire/indexed.rs"]
pub(crate) mod indexed;

fn envelope(magic: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = magic.to_vec();
    out.extend([1, 0, 0, 0]);
    out.extend((data.len() as u64).to_le_bytes());
    out.extend(data);
    out
}

// Independent transcript for the unit-scale, two-plane activation fixtures.
fn two_plane_transcript(domain: &'static [u8], f: &Fixture, c: &Cohort<'_>) -> Transcript512 {
    let mut tr = Transcript512::new(domain);
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    tr.absorb_wire_header(&ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode())
        .unwrap();
    tr.absorb_bytes(
        b"public-arithmetic",
        &[ArithmeticProfile::NativeBf16Ziv as u8],
    )
    .unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", &f.registry.anchor.root)
        .unwrap();
    tr.absorb_digest(b"norm-catalog", &sha512(&catalog(f)))
        .unwrap();
    tr.absorb_u64(b"session-replies", 1).unwrap();
    tr.absorb_u64(b"reply-cohorts", 1).unwrap();
    let mut ctx = b"OBORO-OBPR2-context".to_vec();
    ctx.extend(c.context.registry_sha512);
    ctx.extend(0u64.to_le_bytes());
    ctx.extend(c.context.request_sha512);
    ctx.extend(c.context.source_slot.to_le_bytes());
    ctx.extend(c.context.output_row_offset.to_le_bytes());
    let anchor = f.registry.anchor.encode(&WireLimits::default()).unwrap();
    ctx.extend(sha512(&anchor[16..]));
    ctx.extend((c.activations.len() as u32).to_le_bytes());
    for (p, x) in c.activations.iter().enumerate() {
        ctx.extend((p as u32).to_le_bytes());
        ctx.extend(0i32.to_le_bytes());
        ctx.push(2);
        ctx.extend(sha512(
            &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        ));
    }
    tr.absorb_digest(b"joint-context", &sha512(&ctx)).unwrap();
    tr.absorb_digest(b"joint-claims", &sha512(c.frame)).unwrap();
    tr
}
