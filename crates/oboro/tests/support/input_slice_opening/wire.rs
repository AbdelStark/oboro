//! Public slice frame tests, exercising the library rather than the
//! independent typed implementation in the parent module.
use super::*;
use oboro::public_bf16_projection::{
    slices::{Cohort, PositionClaims, RegisteredTile},
    PublicProjectionContext,
};

fn tile(f: &Fixture) -> RegisteredTile<'_> {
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
    RegisteredTile::single(a, &sha512(&cat), &cat, &limits).unwrap()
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
    assert_eq!(frame(true), issued.frame);
    let forged = frame(false);
    assert_ne!(issued.frame, forged);
    assert_eq!(
        tile.unverified_outputs(&input, &forged, &limits).unwrap(),
        expected
    );
    let inputs = [input];
    let honest = [issued.frame];
    let bad = [forged];
    let a = cohorts(&f, &tile, &inputs, &honest);
    let b = cohorts(&f, &tile, &inputs, &bad);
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
        t.unverified_outputs(&x, &issued.frame, &limits).unwrap(),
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
                .frame
                .into_iter()
                .skip(16)
        })
        .collect::<Vec<_>>();
    assert_eq!(&issued.frame[16..], individual);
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
        let raw = [issued.frame];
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
