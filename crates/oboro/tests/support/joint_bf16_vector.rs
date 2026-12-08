//! Test-only OBPR v2 design vector. Fixed salts make this vector reproducible.
//! The production source registration and prover must supply fresh salts.
use oboro::public_bf16_projection::Bf16ProjectionAnchor;
use oboro_core::{
    check_integer_span, sha512, ArithmeticProfile, ChallengePhase, Ext16M31 as F, ObroHeader,
    RegimeFlags, Sha512, Transcript512, WireLimits, M31,
};
use oboro_ir::native_fp::{bf16_dot, Bf16DigitGrid};
use oboro_pcs::{
    interlevel::{require_composed_recursive_budget, PublicRecursiveClaim},
    CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512,
};

const W: [u16; 8] = [0x3f80, 0x4300, 0x4040, 0x4080, 0xbf80, 0x4000, 0xc300, 0];
const X: [[u16; 4]; 2] = [[0x3f80, 0x3f80, 0, 0x3f80], [0x4300, 0, 0x3f00, 0xbf80]];
const Y: [[u16; 2]; 2] = [[0x4305, 0x3f80], [0x42fb, 0xc340]];
const D0: [i32; 4] = [5, 1, 1, 0];
const D1: [i32; 6] = [-5, 2, 0, 0, -3, 0];

fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn signed(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn context(anchor: &Bf16ProjectionAnchor) -> [u8; 64] {
    let descriptor = anchor.encode(&WireLimits::default()).unwrap();
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPR2-context");
    h.update(&[5; 64]);
    h.update(&0u64.to_le_bytes());
    h.update(&[7; 64]);
    h.update(&2u32.to_le_bytes());
    h.update(&0u32.to_le_bytes());
    h.update(&sha512(&descriptor[16..]));
    h.update(&2u32.to_le_bytes());
    for (p, x) in X.iter().enumerate() {
        let grid = Bf16DigitGrid::from_words(x).unwrap();
        h.update(&(p as u32).to_le_bytes());
        h.update(&grid.exponent().to_le_bytes());
        h.update(&[grid.len() as u8]);
        h.update(&sha512(&words(x)));
    }
    h.finalize()
}

/// Both OBPC frames of the cohort's claims, written out bit by bit: the packed v2
/// and the raw v1. After the context, each position holds, per diagonal, the
/// width of the widest zigzag value and every row's value at that width, least
/// significant bit first (v2), or the 32-bit sums (v1). No served word travels:
/// the verifier derives each one from its diagonals.
fn frames(ctx: &[u8; 64], diags: [&[i32]; 2]) -> [Vec<u8>; 2] {
    let rows = Y[0].len();
    let (mut packed, mut raw) = (ctx.to_vec(), ctx.to_vec());
    for d in diags {
        raw.extend(signed(d));
        let width = d.len() / rows;
        for column in 0..width {
            let zigzag: Vec<u32> = (0..rows)
                .map(|r| d[r * width + column])
                .map(|n| ((n as u32) << 1) ^ ((n >> 31) as u32))
                .collect();
            let bits = zigzag.iter().map(|v| 32 - v.leading_zeros()).max().unwrap() as usize;
            let mut block = vec![0u8; (rows * bits).div_ceil(8)];
            for (r, value) in zigzag.iter().enumerate() {
                for bit in 0..bits {
                    block[(r * bits + bit) / 8] |=
                        (((value >> bit) & 1) as u8) << ((r * bits + bit) % 8);
                }
            }
            packed.push(bits as u8);
            packed.extend(block);
        }
    }
    [(2, packed), (1, raw)].map(|(version, payload)| {
        let mut frame = b"OBPC".to_vec();
        frame.extend([version, 0, 0, 0]);
        frame.extend((payload.len() as u64).to_le_bytes());
        frame.extend(payload);
        frame
    })
}

/// The cohort's one canonical frame: v2 when that is shorter than v1, else v1.
fn frame(ctx: &[u8; 64], diags: [&[i32]; 2]) -> Vec<u8> {
    let [packed, raw] = frames(ctx, diags);
    if packed.len() < raw.len() {
        packed
    } else {
        raw
    }
}

/// SHA-512 over a length and the SHA-512 of each of four runs of bytes.
fn run_tree(length: u64, runs: [&[u8]; 4]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPC-frame-v2");
    h.update(&length.to_le_bytes());
    for run in runs {
        h.update(&sha512(run));
    }
    h.finalize()
}

/// A frame cut into four runs, the first three of `quarter` bytes.
fn runs(frame: &[u8], quarter: usize) -> [&[u8]; 4] {
    let (a, rest) = frame.split_at(quarter);
    let (b, rest) = rest.split_at(quarter);
    let (c, d) = rest.split_at(quarter);
    [a, b, c, d]
}

/// The digest an opening absorbs for a claims frame: its length and the SHA-512
/// of each quarter of the frame, the last quarter taking the remainder.
fn frame_digest(frame: &[u8]) -> [u8; 64] {
    run_tree(frame.len() as u64, runs(frame, frame.len() / 4))
}

fn claims(ctx: &[u8; 64], diags: [&[i32]; 2]) -> [u8; 64] {
    frame_digest(&frame(ctx, diags))
}

fn registered_transcript(root: &[u8; 64]) -> Transcript512 {
    let mut tr = Transcript512::new(b"OBORO-public-bf16-joint-diagonal-ext16-v2");
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    tr.absorb_wire_header(&ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode())
        .unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", root)
        .unwrap();
    tr
}

fn challenges(root: &[u8; 64], ctx: &[u8; 64], statement: &[u8; 64]) -> (Transcript512, F, F, F) {
    let mut tr = registered_transcript(root);
    tr.absorb_digest(b"joint-context", ctx).unwrap();
    tr.absorb_digest(b"joint-claims", statement).unwrap();
    let mut draw = |label: &[u8]| tr.squeeze_ext(ChallengePhase::Sumcheck, label).unwrap();
    let r = draw(b"low-output-coordinate");
    let z = draw(b"joint-digit-point");
    let lambda = draw(b"position-coefficient");
    (tr, r, z, lambda)
}

fn evaluate(values: &[i32], z: F) -> F {
    values
        .iter()
        .rev()
        .fold(F::ZERO, |s, &v| s * z + F::from_i64(i64::from(v)))
}

/// The design vector's registered tile: its anchor, tree, codeword columns and
/// the two digit rows of eight coefficients.
#[allow(clippy::type_complexity)]
fn design_tile() -> (
    Bf16ProjectionAnchor,
    SaltedMerkleTree512,
    Vec<Vec<M31>>,
    [[i64; 8]; 2],
) {
    // Two rows of eight coefficients (digit plane, then output and input).
    let packed = [[1, 0, 3, 4, -1, 2, 0, 0], [0, 1, 0, 0, 0, 0, -1, 0]];
    let fft = CircleFftPlan::new(4).unwrap();
    let mut columns = vec![vec![M31::ZERO; 2]; 16];
    for (i, coefficients) in packed.iter().enumerate() {
        let mut encoded = vec![M31::ZERO; 16];
        fft.forward_eval_m31(&coefficients.map(M31::from_i64), &mut encoded)
            .unwrap();
        for (col, value) in columns.iter_mut().zip(encoded) {
            col[i] = value;
        }
    }
    let tree = SaltedMerkleTree512::build(19, &columns, vec![[19; 64]; 16]).unwrap();
    let level = |level, log_cols| LigeritoLevelSpec {
        level,
        log_cols,
        log_rows: 1,
        blowup_bits: 1,
        cap_depth: 2,
        q_queries: 1800,
    };
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: sha512(&words(&W)),
        weight_grid: Bf16DigitGrid::from_words(&W).unwrap(),
        rows: 2,
        k: 4,
        low_output_bits: 1,
        levels: vec![level(0, 3), level(1, 2)],
        source_ids: vec![19, 20],
    };
    (anchor, tree, columns, packed)
}

#[test]
fn nc_joint_bf16_design_vector_and_diagonal_binding() {
    // At every k, at most two digit pairs contribute to a fixed diagonal.
    // The true and reported diagonals can have opposite signs.
    check_integer_span(4 * 127i128.pow(2) * 16_384).unwrap();
    let grid = Bf16DigitGrid::from_words(&W).unwrap();
    assert_eq!((grid.exponent(), grid.len()), (0, 2));
    for (p, x) in X.iter().enumerate() {
        for (row, w) in W.chunks_exact(4).enumerate() {
            assert_eq!(bf16_dot(w, x).unwrap().bits, Y[p][row]);
        }
    }

    let (anchor, tree, columns, packed) = design_tile();
    require_composed_recursive_budget::<F>(&anchor.levels, 4).unwrap();
    let ctx = context(&anchor);
    let st = claims(&ctx, [&D0, &D1]);
    let (mut transcript, r, z, lambda) = challenges(&tree.root(), &ctx, &st);
    let eq = [F::ONE - r, r];
    let row_weights = [F::ONE, z];
    // x0 has binary unit 1; x1 has binary unit 1/2 and integer digits
    // [0+2z, 0, 1, -2]. The column contraction uses the local digits as-is.
    let x = [
        F::ONE + lambda * F::from_i64(2) * z,
        F::ONE,
        lambda,
        F::ONE - F::from_i64(2) * lambda,
    ];
    let col_weights = eq
        .iter()
        .flat_map(|&e| x.iter().map(move |&v| e * v))
        .collect::<Vec<_>>();
    let folded: [F; 8] =
        std::array::from_fn(|i| F::from_i64(packed[0][i]) + z * F::from_i64(packed[1][i]));
    let value = |a: &[i32], b: &[i32]| {
        eq[0] * (evaluate(&a[..2], z) + lambda * evaluate(&b[..3], z))
            + eq[1] * (evaluate(&a[2..], z) + lambda * evaluate(&b[3..], z))
    };
    let v = value(&D0, &D1);
    let direct = folded
        .iter()
        .zip(&col_weights)
        .fold(F::ZERO, |s, (&f, &c)| s + f * c);
    assert_eq!(direct, v);
    let claim = PublicRecursiveClaim {
        levels: &anchor.levels,
        source_ids: &anchor.source_ids,
        source_kind: oboro_pcs::interlevel::SourceKind::M31,
        root: anchor.root,
        row_weights: &row_weights,
        running_weights: &col_weights,
        value: v,
    };
    let proof = claim
        .open(
            &mut transcript,
            &folded,
            &tree,
            &columns,
            vec![vec![[20; 64]; 8]],
        )
        .unwrap();
    let (mut replay, _, _, _) = challenges(&anchor.root, &ctx, &st);
    claim.verify(&mut replay, &proof).unwrap();
    let mut payload = ctx.to_vec();
    for diag in [D0.as_slice(), D1.as_slice()] {
        payload.extend(signed(diag));
    }
    let body_at = 16 + payload.len();
    payload.extend(
        proof
            .encode(
                &anchor.levels,
                &anchor.source_ids,
                claim.source_kind,
                &WireLimits::default(),
            )
            .unwrap(),
    );
    let mut frame = b"OBPR\x02\x00\x00\x00".to_vec();
    frame.extend((payload.len() as u64).to_le_bytes());
    frame.extend(payload);
    let (mut wire_replay, _, _, _) = challenges(&anchor.root, &ctx, &st);
    claim
        .verify_encoded(&mut wire_replay, &frame[body_at..], &WireLimits::default())
        .unwrap();
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    // Frozen design vector, including both recursive PCS levels and all query draws.
    assert_eq!(frame.len(), 3374);
    assert_eq!(hex(&ctx), "6720e7e561ce7b66d7d4bc75fb8859cc47f6580535c657478b390bf1bf9821136c156b67c58feeef11709ccee5f17c9cac92b806000a0cd46227c365408c549b");
    assert_eq!(hex(&st), "50f0717a0a516345953038482b6f424aba3974f003acb18e5e0fba7d9a5e55d2d4967205e51f5373c62e1a348711e29582a610a8e5ba7562483314a11421a429");
    assert_eq!(hex(&r.to_le_bytes()), "a5c7f8085809e5715b307b745fda244089f1eb12db9716514ce64e354cddad7f3147fe63b3554157a094081c6628a03148fed93efce0d23a23770a0c2f0d8c0b");
    assert_eq!(hex(&z.to_le_bytes()), "1825776b3d613449f91c975ab2ee89540285fb65bfe4055d2c56737c58776d6f48e8ca11c02f715eebf5d83da0e1116862fd840f5c94160870bfc73948832724");
    assert_eq!(hex(&lambda.to_le_bytes()), "1b4ec22a1484ff502b29c2749aad751ee3a742350e4c38505558a757458ff42a4ca581399251a800071a790b321a4778c56dc649beeba56df9becf42b7f83804");
    assert_eq!(hex(&sha512(&frame)), "459d500346ec1d443726cb13fc32f97e360bd1ed1a48491969d661589bec8cab5fe9d251148765c9f787934b3ba9eec9f9e8ffdd83c1b74da2fe1721f4dc0564");

    // Replay the independently constructed frame at the actual verifier-only entry.
    let authorization = oboro::public_bf16_projection::PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 2,
        output_row_offset: 0,
    };
    let inputs = X.map(Vec::from);
    let outputs = Y.map(Vec::from);
    let limits = WireLimits::default();
    let verify = |inputs: &[Vec<u16>], frame: &[u8]| {
        anchor
            .verify_joint_receipt(&authorization, inputs, frame, &limits)
            .map_err(Box::new)
    };
    assert_eq!(verify(&inputs, &frame).unwrap(), outputs);
    assert!(matches!(
        oboro::verify_obp_bytes(&super::checked_in_public_demo().0, &frame),
        Err(oboro::VerifyError::ConfidentialProfileUnavailable)
    ));
    assert_eq!(anchor.joint_receipt_prefix_bytes(&inputs).unwrap(), body_at);
    assert!(anchor
        .verify_receipt(&authorization, &X[0], &frame, &limits)
        .is_err());
    assert!(verify(&inputs[..1], &frame).is_err());
    assert!(verify(&[inputs[1].clone(), inputs[0].clone()], &frame).is_err());
    assert!(verify(
        &[inputs[0].clone(), inputs[1].clone(), inputs[1].clone()],
        &frame
    )
    .is_err());
    let mut stale = anchor.clone();
    stale.root[3] ^= 0x80;
    assert!(stale
        .verify_joint_receipt(&authorization, &inputs, &frame, &limits)
        .is_err());
    stale = anchor.clone();
    stale.raw_sha512[0] ^= 1;
    assert!(stale
        .verify_joint_receipt(&authorization, &inputs, &frame, &limits)
        .is_err());
    for context in [
        oboro::public_bf16_projection::PublicProjectionContext {
            source_slot: 3,
            ..authorization
        },
        oboro::public_bf16_projection::PublicProjectionContext {
            output_row_offset: 2,
            ..authorization
        },
    ] {
        assert!(anchor
            .verify_joint_receipt(&context, &inputs, &frame, &limits)
            .is_err());
    }
    for at in [
        0,
        4,
        5,
        8,
        16,
        80 + 16,
        body_at - 1,
        body_at,
        frame.len() - 1,
    ] {
        let mut bad = frame.clone();
        bad[at] ^= 1;
        assert!(verify(&inputs, &bad).is_err());
    }
    let mut truncated = frame[..body_at + 1].to_vec();
    let size = (truncated.len() - 16) as u64;
    truncated[8..16].copy_from_slice(&size.to_le_bytes());
    assert!(verify(&inputs, &truncated).is_err());
    let mut longer = frame.clone();
    longer.push(0);
    let size = (longer.len() - 16) as u64;
    longer[8..16].copy_from_slice(&size.to_le_bytes());
    assert!(verify(&inputs, &longer).is_err());
    let mut limit = limits;
    limit.max_batch_size = 1;
    assert!(anchor
        .verify_joint_receipt(&authorization, &inputs, &frame, &limit)
        .is_err());
    limit = limits;
    limit.max_obp_bytes = frame.len() - 1;
    assert!(anchor
        .verify_joint_receipt(&authorization, &inputs, &frame, &limit)
        .is_err());

    // Keep every event but move one binding past the first algebraic draw.
    // The true source still opens under either altered recursive transcript.
    let context_event = (b"joint-context".as_slice(), &ctx);
    let claims_event = (b"joint-claims".as_slice(), &st);
    for (bound, delayed) in [(context_event, claims_event), (claims_event, context_event)] {
        let mut early = registered_transcript(&anchor.root);
        early.absorb_digest(bound.0, bound.1).unwrap();
        let _: F = early
            .squeeze_ext(ChallengePhase::Sumcheck, b"low-output-coordinate")
            .unwrap();
        early.absorb_digest(delayed.0, delayed.1).unwrap();
        let _: F = early
            .squeeze_ext(ChallengePhase::Sumcheck, b"joint-digit-point")
            .unwrap();
        let _: F = early
            .squeeze_ext(ChallengePhase::Sumcheck, b"position-coefficient")
            .unwrap();
        let wrong = claim
            .open(
                &mut early,
                &folded,
                &tree,
                &columns,
                vec![vec![[20; 64]; 8]],
            )
            .unwrap();
        let mut altered = frame[..body_at].to_vec();
        altered.extend(
            wrong
                .encode(
                    &anchor.levels,
                    &anchor.source_ids,
                    claim.source_kind,
                    &limits,
                )
                .unwrap(),
        );
        let size = (altered.len() - 16) as u64;
        altered[8..16].copy_from_slice(&size.to_le_bytes());
        assert!(verify(&inputs, &altered).is_err());
    }

    #[cfg(feature = "proving")]
    {
        let packed = packed
            .as_flattened()
            .iter()
            .map(|&v| v as i8)
            .collect::<Vec<_>>();
        let prove = |diagonals: &[Vec<i32>], outputs: &[Vec<u16>]| {
            anchor
                .prove_joint_receipt(
                    &authorization,
                    &inputs,
                    outputs,
                    diagonals,
                    &oboro_cuda::CpuReferenceGpuBackend,
                    &packed,
                    &tree,
                    &columns,
                    vec![vec![[20; 64]; 8]],
                    &limits,
                    || {},
                )
                .map_err(Box::new)
        };
        let diags = [D0.to_vec(), D1.to_vec()];
        assert_eq!(prove(&diags, &outputs).unwrap(), frame);
        // A separately committed, same-shaped K source has the negated weights,
        // diagonals and served rows of the registered V source.
        let k_columns: Vec<Vec<_>> = columns
            .iter()
            .map(|column| column.iter().map(|&v| -v).collect())
            .collect();
        let k_tree = SaltedMerkleTree512::build(19, &k_columns, vec![[21; 64]; 16]).unwrap();
        let k_anchor = Bf16ProjectionAnchor {
            root: k_tree.root(),
            raw_sha512: sha512(&words(&W.map(|w| w ^ 0x8000))),
            ..anchor.clone()
        };
        let k_context = oboro::public_bf16_projection::PublicProjectionContext {
            source_slot: 1,
            ..authorization
        };
        let k_packed: Vec<_> = packed.iter().map(|&d| -d).collect();
        let k_diags = diags.clone().map(|row| row.iter().map(|&v| -v).collect());
        let k_outputs = Y.map(|row| row.map(|w| w ^ 0x8000).to_vec());
        let issue_k = |a: &Bf16ProjectionAnchor, c| {
            a.prove_joint_receipt(
                c,
                &inputs,
                &k_outputs,
                &k_diags,
                &oboro_cuda::CpuReferenceGpuBackend,
                &k_packed,
                &k_tree,
                &k_columns,
                vec![vec![[20; 64]; 8]],
                &limits,
                || {},
            )
            .map_err(Box::new)
        };
        let k_frame = issue_k(&k_anchor, &k_context).unwrap();
        assert_eq!(
            k_anchor
                .verify_joint_receipt(&k_context, &inputs, &k_frame, &limits)
                .unwrap(),
            k_outputs
        );
        assert!(verify(&inputs, &k_frame).is_err());
        assert!(issue_k(&anchor, &authorization).is_err());
        // Transfer ±128 across positions and compensate in each next diagonal.
        // Both served rows still round correctly. Equal position coefficients
        // would cancel the forged polynomials. Fresh honest-source opening fails.
        let mut misplaced = diags.clone();
        misplaced[0][0] += 128;
        misplaced[0][1] -= 1;
        misplaced[1][0] -= 128;
        misplaced[1][1] += 1;
        assert!(matches!(
            prove(&misplaced, &outputs).err().as_deref(),
            Some(oboro::OboroError::Verify(
                oboro_pcs::wire::VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
            ))
        ));
        // The altered row-zero polynomial gains z at p0 and loses 1 at p1.
        // Its change is identically zero if the position coefficient reuses z.
        let mut shifted = diags.clone();
        shifted[0][1] += 1;
        shifted[1][0] -= 1;
        let mut served = outputs.clone();
        served[0][0] = 0x4382; // 261 rounds to 260 (even).
        served[1][0] = 0x42fa; // 125.5 - 0.5 = 125.
        let mut altered = frame[..80].to_vec();
        for ((x, sums), words_out) in inputs.iter().zip(&shifted).zip(&served) {
            oboro_ir::native_fp::Bf16ProjectionContractions::verify_diagonal_outputs(
                grid,
                Bf16DigitGrid::from_words(x).unwrap(),
                anchor.k,
                anchor.rows,
                sums,
                words_out,
            )
            .unwrap();
            altered.extend(signed(sums));
        }
        assert_eq!(altered.len(), body_at);
        altered.extend_from_slice(&frame[body_at..]);
        assert!(verify(&inputs, &altered).is_err());
        assert!(matches!(
            prove(&shifted, &served).err().as_deref(),
            Some(oboro::OboroError::Verify(
                oboro_pcs::wire::VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
            ))
        ));
        let mut different_outputs = outputs.clone();
        different_outputs[1][1] ^= 1;
        assert!(prove(&diags, &different_outputs).is_err());
        let mut over_bound = diags.clone();
        over_bound[1][0] = i32::MIN;
        assert!(prove(&over_bound, &outputs).is_err());
        let v1 = oboro::public_bf16_projection::PublicBf16Projection {
            anchor: &anchor,
            activation: &inputs[0],
            output_bits: &outputs[0],
            pair_sums: &D0,
        }
        .prove_receipt(
            &authorization,
            &oboro_cuda::CpuReferenceGpuBackend,
            &packed,
            &tree,
            &columns,
            vec![vec![[20; 64]; 8]],
            &limits,
        )
        .unwrap();
        assert_eq!(
            anchor
                .verify_receipt(&authorization, &inputs[0], &v1, &limits)
                .unwrap(),
            outputs[0]
        );
        assert!(verify(&inputs[..1], &v1).is_err());
    }

    // 5 + 128 and 133 + 0*128 denote the same integer output. Their
    // diagonal polynomials differ at the post-claim challenge.
    let changed = [133, 0, 1, 0];
    assert_ne!(direct, value(&changed, &D1));
    let changed_st = claims(&ctx, [&changed, &D1]);
    assert_ne!(changed_st, st);
    let (mut changed_replay, _, _, _) = challenges(&anchor.root, &ctx, &changed_st);
    assert!(claim.verify(&mut changed_replay, &proof).is_err());
}

/// An opening absorbs one digest of the cohort's canonical claims frame. A prover
/// that binds the same true claims by any other rule draws other challenges, so
/// its opening, consistent in every other respect, is rejected.
#[test]
fn nc_joint_claims_digest_fixes_the_frame_its_runs_and_its_length() {
    let (anchor, tree, columns, packed) = design_tile();
    let ctx = context(&anchor);
    // The true claims in an OBPR v2 frame whose opening absorbed `statement`.
    let issue = |statement: &[u8; 64]| {
        let (mut transcript, r, z, lambda) = challenges(&tree.root(), &ctx, statement);
        let eq = [F::ONE - r, r];
        let x = [
            F::ONE + lambda * F::from_i64(2) * z,
            F::ONE,
            lambda,
            F::ONE - F::from_i64(2) * lambda,
        ];
        let col_weights: Vec<F> = eq
            .iter()
            .flat_map(|&e| x.iter().map(move |&v| e * v))
            .collect();
        let folded: [F; 8] =
            std::array::from_fn(|i| F::from_i64(packed[0][i]) + z * F::from_i64(packed[1][i]));
        let claim = PublicRecursiveClaim {
            levels: &anchor.levels,
            source_ids: &anchor.source_ids,
            source_kind: oboro_pcs::interlevel::SourceKind::M31,
            root: anchor.root,
            row_weights: &[F::ONE, z],
            running_weights: &col_weights,
            value: eq[0] * (evaluate(&D0[..2], z) + lambda * evaluate(&D1[..3], z))
                + eq[1] * (evaluate(&D0[2..], z) + lambda * evaluate(&D1[3..], z)),
        };
        let proof = claim
            .open(
                &mut transcript,
                &folded,
                &tree,
                &columns,
                vec![vec![[20; 64]; 8]],
            )
            .unwrap();
        let mut payload = ctx.to_vec();
        for diag in [D0.as_slice(), D1.as_slice()] {
            payload.extend(signed(diag));
        }
        let limits = WireLimits::default();
        payload.extend(
            proof
                .encode(
                    &anchor.levels,
                    &anchor.source_ids,
                    claim.source_kind,
                    &limits,
                )
                .unwrap(),
        );
        let mut receipt = b"OBPR\x02\x00\x00\x00".to_vec();
        receipt.extend((payload.len() as u64).to_le_bytes());
        receipt.extend(payload);
        receipt
    };
    let authorization = oboro::public_bf16_projection::PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 2,
        output_row_offset: 0,
    };
    let inputs = X.map(Vec::from);
    let verify = |receipt: &[u8]| {
        anchor
            .verify_joint_receipt(&authorization, &inputs, receipt, &WireLimits::default())
            .map_err(Box::new)
    };

    let [canonical, raw] = frames(&ctx, [&D0, &D1]);
    assert!(canonical.len() < raw.len() && canonical == frame(&ctx, [&D0, &D1]));
    let honest = frame_digest(&canonical);
    assert_eq!(verify(&issue(&honest)).unwrap(), Y.map(Vec::from));

    let (n, q) = (canonical.len() as u64, canonical.len() / 4);
    let [a, b, c, d] = runs(&canonical, q);
    // The rule that hashed the logical words, which this digest replaced.
    let mut logical = Sha512::new();
    logical.update(b"OBORO-OBPR2-claims");
    logical.update(&ctx);
    for (p, (y, diag)) in Y.iter().zip([D0.as_slice(), D1.as_slice()]).enumerate() {
        logical.update(&(p as u32).to_le_bytes());
        logical.update(&sha512(&words(y)));
        logical.update(&sha512(&signed(diag)));
    }
    let forged = [
        ("the raw encoding of the same claims", frame_digest(&raw)),
        ("the hash of the logical words", logical.finalize()),
        ("one hash of the whole frame", sha512(&canonical)),
        (
            "a longer frame with these runs",
            run_tree(n + 1, [a, b, c, d]),
        ),
        (
            "the same bytes cut one byte later",
            run_tree(n, runs(&canonical, q + 1)),
        ),
        ("two runs exchanged", run_tree(n, [b, a, c, d])),
        ("a run moved to the end", run_tree(n, [a, b, d, c])),
    ];
    for (rule, statement) in forged {
        assert_ne!(statement, honest, "{rule}");
        assert!(verify(&issue(&statement)).is_err(), "{rule}");
    }
}

#[test]
fn nc_joint_budget_charges_each_distinct_tile_opening() {
    use oboro_core::transcript::round_error_up;
    use oboro_pcs::{interlevel::composed_recursive_error, udr::require_policy3_security};

    // Keep an identical geometry and change only the sampling budget. Assume
    // ten tile statements for one block, each with a distinct real commitment.
    let accepts = |q| {
        let levels: Vec<_> = (0..2)
            .map(|l| LigeritoLevelSpec {
                level: l,
                log_rows: 1,
                log_cols: 3 - u32::from(l),
                blowup_bits: 1,
                cap_depth: 2,
                q_queries: q,
            })
            .collect();
        let err = composed_recursive_error::<F>(&levels, 4).unwrap();
        let total = (0..10).fold(0.0, |acc, _| round_error_up(acc + err));
        require_policy3_security(total).is_ok()
    };
    assert!(!accepts(1212));
    assert!(accepts(1213));
}

/// A registered three-by-three identity: one digit, high output coordinate in the
/// physical row, low in column. The fourth input and fourth output are zero padding.
#[cfg(feature = "proving")]
#[allow(clippy::type_complexity)]
fn identity_tile() -> (
    [u16; 9],
    [[i8; 8]; 2],
    Vec<Vec<M31>>,
    SaltedMerkleTree512,
    Bf16ProjectionAnchor,
) {
    let w = [0x3f80, 0, 0, 0, 0x3f80, 0, 0, 0, 0x3f80];
    let packed = [[1i8, 0, 0, 0, 0, 1, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0]];
    let mut columns = vec![vec![M31::ZERO; 2]; 16];
    for (r, row) in packed.iter().enumerate() {
        let mut encoded = vec![M31::ZERO; 16];
        CircleFftPlan::new(4)
            .unwrap()
            .forward_eval_m31(&row.map(|d| M31::from_i64(i64::from(d))), &mut encoded)
            .unwrap();
        for (c, v) in columns.iter_mut().zip(encoded) {
            c[r] = v;
        }
    }
    let tree = SaltedMerkleTree512::build(19, &columns, vec![[19; 64]; 16]).unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: sha512(&words(&w)),
        weight_grid: Bf16DigitGrid::from_words(&w).unwrap(),
        rows: 3,
        k: 3,
        low_output_bits: 1,
        levels: (0..2)
            .map(|i| LigeritoLevelSpec {
                level: i,
                log_rows: 1,
                log_cols: 3 - u32::from(i),
                blowup_bits: 1,
                cap_depth: 2,
                q_queries: 1800,
            })
            .collect(),
        source_ids: vec![19, 20],
    };
    (w, packed, columns, tree, anchor)
}

#[test]
#[cfg(feature = "proving")]
fn nc_joint_ragged_matrix_and_single_full_cohorts() {
    use oboro::public_bf16_projection::PublicProjectionContext;
    use oboro_ir::native_fp::Bf16ProjectionContractions;
    let context = PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 0,
        output_row_offset: 4, // A final three-row interval.
    };
    let (w, packed, columns, tree, anchor) = identity_tile();
    let limits = WireLimits::default();
    for count in [1, 3, 32] {
        let activations: Vec<_> = (0..count)
            .map(|i| vec![0x3f80 + i, 0x8000, 0x4300 - i])
            .collect();
        let data: Vec<_> = activations
            .iter()
            .map(|x| Bf16ProjectionContractions::from_operands(&w, x).unwrap())
            .collect();
        let outputs: Vec<_> = data.iter().map(|d| d.output_bits.clone()).collect();
        let sums: Vec<_> = data.iter().map(|d| d.diagonals().unwrap()).collect();
        let proof = anchor
            .prove_joint_receipt(
                &context,
                &activations,
                &outputs,
                &sums,
                &oboro_cuda::CpuReferenceGpuBackend,
                packed.as_flattened(),
                &tree,
                &columns,
                vec![vec![[20; 64]; 8]],
                &limits,
                || {},
            )
            .unwrap();
        assert_eq!(
            anchor
                .verify_joint_receipt(&context, &activations, &proof, &limits)
                .unwrap(),
            outputs
        );
        for (x, y) in activations.iter().zip(outputs) {
            assert_eq!(y, [x[0], 0, x[2]]);
        }
        let mut wrong = context;
        wrong.output_row_offset += 1;
        assert!(anchor
            .verify_joint_receipt(&wrong, &activations, &proof, &limits)
            .is_err());
    }
    assert!(anchor.joint_interactive_error(0).is_err());
    assert!(anchor.joint_interactive_error(33).is_err());
    let mut noncontiguous = anchor.clone();
    noncontiguous.source_ids[1] += 1;
    assert!(noncontiguous
        .joint_receipt_prefix_bytes(&[vec![0; 3]])
        .is_err());

    // A legal wide BF16 grid still exceeds the hard per-frame cap at 32 positions.
    let mut wide = anchor;
    wide.k = 4096;
    wide.rows = 8192;
    wide.weight_grid = Bf16DigitGrid::from_descriptor(-28, 7).unwrap();
    wide.low_output_bits = 6;
    wide.levels.clear();
    wide.source_ids.clear();
    for (i, (log_rows, log_cols)) in [(10, 18), (4, 14), (4, 10), (4, 6)].into_iter().enumerate() {
        wide.levels.push(LigeritoLevelSpec {
            level: i as u8,
            log_rows,
            log_cols,
            blowup_bits: if i == 0 { 1 } else { 2 },
            q_queries: if i == 0 { 1500 } else { 1000 },
            cap_depth: 6,
        });
        wide.source_ids.push(100 + i as u32);
    }
    let mut x = vec![0; 4096];
    x[..2].copy_from_slice(&[1, 0x7f7f]);
    let cohort = vec![x; 32];
    assert!(matches!(
        wide.joint_receipt_prefix_bytes(&cohort),
        Err(oboro::OboroError::Wire(
            oboro_core::WireError::PayloadExceedsMaxSize {
                declared: 46_137_424,
                ..
            }
        ))
    ));
}

/// One opening of a tile for all 1,023 positions of a 512 + 512 reply. Every
/// cohort's context and claims precede the challenges of that opening.
#[test]
#[cfg(feature = "proving")]
fn nc_reply_wide_opening_rejects_claims_it_did_not_absorb() {
    use oboro::public_bf16_projection::{PublicProjectionContext, ReplyClaims, ReplyCohort};
    use oboro_ir::native_fp::Bf16ProjectionContractions;
    let (w, packed, columns, tree, anchor) = identity_tile();
    let limits = WireLimits::default();
    let context = |g: usize| PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [g as u8; 64],
        source_slot: 0,
        output_row_offset: 4,
    };
    // 31 full cohorts and a last one of 31 positions. Every input is distinct.
    let sizes: Vec<usize> = (0..32).map(|g| if g == 31 { 31 } else { 32 }).collect();
    let activations: Vec<Vec<Vec<u16>>> = sizes
        .iter()
        .enumerate()
        .map(|(g, &n)| {
            (0..n as u16)
                .map(|i| vec![0x3f80 + i, 0x8000, 0x4300 - 32 * g as u16 - i])
                .collect()
        })
        .collect();
    type Claims = (Vec<Vec<u16>>, Vec<Vec<i32>>);
    let honest: Vec<Claims> = activations
        .iter()
        .map(|cohort| {
            cohort
                .iter()
                .map(|x| {
                    let c = Bf16ProjectionContractions::from_operands(&w, x).unwrap();
                    (c.output_bits.clone(), c.diagonals().unwrap())
                })
                .unzip()
        })
        .collect();
    fn cohorts<'a>(
        order: &[usize],
        context: &dyn Fn(usize) -> PublicProjectionContext,
        activations: &'a [Vec<Vec<u16>>],
        claims: &'a [Claims],
    ) -> Vec<ReplyCohort<'a>> {
        order
            .iter()
            .map(|&g| ReplyCohort {
                context: context(g),
                activations: &activations[g],
                outputs: &claims[g].0,
                diagonals: &claims[g].1,
            })
            .collect()
    }
    // The verifier's view: no served word, only diagonals.
    fn opened<'a>(
        order: &[usize],
        context: &dyn Fn(usize) -> PublicProjectionContext,
        activations: &'a [Vec<Vec<u16>>],
        diagonals: &'a [Vec<Vec<i32>>],
    ) -> Vec<ReplyClaims<'a>> {
        order
            .iter()
            .map(|&g| ReplyClaims {
                context: context(g),
                activations: &activations[g],
                diagonals: &diagonals[g],
            })
            .collect()
    }
    let diagonals =
        |claims: &[Claims]| -> Vec<Vec<Vec<i32>>> { claims.iter().map(|c| c.1.clone()).collect() };
    let all: Vec<usize> = (0..32).collect();
    let prove = |order: &[usize], claims: &[Claims]| {
        anchor
            .prove_reply_opening(
                &cohorts(order, &context, &activations, claims),
                &oboro_cuda::CpuReferenceGpuBackend,
                packed.as_flattened(),
                &tree,
                &columns.as_slice(),
                vec![vec![[20; 64]; 8]],
                &limits,
                || {},
            )
            .map_err(Box::new)
    };
    let verify = |order: &[usize], diagonals: &[Vec<Vec<i32>>], opening: &[u8]| {
        anchor
            .verify_reply_opening(
                &opened(order, &context, &activations, diagonals),
                opening,
                &limits,
            )
            .map_err(Box::new)
    };
    let (frames, opening) = prove(&all, &honest).unwrap();
    let truth = diagonals(&honest);
    // The verifier derives every served word from the opened diagonals.
    let served: Vec<_> = honest.iter().map(|c| c.0.clone()).collect();
    assert_eq!(verify(&all, &truth, &opening).unwrap(), served);
    // Exchange two complete positions inside a four-message hashing group. The
    // arithmetic of both rows remains genuine, but their ordered opening changes.
    let mut permuted_inputs = activations.clone();
    let mut permuted_claims = truth.clone();
    permuted_inputs[0].swap(1, 2);
    permuted_claims[0].swap(1, 2);
    let permuted = opened(&all, &context, &permuted_inputs, &permuted_claims);
    assert!(anchor
        .verify_reply_opening(&permuted, &opening, &limits)
        .is_err());

    // Two otherwise identical pending tile jobs still have distinct transcript contexts.
    // Delivering this genuine result to the next slot or row tile must fail in both cases.
    for (source_slot, output_row_offset) in [(7, 4), (0, 8)] {
        let wrong_tile = |g| PublicProjectionContext {
            source_slot,
            output_row_offset,
            ..context(g)
        };
        let claims = opened(&all, &wrong_tile, &activations, &truth);
        assert!(anchor
            .verify_reply_opening(&claims, &opening, &limits)
            .is_err());
    }
    // Every frame is the packed one here: it is shorter than the raw frame.
    let compressed = &frames;
    let decode = |g: usize, bytes: &[u8]| {
        anchor
            .read_cohort_claims(&context(g), &activations[g], bytes, &limits)
            .map_err(Box::new)
    };
    let mut decoded: Vec<_> = compressed
        .iter()
        .enumerate()
        .map(|(g, f)| decode(g, f).unwrap())
        .collect();
    assert_eq!(decoded, truth);
    assert!(compressed
        .iter()
        .zip(&activations)
        .all(|(c, x)| { c[4] == 2 && c.len() < anchor.joint_receipt_prefix_bytes(x).unwrap() }));
    verify(&all, &decoded, &opening).unwrap();
    // Any changed value bit in a diagonal block fails decoding or the opening.
    for at in 81..compressed[0].len() {
        let mut forged = compressed[0].clone();
        forged[at] ^= 1;
        if let Ok(changed) = decode(0, &forged) {
            decoded[0] = changed;
            assert!(verify(&all, &decoded, &opening).is_err(), "byte {at}");
        }
    }
    let first_width = 80;
    for (offset, value) in [(first_width, 33), (4, 3), (7, 1)] {
        let mut frame = compressed[0].clone();
        frame[offset] = value;
        assert!(decode(0, &frame).is_err());
    }
    for mut frame in [
        compressed[0][..compressed[0].len() - 1].to_vec(),
        [compressed[0].as_slice(), &[0]].concat(),
    ] {
        let length = (frame.len() - 16) as u64;
        frame[8..16].copy_from_slice(&length.to_le_bytes());
        assert!(decode(0, &frame).is_err());
    }

    // The prover refuses a served word that its diagonals do not round to. The
    // reply issuer relies on this check, which runs before any frame exists.
    let mut unserved = honest.clone();
    unserved[0].0[0][0] ^= 1;
    assert!(prove(&all[..1], &unserved).is_err());

    // A source that hands back a changed, misplaced or missing column is refused:
    // the tree rehashes each against its registered leaf before releasing any.
    struct Wrong<'a>(&'a [Vec<M31>], u8);
    impl oboro::public_bf16_projection::SourceColumns for Wrong<'_> {
        fn select(&self, indices: &[usize]) -> Result<Vec<Vec<M31>>, oboro::OboroError> {
            let mut out: Vec<_> = indices.iter().map(|&i| self.0[i].clone()).collect();
            match self.1 {
                0 => out[0][0] += M31::ONE,
                1 => out.swap(0, 1),
                _ => drop(out.pop()),
            }
            Ok(out)
        }
    }
    for fault in 0..3 {
        assert!(anchor
            .prove_reply_opening(
                &cohorts(&all[..1], &context, &activations, &honest),
                &oboro_cuda::CpuReferenceGpuBackend,
                packed.as_flattened(),
                &tree,
                &Wrong(&columns, fault),
                vec![vec![[20; 64]; 8]],
                &limits,
                || {},
            )
            .is_err());
    }
    assert_eq!(anchor.reply_interactive_error(1023).unwrap(), {
        anchor.joint_interactive_error(32).unwrap()
    });
    assert!(anchor.reply_interactive_error(5 * 1024 + 1).is_err());

    // The verifier parses each cohort's frame under that cohort's own context.
    let read: Vec<_> = (0..32)
        .map(|g| {
            anchor
                .read_cohort_claims(&context(g), &activations[g], &frames[g], &limits)
                .unwrap()
        })
        .collect();
    assert_eq!(read, truth);
    verify(&all, &read, &opening).unwrap();
    assert!(anchor
        .read_cohort_claims(&context(4), &activations[3], &frames[3], &limits)
        .is_err());
    assert!(anchor
        .read_cohort_claims(&context(3), &activations[4], &frames[3], &limits)
        .is_err());
    let mut long = frames[3].clone();
    long.push(0);
    let size = (long.len() - 16) as u64;
    long[8..16].copy_from_slice(&size.to_le_bytes());
    assert!(anchor
        .read_cohort_claims(&context(3), &activations[3], &long, &limits)
        .is_err());

    // Ordering violation: the challenges of an opening over the first 31 cohorts
    // were fixed before the last cohort's claims existed.
    let (_, early) = prove(&all[..31], &honest).unwrap();
    verify(&all[..31], &truth, &early).unwrap();
    assert!(verify(&all, &truth, &early).is_err());
    // Truncation, reordering and repetition of the absorbed cohorts.
    assert!(verify(&all[..31], &truth, &opening).is_err());
    let mut swapped = all.clone();
    swapped.swap(3, 4);
    assert!(verify(&swapped, &truth, &opening).is_err());
    // Each half still contains its own complete cohorts and valid local digests.
    // The global transcript binds which half occurs first.
    let mut reversed_halves = all.clone();
    reversed_halves.rotate_left(16);
    assert!(verify(&reversed_halves, &truth, &opening).is_err());
    let mut repeated = all.clone();
    repeated[31] = 30;
    assert!(verify(&repeated, &truth, &opening).is_err());
    assert!(verify(&[], &truth, &opening).is_err());
    assert!(verify(&[all.clone(), vec![0]].concat(), &truth, &opening).is_err());

    // Forged witness: move 128 between the first and the last cohort and compensate
    // in the next diagonal. Every derived word is unchanged, and equal position
    // coefficients would cancel the two changes.
    let mut moved = honest.clone();
    moved[0].1[0][0] += 128;
    moved[0].1[0][1] -= 1;
    moved[31].1[30][0] -= 128;
    moved[31].1[30][1] += 1;
    assert!(verify(&all, &diagonals(&moved), &opening).is_err());
    assert!(matches!(
        prove(&all, &moved).err().as_deref(),
        Some(oboro::OboroError::Verify(
            oboro_pcs::wire::VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
        ))
    ));
    // The prover refuses a changed served word in the last position of the last
    // cohort; the verifier never reads one.
    let mut served = honest.clone();
    served[31].0[30][2] ^= 1;
    assert!(prove(&all, &served).is_err());

    // The opening of a one-cohort OBPR v2 is not a reply-wide opening of that cohort.
    let v2 = anchor
        .prove_joint_receipt(
            &context(0),
            &activations[0],
            &honest[0].0,
            &honest[0].1,
            &oboro_cuda::CpuReferenceGpuBackend,
            packed.as_flattened(),
            &tree,
            &columns,
            vec![vec![[20; 64]; 8]],
            &limits,
            || {},
        )
        .unwrap();
    let body = &v2[anchor.joint_receipt_prefix_bytes(&activations[0]).unwrap()..];
    let mut spliced = b"OBPO\x01\0\0\0".to_vec();
    spliced.extend((body.len() as u64).to_le_bytes());
    spliced.extend(body);
    assert!(verify(&all[..1], &truth, &spliced).is_err());
    let (_, one) = prove(&all[..1], &honest).unwrap();
    verify(&all[..1], &truth, &one).unwrap();
    for at in [0, 4, 8, 16, one.len() - 1] {
        let mut bad = one.clone();
        bad[at] ^= 1;
        assert!(verify(&all[..1], &truth, &bad).is_err());
    }
}

/// One opening of a tile for two replies issued together (`Regime B-Sync`). Both
/// replies' contexts and claims precede its challenges, and its transcript and
/// frame version name the batch.
#[test]
#[cfg(feature = "proving")]
fn nc_session_opening_rejects_replies_it_did_not_absorb() {
    use oboro::public_bf16_projection::{
        PublicProjectionContext, ReplyClaims, ReplyCohort, MAX_REPLY_COHORTS, MAX_SESSION_REPLIES,
    };
    use oboro_ir::native_fp::Bf16ProjectionContractions;
    let (w, packed, columns, tree, anchor) = identity_tile();
    let limits = WireLimits::default();
    // Cohorts 0..3 are the three groups of the first reply, 3..6 of the second.
    let context = |i: usize| PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [i as u8 + 1; 64],
        source_slot: 0,
        output_row_offset: 4,
    };
    let activations: Vec<Vec<Vec<u16>>> = (0..6u16)
        .map(|g| {
            (0..2u16)
                .map(|i| vec![0x3f80 + i, 0x8000, 0x4300 - 32 * g - i])
                .collect()
        })
        .collect();
    type Claims = (Vec<Vec<u16>>, Vec<Vec<i32>>);
    let honest: Vec<Claims> = activations
        .iter()
        .map(|cohort| {
            cohort
                .iter()
                .map(|x| {
                    let c = Bf16ProjectionContractions::from_operands(&w, x).unwrap();
                    (c.output_bits.clone(), c.diagonals().unwrap())
                })
                .unzip()
        })
        .collect();
    fn cohorts<'a>(
        order: &[usize],
        context: &dyn Fn(usize) -> PublicProjectionContext,
        activations: &'a [Vec<Vec<u16>>],
        claims: &'a [Claims],
    ) -> Vec<ReplyCohort<'a>> {
        order
            .iter()
            .map(|&g| ReplyCohort {
                context: context(g),
                activations: &activations[g],
                outputs: &claims[g].0,
                diagonals: &claims[g].1,
            })
            .collect()
    }
    // The verifier's view: no served word, only diagonals.
    fn opened<'a>(
        order: &[usize],
        context: &dyn Fn(usize) -> PublicProjectionContext,
        activations: &'a [Vec<Vec<u16>>],
        diagonals: &'a [Vec<Vec<i32>>],
    ) -> Vec<ReplyClaims<'a>> {
        order
            .iter()
            .map(|&g| ReplyClaims {
                context: context(g),
                activations: &activations[g],
                diagonals: &diagonals[g],
            })
            .collect()
    }
    let diagonals =
        |claims: &[Claims]| -> Vec<Vec<Vec<i32>>> { claims.iter().map(|c| c.1.clone()).collect() };
    let prove = |order: &[usize], replies: usize, claims: &[Claims]| {
        anchor
            .prove_session_opening(
                &cohorts(order, &context, &activations, claims),
                replies,
                &oboro_cuda::CpuReferenceGpuBackend,
                packed.as_flattened(),
                &tree,
                &columns.as_slice(),
                vec![vec![[20; 64]; 8]],
                &limits,
                || {},
            )
            .map(|(_, opening)| opening)
            .map_err(Box::new)
    };
    let verify = |order: &[usize], replies: usize, claims: &[Claims], opening: &[u8]| {
        anchor
            .verify_session_opening(
                &opened(order, &context, &activations, &diagonals(claims)),
                replies,
                opening,
                &limits,
            )
            .map_err(Box::new)
    };
    let all: Vec<usize> = (0..6).collect();
    let session = prove(&all, 2, &honest).unwrap();
    let served: Vec<_> = honest.iter().map(|c| c.0.clone()).collect();
    assert_eq!(verify(&all, 2, &honest, &session).unwrap(), served);
    assert_eq!(&session[..8], b"OBPO\x02\0\0\0");

    // Ordering violation: the challenges of the first reply's own opening were
    // fixed before the second reply's claims existed.
    let early = prove(&all[..3], 1, &honest).unwrap();
    verify(&all[..3], 1, &honest, &early).unwrap();
    assert_eq!(early[4], 1);
    let mut relabelled = early.clone();
    relabelled[4] = 2;
    for opening in [&early, &relabelled] {
        assert!(verify(&all, 2, &honest, opening).is_err());
    }
    assert!(verify(&all[..3], 1, &honest, &relabelled).is_err());

    // The session opening opens neither reply alone, in either frame version.
    let mut single = session.clone();
    single[4] = 1;
    for opening in [&session, &single] {
        assert!(verify(&all[..3], 1, &honest, opening).is_err());
        assert!(verify(&all[3..], 1, &honest, opening).is_err());
    }
    // The batch regime and the number of replies are bound, not only the cohorts:
    // the same six cohorts as one reply or as three replies are other statements.
    assert!(verify(&all, 1, &honest, &single).is_err());
    assert!(verify(&all, 3, &honest, &session).is_err());
    let one = prove(&all, 1, &honest).unwrap();
    verify(&all, 1, &honest, &one).unwrap();
    let mut two = one.clone();
    two[4] = 2;
    for opening in [&one, &two] {
        assert!(verify(&all, 2, &honest, opening).is_err());
    }
    // Replies exchanged, each still complete and in its own order.
    assert!(verify(&[3, 4, 5, 0, 1, 2], 2, &honest, &session).is_err());
    // A cohort moved across the boundary between the replies.
    assert!(verify(&[0, 1, 3, 2, 4, 5], 2, &honest, &session).is_err());

    // Forged witness: move 128 from the first reply to the second and compensate
    // in the next diagonal. Every served word still rounds correctly, and equal
    // position coefficients across replies would cancel the two changes.
    let mut moved = honest.clone();
    moved[0].1[0][0] += 128;
    moved[0].1[0][1] -= 1;
    moved[5].1[1][0] -= 128;
    moved[5].1[1][1] += 1;
    assert!(verify(&all, 2, &moved, &session).is_err());
    assert!(prove(&all, 2, &moved).is_err());
    // The prover refuses a changed served word in the second reply.
    let mut served = honest.clone();
    served[4].0[1][2] ^= 1;
    assert!(prove(&all, 2, &served).is_err());

    // Bounds: one to five replies, each with one to 32 cohorts.
    assert_eq!((MAX_SESSION_REPLIES, MAX_REPLY_COHORTS), (5, 32));
    assert!(prove(&all, 0, &honest).is_err());
    assert!(prove(&all[..5], 6, &honest).is_err());
    assert!(prove(&all[..1], 2, &honest).is_err());
    assert!(prove(&[0; 33], 1, &honest).is_err());
    assert!(verify(&[0; 65], 2, &honest, &session).is_err());
    for at in [0, 4, 8, 16, session.len() - 1] {
        let mut bad = session.clone();
        bad[at] ^= 1;
        assert!(verify(&all, 2, &honest, &bad).is_err());
    }
    // The session is charged each tile once, at the per-tile bound of one cohort.
    assert_eq!(
        anchor.reply_interactive_error(5 * 1023).unwrap(),
        anchor.joint_interactive_error(32).unwrap()
    );

    // The largest session: five 512 + 512 replies, 5,115 positions in 160 cohorts.
    let sizes: Vec<u16> = (0..160)
        .map(|g| if g % 32 == 31 { 31 } else { 32 })
        .collect();
    let activations: Vec<Vec<Vec<u16>>> = sizes
        .iter()
        .enumerate()
        .map(|(g, &n)| {
            (0..n)
                .map(|i| vec![0x3f80 + i, 0x8000 + g as u16, 0x4300 - i])
                .collect()
        })
        .collect();
    let honest: Vec<Claims> = activations
        .iter()
        .map(|cohort| {
            cohort
                .iter()
                .map(|x| {
                    let c = Bf16ProjectionContractions::from_operands(&w, x).unwrap();
                    (c.output_bits.clone(), c.diagonals().unwrap())
                })
                .unzip()
        })
        .collect();
    let all: Vec<usize> = (0..160).collect();
    let (_, full) = anchor
        .prove_session_opening(
            &cohorts(&all, &context, &activations, &honest),
            5,
            &oboro_cuda::CpuReferenceGpuBackend,
            packed.as_flattened(),
            &tree,
            &columns.as_slice(),
            vec![vec![[20; 64]; 8]],
            &limits,
            || {},
        )
        .unwrap();
    let mut truth = diagonals(&honest);
    anchor
        .verify_session_opening(
            &opened(&all, &context, &activations, &truth),
            5,
            &full,
            &limits,
        )
        .unwrap();
    // The last position of the last reply is bound like the first.
    truth[159][30][0] += 128;
    truth[159][30][1] -= 1;
    let forged = opened(&all, &context, &activations, &truth);
    assert!(anchor
        .verify_session_opening(&forged, 5, &full, &limits)
        .is_err());
}
