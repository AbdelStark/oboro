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

/// Both OBPC frames of the cohort's claims, written out bit by bit: the packed v3
/// and the raw v1. On this two-row fixture (`n = 2`), Raw fixed-width is the
/// canonical OBPC v3 mode for every nonzero column (and tag 0 for all-zero).
/// No served word and no context travel: the verifier derives each word from its
/// diagonals, and the opening absorbs the context beside the frame's digest.
fn frames(diags: [&[i32]; 2]) -> [Vec<u8>; 2] {
    let rows = Y[0].len();
    let (mut packed, mut raw) = (Vec::new(), Vec::new());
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
    [(3, packed), (1, raw)].map(|(version, payload)| {
        let mut frame = b"OBPC".to_vec();
        frame.extend([version, 0, 0, 0]);
        frame.extend((payload.len() as u64).to_le_bytes());
        frame.extend(payload);
        frame
    })
}

/// The cohort's one canonical frame: v3 when that is shorter than v1, else v1.
fn frame(diags: [&[i32]; 2]) -> Vec<u8> {
    let [packed, raw] = frames(diags);
    if packed.len() < raw.len() {
        packed
    } else {
        raw
    }
}

/// SHA-512 over a length and the SHA-512 of each of four runs of bytes.
fn run_tree(length: u64, runs: [&[u8]; 4]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPC-frame-v4");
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

fn claims(diags: [&[i32]; 2]) -> [u8; 64] {
    frame_digest(&frame(diags))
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
    let st = claims([&D0, &D1]);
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
    assert_eq!(hex(&st), "113c122c4e0cbab335ff39c6cf600c9df6f606cfa248f57453bd2001134a88b5fe1334d3886a6ec6e8e4d8e6777848ab5378a489dee73d625203dc0010c76ac4");
    assert_eq!(hex(&r.to_le_bytes()), "704f636646a95e371f631b2161f990795e3c23214a47927c6c290e0f96dcc545bc7c8800ed69e80ca8ae613e59a8221a3e89ec47d8072e50ef621324f6d09421");
    assert_eq!(hex(&z.to_le_bytes()), "b6d7aa5caf3e9c168a99c648260d96733173962fb3c33b0da343961fe4a58802ee97c40573e7696155bfdd60f352e9665e470300e21c9710c7bef909a72aba0c");
    assert_eq!(hex(&lambda.to_le_bytes()), "081f2304200d3f7a1c19783fab36045cd2684d004d6937034aeed504339f086e63774f266312653455864741d6e4cf11b866f85b726f2e2056cec964c036f045");
    assert_eq!(hex(&sha512(&frame)), "b91dd5bc0547dfffd95264c371a2d1a2cf1496bc6099313c7f15bf679593b87d639267dcf1e61e89c6cd1c5e16304dea07a321beda8922b5767250d9ca183e4d");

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
        // would cancel the forged polynomials. The prover opens the weights, not
        // its claims, so it issues the forged receipt; the verifier's fold of the
        // claims refuses it.
        let mut misplaced = diags.clone();
        misplaced[0][0] += 128;
        misplaced[0][1] -= 1;
        misplaced[1][0] -= 128;
        misplaced[1][1] += 1;
        let forged = prove(&misplaced, &outputs).unwrap();
        assert!(verify(&inputs, &forged).is_err());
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
        let forged = prove(&shifted, &served).unwrap();
        assert!(verify(&inputs, &forged).is_err());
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
    let changed_st = claims([&changed, &D1]);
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

    let [canonical, raw] = frames([&D0, &D1]);
    assert!(canonical.len() < raw.len() && canonical == frame([&D0, &D1]));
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
    // The rule this digest replaced: OBPC v2 under domain v3, and OBPC v3 under domain v3.
    let legacy_v2_domain_v3 = {
        let mut f = canonical.clone();
        f[4] = 2;
        let mut h = Sha512::new();
        h.update(b"OBORO-OBPC-frame-v3");
        h.update(&(f.len() as u64).to_le_bytes());
        for run in runs(&f, f.len() / 4) {
            h.update(&sha512(run));
        }
        h.finalize()
    };
    let v3_under_legacy_domain_v3 = {
        let mut h = Sha512::new();
        h.update(b"OBORO-OBPC-frame-v3");
        h.update(&n.to_le_bytes());
        for run in [a, b, c, d] {
            h.update(&sha512(run));
        }
        h.finalize()
    };
    // The earlier rule: the frame carried the context digest ahead of the diagonals, under domain v2.
    let with_context = {
        let mut f = canonical[..16].to_vec();
        f[4] = 2;
        f[8..16].copy_from_slice(&((canonical.len() - 16 + 64) as u64).to_le_bytes());
        f.extend(ctx);
        f.extend(&canonical[16..]);
        let mut h = Sha512::new();
        h.update(b"OBORO-OBPC-frame-v2");
        h.update(&(f.len() as u64).to_le_bytes());
        for run in runs(&f, f.len() / 4) {
            h.update(&sha512(run));
        }
        h.finalize()
    };
    let forged = [
        (
            "the legacy OBPC v2 frame under domain v3",
            legacy_v2_domain_v3,
        ),
        (
            "the OBPC v3 frame under legacy domain v3",
            v3_under_legacy_domain_v3,
        ),
        ("the frame that carried its context", with_context),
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
    use oboro::public_bf16_projection::{PublicProjectionContext, ReplyClaims};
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
    // Both parties' view: no served word, only diagonals.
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
        let claimed = diagonals(claims);
        anchor
            .prove_reply_opening(
                &opened(order, &context, &activations, &claimed),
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
            .read_cohort_claims(&activations[g], bytes, &limits)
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
        .all(|(c, x)| { c[4] == 3 && c.len() < anchor.joint_receipt_prefix_bytes(x).unwrap() }));
    verify(&all, &decoded, &opening).unwrap();
    // Any changed value bit in a diagonal block fails decoding or the opening.
    for at in 17..compressed[0].len() {
        let mut forged = compressed[0].clone();
        forged[at] ^= 1;
        if let Ok(changed) = decode(0, &forged) {
            decoded[0] = changed;
            assert!(verify(&all, &decoded, &opening).is_err(), "byte {at}");
        }
    }
    let first_tag = 16;
    // Reserved tag 129, legacy OBPC v2 header version 2, unsupported version 4, nonzero reserved byte 7.
    for (offset, value) in [(first_tag, 129), (4, 2), (4, 4), (7, 1)] {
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
    let truth_claims = diagonals(&honest);
    for fault in 0..3 {
        assert!(anchor
            .prove_reply_opening(
                &opened(&all[..1], &context, &activations, &truth_claims),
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

    // The verifier parses each cohort's frame under that cohort's own layout.
    let read: Vec<_> = (0..32)
        .map(|g| {
            anchor
                .read_cohort_claims(&activations[g], &frames[g], &limits)
                .unwrap()
        })
        .collect();
    assert_eq!(read, truth);
    verify(&all, &read, &opening).unwrap();
    // A frame names no context. Moved to another cohort of the same layout it
    // parses, and the opening, which absorbed each cohort's own context and
    // frame, refuses the claims it then carries.
    let mut moved = 0;
    for (g, h) in (0..32).flat_map(|g| (0..32).map(move |h| (g, h))) {
        if g == h || frames[g] == frames[h] {
            continue;
        }
        if moved == 4 {
            break;
        }
        if let Ok(claims) = anchor.read_cohort_claims(&activations[h], &frames[g], &limits) {
            let mut forged = read.clone();
            forged[h] = claims;
            assert!(verify(&all, &forged, &opening).is_err(), "frame {g} as {h}");
            moved += 1;
        }
    }
    assert!(moved > 0, "no two cohorts share a layout");
    let mut long = frames[3].clone();
    long.push(0);
    let size = (long.len() - 16) as u64;
    long[8..16].copy_from_slice(&size.to_le_bytes());
    assert!(anchor
        .read_cohort_claims(&activations[3], &long, &limits)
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
    // The prover opens the weights, not its claims, so it issues the honest opening
    // for the forged claims too. The verifier folds the claims and refuses it.
    let (_, forged) = prove(&all, &moved).unwrap();
    assert!(verify(&all, &diagonals(&moved), &forged).is_err());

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
    let mut spliced = b"OBPO\x04\0\0\0".to_vec();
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
        PublicProjectionContext, ReplyClaims, MAX_REPLY_COHORTS, MAX_SESSION_REPLIES,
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
    // Both parties' view: no served word, only diagonals.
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
        let claimed = diagonals(claims);
        anchor
            .prove_session_opening(
                &opened(order, &context, &activations, &claimed),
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
    assert_eq!(&session[..8], b"OBPO\x05\0\0\0");

    // Ordering violation: the challenges of the first reply's own opening were
    // fixed before the second reply's claims existed.
    let early = prove(&all[..3], 1, &honest).unwrap();
    verify(&all[..3], 1, &honest, &early).unwrap();
    assert_eq!(early[4], 4);
    let mut relabelled = early.clone();
    relabelled[4] = 5;
    for opening in [&early, &relabelled] {
        assert!(verify(&all, 2, &honest, opening).is_err());
    }
    assert!(verify(&all[..3], 1, &honest, &relabelled).is_err());

    // The session opening opens neither reply alone, in either frame version.
    let mut single = session.clone();
    single[4] = 4;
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
    two[4] = 5;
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
    // The prover's opening of the forged claims opens the weights, and the
    // verifier's fold of those claims refuses it.
    let forged = prove(&all, 2, &moved).unwrap();
    assert!(verify(&all, 2, &moved, &forged).is_err());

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
    let honest_claims = diagonals(&honest);
    let (_, full) = anchor
        .prove_session_opening(
            &opened(&all, &context, &activations, &honest_claims),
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

/// A whole-reply receipt carries no projection inputs. The verifier derives each
/// position's input by replay, reads that position's diagonals under it, and binds it
/// in the opening; Key and Value take the Query input and Up the Gate input. Claims
/// issued over any other input are refused, by the frame's extent or by the opening.
#[test]
#[cfg(feature = "proving")]
fn nc_derived_inputs_refuse_claims_issued_over_another_input() {
    use oboro::public_bf16_model::{activation_member, PROJECTION_COUNT};
    use oboro::public_bf16_projection::{PublicProjectionContext, ReplyClaims};
    use oboro_ir::native_fp::Bf16ProjectionContractions;
    for layer in 0..32 {
        let q = 7 * layer;
        let read: Vec<_> = (q..q + 7).map(|s| activation_member(s).unwrap()).collect();
        assert_eq!(read, [q, q, q, q + 3, q + 4, q + 4, q + 6]);
    }
    assert_eq!(activation_member(PROJECTION_COUNT - 1).unwrap(), 224);
    assert!(activation_member(PROJECTION_COUNT).is_err());

    let (w, packed, columns, tree, anchor) = identity_tile();
    let limits = WireLimits::default();
    let context = PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [1; 64],
        source_slot: 1,
        output_row_offset: 4,
    };
    // The derived input of a 32-position group, and another one word away from it.
    let derived: Vec<Vec<u16>> = (0..32u16)
        .map(|i| vec![0x3f80 + i, 0x8000, 0x4300 - i])
        .collect();
    let mut other = derived.clone();
    other[7][1] = 0x3f80;
    // A wider digit grid at one position: its frame cannot share the derived extent.
    let mut wider = derived.clone();
    wider[3][1] = 0x0081;
    let diagonals = |x: &[Vec<u16>]| -> Vec<Vec<i32>> {
        x.iter()
            .map(|x| {
                Bf16ProjectionContractions::from_operands(&w, x)
                    .unwrap()
                    .diagonals()
                    .unwrap()
            })
            .collect()
    };
    fn one<'a>(
        context: PublicProjectionContext,
        activations: &'a [Vec<u16>],
        diagonals: &'a [Vec<i32>],
    ) -> [ReplyClaims<'a>; 1] {
        [ReplyClaims {
            context,
            activations,
            diagonals,
        }]
    }
    let open = |x: &[Vec<u16>], d: &[Vec<i32>]| {
        anchor
            .prove_reply_opening(
                &one(context, x, d),
                &oboro_cuda::CpuReferenceGpuBackend,
                packed.as_flattened(),
                &tree,
                &columns.as_slice(),
                vec![vec![[20; 64]; 8]],
                &limits,
                || {},
            )
            .unwrap()
            .1
    };
    let verify = |x: &[Vec<u16>], d: &[Vec<i32>], opening: &[u8]| {
        anchor
            .verify_reply_opening(&one(context, x, d), opening, &limits)
            .ok()
    };
    // The verifier's replay: each position under its own derived input, in order.
    let replay = |frame: &[u8], x: &[Vec<u16>]| -> Option<Vec<Vec<u16>>> {
        let mut reader = anchor.claims_reader(frame, &limits).ok()?;
        let words = x
            .iter()
            .map(|x| anchor.read_position(&mut reader, x, &limits).ok())
            .collect::<Option<Vec<_>>>()?;
        anchor.finish_claims(reader).ok()?;
        Some(words)
    };
    let frame = |x: &[Vec<u16>], d: &[Vec<i32>]| anchor.claims_frame(x, d, &limits).unwrap().0;

    let honest = diagonals(&derived);
    let served = verify(&derived, &honest, &open(&derived, &honest)).unwrap();
    assert_eq!(
        replay(&frame(&derived, &honest), &derived).unwrap(),
        served[0]
    );
    // A position short or one too many.
    assert!(replay(&frame(&derived, &honest), &derived[..31]).is_none());
    let longer = [derived.as_slice(), &derived[..1]].concat();
    assert!(replay(&frame(&derived, &honest), &longer).is_none());

    // Claims over another input of the same extent read, but its opening is refused.
    let claimed = diagonals(&other);
    let forged = open(&other, &claimed);
    assert!(verify(&other, &claimed, &forged).is_some());
    assert!(replay(&frame(&other, &claimed), &derived).is_some());
    let read = anchor
        .read_cohort_claims(&derived, &frame(&other, &claimed), &limits)
        .unwrap();
    assert!(verify(&derived, &read, &forged).is_none());
    assert!(verify(&derived, &honest, &forged).is_none());
    // Claims over a wider grid do not even fit the derived input's frame.
    let wide = diagonals(&wider);
    assert!(replay(&frame(&wider, &wide), &derived).is_none());
    assert!(verify(&derived, &honest, &open(&wider, &wide)).is_none());
}

/// An adversary can shift a reported diagonal or pair sum by `M31_PRIME`,
/// producing an `i32` with the exact same `M31` residue so the `Ext16M31`
/// recursive PCS opening genuinely verifies against the real registered weights.
/// Every public verifier entry point must reject the out-of-range alias.
#[test]
fn nc_bf16_modular_alias_forged_opening_rejected() {
    use oboro::public_bf16_projection::{PublicProjectionContext, ReplyClaims};
    use oboro_core::M31_PRIME;
    use oboro_ir::native_fp::{Bf16ProjectionContractions, NativeFpError};

    let (anchor, tree, columns, packed) = design_tile();
    let limits = WireLimits::default();
    let authorization = PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 2,
        output_row_offset: 0,
    };
    let inputs = X.map(Vec::from);
    let ctx = context(&anchor);

    // Exact diagonal span boundary for K = 4: B = 2 * 4 * 127^2 = 129,032.
    let bound = 2 * anchor.k as i32 * 127 * 127;
    let x0_grid = Bf16DigitGrid::from_words(&X[0]).unwrap();
    for edge in [bound, -bound] {
        assert!(Bf16ProjectionContractions::diagonal_outputs(
            anchor.weight_grid,
            x0_grid,
            anchor.k,
            anchor.rows,
            &[edge, 0, 0, 0],
        )
        .is_ok());
    }
    for over in [bound + 1, -(bound + 1)] {
        assert_eq!(
            Bf16ProjectionContractions::diagonal_outputs(
                anchor.weight_grid,
                x0_grid,
                anchor.k,
                anchor.rows,
                &[over, 0, 0, 0],
            ),
            Err(NativeFpError::Bound)
        );
    }

    // Shift D0[0] = 5 by -M31_PRIME = -2,147,483,647 -> -2,147,483,642 (fits in i32,
    // identical M31 residue!).
    let mut aliased_d0 = D0;
    aliased_d0[0] = D0[0] - M31_PRIME as i32;
    assert_eq!(
        M31::from_i64(i64::from(aliased_d0[0])),
        M31::from_i64(i64::from(D0[0]))
    );

    // 1. Fresh valid-PCS OBPR v2 receipt carrying the aliased diagonal.
    let st_alias = claims([&aliased_d0, &D1]);
    let (mut tr, r, z, lambda) = challenges(&tree.root(), &ctx, &st_alias);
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
    let v_alias = eq[0] * (evaluate(&aliased_d0[..2], z) + lambda * evaluate(&D1[..3], z))
        + eq[1] * (evaluate(&aliased_d0[2..], z) + lambda * evaluate(&D1[3..], z));
    let direct = folded
        .iter()
        .zip(&col_weights)
        .fold(F::ZERO, |s, (&f, &c)| s + f * c);
    assert_eq!(direct, v_alias, "M31 alias preserves the Ext16M31 claim");
    let claim = PublicRecursiveClaim {
        levels: &anchor.levels,
        source_ids: &anchor.source_ids,
        source_kind: oboro_pcs::interlevel::SourceKind::M31,
        root: anchor.root,
        row_weights: &[F::ONE, z],
        running_weights: &col_weights,
        value: v_alias,
    };
    let proof = claim
        .open(&mut tr, &folded, &tree, &columns, vec![vec![[20; 64]; 8]])
        .unwrap();
    // Prove the PCS opening itself is algebraically valid for the aliased claim.
    let (mut pcs_replay, _, _, _) = challenges(&anchor.root, &ctx, &st_alias);
    claim.verify(&mut pcs_replay, &proof).unwrap();

    let mut payload = ctx.to_vec();
    payload.extend(signed(&aliased_d0));
    payload.extend(signed(&D1));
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
    let mut forged_obpr2 = b"OBPR\x02\x00\x00\x00".to_vec();
    forged_obpr2.extend((payload.len() as u64).to_le_bytes());
    forged_obpr2.extend(payload);
    assert!(anchor
        .verify_joint_receipt(&authorization, &inputs, &forged_obpr2, &limits)
        .is_err());

    // 2. Fresh valid-PCS OBPO v1 and OBPO v2 openings carrying the aliased diagonal.
    let open_reply = |replies: usize| {
        let mut tr = Transcript512::new(b"OBORO-public-bf16-reply-diagonal-ext16-v2");
        let flags =
            RegimeFlags::from_bits_checked(if replies > 1 { RegimeFlags::B_SYNC } else { 0 })
                .unwrap();
        tr.absorb_wire_header(
            &ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode(),
        )
        .unwrap();
        tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)
            .unwrap();
        tr.absorb_u64(b"reply-cohorts", replies as u64).unwrap();
        if replies > 1 {
            tr.absorb_u64(b"session-replies", replies as u64).unwrap();
        }
        for _ in 0..replies {
            tr.absorb_digest(b"joint-context", &ctx).unwrap();
            tr.absorb_digest(b"joint-claims", &st_alias).unwrap();
        }
        let r: F = tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"low-output-coordinate")
            .unwrap();
        let z: F = tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"joint-digit-point")
            .unwrap();
        let mut lambdas = vec![F::ONE];
        for _ in 1..2 * replies {
            lambdas.push(
                tr.squeeze_ext(ChallengePhase::Sumcheck, b"position-coefficient")
                    .unwrap(),
            );
        }
        let eq = [F::ONE - r, r];
        let mut x_acc = [F::ZERO; 4];
        let mut value = F::ZERO;
        for c in 0..replies {
            let l0 = lambdas[2 * c];
            let l1 = lambdas[2 * c + 1];
            x_acc[0] += l0 + l1 * F::from_i64(2) * z;
            x_acc[1] += l0;
            x_acc[2] += l1;
            x_acc[3] += l0 - F::from_i64(2) * l1;
            value += eq[0] * (l0 * evaluate(&aliased_d0[..2], z) + l1 * evaluate(&D1[..3], z))
                + eq[1] * (l0 * evaluate(&aliased_d0[2..], z) + l1 * evaluate(&D1[3..], z));
        }
        let col_weights: Vec<F> = eq
            .iter()
            .flat_map(|&e| x_acc.iter().map(move |&v| e * v))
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
            value,
        };
        let proof = claim
            .open(&mut tr, &folded, &tree, &columns, vec![vec![[20; 64]; 8]])
            .unwrap();
        let body = proof
            .encode_compact(
                &anchor.levels,
                &anchor.source_ids,
                claim.source_kind,
                Some(anchor.compact_l0_layout().unwrap()),
                &limits,
            )
            .unwrap();
        let mut obpo = vec![b'O', b'B', b'P', b'O', 4 + u8::from(replies > 1), 0, 0, 0];
        obpo.extend((body.len() as u64).to_le_bytes());
        obpo.extend(body);
        obpo
    };
    let alias_diags = [aliased_d0.to_vec(), D1.to_vec()];
    let one = [ReplyClaims {
        context: authorization,
        activations: &inputs,
        diagonals: &alias_diags,
    }];
    assert!(anchor
        .verify_reply_opening(&one, &open_reply(1), &limits)
        .is_err());
    let two = [
        ReplyClaims {
            context: authorization,
            activations: &inputs,
            diagonals: &alias_diags,
        },
        ReplyClaims {
            context: authorization,
            activations: &inputs,
            diagonals: &alias_diags,
        },
    ];
    assert!(anchor
        .verify_session_opening(&two, 2, &open_reply(2), &limits)
        .is_err());

    // ClaimsReader::read_position must also reject the aliased OBPC frame.
    let alias_frame = frame([&aliased_d0, &D1]);
    let mut reader = anchor.claims_reader(&alias_frame, &limits).unwrap();
    assert!(anchor
        .read_position(&mut reader, &inputs[0], &limits)
        .is_err());

    // 3. Fresh valid-PCS OBPR v1 receipt carrying an M31-aliased pair sum.
    let descriptor = anchor.encode(&limits).unwrap();
    let mut tag = Sha512::new();
    tag.update(b"OBORO-public-projection-registry-request-v1");
    tag.update(&authorization.registry_sha512);
    tag.update(&authorization.request_sha512);
    tag.update(&authorization.source_slot.to_le_bytes());
    tag.update(&authorization.output_row_offset.to_le_bytes());
    tag.update(&sha512(&descriptor[16..]));
    tag.update(&sha512(&words(&X[0])));
    let binding = tag.finalize();
    let mut tr1 = Transcript512::new(b"OBORO-public-bf16-digit-projection-ext16-v2");
    tr1.absorb_wire_header(
        &ObroHeader::new(
            ArithmeticProfile::ExactCqis16M31Td,
            RegimeFlags::from_bits_checked(0).unwrap(),
            0,
        )
        .encode(),
    )
    .unwrap();
    tr1.absorb_digest(b"registered-projection-request", &binding)
        .unwrap();
    tr1.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)
        .unwrap();
    tr1.absorb_digest(b"raw-bf16-checkpoint-tensor", &anchor.raw_sha512)
        .unwrap();
    tr1.absorb_u64(b"outputs", anchor.rows as u64).unwrap();
    tr1.absorb_u64(b"input-width", anchor.k as u64).unwrap();
    tr1.absorb_u64(b"low-output-bits", u64::from(anchor.low_output_bits))
        .unwrap();
    for grid in [anchor.weight_grid, x0_grid] {
        tr1.absorb_bytes(b"grid-binary-exponent", &grid.exponent().to_le_bytes())
            .unwrap();
        tr1.absorb_u64(b"grid-radix-128-digits", grid.len() as u64)
            .unwrap();
    }
    tr1.absorb_u64(b"pcs-level-count", anchor.levels.len() as u64)
        .unwrap();
    for (l, id) in anchor.levels.iter().zip(&anchor.source_ids) {
        tr1.absorb_bytes(b"source-id", &id.to_le_bytes()).unwrap();
        tr1.absorb_bytes(b"level", &[l.level]).unwrap();
        tr1.absorb_u64(b"log-rows", u64::from(l.log_rows)).unwrap();
        tr1.absorb_u64(b"log-cols", u64::from(l.log_cols)).unwrap();
        tr1.absorb_u64(b"blowup-bits", u64::from(l.blowup_bits))
            .unwrap();
        tr1.absorb_u64(b"queries", l.q_queries as u64).unwrap();
        tr1.absorb_u64(b"cap-depth", u64::from(l.cap_depth))
            .unwrap();
    }
    tr1.absorb_digest(b"activation-bf16-le16", &sha512(&words(&X[0])))
        .unwrap();
    tr1.absorb_digest(b"output-bf16-le16", &sha512(&words(&Y[0])))
        .unwrap();
    tr1.absorb_digest(b"digit-pair-sums-le32", &sha512(&signed(&aliased_d0)))
        .unwrap();
    let r1: F = tr1
        .squeeze_ext(ChallengePhase::Sumcheck, b"low-output-coordinate")
        .unwrap();
    let z1: F = tr1
        .squeeze_ext(ChallengePhase::Sumcheck, b"weight-digit-point")
        .unwrap();
    let _t1: F = tr1
        .squeeze_ext(ChallengePhase::Sumcheck, b"activation-digit-point")
        .unwrap();
    let eq1 = [F::ONE - r1, r1];
    let x1_vec = [F::ONE, F::ONE, F::ZERO, F::ONE];
    let cols1: Vec<F> = eq1
        .iter()
        .flat_map(|&e| x1_vec.iter().map(move |&v| e * v))
        .collect();
    let folded1: [F; 8] =
        std::array::from_fn(|i| F::from_i64(packed[0][i]) + z1 * F::from_i64(packed[1][i]));
    let v1 = eq1[0] * evaluate(&aliased_d0[..2], z1) + eq1[1] * evaluate(&aliased_d0[2..], z1);
    let claim1 = PublicRecursiveClaim {
        levels: &anchor.levels,
        source_ids: &anchor.source_ids,
        source_kind: oboro_pcs::interlevel::SourceKind::M31,
        root: anchor.root,
        row_weights: &[F::ONE, z1],
        running_weights: &cols1,
        value: v1,
    };
    let proof1 = claim1
        .open(&mut tr1, &folded1, &tree, &columns, vec![vec![[20; 64]; 8]])
        .unwrap();
    let pcs1 = proof1
        .encode(
            &anchor.levels,
            &anchor.source_ids,
            claim1.source_kind,
            &limits,
        )
        .unwrap();
    let mut obpr1_payload = binding.to_vec();
    obpr1_payload.extend(words(&Y[0]));
    obpr1_payload.extend(signed(&aliased_d0));
    obpr1_payload.extend(pcs1);
    let mut forged_obpr1 = b"OBPR\x01\x00\x00\x00".to_vec();
    forged_obpr1.extend((obpr1_payload.len() as u64).to_le_bytes());
    forged_obpr1.extend(obpr1_payload);
    assert!(anchor
        .verify_receipt(&authorization, &X[0], &forged_obpr1, &limits)
        .is_err());
}

/// OBPC v3 canonicality, legacy v2 rejection, `ClaimsReader` bounds, and malformed diagonal shapes.
#[test]
fn nc_obpc_v3_canonicality_reader_limits_and_malformed_diagonals_rejected() {
    use oboro::public_bf16_projection::{PublicProjectionContext, ReplyClaims};

    let (anchor, tree, columns, packed) = design_tile();
    let limits = WireLimits::default();
    let inputs = X.map(Vec::from);
    let [canonical, raw] = frames([&D0, &D1]);
    assert!(canonical.len() < raw.len());

    let wrap = |version: u8, payload: &[u8]| -> Vec<u8> {
        let mut out = vec![b'O', b'B', b'P', b'C', version, 0, 0, 0];
        out.extend((payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };
    let replay_reader =
        |bytes: &[u8], xs: &[Vec<u16>], lim: &WireLimits| -> Result<(), Box<oboro::OboroError>> {
            let mut reader = anchor.claims_reader(bytes, lim).map_err(Box::new)?;
            for x in xs {
                anchor
                    .read_position(&mut reader, x, lim)
                    .map_err(Box::new)?;
            }
            anchor.finish_claims(reader).map_err(Box::new)
        };

    // 0. Legacy OBPC v2 frame must be rejected fail-closed on both read_cohort_claims and claims_reader.
    let legacy_v2 = wrap(2, &canonical[16..]);
    assert!(matches!(
        anchor.read_cohort_claims(&inputs, &legacy_v2, &limits),
        Err(oboro::OboroError::Wire(
            oboro_core::WireError::UnsupportedVersion { version: 2 }
        ))
    ));
    assert!(matches!(
        anchor.claims_reader(&legacy_v2, &limits),
        Err(oboro::OboroError::Wire(
            oboro_core::WireError::UnsupportedVersion { version: 2 }
        ))
    ));

    // 1. Non-canonical OBPC v1 frame (when v3 is shorter) parses cleanly and its
    //    decoded diagonals normalize to the canonical opening digest.
    assert_eq!(
        anchor.read_cohort_claims(&inputs, &raw, &limits).unwrap(),
        vec![D0.to_vec(), D1.to_vec()]
    );
    replay_reader(&raw, &inputs, &limits).unwrap();

    // 2. Non-minimal bit width on a nonzero column: D0 col 0 has zigzag [10, 2] (4 bits).
    //    Encoding it with width = 5 (still strictly shorter than raw) must fail.
    let mut nonminimal_payload = Vec::new();
    // Position 0, col 0: width 5, zigzag [10, 2] -> 10 | (2 << 5) = 74 = 0x004a (2 bytes).
    nonminimal_payload.extend([5, 0x4a, 0x00]);
    // Position 0, col 1: exact (width 2, [2, 0] -> 0x02).
    nonminimal_payload.extend([2, 0x02]);
    // Position 1: copy exact encoded columns from canonical[20..].
    nonminimal_payload.extend_from_slice(&canonical[20..]);
    let nonminimal = wrap(3, &nonminimal_payload);
    assert!(nonminimal.len() < raw.len());
    assert!(anchor
        .read_cohort_claims(&inputs, &nonminimal, &limits)
        .is_err());
    assert!(replay_reader(&nonminimal, &inputs, &limits).is_err());

    // 3. Non-minimal bit width on an all-zero column: position 1, col 2 is [0, 0].
    //    Encoding it as width = 1 with one zero byte instead of tag = 0 must fail.
    let mut zero_col_payload = canonical[16..].to_vec();
    assert_eq!(zero_col_payload[8], 0);
    zero_col_payload[8] = 1;
    zero_col_payload.push(0);
    let nonminimal_zero = wrap(3, &zero_col_payload);
    assert!(nonminimal_zero.len() < raw.len());
    assert!(anchor
        .read_cohort_claims(&inputs, &nonminimal_zero, &limits)
        .is_err());
    assert!(replay_reader(&nonminimal_zero, &inputs, &limits).is_err());

    // 4. Non-zero trailing padding bit in a packed column whose bit length is not
    //    a multiple of 8: pos0 col 1 has rows=2, bits=2 -> 4 bits used, top 4 bits must be 0.
    let mut bad_pad = canonical.clone();
    assert_eq!((bad_pad[18], bad_pad[19]), (2, 0x02));
    bad_pad[19] |= 0x80;
    assert!(anchor
        .read_cohort_claims(&inputs, &bad_pad, &limits)
        .is_err());
    assert!(replay_reader(&bad_pad, &inputs, &limits).is_err());

    // 5. Non-shortening OBPC v3 frame (v3.len() >= raw.len()): inflate all 5 columns
    //    with huge values so v3 needs 1+8=9 bytes per column (45B > 40B raw), and
    //    verify OBPC v3 is rejected even when every column is individually canonical!
    let huge0 = [1 << 29, 1 << 29, 1 << 29, 1 << 29];
    let huge1 = [1 << 29; 6];
    let [huge_v3, huge_v1] = frames([&huge0, &huge1]);
    assert!(huge_v3.len() >= huge_v1.len());
    assert!(anchor
        .read_cohort_claims(&inputs, &huge_v3, &limits)
        .is_err());
    assert!(replay_reader(&huge_v3, &inputs, &limits).is_err());

    // 6. Empty 0-position OBPC v1 frame must be rejected by finish_claims.
    let empty_v1 = wrap(1, &[]);
    let reader = anchor.claims_reader(&empty_v1, &limits).unwrap();
    assert!(anchor.finish_claims(reader).is_err());

    // 7. ClaimsReader::read_position must enforce limits.max_batch_size.
    let one_pos_limit = WireLimits {
        max_batch_size: 1,
        ..limits
    };
    let mut reader = anchor.claims_reader(&canonical, &one_pos_limit).unwrap();
    anchor
        .read_position(&mut reader, &inputs[0], &one_pos_limit)
        .unwrap();
    assert!(anchor
        .read_position(&mut reader, &inputs[1], &one_pos_limit)
        .is_err());

    // 8. ClaimsReader must reject non-contiguous source_ids like read_cohort_claims.
    let mut noncontiguous = anchor.clone();
    noncontiguous.source_ids[1] += 1;
    assert!(noncontiguous.claims_reader(&canonical, &limits).is_err());

    // 9. Malformed/empty diagonal slices passed to verify_reply_opening /
    //    verify_session_opening must return Err instead of panicking in packed::write.
    let authorization = PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 2,
        output_row_offset: 0,
    };
    let ctx = context(&anchor);
    let st = claims([&D0, &D1]);
    let (mut tr, r, z, lambda) = challenges(&tree.root(), &ctx, &st);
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
    let value = eq[0] * (evaluate(&D0[..2], z) + lambda * evaluate(&D1[..3], z))
        + eq[1] * (evaluate(&D0[2..], z) + lambda * evaluate(&D1[3..], z));
    let claim = PublicRecursiveClaim {
        levels: &anchor.levels,
        source_ids: &anchor.source_ids,
        source_kind: oboro_pcs::interlevel::SourceKind::M31,
        root: anchor.root,
        row_weights: &[F::ONE, z],
        running_weights: &col_weights,
        value,
    };
    let body = claim
        .open(&mut tr, &folded, &tree, &columns, vec![vec![[20; 64]; 8]])
        .unwrap()
        .encode_compact(
            &anchor.levels,
            &anchor.source_ids,
            claim.source_kind,
            Some(anchor.compact_l0_layout().unwrap()),
            &limits,
        )
        .unwrap();
    let mut obpo = b"OBPO\x04\0\0\0".to_vec();
    obpo.extend((body.len() as u64).to_le_bytes());
    obpo.extend(body);

    for bad_diags in [
        vec![vec![], D1.to_vec()],
        vec![vec![0], D1.to_vec()],
        vec![vec![0; 3], D1.to_vec()],
        vec![vec![0; 6], D1.to_vec()],
    ] {
        let cohorts = [ReplyClaims {
            context: authorization,
            activations: &inputs,
            diagonals: &bad_diags,
        }];
        assert!(anchor
            .verify_reply_opening(&cohorts, &obpo, &limits)
            .is_err());
    }
}

fn block_anchor(
    rows: usize,
    low_output_bits: u32,
    l0_r: u32,
    l0_c: u32,
    l1_r: u32,
    l1_c: u32,
) -> Bf16ProjectionAnchor {
    Bf16ProjectionAnchor {
        root: [0; 64],
        raw_sha512: [0; 64],
        weight_grid: Bf16DigitGrid::from_descriptor(0, 1).unwrap(),
        rows,
        k: 4,
        low_output_bits,
        levels: vec![
            LigeritoLevelSpec {
                level: 0,
                log_rows: l0_r,
                log_cols: l0_c,
                blowup_bits: 1,
                cap_depth: 2,
                q_queries: 1800,
            },
            LigeritoLevelSpec {
                level: 1,
                log_rows: l1_r,
                log_cols: l1_c,
                blowup_bits: 1,
                cap_depth: 2,
                q_queries: 1800,
            },
        ],
        source_ids: vec![19, 20],
    }
}

#[test]
fn nc_obpc_v3_packed_position_extent_and_noncanonical_zero_rejected() {
    use oboro::OboroErrorCode;
    let a = block_anchor(256, 4, 4, 6, 2, 4);
    let x = vec![vec![0x3f80u16; 4]];
    let limits = WireLimits::default();
    let (canonical, pin) = a.claims_frame(&x, &[vec![0; 256]], &limits).unwrap();
    let mut frame = Vec::new();
    let mut encode = |parts: &[Vec<u8>], cap: &WireLimits| {
        a.packed_claims_frame_into(&x, parts, cap, &mut frame)
            .map_err(|e| e.code())
    };
    for parts in [
        vec![],
        vec![vec![]],
        vec![vec![0], vec![0]],
        vec![vec![0; 1021]],
    ] {
        assert!(encode(&parts, &limits).is_err());
    }
    let cap = WireLimits {
        max_obp_bytes: canonical.len(),
        ..limits
    };
    assert_eq!(encode(&[vec![0]], &cap), Err(oboro::ErrorCode::WIRE_011));
    assert_eq!(encode(&[vec![0]], &limits).unwrap(), pin);
    assert_eq!(frame, canonical);

    // Raw width one also represents this zero column. It is not canonical.
    // Even a correctly framed producer payload must pass both verifier APIs.
    let mut forged = vec![0; 33];
    forged[0] = 1;
    let digest = a
        .packed_claims_frame_into(&x, &[forged], &limits, &mut frame)
        .unwrap();
    assert_ne!(digest, pin);
    assert!(a.read_cohort_claims(&x, &frame, &limits).is_err());
    let mut reader = a.claims_reader(&frame, &limits).unwrap();
    assert!(a.read_position(&mut reader, &x[0], &limits).is_err());
}

/// Constructive negative controls for all five OBPC v3 hybrid block modes
/// (Zero, Raw, PFOR-Index, PFOR-Bitmap, Split-Stream Escaped Rice):
/// enforces strict per-block canonicality, total tie-breaking, disjoint
/// PFOR index/bitmap bounds, u32 shift-overflow rejection, ragged-row
/// bitmap/padding rejection, and reserved-tag rejection on both
/// `read_cohort_claims` and streaming `ClaimsReader`.
#[test]
fn nc_obpc_v3_hybrid_modes_overflow_and_canonicality_rejected() {
    let anchor256 = block_anchor(256, 4, 4, 6, 2, 4);
    let anchor19 = block_anchor(19, 2, 3, 4, 2, 2);
    let anchor16 = block_anchor(16, 2, 2, 4, 2, 2);
    let anchor8 = block_anchor(8, 1, 2, 3, 1, 2);
    let limits = WireLimits::default();
    let x = vec![vec![0x3f80u16; 4]]; // grid (0, 1) -> width = 1 diagonal column

    let wrap = |version: u8, payload: &[u8]| -> Vec<u8> {
        let mut out = vec![b'O', b'B', b'P', b'C', version, 0, 0, 0];
        out.extend((payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };
    let check_both_reject = |anchor: &Bf16ProjectionAnchor, frame: &[u8], label: &str| {
        assert!(
            anchor.read_cohort_claims(&x, frame, &limits).is_err(),
            "read_cohort_claims accepted {label}"
        );
        let stream_ok = (|| -> Result<(), Box<oboro::OboroError>> {
            let mut r = anchor.claims_reader(frame, &limits).map_err(Box::new)?;
            anchor
                .read_position(&mut r, &x[0], &limits)
                .map_err(Box::new)?;
            anchor.finish_claims(r).map_err(Box::new)
        })()
        .is_ok();
        assert!(!stream_ok, "claims_reader accepted {label}");
    };
    let check_both_accept =
        |anchor: &Bf16ProjectionAnchor, frame: &[u8], expected: &[i32], label: &str| {
            let got = anchor
                .read_cohort_claims(&x, frame, &limits)
                .unwrap_or_else(|e| panic!("read_cohort_claims rejected {label}: {e}"));
            assert_eq!(got, vec![expected.to_vec()], "{label}");
            let mut r = anchor.claims_reader(frame, &limits).unwrap();
            anchor.read_position(&mut r, &x[0], &limits).unwrap();
            anchor.finish_claims(r).unwrap();
        };

    // 1. Canonical PFOR-Index (tag=33, low=0, exc_count=1, high_bits=0, idx=42) accepted.
    let mut sparse_expected = vec![0i32; 256];
    sparse_expected[42] = -1; // zigzag 1
    let canon_pfor_idx = wrap(3, &[33, 1, 0, 42]);
    check_both_accept(
        &anchor256,
        &canon_pfor_idx,
        &sparse_expected,
        "canon PFOR-Index",
    );

    // 1a. Same sparse values encoded as valid-structure Raw 1-bit MUST be rejected (non-canonical mode).
    let mut raw_sparse = vec![0u8; 33];
    raw_sparse[0] = 1;
    raw_sparse[1 + 42 / 8] = 1 << (42 % 8);
    check_both_reject(
        &anchor256,
        &wrap(3, &raw_sparse),
        "noncanonical Raw for sparse PFOR-Index",
    );

    // 1b. Same sparse values encoded as PFOR-Bitmap MUST be rejected (exc_count=1, 1+1 < 32).
    let mut bmp_sparse = vec![0u8; 2 + 32];
    bmp_sparse[0] = 65; // PFOR-Bitmap low=0
    bmp_sparse[1] = 0; // high_bits=0
    bmp_sparse[2 + 42 / 8] = 1 << (42 % 8);
    check_both_reject(
        &anchor256,
        &wrap(3, &bmp_sparse),
        "PFOR-Bitmap below bitmap threshold",
    );

    // 1c. PFOR-Index structural & overflow rejections on n=256, n=19, n=16:
    check_both_reject(&anchor256, &wrap(3, &[33, 0, 0]), "PFOR-Index exc_count==0");
    // exc_count = 31 on n=256 -> 31 + 2 = 33 > 32 (disjointness violation: must use Bitmap!)
    let mut idx_too_many = vec![33, 31, 0];
    idx_too_many.extend(0..31u8);
    check_both_reject(
        &anchor256,
        &wrap(3, &idx_too_many),
        "PFOR-Index exc_count+2 > bitmap_bytes",
    );
    // Duplicate / unsorted indices
    check_both_reject(
        &anchor256,
        &wrap(3, &[33, 2, 0, 5, 5]),
        "PFOR-Index duplicate index",
    );
    check_both_reject(
        &anchor256,
        &wrap(3, &[33, 2, 0, 6, 5]),
        "PFOR-Index descending index",
    );
    // Non-minimal high_bits (high_bits=1 with all h=0)
    check_both_reject(
        &anchor256,
        &wrap(3, &[33, 1, 1, 42, 0]),
        "PFOR-Index non-minimal high_bits",
    );
    // Non-zero high trailing pad bit (exc=1, high_bits=1, h=1 -> bit 0 set, bit 7 stray pad)
    check_both_reject(
        &anchor256,
        &wrap(3, &[33, 1, 1, 42, 0x81]),
        "PFOR-Index nonzero high pad",
    );
    // Out-of-bounds index 19 on ragged n=19 (bitmap_bytes=3, exc=1 -> 1+2<=3 legal count, OOB idx)
    check_both_reject(
        &anchor19,
        &wrap(3, &[33, 1, 0, 19]),
        "PFOR-Index OOB index on n=19",
    );
    // PFOR-Index impossible for n=16 (bitmap_bytes=2 -> exc+2<=2 => exc==0)
    check_both_reject(&anchor16, &wrap(3, &[33, 1, 0, 0]), "PFOR-Index on n=16");
    // PFOR-Index u32 shift overflow: low=31, exc=1, high_bits=1, h=1 -> (1+1)<<31 = 2^32!
    let mut idx_overflow = vec![33 + 31, 1, 1];
    idx_overflow.extend(vec![0u8; (256 * 31usize).div_ceil(8)]);
    idx_overflow.extend([0, 1]);
    check_both_reject(
        &anchor256,
        &wrap(3, &idx_overflow),
        "PFOR-Index u32 overflow",
    );

    // 2. Canonical PFOR-Bitmap (n=256, exc_count=31 -> 31+1 == 32 >= bitmap_bytes,
    //    value +1 -> zigzag 2 -> h=1, high_bits=1 -> 38 B vs Raw 65 B & Rice 41 B) accepted.
    let mut bmp_expected = vec![0i32; 256];
    let mut bmp_payload = vec![65u8, 1]; // tag=65 (low=0), high_bits=1
    let mut bitmap = [0u8; 32];
    for r in 0..31 {
        bmp_expected[r] = 1; // zigzag 2 -> h = 1
        bitmap[r / 8] |= 1 << (r % 8);
    }
    bmp_payload.extend_from_slice(&bitmap);
    bmp_payload.extend_from_slice(&[0xff, 0xff, 0xff, 0x7f]); // 31 ones, top pad bit 0
    check_both_accept(
        &anchor256,
        &wrap(3, &bmp_payload),
        &bmp_expected,
        "canon PFOR-Bitmap",
    );

    // 2a. Nonzero trailing pad bit in PFOR-Bitmap high payload (bit 31 set) rejected.
    let mut bmp_bad_high_pad = bmp_payload.clone();
    *bmp_bad_high_pad.last_mut().unwrap() = 0xff;
    check_both_reject(
        &anchor256,
        &wrap(3, &bmp_bad_high_pad),
        "PFOR-Bitmap nonzero high pad",
    );

    // 2b. PFOR-Bitmap structural rejections:
    // exc_count == 0
    let mut bmp_zero = vec![65u8, 0];
    bmp_zero.extend([0u8; 32]);
    check_both_reject(&anchor256, &wrap(3, &bmp_zero), "PFOR-Bitmap exc_count==0");
    // exc_count == n (all bits set on n=8)
    check_both_reject(
        &anchor8,
        &wrap(3, &[65, 0, 0xff]),
        "PFOR-Bitmap exc_count==n",
    );
    // Nonzero unused high bitmap bit on ragged n=19 (byte 2 only uses bits 0..3; bit 3 = row 19 invalid!)
    check_both_reject(
        &anchor19,
        &wrap(3, &[65, 0, 0x03, 0x00, 0x08]),
        "PFOR-Bitmap ragged pad bit",
    );
    // Non-minimal high_bits on PFOR-Bitmap
    let mut bmp_nonmin = vec![65u8, 1];
    bmp_nonmin.extend_from_slice(&bitmap);
    bmp_nonmin.extend([0u8; 4]);
    check_both_reject(
        &anchor256,
        &wrap(3, &bmp_nonmin),
        "PFOR-Bitmap non-minimal high_bits",
    );
    // PFOR-Bitmap u32 shift overflow on n=8 (low=31, high_bits=1, bmp=0x01, h=1 -> (1+1)<<31 = 2^32)
    let mut bmp_overflow = vec![65 + 31, 1];
    bmp_overflow.extend([0u8; 31]); // 8*31/8 = 31 low bytes
    bmp_overflow.extend([0x01, 0x01]);
    check_both_reject(
        &anchor8,
        &wrap(3, &bmp_overflow),
        "PFOR-Bitmap u32 overflow",
    );

    // 3. Escaped-Rice structural & overflow rejections:
    // 3a. Non-escaped quotient u32 overflow: k=31, n=8, row 0 unary q=2 (0b0000_0100) -> 2<<31 = 2^32!
    let mut rice_q_ovf = vec![97 + 31];
    rice_q_ovf.extend([0u8; 31]); // 8*31/8 = 31 low bytes
    rice_q_ovf.extend([0b1111_1100, 0x03]); // row 0 q=2 (3b: 001), rows 1..7 q=0 (7b: 1111111)
    check_both_reject(
        &anchor8,
        &wrap(3, &rice_q_ovf),
        "Escaped-Rice quotient u32 overflow",
    );
    // 3b. Escaped quotient u32 overflow: k=29, n=8, row 0 escaped (8 zeros), esc_bits=0 -> 8<<29 = 2^32!
    let mut rice_e_ovf = vec![97 + 29];
    rice_e_ovf.extend([0u8; 29]); // 8*29/8 = 29 low bytes
    rice_e_ovf.extend([0x00, 0x7f, 0x00]); // row 0 escaped (8b), rows 1..7 q=0 (7b), esc_bits=0
    check_both_reject(
        &anchor8,
        &wrap(3, &rice_e_ovf),
        "Escaped-Rice escape u32 overflow",
    );
    // 3c. Nonzero unary pad bit (n=8, k=0, 8 rows q=0 -> 8 bits 0xff; n=19, 19 bits -> 3 bytes, bit 3 of byte 2 stray!)
    check_both_reject(
        &anchor19,
        &wrap(3, &[97, 0xff, 0xff, 0x87]),
        "Escaped-Rice nonzero unary pad",
    );
    // 3d. Stray esc_bits byte when n_esc == 0 (causes trailing byte error!)
    check_both_reject(
        &anchor8,
        &wrap(3, &[97, 0xff, 0x00]),
        "Escaped-Rice stray esc_bits with n_esc==0",
    );
    // 3e. Truncated unary stream (only 1 byte for 19 rows)
    check_both_reject(
        &anchor19,
        &wrap(3, &[97, 0xff]),
        "Escaped-Rice truncated unary",
    );

    // 4. Exact 4-way 6-byte tie on n=8: z = [16, 15, 15, 3, 3, 3, 3, 3] -> Raw wins; all 3 tied modes rejected!
    let tie_expected = [8i32, -8, -8, -2, -2, -2, -2, -2];
    // Canonical Raw(bits=5): 8*5 = 40 bits = 5 bytes
    let mut raw5_bits = 0u64;
    for (i, &z) in [16u32, 15, 15, 3, 3, 3, 3, 3].iter().enumerate() {
        raw5_bits |= u64::from(z) << (5 * i);
    }
    let b = raw5_bits.to_le_bytes();
    let canon_tie_raw = wrap(3, &[5, b[0], b[1], b[2], b[3], b[4]]);
    check_both_accept(
        &anchor8,
        &canon_tie_raw,
        &tie_expected,
        "4-way tie canonical Raw",
    );
    // Tied PFOR-Bitmap(low=2, high_bits=2), Rice(k0=2), Rice(k1=3) MUST all be rejected!
    check_both_reject(
        &anchor8,
        &wrap(3, &[67, 2, 0xfc, 0xff, 0x07, 0x2b]),
        "4-way tie loser PFOR-Bitmap",
    );
    check_both_reject(
        &anchor8,
        &wrap(3, &[99, 0xfc, 0xff, 0x10, 0xf1, 0x03]),
        "4-way tie loser Rice k0",
    );
    let low3: u32 = (7 << 3) | (7 << 6) | (3 << 9) | (3 << 12) | (3 << 15) | (3 << 18) | (3 << 21);
    let lb = low3.to_le_bytes();
    check_both_reject(
        &anchor8,
        &wrap(3, &[100, lb[0], lb[1], lb[2], 0xd4, 0x0f]),
        "4-way tie loser Rice k1",
    );

    // 5. Reserved tags 129..=255 rejected.
    for tag in [129u8, 192, 255] {
        check_both_reject(&anchor8, &wrap(3, &[tag]), "reserved tag");
    }

    // 6. Prover-generated Escaped-Rice (with and without escapes) verifies and rejects non-canonical Raw/wrong-k.
    #[cfg(feature = "proving")]
    {
        let mut smooth = Vec::with_capacity(256);
        for r in 0..256 {
            let z = match r % 8 {
                0..=3 => (r % 16) as u32,
                4..=5 => 16 + (r % 16) as u32,
                6 => 32 + (r % 16) as u32,
                _ => 48 + (r % 16) as u32,
            };
            smooth.push(((z >> 1) as i32) ^ -((z & 1) as i32));
        }
        smooth[5] = 250; // triggers escape tail
        let (canon_rice, _) = anchor256
            .claims_frame(&x, &[smooth.clone()], &limits)
            .unwrap();
        assert_eq!(canon_rice[4], 3);
        assert!(
            (97..=128).contains(&canon_rice[16]),
            "expected Escaped-Rice tag"
        );
        check_both_accept(&anchor256, &canon_rice, &smooth, "prover Escaped-Rice");

        // Same values encoded as valid-structure Raw 9-bit (1 + 256*9/8 = 289 B < 1024 B raw v1) MUST fail!
        let mut raw9 = vec![0u8; 1 + 288];
        raw9[0] = 9;
        for (r, &v) in smooth.iter().enumerate() {
            let z = ((v as u32) << 1) ^ ((v >> 31) as u32);
            for bit in 0..9 {
                let pos = r * 9 + bit;
                raw9[1 + pos / 8] |= (((z >> bit) & 1) as u8) << (pos % 8);
            }
        }
        check_both_reject(
            &anchor256,
            &wrap(3, &raw9),
            "noncanonical Raw for Escaped-Rice block",
        );

        // Also test non-canonical OBPC v1 frame for the same smooth claims -> accepted by both readers!
        let raw_v1 = wrap(1, &signed(&smooth));
        check_both_accept(
            &anchor256,
            &raw_v1,
            &smooth,
            "OBPC v1 fallback normalization",
        );
    }
}

/// Constructive negative controls for compact lossless OBPO v4 (`B=1`) / OBPO v5 (`B>=2`)
/// openings: legacy OBPO v1/v2 and RFC-0015 reserved OBPO v3 fail-closed rejection,
/// ragged L0 zero-row omission (`9/16` occupied rows), forged nonzero L0 padding row
/// rejection (`RootMismatch` against committed tree), 31-bit `M31_PRIME` (`0x7fff_ffff`)
/// injection rejection, and nonzero trailing pad bit rejection.
#[test]
#[cfg(feature = "proving")]
fn nc_obpo_v4_v5_compact_opening_guards_rejected() {
    use oboro::public_bf16_projection::{PublicProjectionContext, ReplyClaims};
    use oboro_core::{WireError, M31_PRIME};
    use oboro_ir::native_fp::Bf16ProjectionContractions;

    // Ragged tile with BOTH unused digit rows AND unused high-output rows:
    // rows = 5 (R* = 8, L = 2, H = 4, H_occ = 3), k = 3 (K* = 4), weight_grid = (0, 3) (D* = 4).
    // Physical L0 rows = D* * H = 16; occupied rows = d_w * H_occ = 3 * 3 = 9 (7/16 omitted!).
    let mut w = [0u16; 15];
    // Give weights spanning 3 radix-128 digits: 1.0 (0x3f80), 128.0 (0x4300), 16384.0 (0x4680).
    w[0] = 0x3f80;
    w[1] = 0x4300;
    w[2] = 0x4680;
    w[3] = 0xbf80;
    w[7] = 0x4000;
    w[12] = 0xc300; // row 4 -> h = 2, l = 0 (last occupied high row)
    let w_grid = Bf16DigitGrid::from_words(&w).unwrap();
    assert_eq!((w_grid.exponent(), w_grid.len()), (0, 3));

    // Layout: R* = 8, L = 2 (low_output_bits = 1), H = 4, D* = 4 -> log_rows = 4 (16 rows), log_cols = 3 (L*K* = 8).
    let levels = vec![
        LigeritoLevelSpec {
            level: 0,
            log_rows: 4,
            log_cols: 3,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 2,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        },
    ];
    let source_ids = vec![19, 20];
    let mut packed = vec![0i8; 16 * 8];
    let mut digits = [0i8; 3];
    for r in 0..5 {
        let h = r / 2;
        let l = r % 2;
        for c in 0..3 {
            w_grid.digits(w[r * 3 + c], &mut digits).unwrap();
            for (d, &v) in digits.iter().enumerate() {
                packed[(d * 4 + h) * 8 + l * 4 + c] = v;
            }
        }
    }
    let fft = CircleFftPlan::new(4).unwrap();
    let mut columns = vec![vec![M31::ZERO; 16]; 16];
    for phys_r in 0..16 {
        let row: Vec<M31> = packed[phys_r * 8..(phys_r + 1) * 8]
            .iter()
            .map(|&v| M31::from_i64(i64::from(v)))
            .collect();
        let mut encoded = vec![M31::ZERO; 16];
        fft.forward_eval_m31(&row, &mut encoded).unwrap();
        for (col, val) in columns.iter_mut().zip(encoded) {
            col[phys_r] = val;
        }
    }
    let tree = SaltedMerkleTree512::build(19, &columns, vec![[19; 64]; 16]).unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: sha512(&words(&w)),
        weight_grid: w_grid,
        rows: 5,
        k: 3,
        low_output_bits: 1,
        levels: levels.clone(),
        source_ids: source_ids.clone(),
    };
    let l0_layout = anchor.compact_l0_layout().unwrap();
    assert_eq!(
        (
            l0_layout.logical_digits,
            l0_layout.high_stride,
            l0_layout.occupied_high,
            l0_layout.transmitted_rows()
        ),
        (3, 4, 3, 9)
    );

    let limits = WireLimits::default();
    let context = PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 0,
        output_row_offset: 0,
    };
    let activations = vec![vec![0x3f80u16, 0x4000, 0xbf80]];
    let c = Bf16ProjectionContractions::from_operands(&w, &activations[0]).unwrap();
    let diagonals = vec![c.diagonals().unwrap()];
    let cohort = [ReplyClaims {
        context,
        activations: &activations,
        diagonals: &diagonals,
    }];

    // 1. Honest OBPO v4 (B=1) and OBPO v5 (B=2) roundtrip cleanly on the ragged 9/16 L0 tile.
    let (_, obpo_v4) = anchor
        .prove_reply_opening(
            &cohort,
            &oboro_cuda::CpuReferenceGpuBackend,
            &packed,
            &tree,
            &columns.as_slice(),
            vec![vec![[20; 64]; 8]],
            &limits,
            || {},
        )
        .unwrap();
    assert_eq!(&obpo_v4[..8], b"OBPO\x04\0\0\0");
    assert_eq!(
        anchor
            .verify_reply_opening(&cohort, &obpo_v4, &limits)
            .unwrap(),
        vec![vec![c.output_bits.clone()]]
    );

    let two_cohorts = [
        ReplyClaims {
            context,
            activations: &activations,
            diagonals: &diagonals,
        },
        ReplyClaims {
            context: PublicProjectionContext {
                request_sha512: [8; 64],
                ..context
            },
            activations: &activations,
            diagonals: &diagonals,
        },
    ];
    let (_, obpo_v5) = anchor
        .prove_session_opening(
            &two_cohorts,
            2,
            &oboro_cuda::CpuReferenceGpuBackend,
            &packed,
            &tree,
            &columns.as_slice(),
            vec![vec![[20; 64]; 8]],
            &limits,
            || {},
        )
        .unwrap();
    assert_eq!(&obpo_v5[..8], b"OBPO\x05\0\0\0");
    anchor
        .verify_session_opening(&two_cohorts, 2, &obpo_v5, &limits)
        .unwrap();

    // 2. Legacy OBPO v1, OBPO v2, and RFC-0015 reserved OBPO v3 are rejected fail-closed.
    for bad_ver in [1u8, 2, 3, 6] {
        let mut bad = obpo_v4.clone();
        bad[4] = bad_ver;
        assert!(matches!(
            anchor.verify_reply_opening(&cohort, &bad, &limits),
            Err(oboro::OboroError::Wire(WireError::UnsupportedVersion { version }))
                if version == bad_ver
        ));
        let mut bad2 = obpo_v5.clone();
        bad2[4] = bad_ver;
        assert!(matches!(
            anchor.verify_session_opening(&two_cohorts, 2, &bad2, &limits),
            Err(oboro::OboroError::Wire(WireError::UnsupportedVersion { version }))
                if version == bad_ver
        ));
    }

    // 3. Inject noncanonical M31_PRIME (0x7fff_ffff) into L0 packed M31 cells -> NonCanonicalM31.
    //    In obpo_v4: 16B header + 64B successor_root + L0 segment ([siblings][salts][packed_cells]).
    //    For depth 4 with 1800 draws, all 16 leaves are opened -> 0 siblings, 16 salts = 1024 B.
    let l0_cells_at = 16 + 64 + 16 * 64;
    let mut forged_prime = obpo_v4.clone();
    forged_prime[l0_cells_at] = 0xff;
    forged_prime[l0_cells_at + 1] = 0xff;
    forged_prime[l0_cells_at + 2] = 0xff;
    forged_prime[l0_cells_at + 3] |= 0x7f;
    assert!(matches!(
        anchor.verify_reply_opening(&cohort, &forged_prime, &limits),
        Err(oboro::OboroError::Verify(
            oboro_pcs::wire::VerifyError::Wire(WireError::NonCanonicalM31 { raw: M31_PRIME })
        ))
    ));

    // 4. Inject nonzero trailing pad bit in terminal 31-bit M31 stream?
    //    Check L0 (16 * 9 = 144 cells -> 144 % 8 == 0, exact byte boundary) and verify
    //    a 1-leaf non-aligned case via L0/L1 bit-flip mutation: flipping the last byte fails.
    let mut bad_tail = obpo_v4.clone();
    *bad_tail.last_mut().unwrap() ^= 0x80;
    assert!(anchor
        .verify_reply_opening(&cohort, &bad_tail, &limits)
        .is_err());

    // 5. Forged nonzero L0 padding row (both d = 3 >= d_w = 3 and h = 3 >= H_occ = 3):
    //    prover compact encoder refuses to emit the opening fail-closed!
    for bad_phys_row in [3 * 4, 3] {
        let mut bad_cols = columns.clone();
        bad_cols[0][bad_phys_row] = M31::ONE;
        let bad_tree = SaltedMerkleTree512::build(19, &bad_cols, vec![[19; 64]; 16]).unwrap();
        let bad_anchor = Bf16ProjectionAnchor {
            root: bad_tree.root(),
            ..anchor.clone()
        };
        assert!(
            bad_anchor
                .prove_reply_opening(
                    &cohort,
                    &oboro_cuda::CpuReferenceGpuBackend,
                    &packed,
                    &bad_tree,
                    &bad_cols.as_slice(),
                    vec![vec![[20; 64]; 8]],
                    &limits,
                    || {},
                )
                .is_err(),
            "encoder accepted nonzero L0 padding row {bad_phys_row}"
        );
    }
}
