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

fn claims(ctx: &[u8; 64], diags: [&[i32]; 2]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPR2-claims");
    h.update(ctx);
    for (p, d) in diags.iter().enumerate() {
        h.update(&(p as u32).to_le_bytes());
        h.update(&sha512(&words(&Y[p])));
        h.update(&sha512(&signed(d)));
    }
    h.finalize()
}

fn challenges(root: &[u8; 64], ctx: &[u8; 64], statement: &[u8; 64]) -> (Transcript512, F, F, F) {
    let mut tr = Transcript512::new(b"OBORO-public-bf16-joint-diagonal-ext16-v1");
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    tr.absorb_wire_header(&ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode())
        .unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", root)
        .unwrap();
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
        weight_grid: grid,
        rows: 2,
        k: 4,
        low_output_bits: 1,
        levels: vec![level(0, 3), level(1, 2)],
        source_ids: vec![19, 20],
    };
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
    for (out, diag) in Y.iter().zip([D0.as_slice(), D1.as_slice()]) {
        payload.extend(words(out));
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
    assert_eq!(frame.len(), 3382);
    assert_eq!(hex(&ctx), "6720e7e561ce7b66d7d4bc75fb8859cc47f6580535c657478b390bf1bf9821136c156b67c58feeef11709ccee5f17c9cac92b806000a0cd46227c365408c549b");
    assert_eq!(hex(&st), "aa171573aec2aa30bfc85019841a02577b0466c8d1b6c5a979651eb32472581d71a9318311da1ed8c46b4db57967eef81d8bbda54d18ff39c6fad8a0190b25b8");
    assert_eq!(hex(&r.to_le_bytes()), "41f9d8546c65936afbc1cd77d387312d7542852891d4ee28bf574d5128c9f57eea12942efa09fe17bc14cb117fa108033aab612067a6bf269dd5514fe0c60f57");
    assert_eq!(hex(&z.to_le_bytes()), "c5315609422b54226ac0bc64a38e760941b1282527a1060a23890d39f8fe8f059fd77c695b4d5844590b4b3094e1222e93a9c13a22d31e4edf857218144d2452");
    assert_eq!(hex(&lambda.to_le_bytes()), "8d53b55b87e8c42e90b823056d11d26b02eafc35f8828d7892c2f14044a7432f7d11e03b45e10c56926ea51f15555a20df0d1e24f33a493ad41c9777c0d03145");
    assert_eq!(hex(&sha512(&frame)), "e691c28b5326a4126f2755563bef3b66e15384ad4f199c25dd9abe5dfee312895710a4d550163e0be345e0231e186b746f47100ac749346460758b1fb3b2e853");

    // 5 + 128 and 133 + 0*128 denote the same integer output. Their
    // diagonal polynomials differ at the post-claim challenge.
    let changed = [133, 0, 1, 0];
    assert_ne!(direct, value(&changed, &D1));
    let changed_st = claims(&ctx, [&changed, &D1]);
    assert_ne!(changed_st, st);
    let (mut changed_replay, _, _, _) = challenges(&anchor.root, &ctx, &changed_st);
    assert!(claim.verify(&mut changed_replay, &proof).is_err());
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
