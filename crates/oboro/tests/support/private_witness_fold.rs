//! Honest and forged full projections using public synthetic coefficient tapes.
use super::*;
use oboro::verifier::PrivateWitnessFoldVerifierV2;

const WID: u32 = 17;
const T: usize = 64;
const K: usize = 8;
const EPOCH: usize = 3;

struct Tables {
    model: Vec<Vec<M31>>,
    witness: Vec<Vec<M31>>,
    model_cols: Vec<Vec<M31>>,
    witness_cols: Vec<Vec<M31>>,
    model_tree: SaltedMerkleTree512,
    witness_tree: SaltedMerkleTree512,
}

fn tables<F: ExtensionField>(groups: usize) -> Tables {
    let mut model = coefficient_rows::<F>();
    for (jh, row) in model.iter_mut().take(DATA).enumerate() {
        for n in 0..16 {
            row[MASK + n] = M31::from_i64(5 * (2 * jh + n / K) as i64 - 2 * (n % K) as i64);
        }
    }
    for i in 0..F::DEGREE {
        model[DATA + (EPOCH + 1) * F::DEGREE + i][MASK..USED].fill(if i == 0 {
            M31::new(17)
        } else {
            M31::ZERO
        });
    }
    let count = groups * T + (groups + 2) * F::DEGREE;
    let mut witness = vec![vec![M31::ZERO; WIDTH]; count];
    for (i, row) in witness.iter_mut().enumerate() {
        for (c, v) in row[..MASK].iter_mut().enumerate() {
            *v = M31::from_i64((13 + 11 * i + 5 * c + i * c * c) as i64);
        }
    }
    for g in 0..groups {
        for t in 0..T {
            for k in 0..K {
                witness[g * T + t][MASK + k] =
                    M31::from_i64(((g + 1) * (t + k) + 3 * g + 5) as i64);
            }
        }
        witness[groups * T + g * F::DEGREE][MASK..MASK + K].fill(M31::from_i64((9 + 2 * g) as i64));
    }
    let u = &mut witness[groups * T + groups * F::DEGREE];
    u[MASK + 6] = M31::from_i64(-3);
    u[MASK + 7] = M31::new(6);
    u[MASK + 9] = M31::new(11);
    u[MASK + 10] = M31::new(13);
    for g in 0..groups {
        u[MASK + 11 + g] = M31::from_i64((3 + g) as i64);
    }
    witness[groups * T + (groups + 1) * F::DEGREE][MASK + 9] = M31::new(19);
    let model_cols = columns(&model);
    let model_tree = commit(&model_cols);
    let witness_cols = columns(&witness);
    let witness_tree =
        SaltedMerkleTree512::build(WID, &witness_cols, vec![[78; 64]; 1 << LOG_DOMAIN]).unwrap();
    Tables {
        model,
        witness,
        model_cols,
        witness_cols,
        model_tree,
        witness_tree,
    }
}
fn instance<F: ExtensionField>(g: usize, material: &Tables, bias: i64) -> Fixture<F> {
    fixture_with_witness(g as u8, Some((material.witness_tree.root(), bias)), |m| {
        m.blueprint.ir_static_digest = PrivateWitnessFoldVerifierV2::registered_ir(&BASE_IR, WID);
        m.blueprint.epochs_p = EPOCHS as u32;
        m.blueprint.blowup_bits = 1;
        m.blueprint.r_rand = MASK as u32;
        m.blueprint.q_cert = 1;
        m.blueprint.q_open = Q as u32;
        for s in &mut m.sources {
            s.rows_mask = ((EPOCHS + 1) * F::DEGREE) as u32;
        }
        m.sources[0].root = material.model_tree.root();
    })
}
fn combined<F: ExtensionField>(f: &Fixture<F>, t: &Tables, g: usize) -> Vec<Vec<F>> {
    let rt = &f.coins[..6];
    let ry = f.coins[f.coins.len() - 2];
    let gamma = *f.coins.last().unwrap();
    let packed = |off, c| pack((off..off + F::DEGREE).map(|row: usize| t.witness[row][c]));
    let mut rows: Vec<Vec<F>> = (0..g)
        .map(|group| {
            (0..WIDTH)
                .map(|c| {
                    sum((0..T).map(|time| eq(time, rt).scale_m31(t.witness[group * T + time][c])))
                        + ry * packed(g * T + group * F::DEGREE, c)
                })
                .collect()
        })
        .collect();
    rows.push(folded(&t.model, &f.coins[7..10], ry, EPOCH));
    rows.push(
        (0..WIDTH)
            .map(|c| {
                packed(g * T + g * F::DEGREE, c) + gamma * packed(g * T + (g + 1) * F::DEGREE, c)
            })
            .collect(),
    );
    rows
}
fn sections<F: ExtensionField>(
    f: &mut Fixture<F>,
    rows: &[Vec<F>],
    tables: &Tables,
    changed_tree: Option<(&SaltedMerkleTree512, &[Vec<M31>])>,
) -> (Vec<u8>, Vec<u8>) {
    let mut bytes = word(rows.len() as u32);
    for (i, row) in rows.iter().enumerate() {
        bytes.extend(word(i as u32));
        bytes.push(6);
        bytes.extend(word(WIDTH as u32));
        bytes.extend(row.iter().flat_map(|&x| enc(x)));
    }
    let mut h = Sha512::new();
    h.update(b"OBRO-V2-DIRECT-ALL-ROWS-FOLD-1");
    h.update(&bytes);
    let root = h.finalize();
    let four = [word(1), vec![0, LOG_DOMAIN], root.to_vec(), bytes].concat();
    f.transcript
        .absorb_bytes(b"v2/all-rows-fold-plan", &[LOG_DOMAIN, CAP])
        .unwrap();
    f.transcript
        .absorb_pcs_level_root(0, b"v2/all-rows-fold-u1", &root)
        .unwrap();
    let queries = f
        .transcript
        .squeeze_query_indices(0, b"v2/all-rows-fold-columns", 1 << LOG_DOMAIN, Q)
        .unwrap();
    let mut five = word(2);
    let (wt, wc) = changed_tree.unwrap_or((&tables.witness_tree, &tables.witness_cols));
    for (id, tree, cols) in [
        (1, &tables.model_tree, tables.model_cols.as_slice()),
        (WID, wt, wc),
    ] {
        let geom = Q44SegmentGeometry {
            source_id: id,
            active_rows: cols[0].len() as u32,
            tree_depth: LOG_DOMAIN,
            cap_depth: CAP,
        };
        five.extend(
            tree.open_q44(CAP, &queries, cols)
                .unwrap()
                .encode_segment(geom, &queries, &WireLimits::default())
                .unwrap(),
        );
    }
    (four, five)
}
fn verify<F: ExtensionField>(
    f: &Fixture<F>,
    four: &[u8],
    five: &[u8],
) -> Result<PrivateModelFoldCountsV2, VerifyError> {
    PrivateWitnessFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        f.gate,
        WID,
        CAP,
        &WireLimits::default(),
    )?
    .verify_supplied_fold::<F>(&f.lookup, &artifact(f, four, five))
}
fn run<F: ExtensionField>(groups: usize) {
    let t = tables::<F>(groups);
    let mut f = instance::<F>(groups, &t, 0);
    let rows = combined(&f, &t, groups);
    let (four, five) = sections(&mut f, &rows, &t, None);
    assert_eq!(verify::<F>(&f, &four, &five).unwrap().raw_draws, Q);
    for i in [0, 4, 5, 6, 70, 74, 78, 79, 83] {
        let mut malformed = four.clone();
        malformed[i] ^= 1;
        assert!(verify::<F>(&f, &malformed, &five).is_err());
    }
    // Authentication and terminal equality are independent. Changing a
    // physical prefix coefficient evades the logical MLE but must fail at
    // genuine samples freshly drawn from the forged rows' own new root.
    for role in 0..groups + 2 {
        let mut wrong = rows.clone();
        wrong[role][0] += F::ONE;
        let mut other = instance::<F>(groups, &t, 0);
        let (a, b) = sections(&mut other, &wrong, &t, None);
        let err = verify::<F>(&other, &a, &b).unwrap_err();
        if role == groups {
            assert!(matches!(
                err,
                VerifyError::ModelCodewordConsistencyFailed { .. }
            ));
        } else {
            assert!(matches!(
                err,
                VerifyError::WitnessCodewordConsistencyFailed { .. }
            ));
        }
    }
    // Drop the actual committed PSC contribution at one prefix coefficient.
    // The logical masked endpoint stays unchanged, so only the sampled
    // equality against the original witness can detect the omission.
    let mut omitted = rows.clone();
    let psc = pack((groups * T..groups * T + F::DEGREE).map(|row| t.witness[row][0]));
    omitted[0][0] -= f.coins[f.coins.len() - 2] * psc;
    let mut other = instance::<F>(groups, &t, 0);
    let (a, b) = sections(&mut other, &omitted, &t, None);
    assert!(matches!(
        verify::<F>(&other, &a, &b),
        Err(VerifyError::WitnessCodewordConsistencyFailed { .. })
    ));
    // Perturb logical coefficients, then rebuild the correct root and openings.
    let mut wrong = rows.clone();
    wrong[0][MASK] += F::ONE;
    let mut other = instance::<F>(groups, &t, 0);
    let (a, b) = sections(&mut other, &wrong, &t, None);
    assert_eq!(
        verify::<F>(&other, &a, &b),
        Err(VerifyError::TerminalPscIdentityFailed)
    );
    let mut wrong = rows.clone();
    wrong[groups + 1][MASK] += F::ONE;
    let mut other = instance::<F>(groups, &t, 0);
    let (a, b) = sections(&mut other, &wrong, &t, None);
    assert_eq!(
        verify::<F>(&other, &a, &b),
        Err(VerifyError::SteleUZeroSumViolated)
    );
    let mut other = instance::<F>(groups, &t, 1);
    let wrong = combined(&other, &t, groups);
    let (a, b) = sections(&mut other, &wrong, &t, None);
    assert_eq!(
        verify::<F>(&other, &a, &b),
        Err(VerifyError::TerminalPscIdentityFailed)
    );
    let mut other = instance::<F>(groups, &t, 0);
    let mut cols = t.witness_cols.clone();
    for col in &mut cols {
        col[0] += M31::ONE;
    }
    let foreign = SaltedMerkleTree512::build(WID, &cols, vec![[78; 64]; cols.len()]).unwrap();
    let (a, b) = sections(&mut other, &rows, &t, Some((&foreign, &cols)));
    assert!(matches!(
        verify::<F>(&other, &a, &b),
        Err(VerifyError::Merkle(_))
    ));
    assert!(verify::<F>(&f, &four, &five[..five.len() - 1]).is_err());
    let mut extra = five.clone();
    extra.push(0);
    assert!(verify::<F>(&f, &four, &extra).is_err());
}
#[test]
fn nc_private_witness_fold_checks_actual_all_row_layout_terminal_and_original_trees() {
    run::<Ext12M31>(2);
    run::<Ext12M31>(4);
    run::<Ext16M31>(2);
    run::<Ext16M31>(4);
}
#[test]
fn nc_private_witness_fold_rejects_source_collision_and_unbound_registration() {
    let t = tables::<Ext12M31>(2);
    let f = instance::<Ext12M31>(2, &t, 0);
    for id in [1, 2, WID + 1] {
        assert!(PrivateWitnessFoldVerifierV2::from_verifier_manifest(
            &f.expected,
            &f.manifest,
            BASE_IR,
            f.gate,
            id,
            CAP,
            &WireLimits::default()
        )
        .is_err());
    }
    let mut tiny =
        ObmCertificate::from_obm_bytes(&f.manifest, ObmDecodeMode::VerifierOnly).unwrap();
    tiny.blueprint.uniform_log_cols_m0 = 5;
    let manifest = tiny.to_verifier_obm_bytes().unwrap();
    let mut expected = f.expected.clone();
    expected.statement.model_manifest_digest = sha512(&manifest);
    assert!(PrivateWitnessFoldVerifierV2::from_verifier_manifest(
        &expected,
        &manifest,
        BASE_IR,
        f.gate,
        WID,
        CAP,
        &WireLimits::default()
    )
    .is_err());
    let zero_rounds = PrivateDigitProjectionV2 {
        input_width: 1,
        output_width: 128,
        ..f.gate
    };
    assert!(PrivateWitnessFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        zero_rounds,
        WID,
        CAP,
        &WireLimits::default()
    )
    .is_err());
    let l = WireLimits {
        max_active_rows: 100,
        ..WireLimits::default()
    };
    let v = PrivateWitnessFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        f.gate,
        WID,
        CAP,
        &l,
    )
    .unwrap();
    assert!(matches!(
        v.verify_supplied_fold::<Ext12M31>(&f.lookup, &[]),
        Err(VerifyError::InvalidPolicy { .. })
    ));
    assert!(PrivateModelFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        f.gate,
        CAP,
        &WireLimits::default()
    )
    .is_err());
}

#[test]
fn nc_private_witness_fold_ood_scalar_remains_a_joint_privacy_obligation() {
    type F = Ext12M31;
    let gamma = F::W + F::ONE;
    let y = F::W;
    let mut du = vec![M31::ZERO; WIDTH];
    // This changes u_y1, which follows the homogeneous Stele coefficients.
    // Prefix changes below preserve both columns of the original U and R rows.
    du[MASK + 9] = M31::ONE;
    let idx = [2usize, 11];
    let gen = CirclePoint::subgroup_generator(u32::from(LOG_DOMAIN) + 1).unwrap();
    let pts = idx.map(|q| gen.mul_scalar(2 * q as u64 + 1));
    let cols = columns(std::slice::from_ref(&du));
    let target = idx.map(|q| -cols[q][0]);
    du[1] = (target[1] - target[0]) * (pts[1].y - pts[0].y).inv().unwrap();
    du[0] = target[0] - pts[0].y * du[1];
    let dv: Vec<_> = du.iter().copied().map(F::from_m31).collect();
    let dr: Vec<_> = dv.iter().map(|&x| -x * gamma.inv().unwrap()).collect();
    assert!(dv.iter().zip(&dr).all(|(&u, &r)| u + gamma * r == F::ZERO));
    let fft = CircleFftPlan::new(LOG_DOMAIN.into()).unwrap();
    for row in [&dv, &dr] {
        let mut out = vec![F::ZERO; 1 << LOG_DOMAIN];
        fft.forward_eval_ext(row, &mut out).unwrap();
        assert!(idx.iter().all(|&q| out[q] == F::ZERO));
    }
    // A row-wise translation alone fails to preserve the separately supplied
    // OOD message, even while the coupled row and all sampled limbs agree.
    assert_eq!(y * dr[MASK + 9], -y * gamma.inv().unwrap());
    assert_ne!(y * dr[MASK + 9], F::ZERO);
}

#[path = "private_fold_translation.rs"]
mod translation;

#[path = "private_token_fold.rs"]
mod token;
