//! Public synthetic coefficient tapes only. This module has no private issuer.
use super::*;
use oboro::core::{Sha512, M31};
use oboro::pcs::{CircleFftPlan, CirclePoint, Q44SegmentGeometry, SaltedMerkleTree512};
use oboro::verifier::{PrivateModelFoldCountsV2, PrivateModelFoldVerifierV2};

const BASE_IR: [u8; 64] = [67; 64];
const DATA: usize = 8;
const WIDTH: usize = 64;
const LOG_DOMAIN: u8 = 7;
const EPOCHS: usize = 4;
const Q: usize = 3;
const MASK: usize = 13;
const USED: usize = MASK + 16;
const CAP: u8 = 4;

fn coefficient_rows<F: ExtensionField>() -> Vec<Vec<M31>> {
    (0..DATA + (EPOCHS + 1) * F::DEGREE)
        .map(|row| {
            (0..WIDTH)
                .map(|col| {
                    if col < USED {
                        M31::from_i64((1 + 35 * row + 13 * col + row * col * col) as i64)
                    } else {
                        M31::ZERO
                    }
                })
                .collect()
        })
        .collect()
}
fn columns(rows: &[Vec<M31>]) -> Vec<Vec<M31>> {
    physical_columns(rows, LOG_DOMAIN)
}
fn physical_columns(rows: &[Vec<M31>], depth: u8) -> Vec<Vec<M31>> {
    let fft = CircleFftPlan::new(depth.into()).unwrap();
    let mut cols = vec![vec![M31::ZERO; rows.len()]; 1 << depth];
    let mut vals = vec![M31::ZERO; cols.len()];
    for (i, c) in rows.iter().enumerate() {
        fft.forward_eval_m31(c, &mut vals).unwrap();
        for (col, &v) in cols.iter_mut().zip(&vals) {
            col[i] = v
        }
    }
    cols
}
fn commit(cols: &[Vec<M31>]) -> SaltedMerkleTree512 {
    SaltedMerkleTree512::build(1, cols, vec![[39; 64]; cols.len()]).unwrap()
}
fn prepare<F: ExtensionField>(
    root: [u8; 64],
    configure: impl FnOnce(&mut ObmCertificate),
) -> Fixture<F> {
    fixture_with_model(2, |model| {
        model.blueprint.ir_static_digest = PrivateModelFoldVerifierV2::registered_ir(&BASE_IR);
        model.blueprint.epochs_p = EPOCHS as u32;
        model.blueprint.blowup_bits = 1;
        model.blueprint.r_rand = MASK as u32;
        model.blueprint.q_cert = 1;
        model.blueprint.q_open = Q as u32;
        for s in &mut model.sources {
            s.rows_mask = ((EPOCHS + 1) * F::DEGREE) as u32;
        }
        model.sources[0].root = root;
        configure(model)
    })
}
fn unpack<F: ExtensionField>(v: F) -> Vec<M31> {
    enc(v)
        .chunks_exact(4)
        .map(|w| M31::new(u32::from_le_bytes(w.try_into().unwrap())))
        .collect()
}
fn pack<F: ExtensionField>(it: impl Iterator<Item = M31>) -> F {
    F::read_le_bytes(&it.flat_map(|v| v.value().to_le_bytes()).collect::<Vec<_>>()).unwrap()
}
fn eq<F: ExtensionField>(i: usize, bits: &[F]) -> F {
    bits.iter().enumerate().fold(F::ONE, |product, (h, &r)| {
        if i >> h & 1 == 0 {
            product * (F::ONE - r)
        } else {
            product * r
        }
    })
}
fn folded<F: ExtensionField>(rows: &[Vec<M31>], j: &[F], ry: F, epoch: usize) -> Vec<F> {
    let start = DATA + (epoch + 1) * F::DEGREE;
    (0..WIDTH)
        .map(|c| {
            sum((0..DATA).map(|i| eq(i, j).scale_m31(rows[i][c])))
                + ry * pack((start..start + F::DEGREE).map(|r| rows[r][c]))
        })
        .collect()
}
fn row_hash<F: ExtensionField>(row: &[F]) -> Vec<u8> {
    let mut h = Sha512::new();
    h.update(b"OBRO-V2-DIRECT-MODEL-FOLD-ROW-1");
    h.update(&1u32.to_le_bytes());
    h.update(&[6]);
    h.update(&64u32.to_le_bytes());
    for v in row {
        h.update(&enc(*v));
    }
    h.finalize().to_vec()
}
fn section4<F: ExtensionField>(row: &[F], digest: &[u8]) -> Vec<u8> {
    [
        word(1),
        vec![0, LOG_DOMAIN],
        digest.to_vec(),
        word(1),
        word(1),
        vec![6],
        word(64),
        row.iter().flat_map(|&x| enc(x)).collect(),
    ]
    .concat()
}
fn artifact<F>(f: &Fixture<F>, four: &[u8], five: &[u8]) -> Vec<u8> {
    let s: [&[u8]; 6] = [
        &f.sections[0],
        &f.sections[1],
        &f.sections[2],
        &f.iop,
        four,
        five,
    ];
    let mut out = f
        .expected
        .header(s.iter().map(|b| 8 + b.len() as u64).sum())
        .encode()
        .to_vec();
    for (i, buf) in s.into_iter().enumerate() {
        out.extend([i as u8, 0, 0, 0]);
        out.extend(word(buf.len() as u32));
        out.extend(buf);
    }
    out
}
fn proof_sections<F: ExtensionField>(
    f: &mut Fixture<F>,
    row: &[F],
    tree: &SaltedMerkleTree512,
    cols: &[Vec<M31>],
    force: Option<&[usize]>,
) -> (Vec<u8>, Vec<u8>, Vec<usize>) {
    let hash = row_hash(row);
    let four = section4(row, &hash);
    f.transcript
        .absorb_bytes(b"v2/model-fold-plan", &[LOG_DOMAIN, CAP])
        .unwrap();
    f.transcript
        .absorb_pcs_level_root(0, b"v2/model-fold-u1", hash.as_slice().try_into().unwrap())
        .unwrap();
    let queries = f
        .transcript
        .squeeze_query_indices(0, b"v2/model-fold-columns", 1 << LOG_DOMAIN, Q)
        .unwrap();
    let q = force.unwrap_or(&queries);
    let geom = Q44SegmentGeometry {
        source_id: 1,
        active_rows: cols[0].len() as u32,
        tree_depth: LOG_DOMAIN,
        cap_depth: CAP,
    };
    let segment = tree
        .open_q44(CAP, q, cols)
        .unwrap()
        .encode_segment(geom, q, &WireLimits::default())
        .unwrap();
    (four, [word(1), segment].concat(), queries)
}
fn verify<F: ExtensionField>(
    f: &Fixture<F>,
    four: &[u8],
    five: &[u8],
) -> Result<PrivateModelFoldCountsV2, VerifyError> {
    let v = PrivateModelFoldVerifierV2::from_verifier_manifest(
        &f.expected,
        &f.manifest,
        BASE_IR,
        f.gate,
        CAP,
        &WireLimits::default(),
    )?;
    v.verify_supplied_fold::<F>(&f.lookup, &artifact(f, four, five))
}
fn run<F: ExtensionField>() {
    let rows = coefficient_rows::<F>();
    let cols = columns(&rows);
    let tree = commit(&cols);
    let mut f = prepare::<F>(tree.root(), |_| {});
    let epoch = f.expected.statement.e_epoch as usize;
    // The logical output has four bits, but low bit 0 is packed with k
    // inside columns. The registered eight rows use precisely bits 1..4.
    let ry = f.coins[f.coins.len() - 2];
    let high = f.coins[7..10].to_vec();
    let honest = folded(&rows, &high, ry, epoch);
    let (four, five, q) = proof_sections(&mut f, &honest, &tree, &cols, None);
    let distinct = q
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    assert_eq!(
        verify::<F>(&f, &four, &five),
        Ok(PrivateModelFoldCountsV2 {
            raw_draws: Q,
            distinct_leaves: distinct
        })
    );
    for (i, value) in [
        (0, 2),
        (4, 1),
        (5, LOG_DOMAIN - 1),
        (6, four[6] ^ 1),
        (70, 2),
        (74, 3),
        (78, 5),
        (79, 63),
        (83, four[83] ^ 1),
    ] {
        let mut bad = four.clone();
        bad[i] = value;
        assert!(verify::<F>(&f, &bad, &five).is_err());
    }
    let mut bad = five.clone();
    bad[0] = 2;
    assert!(verify::<F>(&f, &four, &bad).is_err());
    let mut bad = five.clone();
    *bad.last_mut().unwrap() ^= 1;
    assert!(verify::<F>(&f, &four, &bad).is_err());
    let mut bad = five.clone();
    let n = bad.len();
    bad[n - 4..].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        verify::<F>(&f, &four, &bad),
        Err(VerifyError::MalformedPayload {
            reason: "non-canonical field word in direct model fold"
        })
    );
    let mut bad = five.clone();
    bad.push(0);
    assert!(verify::<F>(&f, &four, &bad).is_err());
    for (wrong, expected_model_error) in [
        (folded(&rows, &high, ry, epoch - 1), true),
        (folded(&rows, &f.coins[6..9], ry, epoch), true),
        (folded(&rows, &high, F::ZERO, epoch), true),
        (
            {
                let mut d = honest.clone();
                d[MASK] += F::ONE;
                d
            },
            true,
        ),
        (
            {
                let mut d = honest.clone();
                d[USED] = F::ONE;
                d
            },
            false,
        ),
    ] {
        // Fresh roots, fresh genuine Fiat–Shamir coordinates and authentic
        // original model columns: the bad algebra cannot hide behind a stale path.
        let mut other = prepare::<F>(tree.root(), |_| {});
        let (a, b, _) = proof_sections(&mut other, &wrong, &tree, &cols, None);
        let err = verify::<F>(&other, &a, &b).unwrap_err();
        if expected_model_error {
            assert!(matches!(
                err,
                VerifyError::ModelCodewordConsistencyFailed { .. }
            ));
        } else {
            assert!(matches!(err, VerifyError::MalformedPayload { .. }));
        }
    }
    let mut other = prepare::<F>(tree.root(), |_| {});
    let mut early = prepare::<F>(tree.root(), |_| {});
    assert!(matches!(
        early
            .transcript
            .squeeze_query_indices(0, b"v2/model-fold-columns", 1 << LOG_DOMAIN, Q),
        Err(TranscriptError::OpeningBeforePcsRoot { .. })
    ));
    early
        .transcript
        .absorb_pcs_level_root(0, b"v2/model-fold-u1", &[0; 64])
        .unwrap();
    let guessed = early
        .transcript
        .squeeze_query_indices(0, b"v2/model-fold-columns", 1 << LOG_DOMAIN, Q)
        .unwrap();
    assert_ne!(guessed, q);
    let (a, b, _) = proof_sections(&mut other, &honest, &tree, &cols, Some(&guessed));
    assert!(verify::<F>(&other, &a, &b).is_err());
    // Supply a genuine opening under fresh altered registration data; the model
    // root against which the verifier checks the sampled columns is unchanged.
    let mut changed = cols.clone();
    for c in &mut changed {
        c[0] += M31::ONE;
    }
    let changed_tree = commit(&changed);
    let mut other = prepare::<F>(tree.root(), |_| {});
    let (a, b, _) = proof_sections(&mut other, &honest, &changed_tree, &changed, None);
    assert!(verify::<F>(&other, &a, &b).is_err());
}
#[test]
fn nc_private_model_fold_checks_original_columns_epoch_psc_and_authorized_draws() {
    run::<Ext12M31>();
    run::<Ext16M31>();
}

#[test]
fn nc_private_model_fold_rejects_layout_alias_and_wrong_mask_budget() {
    type F = Ext12M31;
    for tweak in [0, 1] {
        let f = prepare::<F>([8; 64], |m| {
            if tweak == 0 {
                m.blueprint.ir_static_digest = BASE_IR;
            } else {
                m.blueprint.r_rand += 2;
            }
        });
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
    let f = prepare::<F>([8; 64], |_| {});
    for cap in [LOG_DOMAIN + 1, u8::MAX] {
        assert!(PrivateModelFoldVerifierV2::from_verifier_manifest(
            &f.expected,
            &f.manifest,
            BASE_IR,
            f.gate,
            cap,
            &WireLimits::default()
        )
        .is_err());
    }
}

#[test]
fn nc_private_model_fold_joint_mask_translation_and_reused_epoch_disclosure() {
    type F = Ext12M31;
    let mut rows = coefficient_rows::<F>();
    let original = rows.clone();
    let q = [2, 11];
    let gen = CirclePoint::subgroup_generator(u32::from(LOG_DOMAIN) + 1).unwrap();
    let points = q.map(|i| gen.mul_scalar(2 * i + 1));
    let mut message_delta = vec![M31::ZERO; WIDTH];
    message_delta[MASK] = M31::new(37);
    let samples = columns(std::slice::from_ref(&message_delta));
    let desired = q.map(|i| -samples[i as usize][0]);
    // Solve the 2x2 opening equations with prefix basis 1,y at these points.
    let offset1 = (desired[1] - desired[0]) * (points[1].y - points[0].y).inv().unwrap();
    let offset0 = desired[0] - points[0].y * offset1;
    message_delta[0] = offset0;
    message_delta[1] = offset1;
    let high = [F::W, F::from_i64(3), F::from_i64(7)];
    let ry = F::W + F::ONE;
    let epoch = 2;
    let lambda = eq(3, &high);
    for (c, &d) in message_delta.iter().enumerate() {
        rows[3][c] += d;
        let compensator = (-lambda * ry.inv().unwrap()).scale_m31(d);
        for (limb, &x) in unpack(compensator).iter().enumerate() {
            rows[DATA + (epoch + 1) * F::DEGREE + limb][c] += x;
        }
    }
    let before = columns(&original);
    let after = columns(&rows);
    assert_ne!(original[3][MASK], rows[3][MASK]);
    for i in q {
        assert_eq!(before[i as usize], after[i as usize]);
    } // Every data and PSC limb.
    assert_eq!(
        folded(&original, &high, ry, epoch),
        folded(&rows, &high, ry, epoch)
    );
    // Reusing the same epoch for a second r_y unmasks the full projected row,
    // even if both sampled-column windows fit within the nominal query budget.
    let second = ry + F::ONE;
    let first_fold = folded(&original, &high, ry, epoch);
    let second_fold = folded(&original, &high, second, epoch);
    let base = sum((0..DATA).map(|i| eq(i, &high).scale_m31(original[i][MASK])));
    let extracted =
        (second * first_fold[MASK] - ry * second_fold[MASK]) * (second - ry).inv().unwrap();
    assert_eq!(extracted, base);
    assert_ne!(second_fold, folded(&rows, &high, second, epoch));
}

#[test]
fn private_model_fold_charges_full_raw_count_on_repeated_draw() {
    type F = Ext12M31;
    let rows = coefficient_rows::<F>();
    let cols = columns(&rows);
    let tree = commit(&cols);
    let mut f = prepare::<F>(tree.root(), |m| m.sources[1].root = [6; 64]);
    let honest = folded(
        &rows,
        &f.coins[7..10],
        f.coins[f.coins.len() - 2],
        f.expected.statement.e_epoch as usize,
    );
    let (a, b, q) = proof_sections(&mut f, &honest, &tree, &cols, None);
    assert_eq!(q, [108, 94, 108]);
    assert_eq!(
        verify::<F>(&f, &a, &b),
        Ok(PrivateModelFoldCountsV2 {
            raw_draws: 3,
            distinct_leaves: 2
        })
    );
}

#[path = "private_witness_fold.rs"]
mod witness;
