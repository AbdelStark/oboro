//! Nonconstant signed model, OS-generated model prefixes and online PSCs.
//! Synthetic zero logical digit factors let the external test issuer construct
//! valid Section 3 without reading a sealed physical matrix mask. Stele/OOD,
//! digit-claim blinds, the matrix, the input tokens and their folds are nonzero.
use super::*;
use oboro::core::Vocabulary;
use oboro::prover::{
    EpochStorePolicy, FsWalEpochStore, PrivateOutputChecks, PrivateSingletonModelRegistration,
    PrivateTokenDrawJournal, PrivateTokenPlan, PrivateTokenPscGeneration, ProverError,
    PzkIoWitness,
};
use std::time::Instant;

fn run<F: ExtensionField>(g: usize, sealed: bool) {
    let mut t = materials::<F>(g);
    for r in &mut t.base.witness[..g * T + g * F::DEGREE] {
        r[MASK..MASK + K].fill(M31::ZERO);
    }
    let s = PrivateTokenQ44SourceV2 {
        layout: MaskPrefixLayout::new(T, 7, DEPTH.into(), 0, 4, Q).unwrap(),
        ..assignment()
    };
    let sid = std::process::id();
    let path = |part: &str| {
        std::env::temp_dir().join(format!(
            "oboro-matrix-lifetime-{sid}-{}-{g}-{part}-{sealed}",
            F::DEGREE
        ))
    };
    let tok = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let token_path = path("token");
    let model_path = path("model");
    let j = PrivateTokenDrawJournal::create(
        &tok,
        PrivateTokenPlan {
            request_index: 0,
            source_id: ID,
            vocabulary: Vocabulary::Llama3_8B,
            checked_capacity: 16,
            layout: s.layout,
        },
        13,
        PrivateOutputChecks::Subset(&[0, 2]),
        Q,
        &token_path,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    let f0 = instance_with_descriptor::<F>(g, &t, s, *j.root(), tok.descriptor().clone());
    // A one-draw synthetic registration must not acquire an approved-center
    // proximity receipt, even with an independently supplied root.
    let center = oboro::pcs::wire::ApprovedMatrixCenterV1 {
        source_id: 992,
        root: [81; 64],
    };
    assert!(oboro::pcs::wire::PrivateMatrixCenterCheckV1::new(
        &checked(&f0, s).unwrap(),
        center,
        usize::MAX
    )
    .is_err());
    let (plan, _) = checked(&f0, s).unwrap().registered_matrix();
    let weights: Vec<Vec<i8>> = (0..DATA)
        .map(|r| {
            (0..plan.coefficients.message_len())
                .map(|k| ((41 * r + 13 * k) % 256) as u8 as i8)
                .collect()
        })
        .collect();
    let cap = (DATA + (EPOCHS + 1) * F::DEGREE) * (1 << DEPTH);
    assert!(matches!(
        PrivateSingletonModelRegistration::<F>::fresh(
            plan,
            &weights,
            &model_path,
            EpochStorePolicy::RequireRollbackProtection,
            cap
        ),
        Err(ProverError::Epoch(_))
    ));
    assert!(!model_path.exists());
    assert!(PrivateSingletonModelRegistration::<F>::fresh(
        plan,
        &weights,
        &model_path,
        EpochStorePolicy::AllowLocalEpochWal,
        cap - 1
    )
    .is_err());
    assert!(!model_path.exists());
    let init = Instant::now();
    let registration = PrivateSingletonModelRegistration::<F>::fresh(
        plan,
        &weights,
        &model_path,
        EpochStorePolicy::AllowLocalEpochWal,
        cap,
    )
    .unwrap();
    let registration_ms = init.elapsed().as_secs_f64() * 1000.;
    let root = registration.root();
    let base = &t.base.witness[..t.base.witness.len() - 4 * F::DEGREE];
    let wcap = t.base.witness.len() * (1 << DEPTH);
    let build = |e: u64, registered: [u8; 64], w: [u8; 64], foreign_manifest: bool| {
        fixture_with_epoch::<F>(
            g as u8,
            Some((w, 0)),
            Some((*j.root(), tok.descriptor().clone())),
            Some(e),
            true,
            |m| {
                m.blueprint.ir_static_digest = plan.registered_ir;
                m.blueprint.epochs_p = EPOCHS as u32;
                m.blueprint.blowup_bits = 2;
                m.blueprint.r_rand = MASK as u32;
                m.blueprint.q_cert = 1;
                m.blueprint.q_open = Q as u32;
                for source in &mut m.sources {
                    source.rows_mask = ((EPOCHS + 1) * F::DEGREE) as u32;
                }
                m.sources[0].root = registered;
                if foreign_manifest {
                    m.sources[1].root = [73; 64];
                }
            },
        )
    };
    let original = build(0, root, [81; 64], false);
    let original_verifier = checked(&original, s).unwrap();
    let mut matrix = registration.bind(&original_verifier).unwrap();
    if sealed {
        let phase2 = oboro::pcs::wire::sections::Phase2Roots {
            mu_stack_roots: vec![[32; 64]],
            vocab_pushforward_roots: vec![[33; 64]],
            ..Default::default()
        };
        let mut digits: Vec<Vec<i16>> = (0..g * T)
            .map(|row| {
                (0..K)
                    .map(|k| ((97 * row + 51 * k + 127) % 512) as i16 - 256)
                    .collect()
            })
            .collect();
        digits[0][0] = -256;
        digits[0][1] = 255;
        let dot = |d: &[i16], w: &[i8]| {
            d.iter()
                .zip(w)
                .map(|(&x, &v)| i64::from(x) * i64::from(v))
                .sum::<i64>()
        };
        let values = (0..g * T)
            .flat_map(|i| {
                weights
                    .iter()
                    .flat_map(|r| r.chunks_exact(K))
                    .map(move |w| (i, w))
            })
            .map(|(i, w)| dot(&digits[i], w))
            .collect::<Vec<_>>();
        assert!(values.iter().any(|&v| v > 0) && values.iter().any(|&v| v < 0));
        let issue = |matrix: &mut oboro::prover::PrivateSingletonModelGeneration<F>,
                     e,
                     ds: &[Vec<i16>],
                     ph: &_| {
            let f = build(e, root, [81; 64], false);
            let v = checked(&f, s).unwrap();
            matrix
                .verify_signed_projection(&v, &j, &f.lookup, ph, ds, wcap)
                .map(|r| *r.artifact_sha512())
        };
        let progress = |p: &std::path::Path| {
            FsWalEpochStore::open(p)
                .unwrap()
                .reservation_progress()
                .unwrap()
                .reserved()
        };
        for bad in [-257, 256] {
            digits[0][0] = bad;
            assert!(issue(&mut matrix, 0, &digits, &phase2).is_err());
        }
        digits[0][0] = -256;
        assert!(issue(&mut matrix, 0, &digits, &Default::default()).is_err());
        assert_eq!((progress(&model_path), progress(&token_path)), (0, 0));
        let now = Instant::now();
        let first = issue(&mut matrix, 0, &digits, &phase2).unwrap();
        eprintln!(
            "sealed_signed ext={} groups={g} rows={} dot_min={} dot_max={} issue_ms={:.3}",
            F::DEGREE,
            digits.len(),
            values.iter().min().unwrap(),
            values.iter().max().unwrap(),
            now.elapsed().as_secs_f64() * 1000.
        );
        assert!(std::fs::read(&model_path)
            .unwrap()
            .windows(64)
            .any(|p| p == first));
        assert!(issue(&mut matrix, 0, &digits, &phase2).is_err());
        assert_eq!((progress(&model_path), progress(&token_path)), (1, 1));
        digits[0][1] = -255;
        let second = issue(&mut matrix, 1, &digits, &phase2).unwrap();
        assert_ne!(first, second);
        assert_eq!((progress(&model_path), progress(&token_path)), (2, 2));
        for p in [token_path, model_path] {
            std::fs::remove_file(p).unwrap();
        }
        return;
    }
    let mut attempt = |e: u64, registered: [u8; 64], tamper: bool, foreign: bool| {
        let preliminary = build(e, registered, [81; 64], foreign);
        let v = checked(&preliminary, s).unwrap();
        let held = PrivateTokenPscGeneration::<F>::fresh_retained(&v, base, wcap).unwrap();
        let f = build(e, registered, *held.witness_root(), foreign);
        let mut rows = combined(&f, &t.base, g);
        if tamper {
            rows[0][0] += F::ONE;
        }
        let start = Instant::now();
        let result = held.verify_with_registered_model(
            &mut matrix,
            &j,
            &f.lookup,
            &through_three(&f),
            &rows[..g],
            &rows[g + 1],
        );
        if e == 0 && result.is_ok() {
            eprintln!("sealed_matrix_ext={} groups={} cells={} registration_ms={registration_ms:.3} verify_ms={:.3}",F::DEGREE,g,cap,start.elapsed().as_secs_f64()*1000.);
        }
        result.map(|out| *out.artifact_sha512())
    };
    let spent = |p: &std::path::Path| {
        FsWalEpochStore::open(p)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved()
    };
    assert!(attempt(1, root, false, false).is_err());
    assert!(attempt(0, [103; 64], false, false).is_err());
    assert!(attempt(0, root, false, true).is_err());
    assert_eq!(spent(&model_path), 0);
    assert_eq!(spent(&token_path), 0);
    let first = attempt(0, root, false, false).unwrap();
    assert_eq!(spent(&model_path), 1);
    assert_eq!(spent(&token_path), 1);
    assert!(std::fs::read(&model_path)
        .unwrap()
        .windows(64)
        .any(|s| s == first));
    assert!(attempt(0, root, false, false).is_err());
    assert_eq!(spent(&model_path), 1);
    assert_eq!(spent(&token_path), 1);
    assert!(matches!(
        attempt(1, root, true, false),
        Err(ProverError::Artifact(
            VerifyError::WitnessCodewordConsistencyFailed { .. }
        ))
    ));
    assert_eq!(spent(&model_path), 2);
    assert_eq!(spent(&token_path), 2);
    assert!(attempt(1, root, false, false).is_err());
    let third = attempt(2, root, false, false).unwrap();
    assert_ne!(third, first);
    assert!(std::fs::read(&model_path)
        .unwrap()
        .windows(64)
        .any(|s| s == third));
    assert_eq!(spent(&model_path), 3);
    assert_eq!(spent(&token_path), 3);
    // Spend the last client window independently. The attempted fourth
    // model epoch still burns before the failed client charge; neither
    // original lifetime can be reset by a fresh witness.
    j.reserve(&original.expected, vec![0; Q], &WireLimits::default())
        .unwrap();
    assert!(matches!(
        attempt(3, root, false, false),
        Err(ProverError::Epoch(
            oboro::prover::EpochError::EpochBudgetExhausted { .. }
        ))
    ));
    assert_eq!(spent(&model_path), 4);
    assert_eq!(spent(&token_path), 4);
    assert!(attempt(3, root, false, false).is_err());
    let other_path = path("second-source");
    let other = PrivateSingletonModelRegistration::<F>::fresh(
        plan,
        &weights,
        &other_path,
        EpochStorePolicy::AllowLocalEpochWal,
        cap,
    )
    .unwrap();
    assert_ne!(other.root(), root);
    assert!(other.bind(&original_verifier).is_err());
    for p in [token_path, model_path, other_path] {
        std::fs::remove_file(p).unwrap();
    }
}
#[test]
fn nc_original_matrix_generation_requires_its_root_and_one_epoch_across_fresh_witnesses() {
    run::<Ext12M31>(2, false);
    run::<Ext16M31>(4, false);
}

#[test]
fn nc_sealed_signed_digit_projection_uses_original_matrix_and_rejects_reuse_or_illegal_digits() {
    run::<Ext12M31>(2, true);
    run::<Ext16M31>(4, true);
}
