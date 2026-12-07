//! Nonzero sealed signed issuance following an actual OBEQ registration.
use super::*;
use oboro::core::Vocabulary;
use oboro::pcs::wire::sections::Phase2Roots;
use oboro::prover::{
    EpochStorePolicy, FsWalEpochStore, PrivateMatrixReference, PrivateOutputChecks,
    PrivateSingletonModelRegistration, PrivateTokenDrawJournal, PrivateTokenPlan, ProverError,
    PzkIoWitness,
};

fn check<F: ExtensionField>(g: usize) {
    const LOG: u32 = 12;
    const N: usize = 1 << LOG;
    const E: usize = 2;
    let path = |name: &str| {
        std::env::temp_dir().join(format!(
            "oboro-real-approved-center-{}-{}-{name}",
            std::process::id(),
            F::DEGREE
        ))
    };
    let local = EpochStorePolicy::AllowLocalEpochWal;
    let token = PrivateTokenQ44SourceV2 {
        source_id: ID,
        layout: MaskPrefixLayout::new(T, 7, LOG, 0, E, Q).unwrap(),
        cap_depth: 4,
        draws: Q,
    };
    let client = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let tp = path("client");
    let journal = PrivateTokenDrawJournal::create(
        &client,
        PrivateTokenPlan {
            request_index: 0,
            source_id: ID,
            vocabulary: Vocabulary::Llama3_8B,
            checked_capacity: 16,
            layout: token.layout,
        },
        13,
        PrivateOutputChecks::Subset(&[0, 2]),
        Q,
        &tp,
        local,
    )
    .unwrap();
    let l = MaskPrefixLayout::new(16, 10, LOG, 900, E, Q).unwrap();
    let ir = PrivateTokenFoldVerifierV2::registered_ir(&BASE_IR, WID, token);
    let fixture = |root| {
        fixture_with_epoch::<F>(
            g as u8,
            Some(([81; 64], 0)),
            Some((*journal.root(), client.descriptor().clone())),
            Some(0),
            true,
            |m| {
                m.blueprint.ir_static_digest = ir;
                m.blueprint.uniform_log_cols_m0 = 10;
                m.blueprint.blowup_bits = 2;
                m.blueprint.q_cert = 900;
                m.blueprint.q_open = Q as u32;
                m.blueprint.epochs_p = E as u32;
                m.blueprint.r_rand = l.mask_len() as u32;
                for s in &mut m.sources {
                    s.rows_mask = ((E + 1) * F::DEGREE) as u32;
                }
                m.sources[0].root = root;
            },
        )
    };
    let template = fixture([51; 64]);
    let (plan, _) = checked(&template, token).unwrap().registered_matrix();
    let weights: Vec<Vec<i8>> = (0..DATA)
        .map(|i| {
            (0..16)
                .map(|j| (37 * i + 19 * j + 113) as u8 as i8)
                .collect()
        })
        .collect();
    let digits: Vec<Vec<i16>> = (0..g * T)
        .map(|i| {
            (0..K)
                .map(|j| ((83 * i + 47 * j) % 512) as i16 - 256)
                .collect()
        })
        .collect();
    let modelcap = (DATA + (E + 1) * F::DEGREE) * N;
    let witnesscap = (g * T + (g + 6) * F::DEGREE) * N;
    let phase2 = Phase2Roots {
        mu_stack_roots: vec![[32; 64]],
        vocab_pushforward_roots: vec![[33; 64]],
        ..Default::default()
    };
    let progress = |p: &std::path::Path| {
        FsWalEpochStore::open(p)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved()
    };
    for case in ["wrong-pin", "changed-weight", "matching"] {
        let mp = path(&format!("{case}-model"));
        let ap = path(&format!("{case}-anchor"));
        let cp = path(&format!("{case}-candidate"));
        let mut candidate = weights.clone();
        if case == "changed-weight" {
            candidate[0][3] = candidate[0][3].wrapping_add(1);
        }
        let model =
            PrivateSingletonModelRegistration::<F>::fresh(plan, &candidate, &mp, local, modelcap)
                .unwrap();
        let f = fixture(model.root());
        let v = checked(&f, token).unwrap();
        let model = model.bind(&v).unwrap();
        let reference =
            PrivateMatrixReference::fresh(plan, 935, &weights, &ap, local, DATA * N).unwrap();
        let mut approved = reference.pin();
        if case == "wrong-pin" {
            approved.root[0] ^= 1;
        }
        let now = std::time::Instant::now();
        let audited =
            model.certify_against_reference(&v, reference, approved, &cp, local, DATA * N);
        match case {
            "wrong-pin" => {
                assert!(audited.is_err());
                assert!(!cp.exists());
                assert_eq!(progress(&ap), 0);
            }
            "changed-weight" => {
                assert!(matches!(
                    audited,
                    Err(ProverError::Artifact(
                        VerifyError::ModelCodewordConsistencyFailed { .. }
                    ))
                ));
                assert_eq!(
                    (progress(&cp), progress(&ap), progress(&mp), progress(&tp)),
                    (1, 1, 0, 0)
                );
            }
            _ => {
                let mut checked = audited.unwrap();
                let cert = *checked.registration().artifact_sha512();
                let reg_ms = now.elapsed().as_secs_f64() * 1000.;
                for p in [&cp, &ap] {
                    assert!(std::fs::read(p).unwrap().windows(64).any(|s| s == cert));
                }
                let start = std::time::Instant::now();
                let result = checked
                    .verify_signed_projection(&v, &journal, &f.lookup, &phase2, &digits, witnesscap)
                    .unwrap();
                assert_eq!(*result.registration_sha512(), cert);
                let endpoint = result.into_endpoints();
                let proof = *endpoint.artifact_sha512();
                // Same manifest, roots and source ID. A different compiled block
                // still cannot appropriate this exact verified online endpoint.
                let mut gate = f.gate;
                gate.block_id += 1;
                let alternate = PrivateTokenFoldVerifierV2::from_verifier_manifest(
                    &f.expected,
                    &f.manifest,
                    BASE_IR,
                    gate,
                    WID,
                    token,
                    &WireLimits::default(),
                )
                .unwrap();
                assert!(checked
                    .registration()
                    .bind_projection(&alternate, approved, endpoint)
                    .is_err());
                assert_ne!(proof, cert);
                assert!(std::fs::read(&mp).unwrap().windows(64).any(|s| s == proof));
                assert_eq!(
                    (progress(&cp), progress(&ap), progress(&mp), progress(&tp)),
                    (1, 1, 1, 1)
                );
                eprintln!("sealed registered projection ext={} groups={g} N={N} q_cert=900 register_ms={reg_ms:.3} issue_ms={:.3}",F::DEGREE,start.elapsed().as_secs_f64()*1000.);
                assert!(checked
                    .verify_signed_projection(&v, &journal, &f.lookup, &phase2, &digits, witnesscap)
                    .is_err());
                assert_eq!(
                    (progress(&cp), progress(&ap), progress(&mp), progress(&tp)),
                    (1, 1, 1, 1)
                );
            }
        }
        for p in [mp, ap, cp] {
            if p.exists() {
                std::fs::remove_file(p).unwrap();
            }
        }
    }
    std::fs::remove_file(tp).unwrap();
}

#[test]
fn nc_original_registration_and_signed_projection_reject_changed_weights_pin_substitution_and_retry(
) {
    check::<Ext12M31>(2);
    check::<Ext16M31>(4);
}
