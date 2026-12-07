//! No reference tree participates in this one-source registration experiment.
use super::*;
use oboro::core::Vocabulary;
use oboro::pcs::wire::{sections::Phase2Roots, PrivateMatrixSelfRegistrationV1};
use oboro::prover::{
    EpochStorePolicy, FsWalEpochStore, PrivateOutputChecks, PrivateSingletonModelRegistration,
    PrivateTokenDrawJournal, PrivateTokenPlan, PzkIoWitness,
};

fn check<F: ExtensionField>(g: usize) {
    const LOG: u32 = 12;
    const N: usize = 1 << LOG;
    const CERT: usize = 1950;
    let token = PrivateTokenQ44SourceV2 {
        source_id: ID,
        layout: MaskPrefixLayout::new(T, 7, LOG, 0, 1, Q).unwrap(),
        cap_depth: 4,
        draws: Q,
    };
    let client = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let path = |s: &str| {
        std::env::temp_dir().join(format!(
            "oboro-moment-{}-{}-{s}",
            std::process::id(),
            F::DEGREE
        ))
    };
    let (tp, mp, cp) = (path("token"), path("online"), path("cert"));
    let local = EpochStorePolicy::AllowLocalEpochWal;
    let j = PrivateTokenDrawJournal::create(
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
    let base = [97; 64];
    let ir = PrivateTokenFoldVerifierV2::registered_ir(&base, WID, token);
    let make = |q, root| {
        let l = MaskPrefixLayout::new(16, 11, LOG, q, 1, Q).unwrap();
        fixture_with_epoch::<F>(
            g as u8,
            Some(([81; 64], 0)),
            Some((*j.root(), client.descriptor().clone())),
            Some(0),
            true,
            |m| {
                m.blueprint.ir_static_digest = ir;
                m.blueprint.uniform_log_cols_m0 = 11;
                m.blueprint.blowup_bits = 1;
                m.blueprint.q_cert = q as u32;
                m.blueprint.q_open = Q as u32;
                m.blueprint.epochs_p = 1;
                m.blueprint.r_rand = l.mask_len() as u32;
                for s in &mut m.sources {
                    s.rows_mask = (2 * F::DEGREE) as u32;
                }
                m.sources[0].rows_data = 1;
                m.sources[0].root = root;
            },
        )
    };
    fn verifier<'a, F: ExtensionField>(
        f: &'a Fixture<F>,
        base: [u8; 64],
        token: PrivateTokenQ44SourceV2,
    ) -> PrivateTokenFoldVerifierV2<'a> {
        let mut gate = f.gate;
        gate.output_width = 2;
        PrivateTokenFoldVerifierV2::from_verifier_manifest(
            &f.expected,
            &f.manifest,
            base,
            gate,
            WID,
            token,
            &WireLimits::default(),
        )
        .unwrap()
    }
    let template = make(CERT, [35; 64]);
    let (plan, _) = verifier(&template, base, token).registered_matrix();
    let cap = (1 + 2 * F::DEGREE) * N;
    let weak = make(900, [35; 64]);
    assert!(PrivateMatrixSelfRegistrationV1::<F>::new(&verifier(&weak, base, token), cap).is_err());
    let registration = PrivateSingletonModelRegistration::<F>::fresh(
        plan,
        &[vec![
            -128, -6, 9, 47, 83, -31, 5, 71, 53, -82, 111, 12, 16, 19, 24, 127,
        ]],
        &mp,
        local,
        cap,
    )
    .unwrap();
    let f = make(CERT, registration.root());
    let v = verifier(&f, base, token);
    assert!(PrivateMatrixSelfRegistrationV1::<F>::new(&v, cap - 1).is_err());
    let original = registration.bind(&v).unwrap();
    let start = std::time::Instant::now();
    let mut model = original
        .certify_original_codeword(&v, &cp, local, cap)
        .unwrap();
    let reg_ms = start.elapsed().as_secs_f64() * 1000.;
    let reg = model.registration();
    assert_eq!(reg.radius(), 511);
    assert!(reg.interactive_error_bound() <= 2f64.powi(-360));
    let digest = *reg.artifact_sha512();
    let reg_bits = -reg.interactive_error_bound().log2();
    assert!(std::fs::read(&cp).unwrap().windows(64).any(|s| s == digest));
    let phase2 = Phase2Roots {
        mu_stack_roots: vec![[32; 64]],
        vocab_pushforward_roots: vec![[33; 64]],
        ..Default::default()
    };
    let raw: Vec<Vec<i16>> = (0..g * T)
        .map(|t| {
            (0..K)
                .map(|k| ((71 * t + 41 * k) % 512) as i16 - 256)
                .collect()
        })
        .collect();
    let wcap = (g * T + (g + 6) * F::DEGREE) * N;
    let start = std::time::Instant::now();
    let end = model
        .verify_signed_projection(&v, &j, &f.lookup, &phase2, &raw, wcap)
        .unwrap();
    eprintln!("original self-registered signed projection ext={} g={g} N={N} C=2048 e=511 d=2 raw={CERT} interactive_bits={reg_bits:.6} reg_ms={reg_ms:.3} issue_ms={:.3}",F::DEGREE,start.elapsed().as_secs_f64()*1000.);
    assert!(std::fs::read(&mp)
        .unwrap()
        .windows(64)
        .any(|s| s == end.artifact_sha512()));
    assert!(model
        .verify_signed_projection(&v, &j, &f.lookup, &phase2, &raw, wcap)
        .is_err());
    for p in [tp, mp, cp] {
        assert_eq!(
            FsWalEpochStore::open(&p)
                .unwrap()
                .reservation_progress()
                .unwrap()
                .reserved(),
            1
        );
        std::fs::remove_file(p).unwrap();
    }
}

#[test]
fn nc_original_self_registration_binds_all_psc_rows_then_checks_nonzero_signed_projection() {
    check::<Ext12M31>(2);
    check::<Ext16M31>(4);
}
