//! Synthetic model and base rows. The token source and four PSCs use real OS randomness.
use super::*;
use oboro::core::Vocabulary;
use oboro::prover::{
    EpochStorePolicy, FsWalEpochStore, PrivateOutputChecks, PrivateTokenDrawJournal,
    PrivateTokenPlan, PrivateTokenPscGeneration, ProverError, PzkIoWitness,
};
use std::time::Instant;

fn run<F: ExtensionField>(g: usize) {
    let t = materials::<F>(g);
    let source = PrivateTokenQ44SourceV2 {
        layout: MaskPrefixLayout::new(T, 7, DEPTH.into(), 0, 6, Q).unwrap(),
        ..assignment()
    };
    let owned = PzkIoWitness::new([1; 32], 0, words()).unwrap();
    let path = std::env::temp_dir().join(format!(
        "oboro-private-token-held-{}-{}-{g}",
        std::process::id(),
        F::DEGREE
    ));
    let plan = PrivateTokenPlan {
        request_index: 0,
        source_id: ID,
        vocabulary: Vocabulary::Llama3_8B,
        checked_capacity: 16,
        layout: source.layout,
    };
    let journal = PrivateTokenDrawJournal::create(
        &owned,
        plan,
        13,
        PrivateOutputChecks::Subset(&[0, 2]),
        Q,
        &path,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    let f0 =
        instance_with_descriptor::<F>(g, &t, source, *journal.root(), owned.descriptor().clone());
    let verify = checked(&f0, source).unwrap();
    let base = &t.base.witness[..t.base.witness.len() - 4 * F::DEGREE];
    let cells = t.base.witness.len() * (1usize << DEPTH);
    for arm in 0..6 {
        let tight = WireLimits {
            max_obp_bytes: through_three(&f0).len()
                + 8
                + 74
                + (g + 2) * (9 + WIDTH * F::WIRE_BYTES)
                + 4 * (9 + TW * F::WIRE_BYTES),
            ..WireLimits::default()
        };
        let small = PrivateTokenFoldVerifierV2::from_verifier_manifest(
            &f0.expected,
            &f0.manifest,
            BASE_IR,
            f0.gate,
            WID,
            source,
            &tight,
        )
        .unwrap();
        let v = if arm == 5 { &small } else { &verify };
        let start = Instant::now();
        let held = PrivateTokenPscGeneration::<F>::fresh_retained(v, base, cells).unwrap();
        let commitment_ms = start.elapsed().as_secs_f64() * 1000.;
        let root = *held.witness_root();
        let f = instance_with_originals::<F>(
            g,
            &t,
            source,
            *journal.root(),
            owned.descriptor().clone(),
            root,
        );
        let mut original_base = combined(&f, &t.base, g);
        if arm == 3 {
            // Prefix-only substitution passes the logical terminal. Original witnesses must reject it.
            original_base[0][0] += F::ONE;
        }
        let prefix = through_three(&f);
        let start = Instant::now();
        let selected = held.select(&journal, &f.lookup, &prefix, &original_base);
        let selection_ms = start.elapsed().as_secs_f64() * 1000.;
        if arm == 5 {
            assert!(matches!(selected, Err(ProverError::InvalidGeometry { .. }))); // Complete frame exceeds cap after real burn.
            continue;
        }
        let pending = selected.unwrap();
        assert_eq!(pending.receipt().witness_root(), &root);
        assert_eq!(pending.receipt().token_root(), journal.root());
        assert_eq!(pending.receipt().attempt(), arm);
        let saved = FsWalEpochStore::open(&path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved();
        assert_eq!(saved, arm + 1);
        if arm == 4 {
            drop(pending);
            continue;
        }
        let q = pending.receipt().raw_draws().to_vec();
        let geom = verify.model_geometry();
        assert_eq!(
            geom.planned_bytes(&q, &WireLimits::default()).unwrap(),
            pending.model_segment_bytes()
        );
        let model = if arm == 1 {
            SaltedMerkleTree512::build(1, &t.base.model_cols, vec![[82; 64]; 1 << DEPTH]).unwrap()
        } else {
            commit(&t.base.model_cols)
        };
        let mut seg = model
            .open_q44(CAP, &q, &t.base.model_cols)
            .unwrap()
            .encode_segment(geom, &q, &WireLimits::default())
            .unwrap();
        if arm == 2 {
            seg.pop();
        }
        let bytes = pending.artifact_bytes();
        let start = Instant::now();
        let verified = pending.verify(&seg);
        let replay_ms = start.elapsed().as_secs_f64() * 1000.;
        match arm {
            0 => {
                let endpoint = verified.unwrap();
                assert_eq!(endpoint.counts().raw_draws, Q);
                assert_eq!(endpoint.time_point(), &f.coins[..6]);
                assert_ne!(endpoint.artifact_sha512(), &root);
                eprintln!("sealed_aux_ext={} groups={} cells={} bytes={} model_segment_bytes={} commitment_ms={commitment_ms:.3} selection_ms={selection_ms:.3} replay_ms={replay_ms:.3}",F::DEGREE,g,cells,bytes,seg.len());
            }
            1 => assert!(matches!(
                verified,
                Err(ProverError::Artifact(VerifyError::Merkle(_)))
            )),
            2 => assert!(matches!(verified, Err(ProverError::InvalidGeometry { .. }))),
            3 => assert!(matches!(
                verified,
                Err(ProverError::Artifact(
                    VerifyError::WitnessCodewordConsistencyFailed { .. }
                ))
            )),
            _ => unreachable!(),
        }
    }
    assert_eq!(
        FsWalEpochStore::open(&path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved(),
        6
    );
    std::fs::remove_file(path).unwrap();
}
#[test]
fn nc_real_sealed_private_openings_match_three_original_roots_and_charge_all_attempts() {
    run::<Ext12M31>(2);
    run::<Ext16M31>(4);
}
