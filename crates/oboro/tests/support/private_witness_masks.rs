use super::private_v2::manifest_inputs;
use oboro::core::{
    sha512, wire::PrivateInferenceInputV2, Ext12M31, Ext16M31, TranscriptError, WireLimits,
};
use oboro::pcs::wire::{
    begin_private_lookup_roots_v2,
    sections::{Phase1Roots, Phase2Roots},
    ObmCertificate, ObmDecodeMode,
};
use oboro::verifier::{
    replay_private_witness_mask_prefix_v2, PrivateLookupCountsV2, PrivateLookupPlanV2, VerifyError,
};

const WITNESSES: [[u8; 64]; 2] = [[31; 64], [32; 64]];

fn plan(input: &PrivateInferenceInputV2, manifest: &[u8]) -> PrivateLookupPlanV2 {
    PrivateLookupPlanV2::from_verifier_manifest(
        manifest,
        input.statement.ir_static_digest,
        PrivateLookupCountsV2 {
            kv_delta: 0,
            vocab_pushforward: 1,
            moe_pushforward: 0,
        },
        &WireLimits::default(),
    )
    .unwrap()
}
fn table(roots: &[[u8; 64]]) -> Vec<u8> {
    let mut v = (roots.len() as u32).to_le_bytes().to_vec();
    v.extend_from_slice(roots.as_flattened());
    v
}
fn sections(
    input: &PrivateInferenceInputV2,
    plan: &PrivateLookupPlanV2,
    w: &[[u8; 64]],
) -> [Vec<u8>; 3] {
    begin_private_lookup_roots_v2(
        input,
        plan,
        &Phase1Roots {
            wit_roots: w.to_vec(),
            ..Default::default()
        },
        &Phase2Roots {
            mu_stack_roots: vec![[33; 64]],
            vocab_pushforward_roots: vec![[34; 64]],
            ..Default::default()
        },
        &WireLimits::default(),
    )
    .unwrap()
    .0
}
fn artifact(input: &PrivateInferenceInputV2, bodies: &[Vec<u8>]) -> Vec<u8> {
    let n: usize = bodies.iter().map(|b| 8 + b.len()).sum();
    let mut out = input.header(n as u64).encode().to_vec();
    for (i, b) in bodies.iter().enumerate() {
        out.extend([i as u8, 0, 0, 0]);
        out.extend((b.len() as u32).to_le_bytes());
        out.extend(b);
    }
    out
}
fn with_masks(
    input: &PrivateInferenceInputV2,
    prior: &[Vec<u8>; 3],
    stele: &[[u8; 64]],
    psc: &[[u8; 64]],
    tail: &[u8],
) -> Vec<u8> {
    let mut v = prior.to_vec();
    v.push([table(stele), table(psc), tail.to_vec()].concat());
    v.push(vec![42]);
    artifact(input, &v)
}

#[test]
fn nc_private_witness_masks_check_both_ordered_tables_before_shared_q49_draws() {
    let (input, manifest) = manifest_inputs();
    let plan = plan(&input, manifest);
    let limits = WireLimits::default();
    let prior = sections(&input, &plan, &WITNESSES);
    let bytes = with_masks(&input, &prior, &WITNESSES, &WITNESSES, &[0; 20]);
    let replay =
        replay_private_witness_mask_prefix_v2::<Ext12M31>(&input, &plan, &bytes, &limits).unwrap();
    let draws = replay.lookup_challenges();
    assert_eq!(replay.transcript().sequence(), 15);
    assert_eq!(replay.remaining_bytes(), (20, 9));
    assert_ne!(draws[0], draws[1]);
    assert_ne!(draws[1], draws[2]);
    // Independent SHA-512 framing of all fifteen events and all 36 canonical LE limbs.
    let kat = sha512(&draws.map(|x| x.to_le_bytes()).concat());
    assert_eq!(kat.iter().map(|b|format!("{b:02x}")).collect::<String>(), "17ed8cdca2d3a4b0660d76c45d4c2db027210ae31de87bc4b70ebbea6539b4747c39bfa25a0e9df0dc1d1713dfab415558237a4ded8b2181f24bd8a9bbaa354f");
    assert!(matches!(
        replay
            .transcript()
            .validate_phase(oboro::core::ChallengePhase::PcsOpening, 0),
        Err(TranscriptError::OpeningBeforePcsRoot { .. })
    ));

    let mut reverse = WITNESSES;
    reverse.reverse();
    let token_root = input.token_sources[0].root;
    for bad in [
        vec![],
        WITNESSES[..1].to_vec(),
        vec![WITNESSES[0]; 2],
        vec![WITNESSES[1]; 3],
        reverse.to_vec(),
        vec![token_root, WITNESSES[1]],
        vec![WITNESSES[0], [45; 64]],
    ] {
        for (u, p) in [(&bad[..], &WITNESSES[..]), (&WITNESSES[..], &bad[..])] {
            let forged = with_masks(&input, &prior, u, p, &[0; 20]);
            assert!(replay_private_witness_mask_prefix_v2::<Ext12M31>(
                &input, &plan, &forged, &limits
            )
            .is_err());
        }
    }
    // A prover may replace its witness and match both root tables coherently.
    // The opening/IOP must still authenticate the contents at those changed roots.
    let reversed_prior = sections(&input, &plan, &reverse);
    let reversed = with_masks(&input, &reversed_prior, &reverse, &reverse, &[]);
    let replacement =
        replay_private_witness_mask_prefix_v2::<Ext12M31>(&input, &plan, &reversed, &limits)
            .unwrap();
    assert_ne!(replacement.lookup_challenges(), draws);
    // Future messages are not allowed to affect a challenge already fixed by this prefix.
    let later = with_masks(&input, &prior, &WITNESSES, &WITNESSES, &[0xff; 37]);
    assert_eq!(
        replay_private_witness_mask_prefix_v2::<Ext12M31>(&input, &plan, &later, &limits)
            .unwrap()
            .lookup_challenges(),
        draws
    );
    let mut changed = input.clone();
    changed.token_sources.swap(0, 1);
    assert!(
        replay_private_witness_mask_prefix_v2::<Ext12M31>(&changed, &plan, &bytes, &limits)
            .is_err()
    );
    let mut changed = input.clone();
    changed.token_sources.swap(0, 1);
    for (a, b) in changed.token_sources.iter_mut().zip(&input.token_sources) {
        a.root = b.root;
    }
    assert_ne!(
        replay_private_witness_mask_prefix_v2::<Ext12M31>(&changed, &plan, &bytes, &limits)
            .unwrap()
            .lookup_challenges(),
        draws
    );

    assert!(replay_private_witness_mask_prefix_v2::<Ext12M31>(
        &input,
        &plan,
        &artifact(&input, &prior),
        &limits
    )
    .is_err());
    let mut bad = prior.to_vec();
    bad.push([table(&WITNESSES), table(&WITNESSES)].concat());
    bad[3].pop();
    assert!(replay_private_witness_mask_prefix_v2::<Ext12M31>(
        &input,
        &plan,
        &artifact(&input, &bad),
        &limits
    )
    .is_err());
    let mut bad = prior.to_vec();
    bad[2].truncate(4 + 64);
    bad[2].extend([0; 8]);
    bad.push([table(&WITNESSES), table(&WITNESSES)].concat());
    assert!(replay_private_witness_mask_prefix_v2::<Ext12M31>(
        &input,
        &plan,
        &artifact(&input, &bad),
        &limits
    )
    .is_err());
    assert!(
        replay_private_witness_mask_prefix_v2::<Ext16M31>(&input, &plan, &bytes, &limits).is_err()
    );
    assert!(replay_private_witness_mask_prefix_v2::<Ext12M31>(
        &input,
        &plan,
        &bytes,
        &WireLimits {
            max_obp_bytes: bytes.len() - 1,
            ..limits
        }
    )
    .is_err());
}

#[test]
fn private_lookup_uses_the_field_bound_in_the_original_obrm() {
    let (mut input, original) = manifest_inputs();
    let mut model = ObmCertificate::from_obm_bytes(original, ObmDecodeMode::VerifierOnly).unwrap();
    input.profile = oboro::ArithmeticProfile::ExactCqis16M31Td;
    model.profile = input.profile;
    for source in &mut model.sources {
        source.rows_mask = (model.blueprint.epochs_p + 1) * 16;
    }
    let manifest = model.to_verifier_obm_bytes().unwrap();
    input.statement.model_manifest_digest = sha512(&manifest);
    let plan = plan(&input, &manifest);
    let prior = sections(&input, &plan, &WITNESSES);
    let bytes = with_masks(&input, &prior, &WITNESSES, &WITNESSES, &[]);
    let draws = replay_private_witness_mask_prefix_v2::<Ext16M31>(
        &input,
        &plan,
        &bytes,
        &WireLimits::default(),
    )
    .unwrap()
    .lookup_challenges();
    assert_ne!(draws[0], draws[1]);
    assert!(matches!(
        replay_private_witness_mask_prefix_v2::<Ext12M31>(
            &input,
            &plan,
            &bytes,
            &WireLimits::default()
        ),
        Err(VerifyError::Transcript(
            TranscriptError::ChallengeFieldMismatch { .. }
        ))
    ));
}
