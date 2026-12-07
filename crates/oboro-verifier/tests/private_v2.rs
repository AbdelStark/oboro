#[path = "../../../tests/support/private_v2.rs"]
mod private_v2;
use oboro_core::wire::{IoDescriptors, MoeSubMode, PrivateInferenceInputV2};
use oboro_core::{Ext12M31, RegimeFlags, Transcript512, WireError, WireLimits};
use oboro_pcs::wire::{
    begin_private_inference_v2, begin_private_lookup_roots_v2,
    sections::{Phase1Roots, Phase2Roots},
    ObmCertificate, ObmDecodeMode,
};
use oboro_verifier::{
    bind_private_inference_prefix_v2, bind_private_lookup_roots_v2, read_inference_statement_v1,
    PrivateLookupCountsV2, PrivateLookupPlanV2, VerifyError,
};
use private_v2::{inputs, manifest_inputs};

fn artifact(expected: &PrivateInferenceInputV2, body: &[u8], next: &[u8]) -> Vec<u8> {
    let mut bytes = expected
        .header((8 + body.len() + next.len()) as u64)
        .encode()
        .to_vec();
    bytes.extend([0; 4]);
    bytes.extend((body.len() as u32).to_le_bytes());
    bytes.extend(body);
    bytes.extend(next);
    bytes
}

fn challenge(mut tr: Transcript512) -> [u8; 48] {
    assert_eq!(tr.sequence(), 4);
    tr.absorb_phase1_root(b"witness", &[16; 64]).unwrap();
    tr.begin_lookup_phase(&[17; 64], 0).unwrap();
    tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha")
        .unwrap()
        .to_le_bytes()
}

#[test]
fn issuer_and_verifier_bind_the_exact_v2_transcript() {
    let expected = inputs();
    let limits = WireLimits::default();
    let (body, tr) = begin_private_inference_v2(&expected, &limits).unwrap();
    assert_eq!(body.len(), 544 + 132 * 2);
    assert_eq!(&body[544 + 68..544 + 132], &[13; 64]);
    assert_eq!(&body[544 + 132 + 68..], &[14; 64]);
    let first = challenge(tr);
    // Independent SHA-512 framing of the four RFC events and the lookup draw.
    assert_eq!(
        first,
        [
            114, 243, 72, 42, 40, 52, 109, 73, 216, 50, 162, 37, 228, 154, 134, 113, 236, 200, 188,
            70, 184, 51, 126, 9, 63, 191, 81, 46, 145, 143, 206, 13, 105, 47, 247, 65, 179, 48, 65,
            75, 222, 110, 68, 81, 52, 179, 121, 21
        ]
    );
    for trailer in [&[][..], &[1, 0, 0, 0, 1, 0, 0, 0, 42][..]] {
        let bytes = artifact(&expected, &body, trailer);
        let (tr, mut cursor) =
            bind_private_inference_prefix_v2(&expected, &bytes, &limits).unwrap();
        assert_eq!(challenge(tr), first);
        if !trailer.is_empty() {
            assert_eq!(cursor.read_section(1).unwrap().1.read_u8(), Ok(42));
        }
        assert_eq!(cursor.remaining(), 0);
        assert!(matches!(
            read_inference_statement_v1(&bytes, &limits),
            Err(WireError::UnsupportedVersion { version: 2 })
        ));
    }
    let bytes = artifact(&expected, &body, &[]);
    let mut changed = expected.clone();
    changed.token_sources.swap(0, 1);
    assert!(matches!(
        bind_private_inference_prefix_v2(&changed, &bytes, &limits),
        Err(VerifyError::HeaderMismatchWithStatement)
    ));
    for (source, original) in changed
        .token_sources
        .iter_mut()
        .zip(&expected.token_sources)
    {
        source.root = original.root;
    }
    let (other, _) = bind_private_inference_prefix_v2(&changed, &bytes, &limits).unwrap();
    assert_ne!(challenge(other), first);
}

#[test]
fn v2_prefix_rejects_transport_anchor_and_policy_mismatches() {
    let expected = inputs();
    let limits = WireLimits::default();
    let body = expected.encode_section_body(&limits).unwrap();
    let bytes = artifact(&expected, &body, &[]);
    // Version, profile, flags, reserved, transport length, section flags/length,
    // session, epoch, mode, escrow, bucket, both roots.
    for offset in [
        4,
        5,
        6,
        7,
        8,
        17,
        20,
        24,
        24 + 64,
        24 + 543,
        24 + 544,
        24 + 608,
        24 + 612,
        bytes.len() - 1,
    ] {
        let mut changed = bytes.clone();
        changed[offset] ^= 1;
        assert!(bind_private_inference_prefix_v2(&expected, &changed, &limits).is_err());
    }
    let mut v1 = bytes.clone();
    v1[4] = 1;
    assert!(matches!(
        bind_private_inference_prefix_v2(&expected, &v1, &limits),
        Err(VerifyError::Wire(WireError::UnsupportedVersion {
            version: 1
        }))
    ));
    let mut public = bytes.clone();
    public[6] &= !RegimeFlags::ZK_TV0;
    assert!(matches!(
        bind_private_inference_prefix_v2(&expected, &public, &limits),
        Err(VerifyError::Wire(WireError::MissingMandatoryZkTv0Flag))
    ));
    for wrong_limits in [
        WireLimits {
            max_obp_bytes: bytes.len() - 1,
            ..limits
        },
        WireLimits {
            max_batch_size: 1,
            ..limits
        },
    ] {
        assert!(bind_private_inference_prefix_v2(&expected, &bytes, &wrong_limits).is_err());
    }
    let mut invalid = expected.clone();
    invalid.token_sources.pop();
    assert!(begin_private_inference_v2(&invalid, &limits).is_err());
    let mut invalid = expected;
    let IoDescriptors::PZk(ref mut requests) = invalid.statement.io_descriptors else {
        unreachable!()
    };
    requests[1].padded_t_act = 63;
    assert!(begin_private_inference_v2(&invalid, &limits).is_err());
}

fn root_schedule(
    input: &PrivateInferenceInputV2,
    manifest: &[u8],
    moe: u8,
) -> (PrivateLookupPlanV2, Phase1Roots, Phase2Roots) {
    let counts = PrivateLookupCountsV2 {
        kv_delta: 1,
        vocab_pushforward: 2,
        moe_pushforward: moe,
    };
    let plan = PrivateLookupPlanV2::from_verifier_manifest(
        manifest,
        input.statement.ir_static_digest,
        counts,
        &WireLimits::default(),
    )
    .unwrap();
    let phase1 = Phase1Roots {
        wit_roots: vec![[21; 64], [22; 64]],
        kv_delta_roots: vec![[23; 64]],
        rolling_weight_roots: vec![],
    };
    let phase2 = Phase2Roots {
        mu_stack_roots: vec![[24; 64]],
        vocab_pushforward_roots: vec![[25; 64], [26; 64]],
        moe_pushforward_roots: vec![],
    };
    (plan, phase1, phase2)
}

fn envelope(id: u8, body: &[u8]) -> Vec<u8> {
    let mut bytes = vec![id, 0, 0, 0];
    bytes.extend((body.len() as u32).to_le_bytes());
    bytes.extend(body);
    bytes
}

fn root_artifact(
    input: &PrivateInferenceInputV2,
    anchor: &[u8],
    witness: &[u8],
    lookup: &[u8],
) -> Vec<u8> {
    artifact(
        input,
        anchor,
        &[
            envelope(1, witness),
            envelope(2, lookup),
            envelope(3, &[42]),
        ]
        .concat(),
    )
}

#[test]
fn private_lookup_roots_bind_all_three_sections_before_the_first_lookup() {
    let (input, manifest) = manifest_inputs();
    let limits = WireLimits::default();
    let (plan, phase1, phase2) = root_schedule(&input, manifest, 0);
    let ([anchor, witness, lookup], mut issuer) =
        begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &limits).unwrap();
    let bytes = root_artifact(&input, &anchor, &witness, &lookup);
    let (mut verified, mut rest) =
        bind_private_lookup_roots_v2(&input, &plan, &bytes, &limits).unwrap();
    assert_eq!(rest.read_section(3).unwrap().1.read_u8(), Ok(42));
    assert_eq!(rest.remaining(), 0);
    let challenge =
        |tr: &mut Transcript512| tr.squeeze_lookup_challenge::<Ext12M31>(b"alpha").unwrap();
    let first = challenge(&mut issuer);
    assert_eq!(first, challenge(&mut verified));
    // Independently replay the protocol events, including the phase-2 authorization count.
    let (_, mut reference) = begin_private_inference_v2(&input, &limits).unwrap();
    assert!(reference
        .squeeze_lookup_challenge::<Ext12M31>(b"alpha")
        .is_err());
    reference
        .absorb_phase1_root(b"wit_root", &[21; 64])
        .unwrap();
    reference
        .absorb_phase1_root(b"wit_root", &[22; 64])
        .unwrap();
    reference
        .absorb_phase1_root(b"kv_delta_root", &[23; 64])
        .unwrap();
    reference.begin_lookup_phase(&[24; 64], 2).unwrap();
    reference
        .absorb_phase2_lookup_root(b"vocab_pushforward_root", &[25; 64])
        .unwrap();
    assert!(reference
        .squeeze_lookup_challenge::<Ext12M31>(b"alpha")
        .is_err());
    reference
        .absorb_phase2_lookup_root(b"vocab_pushforward_root", &[26; 64])
        .unwrap();
    assert_eq!(first, challenge(&mut reference));
    // The ordered witnesses and pushforwards are prover commitments. Replacing
    // any root or swapping a pair must change the downstream challenge.
    for (wi, offset) in [
        (true, 4),
        (true, 68),
        (true, 136),
        (false, 4),
        (false, 72),
        (false, 136),
    ] {
        let (mut w, mut l) = (witness.clone(), lookup.clone());
        if wi {
            w[offset] ^= 1
        } else {
            l[offset] ^= 1
        };
        let changed = root_artifact(&input, &anchor, &w, &l);
        let (mut other, _) =
            bind_private_lookup_roots_v2(&input, &plan, &changed, &limits).unwrap();
        assert_ne!(first, challenge(&mut other));
    }
    let mut reversed = phase1.clone();
    reversed.wit_roots.reverse();
    let (_, mut other) =
        begin_private_lookup_roots_v2(&input, &plan, &reversed, &phase2, &limits).unwrap();
    assert_ne!(first, challenge(&mut other));
}

#[test]
fn routed_private_lookup_binds_every_layer_in_order() {
    let (mut input, manifest) = manifest_inputs();
    input.statement.moe_sub_mode = MoeSubMode::MoePrivateZk;
    input.flags =
        RegimeFlags::from_bits_checked(input.flags.bits() | RegimeFlags::ACTIVE_MOE).unwrap();
    let mut routed = ObmCertificate::from_obm_bytes(manifest, ObmDecodeMode::VerifierOnly).unwrap();
    routed.flags = input.flags;
    let manifest = routed.to_verifier_obm_bytes().unwrap();
    input.statement.model_manifest_digest = oboro_core::sha512(&manifest);
    let (plan, phase1, mut phase2) = root_schedule(&input, &manifest, 24);
    phase2.moe_pushforward_roots = (0..24).map(|i| [i; 64]).collect();
    let limits = WireLimits::default();
    let ([anchor, witness, lookup], mut issuer) =
        begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &limits).unwrap();
    let bytes = root_artifact(&input, &anchor, &witness, &lookup);
    let (mut verifier, _) = bind_private_lookup_roots_v2(&input, &plan, &bytes, &limits).unwrap();
    let first = issuer
        .squeeze_lookup_challenge::<Ext12M31>(b"beta")
        .unwrap();
    assert_eq!(
        first,
        verifier
            .squeeze_lookup_challenge::<Ext12M31>(b"beta")
            .unwrap()
    );
    phase2.moe_pushforward_roots.swap(0, 23);
    let (_, mut swapped) =
        begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &limits).unwrap();
    assert_ne!(
        first,
        swapped
            .squeeze_lookup_challenge::<Ext12M31>(b"beta")
            .unwrap()
    );
    phase2.moe_pushforward_roots.pop();
    assert!(begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &limits).is_err());
}

#[test]
fn private_lookup_plan_requires_the_original_model_and_matching_arithmetic_and_ir() {
    let (input, manifest) = manifest_inputs();
    let limits = WireLimits::default();
    let (plan, roots, lookups) = root_schedule(&input, manifest, 0);
    let counts = PrivateLookupCountsV2 {
        kv_delta: 1,
        vocab_pushforward: 2,
        moe_pushforward: 0,
    };
    let compile_plan = |bytes: &[u8]| {
        PrivateLookupPlanV2::from_verifier_manifest(
            bytes,
            input.statement.ir_static_digest,
            counts,
            &limits,
        )
    };
    let mut model = ObmCertificate::from_obm_bytes(manifest, ObmDecodeMode::VerifierOnly).unwrap();
    let epoch_limit = model.blueprint.epochs_p;
    let mut changed = input.clone();
    changed.statement.e_epoch = u64::from(epoch_limit - 1);
    assert!(begin_private_lookup_roots_v2(&changed, &plan, &roots, &lookups, &limits).is_ok());
    changed.statement.e_epoch += 1;
    assert!(begin_private_lookup_roots_v2(&changed, &plan, &roots, &lookups, &limits).is_err());
    changed = input.clone();
    changed.profile = oboro_core::ArithmeticProfile::NativeBf16Ziv;
    assert!(begin_private_lookup_roots_v2(&changed, &plan, &roots, &lookups, &limits).is_err());
    changed = input.clone();
    changed.flags =
        RegimeFlags::from_bits_checked(changed.flags.bits() ^ RegimeFlags::M_CACHED).unwrap();
    assert!(begin_private_lookup_roots_v2(&changed, &plan, &roots, &lookups, &limits).is_err());
    model.sources[0].root[0] ^= 1;
    let substituted = compile_plan(&model.to_verifier_obm_bytes().unwrap()).unwrap();
    assert!(
        begin_private_lookup_roots_v2(&input, &substituted, &roots, &lookups, &limits).is_err()
    );
    model.blueprint.ir_static_digest[0] ^= 1;
    assert!(compile_plan(&model.to_verifier_obm_bytes().unwrap()).is_err());
    // Correctly frame a trailing prover-local section. The verifier-only input
    // must bind the canonical two-section artifact and reject any attachment.
    let mut appended = manifest.to_vec();
    appended.extend(envelope(2, &[]));
    let payload = (appended.len() as u64 - 16).to_le_bytes();
    appended[8..16].copy_from_slice(&payload);
    assert!(compile_plan(&appended).is_err());
    let short = WireLimits {
        max_obm_bytes: manifest.len() - 1,
        ..limits
    };
    assert!(PrivateLookupPlanV2::from_verifier_manifest(
        manifest,
        input.statement.ir_static_digest,
        counts,
        &short
    )
    .is_err());
}

#[test]
fn incomplete_private_root_sections_and_unsupported_schedules_fail_before_replay() {
    let (input, manifest) = manifest_inputs();
    let limits = WireLimits::default();
    let (plan, phase1, phase2) = root_schedule(&input, manifest, 0);
    let ([anchor, witness, lookup], _) =
        begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &limits).unwrap();
    let bytes = root_artifact(&input, &anchor, &witness, &lookup);
    let mut swapped = input.clone();
    swapped.token_sources.swap(0, 1);
    assert!(bind_private_lookup_roots_v2(&swapped, &plan, &bytes, &limits).is_err());
    let counts = PrivateLookupCountsV2 {
        kv_delta: 1,
        vocab_pushforward: 1,
        moe_pushforward: 0,
    };
    assert!(
        PrivateLookupPlanV2::from_verifier_manifest(manifest, [0xff; 64], counts, &limits).is_err()
    );
    let underdeclared = PrivateLookupPlanV2::from_verifier_manifest(
        manifest,
        input.statement.ir_static_digest,
        counts,
        &limits,
    )
    .unwrap();
    assert!(bind_private_lookup_roots_v2(&input, &underdeclared, &bytes, &limits).is_err());
    let mut overdue = input.clone();
    overdue.statement.e_epoch = u64::MAX;
    assert!(begin_private_lookup_roots_v2(&overdue, &plan, &phase1, &phase2, &limits).is_err());
    let mut sync = input.clone();
    sync.flags = RegimeFlags::from_bits_checked(input.flags.bits() | RegimeFlags::B_SYNC).unwrap();
    let mut enrolled =
        ObmCertificate::from_obm_bytes(manifest, ObmDecodeMode::VerifierOnly).unwrap();
    enrolled.flags = sync.flags;
    let manifest = enrolled.to_verifier_obm_bytes().unwrap();
    sync.statement.model_manifest_digest = oboro_core::sha512(&manifest);
    let (sync_plan, _, _) = root_schedule(&sync, &manifest, 0);
    assert!(matches!(
        begin_private_lookup_roots_v2(&sync, &sync_plan, &phase1, &phase2, &limits),
        Err(VerifyError::InvalidPolicy { .. })
    ));
    let mut shortened = phase1.clone();
    shortened.wit_roots.pop();
    assert!(begin_private_lookup_roots_v2(&input, &plan, &shortened, &phase2, &limits).is_err());
    let mut missing = phase2.clone();
    missing.mu_stack_roots.clear();
    assert!(begin_private_lookup_roots_v2(&input, &plan, &phase1, &missing, &limits).is_err());
    let missing_section = artifact(&input, &anchor, &envelope(1, &witness));
    assert!(bind_private_lookup_roots_v2(&input, &plan, &missing_section, &limits).is_err());
    let mut trailing = lookup.clone();
    trailing.push(0);
    assert!(bind_private_lookup_roots_v2(
        &input,
        &plan,
        &root_artifact(&input, &anchor, &witness, &trailing),
        &limits
    )
    .is_err());
    // All three envelopes and the transmitted OBRO header count against the budget.
    let total = oboro_core::WIRE_HEADER_LEN + 3 * 8 + anchor.len() + witness.len() + lookup.len();
    let exact = WireLimits {
        max_obp_bytes: total,
        ..limits
    };
    assert!(begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &exact).is_ok());
    let short = WireLimits {
        max_obp_bytes: total - 1,
        ..limits
    };
    assert!(begin_private_lookup_roots_v2(&input, &plan, &phase1, &phase2, &short).is_err());
}
