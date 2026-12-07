use oboro_core::wire::{
    CheckedOutputRule, IoDescriptors, MoeSubMode, PrivateInferenceInputV2, PrivateRequestIo,
    PrivateTokenSourceV2, PublicStatement,
};
use oboro_core::{ArithmeticProfile, Ext12M31, RegimeFlags, Transcript512, WireError, WireLimits};
use oboro_pcs::wire::begin_private_inference_v2;
use oboro_verifier::{bind_private_inference_prefix_v2, read_inference_statement_v1, VerifyError};

fn inputs() -> PrivateInferenceInputV2 {
    PrivateInferenceInputV2 {
        profile: ArithmeticProfile::ExactCqis12M31WorldB,
        flags: RegimeFlags::default_zk_cached(),
        statement: PublicStatement {
            session_id: [1; 32],
            trie_edge_id: [2; 32],
            e_epoch: 3,
            t_new: 64,
            t_ctx: 1024,
            t_chk: 16,
            world_b_numerator: 347_463,
            model_manifest_digest: [4; 64],
            ir_static_digest: [5; 64],
            lut_digest: [6; 64],
            rope_2d_root: [7; 64],
            kv_sys_root: [8; 64],
            kv_prev_root: [9; 64],
            kv_next_root: [10; 64],
            moe_sub_mode: MoeSubMode::DenseNone,
            io_descriptors: IoDescriptors::PZk(vec![
                PrivateRequestIo {
                    io_commitment: [11; 64],
                    padded_t_act: 64,
                },
                PrivateRequestIo {
                    io_commitment: [12; 64],
                    padded_t_act: 64,
                },
            ]),
        },
        token_sources: vec![
            PrivateTokenSourceV2 {
                root: [13; 64],
                output_rule: CheckedOutputRule::GreedyArgmaxLowestIndex,
            },
            PrivateTokenSourceV2 {
                root: [14; 64],
                output_rule: CheckedOutputRule::CanonicalInverseCdf {
                    sampling_seed: [15; 32],
                    top_p_q16: 0x1234,
                    temperature_q16: 0xabcd,
                },
            },
        ],
    }
}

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
