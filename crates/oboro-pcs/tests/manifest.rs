use oboro_core::{sha512, ArithmeticProfile, ObrmHeader, RegimeFlags, WireError, WireLimits};
use oboro_pcs::wire::manifest::*;

fn fixture(profile: ArithmeticProfile) -> ObmCertificate {
    let bp = ModelBlueprintDescriptor {
        model_id: 0xffff,
        num_layers: 1,
        d_model: 0,
        d_ff_dense: 0,
        d_ff_expert: 0,
        num_routed_experts: 0,
        num_shared_experts: 0,
        num_q_heads: 0,
        num_kv_heads: 0,
        head_dim: 0,
        vocab_size: 0,
        vocab_padded: 0,
        irope_chunk_size: 0,
        num_sources: 1,
        uniform_log_cols_m0: 5,
        blowup_bits: 2,
        epochs_p: 1,
        r_rand: 3,
        q_cert: 7,
        q_open: 871,
        ir_static_digest: [0xab; 64],
    };
    let source = SourceDescriptorWire {
        source_id: 17,
        layer_idx: 0,
        expert_idx: u16::MAX,
        rows_data: 3,
        rows_mask: if profile == ArithmeticProfile::ExactCqis16M31Td {
            32
        } else {
            24
        },
        cols_msg: 16,
        root: [0xbc; 64],
    };
    let shard = CodewordShardEntry {
        shard_id: 99,
        source_id_start: 17,
        source_id_end: 17,
        byte_offset: 1 << 35,
        byte_len: 4096,
        sha512_checksum: [0xcd; 64],
        uri: "file:shards/朧".into(),
    };
    ObmCertificate {
        profile,
        flags: RegimeFlags::default_zk_cached(),
        blueprint: bp,
        sources: vec![source],
        reg_proof_bytes: vec![0xde, 0xea, 0x12],
        shard_map: Some(CodewordShardMap {
            storage_regime: StorageRegime::Cached,
            shards: vec![shard],
            epoch_ledger_uri: "file:epochs".into(),
        }),
    }
}

#[test]
fn profiles_and_attachments_share_exact_public_digest() {
    for profile_tag in 1..=5 {
        let cert = fixture(ArithmeticProfile::from_u8(profile_tag).unwrap());
        let attached = cert.to_obm_bytes().unwrap();
        let public = cert.to_verifier_obm_bytes().unwrap();
        let expected = ObmCertificate {
            shard_map: None,
            ..cert.clone()
        };
        assert_eq!(
            ObmCertificate::from_obm_bytes(&attached, ObmDecodeMode::ProverFull).unwrap(),
            cert
        );
        assert!(ObmCertificate::from_obm_bytes(&attached, ObmDecodeMode::VerifierOnly).is_err());
        for mode in [ObmDecodeMode::VerifierOnly, ObmDecodeMode::ProverFull] {
            assert_eq!(
                ObmCertificate::from_obm_bytes(&public, mode).unwrap(),
                expected
            );
        }

        // Two envelopes, fixed 126-byte descriptor, one 84-byte source, two u32
        // counts and three registration bytes. The local attachment follows the source table.
        assert_eq!(public.len(), 16 + 8 + 126 + 8 + 4 + 84 + 4 + 3);
        assert_eq!(&public[16..24], &[0, 0, 0, 0, 126, 0, 0, 0]);
        assert_eq!(&public[150..158], &[1, 0, 0, 0, 95, 0, 0, 0]);
        assert_eq!(
            &public[158..170],
            &[1, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0xff, 0xff]
        );
        assert_eq!(&public[public.len() - 7..], &[3, 0, 0, 0, 0xde, 0xea, 0x12]);
        assert_eq!(attached[public.len()], 2);
        let mut prefix = attached[..public.len()].to_vec();
        prefix[..16].copy_from_slice(
            &ObrmHeader::new(cert.profile, cert.flags, (public.len() - 16) as u64).encode(),
        );
        assert_eq!(prefix, public);
        assert_eq!(cert.model_manifest_digest().unwrap(), sha512(&prefix));
        assert_eq!(
            cert.model_manifest_digest().unwrap(),
            expected.model_manifest_digest().unwrap()
        );

        let mut changed = cert.clone();
        changed.shard_map.as_mut().unwrap().shards[0].byte_offset += 4096;
        assert_ne!(changed.to_obm_bytes().unwrap(), attached);
        assert_eq!(changed.model_manifest_digest().unwrap(), sha512(&public));
        changed.reg_proof_bytes[0] ^= 1;
        assert_ne!(changed.model_manifest_digest().unwrap(), sha512(&public));
    }
}

#[test]
fn manifest_decoder_enforces_counts_geometry_and_section_boundaries() {
    let cert = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let public = cert.to_verifier_obm_bytes().unwrap();
    let decode = |bytes: &[u8]| ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::VerifierOnly);

    for even in [0u32, 2, 616, u32::MAX - 1] {
        let mut bad = public.clone();
        // 50 bytes of Section 0 fields precede r_rand.
        bad[74..78].copy_from_slice(&even.to_le_bytes());
        assert_eq!(
            decode(&bad),
            Err(WireError::EvenCircleTail { r_rand: even })
        );
    }
    let mut bad = public.clone();
    bad[174..178].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode(&bad),
        Err(WireError::InvalidRegimeCombination { .. })
    ));
    let mut bad = public.clone();
    bad[246..250].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        decode(&bad),
        Err(WireError::TrailingSectionBytes {
            section_id: 1,
            remaining: 1
        })
    );
    for n in 0..public.len() {
        assert!(decode(&public[..n]).is_err());
    }

    for limits in [
        WireLimits {
            max_obm_bytes: public.len() - 1,
            ..WireLimits::default()
        },
        WireLimits {
            max_sources: 0,
            ..WireLimits::default()
        },
        WireLimits {
            max_active_rows: 26,
            ..WireLimits::default()
        },
    ] {
        assert!(cert.to_verifier_obm_bytes_with_limits(&limits).is_err());
        assert!(ObmCertificate::from_obm_bytes_with_limits(
            &public,
            ObmDecodeMode::VerifierOnly,
            &limits
        )
        .is_err());
    }
    let mut multiple = cert.clone();
    multiple.blueprint.num_sources = 2;
    multiple.sources.push(multiple.sources[0].clone());
    assert!(multiple.to_obm_bytes().is_err());
    multiple.sources[1].source_id += 1;
    assert!(multiple.to_obm_bytes().is_ok());
}

#[test]
fn host_shard_map_checks_ranges_storage_and_uri_bytes() {
    let cert = fixture(ArithmeticProfile::ExactCqis16M31Td);
    for uri in ["a/../b", "a/%2e%2e/b", "a%00", "x\0y", &"a".repeat(513)] {
        let mut bad = cert.clone();
        bad.shard_map.as_mut().unwrap().shards[0].uri = uri.into();
        assert_eq!(bad.to_obm_bytes(), Err(WireError::InvalidUtf8OrUri));
    }
    let mut attached = cert.to_obm_bytes().unwrap();
    let uri_start = attached.windows(5).position(|s| s == b"file:").unwrap();
    attached[uri_start] = 0xff;
    assert_eq!(
        ObmCertificate::from_obm_bytes(&attached, ObmDecodeMode::ProverFull),
        Err(WireError::InvalidUtf8OrUri)
    );

    let mut changed = cert.clone();
    let shard = &mut changed.shard_map.as_mut().unwrap().shards[0];
    shard.byte_offset = u64::MAX;
    assert!(changed.to_obm_bytes().is_err());
    let mut changed = cert.clone();
    changed.shard_map.as_mut().unwrap().shards[0].source_id_end += 1;
    assert!(changed.to_obm_bytes().is_err());

    let mut stream = cert;
    stream.flags = RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap();
    assert!(stream.to_obm_bytes().is_err());
    let map = stream.shard_map.as_mut().unwrap();
    map.storage_regime = StorageRegime::Stream;
    map.shards.clear();
    let bytes = stream.to_obm_bytes().unwrap();
    assert_eq!(
        ObmCertificate::from_obm_bytes(&bytes, ObmDecodeMode::ProverFull).unwrap(),
        stream
    );
}

#[test]
fn named_blueprint_geometry_and_manifest_header_flags_round_trip() {
    let mut cert = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    cert.shard_map = None;
    let bp = &mut cert.blueprint;
    bp.model_id = 1;
    bp.num_layers = 32;
    bp.d_model = 4096;
    bp.d_ff_dense = 14336;
    bp.num_q_heads = 32;
    bp.num_kv_heads = 8;
    bp.head_dim = 128;
    bp.vocab_size = 128256;
    bp.vocab_padded = 131072;
    bp.num_sources = 226;
    bp.uniform_log_cols_m0 = 18;
    let source = &cert.sources[0];
    cert.sources = (0..226)
        .map(|id| SourceDescriptorWire {
            source_id: id,
            ..source.clone()
        })
        .collect();
    let mut dense_moe = cert.to_verifier_obm_bytes().unwrap();
    dense_moe[6] |= RegimeFlags::ACTIVE_MOE;
    assert!(matches!(
        ObmCertificate::from_obm_bytes(&dense_moe, ObmDecodeMode::VerifierOnly),
        Err(WireError::InvalidRegimeCombination { .. })
    ));
    for bits in 0..=RegimeFlags::KNOWN_MASK {
        cert.flags = RegimeFlags::from_bits_checked(bits).unwrap();
        if cert.flags.contains(RegimeFlags::ACTIVE_MOE) {
            assert!(cert.to_verifier_obm_bytes().is_err());
            // The same flags remain legal on a structurally valid custom descriptor.
            let mut custom = cert.clone();
            custom.blueprint.model_id = 0xffff;
            assert!(custom.to_verifier_obm_bytes().is_ok());
            continue;
        }
        let bytes = cert.to_verifier_obm_bytes().unwrap();
        assert_eq!(
            ObmCertificate::from_obm_bytes(&bytes, ObmDecodeMode::VerifierOnly).unwrap(),
            cert
        );
    }
    cert.blueprint.d_model = 5120;
    assert!(cert.to_verifier_obm_bytes().is_err());
    let bp = &mut cert.blueprint;
    bp.model_id = 2;
    bp.num_layers = 48;
    bp.num_routed_experts = 128;
    bp.num_shared_experts = 1;
    bp.d_ff_dense = 16384;
    bp.d_ff_expert = 8192;
    bp.num_q_heads = 40;
    bp.vocab_size = 202048;
    bp.vocab_padded = 262144;
    bp.irope_chunk_size = 8192;
    cert.sources[0].expert_idx = 127;
    let bytes = cert.to_verifier_obm_bytes().unwrap();
    assert_eq!(
        ObmCertificate::from_obm_bytes(&bytes, ObmDecodeMode::VerifierOnly).unwrap(),
        cert
    );
    cert.sources[0].expert_idx = 128;
    assert!(cert.to_verifier_obm_bytes().is_err());
}

#[test]
fn accepted_manifest_bytes_reencode_exactly_across_profiles_modes_and_flags() {
    for profile_tag in 1..=5 {
        let base = fixture(ArithmeticProfile::from_u8(profile_tag).unwrap());
        for bits in 0..=RegimeFlags::KNOWN_MASK {
            let mut cert = base.clone();
            cert.flags = RegimeFlags::from_bits_checked(bits).unwrap();
            let map = cert.shard_map.as_mut().unwrap();
            if cert.flags.contains(RegimeFlags::M_CACHED) {
                map.shards[0].uri = "file:shards/朧%2eFFT".into();
            } else {
                map.storage_regime = StorageRegime::Stream;
                map.shards.clear();
            }
            cert.blueprint.num_sources = 2;
            let mut second = cert.sources[0].clone();
            second.source_id = 3; // Preserve the wire order [17, 3].
            cert.sources.push(second);
            for (bytes, mode, has_attachment) in [
                (
                    cert.to_obm_bytes().unwrap(),
                    ObmDecodeMode::ProverFull,
                    true,
                ),
                (
                    cert.to_verifier_obm_bytes().unwrap(),
                    ObmDecodeMode::ProverFull,
                    false,
                ),
                (
                    cert.to_verifier_obm_bytes().unwrap(),
                    ObmDecodeMode::VerifierOnly,
                    false,
                ),
            ] {
                // Start from different, still canonical bytes. This checks decode -> encode
                // independently of the values the typed fixture originally emitted.
                let mut wire = bytes;
                wire[86] ^= 0xa5; // First byte of ir_static_digest in Section 0.
                let decoded = ObmCertificate::from_obm_bytes(&wire, mode).unwrap();
                let mut expected = cert.clone();
                expected.blueprint.ir_static_digest[0] ^= 0xa5;
                if !has_attachment {
                    expected.shard_map = None;
                }
                assert_eq!(decoded, expected);
                assert_eq!(decoded.to_obm_bytes().unwrap(), wire);
            }
        }
    }
}

fn update_manifest_length(bytes: &mut [u8]) {
    let len = (bytes.len() - 16) as u64;
    bytes[8..16].copy_from_slice(&len.to_le_bytes());
}

#[test]
fn each_manifest_section_checks_flags_reserved_bytes_and_exact_consumption() {
    let cert = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let public = cert.to_verifier_obm_bytes().unwrap();
    let attached = cert.to_obm_bytes().unwrap();
    let starts = [16, 16 + 8 + 126, public.len(), attached.len()];
    for (id, pair) in starts.windows(2).enumerate() {
        let (start, end) = (pair[0], pair[1]);
        let id = id as u8;
        let decode =
            |bytes: &[u8]| ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::ProverFull);
        let mut bad = attached.clone();
        bad[start + 1] = 1; // Even Section 0 on OBRM has no public-matrix statement flag.
        assert_eq!(
            decode(&bad),
            Err(WireError::UnexpectedSectionFlags {
                section_id: id,
                flags: 1
            })
        );
        for reserved in [[1, 0], [0, 1]] {
            let mut bad = attached.clone();
            bad[start + 2..start + 4].copy_from_slice(&reserved);
            assert_eq!(
                decode(&bad),
                Err(WireError::NonZeroSectionReserved {
                    section_id: id,
                    bytes: reserved
                })
            );
        }

        let mut long = attached.clone();
        long.insert(end, 0x7f);
        let longer_body = (end - start - 8 + 1) as u32;
        long[start + 4..start + 8].copy_from_slice(&longer_body.to_le_bytes());
        update_manifest_length(&mut long);
        assert_eq!(
            decode(&long),
            Err(WireError::TrailingSectionBytes {
                section_id: id,
                remaining: 1
            })
        );

        let mut impossible = attached.clone();
        impossible[start + 4..start + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode(&impossible),
            Err(WireError::UnexpectedEof {
                needed: u32::MAX as usize,
                remaining: attached.len() - start - 8
            })
        );
    }
    let mut trailing = attached;
    trailing.push(0x7f);
    update_manifest_length(&mut trailing);
    assert_eq!(
        ObmCertificate::from_obm_bytes(&trailing, ObmDecodeMode::ProverFull),
        Err(WireError::TrailingPayloadBytes { remaining: 1 })
    );
}

#[test]
fn mandatory_manifest_sections_are_unique_and_precede_local_shards() {
    let cert = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let public = cert.to_verifier_obm_bytes().unwrap();
    let attached = cert.to_obm_bytes().unwrap();
    let header = &public[..16];
    let descriptor = &public[16..150];
    let sources = &public[150..];
    let shards = &attached[public.len()..];
    let malformed = [
        (
            [header, descriptor, shards, sources].concat(),
            WireError::UnexpectedSectionId {
                expected: 1,
                actual: 2,
            },
        ),
        (
            [header, descriptor, descriptor, sources].concat(),
            WireError::UnexpectedSectionId {
                expected: 1,
                actual: 0,
            },
        ),
        (
            [header, sources].concat(),
            WireError::UnexpectedSectionId {
                expected: 0,
                actual: 1,
            },
        ),
        (
            [header, descriptor].concat(),
            WireError::UnexpectedEof {
                needed: 1,
                remaining: 0,
            },
        ),
    ];
    for (mut bytes, expected) in malformed {
        update_manifest_length(&mut bytes);
        for mode in [ObmDecodeMode::ProverFull, ObmDecodeMode::VerifierOnly] {
            assert_eq!(
                ObmCertificate::from_obm_bytes(&bytes, mode),
                Err(expected.clone())
            );
        }
    }
    assert_eq!(
        ObmCertificate::from_obm_bytes(&attached, ObmDecodeMode::VerifierOnly),
        Err(WireError::TrailingPayloadBytes {
            remaining: shards.len()
        })
    );
}

#[test]
fn manifest_vector_counts_check_both_caps_and_remaining_section_bytes() {
    let cert = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let attached = cert.to_obm_bytes().unwrap();
    let public_len = cert.to_verifier_obm_bytes().unwrap().len();
    let descriptor_count = 24 + 40;
    let sources_count = 150 + 8;
    let registration_count = sources_count + 4 + 84;
    let shards_count = public_len + 8 + 1;
    let decode = |bytes: &[u8]| ObmCertificate::from_obm_bytes(bytes, ObmDecodeMode::ProverFull);
    let source_cap = WireLimits::default().max_sources as usize;
    for (pos, max) in [
        (descriptor_count, source_cap),
        (sources_count, source_cap),
        (registration_count, 2 * 1024 * 1024),
        (shards_count, 4096),
    ] {
        let mut bytes = attached.clone();
        bytes[pos..pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode(&bytes),
            Err(WireError::VectorLengthExceeded {
                declared: u32::MAX as usize,
                max_allowed: max
            })
        );
    }
    for (pos, count, needed, remaining) in [
        (sources_count, 2u32, 2 * 84, public_len - sources_count - 4),
        (registration_count, 4, 4, 3),
        (shards_count, 2, 2 * 94, attached.len() - shards_count - 4),
    ] {
        let mut bytes = attached.clone();
        bytes[pos..pos + 4].copy_from_slice(&count.to_le_bytes());
        assert_eq!(
            decode(&bytes),
            Err(WireError::UnexpectedEof { needed, remaining })
        );
    }
}

#[test]
fn attached_manifest_obeys_the_same_inclusive_size_cap_in_both_directions() {
    let cert = fixture(ArithmeticProfile::NativeBf16Ziv);
    let full = cert.to_obm_bytes().unwrap();
    let mut limits = WireLimits {
        max_obm_bytes: full.len(),
        max_sources: 1,
        max_active_rows: 27,
        ..WireLimits::default()
    };
    assert_eq!(cert.to_obm_bytes_with_limits(&limits).unwrap(), full);
    assert_eq!(
        ObmCertificate::from_obm_bytes_with_limits(&full, ObmDecodeMode::ProverFull, &limits)
            .unwrap(),
        cert
    );
    limits.max_obm_bytes -= 1;
    let expected = WireError::PayloadExceedsMaxSize {
        declared: full.len() as u64,
        max_allowed: limits.max_obm_bytes,
    };
    assert_eq!(
        cert.to_obm_bytes_with_limits(&limits),
        Err(expected.clone())
    );
    assert_eq!(
        ObmCertificate::from_obm_bytes_with_limits(&full, ObmDecodeMode::ProverFull, &limits),
        Err(expected)
    );
}
