use super::*;
use oboro_core::wire::{IoDescriptors, PublicRequestIo};
use oboro_core::{RegimeFlags, M31, M31_PRIME};

fn statement(batch: usize) -> PublicStatement {
    PublicStatement {
        session_id: [0; 32],
        trie_edge_id: [0; 32],
        e_epoch: 64,
        t_new: 1,
        t_ctx: 0,
        t_chk: 1,
        world_b_numerator: 1,
        model_manifest_digest: [0; 64],
        ir_static_digest: [0; 64],
        lut_digest: [0; 64],
        rope_2d_root: [0; 64],
        kv_sys_root: [0; 64],
        kv_prev_root: [0; 64],
        kv_next_root: [0; 64],
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PPub(vec![
            PublicRequestIo {
                prompt_tokens: vec![],
                checked_claims: vec![(0, 0)],
            };
            batch
        ]),
    }
}

fn header(profile: ArithmeticProfile) -> ObroHeader {
    ObroHeader::new(profile, RegimeFlags::default_zk_cached(), 0)
}

fn scalar(profile: ArithmeticProfile) -> ExtScalar {
    let limb = |i| M31::from_i64(i as i64 + 7);
    if profile == ArithmeticProfile::ExactCqis16M31Td {
        ExtScalar::Ext16(Ext16M31::from_m31_limbs(std::array::from_fn(limb)))
    } else {
        ExtScalar::Ext12(Ext12M31::from_m31_limbs(std::array::from_fn(limb)))
    }
}

fn block(value: ExtScalar) -> SumcheckBlockWire {
    SumcheckBlockWire {
        block_id: 0x0102_0304,
        degree: 2,
        num_rounds: 1,
        round_evaluations: vec![value; 3],
        psc_evaluations: vec![value; 3],
        delta_ood: value,
    }
}

fn iop(value: ExtScalar) -> BlindedIop {
    BlindedIop {
        stele_u_commitments: vec![[0xc1; 64]],
        psc_commitments: vec![[0xc2; 64]],
        virtual_digit_claims: vec![value; 2],
        sumcheck_blocks: vec![block(value)],
        bdt_gkr_transcript: BdtGkrWire,
    }
}

fn recursive(value: ExtScalar) -> RecursivePcs {
    RecursivePcs {
        level_roots: vec![
            PcsLevelRootWire {
                level_idx: 0,
                tree_depth: 23,
                root: [30; 64],
            },
            PcsLevelRootWire {
                level_idx: 1,
                tree_depth: 10,
                root: [31; 64],
            },
        ],
        coupled_u1_rows: vec![CoupledU1RowWire {
            source_tag: 0x0203_0405,
            log_cols_c: 1,
            row: vec![value; 2],
        }],
    }
}

#[test]
fn scalar_encodings_and_section_shapes_match_all_five_profiles() {
    let stmt = statement(2);
    let limits = WireLimits::default();
    for tag in 1..=5 {
        let p = ArithmeticProfile::from_u8(tag).unwrap();
        let hdr = header(p);
        let x = scalar(p);
        let width = if tag == 2 { 64 } else { 48 };
        let limb_bytes: Vec<_> = (7u32..7 + width as u32 / 4)
            .flat_map(u32::to_le_bytes)
            .collect();

        let roots = Phase1Roots {
            wit_roots: vec![[11; 64], [12; 64]],
            kv_delta_roots: vec![[13; 64]],
            rolling_weight_roots: vec![RollingRootBinding {
                source_id: 14,
                root: [15; 64],
                w_bind: x,
            }],
        };
        let bytes = roots.encode_section_body(&hdr, &stmt, &limits).unwrap();
        assert_eq!(bytes.len(), 12 + 3 * 64 + 4 + 64 + width);
        assert_eq!(&bytes[..4], &2u32.to_le_bytes());
        assert_eq!(&bytes[bytes.len() - width..], limb_bytes);
        assert_eq!(
            Phase1Roots::decode_section_body(WireCursor::new(&bytes), &hdr, &stmt, &limits),
            Ok(roots)
        );

        let s = iop(x);
        let bytes = s.encode_section_body(&hdr, &stmt, &limits).unwrap();
        assert_eq!(
            bytes.len(),
            2 * (4 + 64) + 4 + 2 * width + 4 + 6 + 3 * width + 4 + 3 * width + width + 12
        );
        assert_eq!(&bytes[140..140 + width], limb_bytes);
        let off = 2 * (4 + 64) + 4 + 2 * width;
        assert_eq!(&bytes[off..off + 10], &[1, 0, 0, 0, 4, 3, 2, 1, 2, 1]);
        assert_eq!(
            &bytes[off + 10 + 3 * width..off + 14 + 3 * width],
            &3u32.to_le_bytes()
        );
        assert_eq!(&bytes[bytes.len() - 12..], &[0; 12]);
        assert_eq!(
            BlindedIop::decode_section_body(WireCursor::new(&bytes), &hdr, &stmt, &limits),
            Ok(s)
        );

        let r = recursive(x);
        let bytes = r.encode_section_body(&hdr, &stmt, &limits).unwrap();
        assert_eq!(&bytes[4..6], &[0, 23]);
        assert_eq!(&bytes[70..72], &[1, 10]);
        let off = 4 + 2 * 66;
        assert_eq!(
            &bytes[off..off + 13],
            &[1, 0, 0, 0, 5, 4, 3, 2, 1, 2, 0, 0, 0]
        );
        assert_eq!(&bytes[off + 13 + width..], limb_bytes);
        assert_eq!(
            RecursivePcs::decode_section_body(WireCursor::new(&bytes), &hdr, &stmt, &limits),
            Ok(r)
        );
    }
}

#[test]
fn phase_roots_bind_batch_rotation_and_routing() {
    let hdr = header(ArithmeticProfile::ExactCqis12M31WorldB);
    let limits = WireLimits::default();
    let mut stmt = statement(2);
    let mut roots = Phase1Roots {
        wit_roots: vec![[1; 64], [2; 64]],
        ..Default::default()
    };
    assert!(roots.validate_rolling_epoch(63, 64).is_ok());
    assert!(roots.validate_rolling_epoch(64, 64).is_err());
    let binding = RollingRootBinding {
        source_id: 1,
        root: [3; 64],
        w_bind: scalar(hdr.profile),
    };
    roots.rolling_weight_roots.push(binding.clone());
    assert!(roots.validate_rolling_epoch(63, 64).is_err());
    assert!(roots.validate_rolling_epoch(64, 64).is_ok());
    roots.rolling_weight_roots.push(binding);
    assert!(roots.encode_section_body(&hdr, &stmt, &limits).is_err());
    roots.rolling_weight_roots.pop();
    for degenerate in [Ext12M31::ZERO, Ext12M31::ONE] {
        roots.rolling_weight_roots[0].w_bind = ExtScalar::Ext12(degenerate);
        assert!(roots.encode_section_body(&hdr, &stmt, &limits).is_err());
    }
    roots.rolling_weight_roots.clear();
    let short = roots.encode_section_body(&hdr, &stmt, &limits).unwrap();
    assert!(Phase1Roots::decode_section_body(
        WireCursor::new(&short),
        &hdr,
        &statement(3),
        &limits
    )
    .is_err());
    stmt.e_epoch = 0;
    let mut phase2 = Phase2Roots {
        mu_stack_roots: vec![[4; 64]],
        vocab_pushforward_roots: vec![],
        moe_pushforward_roots: vec![[5; 64]; 24],
    };
    assert!(phase2.encode_section_body(&hdr, &stmt, &limits).is_err());
    stmt.moe_sub_mode = MoeSubMode::MoePrivateZk;
    stmt.t_new = 70;
    let routed_hdr = ObroHeader::new(
        hdr.profile,
        RegimeFlags::from_bits_checked(RegimeFlags::ACTIVE_MOE | RegimeFlags::ZK_TV0).unwrap(),
        0,
    );
    let bytes = phase2
        .encode_section_body(&routed_hdr, &stmt, &limits)
        .unwrap();
    assert_eq!(
        Phase2Roots::decode_section_body(WireCursor::new(&bytes), &routed_hdr, &stmt, &limits),
        Ok(phase2.clone())
    );
    assert!(Phase2Roots::decode_section_body(
        WireCursor::new(&bytes),
        &hdr,
        &statement(2),
        &limits
    )
    .is_err());
    phase2.moe_pushforward_roots.pop();
    assert!(phase2
        .encode_section_body(&routed_hdr, &stmt, &limits)
        .is_err());
    phase2 = Phase2Roots::default();
    phase2.vocab_pushforward_roots.resize(9, [42; 64]);
    assert!(phase2
        .encode_section_body(&routed_hdr, &stmt, &limits)
        .is_err());
}

#[test]
fn unsupported_bdt_fields_and_invalid_sumchecks_stop_at_decode() {
    let hdr = header(ArithmeticProfile::NativeBf16Ziv);
    let stmt = statement(2);
    let limits = WireLimits::default();
    let x = scalar(hdr.profile);
    let mut s = iop(x);
    let bytes = s.encode_section_body(&hdr, &stmt, &limits).unwrap();
    let decode = |bytes: &[u8]| {
        BlindedIop::decode_section_body(WireCursor::new(bytes), &hdr, &stmt, &limits)
    };
    for offset in [12, 8, 4] {
        let mut bad = bytes.clone();
        let j = bad.len() - offset;
        bad[j] = 1;
        assert_eq!(
            decode(&bad),
            Err(invalid("nonempty BDT-GKR transcript is unsupported"))
        );
    }
    let mut bad_limb = bytes.clone();
    bad_limb[140..144].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert_eq!(
        decode(&bad_limb),
        Err(WireError::NonCanonicalM31 { raw: M31_PRIME })
    );
    let block_offset = 2 * (4 + 64) + 4 + 2 * 48 + 4;
    for (offset, byte) in [(4, 0), (4, 7), (5, 31)] {
        let mut bad = bytes.clone();
        bad[block_offset + offset] = byte;
        assert!(decode(&bad).is_err());
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert_eq!(
        decode(&trailing),
        Err(WireError::TrailingSectionBytes {
            section_id: 3,
            remaining: 1
        })
    );
    assert!(s.validate_claim_slots(2, 1).is_ok());
    assert!(s.validate_claim_slots(2, 2).is_err());
    assert!(s.validate_claim_slots(usize::MAX, 2).is_err());
    s.virtual_digit_claims.pop();
    assert!(s.encode_section_body(&hdr, &stmt, &limits).is_err());
    s.virtual_digit_claims.push(x);
    s.sumcheck_blocks.push(block(x));
    assert!(s.encode_section_body(&hdr, &stmt, &limits).is_err());
    s.sumcheck_blocks.pop();
    s.sumcheck_blocks[0].round_evaluations.pop();
    assert!(s.encode_section_body(&hdr, &stmt, &limits).is_err());
    let other = header(ArithmeticProfile::ExactCqis16M31Td);
    assert!(matches!(
        iop(x).encode_section_body(&other, &stmt, &limits),
        Err(WireError::ProfileScalarWidthMismatch {
            expected: 64,
            remaining: 48
        })
    ));
}

#[test]
fn recursive_rows_require_ordered_levels_and_exact_bounded_dimensions() {
    let hdr = header(ArithmeticProfile::ExactCqis16M31Td);
    let limits = WireLimits::default();
    let stmt = statement(1);
    let mut r = recursive(scalar(hdr.profile));
    let bytes = r.encode_section_body(&hdr, &stmt, &limits).unwrap();
    let decode = |bytes: &[u8]| {
        RecursivePcs::decode_section_body(WireCursor::new(bytes), &hdr, &stmt, &limits)
    };
    for (offset, byte) in [(4, 1), (70, 0), (71, 31), (144, 23), (145, 1)] {
        let mut bad = bytes.clone();
        bad[offset] = byte;
        assert!(decode(&bad).is_err(), "offset {offset}");
    }
    let mut bad = bytes.clone();
    bad[145..149].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        decode(&bad),
        Err(WireError::VectorLengthExceeded { .. })
    ));
    assert!(decode(&bytes[..bytes.len() - 1]).is_err());
    let mut more = bytes;
    more.push(1);
    assert_eq!(
        decode(&more),
        Err(WireError::TrailingSectionBytes {
            section_id: 4,
            remaining: 1
        })
    );
    r.coupled_u1_rows.push(r.coupled_u1_rows[0].clone());
    assert!(r.encode_section_body(&hdr, &stmt, &limits).is_err());
    r.coupled_u1_rows.pop();
    r.coupled_u1_rows[0].row.clear();
    assert!(r.encode_section_body(&hdr, &stmt, &limits).is_err());

    let max_rounds = WireLimits {
        max_sumcheck_rounds: 0,
        ..limits
    };
    assert!(iop(scalar(hdr.profile))
        .encode_section_body(&hdr, &stmt, &max_rounds)
        .is_err());
}
