use super::*;
use oboro_core::{ArithmeticProfile, ChallengePhase, Ext12M31, Ext16M31, ObroHeader, M31_PRIME};

fn profile<F: ExtensionField>() -> ArithmeticProfile {
    if F::DEGREE == 12 {
        ArithmeticProfile::ExactCqis12M31WorldB
    } else {
        ArithmeticProfile::ExactCqis16M31Td
    }
}

fn encoded_roundtrip<F: ExtensionField>(kind: SourceKind) {
    let ids = [7, 8, 9];
    let levels: Vec<_> = [(3, 10), (2, 5), (1, 3)]
        .into_iter()
        .enumerate()
        .map(|(i, (cols, depth))| LigeritoLevelSpec {
            level: i as u8,
            log_rows: 1,
            log_cols: cols,
            blowup_bits: depth - cols,
            q_queries: 1800,
            cap_depth: 2,
        })
        .collect();
    let data: Vec<_> = (0..16)
        .map(|i| {
            if kind == SourceKind::M31 {
                F::from_i64(i + 1)
            } else {
                let limbs: Vec<_> = (0..F::DEGREE)
                    .flat_map(|j| ((i as u32 + 3) * (j as u32 + 1)).to_le_bytes())
                    .collect();
                F::read_le_bytes(&limbs).unwrap()
            }
        })
        .collect();
    let mut columns = encode_rows(10, 8, &data).unwrap();
    if kind == SourceKind::M31 {
        for col in &mut columns {
            *col = col.chunks_exact(F::DEGREE).map(|limbs| limbs[0]).collect();
        }
    }
    let tree = SaltedMerkleTree512::build(ids[0], &columns, vec![[1; 64]; columns.len()]).unwrap();
    let start = || {
        let mut tr = Transcript512::new(b"recursive-body-codec-test");
        tr.absorb_wire_header(
            &ObroHeader::new(
                profile::<F>(),
                RegimeFlags::from_bits_checked(0).unwrap(),
                0,
            )
            .encode(),
        )
        .unwrap();
        tr.absorb_phase1_root(b"registered", &tree.root()).unwrap();
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"row").unwrap();
        (tr, [F::ONE - r, r])
    };
    let (mut tr, rows) = start();
    let folded: Vec<_> = (0..8)
        .map(|k| data[k] * rows[0] + data[8 + k] * rows[1])
        .collect();
    let weights: Vec<_> = (1..=8).map(F::from_i64).collect();
    let value = folded
        .iter()
        .zip(&weights)
        .fold(F::ZERO, |s, (&x, &w)| s + x * w);
    let claim = PublicRecursiveClaim {
        levels: &levels,
        source_ids: &ids,
        source_kind: kind,
        root: tree.root(),
        row_weights: &rows,
        running_weights: &weights,
        value,
    };
    let proof = claim
        .open(
            &mut tr,
            &folded,
            &tree,
            &columns,
            vec![vec![[2; 64]; 32], vec![[3; 64]; 8]],
        )
        .unwrap();
    let lim = WireLimits::default();
    let bytes = proof.encode(&levels, &ids, kind, &lim).unwrap();
    let (mut typed, _) = start();
    let (mut wire, _) = start();
    claim.verify(&mut typed, &proof).unwrap();
    claim.verify_encoded(&mut wire, &bytes, &lim).unwrap();
    // A follow-on barrier draws exactly the same random tape through both entrypoints.
    let after = |mut tr: Transcript512| {
        tr.absorb_pcs_level_root(3, b"after-codec", &[11; 64])
            .unwrap();
        tr.squeeze_query_indices(3, b"check-state", 65536, 8)
            .unwrap()
    };
    assert_eq!(after(typed), after(wire));

    let verify =
        |body: &[u8], limits: &WireLimits| claim.verify_encoded(&mut start().0, body, limits);
    let tight = WireLimits {
        max_obp_bytes: bytes.len(),
        ..lim
    };
    verify(&bytes, &tight).unwrap();
    let short = WireLimits {
        max_obp_bytes: bytes.len() - 1,
        ..lim
    };
    assert!(matches!(
        verify(&bytes, &short),
        Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize { .. }))
    ));
    assert!(proof.encode(&levels, &ids, kind, &short).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(matches!(
        verify(&trailing, &lim),
        Err(VerifyError::Wire(WireError::TrailingPayloadBytes {
            remaining: 1
        }))
    ));
    let segment_len = proof.reductions[0]
        .predecessor_opening
        .structural_bytes(&lim)
        .unwrap();
    let first_round = 64 + segment_len;
    let second_root = first_round + 3 * F::WIRE_BYTES;
    let terminal = second_root
        + 64
        + proof.reductions[1]
            .predecessor_opening
            .structural_bytes(&lim)
            .unwrap()
        + 3 * F::WIRE_BYTES;
    for cut in [
        0,
        63,
        64,
        first_round,
        second_root,
        terminal,
        bytes.len() - 1,
    ] {
        assert!(verify(&bytes[..cut], &lim).is_err());
    }
    // Successor-root changes alter the authenticated predecessor queries.
    // The opening carries just the canonical Q44 frontier, salts and columns.
    for offset in [
        0,
        64,
        64 + 10,
        second_root,
        terminal + 2 * F::WIRE_BYTES,
        bytes.len() - 1,
    ] {
        let mut altered = bytes.clone();
        altered[offset] ^= 1;
        assert!(
            verify(&altered, &lim).is_err(),
            "accepted byte mutation at {offset}"
        );
    }
    for offset in [first_round + 4 * (F::DEGREE - 1), terminal] {
        let mut malformed = bytes.clone();
        malformed[offset..offset + 4].copy_from_slice(&M31_PRIME.to_le_bytes());
        assert!(matches!(
            verify(&malformed, &lim),
            Err(VerifyError::MalformedPayload {
                reason: "noncanonical recursive extension scalar"
            })
        ));
    }
    for policy in [
        WireLimits {
            max_sumcheck_rounds: 0,
            ..lim
        },
        WireLimits {
            max_sumcheck_blocks: 1,
            ..lim
        },
        WireLimits {
            max_q44_unique_leaves: 1,
            ..lim
        },
        WireLimits {
            max_active_rows: 1,
            ..lim
        },
        WireLimits {
            max_q44_siblings: 0,
            ..lim
        },
    ] {
        assert!(verify(&bytes, &policy).is_err());
        assert!(proof.encode(&levels, &ids, kind, &policy).is_err());
    }
    assert!(proof.encode(&levels, &[7, 9, 8], kind, &lim).is_err());
    let mut extra = proof;
    extra.reductions[0].rounds.push([F::ZERO; 3]);
    assert!(extra.encode(&levels, &ids, kind, &lim).is_err());
}

#[test]
fn same_transcript_and_canonical_bounded_bytes_in_both_fields() {
    encoded_roundtrip::<Ext12M31>(SourceKind::Extension);
    encoded_roundtrip::<Ext16M31>(SourceKind::M31);
}

#[test]
fn compact_recursive_body_omits_l0_padding_packs_31bit_and_enforces_guards() {
    type F = Ext16M31;
    // L0: log_rows = 3 -> 8 physical rows; d_w = 3 (D* = 4), H = 2, H_occ = 1 -> 3 of 8 rows occupied!
    let layout = CompactL0Layout {
        logical_digits: 3,
        high_stride: 2,
        occupied_high: 1,
    };
    let ids = [11, 12, 13];
    let levels = vec![
        LigeritoLevelSpec {
            level: 0,
            log_rows: 3,
            log_cols: 3,
            blowup_bits: 2,
            q_queries: 1800,
            cap_depth: 2,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 2,
            blowup_bits: 2,
            q_queries: 1800,
            cap_depth: 2,
        },
        LigeritoLevelSpec {
            level: 2,
            log_rows: 1,
            log_cols: 1,
            blowup_bits: 2,
            q_queries: 1800,
            cap_depth: 2,
        },
    ];
    // Build 8 M31 rows of width 8 where only physical rows d*2+0 for d in 0..3 are nonzero.
    let mut data = vec![F::ZERO; 8 * 8];
    for d in 0..3 {
        let phys = d * 2;
        for c in 0..8 {
            data[phys * 8 + c] = F::from_i64((d * 17 + c * 3 + 1) as i64);
        }
    }
    let mut columns = encode_rows(5, 8, &data).unwrap();
    for col in &mut columns {
        *col = col.chunks_exact(F::DEGREE).map(|limbs| limbs[0]).collect();
    }
    let tree = SaltedMerkleTree512::build(ids[0], &columns, vec![[1; 64]; columns.len()]).unwrap();
    let start = |zk: bool| {
        let mut tr = Transcript512::new(b"compact-recursive-codec-test");
        let flags =
            RegimeFlags::from_bits_checked(if zk { RegimeFlags::ZK_TV0 } else { 0 }).unwrap();
        tr.absorb_wire_header(&ObroHeader::new(profile::<F>(), flags, 0).encode())
            .unwrap();
        tr.absorb_phase1_root(b"registered", &tree.root()).unwrap();
        let r0: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"r0").unwrap();
        let r1: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"r1").unwrap();
        let r2: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"r2").unwrap();
        (tr, row_equality(&[r0, r1, r2]))
    };
    let (mut tr, rows) = start(false);
    let mut folded = vec![F::ZERO; 8];
    for (r, &rw) in rows.iter().enumerate() {
        for c in 0..8 {
            folded[c] += data[r * 8 + c] * rw;
        }
    }
    let weights: Vec<_> = (1..=8).map(F::from_i64).collect();
    let value = folded
        .iter()
        .zip(&weights)
        .fold(F::ZERO, |s, (&x, &w)| s + x * w);
    let claim = PublicRecursiveClaim {
        levels: &levels,
        source_ids: &ids,
        source_kind: SourceKind::M31,
        root: tree.root(),
        row_weights: &rows,
        running_weights: &weights,
        value,
    };
    let proof = claim
        .open(
            &mut tr,
            &folded,
            &tree,
            &columns,
            vec![vec![[2; 64]; 16], vec![[3; 64]; 8]],
        )
        .unwrap();
    let lim = WireLimits::default();
    let std_bytes = proof.encode(&levels, &ids, SourceKind::M31, &lim).unwrap();
    let compact = proof
        .encode_compact(&levels, &ids, SourceKind::M31, Some(layout), &lim)
        .unwrap();
    assert!(compact.len() < std_bytes.len());

    // Exact transcript equivalence between typed, standard wire, and compact wire.
    let (mut t_std, _) = start(false);
    let (mut t_cmp, _) = start(false);
    claim.verify_encoded(&mut t_std, &std_bytes, &lim).unwrap();
    claim
        .verify_encoded_compact(&mut t_cmp, &compact, Some(layout), &lim)
        .unwrap();
    let after = |mut tr: Transcript512| {
        tr.absorb_pcs_level_root(3, b"after", &[9; 64]).unwrap();
        tr.squeeze_query_indices(3, b"check", 65536, 8).unwrap()
    };
    assert_eq!(after(t_std), after(t_cmp));

    // Reject L0 zero-row omission on SourceKind::Extension and on ZK_TV0 transcripts.
    assert!(validate_recursive_geometry_compact::<F>(
        &levels,
        &ids,
        SourceKind::Extension,
        Some(layout),
        &lim
    )
    .is_err());
    assert!(proof
        .encode_compact(&levels, &ids, SourceKind::Extension, Some(layout), &lim)
        .is_err());
    let ext_claim = PublicRecursiveClaim {
        source_kind: SourceKind::Extension,
        ..claim
    };
    assert!(ext_claim
        .verify_encoded_compact(&mut start(false).0, &compact, Some(layout), &lim)
        .is_err());
    assert!(matches!(
        claim.verify_encoded_compact(&mut start(true).0, &compact, Some(layout), &lim),
        Err(VerifyError::ConfidentialProfileUnavailable)
    ));

    // Reject truncation, trailing byte, and tight byte cap.
    assert!(claim
        .verify_encoded_compact(
            &mut start(false).0,
            &compact[..compact.len() - 1],
            Some(layout),
            &lim
        )
        .is_err());
    let mut with_tail = compact.clone();
    with_tail.push(0);
    assert!(claim
        .verify_encoded_compact(&mut start(false).0, &with_tail, Some(layout), &lim)
        .is_err());
    let short_lim = WireLimits {
        max_obp_bytes: compact.len() - 1,
        ..lim
    };
    assert!(claim
        .verify_encoded_compact(&mut start(false).0, &compact, Some(layout), &short_lim)
        .is_err());

    // Inject noncanonical M31_PRIME (31 ones) into L0 packed cells -> NonCanonicalM31.
    let seg0 = &proof.reductions[0].predecessor_opening;
    let l0_cells_offset = 64 + (seg0.dedup_siblings.len() + seg0.leaf_salts.len()) * 64;
    let mut prime_forged = compact.clone();
    prime_forged[l0_cells_offset] = 0xff;
    prime_forged[l0_cells_offset + 1] = 0xff;
    prime_forged[l0_cells_offset + 2] = 0xff;
    prime_forged[l0_cells_offset + 3] |= 0x7f;
    assert!(matches!(
        claim.verify_encoded_compact(&mut start(false).0, &prime_forged, Some(layout), &lim),
        Err(VerifyError::Wire(WireError::NonCanonicalM31 {
            raw: M31_PRIME
        }))
    ));
}

#[test]
fn compact_preflight_excludes_the_restored_bitmap() {
    let levels = [
        LigeritoLevelSpec {
            level: 0,
            log_rows: 1,
            log_cols: 2,
            blowup_bits: 22,
            q_queries: 700,
            cap_depth: 0,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 1,
            blowup_bits: 1,
            q_queries: 1800,
            cap_depth: 2,
        },
    ];
    // Even 700 disjoint paths plus the tail fit. The absent bitmap alone
    // would cost 2 MiB. Replay checks its expansion against the caller cap.
    let wire = WireLimits {
        max_obp_bytes: 700 * (24 * 64 + 64 + 8) + 2048,
        ..WireLimits::default()
    };
    let ids = [21, 22];
    let kind = SourceKind::M31;
    validate_recursive_geometry_compact::<Ext16M31>(&levels, &ids, kind, None, &wire).unwrap();
    assert!(validate_recursive_geometry::<Ext16M31>(&levels, &ids, kind, &wire).is_err());
}
