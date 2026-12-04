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
