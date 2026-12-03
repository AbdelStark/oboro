//! RFC-0001 container framing and authenticated Q44 data across arithmetic profiles.

use oboro_core::wire::{
    IoDescriptors, MoeSubMode, PrivateRequestIo, PublicRequestIo, PublicStatement,
};
use oboro_core::{
    ArithmeticProfile, Ext12M31, Ext16M31, ExtScalar, RegimeFlags, WireError, WireLimits, M31,
    M31_PRIME,
};
use oboro_pcs::wire::proof::ObpProof;
use oboro_pcs::wire::sections::{
    BlindedIop, CoupledU1RowWire, PcsLevelRootWire, Phase1Roots, Phase2Roots, RecursivePcs,
    SumcheckBlockWire,
};
use oboro_pcs::wire::{ProofStatement, Q44DeduplicatedProof, VerifyError};
use oboro_pcs::{Q44SegmentGeometry, SaltedMerkleTree512};

const GEOMETRY: Q44SegmentGeometry = Q44SegmentGeometry {
    source_id: 23,
    active_rows: 2,
    tree_depth: 3,
    cap_depth: 2,
};
const QUERIES: [usize; 3] = [6, 2, 6];

fn fixture(profile: ArithmeticProfile) -> (ObpProof, [u8; 64]) {
    let columns: Vec<_> = (0..8)
        .map(|i| vec![M31::new(i), M31::new(i + 100)])
        .collect();
    let salts = (0..8u8).map(|i| [51 + i; 64]).collect();
    let tree = SaltedMerkleTree512::build(GEOMETRY.source_id, &columns, salts).unwrap();
    let root = tree.root();
    let segment = tree
        .open_q44(GEOMETRY.cap_depth, &QUERIES, &columns)
        .unwrap();
    let scalar = match profile {
        ArithmeticProfile::ExactCqis16M31Td => {
            ExtScalar::Ext16(Ext16M31::from_m31_limbs([M31::new(31); 16]))
        }
        _ => ExtScalar::Ext12(Ext12M31::from_m31_limbs([M31::new(31); 12])),
    };
    let statement = PublicStatement {
        session_id: [1; 32],
        trie_edge_id: [0; 32],
        e_epoch: 0,
        t_new: 3,
        t_ctx: 1024,
        t_chk: 1,
        world_b_numerator: 347_463,
        model_manifest_digest: [9; 64],
        ir_static_digest: [10; 64],
        lut_digest: [11; 64],
        rope_2d_root: [12; 64],
        kv_sys_root: [0; 64],
        kv_prev_root: [13; 64],
        kv_next_root: [14; 64],
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
            prompt_tokens: vec![4, 5],
            checked_claims: vec![(2, 7)],
        }]),
    };
    let proof = ObpProof {
        profile,
        flags: RegimeFlags::default_zk_cached(),
        statement: statement.into(),
        phase1: Phase1Roots {
            wit_roots: vec![root],
            ..Default::default()
        },
        phase2: Phase2Roots {
            mu_stack_roots: vec![[21; 64]],
            ..Default::default()
        },
        iop: BlindedIop {
            stele_u_commitments: vec![[22; 64]],
            psc_commitments: vec![[24; 64]],
            virtual_digit_claims: vec![scalar; 2],
            sumcheck_blocks: vec![SumcheckBlockWire {
                block_id: 5,
                degree: 2,
                num_rounds: 1,
                round_evaluations: vec![scalar; 3],
                psc_evaluations: vec![scalar; 3],
                delta_ood: scalar,
            }],
            ..Default::default()
        },
        pcs: RecursivePcs {
            level_roots: vec![PcsLevelRootWire {
                level_idx: 0,
                tree_depth: 3,
                root,
            }],
            coupled_u1_rows: vec![CoupledU1RowWire {
                source_tag: GEOMETRY.source_id,
                log_cols_c: 1,
                row: vec![scalar; 2],
            }],
        },
        openings: Q44DeduplicatedProof {
            segments: vec![segment],
        },
    };
    (proof, root)
}

// Read the envelope independently of the production cursor and require all six bodies.
fn section_starts(bytes: &[u8]) -> [usize; 7] {
    assert_eq!(&bytes[..5], b"OBRO\x01");
    assert_eq!(
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        (bytes.len() - 16) as u64
    );
    let mut starts = [16; 7];
    for id in 0..6 {
        let start = starts[id];
        assert_eq!(&bytes[start..start + 4], &[id as u8, 0, 0, 0]);
        let length = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap()) as usize;
        starts[id + 1] = start + 8 + length;
    }
    assert_eq!(starts[6], bytes.len());
    starts
}

fn update_payload_length(bytes: &mut [u8]) {
    let len = (bytes.len() - 16) as u64;
    bytes[8..16].copy_from_slice(&len.to_le_bytes());
}

// Preserve the later sections and give both enclosing lengths their exact new values.
fn with_section_body(bytes: &[u8], start: usize, end: usize, body: &[u8]) -> Vec<u8> {
    let mut result = bytes[..start + 4].to_vec();
    result.extend_from_slice(&(body.len() as u32).to_le_bytes());
    result.extend_from_slice(body);
    result.extend_from_slice(&bytes[end..]);
    update_payload_length(&mut result);
    result
}

#[test]
fn six_sections_round_trip_and_authenticate_opened_cells_in_each_profile() {
    for tag in 1..=5 {
        let profile = ArithmeticProfile::from_u8(tag).unwrap();
        let (proof, root) = fixture(profile);
        let bytes = proof.to_obp_bytes().unwrap();
        let starts = section_starts(&bytes);
        assert_eq!(bytes[5], tag);
        let width = if tag == 2 { 64 } else { 48 };
        // Section 4 contains one level record (66 B) and one counted two-scalar row.
        assert_eq!(
            starts[5] - starts[4],
            8 + 4 + 66 + 4 + 4 + 1 + 4 + 2 * width
        );
        let section5 = &bytes[starts[5] + 8..];
        assert_eq!(&section5[..4], &1u32.to_le_bytes());
        assert_eq!(&section5[4..8], &GEOMETRY.source_id.to_le_bytes());
        let decoded = ObpProof::from_obp_bytes(&bytes, true).unwrap();
        assert_eq!(decoded, proof);
        assert_eq!(decoded.to_obp_bytes().unwrap(), bytes);
        assert_eq!(decoded.phase1.wit_roots, [root]);
        assert_eq!(decoded.pcs.level_roots[0].root, root);
        let opened = &decoded.openings.segments[0];
        assert_eq!(
            opened.opened_columns,
            vec![
                vec![M31::new(2), M31::new(102)],
                vec![M31::new(6), M31::new(106)]
            ]
        );
        opened
            .verify_segment(GEOMETRY, &QUERIES, &root, &WireLimits::default())
            .unwrap();
    }
}

#[test]
fn legal_regimes_and_request_descriptors_round_trip_in_complete_proof_containers() {
    let (mut proof, _) = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    // Two distinct request descriptors exercise both B-Async and B-Sync.
    proof.phase1.wit_roots.push([77; 64]);
    proof.iop.virtual_digit_claims.extend([
        ExtScalar::Ext12(Ext12M31::ZERO),
        ExtScalar::Ext12(Ext12M31::ONE),
    ]);
    let public = IoDescriptors::PPub(
        (0..2)
            .map(|i| PublicRequestIo {
                prompt_tokens: vec![4 + i],
                checked_claims: vec![(2, 7 + i)],
            })
            .collect(),
    );
    let private = IoDescriptors::PZk(
        (0..2)
            .map(|i| PrivateRequestIo {
                io_commitment: [80 + i; 64],
                padded_t_act: 8 << i,
            })
            .collect(),
    );

    use MoeSubMode::{DenseNone, MoeActiveTouch, MoePrivateZk};
    let zk = RegimeFlags::ZK_TV0;
    let moe = RegimeFlags::ACTIVE_MOE;
    for (mode_bits, routing, io) in [
        (0, DenseNone, &public),
        (zk, DenseNone, &public),
        (zk, DenseNone, &private),
        (moe, MoeActiveTouch, &public),
        (moe | zk, MoeActiveTouch, &public),
        (moe | zk, MoeActiveTouch, &private),
        (moe | zk, MoePrivateZk, &public),
        (moe | zk, MoePrivateZk, &private),
    ] {
        let ProofStatement::Inference(statement) = &mut proof.statement else {
            panic!("expected inference fixture");
        };
        statement.moe_sub_mode = routing;
        statement.io_descriptors = io.clone();
        for storage in [0, RegimeFlags::M_CACHED] {
            for batch in [0, RegimeFlags::B_SYNC] {
                let bits = mode_bits | storage | batch;
                proof.flags = RegimeFlags::from_bits_checked(bits).unwrap();
                let bytes = proof.to_obp_bytes().unwrap();
                assert_eq!(bytes[6], bits);
                let decoded = ObpProof::from_obp_bytes(&bytes, mode_bits & zk != 0).unwrap();
                assert_eq!(decoded, proof);
                assert_eq!(decoded.to_obp_bytes().unwrap(), bytes);
            }
        }
    }
}

#[test]
fn section_ids_boundaries_and_byte_budget_are_exact() {
    let (proof, _) = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let bytes = proof.to_obp_bytes().unwrap();
    let starts = section_starts(&bytes);
    let exact = WireLimits {
        max_obp_bytes: bytes.len(),
        ..Default::default()
    };
    assert_eq!(proof.to_obp_bytes_with_limits(&exact).unwrap(), bytes);
    assert_eq!(
        ObpProof::from_obp_bytes_with_limits(&bytes, true, &exact).unwrap(),
        proof
    );
    let short = WireLimits {
        max_obp_bytes: bytes.len() - 1,
        ..exact
    };
    assert!(proof.to_obp_bytes_with_limits(&short).is_err());
    assert!(matches!(
        ObpProof::from_obp_bytes_with_limits(&bytes, true, &short),
        Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize { .. }))
    ));

    // Swap two entire sections while preserving the original, correct outer length.
    let mut swapped = bytes[..starts[1]].to_vec();
    swapped.extend_from_slice(&bytes[starts[2]..starts[3]]);
    swapped.extend_from_slice(&bytes[starts[1]..starts[2]]);
    swapped.extend_from_slice(&bytes[starts[3]..]);
    assert_eq!(
        ObpProof::from_obp_bytes(&swapped, true),
        Err(VerifyError::Wire(WireError::UnexpectedSectionId {
            expected: 1,
            actual: 2
        }))
    );

    let mut duplicate = bytes.clone();
    duplicate.splice(
        starts[2]..starts[2],
        bytes[starts[1]..starts[2]].iter().copied(),
    );
    update_payload_length(&mut duplicate);
    assert_eq!(
        ObpProof::from_obp_bytes(&duplicate, true),
        Err(VerifyError::Wire(WireError::UnexpectedSectionId {
            expected: 2,
            actual: 1
        }))
    );
    let mut missing_last = bytes[..starts[5]].to_vec();
    update_payload_length(&mut missing_last);
    assert_eq!(
        ObpProof::from_obp_bytes(&missing_last, true),
        Err(VerifyError::Wire(WireError::UnexpectedEof {
            needed: 1,
            remaining: 0
        }))
    );

    for id in 0..6 {
        let start = starts[id];
        let end = starts[id + 1];
        let mut bad = bytes.clone();
        bad[start + 1] = 2;
        assert_eq!(
            ObpProof::from_obp_bytes(&bad, true),
            Err(VerifyError::Wire(WireError::UnexpectedSectionFlags {
                section_id: id as u8,
                flags: 2
            }))
        );
        for reserved in [[1, 0], [0, 0x80]] {
            let mut bad = bytes.clone();
            bad[start + 2..start + 4].copy_from_slice(&reserved);
            assert_eq!(
                ObpProof::from_obp_bytes(&bad, true),
                Err(VerifyError::Wire(WireError::NonZeroSectionReserved {
                    section_id: id as u8,
                    bytes: reserved,
                }))
            );
        }

        let mut truncated = bytes[..end - 1].to_vec();
        update_payload_length(&mut truncated);
        assert!(matches!(
            ObpProof::from_obp_bytes(&truncated, true),
            Err(VerifyError::Wire(WireError::UnexpectedEof { .. }))
        ));

        let body = &bytes[start + 8..end];
        let short_body = with_section_body(&bytes, start, end, &body[..body.len() - 1]);
        assert!(
            matches!(
                ObpProof::from_obp_bytes(&short_body, true),
                Err(VerifyError::Wire(WireError::UnexpectedEof { .. }))
            ),
            "Section {id} must not consume the next envelope"
        );
        let extra = with_section_body(&bytes, start, end, &[body, &[0xff]].concat());
        assert_eq!(
            ObpProof::from_obp_bytes(&extra, true),
            Err(VerifyError::Wire(WireError::TrailingSectionBytes {
                section_id: id as u8,
                remaining: 1
            }))
        );
    }
    let mut outside = bytes;
    outside.push(0);
    assert!(matches!(
        ObpProof::from_obp_bytes(&outside, true),
        Err(VerifyError::Wire(WireError::PayloadLengthMismatch { .. }))
    ));
    update_payload_length(&mut outside);
    assert_eq!(
        ObpProof::from_obp_bytes(&outside, true),
        Err(VerifyError::Wire(WireError::TrailingPayloadBytes {
            remaining: 1
        }))
    );
}

#[test]
fn field_boundary_words_in_section_three_and_five_round_trip_or_reject_exactly() {
    for (profile, limbs) in [
        (ArithmeticProfile::ExactCqis12M31WorldB, 12),
        (ArithmeticProfile::ExactCqis16M31Td, 16),
    ] {
        let (proof, _) = fixture(profile);
        let bytes = proof.to_obp_bytes().unwrap();
        let starts = section_starts(&bytes);
        // Section 3 begins with two counted, one-digest mask tables and the claim count.
        let first_claim = starts[3] + 8 + 2 * (4 + 64) + 4;
        // Section 5 ends with the flattened, base-field opened columns.
        let last_cell = starts[6] - 4;
        for (offset, original) in [
            (first_claim, 31_u32),
            (first_claim + 4 * (limbs - 1), 31),
            (last_cell, 106),
        ] {
            assert_eq!(&bytes[offset..offset + 4], &original.to_le_bytes());
            for raw in [0, M31_PRIME - 1, M31_PRIME, 0x8000_0000] {
                let mut wire = bytes.clone();
                wire[offset..offset + 4].copy_from_slice(&raw.to_le_bytes());
                let decoded = ObpProof::from_obp_bytes(&wire, true);
                if raw < M31_PRIME {
                    assert_eq!(decoded.unwrap().to_obp_bytes().unwrap(), wire);
                } else {
                    assert_eq!(
                        decoded,
                        Err(VerifyError::Wire(WireError::NonCanonicalM31 { raw }))
                    );
                }
            }
        }
    }
}

#[test]
fn counts_are_checked_against_limits_and_remaining_section_bytes() {
    let (proof, _) = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let bytes = proof.to_obp_bytes().unwrap();
    let starts = section_starts(&bytes);
    // Each of Sections 1–5 starts with a counted vector. The short bodies here
    // distinguish rejection of the count from any error while parsing an element.
    for id in 1..=5 {
        let mut body = [0u8; 64];
        body[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        let oversized = with_section_body(&bytes, starts[id], starts[id + 1], &body);
        assert!(
            matches!(
                ObpProof::from_obp_bytes(&oversized, true),
                Err(VerifyError::Wire(WireError::VectorLengthExceeded { declared, .. }))
                    if declared == u32::MAX as usize
            ),
            "Section {id}"
        );

        let short = with_section_body(&bytes, starts[id], starts[id + 1], &1u32.to_le_bytes());
        assert!(
            matches!(
                ObpProof::from_obp_bytes(&short, true),
                Err(VerifyError::Wire(WireError::UnexpectedEof {
                    remaining: 0,
                    ..
                }))
            ),
            "Section {id}"
        );
    }
}

#[test]
fn structural_decode_preserves_data_that_still_needs_root_authentication() {
    let (mut proof, expected_root) = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    let limits = WireLimits::default();
    proof.openings.segments[0].opened_columns[0][0] += M31::ONE;
    let decoded = ObpProof::from_obp_bytes(&proof.to_obp_bytes().unwrap(), true).unwrap();
    assert!(decoded.openings.segments[0]
        .verify_segment(GEOMETRY, &QUERIES, &expected_root, &limits)
        .is_err());

    let (mut proof, _) = fixture(ArithmeticProfile::ExactCqis12M31WorldB);
    proof.phase1.wit_roots[0][0] ^= 1;
    let decoded = ObpProof::from_obp_bytes(&proof.to_obp_bytes().unwrap(), true).unwrap();
    let opened = &decoded.openings.segments[0];
    opened
        .verify_segment(GEOMETRY, &QUERIES, &expected_root, &limits)
        .unwrap();
    assert!(opened
        .verify_segment(GEOMETRY, &QUERIES, &decoded.phase1.wit_roots[0], &limits)
        .is_err());
}
