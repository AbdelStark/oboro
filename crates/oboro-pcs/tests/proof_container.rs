//! RFC-0001 container framing and authenticated Q44 data across arithmetic profiles.

use oboro_core::wire::{IoDescriptors, MoeSubMode, PublicRequestIo, PublicStatement};
use oboro_core::{
    ArithmeticProfile, Ext12M31, Ext16M31, ExtScalar, RegimeFlags, WireError, WireLimits, M31,
};
use oboro_pcs::wire::proof::ObpProof;
use oboro_pcs::wire::sections::{
    BlindedIop, CoupledU1RowWire, PcsLevelRootWire, Phase1Roots, Phase2Roots, RecursivePcs,
    SumcheckBlockWire,
};
use oboro_pcs::wire::{Q44DeduplicatedProof, VerifyError};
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

        let mut truncated = bytes[..end - 1].to_vec();
        update_payload_length(&mut truncated);
        assert!(matches!(
            ObpProof::from_obp_bytes(&truncated, true),
            Err(VerifyError::Wire(WireError::UnexpectedEof { .. }))
        ));

        let mut extra = bytes.clone();
        extra.insert(end, 0xff);
        extra[start + 4..start + 8].copy_from_slice(&((end - start - 8 + 1) as u32).to_le_bytes());
        update_payload_length(&mut extra);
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
