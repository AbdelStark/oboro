use super::*;
use crate::wire::PublicMatrixAnchor;
use crate::{Q44OpeningBundle, SaltedMerkleTree512};
use oboro_core::wire::{IoDescriptors, MoeSubMode, PublicRequestIo, PublicStatement};
use oboro_core::{ArithmeticProfile, RegimeFlags, M31};

fn opened(source: u32, rows: usize) -> ([u8; 64], Q44OpeningBundle) {
    let columns: Vec<_> = (0..128).map(|k| vec![M31::new(k + source); rows]).collect();
    let salts = (0..128u8).map(|k| [k; 64]).collect();
    let tree = SaltedMerkleTree512::build(source, &columns, salts).unwrap();
    (tree.root(), tree.open_q44(7, &[1, 2, 2], &columns).unwrap())
}

fn fixture() -> SingleMatrixProof {
    let (_, model) = opened(MODEL_MERKLE_SOURCE_ID, 32);
    let (wit_root, witness) = opened(WITNESS_MERKLE_SOURCE_ID, WITNESS_COMMITTED_ROWS);
    let f = |i| Ext12M31::from_m31(M31::new(i));
    SingleMatrixProof {
        header: ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            0,
        ),
        anchor: PublicMatrixAnchor {
            model_manifest_digest: [9; 64],
            epoch: 0,
            world_b_numerator: 347_463,
            public_io_digest: [10; 64],
        },
        wit_root,
        digit_claims: [f(31), f(32)],
        sumcheck_rounds: vec![[f(0), f(1), f(2)]; 4],
        psc_y_poly: [f(3), f(4), f(5)],
        delta_ood: f(6),
        u1_d0: vec![f(7); 32],
        u1_d1: vec![f(8); 32],
        u1_model: vec![f(9); 32],
        u1_u: vec![f(10); 32],
        openings: Q44DeduplicatedProof {
            segments: vec![model, witness],
        },
    }
}

#[test]
fn public_matrix_projection_replays_every_wire_field() {
    let mut p = fixture();
    let bytes = p.to_obp_bytes().unwrap();
    let typed = ObpProof::from_obp_bytes(&bytes, true).unwrap();
    assert_eq!(
        typed.statement,
        ProofStatement::PublicMatrix(p.anchor.clone())
    );
    assert_eq!(typed.phase1.wit_roots, [p.wit_root]);
    assert_eq!(typed.iop.psc_commitments, typed.phase1.wit_roots);
    assert_eq!(typed.iop.stele_u_commitments, typed.phase1.wit_roots);
    assert_eq!(
        typed.pcs.level_roots[0].root,
        hash_u1_rows(&p.u1_d0, &p.u1_d1, &p.u1_model, &p.u1_u)
    );
    let segment_sizes: usize = p
        .openings
        .segments
        .iter()
        .map(|s| s.structural_bytes(&WireLimits::default()).unwrap())
        .sum();
    assert_eq!(
        bytes.len(),
        864 + 144 * p.sumcheck_rounds.len() + 192 * p.u1_d0.len() + segment_sizes
    );
    p.header.payload_len = (bytes.len() - 16) as u64;
    let decoded = SingleMatrixProof::from_obp_bytes(&bytes, true).unwrap();
    assert_eq!(decoded, p);
    assert_eq!(decoded.to_obp_bytes().unwrap(), bytes);
}

#[test]
fn extra_records_and_inconsistent_commitments_cannot_enter_the_fixture_projection() {
    let bytes = fixture().to_obp_bytes().unwrap();
    let canonical = ObpProof::from_obp_bytes(&bytes, true).unwrap();
    let reject = |edit: fn(&mut ObpProof)| {
        let mut p = canonical.clone();
        edit(&mut p);
        let wire = p.to_obp_bytes().expect("still a structural wire record");
        assert!(SingleMatrixProof::from_obp_bytes(&wire, true).is_err());
    };
    reject(|p| p.phase1.kv_delta_roots.push([0; 64]));
    reject(|p| p.phase2.mu_stack_roots.push([0; 64]));
    reject(|p| p.iop.stele_u_commitments[0][0] ^= 1);
    reject(|p| p.iop.psc_commitments[0][0] ^= 1);
    reject(|p| {
        p.iop.virtual_digit_claims.pop();
    });
    reject(|p| p.iop.sumcheck_blocks[0].block_id = 1);
    reject(|p| {
        p.iop.sumcheck_blocks[0]
            .psc_evaluations
            .push(ExtScalar::Ext12(Ext12M31::ONE))
    });
    reject(|p| {
        let mut extra = p.iop.sumcheck_blocks[0].clone();
        extra.block_id = 1;
        p.iop.sumcheck_blocks.push(extra);
    });
    reject(|p| {
        let mut extra = p.pcs.level_roots[0].clone();
        extra.level_idx = 1;
        p.pcs.level_roots.push(extra);
    });
    reject(|p| p.pcs.level_roots[0].tree_depth -= 1);
    reject(|p| p.pcs.level_roots[0].root[0] ^= 1);
    reject(|p| p.pcs.coupled_u1_rows[0].row[0] = ExtScalar::Ext12(Ext12M31::ZERO));
    reject(|p| p.pcs.coupled_u1_rows.swap(0, 1));
    reject(|p| {
        p.pcs.coupled_u1_rows[3].log_cols_c -= 1;
        p.pcs.coupled_u1_rows[3].row.truncate(16);
    });
    reject(|p| {
        p.pcs.coupled_u1_rows.pop();
    });
    reject(|p| p.openings.segments.swap(0, 1));
    reject(|p| {
        p.openings.segments.pop();
    });
    reject(|p| {
        p.statement = PublicStatement {
            session_id: [0; 32],
            trie_edge_id: [0; 32],
            e_epoch: 0,
            t_new: 1,
            t_ctx: 0,
            t_chk: 1,
            world_b_numerator: 0,
            model_manifest_digest: [0; 64],
            ir_static_digest: [0; 64],
            lut_digest: [0; 64],
            rope_2d_root: [0; 64],
            kv_sys_root: [0; 64],
            kv_prev_root: [0; 64],
            kv_next_root: [0; 64],
            moe_sub_mode: MoeSubMode::DenseNone,
            io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
                prompt_tokens: vec![],
                checked_claims: vec![(0, 1)],
            }]),
        }
        .into();
    });
}

#[test]
fn matrix_projection_requires_its_profile_and_regime_in_both_directions() {
    let mut p = fixture();
    let mut bytes = p.to_obp_bytes().unwrap();
    for profile in [
        ArithmeticProfile::ExactCqis16M31Td,
        ArithmeticProfile::NativeFp8Ziv,
        ArithmeticProfile::NativeBf16Ziv,
        ArithmeticProfile::NativeMxfp4Ziv,
    ] {
        p.header.profile = profile;
        bytes[5] = profile as u8;
        assert!(p.to_obp_bytes().is_err());
        assert!(SingleMatrixProof::from_obp_bytes(&bytes, false).is_err());
    }
    p.header.profile = ArithmeticProfile::ExactCqis12M31WorldB;
    bytes[5] = p.header.profile as u8;
    p.header.flags = RegimeFlags::from_bits_checked(RegimeFlags::M_CACHED).unwrap();
    bytes[6] = p.header.flags.bits();
    assert!(p.to_obp_bytes().is_err());
    assert!(SingleMatrixProof::from_obp_bytes(&bytes, false).is_err());
}

#[test]
fn declared_q44_segments_need_space_in_their_section() {
    let mut bytes = fixture().to_obp_bytes().unwrap();
    let mut offset = 16;
    for _ in 0..5 {
        let body_len =
            u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        offset += 8 + body_len;
    }
    assert_eq!(bytes[offset], 5);
    // Keep the header and every section envelope exact but supply no segment bytes.
    bytes.truncate(offset + 12);
    bytes[offset + 4..offset + 8].copy_from_slice(&4u32.to_le_bytes());
    bytes[offset + 8..offset + 12].copy_from_slice(&2u32.to_le_bytes());
    let payload_len = (bytes.len() - 16) as u64;
    bytes[8..16].copy_from_slice(&payload_len.to_le_bytes());
    assert!(matches!(
        SingleMatrixProof::from_obp_bytes(&bytes, true),
        Err(VerifyError::Wire(WireError::UnexpectedEof {
            remaining: 0,
            ..
        }))
    ));
}

#[test]
fn anchor_kind_and_opening_count_are_checked_before_decoding_any_body() {
    // The envelopes are complete, but Sections 0–4 are empty. The generic
    // parser would hit EOF in Section 0 before it ever reached the Q44 count.
    let frame = |kind: u8, opening_count: &[u8]| {
        let mut payload = Vec::new();
        for id in 0..6 {
            let flags = if id == 0 { kind } else { 0 };
            let body = if id == 5 { opening_count } else { &[] };
            payload.extend_from_slice(&[id, flags, 0, 0]);
            payload.extend_from_slice(&(body.len() as u32).to_le_bytes());
            payload.extend_from_slice(body);
        }
        let header = ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            payload.len() as u64,
        );
        [header.encode().as_slice(), &payload].concat()
    };
    let decode = |bytes: &[u8]| SingleMatrixProof::from_obp_bytes(bytes, true);
    assert_eq!(
        decode(&frame(0, &[])),
        Err(invalid("expected public matrix statement anchor"))
    );
    for count in [0_u32, 1, 3, u32::MAX] {
        assert_eq!(
            decode(&frame(MATRIX_ANCHOR_FLAG, &count.to_le_bytes())),
            Err(invalid("expected one model and one witness Q44 segment"))
        );
    }
    assert_eq!(
        decode(&frame(MATRIX_ANCHOR_FLAG, &[2, 0, 0])),
        Err(VerifyError::Wire(WireError::UnexpectedEof {
            needed: 4,
            remaining: 3
        }))
    );
    let bytes = frame(MATRIX_ANCHOR_FLAG, &2u32.to_le_bytes());
    assert_eq!(
        decode(&bytes),
        Err(VerifyError::Wire(WireError::UnexpectedEof {
            needed: 64,
            remaining: 0
        }))
    );
}
