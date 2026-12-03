//! Exercise the private witness owner's public projection in the six-section wire codec.
//! The inference container is a structural fixture. Its roots are public test values.
#![cfg(all(unix, feature = "proving"))]

use oboro::core::wire::{
    CheckedOutputRule, IoBindingMode, IoCommitmentMode, IoDescriptors, MoeSubMode, PublicStatement,
};
use oboro::core::{WireError, WireLimits, WIRE_HEADER_LEN};
use oboro::pcs::wire::sections::{PcsLevelRootWire, Phase1Roots, RecursivePcs};
use oboro::pcs::wire::{ObpProof, ProofStatement, Q44DeduplicatedProof};
use oboro::prover::PzkIoWitness;
use oboro::verifier::read_inference_statement_v1;
use oboro::{ArithmeticProfile, RegimeFlags};

const SESSION: [u8; 32] = [0x23; 32];
const PROFILE: ArithmeticProfile = ArithmeticProfile::ExactCqis12M31WorldB;

fn inference_container(witnesses: &[PzkIoWitness]) -> ObpProof {
    let descriptor = PublicStatement {
        session_id: SESSION,
        trie_edge_id: [0; 32],
        e_epoch: 0,
        t_new: 1,
        t_ctx: 0,
        t_chk: 1,
        world_b_numerator: 347_463,
        model_manifest_digest: [1; 64],
        ir_static_digest: [2; 64],
        lut_digest: [3; 64],
        rope_2d_root: [4; 64],
        kv_sys_root: [5; 64],
        kv_prev_root: [6; 64],
        kv_next_root: [7; 64],
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PZk(
            witnesses.iter().map(|w| w.descriptor().clone()).collect(),
        ),
    };
    ObpProof {
        profile: PROFILE,
        flags: RegimeFlags::default_zk_cached(),
        statement: descriptor.into(),
        phase1: Phase1Roots {
            wit_roots: vec![[8; 64]; witnesses.len()],
            ..Default::default()
        },
        phase2: Default::default(),
        iop: Default::default(),
        pcs: RecursivePcs {
            level_roots: vec![PcsLevelRootWire {
                level_idx: 0,
                tree_depth: 1,
                root: [9; 64],
            }],
            coupled_u1_rows: Vec::new(),
        },
        openings: Q44DeduplicatedProof {
            segments: Vec::new(),
        },
    }
}

// Two 32-byte IDs, epoch, batch size, three token dimensions, numerator, seven
// digests, and the MoE tag precede the batch-wide IO mode (RFC-0001 Section 0).
const IO_MODE_OFFSET: usize = 32 + 32 + 8 + 2 + 3 * 4 + 8 + 7 * 64 + 1;

fn witnesses() -> [PzkIoWitness; 2] {
    // All tokens fit the supported vocabularies. The first request crosses a bucket boundary.
    let tokens = (0..17).map(|i| 120_031 - i * 31).collect();
    [
        PzkIoWitness::new(SESSION, 0, tokens).unwrap(),
        PzkIoWitness::new(SESSION, 1, vec![109_001, 110_003, 111_007, 112_009]).unwrap(),
    ]
}

#[test]
fn escrow_witness_projects_only_the_ordered_commitment_and_bucket() {
    let witnesses = witnesses();
    let container = inference_container(&witnesses);
    let bytes = container.to_obp_bytes().unwrap();
    let decoded = ObpProof::from_obp_bytes(&bytes, true).unwrap();
    assert_eq!(decoded, container);
    assert_eq!(decoded.to_obp_bytes().unwrap(), bytes);

    let statement = read_inference_statement_v1(&bytes, &WireLimits::default()).unwrap();
    assert_eq!(ProofStatement::from(statement.clone()), decoded.statement);
    let IoDescriptors::PZk(requests) = &statement.io_descriptors else {
        panic!("expected private descriptors")
    };
    assert_eq!(requests.len(), 2);

    // No count or length for the active tokens occurs in the private request descriptors.
    let section = &bytes[WIRE_HEADER_LEN..];
    assert_eq!(&section[..4], &[0, 0, 0, 0]);
    let body_len = u32::from_le_bytes(section[4..8].try_into().unwrap()) as usize;
    let body = &section[8..8 + body_len];
    assert_eq!(body[IO_MODE_OFFSET], IoBindingMode::PZk as u8);
    let entries = &body[IO_MODE_OFFSET + 1..];
    assert_eq!(entries.len(), 2 * 68);
    for (index, ((entry, request), witness)) in entries
        .chunks_exact(68)
        .zip(requests)
        .zip(&witnesses)
        .enumerate()
    {
        assert_eq!(request, witness.descriptor());
        assert_eq!(request.padded_t_act, [64, 16][index]);
        assert_eq!(&entry[..64], &request.io_commitment);
        assert_eq!(&entry[64..], &request.padded_t_act.to_le_bytes());
        // The V1 escrow verifies the client's token opening. The rule and
        // token-source root belong to the separate application policy.
        let client_mode = IoCommitmentMode::PrivateZk {
            client_io_commitment: request.io_commitment,
            padded_t_act: request.padded_t_act,
            token_source_root: [0x41; 64],
            output_rule: CheckedOutputRule::GreedyArgmaxLowestIndex,
        };
        let opens_at = |slot| {
            client_mode.verify_v1_escrow_preimage(
                &statement.session_id,
                slot,
                witness.escrow_salt(),
                witness.escrow_active_tokens(),
            )
        };
        assert_eq!(opens_at(index as u16), Ok(true));
        assert_eq!(opens_at(index as u16 ^ 1), Ok(false));
        // Use the entire active stream as a marker. A single token word can
        // occur by coincidence in an unrelated digest.
        let token_bytes: Vec<_> = witness
            .escrow_active_tokens()
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        assert!(!bytes.windows(token_bytes.len()).any(|w| w == token_bytes));
        assert!(!bytes.windows(64).any(|w| w == witness.escrow_salt()));
    }
}

#[test]
fn strict_statement_admission_and_confidential_verification_remain_separate() {
    let container = inference_container(&witnesses());
    let bytes = container.to_obp_bytes().unwrap();
    let limits = WireLimits::default();
    let mut matrix_tag = bytes.clone();
    matrix_tag[WIRE_HEADER_LEN + 1] = 1;
    assert_eq!(
        read_inference_statement_v1(&matrix_tag, &limits),
        Err(WireError::UnexpectedSectionFlags {
            section_id: 0,
            flags: 1
        })
    );
    let mut wrong_length = bytes.clone();
    wrong_length[8..16].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        read_inference_statement_v1(&wrong_length, &limits),
        Err(WireError::PayloadLengthMismatch {
            declared: 0,
            actual: (bytes.len() - WIRE_HEADER_LEN) as u64
        })
    );
    let tiny = WireLimits {
        max_obp_bytes: WIRE_HEADER_LEN,
        ..limits
    };
    assert_eq!(
        read_inference_statement_v1(&bytes, &tiny),
        Err(WireError::PayloadExceedsMaxSize {
            declared: bytes.len() as u64,
            max_allowed: WIRE_HEADER_LEN
        })
    );

    // A configured alternative bucket stays structurally readable. The v1 verifier
    // policy only admits the default 16, 64, 256, ... schedule.
    let mut alternate = bytes.clone();
    let first_bucket = WIRE_HEADER_LEN + 8 + IO_MODE_OFFSET + 1 + 64;
    alternate[first_bucket..first_bucket + 4].copy_from_slice(&32u32.to_le_bytes());
    assert!(ObpProof::from_obp_bytes(&alternate, true).is_ok());
    assert!(matches!(
        read_inference_statement_v1(&alternate, &limits),
        Err(WireError::InvalidRegimeCombination { .. })
    ));
    let mut no_privacy_flag = bytes.clone();
    no_privacy_flag[6] &= !RegimeFlags::ZK_TV0;
    assert!(ObpProof::from_obp_bytes(&no_privacy_flag, false).is_err());
    assert!(matches!(
        read_inference_statement_v1(&no_privacy_flag, &limits),
        Err(WireError::InvalidRegimeCombination { .. })
    ));

    // The existing cryptographic entry point takes a matrix statement and still
    // refuses a confidential proof, including a container with admitted descriptors.
    let matrix = oboro::PublicStatement {
        model: oboro::ObmCertificate {
            profile: PROFILE,
            flags: container.flags,
            rows_j: 8,
            cols_k: 16,
            log_cols_c: 5,
            blowup_bits: 2,
            r_rand: 9,
            epochs_p: 4,
            q_open: 871,
            model_root: [10; 64],
        },
        epoch_index: 0,
        public_io_digest: [11; 64],
        world_b_numerator: 347_463,
    };
    assert_eq!(
        oboro::verify_obp_bytes(&matrix, &bytes),
        Err(oboro::VerifyError::ConfidentialProfileUnavailable)
    );
}
