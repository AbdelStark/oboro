//! All openings in this fixture contain synthetic public values.
use super::private_v2::manifest_inputs;
use oboro::core::{wire::PrivateInferenceInputV2, WireLimits, M31};
use oboro::pcs::{mask_prefix::MaskPrefixLayout, Q44SegmentGeometry, SaltedMerkleTree512};
use oboro::verifier::{PrivateTokenQ44SourceV2, PrivateTokenQ44VerifierV2};

const DRAWS: [usize; 4] = [32, 5, 32, 23];

fn source(id: u32) -> PrivateTokenQ44SourceV2 {
    PrivateTokenQ44SourceV2 {
        source_id: id,
        layout: MaskPrefixLayout::new(64, 7, 8, 0, 2, DRAWS.len()).unwrap(),
        cap_depth: 4,
        draws: DRAWS.len(),
    }
}

fn artifact(source: PrivateTokenQ44SourceV2) -> ([u8; 64], Vec<u8>) {
    let n = 1 << source.layout.log_domain();
    let columns: Vec<Vec<_>> = (0..n)
        .map(|i| (0..4).map(|row| M31::new((i * 4 + row) as u32)).collect())
        .collect();
    let tree = SaltedMerkleTree512::build(source.source_id, &columns, vec![[13; 64]; n]).unwrap();
    let segment = tree.open_q44(source.cap_depth, &DRAWS, &columns).unwrap();
    let geometry = Q44SegmentGeometry {
        source_id: source.source_id,
        active_rows: 4,
        tree_depth: source.layout.log_domain() as u8,
        cap_depth: source.cap_depth,
    };
    (
        tree.root(),
        segment
            .encode_segment(geometry, &DRAWS, &WireLimits::default())
            .unwrap(),
    )
}

fn check<'a>(
    input: &'a PrivateInferenceInputV2,
    bytes: &[u8],
    sources: &'a [PrivateTokenQ44SourceV2],
    limits: &WireLimits,
) -> Result<PrivateTokenQ44VerifierV2<'a>, oboro::verifier::VerifyError> {
    PrivateTokenQ44VerifierV2::from_verifier_manifest(
        input,
        bytes,
        input.statement.ir_static_digest,
        sources,
        limits,
    )
}

#[test]
fn nc_private_token_q44_rejects_replaced_roots_sources_draws_and_rows() {
    let (mut input, manifest) = manifest_inputs();
    let limits = WireLimits::default();
    let sources = [source(17), source(18)];
    let (first, original) = artifact(sources[0]);
    let (second, other) = artifact(sources[1]);
    input.token_sources[0].root = first;
    input.token_sources[1].root = second;
    let verifier = check(&input, manifest, &sources, &limits).unwrap();
    assert_eq!(verifier.authenticate_segment(0, &DRAWS, &original), Ok(()));
    assert_eq!(verifier.authenticate_segment(1, &DRAWS, &other), Ok(()));
    assert!(verifier.authenticate_segment(0, &DRAWS, &other).is_err());
    assert!(verifier.authenticate_segment(1, &DRAWS, &original).is_err());
    assert!(verifier.authenticate_segment(2, &DRAWS, &original).is_err());
    let mut swapped = input.clone();
    swapped.token_sources.swap(0, 1);
    let wrong = check(&swapped, manifest, &sources, &limits).unwrap();
    assert!(wrong.authenticate_segment(0, &DRAWS, &original).is_err());
    let mut relabeled = other;
    relabeled[..4].copy_from_slice(&sources[0].source_id.to_le_bytes());
    assert!(verifier
        .authenticate_segment(0, &DRAWS, &relabeled)
        .is_err());

    for wrong in [&DRAWS[..3], &[32, 5, 32, 24], &[32, 5, 32, 256]] {
        assert!(verifier.authenticate_segment(0, wrong, &original).is_err());
    }
    // A membership proof authenticates the same leaves under a draw permutation.
    // Authenticating draw order and multiplicity belongs to separate transcript replay.
    assert_eq!(
        verifier.authenticate_segment(0, &[23, 32, 5, 23], &original),
        Ok(())
    );
    let end = original.len();
    for raw in [u32::MAX, 0x8abc_def0] {
        let mut bad = original.clone();
        bad[end - 4..].copy_from_slice(&raw.to_le_bytes());
        assert_eq!(
            verifier.authenticate_segment(0, &DRAWS, &bad),
            Err(oboro::verifier::VerifyError::MalformedPayload {
                reason: "non-canonical field word in private token segment"
            })
        );
    }
    let mut shuffled = original.clone();
    shuffled[end - 16..].rotate_left(4);
    assert!(verifier.authenticate_segment(0, &DRAWS, &shuffled).is_err());
    for i in [4, 8, 9, 10, end - 17, end - 1] {
        let mut bad = original.clone();
        bad[i] ^= 1;
        assert!(verifier.authenticate_segment(0, &DRAWS, &bad).is_err());
    }
    assert!(verifier
        .authenticate_segment(0, &DRAWS, &original[..end - 1])
        .is_err());
    let mut extra = original.clone();
    extra.push(0);
    assert!(verifier.authenticate_segment(0, &DRAWS, &extra).is_err());
    for limits in [
        WireLimits {
            max_active_rows: 3,
            ..limits
        },
        WireLimits {
            max_q44_unique_leaves: 2,
            ..limits
        },
        WireLimits {
            max_q44_siblings: 0,
            ..limits
        },
        WireLimits {
            max_obp_bytes: original.len() - 1,
            ..limits
        },
    ] {
        assert!(check(&input, manifest, &sources, &limits)
            .and_then(|v| v.authenticate_segment(0, &DRAWS, &original))
            .is_err());
    }
}

#[test]
fn nc_private_token_q44_rejects_foreign_manifest_and_ambiguous_schedule() {
    let (input, manifest) = manifest_inputs();
    let limits = WireLimits::default();
    let sources = [source(17), source(18)];
    for bad in [
        vec![sources[0]],
        vec![sources[0]; 2],
        vec![source(1), sources[1]],
        vec![
            PrivateTokenQ44SourceV2 {
                draws: 0,
                ..sources[0]
            },
            sources[1],
        ],
        vec![
            PrivateTokenQ44SourceV2 {
                draws: 9,
                ..sources[0]
            },
            sources[1],
        ],
        vec![
            PrivateTokenQ44SourceV2 {
                cap_depth: 9,
                ..sources[0]
            },
            sources[1],
        ],
        vec![
            PrivateTokenQ44SourceV2 {
                layout: MaskPrefixLayout::new(16, 5, 6, 0, 1, 4).unwrap(),
                ..sources[0]
            },
            sources[1],
        ],
    ] {
        assert!(check(&input, manifest, &bad, &limits).is_err());
    }
    let mut foreign = input.clone();
    foreign.statement.model_manifest_digest[0] ^= 1;
    assert!(check(&foreign, manifest, &sources, &limits).is_err());
    foreign = input.clone();
    foreign.statement.ir_static_digest[0] ^= 1;
    assert!(check(&foreign, manifest, &sources, &limits).is_err());
    foreign = input;
    foreign.statement.e_epoch = u64::MAX;
    assert!(check(&foreign, manifest, &sources, &limits).is_err());
}

#[cfg(feature = "proving")]
#[test]
fn supplied_public_fixture_matches_the_independent_client_token_root() {
    use oboro::core::{wire::IoDescriptors, Redacted, Vocabulary};
    use oboro::pcs::CircleFftPlan;
    use oboro::prover::{PrivateOutputChecks, PrivateTokenOpening, PrivateTokenPlan, PzkIoWitness};

    let (mut input, manifest) = manifest_inputs();
    let owner = PzkIoWitness::new(input.statement.session_id, 0, vec![7, 8, 9]).unwrap();
    let IoDescriptors::PZk(requests) = &mut input.statement.io_descriptors else {
        unreachable!()
    };
    requests[0] = owner.descriptor().clone();
    let layout = MaskPrefixLayout::new(16, 5, 6, 0, 1, DRAWS.len()).unwrap();
    let sources = [
        PrivateTokenQ44SourceV2 {
            layout,
            ..source(17)
        },
        source(18),
    ];
    let plan = PrivateTokenPlan {
        request_index: 0,
        source_id: sources[0].source_id,
        checked_capacity: input.statement.t_chk,
        vocabulary: Vocabulary::Llama3_8B,
        layout,
    };
    let n = 1 << layout.log_domain();
    // Public, reproducible opening data for this interoperability test alone.
    let masks = std::array::from_fn(|r| {
        (0..layout.mask_len())
            .map(|i| M31::new((8 * r + i) as u32))
            .collect::<Vec<_>>()
    });
    let salts: Vec<_> = (0..n).map(|i| [i as u8; 64]).collect();
    let opening = PrivateTokenOpening {
        masks: Redacted::new(masks.clone()),
        salts: Redacted::new(salts.clone()),
    };
    let root = owner
        .token_source_root(&plan, 1, PrivateOutputChecks::Subset(&[1]), &opening)
        .unwrap();
    input.token_sources[0].root = root;

    let fft = CircleFftPlan::new(layout.log_domain()).unwrap();
    let mut columns = vec![vec![M31::ZERO; 4]; n];
    for (r, words) in [[1, 1, 1], [0, 1, 1], [0, 0, 1], [7, 8, 9]]
        .iter()
        .enumerate()
    {
        let mut coeffs = vec![M31::ZERO; layout.width()];
        coeffs[..layout.mask_len()].copy_from_slice(&masks[r]);
        for (c, &word) in coeffs[layout.mask_len()..].iter_mut().zip(words) {
            *c = M31::new(word);
        }
        let mut row = vec![M31::ZERO; n];
        fft.forward_eval_m31(&coeffs, &mut row).unwrap();
        for (col, value) in columns.iter_mut().zip(row) {
            col[r] = value;
        }
    }
    let tree = SaltedMerkleTree512::build(plan.source_id, &columns, salts).unwrap();
    assert_eq!(tree.root(), root);
    let geometry = Q44SegmentGeometry {
        source_id: plan.source_id,
        active_rows: 4,
        tree_depth: 6,
        cap_depth: sources[0].cap_depth,
    };
    let limits = WireLimits::default();
    let bytes = tree
        .open_q44(geometry.cap_depth, &DRAWS, &columns)
        .unwrap()
        .encode_segment(geometry, &DRAWS, &limits)
        .unwrap();
    assert_eq!(
        check(&input, manifest, &sources, &limits)
            .unwrap()
            .authenticate_segment(0, &DRAWS, &bytes),
        Ok(())
    );
}
