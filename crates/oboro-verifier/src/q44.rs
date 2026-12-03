//! Authentication after the single linear transcript has fixed the opening indices.

use crate::VerifyError;
use oboro_core::WireLimits;
use oboro_pcs::merkle_q44::{
    Q44OpeningBundle, Q44SegmentGeometry, Q44VerificationPlan, Q44VerificationScratch,
};

#[derive(Clone, Copy)]
pub(super) struct Opening<'a> {
    pub bundle: &'a Q44OpeningBundle,
    pub geometry: Q44SegmentGeometry,
    pub root: &'a [u8; 64],
}

pub(super) fn authenticate_openings(
    model: Opening<'_>,
    witness: Opening<'_>,
    plan: &Q44VerificationPlan,
    limits: &WireLimits,
    parallel: bool,
) -> Result<(), VerifyError> {
    let verify = |opening: Opening<'_>, scratch: &mut Q44VerificationScratch| {
        if cfg!(feature = "parallel-q44") && !parallel {
            // Explicit sequential reference on builds supporting both paths.
            plan.verify_segment_scalar(
                opening.bundle,
                opening.geometry,
                opening.root,
                limits,
                scratch,
            )
        } else {
            plan.verify_segment(
                opening.bundle,
                opening.geometry,
                opening.root,
                limits,
                scratch,
            )
        }
    };
    let mut scratch = Q44VerificationScratch::default();
    #[cfg(feature = "parallel-q44")]
    if parallel {
        return std::thread::scope(|scope| {
            // No transcript or evidence is shared mutably. Each worker owns its scratch.
            let task = std::thread::Builder::new().spawn_scoped(scope, || {
                verify(witness, &mut Q44VerificationScratch::default())
            });
            let model_result = verify(model, &mut scratch);
            let worker = match task {
                Ok(worker) => worker,
                Err(_) => {
                    model_result?;
                    return verify(witness, &mut scratch);
                }
            };
            let witness_result = worker
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e));
            model_result.and(witness_result)
        });
    }
    verify(model, &mut scratch)?;
    verify(witness, &mut scratch)
}

#[cfg(all(test, feature = "parallel-q44"))]
mod tests {
    use super::*;
    use oboro_core::M31;
    use oboro_pcs::{MerkleError, SaltedMerkleTree512};

    #[test]
    fn public_artifact_and_each_corrupted_opening_have_identical_replays() {
        use crate::{
            bind_public_matrix_anchor, parse_public_matrix_anchor_json,
            verify_obp_bytes_with_policy, verify_obp_bytes_with_policy_sequential, ObmCertificate,
            VerifyPolicy,
        };
        use oboro_pcs::wire::ObpProof;
        let model = ObmCertificate::from_obm_bytes(include_bytes!(
            "../../../fuzz/corpus/fuzz_obm_decode/demo-manifest"
        ))
        .unwrap();
        let anchor = parse_public_matrix_anchor_json(include_bytes!(
            "../../../fuzz/corpus/fuzz_statement_json/demo-statement.json"
        ))
        .unwrap();
        let statement = bind_public_matrix_anchor(anchor, model).unwrap();
        let original = include_bytes!("../../../fuzz/corpus/fuzz_obp_decode/demo-proof");
        let policy = VerifyPolicy::public_fixture_v1();
        let replay = |bytes: &[u8]| {
            let sequential = verify_obp_bytes_with_policy_sequential(&statement, bytes, &policy);
            assert_eq!(
                verify_obp_bytes_with_policy(&statement, bytes, &policy),
                sequential
            );
            sequential
        };
        assert_eq!(replay(original).unwrap().verified_queries, 872);
        for segments in [&[0][..], &[1], &[0, 1]] {
            let mut proof = ObpProof::from_obp_bytes(original, true).unwrap();
            for &i in segments {
                proof.openings.segments[i].leaf_salts[0][0] ^= 1;
            }
            assert_eq!(
                replay(&proof.to_obp_bytes().unwrap()),
                Err(VerifyError::Merkle(MerkleError::RootMismatch))
            );
        }
    }

    #[test]
    fn both_schedules_return_the_model_error_when_both_segments_fail() {
        let cols: Vec<_> = (0..8).map(|i| vec![M31::new(i)]).collect();
        let tree = SaltedMerkleTree512::build(3, &cols, vec![[1; 64]; 8]).unwrap();
        let draws = [7, 0, 1, 7, 5];
        let bundle = tree.open_q44(2, &draws, &cols).unwrap();
        let geometry = Q44SegmentGeometry {
            source_id: 3,
            active_rows: 1,
            tree_depth: 3,
            cap_depth: 2,
        };
        let root = tree.root();
        let opening = Opening {
            bundle: &bundle,
            geometry,
            root: &root,
        };
        let plan = Q44VerificationPlan::new(3, 2, &draws).unwrap();
        let limits = WireLimits::default();
        for parallel in [false, true] {
            authenticate_openings(opening, opening, &plan, &limits, parallel).unwrap();
            let bad_root = Opening {
                root: &[0; 64],
                ..opening
            };
            let wrong_shape = Opening {
                geometry: Q44SegmentGeometry {
                    active_rows: 2,
                    ..geometry
                },
                ..opening
            };
            assert_eq!(
                authenticate_openings(bad_root, wrong_shape, &plan, &limits, parallel),
                Err(VerifyError::Merkle(MerkleError::RootMismatch))
            );
            assert!(matches!(
                authenticate_openings(wrong_shape, bad_root, &plan, &limits, parallel),
                Err(VerifyError::Merkle(MerkleError::InvalidQ44Geometry { .. }))
            ));
        }
    }
}
