use super::*;
use oboro_core::wire::IoDescriptors;
use oboro_core::{Vocabulary, WireLimits};
use oboro_pcs::mask_prefix::MaskPrefixLayout;
use std::{fs, process};
#[path = "../../../../../tests/support/private_v2.rs"]
pub(super) mod private_v2;

#[test]
fn changing_only_the_salts_cannot_authorize_an_alias_of_the_same_mask_tape() {
    let (mut input, _) = private_v2::manifest_inputs();
    let witness = PzkIoWitness::new(input.statement.session_id, 0, vec![1, 2, 3]).unwrap();
    let plan = PrivateTokenPlan {
        request_index: 0,
        source_id: 17,
        vocabulary: Vocabulary::Llama3_8B,
        checked_capacity: 16,
        layout: MaskPrefixLayout::new(16, 5, 6, 0, 3, 2).unwrap(),
    };
    if let IoDescriptors::PZk(requests) = &mut input.statement.io_descriptors {
        requests[0] = witness.descriptor().clone();
    }
    let path = std::env::temp_dir().join(format!("oboro-private-token-resalt-{}", process::id()));
    let mut generation = PrivateTokenDrawJournal::create(
        &witness,
        plan,
        1,
        PrivateOutputChecks::FullCompletion,
        2,
        &path,
        EpochStorePolicy::AllowLocalEpochWal,
    )
    .unwrap();
    input.token_sources[0].root = *generation.root();
    // Test-only access changes one leaf salt. The rows, every mask coefficient,
    // the witness and the static plan are bit-for-bit unchanged.
    generation.opening.salts.expose_secret_mut()[0][0] ^= 1;
    let replacement = witness
        .token_source_root(
            &plan,
            1,
            PrivateOutputChecks::FullCompletion,
            &generation.opening,
        )
        .unwrap();
    assert_ne!(replacement, *generation.root());
    let limits = WireLimits::default();
    assert!(generation.reserve(&input, vec![7, 7], &limits).is_err());
    input.token_sources[0].root = replacement;
    assert!(generation.reserve(&input, vec![7, 7], &limits).is_err());
    assert_eq!(
        FsWalEpochStore::open(&path)
            .unwrap()
            .reservation_progress()
            .unwrap()
            .reserved(),
        0
    );
    fs::remove_file(path).unwrap();
}
