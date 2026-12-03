use super::*;

fn genesis() -> PublicKvCheckpoint {
    PublicKvCheckpoint::empty([0x33; 64], [0x11; 32], [0x22; 32], 7, 1).unwrap()
}

fn rows(count: usize) -> (Vec<i16>, Vec<i16>) {
    (0..count)
        .map(|i| ((i % 97) as i16 - 48, 31 - (i % 67) as i16))
        .unzip()
}

fn hex(root: Digest) -> String {
    root.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn buddy_geometry_requires_order_alignment_and_complete_in_bounds_intervals() {
    let descriptor = |start, len, epoch| DlsmKvBlockDescriptor {
        start_key_abs: start,
        block_len: len,
        epoch,
        block_root: [0; 64],
    };
    for len in [PAGE, 2 * PAGE, MAX_CONTEXT / 2] {
        let start = MAX_CONTEXT - 2 * len;
        validate_dlsm_kv_merge(&descriptor(start, len, 4), &descriptor(start + len, len, 4))
            .unwrap();
    }
    for (a, b) in [
        (descriptor(0, 0, 0), descriptor(0, 0, 0)),
        (descriptor(0, 512, 0), descriptor(512, 512, 0)),
        (descriptor(0, 1536, 0), descriptor(1536, 1536, 0)),
        (descriptor(0, PAGE, 0), descriptor(PAGE, 2 * PAGE, 0)),
        (descriptor(0, PAGE, 0), descriptor(2 * PAGE, PAGE, 0)),
        (descriptor(PAGE, PAGE, 0), descriptor(2 * PAGE, PAGE, 0)),
        (descriptor(PAGE, PAGE, 0), descriptor(0, PAGE, 0)),
        (descriptor(0, PAGE, 0), descriptor(PAGE, PAGE, 1)),
        (
            descriptor(MAX_CONTEXT, PAGE, 0),
            descriptor(MAX_CONTEXT + PAGE, PAGE, 0),
        ),
        (descriptor(0, usize::MAX, 0), descriptor(0, usize::MAX, 0)),
        (
            descriptor(usize::MAX & !(PAGE - 1), PAGE, 0),
            descriptor(0, PAGE, 0),
        ),
    ] {
        assert!(validate_dlsm_kv_merge(&a, &b).is_err());
    }
    assert_eq!(
        validate_dlsm_kv_merge(&descriptor(0, PAGE, 0), &descriptor(1500, PAGE, 0)),
        Err(MoeError::MisalignedKvBlockBoundary {
            block_start_key: 1500,
            alignment: PAGE
        })
    );
}

#[test]
fn hashes_match_independent_signed_cell_merges_and_history_framing() {
    let start = genesis();
    let (keys, values) = rows(2049);
    let whole = start.append(&start.root(), 0, &keys, &values).unwrap();
    let blocks: Vec<_> = whole.blocks().collect();
    assert_eq!(blocks.len(), 1);
    assert_eq!(
        (
            blocks[0].start_key_abs,
            blocks[0].block_len,
            blocks[0].epoch
        ),
        (0, 2048, 7)
    );
    // Independent SHA-512 using ordered LE integers and the complete row bytes.
    assert_eq!(hex(blocks[0].block_root),"84ff55be7449702a854c7088faab253699bd8708e869ae70568eab75bde85fd89188c5ee01ec50282b3b3892af231959a6362582b8f682a90362419cb7accb6e");
    assert_eq!(hex(whole.content_root()),"1e596b2998cb9e9d5d537ab3bca8e67cced242559b553e49fcd9ee459022dbb2dcbde2d453577b2c3d07d9146df9834bf1db8dc3dfe75f2123f4d42f45fe4379");
    assert_eq!(hex(whole.root()),"712681eccd3fe7250c62fa706296eed6414c83113aecae9dc177f2a08c4ce66630f826f08587c491d83c698aac6b796f12c48f5e8d8968cf415ce6b111777e13");
    let mut segmented = start.clone();
    for end in [1, 700, 1024, 1026, 2047, 2049] {
        let pos = segmented.len();
        segmented = segmented
            .append(&segmented.root(), pos, &keys[pos..end], &values[pos..end])
            .unwrap();
        assert!(whole.has_prefix(&segmented));
        assert_eq!(
            segmented.row(end - 1).unwrap(),
            (&keys[end - 1..end], &values[end - 1..end])
        );
    }
    assert_eq!(whole.content_root(), segmented.content_root());
    assert_ne!(whole.root(), segmented.root());
}

#[test]
fn lineage_and_retained_rows_stay_bound_across_64_and_512_turns() {
    let (keys, values) = rows(512 * PAGE);
    let mut main = genesis();
    let mut branch = None;
    for turn in 1..=512 {
        let pos = main.len();
        let end = turn * PAGE;
        let old = main.root();
        main = main
            .append(&old, pos, &keys[pos..end], &values[pos..end])
            .unwrap();
        assert_eq!(main.parent_root(), Some(old));
        assert_eq!(main.blocks().count(), turn.count_ones() as usize);
        if turn == 64 {
            let saved = main.clone();
            let child = saved.fork_from_checkpoint(&saved.root(), [3; 32]).unwrap();
            assert_eq!(child.content_root(), saved.content_root());
            assert_ne!(child.root(), saved.root());
            assert_eq!(
                child.row(8).unwrap().0.as_ptr(),
                saved.row(8).unwrap().0.as_ptr()
            );
            branch = Some(child.append(&child.root(), end, &[42], &[-500]).unwrap());
            main = saved
                .rollover(&saved.root(), 8, &keys[..end], &values[..end])
                .unwrap();
            assert_ne!(main.root(), saved.root());
            assert_eq!(main.content_root(), saved.content_root());
            assert_eq!(main.parent_root(), Some(saved.root()));
            assert_eq!(main.blocks().next().unwrap().epoch, 8);
            assert!(main.has_prefix(&saved));
        }
    }
    assert_eq!(main.epoch(), 8);
    assert_eq!(main.len(), 512 * PAGE);
    assert_eq!(main.blocks().next().unwrap().block_len, 512 * PAGE);
    let branch = branch.unwrap();
    assert_eq!(branch.row(64 * PAGE).unwrap(), (&[42][..], &[-500][..]));
    assert!(!main.has_prefix(&branch));
    let direct = genesis()
        .append(&genesis().root(), 0, &keys, &values)
        .unwrap();
    assert_eq!(main.content_root(), direct.content_root());
    assert_ne!(main.root(), direct.root());
}

#[test]
fn replay_checks_actual_partial_sources_and_each_authorized_predecessor() {
    let start = PublicKvCheckpoint::empty([5; 64], [1; 32], [2; 32], 0, 2).unwrap();
    let (k, mut v) = rows((PAGE + 4) * 2);
    let old = start.append(&start.root(), 0, &k, &v).unwrap();
    assert_eq!(old.row(PAGE + 4), Err(MoeError::InvalidKvGeometry));
    let other_session = PublicKvCheckpoint::empty([5; 64], [3; 32], [4; 32], 9, 2).unwrap();
    let prefix = other_session
        .append(
            &other_session.root(),
            0,
            &k[..2 * PAGE + 6],
            &v[..2 * PAGE + 6],
        )
        .unwrap();
    assert!(old.has_prefix(&prefix));
    for i in [0, 2 * PAGE + 1] {
        v[i] += 1;
        let different = other_session
            .append(
                &other_session.root(),
                0,
                &k[..2 * PAGE + 6],
                &v[..2 * PAGE + 6],
            )
            .unwrap();
        assert!(!old.has_prefix(&different));
        assert_eq!(
            old.rollover(&old.root(), 1, &k, &v).unwrap_err(),
            MoeError::KvLineageMismatch
        );
        v[i] -= 1;
    }
    assert_eq!(
        old.rollover(&old.root(), 1, &k, &v[..v.len() - 2])
            .unwrap_err(),
        MoeError::InvalidKvGeometry
    );
    assert_eq!(
        old.rollover(&old.root(), 2, &k, &v).unwrap_err(),
        MoeError::KvLineageMismatch
    );
    assert_eq!(
        old.rollover(&old.root(), 0, &k, &v).unwrap_err(),
        MoeError::KvLineageMismatch
    );
    assert_eq!(
        old.fork_from_checkpoint(&old.root(), old.edge_id())
            .unwrap_err(),
        MoeError::KvLineageMismatch
    );
    assert_eq!(
        old.fork_from_checkpoint(&start.root(), [8; 32])
            .unwrap_err(),
        MoeError::KvLineageMismatch
    );
    assert_eq!(
        old.append(&start.root(), old.len(), &[2, 3], &[4, 5])
            .unwrap_err(),
        MoeError::KvLineageMismatch
    );
    assert!(old.has_prefix(&start));
    assert!(!start.has_prefix(&old));
    assert!(!old.has_prefix(&genesis()));
    let other_width = PublicKvCheckpoint::empty([5; 64], [1; 32], [2; 32], 0, 1).unwrap();
    assert!(!old.has_prefix(&other_width));
    for (pos, keys, values) in [
        (0, &[2][..], &[3][..]),
        (old.len(), &[2], &[3]),
        (old.len(), &[1, 2], &[3]),
        (old.len(), &[], &[]),
    ] {
        assert_eq!(
            old.append(&old.root(), pos, keys, values).unwrap_err(),
            MoeError::InvalidKvGeometry
        );
    }
    for width in [0, 1025, usize::MAX] {
        assert_eq!(
            PublicKvCheckpoint::empty([5; 64], [1; 32], [2; 32], 0, width).unwrap_err(),
            MoeError::InvalidKvGeometry
        );
    }
    let too_many = vec![0; MAX_CONTEXT + 1];
    let empty = genesis();
    assert_eq!(
        empty
            .append(&empty.root(), 0, &too_many, &too_many)
            .unwrap_err(),
        MoeError::InvalidKvGeometry
    );
    let final_epoch = PublicKvCheckpoint::empty([5; 64], [1; 32], [2; 32], u64::MAX, 1).unwrap();
    assert_eq!(
        final_epoch
            .rollover(&final_epoch.root(), 0, &[], &[])
            .unwrap_err(),
        MoeError::KvLineageMismatch
    );
}
