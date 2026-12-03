use oboro::core::wire::{IoDescriptors, MoeSubMode, PublicRequestIo, PublicStatement};
use oboro::core::{ArithmeticProfile, ObroHeader, RegimeFlags, WireLimits};
use oboro::moe::attention::{ClusterVisit, PrefixTrieClusterHeader, PublicPrefixBatch};
use oboro::moe::PublicKvCheckpoint;
use oboro::public_kv::bind_public_kv_append;
use oboro::{ChallengePhase, Ext12M31, OboroErrorCode};

fn branch(edge: u8, root: u8, prefix: usize, suffix: usize) -> PrefixTrieClusterHeader {
    PrefixTrieClusterHeader {
        trie_edge_id: [edge; 32],
        t_sys: prefix,
        t_suf: suffix,
        fixed_fanout: 2,
        kv_sys_root: [root; 64],
        kv_prev_root: [3; 64],
        kv_next_root: [4; 64],
    }
}

#[test]
fn padded_dfs_reads_shared_sources_once_and_preserves_every_slot() {
    let branches = [branch(3, 8, 2, 1), branch(1, 6, 2, 2), branch(2, 8, 2, 2)];
    let plan = PublicPrefixBatch::new(&branches, 3, 2, 4, 4).unwrap();
    let mut system_reads = Vec::new();
    let mut slots = Vec::new();
    let records: Vec<_> = plan.records().collect();
    for visit in plan.visits() {
        match visit {
            ClusterVisit::System {
                slot,
                root_and_rows,
            } => {
                if let Some((root, rows)) = root_and_rows {
                    system_reads.push((slot, root[0], rows));
                }
            }
            ClusterVisit::Child {
                system_slot,
                child_slot,
                branch,
            } => slots.push((system_slot, child_slot, branch.map(|b| b.trie_edge_id[0]))),
        }
    }
    assert_eq!(system_reads, [(0, 6, 2), (1, 8, 2)]);
    assert_eq!(
        slots,
        [
            (0, 0, Some(1)),
            (0, 1, None),
            (1, 0, Some(2)),
            (1, 1, Some(3)),
            (2, 0, None),
            (2, 1, None)
        ]
    );
    let reordered = [
        branches[2].clone(),
        branches[0].clone(),
        branches[1].clone(),
    ];
    assert_eq!(
        plan.schedule_digest(),
        PublicPrefixBatch::new(&reordered, 3, 2, 4, 4)
            .unwrap()
            .schedule_digest()
    );
    let other = [branch(3, 8, 1, 3)];
    let different = PublicPrefixBatch::new(&other, 3, 2, 4, 4).unwrap();
    let alternative: Vec<_> = different.records().collect();
    assert_eq!(records.len(), 9);
    assert_eq!(
        records.len() * records[0].len(),
        alternative.len() * alternative[0].len()
    );
    assert_ne!(records, alternative);
    assert_ne!(plan.schedule_digest(), different.schedule_digest());
    for invalid in [
        vec![branch(1, 6, 1, 1), branch(1, 8, 1, 1)],
        vec![branch(1, 6, 1, 1), branch(2, 6, 2, 1)],
    ] {
        assert!(PublicPrefixBatch::new(&invalid, 3, 2, 4, 4).is_err());
    }
}

#[test]
fn real_append_matches_independent_v1_anchors_and_prior_contents() {
    let src = [17; 64];
    let session = [18; 32];
    let edge = [19; 32];
    let base = PublicKvCheckpoint::empty(src, session, edge, 2, 1).unwrap();
    let k = vec![13; 1024];
    let v = vec![-7; 1024];
    let system = base.append(&base.root(), 0, &k[..32], &v[..32]).unwrap();
    let previous = base.append(&base.root(), 0, &k, &v).unwrap();
    let next = previous
        .append(&previous.root(), 1024, &[321], &[-39])
        .unwrap();
    let bounds = WireLimits::default();
    let header = ObroHeader::new(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::from_bits_checked(0).unwrap(),
        123,
    );
    let stmt = PublicStatement {
        session_id: session,
        trie_edge_id: edge,
        e_epoch: 2,
        t_ctx: 1024,
        t_new: 1,
        t_chk: 1,
        world_b_numerator: 1,
        model_manifest_digest: [1; 64],
        ir_static_digest: [2; 64],
        lut_digest: [3; 64],
        rope_2d_root: [4; 64],
        kv_sys_root: system.content_root(),
        kv_prev_root: previous.root(),
        kv_next_root: next.root(),
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
            prompt_tokens: vec![0],
            checked_claims: vec![(1024, 1)],
        }]),
    };
    let bind = |s: &PublicStatement, sys: &PublicKvCheckpoint, post: &PublicKvCheckpoint| {
        bind_public_kv_append(&header, s, &src, sys, &previous, post, &bounds).map_err(|e| e.code())
    };
    let challenge = |mut tr: oboro::Transcript512| {
        tr.squeeze_ext::<Ext12M31>(ChallengePhase::Sumcheck, b"after-append")
            .unwrap()
    };
    let expected = challenge(bind(&stmt, &system, &next).unwrap());
    assert_eq!(
        expected,
        challenge(
            bind_public_kv_append(
                &ObroHeader {
                    payload_len: 456,
                    ..header
                },
                &stmt,
                &src,
                &system,
                &previous,
                &next,
                &bounds
            )
            .unwrap()
        )
    );
    let mut other_static = stmt.clone();
    other_static.ir_static_digest[2] ^= 1;
    assert_ne!(
        expected,
        challenge(bind(&other_static, &system, &next).unwrap())
    );
    let other_system = base.append(&base.root(), 0, &[-19; 32], &v[..32]).unwrap();
    let mut wrong = stmt.clone();
    wrong.kv_sys_root = other_system.content_root();
    assert_eq!(
        bind(&wrong, &other_system, &next).err().unwrap().as_str(),
        "OBR-MOE-028"
    );
    for i in 0..6 {
        let mut wrong = stmt.clone();
        match i {
            0 => wrong.kv_next_root[0] ^= 1,
            1 => wrong.kv_prev_root[0] ^= 1,
            2 => wrong.kv_sys_root[0] ^= 1,
            3 => wrong.trie_edge_id[0] ^= 1,
            4 => wrong.session_id[0] ^= 1,
            _ => wrong.e_epoch += 1,
        }
        assert!(bind(&wrong, &system, &next).is_err());
    }
    let invalid_version = ObroHeader {
        version: 2,
        ..header
    };
    let err = bind_public_kv_append(
        &invalid_version,
        &stmt,
        &src,
        &system,
        &previous,
        &next,
        &bounds,
    )
    .err()
    .unwrap();
    assert_eq!(err.code().as_str(), "OBR-WIRE-003");
    for profile in [
        ArithmeticProfile::NativeFp8Ziv,
        ArithmeticProfile::NativeBf16Ziv,
        ArithmeticProfile::NativeMxfp4Ziv,
    ] {
        assert!(bind_public_kv_append(
            &ObroHeader { profile, ..header },
            &stmt,
            &src,
            &system,
            &previous,
            &next,
            &bounds
        )
        .is_err());
    }
    let zk = ObroHeader {
        flags: RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0).unwrap(),
        ..header
    };
    assert!(bind_public_kv_append(&zk, &stmt, &src, &system, &previous, &next, &bounds).is_err());
    let mut batch = stmt.clone();
    if let IoDescriptors::PPub(requests) = &mut batch.io_descriptors {
        requests.push(requests[0].clone());
    }
    assert!(bind(&batch, &system, &next).is_err());

    let mut no_system = stmt.clone();
    no_system.kv_sys_root = [0; 64];
    assert!(bind(&no_system, &base, &next).is_ok());
    assert!(bind(&no_system, &system, &next).is_err());
    no_system.kv_sys_root = base.content_root();
    assert!(bind(&no_system, &base, &next).is_err());

    let fresh = PublicKvCheckpoint::empty(src, session, [0; 32], 2, 1).unwrap();
    let prefill = fresh.append(&fresh.root(), 0, &[13], &[-7]).unwrap();
    let mut turn_zero = stmt.clone();
    turn_zero.t_ctx = 0;
    turn_zero.trie_edge_id = [0; 32];
    turn_zero.kv_prev_root = [0; 64];
    turn_zero.kv_next_root = prefill.root();
    turn_zero.io_descriptors = IoDescriptors::PPub(vec![PublicRequestIo {
        prompt_tokens: vec![0],
        checked_claims: vec![(0, 1)],
    }]);
    let begin = |s: &PublicStatement, sys: &PublicKvCheckpoint| {
        bind_public_kv_append(&header, s, &src, sys, &fresh, &prefill, &bounds)
            .map_err(|e| e.code())
    };
    turn_zero.kv_sys_root = [0; 64];
    assert!(begin(&turn_zero, &fresh).is_ok());
    turn_zero.kv_sys_root = prefill.content_root();
    assert!(begin(&turn_zero, &prefill).is_ok());
    turn_zero.kv_sys_root = other_system.content_root();
    assert!(begin(&turn_zero, &other_system).is_err());
    turn_zero.kv_sys_root = [0; 64];
    turn_zero.kv_prev_root = fresh.root();
    assert!(begin(&turn_zero, &fresh).is_err());
    turn_zero.kv_prev_root = [0; 64];
    turn_zero.trie_edge_id = edge;
    assert!(begin(&turn_zero, &fresh).is_err());
    let fork = previous
        .fork_from_checkpoint(&previous.root(), [222; 32])
        .unwrap();
    let fork_next = fork.append(&fork.root(), 1024, &[321], &[-39]).unwrap();
    let mut wrong = stmt.clone();
    wrong.kv_next_root = fork_next.root();
    assert!(bind(&wrong, &system, &fork_next).is_err());
}
