use super::*;
use oboro_pcs::merkle_q44::{hash_internal_node, hash_salted_leaf};

fn fixture(root: [u8; 64]) -> (ModelRegistry, [u8; 64]) {
    fixture_with_grid(root, Bf16DigitGrid::from_descriptor(-133, 38).unwrap())
}

fn fixture_with_grid(root: [u8; 64], grid: Bf16DigitGrid) -> (ModelRegistry, [u8; 64]) {
    let raw = [5; 64];
    let mut list = INVENTORY_DOMAIN.to_vec();
    list.extend(raw);
    let norms: Vec<Vec<u16>> = (0..NORM_COUNT)
        .map(|i| vec![0x3f80 + i as u16; 4096])
        .collect();
    for row in &norms {
        let bytes: Vec<_> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
        list.extend(sha512(&bytes));
    }
    let mut roles = Vec::new();
    for slot in 0..PROJECTION_COUNT {
        let role = projection_role(slot).unwrap();
        assert_eq!(projection_slot(role).unwrap(), slot);
        let id = sha512(projection_name(role).as_bytes());
        list.extend(id);
        let mut tiles = tile_templates(role, grid, id).unwrap();
        for tile in &mut tiles {
            tile.root = sha512(&tile.source_ids[0].to_le_bytes());
        }
        roles.push(tiles);
    }
    let pin = sha512(&list);
    (
        ModelRegistry::admit(raw, root, norms, roles, &pin).unwrap(),
        pin,
    )
}

#[cfg(feature = "proving")]
#[test]
fn changed_k_control_refuses_unrelated_physical_inventory() {
    let (registry, _) = fixture([9; 64]);
    assert!(ModelRegistry::encode_changed_k_control(
        registry.embedding_raw,
        registry.embedding_root,
        registry.norms,
        registry.projections
    )
    .is_err());
}

#[test]
fn registry_roundtrip_pins_entire_raw_inventory_and_every_salted_root() {
    let (registry, inventory) = fixture([9; 64]);
    let bytes = registry.encode().unwrap();
    let digest = sha512(&bytes);
    assert_eq!(registry.digest(), digest);
    assert!((383.69..383.70).contains(&registry.interactive_bits()));
    assert_eq!(
        registry.projections.iter().map(Vec::len).sum::<usize>(),
        1854
    );
    let copy = ModelRegistry::decode_inventory(&bytes, digest, &inventory).unwrap();
    assert_eq!(copy.encode().unwrap(), bytes);
    assert!(ModelRegistry::decode(&bytes, digest).is_err());
    let mut switched_norm = bytes.clone();
    let norm0 = 16 + 2 * 64;
    let norm1 = norm0 + 2 * 4096;
    let (a, b) = switched_norm.split_at_mut(norm1);
    a[norm0..].swap_with_slice(&mut b[..8192]);
    assert!(
        ModelRegistry::decode_inventory(&switched_norm, sha512(&switched_norm), &inventory)
            .is_err()
    );
    let mut bad_root = bytes.clone();
    *bad_root.last_mut().unwrap() ^= 1;
    assert!(ModelRegistry::decode_inventory(&bad_root, digest, &inventory).is_err());
    // An attacker can rewrite the frame length when deleting the final root.
    let mut omitted = bytes[..bytes.len() - 64].to_vec();
    let n = omitted.len() as u64 - 16;
    omitted[8..16].copy_from_slice(&n.to_le_bytes());
    assert!(ModelRegistry::decode_inventory(&omitted, sha512(&omitted), &inventory).is_err());
}

#[test]
fn constrained_registration_rejects_reordered_equally_shaped_tiles_or_roles() {
    let (mut registry, inventory) = fixture([9; 64]);
    // K and V are the same shape. Their source IDs and role slots differ.
    registry.projections.swap(1, 2);
    assert!(ModelRegistry::admit(
        registry.embedding_raw,
        registry.embedding_root,
        registry.norms.clone(),
        registry.projections.clone(),
        &inventory
    )
    .is_err());
    registry.projections.swap(1, 2);
    registry.projections.last_mut().unwrap().swap(0, 1);
    assert!(ModelRegistry::admit(
        registry.embedding_raw,
        registry.embedding_root,
        registry.norms,
        registry.projections,
        &inventory
    )
    .is_err());
}

struct MissingTile(usize);
impl SingletonReceipts for MissingTile {
    fn next_tile(&mut self, slot: u32, offset: u32) -> Result<Vec<u8>, OboroError> {
        assert_eq!((slot, offset), (0, 0));
        self.0 += 1;
        Err(invalid("missing test projection receipt"))
    }
    fn finish(&mut self) -> Result<(), OboroError> {
        panic!("incomplete proof reached EOF check")
    }
}

#[test]
fn genuine_salted_embedding_reaches_first_projection_and_wrong_rows_do_not() {
    let token = 7;
    let mut words = vec![0x3f80; 4096];
    let cells = vec![M31::new(0x3f80); 4096];
    let path = MerkleAuthPath512 {
        leaf_index: token as usize,
        salt: [8; 64],
        siblings: (0..17).map(|i| [i; 64]).collect(),
    };
    let mut root = hash_salted_leaf(
        EMBEDDING_SOURCE_ID,
        4096,
        u64::from(token),
        &path.salt,
        &cells,
    );
    for (depth, sibling) in path.siblings.iter().enumerate() {
        root = if (token >> depth) & 1 == 0 {
            hash_internal_node(&root, sibling)
        } else {
            hash_internal_node(sibling, &root)
        };
    }
    let (registry, _) = fixture(root);
    let mut missing = MissingTile(0);
    let limits = WireLimits::default();
    assert!(registry
        .verify(token, 0, &words, &path, &mut missing, &limits)
        .is_err());
    assert_eq!(missing.0, 1);
    assert!(registry
        .verify(token + 1, 0, &words, &path, &mut missing, &limits)
        .is_err());
    words[0] ^= 1;
    assert!(registry
        .verify(token, 0, &words, &path, &mut missing, &limits)
        .is_err());
    assert_eq!(missing.0, 1);
}

#[test]
fn serving_response_must_match_actual_full_vocab_argmax() {
    struct Rows;
    impl SingletonSource for Rows {
        type Error = OboroError;
        fn embedding(&mut self, _: u32) -> Result<Vec<u16>, Self::Error> {
            Ok(vec![0x3f80; 2])
        }
        fn norm(&mut self, _: NormRole) -> Result<Vec<u16>, Self::Error> {
            Ok(vec![0x3f80; 2])
        }
        fn project(
            &mut self,
            role: ProjectionRole,
            input: &[u16],
            outputs: usize,
        ) -> Result<Vec<u16>, Self::Error> {
            let mut out = vec![0; outputs];
            if role == ProjectionRole::Head {
                out[1] = oboro_ir::native_fp::bf16_dot(input, &[0x3f80; 2])?.bits;
            }
            Ok(out)
        }
    }
    let shape = SingletonShape {
        layers: 1,
        width: 2,
        ffn_width: 2,
        query_heads: 1,
        kv_heads: 1,
        head_width: 2,
        vocabulary_size: 2,
    };
    let actual = execute_singleton(&shape, 0, EPSILON_BITS, &mut Rows).unwrap();
    assert_eq!(actual.logits, [0, 0x4000]);
    check_served_token(&actual, 1).unwrap();
    assert!(check_served_token(&actual, 0).is_err());
}

#[test]
fn pair_checks_both_registered_embeddings_and_requires_each_receipt() {
    // Adjacent tokens share an upper path but select distinct authentic rows.
    let tokens = [6u32, 7u32];
    let words = [vec![0x3f80u16; 4096], vec![0x4000u16; 4096]];
    let salts = [[6; 64], [7; 64]];
    let leaf = |i: usize| {
        let cells = vec![M31::new(u32::from(words[i][0])); 4096];
        hash_salted_leaf(
            EMBEDDING_SOURCE_ID,
            4096,
            u64::from(tokens[i]),
            &salts[i],
            &cells,
        )
    };
    let leaves = [leaf(0), leaf(1)];
    let shared: Vec<_> = (1..17).map(|d| [d; 64]).collect();
    let mut root = hash_internal_node(&leaves[0], &leaves[1]);
    for (d, sibling) in shared.iter().enumerate() {
        root = if (tokens[0] >> (d + 1)) & 1 == 0 {
            hash_internal_node(&root, sibling)
        } else {
            hash_internal_node(sibling, &root)
        };
    }
    let paths = [0, 1].map(|i| MerkleAuthPath512 {
        leaf_index: tokens[i] as usize,
        salt: salts[i],
        siblings: [vec![leaves[1 - i]], shared.clone()].concat(),
    });
    let (registry, _) = fixture(root);
    let ctx = registry.pair_context(tokens, 1, 0, 0).unwrap();
    assert_eq!(ctx.registry_sha512, registry.digest());
    assert_eq!(ctx.request_sha512, pair_request_sha512(tokens, 1).unwrap());
    let mut streams = [MissingTile(0), MissingTile(0)];
    let limits = WireLimits::default();
    let openings = [(&words[0][..], &paths[0]), (&words[1][..], &paths[1])];
    let swapped = [openings[1], openings[0]];
    let result = registry.verify_pair(tokens, 0, swapped, &mut streams, &limits);
    assert!(matches!(
        result,
        Err(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "embedding path does not match requested token row"
        }))
    ));
    let forged = [openings[0], (&words[0][..], &paths[1])];
    assert!(registry
        .verify_pair(tokens, 0, forged, &mut streams, &limits)
        .is_err());
    assert_eq!([streams[0].0, streams[1].0], [0, 0]);
    let result = registry.verify_pair(tokens, 0, openings, &mut streams, &limits);
    assert!(matches!(
        result,
        Err(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "missing test projection receipt"
        }))
    ));
    assert_eq!([streams[0].0, streams[1].0], [1, 0]);
}

#[test]
fn pair_charges_both_positions_before_admission() {
    let (mut registry, _) = fixture([8; 64]);
    assert!(
        (registry.interactive_bits() - registry.pair_interactive_bits().unwrap() - 1.0).abs()
            < 1e-12
    );
    registry.interactive_error = 2.0_f64.powi(-361);
    assert_eq!(registry.pair_interactive_bits().unwrap(), 360.0);
    registry.interactive_error = f64::from_bits(registry.interactive_error.to_bits() + 1);
    assert!(registry.pair_interactive_bits().is_err());
}

impl JointBlockFiles for MissingTile {
    fn activations(
        &mut self,
        slot: u32,
        positions: usize,
        width: usize,
    ) -> Result<Vec<Vec<u16>>, OboroError> {
        assert_eq!((slot, width), (0, 4096));
        Ok(vec![vec![0; width]; positions])
    }
}

#[test]
fn generation_authenticates_every_embedding_and_charges_the_complete_joint_schedule() {
    // These two leaves lie under different children of the root. Build each
    // branch separately, then use its top hash as the other leaf's final sibling.
    let tokens = [128000u32, 9906];
    let words = tokens.map(|id| vec![if id == 9906 { 0x3f80 } else { 0x4000 }; 4096]);
    let mut paths = tokens.map(|id| MerkleAuthPath512 {
        leaf_index: id as usize,
        salt: [id as u8; 64],
        siblings: (0..16).map(|d| [d + 1; 64]).collect(),
    });
    let branches = [0, 1].map(|i| {
        let path = &paths[i];
        let cells = vec![M31::new(u32::from(words[i][0])); 4096];
        let mut node = hash_salted_leaf(
            EMBEDDING_SOURCE_ID,
            4096,
            u64::from(tokens[i]),
            &path.salt,
            &cells,
        );
        for (d, sibling) in path.siblings.iter().enumerate() {
            node = if (tokens[i] >> d) & 1 == 0 {
                hash_internal_node(&node, sibling)
            } else {
                hash_internal_node(sibling, &node)
            };
        }
        node
    });
    paths[0].siblings.push(branches[1]);
    paths[1].siblings.push(branches[0]);
    let (mut registry, _) = fixture(hash_internal_node(&branches[1], &branches[0]));
    linked_reply_groups(&registry, tokens, &words, &paths);
    let reply: Vec<_> = (0..7).map(|i| tokens[i % 2]).collect();
    let request = GenerationRequest::new(&tokens, 7, &reply).unwrap();
    let winners: Vec<_> = [vec![7], reply].concat();
    let mut embeddings: Vec<_> = request
        .inputs()
        .iter()
        .map(|&id| {
            let i = usize::from(id == tokens[1]);
            (words[i].clone(), paths[i].clone())
        })
        .collect();
    let pins = [[0; 64]; 8];
    let mut files = MissingTile(0);
    let verdict = |openings: &[(Vec<u16>, MerkleAuthPath512)], files: &mut MissingTile| {
        registry
            .verify_generation(
                &request,
                &winners,
                &pins,
                openings,
                files,
                &WireLimits::default(),
            )
            .err()
    };
    assert!(matches!(
        verdict(&embeddings, &mut files),
        Some(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "missing test projection receipt"
        }))
    ));
    assert_eq!(files.0, 1);
    let mut unverified = MissingTile(0);
    assert!(matches!(
        registry
            .verify_generation_prefixes(
                &request,
                &winners,
                &pins,
                &embeddings,
                &mut unverified,
                &WireLimits::default(),
                [41; 64],
                &[8]
            )
            .err(),
        Some(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "missing test projection receipt"
        }))
    ));
    assert_eq!(unverified.0, 1);
    let mut token_only = MissingTile(0);
    assert!(matches!(
        registry
            .verify_greedy_reply(
                &request,
                &embeddings,
                &mut token_only,
                &WireLimits::default()
            )
            .err(),
        Some(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "missing test projection receipt"
        }))
    ));
    assert_eq!(token_only.0, 1);
    assert!(registry
        .verify_greedy_reply(
            &request,
            &embeddings[..7],
            &mut token_only,
            &WireLimits::default()
        )
        .is_err());
    assert_eq!(token_only.0, 1);
    // Both rows/paths are individually valid for the registered root. Swapping
    // the two final entries must reject before any opening is consumed.
    embeddings.swap(6, 7);
    assert!(matches!(
        verdict(&embeddings, &mut files),
        Some(OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "embedding path does not match requested token row"
        }))
    ));
    assert_eq!(files.0, 1);
    embeddings.swap(6, 7);
    embeddings[7].1.siblings[3][0] ^= 1;
    assert!(verdict(&embeddings, &mut files).is_some());
    assert_eq!(files.0, 1);
    let q = registry.generation_context(&request, 0, 0).unwrap();
    assert_eq!(q.registry_sha512, registry.digest());
    assert_ne!(q.request_sha512, request.digest());
    assert!(registry.generation_context(&request, 0, 1).is_err());
    assert!(registry.generation_context(&request, 225, 0).is_err());
    assert!(registry.generation_interactive_bits(32).unwrap() >= 360.0);
    assert!(registry.generation_interactive_bits(33).is_err());
    for a in registry.projections.iter_mut().flatten() {
        a.levels[0].q_queries = 1380;
        oboro_pcs::udr::require_policy3_security(a.joint_interactive_error(32).unwrap()).unwrap();
    }
    assert!(registry.generation_interactive_bits(32).is_err());
}

#[test]
fn append_restore_admits_only_the_authorized_current_head_and_session() {
    // A verifier-owned synthetic state pin lets us test the transport boundary
    // without treating the synthetic state as a real checkpoint computation.
    let registry = fixture([11; 64]).0;
    let session = [17; 64];
    let position = 8;
    let mut bytes = b"OBKV\x01\0\0\0".to_vec();
    for field in [0u32, position, 8, 7] {
        bytes.extend(field.to_le_bytes());
    }
    for hash in [registry.digest(), session, [19; 64], [23; 64]] {
        bytes.extend(hash);
    }
    for token in [128000u32, 9906, 4, 0, 9, 3, 7, 2] {
        bytes.extend(token.to_le_bytes());
    }
    let kv_start = bytes.len();
    bytes.resize(kv_start + position as usize * 32 * 2 * 1024 * 2, 0);
    bytes[kv_start + 1] = 0x80; // public signed zero
    let pin = sha512(&bytes);
    let load = |b: &[u8], d, s, e, n| registry.restore_prefix(b, d, s, e, n);
    let prefix = load(&bytes, pin, session, 0, 8).unwrap();
    assert_eq!(
        (prefix.position(), prefix.next_token(), prefix.digest()),
        (8, 7, pin)
    );
    assert_eq!(prefix.encode(), bytes);
    assert!(load(&bytes, pin, session, 0, 9).is_err());
    assert!(load(&bytes, pin, session, 1, 8).is_err());
    assert!(load(&bytes, pin, [18; 64], 0, 8).is_err());
    let claim = AppendClaim {
        input_token: 7,
        expected_token: 11,
        logits_sha512: [27; 64],
    };
    let ctx = registry.append_context(&prefix, claim, 0, 0).unwrap();
    assert!(registry
        .append_context(
            &prefix,
            AppendClaim {
                input_token: 8,
                ..claim
            },
            0,
            0
        )
        .is_err());
    assert!(registry.append_context(&prefix, claim, 225, 0).is_err());
    assert!(registry.append_context(&prefix, claim, 0, 1).is_err());
    assert_ne!(
        ctx.request_sha512,
        registry
            .append_context(
                &prefix,
                AppendClaim {
                    expected_token: 10,
                    ..claim
                },
                0,
                0
            )
            .unwrap()
            .request_sha512
    );
    assert_ne!(
        ctx.request_sha512,
        registry
            .append_context(
                &prefix,
                AppendClaim {
                    logits_sha512: [26; 64],
                    ..claim
                },
                0,
                0
            )
            .unwrap()
            .request_sha512
    );

    let mut other = bytes.clone();
    other[kv_start + 1] = 0; // valid finite K/V under another authenticated prefix
    assert!(load(&other, pin, session, 0, 8).is_err());
    let replacement = load(&other, sha512(&other), session, 0, 8).unwrap();
    assert_ne!(
        ctx.request_sha512,
        registry
            .append_context(&replacement, claim, 0, 0)
            .unwrap()
            .request_sha512
    );
    other[24] ^= 1; // model digest, even with a new transport digest
    assert!(load(&other, sha512(&other), session, 0, 8).is_err());
    other[24] ^= 1;
    other[kv_start..kv_start + 2].copy_from_slice(&0x7f80u16.to_le_bytes());
    assert!(load(&other, sha512(&other), session, 0, 8).is_err());
    for at in [0, 4, 5, 8, 12, 16] {
        let mut malformed = bytes.clone();
        malformed[at] ^= 1;
        assert!(load(&malformed, sha512(&malformed), session, 0, 8).is_err());
    }
    assert!(load(&bytes[1..], sha512(&bytes[1..]), session, 0, 8).is_err());
    assert!(registry.append_interactive_bits().unwrap() < registry.interactive_bits() - 5.0);
    assert!(registry.append_interactive_bits().unwrap() >= 360.0);
}

/// Runs on the two-leaf embedding tree of the generation test. The states are
/// verifier-owned synthetic pins: they test the boundary, not a real K/V computation.
fn linked_reply_groups(
    registry: &ModelRegistry,
    pair: [u32; 2],
    words: &[Vec<u16>; 2],
    paths: &[MerkleAuthPath512; 2],
) {
    let stream: Vec<_> = (0..70).map(|i| pair[i % 2]).collect();
    let request = ReplyRequest::new(&stream[..20], &stream[20..]).unwrap();
    assert_eq!((request.inputs().len(), request.groups()), (69, 3));
    let opening = |id: &u32| {
        let i = usize::from(*id == pair[1]);
        (words[i].clone(), paths[i].clone())
    };
    let embeddings: Vec<_> = request.inputs().iter().map(opening).collect();
    let limits = WireLimits::default();
    let missing = |r: Result<_, OboroError>| {
        matches!(
            r.err(),
            Some(OboroError::Verify(VerifyError::InvalidPolicy {
                reason: "missing test projection receipt"
            }))
        )
    };
    let mut files = MissingTile(0);
    let start = || ReplyPrefix::start(registry.digest(), &request).unwrap();
    // A full first group reaches its first receipt. A short or long one does not.
    assert!(missing(registry.verify_reply_group(
        &request,
        start(),
        &embeddings[..32],
        &mut files,
        &limits
    )));
    for n in [31, 33] {
        assert!(registry
            .verify_reply_group(&request, start(), &embeddings[..n], &mut files, &limits)
            .is_err());
    }
    assert_eq!(files.0, 1);

    let state = |position: u32, request: &ReplyRequest, kv_positions: usize| {
        let mut bytes = b"OBRK\x01\0\0\0".to_vec();
        bytes.extend(position.to_le_bytes());
        bytes.extend(registry.digest());
        bytes.extend(request.digest());
        bytes.resize(bytes.len() + kv_positions * 32 * 2 * 1024 * 2, 0);
        bytes
    };
    let load = |b: &[u8], pin| ReplyPrefix::restore(registry.digest(), &request, b, pin);
    let bytes = state(32, &request, 32);
    let pin = sha512(&bytes);
    let prefix = load(&bytes, pin).unwrap();
    assert_eq!((prefix.position(), prefix.encode()), (32, bytes.clone()));
    // The second group starts at the restored position and needs its own 32 rows.
    assert!(registry
        .verify_reply_group(&request, prefix, &embeddings[..31], &mut files, &limits)
        .is_err());
    assert_eq!(files.0, 1);
    assert!(missing(registry.verify_reply_group(
        &request,
        load(&bytes, pin).unwrap(),
        &embeddings[32..64],
        &mut files,
        &limits
    )));
    assert_eq!(files.0, 2);
    // The last group holds the five remaining positions.
    let last = state(64, &request, 64);
    let mut tail = |n: usize| {
        let prefix = load(&last, sha512(&last)).unwrap();
        registry.verify_reply_group(
            &request,
            prefix,
            &embeddings[64..64 + n],
            &mut files,
            &limits,
        )
    };
    assert!(tail(4).is_err());
    assert!(missing(tail(5)));
    assert_eq!(files.0, 3);

    // Substituted or altered state, wrong extent, position, model or request.
    let mut other = bytes.clone();
    other[141] = 0x80; // a valid signed zero under another digest
    assert!(load(&other, pin).is_err());
    load(&other, sha512(&other)).unwrap();
    other[140..142].copy_from_slice(&0x7f80u16.to_le_bytes());
    assert!(load(&other, sha512(&other)).is_err());
    for bad in [
        state(64, &request, 32),
        state(32, &request, 64),
        state(16, &request, 16),
        state(0, &request, 0),
        state(96, &request, 96),
        [bytes.as_slice(), &[0]].concat(),
        bytes[..bytes.len() - 1].to_vec(),
    ] {
        assert!(load(&bad, sha512(&bad)).is_err());
    }
    for at in [0, 4, 8, 12, 76] {
        let mut bad = bytes.clone();
        bad[at] ^= 1;
        assert!(load(&bad, sha512(&bad)).is_err());
    }
    // One changed word just past the first boundary is another request: its
    // state, group digests and feedback all differ.
    let mut changed = stream.clone();
    changed[33] = pair[0];
    let changed = ReplyRequest::new(&changed[..20], &changed[20..]).unwrap();
    let foreign = state(32, &changed, 32);
    assert!(load(&foreign, sha512(&foreign)).is_err());
    let foreign =
        ReplyPrefix::restore(registry.digest(), &changed, &foreign, sha512(&foreign)).unwrap();
    assert!(registry
        .verify_reply_group(&request, foreign, &embeddings[32..64], &mut files, &limits)
        .is_err());
    assert_eq!(files.0, 3);
    let context = |r: &ReplyRequest, g| registry.reply_group_context(r, g, 0, 0).unwrap();
    assert_ne!(
        context(&request, 0).request_sha512,
        context(&request, 1).request_sha512
    );
    assert_ne!(
        context(&request, 1).request_sha512,
        context(&request, 2).request_sha512
    );
    assert_ne!(
        context(&request, 0).request_sha512,
        context(&changed, 0).request_sha512
    );
    assert_ne!(context(&request, 0).request_sha512, request.digest());
    assert!(registry.reply_group_context(&request, 3, 0, 0).is_err());
    assert!(registry.reply_group_context(&request, 0, 225, 0).is_err());
    assert!(registry.reply_group_context(&request, 0, 0, 1).is_err());

    // The whole request is charged before any group is admitted.
    let full = ReplyRequest::new(&[7; 512], &[7; 512]).unwrap();
    assert_eq!((full.inputs().len(), full.groups()), (1023, 32));
    let one = registry.generation_interactive_bits(32).unwrap();
    let all = registry.reply_interactive_bits(&full).unwrap();
    // 32 groups of the fixture cost exactly five bits against one cohort.
    assert!(all >= 360.0 && (one - all - 5.0).abs() < 1e-9);
    let mut weak = fixture([8; 64]).0;
    weak.interactive_error = registry.interactive_error;
    for a in weak.projections.iter_mut().flatten() {
        a.levels[0].q_queries = 1380;
    }
    assert!(weak.reply_interactive_bits(&full).is_err());
    // An under-charged registry refuses the group before reading a receipt.
    let first = ReplyPrefix::start(weak.digest(), &request).unwrap();
    assert!(weak
        .verify_reply_group(&request, first, &embeddings[..32], &mut files, &limits)
        .is_err());
    assert_eq!(files.0, 3);

    // One opening per tile for the whole request costs what one cohort costs.
    let wide = registry.reply_wide_interactive_bits(&full).unwrap();
    assert!((wide - one).abs() < 1e-9);
    assert!(weak.reply_wide_interactive_bits(&full).is_err());
    // It reads the first claims frame only with every embedding and a charged
    // registry. Otherwise no group is opened.
    let wide = |registry: &ModelRegistry, embeddings: &[(Vec<u16>, MerkleAuthPath512)]| {
        let (mut opened, mut openings) = (0, MissingTile(0));
        let open = |_| {
            opened += 1;
            Ok(MissingTile(0))
        };
        let r = registry.verify_reply(&request, embeddings, open, &mut openings, &limits);
        assert_eq!(openings.0, 0);
        let reached = matches!(
            r.err(),
            Some(OboroError::Verify(VerifyError::InvalidPolicy {
                reason: "missing test projection receipt"
            }))
        );
        (reached, opened)
    };
    assert_eq!(wide(registry, &embeddings), (true, 3));
    assert_eq!(wide(registry, &embeddings[..68]), (false, 0));
    assert_eq!(wide(&weak, &embeddings), (false, 0));

    // Replies issued together share one opening per tile, so five full replies
    // cost what one cohort costs. A sixth is outside the opening's bound.
    let session = registry.session_interactive_bits(&[&full; 5]).unwrap();
    assert!((session - one).abs() < 1e-9);
    assert!(registry.session_interactive_bits(&[&full; 6]).is_err());
    // Six short replies stay well under 5,120 total positions but still exceed MAX_SESSION_REPLIES.
    let short = ReplyRequest::new(&[7; 4], &[7; 4]).unwrap();
    assert!(registry.session_interactive_bits(&[&short; 6]).is_err());
    assert!(registry.session_interactive_bits(&[]).is_err());
    // Every group of every reply is opened, in session order, before a claim is
    // read. A reply short of an embedding stops the session before that.
    let other: Vec<_> = changed.inputs().iter().map(opening).collect();
    let session = |second: &[(Vec<u16>, MerkleAuthPath512)]| {
        let (mut opened, mut openings) = (Vec::new(), MissingTile(0));
        let open = |b, g| {
            opened.push((b, g));
            Ok(MissingTile(0))
        };
        let replies = [(&request, &embeddings[..]), (&changed, second)];
        let r = registry.verify_session(&replies, open, &mut openings, &limits);
        assert_eq!(openings.0, 0);
        let reached = matches!(
            r.err(),
            Some(OboroError::Verify(VerifyError::InvalidPolicy {
                reason: "missing test projection receipt"
            }))
        );
        (reached, opened)
    };
    let groups = vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)];
    assert_eq!(session(&other), (true, groups));
    assert_eq!(session(&other[..68]), (false, vec![]));
}

fn zero_reply_fixture(
    digits: usize,
) -> (
    ModelRegistry,
    ReplyRequest,
    [(Vec<u16>, MerkleAuthPath512); 1],
) {
    let token = 0u32;
    let embedding = vec![0u16; 4096];
    let cells = vec![M31::ZERO; 4096];
    let path = MerkleAuthPath512 {
        leaf_index: token as usize,
        salt: [9; 64],
        siblings: (0..17).map(|d| [d + 1; 64]).collect(),
    };
    let mut root = hash_salted_leaf(
        EMBEDDING_SOURCE_ID,
        4096,
        u64::from(token),
        &path.salt,
        &cells,
    );
    for sibling in &path.siblings {
        root = hash_internal_node(&root, sibling);
    }
    let grid = Bf16DigitGrid::from_descriptor(0, digits).unwrap();
    let (registry, _) = fixture_with_grid(root, grid);
    // One evaluated position with all-zero logits -> lowest-index argmax is token 0.
    let request = ReplyRequest::new(&[token], &[token]).unwrap();
    let embeddings = [(embedding, path)];
    (registry, request, embeddings)
}

#[test]
fn indexed_session_requires_pinned_norms_and_the_same_claims_on_both_passes() {
    // All-zero public activations. Either of the two high cuts below
    // decodes to exactly the same outputs on every registered tile.
    let (registry, request, embeddings) = zero_reply_fixture(5);
    let limits = WireLimits::default();
    let planes: usize = registry
        .projections
        .iter()
        .flatten()
        .map(|t| t.weight_grid.len())
        .sum();
    assert_eq!(planes, 336 * 5);
    let mut catalog = b"OBNX\x01\0\0\0".to_vec();
    catalog.extend(((64 + 9 * planes) as u64).to_le_bytes());
    catalog.extend(registry.digest());
    catalog.resize(16 + 64 + 9 * planes, 0);
    let pin = sha512(&catalog);

    struct ZeroClaims<'a> {
        registry: &'a ModelRegistry,
        mask: u16,
    }
    impl SingletonReceipts for ZeroClaims<'_> {
        fn next_tile(&mut self, _: u32, _: u32) -> Result<Vec<u8>, OboroError> {
            panic!("expected a bounded read")
        }
        fn next_bounded_tile(
            &mut self,
            slot: u32,
            offset: u32,
            bound: usize,
        ) -> Result<Vec<u8>, OboroError> {
            assert_eq!(
                slot, 0,
                "consumed later projections before checking the first opening"
            );
            let tiles = self.registry.tiles(projection_role(slot as usize)?)?;
            let mut first = 0;
            for tile in tiles {
                if offset as usize == first {
                    assert_eq!(bound, 16 + 82 * tile.rows);
                    let blocks = tile.rows.div_ceil(256);
                    let mut frame = b"OBIC\x01\0\0\0".to_vec();
                    frame.extend(((2 * blocks + 2) as u64).to_le_bytes());
                    frame.resize(16 + blocks, 0);
                    frame.extend(self.mask.to_le_bytes());
                    frame.resize(frame.len() + blocks, 0);
                    return Ok(frame);
                }
                first += tile.rows;
            }
            Err(invalid("wrong indexed test offset"))
        }
        fn finish(&mut self) -> Result<(), OboroError> {
            Ok(())
        }
    }
    // Give the worker an opening. A missing file would exercise the
    // reader's separate failure path before any worker runs.
    struct StubOpenings(usize);
    impl SingletonReceipts for StubOpenings {
        fn next_tile(&mut self, _: u32, _: u32) -> Result<Vec<u8>, OboroError> {
            self.0 += 1;
            Ok(vec![0; 16])
        }
        fn finish(&mut self) -> Result<(), OboroError> {
            panic!("bad claims reached publication")
        }
    }
    let tight = WireLimits {
        max_sumcheck_rounds: 11,
        ..limits
    };
    let mut openings = StubOpenings(0);
    assert!(registry
        .verify_indexed_session::<MissingTile>(
            &[(&request, &embeddings)],
            &pin,
            &catalog,
            |_, _| panic!("over-budget tile reached pass one"),
            &mut openings,
            &tight
        )
        .is_err());
    assert_eq!(openings.0, 0);
    let check = |catalog: &[u8], masks: [u16; 2]| {
        let mut passes = 0;
        let mut openings = StubOpenings(0);
        let err = registry
            .verify_indexed_session(
                &[(&request, &embeddings)],
                &pin,
                catalog,
                |b, g| {
                    assert_eq!((b, g), (0, 0));
                    let mask = masks[passes];
                    passes += 1;
                    Ok(ZeroClaims {
                        registry: &registry,
                        mask,
                    })
                },
                &mut openings,
                &limits,
            )
            .err()
            .unwrap();
        (passes, openings.0, err)
    };
    // A bad opening and an equal-output substitution both fail at the entry projection.
    let (passes, openings, _) = check(&catalog, [16, 16]);
    assert_eq!((passes, openings), (2, 1));
    let (passes, openings, err) = check(&catalog, [16, 8]);
    assert_eq!(passes, 2);
    assert!(openings >= 1);
    assert!(matches!(
        err,
        OboroError::Verify(VerifyError::InvalidPolicy {
            reason: "claims frame changed between replay and opening"
        })
    ));
    *catalog.last_mut().unwrap() ^= 1;
    let (passes, openings, err) = check(&catalog, [16, 16]);
    assert_eq!((passes, openings), (0, 0));
    assert!(matches!(
        err,
        OboroError::Verify(VerifyError::MalformedPayload {
            reason: "wrong registry or independent norm pin"
        })
    ));
}

#[test]
fn served_replies_reject_bad_feedback_before_openings() {
    struct Served<'a> {
        registry: &'a ModelRegistry,
        positions: usize,
        finished: std::rc::Rc<std::cell::Cell<usize>>,
    }
    impl SingletonReceipts for Served<'_> {
        fn next_tile(&mut self, slot: u32, offset: u32) -> Result<Vec<u8>, OboroError> {
            let mut first = 0;
            for tile in self.registry.tiles(projection_role(slot as usize)?)? {
                if first == offset as usize {
                    return crate::public_bf16_projection::obry_packed::encode_obry_v2(
                        &vec![vec![0; tile.rows]; self.positions],
                        tile.rows,
                        32 << 20,
                    );
                }
                first += tile.rows;
            }
            Err(invalid("unexpected OBRY test offset"))
        }
        fn finish(&mut self) -> Result<(), OboroError> {
            self.finished.set(self.finished.get() + 1);
            Ok(())
        }
    }

    let (registry, request, embeddings) = zero_reply_fixture(1);
    // Only the second reply has a second group. Its last prediction is
    // checked at absolute position 32, after the shorter history has ended.
    let long = vec![embeddings[0].clone(); REPLY_GROUP_POSITIONS + 1];
    let groups = [(0, 0), (1, 0), (1, 1)];
    for last in [1, 0] {
        let second = ReplyRequest::new(&[0; REPLY_GROUP_POSITIONS], &[0, last]).unwrap();
        let mut opened = Vec::new();
        let finished = std::rc::Rc::new(std::cell::Cell::new(0));
        let mut openings = MissingTile(0);
        let result = registry.verify_windowed_session(
            &[(&request, &embeddings), (&second, &long)],
            |b, g| {
                opened.push((b, g));
                Ok(Served {
                    registry: &registry,
                    positions: if (b, g) == (1, 0) {
                        REPLY_GROUP_POSITIONS
                    } else {
                        1
                    },
                    finished: finished.clone(),
                })
            },
            &mut openings,
            &WireLimits::default(),
        );
        assert_eq!(finished.get(), groups.len());
        let Err(OboroError::Verify(VerifyError::InvalidPolicy { reason })) = result else {
            panic!("expected feedback failure or first missing opening");
        };
        if last == 1 {
            assert_eq!(reason, "greedy token differs from the next reply word");
            assert_eq!(opened, groups);
            assert_eq!(openings.0, 0);
        } else {
            assert_eq!(reason, "missing test projection receipt");
            assert_eq!(opened, [groups, groups].concat());
            assert_eq!(openings.0, 1);
        }
    }
}

#[test]
fn verify_session_rejects_claims_frame_swapped_between_replay_and_opening() {
    let (registry, request, embeddings) = zero_reply_fixture(1);
    let limits = WireLimits::default();

    #[derive(Clone, Copy)]
    enum Pass2Mode {
        Identical,
        IdenticalV1,
        LegacyV2,
        SwappedDiagonal,
        SwappedEncodingV1,
    }

    struct DualPassSource<'a> {
        registry: &'a ModelRegistry,
        pass: usize,
        mode: Pass2Mode,
    }

    impl SingletonReceipts for DualPassSource<'_> {
        fn next_tile(&mut self, slot: u32, offset: u32) -> Result<Vec<u8>, OboroError> {
            let tiles = self.registry.tiles(projection_role(slot as usize)?)?;
            let mut start = 0usize;
            let rows = tiles
                .iter()
                .find_map(|tile| {
                    let here = start;
                    start += tile.rows;
                    (here == offset as usize).then_some(tile.rows)
                })
                .ok_or_else(|| invalid("missing test tile"))?;
            let blocks = rows.div_ceil(256);
            if matches!(self.mode, Pass2Mode::LegacyV2) {
                let v2_blocks = rows.div_ceil(128);
                let mut frame = b"OBPC\x02\0\0\0".to_vec();
                frame.extend((v2_blocks as u64).to_le_bytes());
                frame.resize(16 + v2_blocks, 0);
                return Ok(frame);
            }
            if matches!(self.mode, Pass2Mode::IdenticalV1) {
                let payload_len = rows * 4;
                let mut frame = b"OBPC\x01\0\0\0".to_vec();
                frame.extend((payload_len as u64).to_le_bytes());
                frame.resize(16 + payload_len, 0);
                return Ok(frame);
            }
            if self.pass == 2 && slot == 0 && offset == 0 {
                match self.mode {
                    Pass2Mode::Identical | Pass2Mode::IdenticalV1 | Pass2Mode::LegacyV2 => {}
                    Pass2Mode::SwappedDiagonal => {
                        // Valid canonical OBPC v3 frame with row 0 diagonal changed from 0 to -1
                        // (zigzag 1 -> PFOR-Index: tag=33 (low=0), exc_count=1, high_bits=0, idx=0).
                        let mut payload = Vec::with_capacity(4 + (blocks - 1));
                        payload.extend_from_slice(&[33, 1, 0, 0]);
                        payload.resize(4 + (blocks - 1), 0);
                        let mut frame = b"OBPC\x03\0\0\0".to_vec();
                        frame.extend((payload.len() as u64).to_le_bytes());
                        frame.extend(payload);
                        return Ok(frame);
                    }
                    Pass2Mode::SwappedEncodingV1 => {
                        // Same logical zeros but encoded as raw OBPC v1 instead of v3.
                        let payload_len = rows * 4;
                        let mut frame = b"OBPC\x01\0\0\0".to_vec();
                        frame.extend((payload_len as u64).to_le_bytes());
                        frame.resize(16 + payload_len, 0);
                        return Ok(frame);
                    }
                }
            }
            // Canonical all-zero OBPC v3 frame: one zero tag byte per 256-row block.
            let mut frame = b"OBPC\x03\0\0\0".to_vec();
            frame.extend((blocks as u64).to_le_bytes());
            frame.resize(16 + blocks, 0);
            Ok(frame)
        }

        fn finish(&mut self) -> Result<(), OboroError> {
            Ok(())
        }
    }

    for mode in [
        Pass2Mode::Identical,
        Pass2Mode::IdenticalV1,
        Pass2Mode::LegacyV2,
        Pass2Mode::SwappedDiagonal,
        Pass2Mode::SwappedEncodingV1,
    ] {
        let mut opens = 0usize;
        let mut openings = MissingTile(0);
        let result = registry.verify_session(
            &[(&request, &embeddings[..])],
            |_, _| {
                opens += 1;
                Ok(DualPassSource {
                    registry: &registry,
                    pass: opens,
                    mode,
                })
            },
            &mut openings,
            &limits,
        );
        match mode {
            Pass2Mode::Identical | Pass2Mode::IdenticalV1 => {
                assert_eq!(opens, 2);
                assert!(matches!(
                    result.err(),
                    Some(OboroError::Verify(VerifyError::InvalidPolicy {
                        reason: "missing test projection receipt"
                    }))
                ));
                assert_eq!(openings.0, 1);
            }
            Pass2Mode::LegacyV2 => {
                assert_eq!(opens, 1);
                assert!(matches!(
                    result.err(),
                    Some(OboroError::Wire(
                        oboro_core::WireError::UnsupportedVersion { version: 2 }
                    ))
                ));
                assert_eq!(openings.0, 0);
            }
            Pass2Mode::SwappedDiagonal | Pass2Mode::SwappedEncodingV1 => {
                assert_eq!(opens, 2);
                assert!(matches!(
                    result.err(),
                    Some(OboroError::Verify(VerifyError::InvalidPolicy {
                        reason: "claims frame changed between replay and opening"
                    }))
                ));
                assert_eq!(openings.0, 0);
            }
        }
    }
}
