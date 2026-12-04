use super::*;
use crate::public_bf16_maverick::{
    norm_name,
    FfnMatrix::{Down, Gate, Up},
};
use oboro_core::sha512;
use oboro_ir::native_fp::Bf16DigitGrid;
use std::collections::{BTreeMap, BTreeSet};

fn fixture() -> (MaverickActiveRegistry, [u8; 64]) {
    let route = std::array::from_fn(|i| (3 * i + 7) as u8);
    let embedding = [12; 64];
    let mut ord = BTreeMap::new();
    ord.insert(
        "language_model.model.embed_tokens.weight".to_string(),
        embedding,
    );
    let norms: Vec<Vec<u16>> = (0..NORM_COUNT)
        .map(|i| {
            let row = vec![0x3f00 + i as u16; 5120];
            let raw: Vec<_> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
            ord.insert(norm_name(norm_role(i).unwrap()), sha512(&raw));
            row
        })
        .collect();
    let bank = |layer: usize, id: u8, down: bool| sha512(&[layer as u8, id, u8::from(down)]);
    let grid = Bf16DigitGrid::from_descriptor(-133, 38).unwrap();
    let projections = (0..PROJECTION_COUNT)
        .map(|slot| {
            let role = projection_role(slot, &route).unwrap();
            assert_eq!(projection_slot(role).unwrap(), slot);
            let logical = sha512(&(slot as u32).to_le_bytes());
            let physical_sha512 = match role {
                ProjectionRole::Routed(l, e, m) => bank(l, e, m == Down),
                _ => {
                    ord.insert(role.tensor_name().unwrap(), logical);
                    logical
                }
            };
            let mut tiles = tile_templates(role, grid, logical).unwrap();
            for t in &mut tiles {
                t.root = sha512(&t.source_ids[0].to_le_bytes());
            }
            RegisteredProjection {
                physical_sha512,
                tiles,
            }
        })
        .collect();
    let mut inventory = b"OBMI\x01\0\0\0".to_vec();
    for digest in ord.into_values() {
        inventory.extend(digest);
    }
    for layer in (1..48).step_by(2) {
        for down in [false, true] {
            for e in 0..128 {
                inventory.extend(bank(layer, e, down));
            }
        }
    }
    assert_eq!(inventory.len(), 422600);
    let pin = sha512(&inventory);
    (
        MaverickActiveRegistry::seal(
            &inventory,
            pin,
            route,
            embedding,
            [6; 64],
            norms,
            projections,
        )
        .unwrap(),
        pin,
    )
}

#[test]
fn admits_exact_graph_slots_and_disjoint_roots_at_maximum_grids() {
    use ProjectionRole::*;
    let (registry, _) = fixture();
    let ids = registry.route();
    for (slot, role) in [
        (0, Query(0)),
        (6, Dense(0, Down)),
        (7, Query(1)),
        (11, Router(1)),
        (12, Routed(1, 7, Gate)),
        (13, Routed(1, 7, Up)),
        (14, Routed(1, 7, Down)),
        (15, Shared(1, Gate)),
        (17, Shared(1, Down)),
        (18, Query(2)),
        (431, Shared(47, Down)),
        (432, Head),
    ] {
        assert_eq!(projection_role(slot, ids).unwrap(), role);
    }
    let mut used = BTreeSet::from([EMBEDDING_SOURCE_ID]);
    let mut tile_count = 0;
    for slot in 0..PROJECTION_COUNT {
        let role = projection_role(slot, ids).unwrap();
        let tiles = registry.tiles(role).unwrap();
        assert_eq!(
            tiles.iter().map(|t| t.rows).sum::<usize>(),
            projection_shape(role).unwrap().0
        );
        for tile in tiles {
            tile_count += 1;
            assert!(tile.levels[0].log_cols + tile.levels[0].log_rows <= 28);
            for &id in &tile.source_ids {
                assert!(used.insert(id));
            }
        }
    }
    assert_eq!(tile_count, 5603);
    assert_eq!(registry.tiles(Head).unwrap().len(), 395);
    assert!((382.102..382.104).contains(&registry.interactive_bits()));
    let high = tile_templates(
        Routed(1, 127, Gate),
        Bf16DigitGrid::from_words(&[1]).unwrap(),
        [0; 64],
    )
    .unwrap();
    assert!(high
        .iter()
        .all(|t| t.source_ids.iter().all(|i| !used.contains(i))));
    assert!(projection_slot(Router(2)).is_err());
    assert!(projection_slot(Routed(1, 128, Up)).is_err());
    assert!(registry.tiles(Routed(1, 8, Gate)).is_err());
    assert_ne!(
        registry.physical_sha512(Routed(1, 7, Down)).unwrap(),
        registry.physical_sha512(Routed(1, 7, Gate)).unwrap()
    );
    assert_eq!(
        registry.physical_sha512(Routed(1, 7, Gate)).unwrap(),
        registry.physical_sha512(Routed(1, 7, Up)).unwrap()
    );
}

#[test]
fn rejects_inactive_bank_changes_route_substitution_and_incomplete_head() {
    let (registry, pin) = fixture();
    let bytes = registry.encode().unwrap();
    let digest = registry.digest();
    let decoded = MaverickActiveRegistry::decode(&bytes, digest, pin).unwrap();
    assert_eq!(decoded.encode().unwrap(), bytes);
    // Deliberately change an inactive last-layer expert's physical SHA-512.
    // Even when a new outer hash is supplied the independent inventory pin must hold.
    let mut inactive = bytes.clone();
    inactive[16 + INVENTORY_BYTES - 1] ^= 1;
    assert!(MaverickActiveRegistry::decode(&inactive, sha512(&inactive), pin).is_err());
    let mut route = bytes.clone();
    route[16 + INVENTORY_BYTES] ^= 1;
    assert!(MaverickActiveRegistry::decode(&route, sha512(&route), pin).is_err());
    let mut gamma = bytes.clone();
    gamma[16 + INVENTORY_BYTES + 24 + 128] ^= 1;
    assert!(MaverickActiveRegistry::decode(&gamma, sha512(&gamma), pin).is_err());
    let mut private = bytes.clone();
    private[5] = oboro_core::wire::MoeSubMode::MoePrivateZk as u8;
    assert!(MaverickActiveRegistry::decode(&private, sha512(&private), pin).is_err());
    let mut cropped = bytes[..bytes.len() - 64].to_vec();
    let size = (cropped.len() - 16) as u64;
    cropped[8..16].copy_from_slice(&size.to_le_bytes());
    assert!(MaverickActiveRegistry::decode(&cropped, sha512(&cropped), pin).is_err());
    let mut different_root = bytes.clone();
    *different_root.last_mut().unwrap() ^= 1;
    assert!(MaverickActiveRegistry::decode(&different_root, digest, pin).is_err());
    let first = 16 + INVENTORY_BYTES + 24 + 128 + 97 * 5120 * 2;
    let mut raw = bytes.clone();
    raw[first + 64] ^= 1;
    assert!(MaverickActiveRegistry::decode(&raw, sha512(&raw), pin).is_err());
}

struct Unread;
impl SingletonReceipts for Unread {
    fn next_tile(&mut self, _: u32, _: u32) -> Result<Vec<u8>, OboroError> {
        panic!("read a receipt for the wrong route or row")
    }
    fn finish(&mut self) -> Result<(), OboroError> {
        panic!("accepted an incomplete graph")
    }
}

#[test]
fn verifier_admits_only_request_row_and_graph_recomputed_expert() {
    let (registry, _) = fixture();
    let path = MerkleAuthPath512 {
        leaf_index: 1,
        salt: [7; 64],
        siblings: vec![[8; 64]; 18],
    };
    let x = vec![0x3f80; 5120];
    let limits = WireLimits::default();
    assert!(registry
        .verify(0, 0, &x, &path, &mut Unread, &limits)
        .is_err());
    assert!(registry
        .verify(1, 0, &x, &path, &mut Unread, &limits)
        .is_err());
    let mut r = Replay {
        registry: &registry,
        input_token: 1,
        embedding: &x,
        next_slot: 12,
        receipts: &mut Unread,
        limits: &limits,
    };
    // Routing from actual authenticated router logits controls the ID passed
    // to project; the same-shaped bank of another valid expert is rejected.
    assert!(r
        .project(ProjectionRole::Routed(1, 9, Gate), &x, 8192)
        .is_err());
    assert!(r
        .project(ProjectionRole::Shared(1, Gate), &x, 8192)
        .is_err());
    assert_ne!(registry.context(1, 12, 0), registry.context(2, 12, 0));
    assert_ne!(registry.context(1, 12, 0), registry.context(1, 13, 0));
    assert_ne!(registry.context(1, 12, 0), registry.context(1, 12, 512));
}
