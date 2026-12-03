//! Check the compact proof against independently authenticated single-leaf paths.
use oboro_core::M31;
use oboro_pcs::{Q44SubtreeCap, SaltedMerkleTree512, D_CAP_STAR, LEAF_SALT_BYTES};
use std::collections::{BTreeMap, BTreeSet};

fn compare_with_single_paths(tree: &SaltedMerkleTree512, columns: &[Vec<M31>], queries: &[usize]) {
    let depth = tree.depth();
    let cap = depth.min(D_CAP_STAR);
    let bundle = tree.open_q44(cap as u8, queries, columns).unwrap();
    let root = tree.root();
    SaltedMerkleTree512::verify_q44(
        &root,
        tree.source_id(),
        tree.active_rows(),
        depth as u8,
        queries,
        &bundle,
    )
    .unwrap();

    let indices: BTreeSet<_> = queries.iter().copied().collect();
    let mut occupied = BTreeSet::new();
    let mut path_siblings = BTreeMap::new();
    let mut bitmap = vec![0u8; (1usize << (depth - cap)).div_ceil(8)];
    assert_eq!(bundle.opened_columns.len(), indices.len());
    assert_eq!(bundle.leaf_salts.len(), indices.len());
    for (i, &index) in indices.iter().enumerate() {
        let path = tree.open(index).unwrap();
        SaltedMerkleTree512::verify_opening(
            &root,
            tree.source_id(),
            tree.active_rows(),
            depth,
            &columns[index],
            &path,
        )
        .unwrap();
        assert_eq!(bundle.leaf_salts[i], path.salt);
        assert_eq!(bundle.opened_columns[i], columns[index]);
        let subtree = index >> cap;
        bitmap[subtree / 8] |= 1 << (subtree % 8);

        for (height, digest) in path.siblings.into_iter().enumerate() {
            let node = index >> height;
            occupied.insert((height, node));
            path_siblings.insert((height, node ^ 1), digest);
        }
    }

    // The full paths contain hashes for both external siblings and nodes whose
    // hashes another opened path already provides. Keep only the external ones.
    // The ordered keys give bottom-up height and ascending node index.
    let siblings: Vec<_> = path_siblings
        .into_iter()
        .filter_map(|(node, digest)| (!occupied.contains(&node)).then_some(digest))
        .collect();
    assert_eq!(bundle.dedup_siblings, siblings);
    assert_eq!(bundle.frontier_bitmap, bitmap);
    assert_eq!(
        bundle.frontier_root_count,
        bitmap
            .iter()
            .map(|b| u64::from(b.count_ones()))
            .sum::<u64>()
    );
    let stats = Q44SubtreeCap::analyze_queries(depth, cap, queries).unwrap();
    assert_eq!(stats.dedup_siblings, siblings.len());
    assert_eq!(stats.wire_header_bytes, bitmap.len() + 8);
}

#[test]
fn q44_openings_match_single_leaf_paths() {
    // Miri runs the same cases on the 16-leaf tree. Regular debug and release
    // tests also hash all depths through 16 (131,056 leaves across the sweep).
    let max_depth = if cfg!(miri) { 4 } else { 16 };
    for depth in 4..=max_depth {
        let n = 1usize << depth;
        let columns: Vec<_> = (0..n).map(|i| vec![M31::new(i as u32 + 1)]).collect();
        let salts = (0..n)
            .map(|i| {
                let mut salt = [0xA5; LEAF_SALT_BYTES];
                salt[..8].copy_from_slice(&(i as u64).to_le_bytes());
                salt
            })
            .collect();
        let tree = SaltedMerkleTree512::build(41, &columns, salts).unwrap();
        let mut state = 0x78ed_34ab_u64;
        let random: Vec<_> = (0..12)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 32) as usize % n
            })
            .collect();
        for queries in [random, vec![7, 7, 7], vec![3, 0, 1, 2], vec![n - 1, 0]] {
            compare_with_single_paths(&tree, &columns, &queries);
        }
    }
}

#[test]
fn worst_case_depth_23_sibling_count_and_header() {
    const DEPTH: u32 = 23;
    const QUERIES: usize = 1_369;
    // At depth l, at most min(2^l, q) nodes can be occupied. Bit reversal
    // attains that bound at every level. With n_l occupied nodes, the
    // external siblings at the next level number 2*n_l - n_(l+1).
    let queries: Vec<_> = (0..QUERIES)
        .map(|i| i.reverse_bits() >> (usize::BITS - DEPTH))
        .collect();
    let occupied = |level: u32| (1usize << level).min(QUERIES);
    let maximum = (0..DEPTH)
        .map(|l| 2 * occupied(l) - occupied(l + 1))
        .sum::<usize>();
    let stats = Q44SubtreeCap::analyze_queries(DEPTH, D_CAP_STAR, &queries).unwrap();
    assert_eq!(stats.naive_siblings, 31_487);
    assert_eq!(maximum, 17_107);
    assert_eq!(stats.dedup_siblings, maximum);
    assert!(stats.dedup_siblings <= 18_476); // RFC-0003 §4.2 bound
    assert_eq!(stats.frontier_bitmap_bytes, 512);
    assert_eq!(stats.wire_header_bytes, 520);
}
