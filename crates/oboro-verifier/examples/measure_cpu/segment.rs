use super::{hex, SAMPLES};
use oboro_core::{sha512, WireCursor, WireError, WireLimits, M31};
use oboro_pcs::merkle_q44::{Q44VerificationPlan, Q44VerificationScratch};
use oboro_pcs::{Q44OpeningBundle, Q44SegmentGeometry};
use oboro_verifier::VerifyError;
use std::collections::BTreeSet;
use std::time::Instant;

// Independently calculated with Python hashlib, recursively expanding only the
// queried ranges. Opaque sibling digests stand for unopened subtrees.
pub(super) const NARROW_ROOT: &str = "335911bc6b5e9d016cb49cf3a731b0b1b50d9a258704db791427c9effce29f72a9b89d04a0d09e5ad8b7cce6b8464ca37319571174833c1eaa1c5b29f1128cf6";
pub(super) const WIDE_ROOT: &str = "352f0817b149c05c760cecc2ceb9ed684f87dd67c542d3166cbd10948c3fdc36b33ebb7ccc9288dda15ace5c20800afc2fa0f744f9c8e4e01b18c943872fdfb3";

fn marker(tag: u8, height: u8, index: usize) -> [u8; 64] {
    let mut bytes = [0; 10];
    bytes[0] = tag;
    bytes[1] = height;
    bytes[2..].copy_from_slice(&(index as u64).to_le_bytes());
    sha512(&bytes)
}

fn queries(depth: u8, count: usize) -> Vec<usize> {
    let mut indices = BTreeSet::new();
    for counter in 0u64.. {
        let mut v = counter.wrapping_add(0x9e37_79b9_7f4a_7c15);
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        indices.insert(((v ^ (v >> 31)) as usize) & ((1 << depth) - 1));
        if indices.len() == count {
            break;
        }
    }
    indices.into_iter().collect()
}

fn materialize(g: Q44SegmentGeometry, indices: &[usize]) -> Q44OpeningBundle {
    let mut nodes: BTreeSet<_> = indices.iter().copied().collect();
    let mut siblings = Vec::new();
    for height in 0..g.tree_depth {
        for &idx in &nodes {
            if !nodes.contains(&(idx ^ 1)) {
                siblings.push(marker(b'M', height, idx ^ 1));
            }
        }
        nodes = nodes.iter().map(|idx| idx / 2).collect();
    }
    let mut bitmap = vec![0u8; (1usize << (g.tree_depth - g.cap_depth)).div_ceil(8)];
    for idx in indices {
        let bit = idx >> g.cap_depth;
        bitmap[bit / 8] |= 1 << (bit % 8);
    }
    let frontier_root_count = bitmap.iter().map(|b| u64::from(b.count_ones())).sum();
    let opened_columns = indices
        .iter()
        .map(|&idx| {
            let start = (idx as u32).wrapping_mul(65_537);
            (0..g.active_rows)
                .map(|r| M31::new(start.wrapping_add(r.wrapping_mul(0x9e37_79b9))))
                .collect()
        })
        .collect();
    Q44OpeningBundle {
        source_id: g.source_id,
        active_rows: g.active_rows,
        tree_depth: g.tree_depth,
        cap_depth: g.cap_depth,
        frontier_bitmap: bitmap,
        frontier_root_count,
        dedup_siblings: siblings,
        leaf_salts: indices.iter().map(|&i| marker(b'S', 0, i)).collect(),
        opened_columns,
    }
}

pub(super) fn run(name: &str, depth: u8, count: usize, rows: u32, root_hex: &str) {
    let g = Q44SegmentGeometry {
        source_id: 7,
        active_rows: rows,
        tree_depth: depth,
        cap_depth: 11,
    };
    let query = queries(depth, count);
    let root =
        std::array::from_fn(|i| u8::from_str_radix(&root_hex[2 * i..2 * i + 2], 16).unwrap());
    let bundle = materialize(g, &query);
    let siblings = bundle.dedup_siblings.len();
    let default = WireLimits::default();
    let wire_len =
        26 + bundle.frontier_bitmap.len() + siblings * 64 + count * (64 + rows as usize * 4);
    let exceeds_default = wire_len > default.max_obp_bytes;
    assert_eq!(exceeds_default, name == "wide");
    if exceeds_default {
        assert!(matches!(
            bundle.encode_segment(g, &query, &default),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize { .. }))
        ));
    }
    // Only the standalone wide microbenchmark receives a larger cap. The
    // verification of the complete public proof always uses the normal policy.
    let limits = WireLimits {
        max_obp_bytes: default.max_obp_bytes.max(wire_len),
        ..default
    };
    let wire = bundle.encode_segment(g, &query, &limits).unwrap();
    assert_eq!(wire.len(), wire_len);
    let frontier = bundle.frontier_root_count;
    drop(bundle);
    let plan = Q44VerificationPlan::new(depth, g.cap_depth, &query).unwrap();
    let mut scratch = Q44VerificationScratch::default();
    println!(
        concat!(
            r#"{{"case":"{}","depth":{},"cap":{},"queries":{},"rows":{},"frontier_roots":{},"siblings":{},"#,
            r#""column_bytes":{},"encoded_bytes":{},"wire_limit_bytes":{},"root":"{}","segment_sha512":"{}"}}"#
        ),
        name,
        depth,
        g.cap_depth,
        count,
        rows,
        frontier,
        siblings,
        count * rows as usize * 4,
        wire_len,
        limits.max_obp_bytes,
        root_hex,
        hex(&sha512(&wire))
    );
    for iteration in 0..=SAMPLES {
        let start = Instant::now();
        let mut cur = WireCursor::new(&wire);
        let parsed = Q44OpeningBundle::decode_segment(&mut cur, g, &query, &limits).unwrap();
        cur.ensure_empty(Some(5)).unwrap();
        let decoded = Instant::now();
        parsed.verify_segment(g, &query, &root, &limits).unwrap();
        let done = Instant::now();
        plan.verify_segment(&parsed, g, &root, &limits, &mut scratch)
            .unwrap();
        let reused = Instant::now();
        if iteration > 0 {
            println!(
                concat!(
                    r#"{{"case":"{}","sample":{},"decode_ns":{},"verify_segment_ns":{},"#,
                    r#""decode_and_verify_ns":{},"prepared_verify_ns":{}}}"#
                ),
                name,
                iteration - 1,
                decoded.duration_since(start).as_nanos(),
                done.duration_since(decoded).as_nanos(),
                done.duration_since(start).as_nanos(),
                reused.duration_since(done).as_nanos()
            );
        }
    }
}
