#![no_main]

use libfuzzer_sys::fuzz_target;
use oboro_core::{WireCursor, WireLimits, M31};
use oboro_pcs::{Q44OpeningBundle, Q44SegmentGeometry};

// The standard depth-23, cap-11 frontier has a 512-byte bitmap and a u64 popcount.
const GEOMETRY: Q44SegmentGeometry = Q44SegmentGeometry {
    source_id: 0,
    active_rows: 1,
    tree_depth: 23,
    cap_depth: 11,
};
const QUERIES: [usize; 1] = [(1 << 23) - 1];
// The rightmost leaf has one cell (1), salt 0x44 × 64, and 23 left siblings (0x33 × 64).
const ROOT: [u8; 64] = [
    0x5b, 0xe6, 0x37, 0x83, 0x0a, 0x2d, 0x77, 0x06, 0x5e, 0x74, 0xfd, 0x8b, 0xbd, 0x7d, 0xed, 0xb3,
    0x59, 0x1e, 0x7a, 0x17, 0xd9, 0x35, 0x9c, 0x04, 0x69, 0xf7, 0xcf, 0x41, 0xa4, 0xc9, 0x17, 0x7c,
    0x24, 0x53, 0x21, 0x75, 0xc7, 0xda, 0xb1, 0xc6, 0x01, 0x04, 0x9c, 0xaf, 0x90, 0xc7, 0x4f, 0x45,
    0x72, 0x7e, 0xbf, 0x3d, 0xab, 0x6a, 0x9e, 0x46, 0x6a, 0x8d, 0xf3, 0x7d, 0xff, 0x20, 0x89, 0xec,
];

fuzz_target!(|bytes: &[u8]| {
    let limits = WireLimits::default();
    let mut cursor = WireCursor::new(bytes);
    if let Ok(opening) = Q44OpeningBundle::decode_segment(&mut cursor, GEOMETRY, &QUERIES, &limits)
    {
        if cursor.ensure_empty(Some(5)).is_ok() {
            assert!(opening.encode_segment(GEOMETRY, &QUERIES, &limits).unwrap() == bytes);
            if opening
                .verify_segment(GEOMETRY, &QUERIES, &ROOT, &limits)
                .is_ok()
            {
                assert_eq!(opening.opened_columns.len(), 1);
                assert_eq!(opening.opened_columns[0], [M31::ONE]);
            }
        }
    }
});
