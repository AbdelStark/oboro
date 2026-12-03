//! The structural Section 5 parser can run before Fiat-Shamir replay. Authentication
//! requires the expected public geometry, query indices, and commitment root.
use oboro_core::{WireCursor, WireError, WireLimits, M31, M31_PRIME};
use oboro_pcs::{
    wire::{openings::Q44DeduplicatedProof, VerifyError},
    Q44SegmentGeometry, SaltedMerkleTree512,
};

fn fixture() -> (Vec<Vec<M31>>, SaltedMerkleTree512) {
    let columns: Vec<_> = (0..8)
        .map(|i| vec![M31::new(i), M31::new(i + 19)])
        .collect();
    let tree =
        SaltedMerkleTree512::build(42, &columns, (0..8u8).map(|i| [i; 64]).collect()).unwrap();
    (columns, tree)
}

#[test]
fn structural_and_query_aware_codecs_agree_on_every_subset_of_eight_leaves() {
    let (columns, tree) = fixture();
    let limits = WireLimits::default();
    for mask in 1..256 {
        let queries: Vec<_> = (0..8).filter(|i| mask & (1 << i) != 0).collect();
        for cap in 0..=3 {
            let segment = tree.open_q44(cap, &queries, &columns).unwrap();
            let geometry = Q44SegmentGeometry {
                source_id: 42,
                active_rows: 2,
                tree_depth: 3,
                cap_depth: cap,
            };
            let segment_bytes = segment.encode_segment(geometry, &queries, &limits).unwrap();
            let proof = Q44DeduplicatedProof {
                segments: vec![segment],
            };
            let body = proof.encode_section_body(&limits).unwrap();
            assert_eq!(&body[..4], &1u32.to_le_bytes());
            assert_eq!(&body[4..], segment_bytes);
            let decoded =
                Q44DeduplicatedProof::decode_section_body(WireCursor::new(&body), &limits).unwrap();
            assert_eq!(decoded, proof);
            assert_eq!(decoded.encode_section_body(&limits).unwrap(), body);
            decoded.segments[0]
                .verify_segment(geometry, &queries, &tree.root(), &limits)
                .unwrap();
        }
    }
}

#[test]
fn structural_section_consumes_exactly_its_declared_segments_and_authenticates_separately() {
    let (columns, tree) = fixture();
    let limits = WireLimits::default();
    let queries = [0, 1, 1];
    let geometry = Q44SegmentGeometry {
        source_id: 42,
        active_rows: 2,
        tree_depth: 3,
        cap_depth: 2,
    };
    let first = tree.open_q44(2, &queries, &columns).unwrap();
    let second = tree.open_q44(1, &[3, 7], &columns).unwrap();
    let proof = Q44DeduplicatedProof {
        segments: vec![first, second],
    };
    let body = proof.encode_section_body(&limits).unwrap();
    let decode = |b: &[u8]| Q44DeduplicatedProof::decode_section_body(WireCursor::new(b), &limits);
    assert_eq!(decode(&body).unwrap(), proof);
    assert!(matches!(
        decode(&[body.as_slice(), &[0]].concat()),
        Err(VerifyError::Wire(WireError::TrailingSectionBytes {
            section_id: 5,
            remaining: 1
        }))
    ));
    assert!(decode(&body[..body.len() - 1]).is_err());
    assert!(decode(&u32::MAX.to_le_bytes()).is_err());
    let too_small = WireLimits {
        max_obp_bytes: body.len() - 1,
        ..limits
    };
    assert!(proof.encode_section_body(&too_small).is_err());
    assert!(Q44DeduplicatedProof::decode_section_body(WireCursor::new(&body), &too_small).is_err());

    let mut invalid = body.clone();
    invalid[14] |= 0x80; // The geometry supplies only two usable frontier bits.
    assert!(decode(&invalid).is_err());
    invalid = body.clone();
    invalid[15..23].copy_from_slice(&0u64.to_le_bytes());
    assert!(decode(&invalid).is_err());
    // The salt count follows the counted sibling digests. Both limits must be
    // enforced before the first digest or salt of the declared vector is read.
    let sibling_count_offset = 23;
    let salt_count_offset = sibling_count_offset + 4 + 64 * proof.segments[0].dedup_siblings.len();
    for (offset, max_allowed) in [
        (sibling_count_offset, limits.max_q44_siblings),
        (salt_count_offset, limits.max_q44_unique_leaves),
    ] {
        invalid = body.clone();
        invalid[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode(&invalid),
            Err(VerifyError::Wire(WireError::VectorLengthExceeded {
                declared: u32::MAX as usize,
                max_allowed,
            }))
        );
    }
    invalid = body.clone();
    invalid[body.len() - 4..].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert!(matches!(
        decode(&invalid),
        Err(VerifyError::Wire(WireError::NonCanonicalM31 { .. }))
    ));

    // A changed salt has valid wire structure, but it does not authenticate.
    let mut altered = proof;
    altered.segments[0].leaf_salts[0][0] ^= 1;
    let parsed = decode(&altered.encode_section_body(&limits).unwrap()).unwrap();
    assert!(parsed.segments[0]
        .verify_segment(geometry, &queries, &tree.root(), &limits)
        .is_err());
    let wrong_cap = Q44SegmentGeometry {
        cap_depth: 1,
        ..geometry
    };
    assert!(parsed.segments[1]
        .verify_segment(wrong_cap, &[2, 6], &tree.root(), &limits)
        .is_err());
    assert!(parsed.segments[1]
        .verify_segment(geometry, &[3, 7], &tree.root(), &limits)
        .is_err());
}

#[test]
fn impossible_shape_rejected_without_query_indices() {
    let (columns, tree) = fixture();
    // At cap zero every queried leaf is in the bitmap, fixing the sibling count.
    let mut segment = tree.open_q44(0, &[0, 4], &columns).unwrap();
    segment.dedup_siblings.pop();
    let limits = WireLimits::default();
    assert!(Q44DeduplicatedProof {
        segments: vec![segment]
    }
    .encode_section_body(&limits)
    .is_err());
    let empty = Q44DeduplicatedProof { segments: vec![] };
    assert_eq!(
        empty.encode_section_body(&limits).unwrap(),
        0u32.to_le_bytes()
    );
    assert_eq!(
        Q44DeduplicatedProof::decode_section_body(WireCursor::new(&[0; 4]), &limits).unwrap(),
        empty
    );
}
