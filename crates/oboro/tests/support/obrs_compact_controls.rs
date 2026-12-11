//! Constructive negative controls for canonical lossless `OBRS` compaction primitives
//! (`crates/oboro/src/public_bf16_projection/obrs_packed.rs`).

use oboro::core::{Ext16M31 as F, WireCursor, M31, M31_PRIME};
use oboro::ir::native_fp::carry_collapse::{FractionLayerProof, FractionPair, RangeLookupGkrProof};
use oboro::pcs::udr::{PcsSoundnessRegime, RecursivePcsSchedule};
use oboro::public_bf16_projection::obrs_packed::{
    decode_mu_sparse_compact, encode_mu_sparse_compact, optimal_witness_pcs_schedule,
    read_ext16_packed31, write_ext16_packed31, CompactCubicRound, CompactQuadRound,
    CompactRangeLookupGkrProof, EXT16_PACKED_BYTES, MAX_MU_COUNT,
};

const CAP: usize = 8 << 20;
const MAX_TOT: u64 = 1u64 << 27;

#[test]
fn nc_obrs_packed_mu_canonicality_bounds_varint_and_padding_rejected() {
    // 1. Invalid table_len / max_total_count / unsorted / out-of-range / zero-count inputs rejected.
    assert!(encode_mu_sparse_compact(&[], 0, MAX_TOT, CAP).is_err());
    assert!(encode_mu_sparse_compact(&[], 65_537, MAX_TOT, CAP).is_err());
    assert!(encode_mu_sparse_compact(&[], 256, u64::from(M31_PRIME), CAP).is_err());
    assert!(encode_mu_sparse_compact(&[(256, 1)], 256, MAX_TOT, CAP).is_err());
    assert!(encode_mu_sparse_compact(&[(5, 1), (5, 2)], 256, MAX_TOT, CAP).is_err());
    assert!(encode_mu_sparse_compact(&[(6, 1), (5, 2)], 256, MAX_TOT, CAP).is_err());
    assert!(encode_mu_sparse_compact(&[(5, 0)], 256, MAX_TOT, CAP).is_err());
    assert!(
        encode_mu_sparse_compact(&[(5, MAX_MU_COUNT + 1)], 256, u64::from(M31_PRIME - 1), CAP)
            .is_err()
    );
    assert!(encode_mu_sparse_compact(&[(0, 10), (1, 10)], 256, 19, CAP).is_err());
    assert!(encode_mu_sparse_compact(&[(0, 10), (1, 10)], 256, 20, CAP).is_ok());

    // 2. Anti-decompression-bomb cap check.
    let big: Vec<(u16, u32)> = (0..256u16).map(|i| (i, 1)).collect();
    assert!(encode_mu_sparse_compact(&big, 256, MAX_TOT, 100).is_err());

    // 3. Reserved global mode tags 3..=255 rejected.
    for mode in 3..=255u8 {
        assert!(
            decode_mu_sparse_compact(&[mode, 0, 0, 0], 256, MAX_TOT, CAP).is_err(),
            "reserved mu global mode {mode} accepted"
        );
    }

    // 4. SparseVarint forgery guards:
    //    4a) len == 0 rejected (must use mode 0 AllZero).
    assert!(decode_mu_sparse_compact(&[1, 0, 0, 0, 0], 256, MAX_TOT, CAP).is_err());
    //    4b) len > table_len rejected.
    assert!(decode_mu_sparse_compact(
        &[1, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        8,
        MAX_TOT,
        CAP
    )
    .is_err());
    //    4c) Overlong ULEB128 in gap ([0x80, 0x00] for gap=0) and cnt-1 ([0x80, 0x00] for cnt=1).
    assert!(
        decode_mu_sparse_compact(&[1, 1, 0, 0, 0, 0x80, 0x00, 0x00], 256, MAX_TOT, CAP).is_err()
    );
    assert!(
        decode_mu_sparse_compact(&[1, 1, 0, 0, 0, 0x00, 0x80, 0x00], 256, MAX_TOT, CAP).is_err()
    );
    //    4d) ULEB128 u32 overflow on 5th byte (0x10 has bit 4 set).
    assert!(decode_mu_sparse_compact(
        &[1, 1, 0, 0, 0, 0x00, 0x80, 0x80, 0x80, 0x80, 0x10],
        256,
        MAX_TOT,
        CAP
    )
    .is_err());
    //    4e) Decoded val >= table_len rejected.
    assert!(decode_mu_sparse_compact(&[1, 1, 0, 0, 0, 8, 0], 8, MAX_TOT, CAP).is_err());
    //    4f) Decoded sum > max_total_count rejected.
    assert!(decode_mu_sparse_compact(&[1, 1, 0, 0, 0, 0, 20], 8, 20, CAP).is_err()); // cnt=21 > 20
                                                                                     //    4g) Noncanonical SparseVarint when Blocked256 is strictly shorter:
                                                                                     //        256 entries all count=1 -> Blocked256 = 1 + 1 + 32 = 34 B, SparseVarint = 5 + 512 = 517 B!
    let mut forged_sparse = vec![1u8];
    forged_sparse.extend_from_slice(&256u32.to_le_bytes());
    for _ in 0..256 {
        forged_sparse.push(0); // gap = 0
        forged_sparse.push(0); // cnt - 1 = 0
    }
    assert!(decode_mu_sparse_compact(&forged_sparse, 256, MAX_TOT, CAP).is_err());

    // 5. Blocked256 forgery guards:
    //    5a) Reserved block tags 30..=255 rejected.
    for btag in 30..=255u8 {
        assert!(
            decode_mu_sparse_compact(&[2, btag], 256, MAX_TOT, CAP).is_err(),
            "reserved mu block tag {btag} accepted"
        );
    }
    //    5b) Empty Blocked256 (all-zero block) rejected (must use global AllZero mode 0).
    assert!(decode_mu_sparse_compact(&[2, 0], 256, MAX_TOT, CAP).is_err());
    //    5c) DenseBitpack with non-minimal bit width (b=2 when max value is 1) rejected!
    let all_ones: Vec<(u16, u32)> = (0..256u16).map(|i| (i, 1)).collect();
    let canon_ones = encode_mu_sparse_compact(&all_ones, 256, MAX_TOT, CAP).unwrap();
    assert_eq!(canon_ones[0], 2);
    assert_eq!(canon_ones[1], 1); // DenseBitpack(1)
    let mut wide_dense = vec![2u8, 2u8]; // b=2, 64 bytes of 0b01_01_01_01 = 0x55
    wide_dense.extend_from_slice(&[0x55u8; 64]);
    assert!(decode_mu_sparse_compact(&wide_dense, 256, MAX_TOT, CAP).is_err());
    //    5d) DenseBitpack(1) on all-zero block rejected (must use btag=0 AllZero).
    let mut zero_as_dense = vec![2u8, 1u8];
    zero_as_dense.extend_from_slice(&[0u8; 32]);
    assert!(decode_mu_sparse_compact(&zero_as_dense, 256, MAX_TOT, CAP).is_err());
    //    5e) DenseBitpack nonzero trailing padding bit on ragged n=7 rejected!
    let ragged7: Vec<(u16, u32)> = (0..7u16).map(|i| (i, 1)).collect();
    let canon_r7 = encode_mu_sparse_compact(&ragged7, 7, MAX_TOT, CAP).unwrap();
    assert_eq!(canon_r7, [2, 1, 0x7f]); // Blocked256 (3 B) < SparseVarint (5 + 14 = 19 B)
    let mut bad_r7_pad = canon_r7.clone();
    bad_r7_pad[2] |= 0x80; // bit 7 is padding for n=7, bits=1!
    assert!(decode_mu_sparse_compact(&bad_r7_pad, 7, MAX_TOT, CAP).is_err());
    //    5f) SparseBlock guards: nz == n rejected, duplicate/unsorted off rejected, off >= n rejected,
    //        and non-shortening SparseBlock (when DenseBitpack <= SparseBlock) rejected!
    //        n=7: SparseBlock with nz=7 (nz-1 = 6 == n-1) rejected:
    let mut sb_full = vec![2u8, 29u8, 6u8];
    for i in 0..7u8 {
        sb_full.extend_from_slice(&[i, 0]);
    }
    assert!(decode_mu_sparse_compact(&sb_full, 7, MAX_TOT, CAP).is_err());
    //        Duplicate index [0, 0] in SparseBlock rejected:
    assert!(decode_mu_sparse_compact(&[2, 29, 1, 0, 5, 0, 5], 256, MAX_TOT, CAP).is_err());
    //        Unsorted index [5, 3] in SparseBlock rejected:
    assert!(decode_mu_sparse_compact(&[2, 29, 1, 5, 5, 3, 5], 256, MAX_TOT, CAP).is_err());
    //        Out-of-range index off=7 on n=7 rejected:
    assert!(decode_mu_sparse_compact(&[2, 29, 0, 7, 5], 7, MAX_TOT, CAP).is_err());
    //        Non-canonical Blocked256 when SparseVarint is shorter (1 entry out of 256 ->
    //        SparseVarint = 5 + 2 = 7 B, Blocked256 = 1 + 4 = 5 B -> wait: try 1 entry out of 2048:
    //        SparseVarint = 5 + 3 = 8 B, Blocked256 = 1 + 7*1 + 4 = 12 B -> SparseVarint wins!):
    let one_in_2k = vec![(0u16, 1u32)];
    let c_2k = encode_mu_sparse_compact(&one_in_2k, 2048, MAX_TOT, CAP).unwrap();
    assert_eq!(c_2k[0], 1); // SparseVarint
    let mut forged_blk_2k = vec![2u8, 29, 0, 0, 0]; // block 0 SparseBlock(idx=0, cnt=1)
    forged_blk_2k.extend_from_slice(&[0u8; 7]); // blocks 1..7 AllZero
    assert!(decode_mu_sparse_compact(&forged_blk_2k, 2048, MAX_TOT, CAP).is_err());

    //    5g) Trailing byte rejected!
    let mut trailing = canon_r7.clone();
    trailing.push(0);
    assert!(decode_mu_sparse_compact(&trailing, 7, MAX_TOT, CAP).is_err());

    // 6. Exhaustive single-bit mutation bijection sweep on a multi-block table (table_len = 512):
    //    Block 0 = DenseBitpack, Block 1 = SparseBlock (3 outliers with large counts).
    let mut mixed: Vec<(u16, u32)> = (0..256u16).map(|i| (i, 1 + (u32::from(i) % 7))).collect();
    mixed.extend([(260, 50_000), (400, 12_345), (511, 999)]);
    let enc_mixed = encode_mu_sparse_compact(&mixed, 512, MAX_TOT, CAP).unwrap();
    assert_eq!(enc_mixed[0], 2); // Blocked256
    let mut mutated = enc_mixed.clone();
    let mut rejected = 0usize;
    let mut accepted_distinct = 0usize;
    for byte_i in 0..mutated.len() {
        for bit in 0..8u8 {
            mutated[byte_i] ^= 1u8 << bit;
            match decode_mu_sparse_compact(&mutated, 512, MAX_TOT, CAP) {
                Err(_) => rejected += 1,
                Ok(dec) => {
                    assert_ne!(dec, mixed, "malleability at byte {byte_i} bit {bit}");
                    let reenc = encode_mu_sparse_compact(&dec, 512, MAX_TOT, CAP).unwrap();
                    assert_eq!(
                        reenc, mutated,
                        "bijection violated at byte {byte_i} bit {bit}"
                    );
                    accepted_distinct += 1;
                }
            }
            mutated[byte_i] ^= 1u8 << bit;
        }
    }
    assert!(
        rejected >= 20,
        "expected metadata/varint bit flips to reject, got {rejected}"
    );
    assert!(
        accepted_distinct >= 700,
        "expected dense payload bit flips to yield distinct canonical tables, got {accepted_distinct}"
    );
}

#[test]
fn nc_obrs_packed_ext16_rounds_gkr_and_dp_policy3_rejected() {
    // 1. Every single limb 0..16 injected with M31_PRIME (0x7fff_ffff) in 62-byte Ext16 MUST reject!
    let mut base_bytes = Vec::new();
    write_ext16_packed31(F::ZERO, &mut base_bytes);
    assert_eq!(base_bytes.len(), EXT16_PACKED_BYTES);
    for limb in 0..16usize {
        let mut forged = [0u8; EXT16_PACKED_BYTES];
        let half = limb / 8;
        let in_half = limb % 8;
        let bit_start = in_half * 31;
        for b in 0..31 {
            let bit = bit_start + b;
            forged[half * 31 + (bit / 8)] |= 1u8 << (bit % 8);
        }
        let mut cur = WireCursor::new(&forged);
        assert!(
            read_ext16_packed31(&mut cur).is_err(),
            "noncanonical M31_PRIME accepted at Ext16 limb {limb}"
        );
    }

    // 2. Truncated 61-byte Ext16 rejected.
    let mut short_cur = WireCursor::new(&base_bytes[..61]);
    assert!(read_ext16_packed31(&mut short_cur).is_err());

    // 3. CompactCubicRound & CompactQuadRound reject g(0) + g(1) != claim fail-closed.
    let a = F::from_m31(M31::new(42));
    let b = F::from_m31(M31::new(99));
    let c = F::from_m31(M31::new(7));
    let claim = a + b;
    assert!(CompactCubicRound::from_full_checked([a, b, c, a], claim).is_ok());
    assert!(CompactCubicRound::from_full_checked([a, b + F::ONE, c, a], claim).is_err());
    assert!(CompactQuadRound::from_full_checked([a, b, c], claim).is_ok());
    assert!(CompactQuadRound::from_full_checked([a, b + F::ONE, c], claim).is_err());

    // 4. CompactRangeLookupGkrProof guards:
    //    4a) Layer depth > 30 rejected.
    let bad_gkr = RangeLookupGkrProof {
        root: FractionPair { num: a, den: b },
        layers: (0..31)
            .map(|d| FractionLayerProof {
                rounds: vec![[a, b, c, a]; d],
                children: [
                    FractionPair { num: a, den: b },
                    FractionPair { num: c, den: a },
                ],
            })
            .collect(),
    };
    assert!(CompactRangeLookupGkrProof::from_full(&bad_gkr).is_err());

    //    4b) Mismatched layer round count (layer 1 with 2 rounds instead of 1) rejected.
    let bad_rounds = RangeLookupGkrProof {
        root: FractionPair { num: a, den: b },
        layers: vec![
            FractionLayerProof {
                rounds: vec![],
                children: [
                    FractionPair { num: a, den: b },
                    FractionPair { num: c, den: a },
                ],
            },
            FractionLayerProof {
                rounds: vec![[a, b, c, a], [a, b, c, a]],
                children: [
                    FractionPair { num: a, den: b },
                    FractionPair { num: c, den: a },
                ],
            },
        ],
    };
    assert!(CompactRangeLookupGkrProof::from_full(&bad_rounds).is_err());

    //    4c) Wire depth = 31 rejected on decode, and truncated compact GKR rejected on decode.
    let mut bad_wire = Vec::new();
    write_ext16_packed31(a, &mut bad_wire);
    write_ext16_packed31(b, &mut bad_wire);
    bad_wire.push(31);
    assert!(CompactRangeLookupGkrProof::read_packed31(&mut WireCursor::new(&bad_wire)).is_err());

    let valid_gkr = RangeLookupGkrProof {
        root: FractionPair { num: a, den: b },
        layers: vec![
            FractionLayerProof {
                rounds: vec![],
                children: [
                    FractionPair { num: a, den: b },
                    FractionPair { num: c, den: a },
                ],
            },
            FractionLayerProof {
                rounds: vec![[a, b, c, a]],
                children: [
                    FractionPair { num: a, den: b },
                    FractionPair { num: c, den: a },
                ],
            },
        ],
    };
    let compact_gkr = CompactRangeLookupGkrProof::from_full(&valid_gkr).unwrap();
    let mut gkr_bytes = Vec::new();
    compact_gkr.write_packed31(&mut gkr_bytes).unwrap();
    let mut ok_cur = WireCursor::new(&gkr_bytes);
    assert_eq!(
        CompactRangeLookupGkrProof::read_packed31(&mut ok_cur).unwrap(),
        compact_gkr
    );
    ok_cur.ensure_empty(None).unwrap();
    assert!(
        CompactRangeLookupGkrProof::read_packed31(&mut WireCursor::new(
            &gkr_bytes[..gkr_bytes.len() - 1]
        ))
        .is_err()
    );

    // 5. optimal_witness_pcs_schedule Policy-3 floor & bounds guards:
    //    Sub-360 target bits MUST be rejected fail-closed!
    for bad_bits in [0u32, 128, 359] {
        assert!(
            optimal_witness_pcs_schedule(15, 1 << 17, 500, 20, 3, bad_bits).is_err(),
            "sub-360 target_bits {bad_bits} accepted"
        );
    }
    assert!(optimal_witness_pcs_schedule(0, 1 << 17, 500, 20, 3, 372).is_err());
    assert!(optimal_witness_pcs_schedule(15, 0, 500, 20, 3, 372).is_err());
    assert!(optimal_witness_pcs_schedule(15, 1 << 17, 500, 2, 3, 372).is_err());
    assert!(optimal_witness_pcs_schedule(15, 1 << 17, 500, 20, 0, 372).is_err());
    assert!(optimal_witness_pcs_schedule(15, 1 << 17, 500, 20, 5, 372).is_err());

    //    Valid schedule for wide-witness c22 (depth-23 cap_depth = 11 check!) passes Policy 3!
    let (levels_c22, _) = optimal_witness_pcs_schedule(15, 1 << 25, 500, 22, 3, 372).unwrap();
    RecursivePcsSchedule {
        regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
        target_bits: 372,
        levels: levels_c22,
    }
    .validate::<F>()
    .unwrap();
}
