//! Constructive negative controls for canonical lossless `OBRS` compaction primitives
//! (`crates/oboro/src/public_bf16_projection/obrs_packed.rs`).

use oboro::core::{Ext16M31 as F, RegimeFlags, WireCursor, WireError, WireLimits, M31, M31_PRIME};
use oboro::ir::native_fp::carry_collapse::{
    CarryRegime, FractionLayerProof, FractionPair, RangeLookupGkrProof,
};
use oboro::pcs::udr::{PcsSoundnessRegime, RecursivePcsSchedule};
use oboro::public_bf16_projection::obrs_packed::{
    decode_mu_sparse_compact, encode_mu_sparse_compact, optimal_witness_pcs_schedule,
    read_ext16_packed31, write_ext16_packed31, CompactCubicRound, CompactQuadRound,
    CompactRangeLookupGkrProof, EXT16_PACKED_BYTES, MAX_MU_COUNT,
};
use oboro::public_bf16_projection::stage_b::{decode_obrb_v1, decode_obrb_v2};
use oboro::public_bf16_projection::succinct::{decode_obrs_v1, decode_obrs_v2};
use oboro::{OboroError, VerifyError};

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

#[test]
fn nc_obrs_v2_obrb_v2_wire_guards_and_version_separation_rejected() {
    let limits = WireLimits::default();

    let make_frame = |magic: [u8; 4], version: u16, reserved: [u8; 2], payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&magic);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&reserved);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };

    // --- 1. Synthetic OBRS v2 wire-level fail-closed guards (default + verifier-only) ---
    let mut obrs_payload = vec![
        CarryRegime::Narrow16 as u8, // regime
        4,                           // carry_depth
        1,                           // u_limbs
        0,                           // flags
    ];
    obrs_payload.extend_from_slice(&2u32.to_le_bytes()); // live_rows
    obrs_payload.extend_from_slice(&4u32.to_le_bytes()); // k_width
    obrs_payload.extend_from_slice(&[0u8; 64 * 2]); // wit_root, mu_stack_root
    obrs_payload.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]); // v_w (zero)
    obrs_payload.push(0); // mu_16 = AllZero
    obrs_payload.push(0); // mu_14 = AllZero
    obrs_payload.push(0); // unified_len = 0
    obrs_payload.push(0); // col_evals_at_s len = 0
    obrs_payload.push(0); // col_evals_at_lut16 len = 0
    obrs_payload.extend_from_slice(&[0u8; 2 * EXT16_PACKED_BYTES]); // range16_gkr root
    obrs_payload.push(0); // range16_gkr layers = 0
    obrs_payload.push(0); // has_r14 = 0
    obrs_payload.push(0); // col_evals_at_lut14 len = 0
    obrs_payload.push(0); // fold_len = 0
    obrs_payload.extend_from_slice(&1u32.to_le_bytes()); // pcs_len = 1
    obrs_payload.push(0xaa); // dummy 1-byte pcs_body

    // Baseline synthetic OBRS v2 parses cleanly at the framing layer.
    let obrs_frame = make_frame(*b"OBRS", 2, [0, 0], &obrs_payload);
    assert!(decode_obrs_v2(&obrs_frame, &limits).is_ok());

    // Strict version and magic separation.
    assert!(decode_obrs_v1(&obrs_frame, &limits).is_err());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 1, [0, 0], &obrs_payload), &limits).is_err());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 3, [0, 0], &obrs_payload), &limits).is_err());
    assert!(decode_obrs_v2(&make_frame(*b"OBRB", 2, [0, 0], &obrs_payload), &limits).is_err());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 1], &obrs_payload), &limits).is_err());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [1, 0], &obrs_payload), &limits).is_err());

    // ZK_TV0 flag -> ConfidentialProfileUnavailable.
    let mut obrs_zk = obrs_payload.clone();
    obrs_zk[3] = RegimeFlags::ZK_TV0;
    assert!(matches!(
        decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &obrs_zk), &limits).unwrap_err(),
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));

    // Unknown flag bit -> InvalidRegimeFlags.
    let mut obrs_flag = obrs_payload.clone();
    obrs_flag[3] = 0x80;
    assert!(matches!(
        decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &obrs_flag), &limits).unwrap_err(),
        OboroError::Wire(WireError::InvalidRegimeFlags { flags: 0x80 })
    ));

    // Invalid carry_depth / u_limbs / live_rows / k_width.
    let mut bad_u = obrs_payload.clone();
    bad_u[2] = 2; // carry_depth=4 -> max u_limbs=1
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_u), &limits).is_err());
    let mut bad_d = obrs_payload.clone();
    bad_d[1] = 1; // carry_depth < 2
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_d), &limits).is_err());
    let mut bad_rows = obrs_payload.clone();
    bad_rows[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_rows), &limits).is_err());
    let mut bad_k = obrs_payload.clone();
    bad_k[8..12].copy_from_slice(&16_385u32.to_le_bytes());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_k), &limits).is_err());

    // Noncanonical M31_PRIME in packed 31-bit v_w (first 31 bits all 1s).
    let vw_off_s = 12 + 64 * 2;
    let mut bad_vw_s = obrs_payload.clone();
    bad_vw_s[vw_off_s] = 0xff;
    bad_vw_s[vw_off_s + 1] = 0xff;
    bad_vw_s[vw_off_s + 2] = 0xff;
    bad_vw_s[vw_off_s + 3] = 0x7f;
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_vw_s), &limits).is_err());

    // Reserved compact mu mode tag (3) rejected.
    let mu16_off_s = vw_off_s + EXT16_PACKED_BYTES;
    let mut bad_mu_s = obrs_payload.clone();
    bad_mu_s[mu16_off_s] = 3;
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_mu_s), &limits).is_err());

    // Invalid has_r14 tag (2) rejected.
    let has_r14_off_s = mu16_off_s + 2 + 3 + 2 * EXT16_PACKED_BYTES + 1;
    let mut bad_r14 = obrs_payload.clone();
    bad_r14[has_r14_off_s] = 2;
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &bad_r14), &limits).is_err());

    // Trailing byte & pcs_len == 0 rejected.
    let mut trailing_s = obrs_frame.clone();
    trailing_s.push(0x00);
    assert!(decode_obrs_v2(&trailing_s, &limits).is_err());
    let mut zero_pcs_s = obrs_payload.clone();
    let plen = zero_pcs_s.len();
    zero_pcs_s.truncate(plen - 5);
    zero_pcs_s.extend_from_slice(&0u32.to_le_bytes());
    assert!(decode_obrs_v2(&make_frame(*b"OBRS", 2, [0, 0], &zero_pcs_s), &limits).is_err());

    // --- 2. Synthetic OBRB v2 wire-level fail-closed guards (default + verifier-only) ---
    let build_obrb_payload = |pf_bytes: &[u8], pf_len: u32| -> Vec<u8> {
        let mut p = vec![CarryRegime::Narrow16 as u8, 4, 1, 0];
        p.extend_from_slice(&2u32.to_le_bytes()); // live_rows
        p.extend_from_slice(&4u32.to_le_bytes()); // k_width
        p.extend_from_slice(&[0u8; 64 * 3]); // wit_root, mu_stack_root, pushforward_root
        p.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]); // v_w
        p.push(0); // mu_16 = AllZero
        p.push(0); // mu_14 = AllZero
        p.extend_from_slice(&pf_len.to_le_bytes());
        p.extend_from_slice(pf_bytes);
        p.push(0); // unified_len = 0
        p.push(0); // col_evals_at_s len = 0
        p.extend_from_slice(&[0u8; 2 * EXT16_PACKED_BYTES]); // range16_gkr root
        p.push(0); // range16_gkr layers = 0
        p.push(0); // col_evals_at_lut16 len = 0
        p.extend_from_slice(&[0u8; 2 * EXT16_PACKED_BYTES]); // cell_lut_gkr root
        p.push(0); // cell_lut_gkr layers = 0
        p.push(0); // col_evals_at_cell len = 0
        p.push(0); // has_r14 = 0
        p.push(0); // col_evals_at_lut14 len = 0
        p.push(0); // fold_len = 0
        p.extend_from_slice(&1u32.to_le_bytes()); // pcs_len = 1
        p.push(0xbb); // dummy pcs_body
        p
    };

    let mut valid_pf = vec![0x00u8]; // key = 0 (canonical 1-byte ULEB128)
    valid_pf.extend_from_slice(&[0u8; 4 * EXT16_PACKED_BYTES]);
    let obrb_payload = build_obrb_payload(&valid_pf, 1);
    let obrb_frame = make_frame(*b"OBRB", 2, [0, 0], &obrb_payload);
    assert!(decode_obrb_v2(&obrb_frame, &limits).is_ok());

    // Strict version and magic separation.
    assert!(decode_obrb_v1(&obrb_frame, &limits).is_err());
    assert!(decode_obrb_v2(&make_frame(*b"OBRB", 1, [0, 0], &obrb_payload), &limits).is_err());
    assert!(decode_obrb_v2(&make_frame(*b"OBRB", 3, [0, 0], &obrb_payload), &limits).is_err());
    assert!(decode_obrb_v2(&make_frame(*b"OBRS", 2, [0, 0], &obrb_payload), &limits).is_err());
    assert!(decode_obrb_v2(&make_frame(*b"OBRB", 2, [0, 1], &obrb_payload), &limits).is_err());

    // ZK_TV0 and unknown flags.
    let mut obrb_zk = obrb_payload.clone();
    obrb_zk[3] = RegimeFlags::ZK_TV0;
    assert!(matches!(
        decode_obrb_v2(&make_frame(*b"OBRB", 2, [0, 0], &obrb_zk), &limits).unwrap_err(),
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));
    let mut obrb_flag = obrb_payload.clone();
    obrb_flag[3] = 0x80;
    assert!(matches!(
        decode_obrb_v2(&make_frame(*b"OBRB", 2, [0, 0], &obrb_flag), &limits).unwrap_err(),
        OboroError::Wire(WireError::InvalidRegimeFlags { flags: 0x80 })
    ));

    // Noncanonical M31_PRIME in OBRB v2 v_w rejected.
    let vw_off_b = 12 + 64 * 3;
    let mut bad_vw_b = obrb_payload.clone();
    bad_vw_b[vw_off_b] = 0xff;
    bad_vw_b[vw_off_b + 1] = 0xff;
    bad_vw_b[vw_off_b + 2] = 0xff;
    bad_vw_b[vw_off_b + 3] = 0x7f;
    assert!(decode_obrb_v2(&make_frame(*b"OBRB", 2, [0, 0], &bad_vw_b), &limits).is_err());

    // Pushforward guards:
    //   a) pf_len == 0 rejected.
    let empty_pf = build_obrb_payload(&[], 0);
    assert!(decode_obrb_v2(&make_frame(*b"OBRB", 2, [0, 0], &empty_pf), &limits).is_err());
    //   b) Overlong ULEB128 for key=0 ([0x80, 0x00]) rejected.
    let mut overlong_pf = vec![0x80u8, 0x00u8];
    overlong_pf.extend_from_slice(&[0u8; 4 * EXT16_PACKED_BYTES]);
    assert!(decode_obrb_v2(
        &make_frame(*b"OBRB", 2, [0, 0], &build_obrb_payload(&overlong_pf, 1)),
        &limits
    )
    .is_err());
    //   c) Out-of-range pushforward key (16 * 65_536 = 1_048_576 = 0x10_0000 -> ULEB128 [0x80, 0x80, 0x40]) rejected.
    let mut oor_pf = vec![0x80u8, 0x80u8, 0x40u8];
    oor_pf.extend_from_slice(&[0u8; 4 * EXT16_PACKED_BYTES]);
    assert!(decode_obrb_v2(
        &make_frame(*b"OBRB", 2, [0, 0], &build_obrb_payload(&oor_pf, 1)),
        &limits
    )
    .is_err());
    //   d) Noncanonical M31_PRIME inside pushforward p_r rejected.
    let mut bad_pf_f = valid_pf.clone();
    bad_pf_f[1] = 0xff;
    bad_pf_f[2] = 0xff;
    bad_pf_f[3] = 0xff;
    bad_pf_f[4] = 0x7f;
    assert!(decode_obrb_v2(
        &make_frame(*b"OBRB", 2, [0, 0], &build_obrb_payload(&bad_pf_f, 1)),
        &limits
    )
    .is_err());
    //   e) Trailing byte rejected.
    let mut trailing_b = obrb_frame.clone();
    trailing_b.push(0x00);
    assert!(decode_obrb_v2(&trailing_b, &limits).is_err());

    // --- 3. End-to-end live Stage A (OBRY v2 + OBRS v2) & Stage B (OBRB v2) version separation ---
    #[cfg(feature = "proving")]
    {
        use oboro::core::sha512;
        use oboro::cuda::CpuReferenceGpuBackend;
        use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
        use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid};
        use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
        use oboro::public_bf16_projection::obry_packed::obry_v2_frame_digest;
        use oboro::public_bf16_projection::succinct::{
            default_witness_pcs_schedule, encode_obry_v1, obry_frame_digest,
        };
        use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

        // Compressible 16-row x 8-input x 4-position tile (64 BF16 outputs -> OBRY v2 < OBRY v1).
        let rows = 16usize;
        let k = 8usize;
        let mut w = Vec::with_capacity(rows * k);
        let mut st = 0x243f_6a88_85a3_08d3u64;
        let mut next_bf16 = || -> u16 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = ((st >> 63) as u16) << 15;
            let exp = (124 + ((st >> 56) % 6)) as u16;
            let mant = ((st >> 48) & 0x7f) as u16;
            sign | (exp << 7) | mant
        };
        for _ in 0..rows * k {
            w.push(next_bf16());
        }
        let weight_grid = Bf16DigitGrid::from_words(&w).unwrap();
        let dw = weight_grid.len();
        let low_output_bits = 2u32;
        let hi_len = rows >> low_output_bits;
        let lo_len = 1usize << low_output_bits;
        let phys_rows = dw.next_power_of_two() * hi_len;
        let phys_cols = lo_len * k;
        let mut packed_weights = vec![0i8; phys_rows * phys_cols];
        let mut wd = vec![0i8; dw];
        for o in 0..rows {
            for j in 0..k {
                weight_grid.digits(w[o * k + j], &mut wd).unwrap();
                for (w_idx, &dig) in wd.iter().enumerate() {
                    let mr = w_idx * hi_len + (o >> low_output_bits);
                    let mc = (o & (lo_len - 1)) * k + j;
                    packed_weights[mr * phys_cols + mc] = dig;
                }
            }
        }
        let log_rows = phys_rows.ilog2();
        let log_cols = phys_cols.ilog2();
        let depth = log_cols + 2;
        let domain = 1usize << depth;
        let fft = CircleFftPlan::new(depth).unwrap();
        let mut columns = vec![vec![M31::ZERO; phys_rows]; domain];
        let mut evals = vec![M31::ZERO; domain];
        for r in 0..phys_rows {
            let row_m31: Vec<M31> = packed_weights[r * phys_cols..(r + 1) * phys_cols]
                .iter()
                .map(|&v| M31::from_i64(i64::from(v)))
                .collect();
            fft.forward_eval_m31(&row_m31, &mut evals).unwrap();
            for (col, &ev) in columns.iter_mut().zip(&evals) {
                col[r] = ev;
            }
        }
        let weight_tree =
            SaltedMerkleTree512::build(81, &columns, vec![[0x81; 64]; domain]).unwrap();
        let levels = vec![
            LigeritoLevelSpec {
                level: 0,
                log_rows,
                log_cols,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
            LigeritoLevelSpec {
                level: 1,
                log_rows: 1,
                log_cols: log_cols - 1,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
        ];
        let raw_bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let anchor = Bf16ProjectionAnchor {
            root: weight_tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid,
            rows,
            k,
            low_output_bits,
            levels: levels.clone(),
            source_ids: vec![81, 82],
        };
        let acts: Vec<Vec<u16>> = (0..4)
            .map(|_| (0..k).map(|_| next_bf16()).collect())
            .collect();
        let mut served = Vec::new();
        let mut diags = Vec::new();
        let mut flat_w = Vec::new();
        let mut flat_d = Vec::new();
        let mut flat_e0 = Vec::new();
        for x in &acts {
            let xg = Bf16DigitGrid::from_words(x).unwrap();
            let dx = xg.len();
            let width = dw + dx - 1;
            let e0 = weight_grid.exponent() + xg.exponent();
            let mut y = Vec::with_capacity(rows);
            let mut pos_d = vec![0i32; rows * width];
            let mut xd = vec![0i8; dx];
            for o in 0..rows {
                y.push(bf16_dot(&w[o * k..(o + 1) * k], x).unwrap().bits);
                for j in 0..k {
                    weight_grid.digits(w[o * k + j], &mut wd).unwrap();
                    xg.digits(x[j], &mut xd).unwrap();
                    for a_i in 0..dw {
                        for b_i in 0..dx {
                            pos_d[o * width + a_i + b_i] += i32::from(wd[a_i]) * i32::from(xd[b_i]);
                        }
                    }
                }
                flat_d.push(pos_d[o * width..(o + 1) * width].to_vec());
                flat_e0.push(e0);
            }
            flat_w.extend_from_slice(&y);
            served.push(y);
            diags.push(pos_d);
        }
        let ctx = PublicProjectionContext {
            registry_sha512: [0x44; 64],
            request_sha512: [0x55; 64],
            source_slot: 11,
            output_row_offset: 0,
        };
        let probe = build_carry_collapse_witness(&flat_d, &flat_e0, k, &flat_w, false).unwrap();

        // Stage A: OBRY v2 + OBRS v2
        let (wit_a_levels, wit_a_sids) =
            default_witness_pcs_schedule(probe.committed_column_count(), probe.padded_rows, 800);
        let receipt_a = anchor
            .prove_succinct_projection(
                &ctx,
                &acts,
                &served,
                &diags,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &weight_tree,
                &columns.as_slice(),
                vec![vec![
                    [0x82; 64];
                    1usize << (levels[1].log_cols + levels[1].blowup_bits)
                ]],
                &wit_a_levels,
                &wit_a_sids,
                vec![
                    [0x83; 64];
                    1usize << (wit_a_levels[0].log_cols + wit_a_levels[0].blowup_bits)
                ],
                wit_a_levels[1..]
                    .iter()
                    .map(|l| vec![[0x84; 64]; 1usize << (l.log_cols + l.blowup_bits)])
                    .collect(),
                false,
                &limits,
            )
            .unwrap();
        assert_eq!(
            u16::from_le_bytes([receipt_a.obry[4], receipt_a.obry[5]]),
            2
        );
        assert_eq!(
            u16::from_le_bytes([receipt_a.obrs[4], receipt_a.obrs[5]]),
            2
        );
        let raw_obry_v1 = encode_obry_v1(&served, rows, limits.max_obp_bytes).unwrap();
        assert!(receipt_a.obry.len() < raw_obry_v1.len());
        let pin_v2 = obry_v2_frame_digest(&receipt_a.obry);
        let pin_v1 = obry_frame_digest(&receipt_a.obry);
        anchor
            .verify_succinct_projection(
                &ctx,
                &acts,
                &receipt_a,
                Some(&pin_v2),
                &wit_a_levels,
                &wit_a_sids,
                &limits,
            )
            .unwrap();
        // Passing OBRY v1 domain-separated digest as pin MUST fail-closed!
        assert!(anchor
            .verify_succinct_projection(
                &ctx,
                &acts,
                &receipt_a,
                Some(&pin_v1),
                &wit_a_levels,
                &wit_a_sids,
                &limits,
            )
            .is_err());

        // Replacing OBRY v2 with raw OBRY v1 on compressible output MUST fail-closed!
        let mut forged_v1_y = receipt_a.clone();
        forged_v1_y.obry = raw_obry_v1;
        assert!(anchor
            .verify_succinct_projection(
                &ctx,
                &acts,
                &forged_v1_y,
                None,
                &wit_a_levels,
                &wit_a_sids,
                &limits,
            )
            .is_err());

        // Downgrading OBRS v2 version header to v1 MUST fail-closed!
        let mut forged_v1_s = receipt_a.clone();
        forged_v1_s.obrs[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert!(anchor
            .verify_succinct_projection(
                &ctx,
                &acts,
                &forged_v1_s,
                None,
                &wit_a_levels,
                &wit_a_sids,
                &limits,
            )
            .is_err());

        // Stage B: OBRB v2
        let (wit_b_levels, wit_b_sids) = default_witness_pcs_schedule(
            probe.committed_column_count() + 1,
            probe.padded_rows,
            900,
        );
        let receipt_b = anchor
            .prove_stage_b_committed_projection(
                &ctx,
                &acts,
                &served,
                &diags,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &weight_tree,
                &columns.as_slice(),
                vec![vec![
                    [0x92; 64];
                    1usize << (levels[1].log_cols + levels[1].blowup_bits)
                ]],
                &wit_b_levels,
                &wit_b_sids,
                vec![
                    [0x93; 64];
                    1usize << (wit_b_levels[0].log_cols + wit_b_levels[0].blowup_bits)
                ],
                wit_b_levels[1..]
                    .iter()
                    .map(|l| vec![[0x94; 64]; 1usize << (l.log_cols + l.blowup_bits)])
                    .collect(),
                false,
                &limits,
            )
            .unwrap();
        assert_eq!(
            u16::from_le_bytes([receipt_b.obrb[4], receipt_b.obrb[5]]),
            2
        );
        anchor
            .verify_stage_b_committed_projection(
                &ctx,
                &acts,
                &receipt_b,
                &wit_b_levels,
                &wit_b_sids,
                &limits,
            )
            .unwrap();

        // Downgrading OBRB v2 version header to v1 MUST fail-closed!
        let mut forged_v1_b = receipt_b.clone();
        forged_v1_b.obrb[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert!(anchor
            .verify_stage_b_committed_projection(
                &ctx,
                &acts,
                &forged_v1_b,
                &wit_b_levels,
                &wit_b_sids,
                &limits
            )
            .is_err());
    }
}
