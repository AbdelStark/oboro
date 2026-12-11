//! Constructive negative controls for canonical lossless `OBRY` v2 served-output framing
//! (`crates/oboro/src/public_bf16_projection/obry_packed.rs`).

use oboro::public_bf16_projection::obry_packed::{
    decode_obry_v2, decode_obry_v2_into, encode_obry_v2, obry_v2_frame_digest, OBRY_MAGIC,
    OBRY_PACKED_VERSION,
};
use oboro::public_bf16_projection::succinct::{encode_obry_v1, obry_frame_digest};

const CAP: usize = 32 << 20;

fn join_bf16(sm: u8, exp: u8) -> u16 {
    (((sm & 0x80) as u16) << 8) | ((exp as u16) << 7) | ((sm & 0x7f) as u16)
}

fn wrap_obry_frame(version: u8, reserved: [u8; 3], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + payload.len());
    out.extend_from_slice(&OBRY_MAGIC);
    out.push(version);
    out.extend_from_slice(&reserved);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn nc_obry_v2_header_version_cap_fallback_and_domain_separation_rejected() {
    // Compressible constant-exponent block (16 words -> raw 48 B, v2 34 B).
    let comp = vec![vec![0x3f80u16; 16]];
    let v2 = encode_obry_v2(&comp, 16, CAP).unwrap();
    assert_eq!(v2[4], OBRY_PACKED_VERSION);
    assert!(v2.len() < 16 + 32);

    // 1. Wrong magic rejected.
    let mut bad_magic = v2.clone();
    bad_magic[3] = b'Z';
    assert!(decode_obry_v2(&bad_magic, 1, 16, CAP).is_err());

    // 2. Unsupported versions (0, 3, 4, 255) rejected.
    for ver in [0u8, 3, 4, 255] {
        let mut bad_ver = v2.clone();
        bad_ver[4] = ver;
        assert!(
            decode_obry_v2(&bad_ver, 1, 16, CAP).is_err(),
            "unsupported version {ver} accepted"
        );
    }

    // 3. Nonzero reserved header bytes [5..8] rejected.
    for pos in 5..8 {
        let mut bad_res = v2.clone();
        bad_res[pos] = 1;
        assert!(decode_obry_v2(&bad_res, 1, 16, CAP).is_err());
    }

    // 4. Truncated and trailing-byte frames rejected.
    assert!(decode_obry_v2(&v2[..v2.len() - 1], 1, 16, CAP).is_err());
    let mut trailing = v2.clone();
    trailing.push(0);
    assert!(decode_obry_v2(&trailing, 1, 16, CAP).is_err());
    // Trailing byte ALSO reflected in header payload_len -> still rejected by ensure_empty.
    let mut trailing_hdr = v2.clone();
    let new_len = (v2.len() - 16 + 1) as u64;
    trailing_hdr[8..16].copy_from_slice(&new_len.to_le_bytes());
    trailing_hdr.push(0);
    assert!(decode_obry_v2(&trailing_hdr, 1, 16, CAP).is_err());

    // 5. Anti-decompression-bomb invariant: tiny AllPlusZero frame (17 B) representing 256 words
    //    (raw_total = 528 B) MUST reject when cap < raw_total.
    let zeros = vec![vec![0x0000u16; 256]];
    let z_frame = encode_obry_v2(&zeros, 256, CAP).unwrap();
    assert_eq!(z_frame.len(), 17);
    assert!(decode_obry_v2(&z_frame, 1, 256, 527).is_err());
    assert!(decode_obry_v2(&z_frame, 1, 256, 528).is_ok());

    // 6. Strict global bijection: raw OBRY v1 frame for compressible data MUST be rejected by
    //    decode_obry_v2, while raw OBRY v1 fallback for incompressible data MUST be accepted.
    let raw_v1_comp = encode_obry_v1(&comp, 16, CAP).unwrap();
    assert!(
        decode_obry_v2(&raw_v1_comp, 1, 16, CAP).is_err(),
        "noncanonical OBRY v1 fallback accepted when OBRY v2 is strictly shorter"
    );

    let mut seed = 0x51a7_beef_1234_9999u64;
    let incomp_row: Vec<u16> = (0..256)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            join_bf16((seed >> 32) as u8, ((seed >> 48) % 255) as u8)
        })
        .collect();
    let incomp = vec![incomp_row];
    let fallback_v1 = encode_obry_v2(&incomp, 256, CAP).unwrap();
    assert_eq!(fallback_v1[4], 1);
    assert_eq!(decode_obry_v2(&fallback_v1, 1, 256, CAP).unwrap(), incomp);

    // 7. Non-shortening OBRY v2 frame (valid Raw tag = 1 -> 513 B payload > 512 B raw) rejected!
    let mut non_short_payload = vec![1u8]; // Dense(Raw)
    for &w in &incomp[0] {
        non_short_payload.extend_from_slice(&w.to_le_bytes());
    }
    let non_short_v2 = wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &non_short_payload);
    assert!(decode_obry_v2(&non_short_v2, 1, 256, CAP).is_err());

    // 8. Domain separation: OBORO-OBRY-frame-v2 != OBORO-OBRY-frame-v1 even on identical bytes.
    assert_ne!(
        obry_v2_frame_digest(&fallback_v1),
        obry_frame_digest(&fallback_v1)
    );
    assert_ne!(obry_v2_frame_digest(&v2), obry_frame_digest(&v2));
}

#[test]
fn nc_obry_v2_nonfinite_injection_in_every_mode_and_fallback_rejected() {
    // 1. Non-finite word hidden in block 2 AFTER block 1 triggers OBRY v1 fallback MUST still fail.
    let mut seed = 0xfeed_face_cafe_0001u64;
    let mut two_blocks: Vec<u16> = (0..512)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            join_bf16((seed >> 32) as u8, ((seed >> 48) % 255) as u8)
        })
        .collect();
    two_blocks[500] = 0x7f80; // +Inf in block 2
    assert!(encode_obry_v2(&[two_blocks], 512, CAP).is_err());

    // 2. OBRY v1 fallback decode rejects all 256 non-finite bit patterns.
    for nonfin in (0..=u16::MAX).filter(|&w| (w & 0x7f80) == 0x7f80) {
        let mut payload = Vec::with_capacity(16);
        for i in 0..8u16 {
            let w = if i == 5 {
                nonfin
            } else {
                join_bf16(i as u8, (i * 30) as u8)
            };
            payload.extend_from_slice(&w.to_le_bytes());
        }
        let f = wrap_obry_frame(1, [0; 3], &payload);
        assert!(decode_obry_v2(&f, 1, 8, CAP).is_err());
    }

    // 3. Dense(Raw) tag = 1 with non-finite word (in multi-block frame that shortens overall).
    //    Block 0: 256 zeros (1 B), Block 1: 4 words Dense(Raw) with 1 NaN -> total 10 B < 520 B.
    let mut raw_nan = vec![0u8, 1u8]; // block0=AllPlusZero, block1=Dense(Raw)
    for w in [0x3f80u16, 0x7fc0, 0x4000, 0x4100] {
        raw_nan.extend_from_slice(&w.to_le_bytes());
    }
    let f = wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &raw_nan);
    assert!(decode_obry_v2(&f, 1, 260, CAP).is_err());

    // 4. Dense(ConstExp) tag = 2 with exp == 255 rejected.
    let mut const_nan = vec![2u8, 255u8];
    const_nan.extend_from_slice(&[0u8; 8]);
    let f = wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &const_nan);
    assert!(decode_obry_v2(&f, 1, 8, CAP).is_err());

    // 5. Dense(Window) tag = 3 (low=2, span=3) with e_min=253 (> 252) OR esc_exp=255 rejected.
    let mut win_bad_emin = vec![3u8, 253u8];
    win_bad_emin.extend_from_slice(&[0u8; 8]); // sms
    win_bad_emin.extend_from_slice(&[0u8; 2]); // codes (all 0)
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &win_bad_emin),
        1,
        8,
        CAP
    )
    .is_err());

    let mut win_esc_nan = vec![3u8, 125u8];
    win_esc_nan.extend_from_slice(&[0u8; 8]); // sms
    win_esc_nan.extend_from_slice(&[0x03u8, 0x00u8]); // row 0 escaped (code=3), rows 1..7 delta=0
    win_esc_nan.push(255u8); // esc_exp = 255 (Inf/NaN)
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &win_esc_nan),
        1,
        8,
        CAP
    )
    .is_err());

    // 6. Dense(Rice) tag = 6 (k=0) with base == 255, esc_exp == 255, AND out-of-range unzigzag
    //    (base=254, q=2 -> e=255; base=0, q=1 -> e=-1) ALL rejected.
    let mut rice_bad_base = vec![6u8, 255u8];
    rice_bad_base.extend_from_slice(&[0u8; 8]); // sms
    rice_bad_base.push(0xffu8); // 8 x q=0
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &rice_bad_base),
        1,
        8,
        CAP
    )
    .is_err());

    let mut rice_esc_nan = vec![6u8, 126u8];
    rice_esc_nan.extend_from_slice(&[0u8; 8]); // sms
    rice_esc_nan.extend_from_slice(&[0x00u8, 0x7fu8]); // row 0 escape (8 zeros), rows 1..7 q=0 (7 ones)
    rice_esc_nan.push(255u8); // esc_exp = 255
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &rice_esc_nan),
        1,
        8,
        CAP
    )
    .is_err());

    // base = 254, row 0 has q=2 (bits 001 -> z=2 -> +1 -> exp=255!), rows 1..7 q=0 (seven 1s).
    // bits: 0,0,1, 1,1,1,1,1 | 1,1 -> 0b1111_1100 = 0xfc, 0b0000_0011 = 0x03.
    let mut rice_oob_hi = vec![6u8, 254u8];
    rice_oob_hi.extend_from_slice(&[0u8; 8]);
    rice_oob_hi.extend_from_slice(&[0xfcu8, 0x03u8]);
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &rice_oob_hi),
        1,
        8,
        CAP
    )
    .is_err());

    // base = 0, row 0 has q=1 (bits 01 -> z=1 -> -1 -> exp=-1!), rows 1..7 q=0 (seven 1s).
    // bits: 0,1, 1,1,1,1,1,1 | 1 -> 0xfe, 0x01.
    let mut rice_oob_lo = vec![6u8, 0u8];
    rice_oob_lo.extend_from_slice(&[0u8; 8]);
    rice_oob_lo.extend_from_slice(&[0xfeu8, 0x01u8]);
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &rice_oob_lo),
        1,
        8,
        CAP
    )
    .is_err());
}

#[test]
fn nc_obry_v2_reserved_tags_sparse_smuggling_window_rice_padding_and_ties_rejected() {
    // 1. All reserved block tags 17..=255 rejected fail-closed.
    for tag in 17..=255u8 {
        let f = wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &[tag, 0, 0, 0]);
        assert!(
            decode_obry_v2(&f, 1, 16, CAP).is_err(),
            "reserved tag {tag} accepted"
        );
    }

    // 2. SparsePlusZero guards:
    //    2a) nz == 0 rejected.
    let f_nz0 = wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &[10, 0x00, 126]); // tag=Sparse(ConstExp), bmp=0
    assert!(decode_obry_v2(&f_nz0, 1, 8, CAP).is_err());

    //    2b) nz == n rejected.
    let mut p_nzn = vec![10u8, 0xffu8, 126u8];
    p_nzn.extend_from_slice(&[1u8; 8]);
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &p_nzn),
        1,
        8,
        CAP
    )
    .is_err());

    //    2c) Nonzero trailing bitmap padding bit for ragged n=9 rejected.
    let mut sparse9 = vec![0x0000u16; 9];
    sparse9[0] = 0x3f80;
    sparse9[1] = 0x3f80;
    let valid_s9 = encode_obry_v2(&[sparse9], 9, CAP).unwrap();
    assert_eq!(valid_s9[16], 10); // SparsePlusZero(ConstExp)
    let mut bad_bmp_pad = valid_s9.clone();
    bad_bmp_pad[18] |= 0x02; // bit 9 (out of 0..8) in second bitmap byte
    assert!(decode_obry_v2(&bad_bmp_pad, 1, 9, CAP).is_err());

    //    2d) Canonical +0.0 (0x0000) smuggled inside SparsePlusZero nonzero stream rejected,
    //        while -0.0 (0x8000) IS preserved bit-for-bit!
    let mut neg_zero_sparse = vec![0x0000u16; 16];
    neg_zero_sparse[0] = 0x8000;
    neg_zero_sparse[5] = 0x8000;
    let valid_nzs = encode_obry_v2(&[neg_zero_sparse.clone()], 16, CAP).unwrap();
    assert_eq!(valid_nzs[16], 10); // SparsePlusZero(ConstExp(0))
    assert_eq!(
        decode_obry_v2(&valid_nzs, 1, 16, CAP).unwrap(),
        vec![neg_zero_sparse]
    );
    // Flip first nonzero sm from 0x80 (-0.0) to 0x00 (+0.0) -> MUST be rejected!
    let mut smuggled_plus_zero = valid_nzs.clone();
    smuggled_plus_zero[20] = 0x00; // byte 16=tag, 17..19=bmp(2B), 19=exp(0), 20=sm[0]
    assert!(decode_obry_v2(&smuggled_plus_zero, 1, 16, CAP).is_err());

    // 3. Window canonicality & padding guards:
    //    n = 15, exps = [125, 126, 127] repeated 5 times -> Dense(Window(low=2, e_min=125)).
    let win15: Vec<u16> = (0..15)
        .map(|i| join_bf16((i as u8).wrapping_mul(11), 125 + (i % 3) as u8))
        .collect();
    let f_win15 = encode_obry_v2(std::slice::from_ref(&win15), 15, CAP).unwrap();
    assert_eq!(f_win15[16], 3); // Dense(Window(low=2))
    assert_eq!(f_win15[17], 125);
    //    3a) Nonzero trailing padding bit in Window codes (15 * 2 = 30 bits -> top 2 bits of last code byte).
    let mut bad_win_pad = f_win15.clone();
    let last_code = bad_win_pad.len() - 1;
    bad_win_pad[last_code] |= 0x80;
    assert!(decode_obry_v2(&bad_win_pad, 1, 15, CAP).is_err());

    //    3b) In-window exponent smuggled as escape (set row 0 code=3 and append esc_exp=125).
    let mut win_smug_esc = f_win15.clone();
    win_smug_esc[16 + 2 + 15] |= 0x03; // row 0 code = 3 (escape)
    win_smug_esc.push(125u8); // esc_exp = 125, which IS inside [125, 128)!
    let new_len = (win_smug_esc.len() - 16) as u64;
    win_smug_esc[8..16].copy_from_slice(&new_len.to_le_bytes());
    assert!(decode_obry_v2(&win_smug_esc, 1, 15, CAP).is_err());

    //    3c) Non-canonical e_min tie-break loser: exps = [125, 126] repeated 8 times ->
    //        window [124,125,126] (e_min=124) and [125,126,127] (e_min=125) BOTH cover all 16!
    //        Smallest e_min = 124 MUST win, and valid-structure e_min = 125 MUST be rejected!
    let win_tie: Vec<u16> = (0..16)
        .map(|i| join_bf16((i as u8).wrapping_mul(7), 125 + (i & 1) as u8))
        .collect();
    let f_wtie = encode_obry_v2(&[win_tie], 16, CAP).unwrap();
    assert_eq!(f_wtie[16], 3); // Dense(Window(low=2))
    assert_eq!(f_wtie[17], 124); // smallest e_min wins!
    let mut bad_emin_tie = vec![3u8, 125u8];
    for i in 0..16u8 {
        bad_emin_tie.push(i.wrapping_mul(7));
    }
    // codes for [0, 1, 0, 1, ...] with low=2 -> each byte is 0b01_00_01_00 = 0x44.
    bad_emin_tie.extend_from_slice(&[0x44u8; 4]);
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &bad_emin_tie),
        1,
        16,
        CAP
    )
    .is_err());

    // 4. Escaped-Rice canonicality, pinned low=0 on escapes, & padding guards:
    //    Build a 65-word Rice(k=1) block (exact tag=7) with 1 escape at row 63.
    let mut rice65_exps = Vec::with_capacity(65);
    rice65_exps.extend_from_slice(&[126u8; 18]);
    rice65_exps.extend_from_slice(&[125u8; 17]);
    rice65_exps.extend_from_slice(&[127u8; 11]);
    rice65_exps.extend_from_slice(&[124u8; 8]);
    rice65_exps.extend_from_slice(&[128u8; 4]);
    rice65_exps.extend_from_slice(&[123u8; 3]);
    rice65_exps.extend_from_slice(&[129u8, 122, 90, 130]); // row 63 is escape 90!
    assert_eq!(rice65_exps.len(), 65);
    let rice65: Vec<u16> = rice65_exps
        .iter()
        .enumerate()
        .map(|(i, &e)| join_bf16((i as u8).wrapping_mul(17), e))
        .collect();
    let f_r65 = encode_obry_v2(&[rice65], 65, CAP).unwrap();
    assert_eq!(f_r65[16], 7, "expected Dense(Rice(k=1))");
    assert_eq!(f_r65[17], 126);
    let low_start = 16 + 2 + 65; // tag + base + 65 sm bytes
    let low_bytes = 65usize.div_ceil(8); // 9 bytes; 65 bits -> top 7 bits of byte 8 are padding!
                                         //    4a) Nonzero low bit on escaped row 63 (bit 7 of byte 7 of low_bytes) MUST be rejected!
    let mut bad_esc_low = f_r65.clone();
    bad_esc_low[low_start + 7] |= 0x80;
    assert!(decode_obry_v2(&bad_esc_low, 1, 65, CAP).is_err());

    //    4b) Nonzero trailing padding bit in low_bits (bit 1 of byte 8) MUST be rejected!
    let mut bad_low_pad = f_r65.clone();
    bad_low_pad[low_start + low_bytes - 1] |= 0x02;
    assert!(decode_obry_v2(&bad_low_pad, 1, 65, CAP).is_err());

    //    4c) Non-escaped exponent smuggled in esc_exps (replace esc_exp 90 with 126 -> q=0 < 8) rejected!
    let mut bad_esc_val = f_r65.clone();
    let last = bad_esc_val.len() - 1;
    assert_eq!(bad_esc_val[last], 90);
    bad_esc_val[last] = 126;
    assert!(decode_obry_v2(&bad_esc_val, 1, 65, CAP).is_err());

    //    4d) Nonzero unary trailing padding bit rejected (check via a known non-byte-aligned unary block).
    //        Build 15 words all with exp in {126 (5x), 127 (4x), 125 (3x), 128 (2x), 124 (1x)}:
    //        Verify Rice(k=1) or k=0 and flip unused high bit of final unary byte.
    let mut bad_unary_pad_tested = false;
    for n in 20..=36usize {
        let block: Vec<u16> = (0..n)
            .map(|i| {
                let exp = match i % 10 {
                    0..=3 => 126,
                    4..=6 => 127,
                    7..=8 => 125,
                    _ => 128,
                };
                join_bf16((i as u8).wrapping_mul(31), exp)
            })
            .collect();
        let f = encode_obry_v2(&[block], n, CAP).unwrap();
        if f[16] == 6 || f[16] == 7 {
            // No escapes in this block, so last byte of frame IS last unary byte!
            let mut mutated = f.clone();
            let last_b = mutated.len() - 1;
            if (mutated[last_b] & 0x80) == 0 {
                mutated[last_b] |= 0x80;
                assert!(decode_obry_v2(&mutated, 1, n, CAP).is_err());
                bad_unary_pad_tested = true;
                break;
            }
        }
    }
    assert!(bad_unary_pad_tested, "failed to construct unary pad test");

    //    4e) Mode-exponent tie-break loser in Rice rejected:
    //        Construct 64-word block where exp=126 and exp=127 tie for max count (both appear 20 times),
    //        and Rice(k=1, base=126) wins uniquely (26 B vs Window3 28 B vs Rice0 29 B).
    //        Re-encoding structurally valid Rice(k=1) with base=127 MUST be rejected!
    let mut tie_rice = Vec::with_capacity(64);
    for i in 0..20u8 {
        tie_rice.push(join_bf16(i, 126));
        tie_rice.push(join_bf16(i + 50, 127));
    }
    for i in 0..8u8 {
        tie_rice.push(join_bf16(i + 100, 125));
    }
    for i in 0..6u8 {
        tie_rice.push(join_bf16(i + 120, 128));
    }
    for i in 0..3u8 {
        tie_rice.push(join_bf16(i + 140, 124));
    }
    for i in 0..2u8 {
        tie_rice.push(join_bf16(i + 160, 129));
    }
    tie_rice.push(join_bf16(1, 123));
    tie_rice.push(join_bf16(2, 130));
    tie_rice.push(join_bf16(3, 122));
    tie_rice.push(join_bf16(4, 131));
    tie_rice.push(join_bf16(5, 90));
    let f_rtie = encode_obry_v2(&[tie_rice.clone()], 64, CAP).unwrap();
    assert_eq!(f_rtie[16], 7, "expected Rice(k=1) on mode-tie block");
    assert_eq!(f_rtie[17], 126, "smaller tied mode exponent 126 must win");
    // Construct valid-structure Rice(k=1) payload using base = 127 for the EXACT same `tie_rice`!
    let mut forged_base127 = vec![7u8, 127u8];
    for &w in &tie_rice {
        forged_base127.push((((w >> 8) & 0x80) | (w & 0x7f)) as u8);
    }
    let mut low_bytes_127 = [0u8; 8];
    let mut un_bits = Vec::<u8>::new();
    let mut esc_127 = Vec::<u8>::new();
    for (idx, &w) in tie_rice.iter().enumerate() {
        let exp = ((w >> 7) & 0xff) as i16;
        let d = exp - 127;
        let z = ((d as u16) << 1) ^ ((d >> 15) as u16);
        let q = z >> 1;
        if q < 8 {
            if (z & 1) != 0 {
                low_bytes_127[idx >> 3] |= 1u8 << (idx & 7);
            }
            un_bits.resize(un_bits.len() + usize::from(q), 0);
            un_bits.push(1);
        } else {
            un_bits.resize(un_bits.len() + 8, 0);
            esc_127.push(exp as u8);
        }
    }
    forged_base127.extend_from_slice(&low_bytes_127);
    let mut un_packed = vec![0u8; un_bits.len().div_ceil(8)];
    for (b_i, &bit) in un_bits.iter().enumerate() {
        if bit != 0 {
            un_packed[b_i >> 3] |= 1u8 << (b_i & 7);
        }
    }
    forged_base127.extend_from_slice(&un_packed);
    forged_base127.extend_from_slice(&esc_127);
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &forged_base127),
        1,
        64,
        CAP
    )
    .is_err());

    // 5. Cross-mode non-canonical substitution rejected:
    //    Valid-structure Dense(ConstExp(0)) for all-+0.0 block (instead of tag=0 AllPlusZero) rejected!
    let mut noncanon_const0 = vec![2u8, 0u8];
    noncanon_const0.extend_from_slice(&[0u8; 16]);
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &noncanon_const0),
        1,
        16,
        CAP
    )
    .is_err());

    //    Valid-structure Dense(Raw) for a ConstExp block (inside a multi-block frame that shortens
    //    overall) rejected!
    let mut noncanon_raw = vec![0u8, 1u8]; // block0=AllPlusZero(256), block1=Dense(Raw)(4)
    for _ in 0..4 {
        noncanon_raw.extend_from_slice(&0x3f80u16.to_le_bytes());
    }
    assert!(decode_obry_v2(
        &wrap_obry_frame(OBRY_PACKED_VERSION, [0; 3], &noncanon_raw),
        1,
        260,
        CAP
    )
    .is_err());
}

#[test]
fn nc_obry_v2_single_bit_mutation_bijection_sweep_on_real_llama_fixture() {
    // Load real Llama 3.1 8B layer-0 served BF16 outputs (4,096 words = 16 blocks).
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/measurements/llama31-8b-layer0-q/served-default.bf16");
    let raw = std::fs::read(&path).expect("real Llama 3.1 8B served-default.bf16 fixture");
    let words: Vec<u16> = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    assert_eq!(words.len(), 4096);

    let frame = encode_obry_v2(std::slice::from_ref(&words), 4096, CAP).unwrap();
    assert_eq!(frame[4], OBRY_PACKED_VERSION);
    assert!(
        frame.len() < 5600,
        "expected >= 31% compression on real Llama 8B Q outputs, got {} B",
        frame.len()
    );

    // Exhaustively flip every single bit in the first 350 bytes (header + block 0 across tag,
    // base, sm, low_bits, unary, and esc_exps) and verify STRICT BIJECTION:
    // every accepted mutation MUST decode to a DIFFERENT matrix whose canonical re-encoding is
    // BIT-FOR-BIT IDENTICAL to the mutated bytes (zero non-canonical accepts!).
    let mut flat = Vec::with_capacity(4096);
    let mut mutated = frame.clone();
    let mut rejected = 0usize;
    let mut accepted_distinct = 0usize;
    for byte_i in 0..350usize.min(frame.len()) {
        for bit in 0..8u8 {
            mutated[byte_i] ^= 1u8 << bit;
            match decode_obry_v2_into(&mutated, 1, 4096, CAP, &mut flat) {
                Err(_) => rejected += 1,
                Ok(()) => {
                    assert_ne!(
                        flat, words,
                        "non-canonical malleability at byte {byte_i} bit {bit}: decoded to identical matrix!"
                    );
                    let reenc = encode_obry_v2(&[flat.clone()], 4096, CAP).unwrap();
                    assert_eq!(
                        reenc, mutated,
                        "bijection violated at byte {byte_i} bit {bit}!"
                    );
                    accepted_distinct += 1;
                }
            }
            mutated[byte_i] ^= 1u8 << bit;
        }
    }
    assert!(
        rejected > 100,
        "expected header/metadata bit flips to reject"
    );
    assert!(
        accepted_distinct > 100,
        "expected sm payload bit flips to yield distinct valid matrices"
    );
}
