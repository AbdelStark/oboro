//! Mandatory constructive negative controls (`nc17_1`..`nc17_12`) for RFC-0015
//! succinct BF16 single-rounding proofs (`OBRY` v1 + `OBRS` v1 + `OBPO` v3).
//!
//! Every test constructs an explicit adversarial witness, proof, transcript ordering,
//! or wire forgery and asserts deterministic verifier rejection.

use oboro::core::{
    ArithmeticProfile, Ext16M31 as F, ObroHeader, RegimeFlags, Transcript512, WireError,
    WireLimits, M31, M31_PRIME,
};
use oboro::ir::native_fp::carry_collapse::{
    bf16_rounding_cell, build_carry_collapse_witness, build_eq_table_lsb, powers,
    prove_succinct_bf16_rounding, reject_table_pole, verify_succinct_bf16_rounding,
    CarryCollapseWitness, CarryRegime, CellBoundaryMode, ProductProof, PublicServedOutputOracle,
    SuccinctRoundingProof, MAX_LOOKUP_PARTITION_SIZE, RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};
use oboro::ir::IrError;
use oboro::public_bf16_projection::succinct::{decode_obrs_v1, decode_obry_v1, encode_obry_v1};
use oboro::{OboroError, VerifyError};

fn make_transcript(tag: &[u8]) -> Transcript512 {
    let mut tr = Transcript512::new(tag);
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header).unwrap();
    tr
}

fn eval_diagonals_vw(diags: &[Vec<i32>], r_idx: &[F], z: F) -> F {
    let eq = build_eq_table_lsb(r_idx);
    let max_len = diags.iter().map(Vec::len).max().unwrap_or(1);
    let zp = powers(z, max_len);
    let mut total = F::ZERO;
    for (i, row) in diags.iter().enumerate() {
        let mut poly = F::ZERO;
        for (&c, &zpow) in row.iter().zip(&zp) {
            if c != 0 {
                poly += zpow.scale_m31(M31::from_i64(i64::from(c)));
            }
        }
        total += eq[i] * poly;
    }
    total
}

fn prove_and_verify_raw(
    witness: &CarryCollapseWitness,
    oracle: &PublicServedOutputOracle,
    diags: &[Vec<i32>],
    tag: &[u8],
) -> Result<(F, SuccinctRoundingProof), IrError> {
    let mut pt = make_transcript(tag);
    let (v_w, proof, _) =
        prove_succinct_bf16_rounding(&mut pt, witness, oracle, [0x42; 64], |r, z| {
            Ok(eval_diagonals_vw(diags, r, z))
        })?;
    let mut vt = make_transcript(tag);
    verify_succinct_bf16_rounding(&mut vt, &proof, oracle, v_w)?;
    Ok((v_w, proof))
}

fn build_oracle(
    served: &[u16],
    e0s: &[i32],
    k_width: usize,
    s_ps: &[usize],
    u_limbs: usize,
    carry_depth: usize,
) -> PublicServedOutputOracle {
    PublicServedOutputOracle::from_served_words(served, e0s, k_width, s_ps, u_limbs, carry_depth)
        .unwrap()
}

/// Forged prover that still computes a full `SuccinctRoundingProof` even when `witness`
/// violates range bounds (used to test that the VERIFIER rejects out-of-range cells
/// even when every algebraic carry equation holds modulo `M31`).
fn prove_forged_witness_and_verify(
    forged_witness: &CarryCollapseWitness,
    oracle: &PublicServedOutputOracle,
    diags: &[Vec<i32>],
    tag: &[u8],
) -> Result<(), IrError> {
    let mut pt = make_transcript(tag);
    let (v_w, proof, _) =
        prove_succinct_bf16_rounding(&mut pt, forged_witness, oracle, [0x55; 64], |r, z| {
            Ok(eval_diagonals_vw(diags, r, z))
        })?;
    let mut vt = make_transcript(tag);
    verify_succinct_bf16_rounding(&mut vt, &proof, oracle, v_w).map(|_| ())
}

#[test]
fn nc17_1_midpoint_tie_flip_rejected() {
    // Grid e0 = -9, S_p = 2 -> exact value C = 514 * 2^-9 = 1 + 2^-8 (midpoint between 0x3f80 & 0x3f81).
    // 514 = 2 + 4 * 128 -> diagonals [2, 4].
    // At e0 = -9 (<= grid_exp = -9), 0x3f81 is strictly OpenOpen (514, 518) with m_top = 4, u_top = 0.
    let diags_even_tie = vec![vec![2, 4], vec![0, 0]];
    let e0s = vec![-9, -9];
    let s_ps = vec![2, 2];

    // Honest R_CR(1 + 2^-8) = 0x3f80 (ties-to-even -> ClosedClosed upper midpoint aux = 1).
    let honest_served = vec![0x3f80u16, 0x0000];
    let honest_wit =
        build_carry_collapse_witness(&diags_even_tie, &e0s, 2, &honest_served, false).unwrap();
    let honest_oracle = build_oracle(
        &honest_served,
        &e0s,
        2,
        &s_ps,
        honest_wit.u_limbs,
        honest_wit.carry_depth,
    );
    prove_and_verify_raw(
        &honest_wit,
        &honest_oracle,
        &diags_even_tie,
        b"nc17-1-honest",
    )
    .unwrap();

    // Forgery A: Claim odd neighbor 0x3f81 (OpenOpen) on exact midpoint 1 + 2^-8 (Delta == 0).
    let forged_served_a = vec![0x3f81u16, 0x0000];
    assert!(
        build_carry_collapse_witness(&diags_even_tie, &e0s, 2, &forged_served_a, false).is_err()
    );
    // Forge a witness manually with d_top = 0, d = 0, q = [0], aux = 1; algebraic OpenOpen
    // constraint `aux * S_low - 1 == 0` cannot be satisfied when S_low == 0.
    let mut forged_wit_a = honest_wit.clone();
    let cell_a = bf16_rounding_cell(0x3f81, -9, 2, 2).unwrap();
    assert_eq!(cell_a.mode, CellBoundaryMode::OpenOpen);
    forged_wit_a.cells[0] = cell_a;
    forged_wit_a.d_top[0] = M31::ZERO;
    forged_wit_a.aux[0] = M31::ONE;
    for col in &mut forged_wit_a.d_limbs {
        col[0] = M31::ZERO;
    }
    for col in &mut forged_wit_a.q_lo {
        col[0] = M31::new(32_768);
    }
    let oracle_a = build_oracle(
        &forged_served_a,
        &e0s,
        2,
        &s_ps,
        forged_wit_a.u_limbs,
        forged_wit_a.carry_depth,
    );
    assert!(prove_forged_witness_and_verify(
        &forged_wit_a,
        &oracle_a,
        &diags_even_tie,
        b"nc17-1-forge-a"
    )
    .is_err());

    // Exact midpoint 1 + 3*2^-8 = 518 * 2^-9 -> diagonals [6, 4]. Honest R_CR = 0x3f82 (even).
    let diags_odd_tie = vec![vec![6, 4], vec![0, 0]];
    let honest_served_b = vec![0x3f82u16, 0x0000];
    let honest_wit_b =
        build_carry_collapse_witness(&diags_odd_tie, &e0s, 2, &honest_served_b, false).unwrap();
    let honest_oracle_b = build_oracle(
        &honest_served_b,
        &e0s,
        2,
        &s_ps,
        honest_wit_b.u_limbs,
        honest_wit_b.carry_depth,
    );
    prove_and_verify_raw(
        &honest_wit_b,
        &honest_oracle_b,
        &diags_odd_tie,
        b"nc17-1-honest-b",
    )
    .unwrap();

    // Forgery B: Claim odd neighbor 0x3f81 (OpenOpen) on upper midpoint 1 + 3*2^-8 (Delta = M_top = 4).
    // Even if a forged witness sets d_top = 4 (= M_top) and aux = inv(4) so carry + OpenOpen
    // identities pass the unified sumcheck, virtual g_top = (M_top - 1) - d_top = p - 1 fails range_16!
    let forged_served_b = vec![0x3f81u16, 0x0000];
    assert!(
        build_carry_collapse_witness(&diags_odd_tie, &e0s, 2, &forged_served_b, false).is_err()
    );
    let mut forged_wit_b = honest_wit_b.clone();
    forged_wit_b.cells[0] = cell_a; // 0x3f81: L_base = 514 = [2, 4], m_top = 4, u_top = 0, OpenOpen
    forged_wit_b.d_top[0] = M31::new(cell_a.m_top); // d_top = 4 -> C - L - d_top = 518 - 514 - 4 = 0!
    forged_wit_b.aux[0] = M31::new(cell_a.m_top).inv().unwrap(); // aux * d_top == 1!
    for col in &mut forged_wit_b.q_lo {
        col[0] = M31::new(32_768);
    }
    let oracle_b = build_oracle(
        &forged_served_b,
        &e0s,
        2,
        &s_ps,
        forged_wit_b.u_limbs,
        forged_wit_b.carry_depth,
    );
    // Unified sumcheck PASSES on forged_wit_b, proving that ONLY the verifier's range_16 GKR catches g_top = -1!
    let err = prove_forged_witness_and_verify(
        &forged_wit_b,
        &oracle_b,
        &diags_odd_tie,
        b"nc17-1-forge-b",
    )
    .unwrap_err();
    assert!(
        matches!(err, IrError::InvalidLookup { .. }),
        "expected InvalidLookup rejecting g_top = -1, got {err:?}"
    );
}

#[test]
fn nc17_2_sticky_bit_midpoint_forge_rejected() {
    // e0 = -266: 1 + 2^-8 + 2^-266.
    // 257 * 2^258 + 1 in base 128: 258 = 36*7 + 6 -> 257*64 = 16448 = 64 + 0*128 + 1*128^2 -> s=36:64, s=38:1.
    // Plus sticky +1 at s=0!
    let mut row_sticky = vec![0i32; 39];
    row_sticky[0] = 1;
    row_sticky[36] = 64;
    row_sticky[38] = 1;
    let diags = vec![row_sticky, vec![0i32; 39]];
    let e0s = vec![-266, -266];
    let s_ps = vec![39, 39];

    // Honest R_CR(1 + 2^-8 + 2^-266) = 0x3f81.
    let honest_served = vec![0x3f81u16, 0x0000];
    let honest_wit = build_carry_collapse_witness(&diags, &e0s, 4, &honest_served, false).unwrap();
    let honest_oracle = build_oracle(
        &honest_served,
        &e0s,
        4,
        &s_ps,
        honest_wit.u_limbs,
        honest_wit.carry_depth,
    );
    prove_and_verify_raw(&honest_wit, &honest_oracle, &diags, b"nc17-2-honest").unwrap();

    // Forgery: Claim even neighbor 0x3f80 with aux = 1 and d_0 = 1 (trying to sneak the sticky bit
    // alongside the upper-midpoint switch aux = 1 on ClosedClosed).
    let forged_served = vec![0x3f80u16, 0x0000];
    assert!(build_carry_collapse_witness(&diags, &e0s, 4, &forged_served, false).is_err());

    let mut forged_wit = honest_wit.clone();
    let cell_even = bf16_rounding_cell(0x3f80, -266, 4, 39).unwrap();
    assert_eq!(cell_even.mode, CellBoundaryMode::ClosedClosed);
    forged_wit.cells[0] = cell_even;
    for col in &mut forged_wit.d_limbs {
        col[0] = M31::ZERO;
    }
    forged_wit.d_limbs[0][0] = M31::ONE; // sneak sticky +1 into d_0
    forged_wit.d_top[0] = M31::ZERO;
    forged_wit.aux[0] = M31::ONE; // claim upper midpoint at the same time!
    let oracle_forged = build_oracle(
        &forged_served,
        &e0s,
        4,
        &s_ps,
        forged_wit.u_limbs,
        forged_wit.carry_depth,
    );
    assert!(
        prove_forged_witness_and_verify(&forged_wit, &oracle_forged, &diags, b"nc17-2-forge")
            .is_err()
    );
}

#[test]
fn nc17_3_signed_zero_swap_rejected() {
    // Case A: Exact 0 at e0 = -266 -> honest +0 (0x0000), forged -0 (0x8000) rejected.
    let diags_zero = vec![vec![0i32; 2], vec![0i32; 2]];
    let e0s = vec![-266, -266];
    let wit_pos0 =
        build_carry_collapse_witness(&diags_zero, &e0s, 2, &[0x0000, 0x0000], false).unwrap();
    let oracle_pos0 = build_oracle(
        &[0x0000, 0x0000],
        &e0s,
        2,
        &[2, 2],
        wit_pos0.u_limbs,
        wit_pos0.carry_depth,
    );
    prove_and_verify_raw(&wit_pos0, &oracle_pos0, &diags_zero, b"nc17-3-pos0").unwrap();
    assert!(build_carry_collapse_witness(&diags_zero, &e0s, 2, &[0x8000, 0x0000], false).is_err());

    // Case B: Exact -2^-266 -> honest -0 (0x8000), forged +0 (0x0000) rejected.
    let diags_neg = vec![vec![-1i32, 0], vec![0i32, 0]];
    let wit_neg0 =
        build_carry_collapse_witness(&diags_neg, &e0s, 2, &[0x8000, 0x0000], false).unwrap();
    let oracle_neg0 = build_oracle(
        &[0x8000, 0x0000],
        &e0s,
        2,
        &[2, 2],
        wit_neg0.u_limbs,
        wit_neg0.carry_depth,
    );
    prove_and_verify_raw(&wit_neg0, &oracle_neg0, &diags_neg, b"nc17-3-neg0").unwrap();
    assert!(build_carry_collapse_witness(&diags_neg, &e0s, 2, &[0x0000, 0x0000], false).is_err());

    // Case C: Clamped S_p = 1 regression (e0 = -175, K = 16_384, S_p = 1).
    let diags_clamp_neg = vec![vec![-1i32], vec![0i32]];
    let e0s_clamp = vec![-175, -175];
    let wit_clamp = build_carry_collapse_witness(
        &diags_clamp_neg,
        &e0s_clamp,
        16_384,
        &[0x8000, 0x0000],
        false,
    )
    .unwrap();
    let oracle_clamp = build_oracle(
        &[0x8000, 0x0000],
        &e0s_clamp,
        16_384,
        &[1, 1],
        wit_clamp.u_limbs,
        wit_clamp.carry_depth,
    );
    prove_and_verify_raw(&wit_clamp, &oracle_clamp, &diags_clamp_neg, b"nc17-3-clamp").unwrap();
    assert!(build_carry_collapse_witness(
        &[vec![0i32], vec![0i32]],
        &e0s_clamp,
        16_384,
        &[0x8000, 0x0000],
        false,
    )
    .is_err());
    assert!(build_carry_collapse_witness(
        &diags_clamp_neg,
        &e0s_clamp,
        16_384,
        &[0x0000, 0x0000],
        false,
    )
    .is_err());

    // Case D: Coarse grid e0 = -133 where -0 is impossible (2^-133 > 2^-134).
    assert!(bf16_rounding_cell(0x8000, -133, 2, 2).is_err());
}

#[test]
fn nc17_4_overflow_boundary_and_nonfinite_rejected() {
    // At e0 = 119: max finite 0x7f7f = 255*2^120 = 510*2^119.
    // Rounding cell for 0x7f7f is ClosedOpen [509*2^119, 511*2^119):
    // C = 510 (= 126 + 3*128) is valid; C = 511 (= 127 + 3*128) overflows to +Inf!
    let diags_ok = vec![vec![126, 3], vec![0, 0]];
    let diags_ovf = vec![vec![127, 3], vec![0, 0]];
    let e0s = vec![119, 119];
    let s_ps = vec![2, 2];

    let wit_ok =
        build_carry_collapse_witness(&diags_ok, &e0s, 2, &[0x7f7f, 0x0000], false).unwrap();
    let oracle_ok = build_oracle(
        &[0x7f7f, 0x0000],
        &e0s,
        2,
        &s_ps,
        wit_ok.u_limbs,
        wit_ok.carry_depth,
    );
    prove_and_verify_raw(&wit_ok, &oracle_ok, &diags_ok, b"nc17-4-ok").unwrap();

    // Overflow value 511*2^119 cannot be claimed as 0x7f7f!
    assert!(build_carry_collapse_witness(&diags_ovf, &e0s, 2, &[0x7f7f, 0x0000], false).is_err());

    // Forge witness at overflow: try setting d_top = M_top (= 2) on ClosedOpen cell 0x7f7f.
    // Unified carry-collapse passes, ONLY verifier range_16 rejects g_top = -1!
    let mut forged_wit = wit_ok.clone();
    let cell_max = bf16_rounding_cell(0x7f7f, 119, 2, 2).unwrap();
    assert_eq!(cell_max.mode, CellBoundaryMode::ClosedOpen);
    forged_wit.d_top[0] = M31::new(cell_max.m_top);
    let err =
        prove_forged_witness_and_verify(&forged_wit, &oracle_ok, &diags_ovf, b"nc17-4-forge-dtop")
            .unwrap_err();
    assert!(matches!(err, IrError::InvalidLookup { .. }));

    // Also try setting aux = 1 on ClosedOpen cell -> rejected by H_co * aux == 0!
    let mut forged_wit_aux = wit_ok.clone();
    forged_wit_aux.d_top[0] = M31::ZERO;
    forged_wit_aux.aux[0] = M31::ONE;
    assert!(prove_forged_witness_and_verify(
        &forged_wit_aux,
        &oracle_ok,
        &diags_ovf,
        b"nc17-4-forge-aux"
    )
    .is_err());

    // Non-finite BF16 words (+Inf, -Inf, qNaN, sNaN) rejected everywhere.
    for non_finite in [0x7f80u16, 0xff80, 0x7fc0, 0x7f81, 0xffff] {
        assert!(bf16_rounding_cell(non_finite, 0, 2, 2).is_err());
        assert!(encode_obry_v1(&[vec![non_finite]], 1, 1024).is_err());
        let mut raw = b"OBRY".to_vec();
        raw.extend([1, 0, 0, 0]);
        raw.extend(2u64.to_le_bytes());
        raw.extend(non_finite.to_le_bytes());
        assert!(decode_obry_v1(&raw, 1, 1, 1024).is_err());
    }
}

#[test]
fn nc17_5_carry_plus_p_modular_alias_rejected() {
    // R1 `+p` modular aliasing attack: over M31 (p = 2^31 - 1), `128 * 2^24 == 2^31 == 1 (mod p)`.
    // Construct contractions C = [1, -16_777_216, 0] (not zero in Z!) and claim Y = +0 (L = 0).
    // Setting q_0 = 2^24 = 16_777_216, q_1 = 0 satisfies EVERY carry-collapse identity mod p:
    //   s = 0: C_0 - L_0 - d_0 - 128*q_0 = 1 - 2^31 == 0 (mod p)
    //   s = 1: C_1 - L_1 + q_0 - 128*q_1 = -2^24 + 2^24 == 0 (mod p)
    //   s = 2: C_2 - L_2 + q_1 = 0
    // Test in BOTH Narrow16 and Wide23: unified sumcheck passes, ONLY verifier Q49-1r GKR rejects!
    let q0_alias = 1u32 << 24; // 16_777_216
    let forged_diags = vec![vec![1, -(q0_alias as i32), 0], vec![0, 0, 0]];
    let e0s = vec![0, 0];
    let s_ps = vec![3, 3];

    // Narrow16 forgery: q_lo[0][0] = 2^24 + 32_768 (outside [0, 65_535]).
    let base_n16 = build_carry_collapse_witness(
        &[vec![0, 0, 0], vec![0, 0, 0]],
        &e0s,
        2,
        &[0x0000, 0x0000],
        false,
    )
    .unwrap();
    let mut forged_n16 = base_n16.clone();
    forged_n16.q_lo[0][0] = M31::new(q0_alias + 32_768);
    let oracle_n16 = build_oracle(
        &[0x0000, 0x0000],
        &e0s,
        2,
        &s_ps,
        forged_n16.u_limbs,
        forged_n16.carry_depth,
    );
    let err_n16 = prove_forged_witness_and_verify(
        &forged_n16,
        &oracle_n16,
        &forged_diags,
        b"nc17-5-n16-alias",
    )
    .unwrap_err();
    assert!(
        matches!(err_n16, IrError::InvalidLookup { .. }),
        "expected range_16 InvalidLookup for Narrow16 +p alias, got {err_n16:?}"
    );

    // Wide23 forgery: q_0 + 2^22 = 2^24 + 2^22 = 65_536 * (256 + 64) -> q_lo = 0, q_hi = 320!
    // Notice q_lo = 0 IS in range_16, and q_hi = 320 IS in range_14, ONLY virtual `127 - q_hi = p - 193`
    // is outside range_14!!
    let base_w23 = build_carry_collapse_witness(
        &[vec![0, 0, 0], vec![0, 0, 0]],
        &e0s,
        2,
        &[0x0000, 0x0000],
        true,
    )
    .unwrap();
    assert_eq!(base_w23.regime, CarryRegime::Wide23);
    let mut forged_w23 = base_w23.clone();
    forged_w23.q_lo[0][0] = M31::ZERO;
    forged_w23.q_hi[0][0] = M31::new(320);
    let oracle_w23 = build_oracle(
        &[0x0000, 0x0000],
        &e0s,
        2,
        &s_ps,
        forged_w23.u_limbs,
        forged_w23.carry_depth,
    );
    let err_w23 = prove_forged_witness_and_verify(
        &forged_w23,
        &oracle_w23,
        &forged_diags,
        b"nc17-5-w23-alias",
    )
    .unwrap_err();
    assert!(
        matches!(err_w23, IrError::InvalidLookup { .. }),
        "expected range_14 InvalidLookup for Wide23 +p alias, got {err_w23:?}"
    );
}

#[test]
fn nc17_6_d_top_overflow_and_unused_du_midpoint_forge_rejected() {
    // Sub-attack B: Unused residual limb forgery (`d[u_top] = 1` with `aux = 1` on OpenOpen exact
    // lower midpoint). Row 0 has u_top = 0 (OpenOpen 0x3f81 at e0 = -9, exact lower midpoint 1 + 2^-8),
    // while Row 1 has u_top = 1 (0x4700 = 32768 = 2^15 at e0 = -9 -> sh = 15 -> u_top = 1, u_limbs = 1).
    // If H_{>=u} zero-pinning were missing, setting d[0] = 1 (which is >= u_top = 0) would let
    // aux = 1 satisfy `aux * (d_top + sum_u d_u) == 1` even though true Delta == 0!
    // Row 0: 514 * 2^-9 = [2, 4, 0, 0, 0]; Row 1: 32768 * 2^9 = 2^24 = 8 * 128^3 -> [0, 0, 0, 8, 0].
    let diags = vec![vec![2, 4, 0, 0, 0], vec![0, 0, 0, 8, 0]];
    let e0s = vec![-9, -9];
    let s_ps = vec![5, 5];

    // Honest outputs: row 0 = 0x3f80 (even), row 1 = 0x4700 (32768).
    let honest_wit =
        build_carry_collapse_witness(&diags, &e0s, 4, &[0x3f80, 0x4700], false).unwrap();
    assert!(honest_wit.u_limbs >= 1, "row 1 must force u_limbs >= 1");

    // Forge row 0 as OpenOpen 0x3f81 (u_top = 0) with unused limb d_0 = 1 and aux = 1.
    let cell_oo = bf16_rounding_cell(0x3f81, -9, 4, 5).unwrap();
    assert_eq!(cell_oo.u_top, 0);
    assert_eq!(cell_oo.mode, CellBoundaryMode::OpenOpen);
    let mut forged_wit = honest_wit.clone();
    forged_wit.cells[0] = cell_oo;
    forged_wit.d_top[0] = M31::ZERO;
    forged_wit.d_limbs[0][0] = M31::ONE; // unused limb u = 0 >= u_top = 0!
    forged_wit.aux[0] = M31::ONE;
    for col in &mut forged_wit.q_lo {
        col[0] = M31::new(32_768);
    }
    let oracle_forged = build_oracle(
        &[0x3f81, 0x4700],
        &e0s,
        4,
        &s_ps,
        forged_wit.u_limbs,
        forged_wit.carry_depth,
    );
    assert!(prove_forged_witness_and_verify(
        &forged_wit,
        &oracle_forged,
        &diags,
        b"nc17-6-unused-du"
    )
    .is_err());

    // Also verify that mutating unified_rounds[0] on a valid proof to spoof the initial sum
    // is rejected deterministically by the verifier!
    let honest_oracle = build_oracle(
        &[0x3f80, 0x4700],
        &e0s,
        4,
        &s_ps,
        honest_wit.u_limbs,
        honest_wit.carry_depth,
    );
    let (v_w, mut valid_proof) =
        prove_and_verify_raw(&honest_wit, &honest_oracle, &diags, b"nc17-6-honest").unwrap();
    valid_proof.unified_rounds[0][0] += F::ONE;
    valid_proof.unified_rounds[0][1] -= F::ONE; // preserves round0 g(0)+g(1) == V_W - V_L!
    let mut vt = make_transcript(b"nc17-6-honest");
    assert!(verify_succinct_bf16_rounding(&mut vt, &valid_proof, &honest_oracle, v_w).is_err());
}

#[test]
fn nc17_7_power_of_two_half_step_lower_boundary_rejected() {
    // 1.0 (0x3f80) is a power of two: lower half-step is 2^-9, upper half-step is 2^-8,
    // total width = 3 * 2^-9 -> at e0 = -23, W_raw = 3 * 2^14? No, at e0 = -22, W_raw = 3 * 2^13 = 24_576!
    let cell_max_mtop = bf16_rounding_cell(0x3f80, -22, 4, 4).unwrap();
    assert_eq!(cell_max_mtop.m_top, 24_576);
    assert_eq!(cell_max_mtop.u_top, 0);
    assert_eq!(cell_max_mtop.mode, CellBoundaryMode::ClosedClosed);

    // At e0 = -9: 1 - 2^-9 = 511 * 2^-9 -> exact lower boundary of 0x3f80 ([127, 3]).
    let diags_lo_exact = vec![vec![127, 3], vec![0, 0]];
    let e0s = vec![-9, -9];
    let s_ps = vec![2, 2];
    let wit_ok =
        build_carry_collapse_witness(&diags_lo_exact, &e0s, 2, &[0x3f80, 0x0000], false).unwrap();
    let oracle_ok = build_oracle(
        &[0x3f80, 0x0000],
        &e0s,
        2,
        &s_ps,
        wit_ok.u_limbs,
        wit_ok.carry_depth,
    );
    prove_and_verify_raw(&wit_ok, &oracle_ok, &diags_lo_exact, b"nc17-7-lo-exact").unwrap();

    // 1 - 2^-9 - 2^-9 = 510 * 2^-9 -> strictly below lower boundary (must round to 0x3f7f, NOT 0x3f80!).
    let diags_lo_below = vec![vec![126, 3], vec![0, 0]];
    assert!(
        build_carry_collapse_witness(&diags_lo_below, &e0s, 2, &[0x3f80, 0x0000], false).is_err()
    );

    // Exact 1 - 2^-9 - 2^-266 (1 sticky ULP below lower boundary at e0 = -266 -> must round to 0x3f7f).
    // 511 * 2^257 - 1 in base 128: 511*2^257 = (511 * 32) * 128^36 = 16352 * 128^36
    // = (96 + 127*128) * 128^36. Subtracting 1 at s=0 gives [-1, 0.., 96 at s=36, 127 at s=37].
    let mut row_below = vec![0i32; 38];
    row_below[0] = -1;
    row_below[36] = 96;
    row_below[37] = 127;
    let diags_sticky_below = vec![row_below, vec![0i32; 38]];
    let e0s_fine = vec![-266, -266];
    let s_ps_fine = vec![38, 38];
    let wit_3f7f =
        build_carry_collapse_witness(&diags_sticky_below, &e0s_fine, 4, &[0x3f7f, 0x0000], false)
            .unwrap();
    let oracle_3f7f = build_oracle(
        &[0x3f7f, 0x0000],
        &e0s_fine,
        4,
        &s_ps_fine,
        wit_3f7f.u_limbs,
        wit_3f7f.carry_depth,
    );
    prove_and_verify_raw(&wit_3f7f, &oracle_3f7f, &diags_sticky_below, b"nc17-7-3f7f").unwrap();
    assert!(build_carry_collapse_witness(
        &diags_sticky_below,
        &e0s_fine,
        4,
        &[0x3f80, 0x0000],
        false,
    )
    .is_err());
}

#[test]
fn nc17_8_nonzero_final_carry_and_truncated_l_base_rejected() {
    // Nonzero final carry q_{M-1}: shift top contraction by +128 while claiming Y = +0.
    let diags_bad_top = vec![vec![0, 128], vec![0, 0]];
    let e0s = vec![0, 0];
    assert!(
        build_carry_collapse_witness(&diags_bad_top, &e0s, 2, &[0x0000, 0x0000], false).is_err()
    );

    // Even if a forged witness keeps valid carries q_0 = 0, V_W differs from the witness sumcheck
    // because q_{M-1} is fixed to 0!
    let base_wit =
        build_carry_collapse_witness(&[vec![0, 0], vec![0, 0]], &e0s, 2, &[0x0000, 0x0000], false)
            .unwrap();
    let oracle = build_oracle(
        &[0x0000, 0x0000],
        &e0s,
        2,
        &[2, 2],
        base_wit.u_limbs,
        base_wit.carry_depth,
    );
    assert!(prove_forged_witness_and_verify(
        &base_wit,
        &oracle,
        &diags_bad_top,
        b"nc17-8-nonzero-qtop"
    )
    .is_err());

    // Truncated L_base / insufficient carry_depth rejected fail-closed by PublicServedOutputOracle.
    // 0x4681 = 16_512 -> L_base = 16_448 = 64 + 0*128 + 1*128^2 at e0 = 0 -> touches s = 2!
    assert!(PublicServedOutputOracle::from_served_words(&[0x4681], &[0], 2, &[3], 1, 2,).is_err());
}

#[test]
fn nc17_9_pre_absorption_transcript_order_rejected() {
    let diags = vec![vec![1, 2], vec![0, 0]];
    let e0s = vec![-8, -8];
    let s_ps = vec![2, 2];
    let served = vec![0x3f80u16, 0x0000];
    let wit = build_carry_collapse_witness(&diags, &e0s, 2, &served, false).unwrap();
    let oracle = build_oracle(&served, &e0s, 2, &s_ps, wit.u_limbs, wit.carry_depth);
    let (v_w, proof) = prove_and_verify_raw(&wit, &oracle, &diags, b"nc17-9-base").unwrap();

    // (a) Transcript512 enforces begin_lookup_phase strictly before squeeze_lookup_challenge.
    let mut bad_tr = make_transcript(b"nc17-9-pre-mu");
    assert!(bad_tr
        .squeeze_lookup_challenge::<F>(b"rfc0015-alpha-16")
        .is_err());

    // (b) Verifier with a different served-output / context absorption before rounding fails.
    let mut shifted_tr = make_transcript(b"nc17-9-base");
    shifted_tr
        .absorb_digest(b"extra-tampered-hy", &[0x99; 64])
        .unwrap();
    assert!(verify_succinct_bf16_rounding(&mut shifted_tr, &proof, &oracle, v_w).is_err());

    // (c) Mutating V_W shifts (tau, rho) and fails verification even if unified_rounds weren't touched.
    let mut vt_vw = make_transcript(b"nc17-9-base");
    assert!(verify_succinct_bf16_rounding(&mut vt_vw, &proof, &oracle, v_w + F::ONE).is_err());

    // (d) Mutating wit_root in proof shifts all subsequent challenges -> fails verification.
    let mut bad_root_proof = proof.clone();
    bad_root_proof.wit_root[0] ^= 1;
    let mut vt_root = make_transcript(b"nc17-9-base");
    assert!(verify_succinct_bf16_rounding(&mut vt_root, &bad_root_proof, &oracle, v_w).is_err());
}

#[test]
fn nc17_10_multiplicity_wrap_and_pole_collision_rejected() {
    let diags = vec![vec![1, 2], vec![0, 0]];
    let e0s = vec![-8, -8];
    let s_ps = vec![2, 2];
    let served = vec![0x3f80u16, 0x0000];
    let wit = build_carry_collapse_witness(&diags, &e0s, 2, &served, false).unwrap();
    let oracle = build_oracle(&served, &e0s, 2, &s_ps, wit.u_limbs, wit.carry_depth);
    let (v_w, proof) = prove_and_verify_raw(&wit, &oracle, &diags, b"nc17-10-base").unwrap();

    // (a) Sum-preserving +1/-1 multiplicity tamper rejected via mu_stack_root & fraction sum.
    let mut bad_mu = proof.clone();
    if bad_mu.mu_16_sparse.len() >= 2 {
        bad_mu.mu_16_sparse[0].1 += 1;
        bad_mu.mu_16_sparse[1].1 = bad_mu.mu_16_sparse[1].1.saturating_sub(1);
    } else {
        bad_mu.mu_16_sparse[0].1 += 1;
    }
    let mut vt = make_transcript(b"nc17-10-base");
    assert!(verify_succinct_bf16_rounding(&mut vt, &bad_mu, &oracle, v_w).is_err());

    // (b) Unsorted or duplicate sparse multiplicity key rejected fail-closed.
    let mut dup_mu = proof.clone();
    let key = dup_mu.mu_16_sparse[0].0;
    dup_mu.mu_16_sparse[0].1 -= 1;
    dup_mu.mu_16_sparse.push((key, 1));
    let mut vt_dup = make_transcript(b"nc17-10-base");
    assert!(verify_succinct_bf16_rounding(&mut vt_dup, &dup_mu, &oracle, v_w).is_err());

    // (c) Explicit pole rejection (never resamples) for every boundary pole of range_16 and range_14.
    assert!(reject_table_pole(F::from_m31(M31::ZERO), RANGE16_TABLE_LEN).is_err());
    assert!(reject_table_pole(F::from_m31(M31::new(65_535)), RANGE16_TABLE_LEN).is_err());
    assert!(reject_table_pole(F::from_m31(M31::new(65_536)), RANGE16_TABLE_LEN).is_ok());
    assert!(reject_table_pole(F::from_m31(M31::new(16_383)), RANGE14_TABLE_LEN).is_err());
    assert!(reject_table_pole(F::from_m31(M31::new(16_384)), RANGE14_TABLE_LEN).is_ok());

    // (d) Partition cap MAX_LOOKUP_PARTITION_SIZE = 2^27 enforced fail-closed in wire decoder.
    let mut fake_obrs = b"OBRS".to_vec();
    fake_obrs.extend([1, 0, 0, 0]);
    let mut payload = vec![0x01u8, 2, 0, 0]; // Narrow16, depth=2, u_limbs=0, flags=0
    payload.extend(((MAX_LOOKUP_PARTITION_SIZE + 1) as u32).to_le_bytes()); // live_rows > 2^27
    payload.extend(2u32.to_le_bytes());
    fake_obrs.extend((payload.len() as u64).to_le_bytes());
    fake_obrs.extend(&payload);
    assert!(decode_obrs_v1(&fake_obrs, &WireLimits::default()).is_err());
}

#[test]
fn nc17_12_wire_header_and_stage_a_zk_flag_rejected_verifier_only() {
    let limits = WireLimits::default();
    // Non-zero reserved bytes in OBRY header rejected with NonZeroReservedByte.
    let valid_obry = encode_obry_v1(&[vec![0x3f80, 0x0000]], 2, 1024).unwrap();
    assert_eq!(
        decode_obry_v1(&valid_obry, 1, 2, 1024).unwrap(),
        vec![vec![0x3f80, 0x0000]]
    );
    for byte_idx in [5usize, 6, 7] {
        let mut bad = valid_obry.clone();
        bad[byte_idx] = 0x01;
        let err = decode_obry_v1(&bad, 1, 2, 1024).unwrap_err();
        assert!(
            matches!(
                err,
                OboroError::Wire(WireError::NonZeroReservedByte { byte: 1 })
                    | OboroError::Verify(VerifyError::Wire(WireError::NonZeroReservedByte {
                        byte: 1
                    }))
            ),
            "expected NonZeroReservedByte, got {err:?}"
        );
    }
    // Trailing byte on OBRY rejected.
    let mut trailing = valid_obry.clone();
    trailing.push(0x00);
    assert!(decode_obry_v1(&trailing, 1, 2, 1024).is_err());

    // Stage A OBRS frame with RegimeFlags::ZK_TV0 set MUST return ConfidentialProfileUnavailable.
    let mut obrs_zk = b"OBRS".to_vec();
    obrs_zk.extend([1, 0, 0, 0]);
    let mut payload = vec![0x01u8, 2, 0, RegimeFlags::ZK_TV0];
    payload.extend(2u32.to_le_bytes());
    payload.extend(2u32.to_le_bytes());
    obrs_zk.extend((payload.len() as u64).to_le_bytes());
    obrs_zk.extend(&payload);
    let err_zk = decode_obrs_v1(&obrs_zk, &limits).unwrap_err();
    assert!(
        matches!(
            err_zk,
            OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
        ),
        "expected ConfidentialProfileUnavailable on Stage A ZK_TV0 flag, got {err_zk:?}"
    );

    // Unknown flag bit rejected with InvalidRegimeFlags.
    let mut obrs_unknown = obrs_zk.clone();
    obrs_unknown[16 + 3] = 0x80;
    let err_unk = decode_obrs_v1(&obrs_unknown, &limits).unwrap_err();
    assert!(
        matches!(
            err_unk,
            OboroError::Wire(WireError::InvalidRegimeFlags { flags: 0x80 })
                | OboroError::Verify(VerifyError::Wire(WireError::InvalidRegimeFlags {
                    flags: 0x80
                }))
        ),
        "expected InvalidRegimeFlags, got {err_unk:?}"
    );

    // Tight u_limbs guard: u_limbs > (carry_depth - 1) / 2 rejected fail-closed.
    let mut obrs_bad_u = b"OBRS".to_vec();
    obrs_bad_u.extend([1, 0, 0, 0]);
    let mut bad_u_payload = vec![0x01u8, 4, 2, 0]; // carry_depth=4 -> max u_limbs is (4-1)/2 = 1; 2 rejected!
    bad_u_payload.extend(2u32.to_le_bytes());
    bad_u_payload.extend(2u32.to_le_bytes());
    obrs_bad_u.extend((bad_u_payload.len() as u64).to_le_bytes());
    obrs_bad_u.extend(&bad_u_payload);
    assert!(decode_obrs_v1(&obrs_bad_u, &limits).is_err());

    // Noncanonical Ext16M31 limb (>= M31_PRIME) in v_w rejected fail-closed.
    let mut obrs_noncanon = b"OBRS".to_vec();
    obrs_noncanon.extend([1, 0, 0, 0]);
    let mut nc_payload = vec![0x01u8, 2, 0, 0];
    nc_payload.extend(2u32.to_le_bytes());
    nc_payload.extend(2u32.to_le_bytes());
    nc_payload.extend([0u8; 64]); // wit_root
    nc_payload.extend([0u8; 64]); // mu_stack_root
    nc_payload.extend(M31_PRIME.to_le_bytes()); // noncanonical M31 limb 0 in v_w!
    nc_payload.extend([0u8; 60]); // remaining 15 limbs of Ext16M31
    obrs_noncanon.extend((nc_payload.len() as u64).to_le_bytes());
    obrs_noncanon.extend(&nc_payload);
    assert!(decode_obrs_v1(&obrs_noncanon, &limits).is_err());
}

#[test]
fn nc17_14_stage_b_force_wide23_preserves_data_independent_depth() {
    // Public Stage A (!force_wide23) may drop trailing zero carries for speed/size,
    // whereas fixed-complete Stage B (force_wide23 = true) MUST keep data-independent
    // carry_depth = max(S_p + 4, ...) so carry magnitude cannot leak in TV = 0 mode.
    let diags_small = vec![vec![1, 0, 0, 0, 0], vec![0, 0, 0, 0, 0]]; // S_p = 5, all carries zero!
    let diags_large = vec![vec![127, 127, 127, 127, 127], vec![0, 0, 0, 0, 0]];
    let e0s = vec![0, 0];
    let s_ps = vec![5, 5];

    let wit_stage_a =
        build_carry_collapse_witness(&diags_small, &e0s, 4, &[0x3f80, 0x0000], false).unwrap();
    let wit_stage_b_small =
        build_carry_collapse_witness(&diags_small, &e0s, 4, &[0x3f80, 0x0000], true).unwrap();
    // 127 * (1 + 128 + 128^2 + 128^3 + 128^4) = 128^5 - 1 = 2^35 - 1 -> R_CR = 2^35 = 0x5100.
    let wit_stage_b_large =
        build_carry_collapse_witness(&diags_large, &e0s, 4, &[0x5100, 0x0000], true).unwrap();

    assert!(wit_stage_a.carry_depth < wit_stage_b_small.carry_depth);
    assert_eq!(wit_stage_b_small.carry_depth, 9); // S_p + 4 = 5 + 4 = 9
    assert_eq!(wit_stage_b_small.carry_depth, wit_stage_b_large.carry_depth);
    assert_eq!(wit_stage_b_small.regime, CarryRegime::Wide23);
    let oracle_a = build_oracle(
        &[0x3f80, 0x0000],
        &e0s,
        4,
        &s_ps,
        wit_stage_a.u_limbs,
        wit_stage_a.carry_depth,
    );
    prove_and_verify_raw(&wit_stage_a, &oracle_a, &diags_small, b"nc17-14-a").unwrap();
    let oracle_b = build_oracle(
        &[0x3f80, 0x0000],
        &e0s,
        4,
        &s_ps,
        wit_stage_b_small.u_limbs,
        wit_stage_b_small.carry_depth,
    );
    prove_and_verify_raw(&wit_stage_b_small, &oracle_b, &diags_small, b"nc17-14-b").unwrap();
}

#[cfg(feature = "proving")]
mod end_to_end_nc {
    use super::*;
    use oboro::core::sha512;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid};
    use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
    use oboro::public_bf16_projection::obry_packed::{encode_obry_v2, obry_v2_frame_digest};
    use oboro::public_bf16_projection::succinct::{
        default_witness_pcs_schedule, SuccinctProjectionReceipt,
    };
    use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

    struct Fixture {
        anchor: Bf16ProjectionAnchor,
        ctx: PublicProjectionContext,
        activations: Vec<Vec<u16>>,
        served: Vec<Vec<u16>>,
        receipt: SuccinctProjectionReceipt,
        wit_levels: Vec<LigeritoLevelSpec>,
        wit_source_ids: Vec<u32>,
    }

    struct Registered {
        w: Vec<u16>,
        anchor: Bf16ProjectionAnchor,
        packed_weights: Vec<i8>,
        tree: SaltedMerkleTree512,
        columns: Vec<Vec<M31>>,
    }

    fn registered() -> Registered {
        let w = vec![
            0x3f80u16, 0x4300, 0x4040, 0x4080, 0xbf80, 0x4000, 0xc300, 0x0000,
        ];
        let packed_rows = [
            vec![1i8, 0, 3, 4, -1, 2, 0, 0],
            vec![0, 1, 0, 0, 0, 0, -1, 0],
        ];
        registered_planes(w, 4, packed_rows)
    }

    fn registered_planes(w: Vec<u16>, k: usize, packed_rows: [Vec<i8>; 2]) -> Registered {
        let weight_grid = Bf16DigitGrid::from_words(&w).unwrap();
        let rows = w.len() / k;
        let log_cols = packed_rows[0].len().ilog2();
        let domain = 1 << (log_cols + 2);
        let packed_weights: Vec<i8> = packed_rows.iter().flatten().copied().collect();
        let fft = CircleFftPlan::new(log_cols + 2).unwrap();
        let mut columns = vec![vec![M31::ZERO; 2]; domain];
        let mut evals = vec![M31::ZERO; domain];
        for (r, row) in packed_rows.iter().enumerate() {
            let row_m31: Vec<M31> = row.iter().map(|&v| M31::from_i64(i64::from(v))).collect();
            fft.forward_eval_m31(&row_m31, &mut evals).unwrap();
            for (col, &ev) in columns.iter_mut().zip(&evals) {
                col[r] = ev;
            }
        }
        let tree = SaltedMerkleTree512::build(19, &columns, vec![[0x19; 64]; domain]).unwrap();
        let levels = vec![
            LigeritoLevelSpec {
                level: 0,
                log_rows: 1,
                log_cols,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
            LigeritoLevelSpec {
                level: 1,
                log_rows: log_cols - 2,
                log_cols: 2,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
        ];
        let raw_bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let anchor = Bf16ProjectionAnchor {
            root: tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid,
            rows,
            k,
            low_output_bits: rows.next_power_of_two().ilog2(),
            levels,
            source_ids: vec![19, 20],
        };
        Registered {
            w,
            anchor,
            packed_weights,
            tree,
            columns,
        }
    }

    fn build_valid_receipt() -> Fixture {
        let Registered {
            w,
            anchor,
            packed_weights,
            tree,
            columns,
        } = registered();
        let weight_grid = anchor.weight_grid;
        let activations = vec![
            vec![0x3f80, 0x3f80, 0x0000, 0x3f80],
            vec![0x4300, 0x0000, 0x3f00, 0xbf80],
        ];
        let served: Vec<Vec<u16>> = activations
            .iter()
            .map(|x| {
                vec![
                    bf16_dot(&w[0..4], x).unwrap().bits,
                    bf16_dot(&w[4..8], x).unwrap().bits,
                ]
            })
            .collect();
        let diags = vec![vec![5i32, 1, 1, 0], vec![-5i32, 2, 0, 0, -3, 0]];
        let ctx = PublicProjectionContext {
            registry_sha512: [0x05; 64],
            request_sha512: [0x07; 64],
            source_slot: 2,
            output_row_offset: 0,
        };
        let grids: Vec<Bf16DigitGrid> = activations
            .iter()
            .map(|x| Bf16DigitGrid::from_words(x).unwrap())
            .collect();
        let flat_words: Vec<u16> = served.iter().flatten().copied().collect();
        let mut e0s = Vec::new();
        let mut flat_diags = Vec::new();
        for (d, &g) in diags.iter().zip(&grids) {
            let width = weight_grid.len() + g.len() - 1;
            let e0 = weight_grid.exponent() + g.exponent();
            for row in d.chunks_exact(width) {
                flat_diags.push(row.to_vec());
                e0s.push(e0);
            }
        }
        let preview =
            build_carry_collapse_witness(&flat_diags, &e0s, 4, &flat_words, false).unwrap();
        let (wit_levels, wit_source_ids) = default_witness_pcs_schedule(
            preview.committed_column_count(),
            preview.padded_rows,
            300,
        );
        let wit_base_salts =
            vec![[0x31; 64]; 1usize << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)];
        let wit_succ_salts = wit_levels[1..]
            .iter()
            .map(|l| vec![[0x32; 64]; 1usize << (l.log_cols + l.blowup_bits)])
            .collect();
        let w_succ_salts = vec![vec![[0x20; 64]; 16]];
        let limits = WireLimits::default();
        let receipt = anchor
            .prove_succinct_projection(
                &ctx,
                &activations,
                &served,
                &diags,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &tree,
                &columns.as_slice(),
                w_succ_salts,
                &wit_levels,
                &wit_source_ids,
                wit_base_salts,
                wit_succ_salts,
                false,
                &limits,
            )
            .unwrap();
        Fixture {
            anchor,
            ctx,
            activations,
            served,
            receipt,
            wit_levels,
            wit_source_ids,
        }
    }

    #[test]
    fn nc17_11_dual_pass_obry_toctou_swap_rejected() {
        let fx = build_valid_receipt();
        let limits = WireLimits::default();
        let pass1_hy = obry_v2_frame_digest(&fx.receipt.obry);
        assert_eq!(
            fx.anchor
                .verify_succinct_projection(
                    &fx.ctx,
                    &fx.activations,
                    &fx.receipt,
                    Some(&pass1_hy),
                    &fx.wit_levels,
                    &fx.wit_source_ids,
                    &limits,
                )
                .unwrap(),
            fx.served
        );

        // Swap OBRY in Pass 2 with a different valid finite OBRY frame!
        let mut swapped_served = fx.served.clone();
        swapped_served[0][0] ^= 0x0001;
        let swapped_obry = encode_obry_v2(&swapped_served, 2, 1024).unwrap();
        let swapped_receipt = SuccinctProjectionReceipt {
            obry: swapped_obry,
            obrs: fx.receipt.obrs.clone(),
            obpo: fx.receipt.obpo.clone(),
        };

        // Rejected with Pass-1 pinned digest AND rejected even without pinned digest (via Hy binding).
        assert!(fx
            .anchor
            .verify_succinct_projection(
                &fx.ctx,
                &fx.activations,
                &swapped_receipt,
                Some(&pass1_hy),
                &fx.wit_levels,
                &fx.wit_source_ids,
                &limits,
            )
            .is_err());
        assert!(fx
            .anchor
            .verify_succinct_projection(
                &fx.ctx,
                &fx.activations,
                &swapped_receipt,
                None,
                &fx.wit_levels,
                &fx.wit_source_ids,
                &limits,
            )
            .is_err());
    }

    #[test]
    fn nc17_12_end_to_end_obrs_obpo_tamper_and_zk_flag_rejected() {
        let fx = build_valid_receipt();
        let limits = WireLimits::default();
        let pass1_hy = obry_v2_frame_digest(&fx.receipt.obry);

        // 1. Non-zero reserved header bytes in OBRS and OBPO v3 rejected.
        for idx in [5usize, 6, 7] {
            let mut bad_obrs = fx.receipt.clone();
            bad_obrs.obrs[idx] = 0x01;
            assert!(fx
                .anchor
                .verify_succinct_projection(
                    &fx.ctx,
                    &fx.activations,
                    &bad_obrs,
                    Some(&pass1_hy),
                    &fx.wit_levels,
                    &fx.wit_source_ids,
                    &limits,
                )
                .is_err());

            let mut bad_obpo = fx.receipt.clone();
            bad_obpo.obpo[idx] = 0x01;
            assert!(fx
                .anchor
                .verify_succinct_projection(
                    &fx.ctx,
                    &fx.activations,
                    &bad_obpo,
                    Some(&pass1_hy),
                    &fx.wit_levels,
                    &fx.wit_source_ids,
                    &limits,
                )
                .is_err());
        }

        // 2. Setting RegimeFlags::ZK_TV0 on Stage A OBRS payload rejected with ConfidentialProfileUnavailable.
        let mut zk_receipt = fx.receipt.clone();
        zk_receipt.obrs[16 + 3] |= RegimeFlags::ZK_TV0;
        let err_zk = fx
            .anchor
            .verify_succinct_projection(
                &fx.ctx,
                &fx.activations,
                &zk_receipt,
                Some(&pass1_hy),
                &fx.wit_levels,
                &fx.wit_source_ids,
                &limits,
            )
            .unwrap_err();
        assert!(matches!(
            err_zk,
            OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
        ));

        // 3. Bit-flip in OBRS proof body (sumcheck / GKR / witness Merkle proof) rejected.
        for pos in [
            16 + 20,
            fx.receipt.obrs.len() / 2,
            fx.receipt.obrs.len() - 1,
        ] {
            let mut tampered = fx.receipt.clone();
            tampered.obrs[pos] ^= 0x01;
            assert!(fx
                .anchor
                .verify_succinct_projection(
                    &fx.ctx,
                    &fx.activations,
                    &tampered,
                    Some(&pass1_hy),
                    &fx.wit_levels,
                    &fx.wit_source_ids,
                    &limits,
                )
                .is_err());
        }

        // 4. Bit-flip in OBPO v3 weight PCS opening rejected.
        for pos in [
            16 + 10,
            fx.receipt.obpo.len() / 2,
            fx.receipt.obpo.len() - 1,
        ] {
            let mut tampered = fx.receipt.clone();
            tampered.obpo[pos] ^= 0x01;
            assert!(fx
                .anchor
                .verify_succinct_projection(
                    &fx.ctx,
                    &fx.activations,
                    &tampered,
                    Some(&pass1_hy),
                    &fx.wit_levels,
                    &fx.wit_source_ids,
                    &limits,
                )
                .is_err());
        }

        // 5. Context tamper (source_slot swap) rejected even with valid OBRY/OBRS/OBPO.
        let bad_ctx = PublicProjectionContext {
            source_slot: fx.ctx.source_slot + 1,
            ..fx.ctx
        };
        assert!(fx
            .anchor
            .verify_succinct_projection(
                &bad_ctx,
                &fx.activations,
                &fx.receipt,
                Some(&pass1_hy),
                &fx.wit_levels,
                &fx.wit_source_ids,
                &limits,
            )
            .is_err());
    }

    #[test]
    fn nc17_13_session_multi_cohort_toctou_and_reorder_rejected() {
        use oboro::public_bf16_projection::succinct::{
            SuccinctSessionCohort, SuccinctVerifyCohort,
        };

        let Registered {
            w,
            anchor,
            packed_weights,
            tree,
            columns,
        } = registered();
        let weight_grid = anchor.weight_grid;

        // 3 ragged cohorts across 2 replies: sizes [2, 1, 2] -> 5 positions total (10 live rows -> 16 padded).
        let cohort_acts = [
            vec![
                vec![0x3f80, 0x3f80, 0x0000, 0x3f80],
                vec![0x4300, 0x0000, 0x3f00, 0xbf80],
            ],
            vec![vec![0x3f80, 0xbf80, 0x3f80, 0x0000]],
            vec![
                vec![0x0000, 0x3f80, 0xbf80, 0x3f80],
                vec![0x3f80, 0x3f80, 0x3f80, 0x3f80],
            ],
        ];
        let mut cohort_served = Vec::new();
        let mut cohort_diags = Vec::new();
        let mut flat_words = Vec::new();
        let mut flat_diags = Vec::new();
        let mut flat_e0s = Vec::new();
        let dw = weight_grid.len();
        for acts in &cohort_acts {
            let mut s_vec = Vec::new();
            let mut d_vec = Vec::new();
            for x in acts {
                let xg = Bf16DigitGrid::from_words(x).unwrap();
                let dx = xg.len();
                let width = dw + dx - 1;
                let e0 = weight_grid.exponent() + xg.exponent();
                let y = vec![
                    bf16_dot(&w[0..4], x).unwrap().bits,
                    bf16_dot(&w[4..8], x).unwrap().bits,
                ];
                let mut pos_d = vec![0i32; 2 * width];
                let mut wd = vec![0i8; dw];
                let mut xd = vec![0i8; dx];
                for o in 0..2 {
                    for j in 0..4 {
                        weight_grid.digits(w[o * 4 + j], &mut wd).unwrap();
                        xg.digits(x[j], &mut xd).unwrap();
                        for a in 0..dw {
                            for b in 0..dx {
                                pos_d[o * width + a + b] += i32::from(wd[a]) * i32::from(xd[b]);
                            }
                        }
                    }
                    flat_diags.push(pos_d[o * width..(o + 1) * width].to_vec());
                    flat_e0s.push(e0);
                }
                flat_words.extend_from_slice(&y);
                s_vec.push(y);
                d_vec.push(pos_d);
            }
            cohort_served.push(s_vec);
            cohort_diags.push(d_vec);
        }

        let ctxs: Vec<PublicProjectionContext> = (0..3)
            .map(|g| PublicProjectionContext {
                registry_sha512: [0x05; 64],
                request_sha512: [0x10 + g as u8; 64],
                source_slot: 2,
                output_row_offset: 0,
            })
            .collect();
        let session_cohorts: Vec<SuccinctSessionCohort<'_>> = (0..3)
            .map(|g| SuccinctSessionCohort {
                context: ctxs[g],
                activations: &cohort_acts[g],
                served_outputs: &cohort_served[g],
                diagonals: &cohort_diags[g],
            })
            .collect();
        let preview =
            build_carry_collapse_witness(&flat_diags, &flat_e0s, 4, &flat_words, false).unwrap();
        let (wit_levels, wit_source_ids) = default_witness_pcs_schedule(
            preview.committed_column_count(),
            preview.padded_rows,
            400,
        );
        let wit_base_salts =
            vec![[0x41; 64]; 1usize << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)];
        let wit_succ_salts = wit_levels[1..]
            .iter()
            .map(|l| vec![[0x42; 64]; 1usize << (l.log_cols + l.blowup_bits)])
            .collect();
        let limits = WireLimits::default();
        let receipt = anchor
            .prove_session_succinct_tile(
                &session_cohorts,
                2,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &tree,
                &columns.as_slice(),
                vec![vec![[0x20; 64]; 16]],
                &wit_levels,
                &wit_source_ids,
                wit_base_salts,
                wit_succ_salts,
                false,
                &limits,
            )
            .unwrap();

        let pins: Vec<[u8; 64]> = receipt
            .obry_frames
            .iter()
            .map(|f| obry_v2_frame_digest(f))
            .collect();
        let verify_cohorts: Vec<SuccinctVerifyCohort<'_>> = (0..3)
            .map(|g| SuccinctVerifyCohort {
                context: ctxs[g],
                activations: &cohort_acts[g],
                obry: &receipt.obry_frames[g],
                pinned_obry_digest: pins[g],
            })
            .collect();
        anchor
            .verify_session_succinct_tile(
                &verify_cohorts,
                2,
                &receipt.obrs,
                &receipt.obpo,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .unwrap();

        assert_eq!(receipt.obrs[19], RegimeFlags::B_SYNC);
        for flags in [
            0,
            RegimeFlags::B_SYNC | RegimeFlags::ACTIVE_MOE,
            RegimeFlags::B_SYNC | RegimeFlags::M_CACHED,
        ] {
            let mut forged = receipt.obrs.clone();
            forged[19] = flags;
            assert!(anchor
                .verify_session_succinct_tile(
                    &verify_cohorts,
                    2,
                    &forged,
                    &receipt.obpo,
                    &wit_levels,
                    &wit_source_ids,
                    &limits,
                )
                .is_err());
        }
        let small = WireLimits {
            max_batch_size: 1,
            ..limits
        };
        assert!(anchor
            .verify_session_succinct_tile(
                &verify_cohorts,
                2,
                &receipt.obrs,
                &receipt.obpo,
                &wit_levels,
                &wit_source_ids,
                &small,
            )
            .is_err());

        // (a) Pass-1/Pass-2 OBRY TOCTOU swap on cohort 1 rejected.
        let mut swapped_obry = receipt.obry_frames[1].clone();
        swapped_obry[16] ^= 0x01;
        let bad_toctou = [
            SuccinctVerifyCohort {
                ..verify_cohorts[0]
            },
            SuccinctVerifyCohort {
                obry: &swapped_obry,
                ..verify_cohorts[1]
            },
            SuccinctVerifyCohort {
                ..verify_cohorts[2]
            },
        ];
        assert!(anchor
            .verify_session_succinct_tile(
                &bad_toctou,
                2,
                &receipt.obrs,
                &receipt.obpo,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .is_err());

        // (b) Reordering cohorts 0 and 2 (even with matching pins!) rejected.
        let reordered = [
            SuccinctVerifyCohort {
                ..verify_cohorts[2]
            },
            SuccinctVerifyCohort {
                ..verify_cohorts[1]
            },
            SuccinctVerifyCohort {
                ..verify_cohorts[0]
            },
        ];
        assert!(anchor
            .verify_session_succinct_tile(
                &reordered,
                2,
                &receipt.obrs,
                &receipt.obpo,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .is_err());

        // (c) Mutating replies count (2 -> 1) or group request_sha512 rejected.
        assert!(anchor
            .verify_session_succinct_tile(
                &verify_cohorts,
                1,
                &receipt.obrs,
                &receipt.obpo,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .is_err());
        let mut bad_ctx = ctxs[1];
        bad_ctx.request_sha512[0] ^= 0x01;
        let bad_ctx_cohorts = [
            SuccinctVerifyCohort {
                ..verify_cohorts[0]
            },
            SuccinctVerifyCohort {
                context: bad_ctx,
                ..verify_cohorts[1]
            },
            SuccinctVerifyCohort {
                ..verify_cohorts[2]
            },
        ];
        assert!(anchor
            .verify_session_succinct_tile(
                &bad_ctx_cohorts,
                2,
                &receipt.obrs,
                &receipt.obpo,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .is_err());
    }

    struct TestSalts(u64);
    impl oboro::core::EntropySource for TestSalts {
        fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), oboro::core::EntropyError> {
            for part in dst.chunks_mut(64) {
                part.copy_from_slice(&sha512(&self.0.to_le_bytes())[..part.len()]);
                self.0 += 1;
            }
            Ok(())
        }
    }

    #[derive(Copy, Clone)]
    enum Fault {
        None,
        Selector,
        Terminal,
        Strip,
        SwapProduct,
        StopProduct,
        ColumnShift,
        ColumnExtent,
        ColumnError,
    }

    use oboro::core::Ext12M31;
    use oboro::cuda::{
        CpuProductSession, CpuQuadSession, CpuUnifiedSession, CudaError, GpuKernelBackend,
        ProductSession, QuadSession, QuadWindow, UnifiedInput, UnifiedSession,
    };

    impl GpuKernelBackend for Fault {
        fn evaluate_m31_columns(
            &self,
            columns: &[&[M31]],
            points: &[&[F]],
        ) -> Result<Option<Vec<Vec<F>>>, CudaError> {
            if matches!(self, Self::ColumnError) {
                return Err(CudaError::HostDmaTransferFailed);
            }
            if !matches!(self, Self::ColumnShift | Self::ColumnExtent) {
                return Ok(None);
            }
            let mut rows: Vec<Vec<_>> = points
                .iter()
                .map(|point| {
                    let eq = build_eq_table_lsb(point);
                    columns
                        .iter()
                        .map(|col| F::scale_dot_m31(&eq, col))
                        .collect()
                })
                .collect();
            if matches!(self, Self::ColumnExtent) {
                rows[0].pop();
            } else {
                *rows[1].last_mut().unwrap() += F::ONE;
            }
            Ok(Some(rows))
        }

        fn circle_fft_batch_m31(
            &self,
            rows: &mut [M31],
            width: usize,
            direction: oboro::cuda::FftDirection,
        ) -> Result<(), CudaError> {
            CpuReferenceGpuBackend.circle_fft_batch_m31(rows, width, direction)
        }

        fn product_session(
            &self,
            queries: &[M31],
            padded_len: usize,
            alpha: F,
        ) -> Result<Option<Box<dyn ProductSession + '_>>, CudaError> {
            if !matches!(self, Self::SwapProduct | Self::StopProduct) {
                return Ok(None);
            }
            Ok(Some(Box::new(AlteredProduct {
                inner: CpuProductSession::new(queries, padded_len, alpha)?,
                remaining: padded_len.ilog2(),
                stop: matches!(self, Self::StopProduct),
            })))
        }

        fn unified_session(
            &self,
            input: UnifiedInput<'_>,
        ) -> Result<Option<Box<dyn UnifiedSession + '_>>, CudaError> {
            if matches!(
                self,
                Self::ColumnShift | Self::ColumnExtent | Self::ColumnError
            ) {
                return Ok(None);
            }
            assert!(matches!(self, Self::Selector));
            // Changing M_top on a zero-aux row preserves the Boolean sum
            // but changes H_aux at the terminal point.
            let mut cells = input.cells.to_vec();
            cells[0].m_top += 1;
            Ok(Some(Box::new(CpuUnifiedSession::new(UnifiedInput {
                cells: &cells,
                ..input
            })?)))
        }

        fn quad_session(
            &self,
            windows: &[QuadWindow<'_>],
            col_powers: &[F],
            eta16: F,
            eta14: F,
        ) -> Result<Option<Box<dyn QuadSession + '_>>, CudaError> {
            Ok(Some(Box::new(AlteredFold {
                inner: CpuQuadSession::new(windows, col_powers, eta16, eta14)?,
                fault: *self,
                r0: None,
            })))
        }

        fn tensor_core_split_gemv_ext16(
            &self,
            row: &[F],
            weights: &[i8],
            cols: usize,
        ) -> Result<Vec<F>, CudaError> {
            CpuReferenceGpuBackend.tensor_core_split_gemv_ext16(row, weights, cols)
        }

        fn tensor_core_split_gemv_ext12(
            &self,
            _: &[Ext12M31],
            _: &[i8],
            _: usize,
        ) -> Result<Vec<Ext12M31>, CudaError> {
            unreachable!()
        }

        fn lazy_dot_m31(&self, _: &[M31], _: &[M31]) -> M31 {
            unreachable!()
        }
    }

    struct AlteredProduct {
        inner: CpuProductSession,
        remaining: u32,
        stop: bool,
    }

    impl ProductSession for AlteredProduct {
        fn root(&self) -> F {
            self.inner.root()
        }

        fn begin_layer(&mut self, point: &[F]) -> Result<(), CudaError> {
            self.inner.begin_layer(point)
        }

        fn round(&mut self, last: Option<F>) -> Result<[F; 2], CudaError> {
            if self.stop && last.is_some() {
                return Err(CudaError::DeviceNotAvailable);
            }
            self.inner.round(last)
        }

        fn children(&mut self, last: Option<F>) -> Result<[F; 2], CudaError> {
            let mut pair = self.inner.children(last)?;
            self.remaining -= 1;
            if self.remaining == 0 {
                assert_ne!(pair[0], pair[1]);
                pair.swap(0, 1);
            }
            Ok(pair)
        }
    }

    #[test]
    fn nc27_3_partial_device_descent_cannot_restart_or_swap_siblings() {
        use oboro::ir::native_fp::carry_collapse::prove_windowed_bf16_rounding;
        use oboro::prover::BackendRoundingProver;
        let mut ds = vec![vec![2, 4]; 1024];
        ds[0][0] = 0;
        let w = build_carry_collapse_witness(&ds, &[-9; 1024], 4, &[0x3f80; 1024], false).unwrap();
        assert_eq!(w.build_range16_queries().unwrap().len(), 4096);
        for (fault, error) in [
            (
                Fault::StopProduct,
                IrError::InvalidLookup {
                    reason: "resident rounding session failed",
                },
            ),
            (
                Fault::SwapProduct,
                IrError::InvalidCqis {
                    reason: "range prover returned an inconsistent terminal leaf",
                },
            ),
        ] {
            let result = prove_windowed_bf16_rounding::<ProductProof>(
                &mut make_transcript(b"nc27-altered-product"),
                std::slice::from_ref(&w),
                [0x73; 64],
                9,
                &BackendRoundingProver(&fault),
                |r, z| Ok(vec![eval_diagonals_vw(&ds, r, z)]),
            );
            assert_eq!(result.err(), Some(error));
        }
    }

    struct AlteredFold {
        inner: CpuQuadSession,
        fault: Fault,
        r0: Option<F>,
    }
    impl QuadSession for AlteredFold {
        fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, CudaError> {
            self.r0 = self.r0.or(previous);
            self.inner.round(previous)
        }
        fn terminals(&mut self, last: F) -> Result<Vec<F>, CudaError> {
            let mut values = self.inner.terminals(last)?;
            if matches!(self.fault, Fault::Terminal) {
                values[0] += F::ONE;
                values[1] -= F::ONE;
            }
            Ok(values)
        }
        fn combine(&mut self, weights: &[F]) -> Result<Vec<F>, CudaError> {
            let mut row = self.inner.combine(weights)?;
            if matches!(self.fault, Fault::Strip) {
                // Preserve evaluation at r_pcs. Only the predecessor
                // opening ties the low polynomial back to the strips.
                let r = self.r0.unwrap();
                row[0] += r;
                row[1] -= F::ONE - r;
            }
            Ok(row)
        }
    }

    #[test]
    fn nc26_4_device_selector_shift_at_zero_aux_rejected_at_issuance() {
        use oboro::ir::native_fp::carry_collapse::prove_windowed_bf16_rounding;
        use oboro::prover::BackendRoundingProver;
        let mut diags = vec![vec![2, 4]; 4093];
        diags[0][0] = 0;
        let w =
            build_carry_collapse_witness(&diags, &[-9; 4093], 4, &[0x3f80; 4093], false).unwrap();
        assert_eq!(&w.aux[..2], &[M31::ZERO, M31::ONE]);
        let mut broken = w.clone();
        broken.cells[0].l_start = usize::MAX;
        assert!(prove_windowed_bf16_rounding::<ProductProof>(
            &mut make_transcript(b"nc26-malformed-cell"),
            &[broken],
            [7; 64],
            9,
            &BackendRoundingProver(&Fault::Selector),
            |_, _| unreachable!("reject before challenges"),
        )
        .is_err());
        let result = prove_windowed_bf16_rounding::<ProductProof>(
            &mut make_transcript(b"nc26-device-selector"),
            &[w],
            [7; 64],
            9,
            &BackendRoundingProver(&Fault::Selector),
            |r, z| Ok(vec![eval_diagonals_vw(&diags, r, z)]),
        );
        assert!(matches!(
            result,
            Err(IrError::InvalidCqis {
                reason: "inconsistent device rounding selectors"
            })
        ));
    }

    #[test]
    fn nc26_6_shifted_virtual_column_short_batch_and_failed_transfer_rejected() {
        use oboro::ir::native_fp::carry_collapse::prove_windowed_bf16_rounding;
        use oboro::prover::BackendRoundingProver;
        let diags = vec![vec![2, 4]; 4093];
        let w =
            build_carry_collapse_witness(&diags, &[-9; 4093], 4, &[0x3f80; 4093], false).unwrap();
        for (fault, why) in [
            (
                Fault::ColumnShift,
                IrError::InvalidCqis {
                    reason: "range prover returned an inconsistent terminal leaf",
                },
            ),
            (
                Fault::ColumnExtent,
                IrError::InvalidCqis {
                    reason: "wrong device column extent",
                },
            ),
            (
                Fault::ColumnError,
                IrError::InvalidLookup {
                    reason: "resident rounding transfer failed",
                },
            ),
        ] {
            let result = prove_windowed_bf16_rounding::<ProductProof>(
                &mut make_transcript(b"nc26-device-column"),
                std::slice::from_ref(&w),
                [7; 64],
                9,
                &BackendRoundingProver(&fault),
                |r, z| Ok(vec![eval_diagonals_vw(&diags, r, z)]),
            );
            assert_eq!(result.err(), Some(why));
        }
    }

    #[test]
    fn nc26_5_folded_strip_point_kernel_and_terminal_swap_rejected() {
        use oboro::public_bf16_projection::succinct::SuccinctSessionCohort;
        let Registered {
            w,
            anchor,
            packed_weights,
            tree,
            columns,
        } = registered();
        let x = vec![0x3f80, 0x3f80, 0, 0x3f80];
        let y: Vec<_> = w
            .chunks_exact(4)
            .map(|row| bf16_dot(&x, row).unwrap().bits)
            .collect();
        let (x, y, d) = (vec![x; 32], vec![y; 32], vec![vec![5, 1, 1, 0]; 32]);
        let cohorts = [1, 2].map(|i| SuccinctSessionCohort {
            context: PublicProjectionContext {
                registry_sha512: [1; 64],
                request_sha512: [i; 64],
                source_slot: 0,
                output_row_offset: 0,
            },
            activations: &x,
            served_outputs: &y,
            diagonals: &d,
        });
        let prove = |backend: &dyn GpuKernelBackend| {
            anchor
                .prove_windowed_session_tile(
                    &cohorts,
                    2,
                    6,
                    backend,
                    &packed_weights,
                    &tree,
                    &columns.as_slice(),
                    &mut TestSalts(0),
                    &WireLimits::default(),
                )
                .map_err(Box::new)
        };
        let host = prove(&CpuReferenceGpuBackend).unwrap();
        let device = prove(&Fault::None).unwrap();
        assert_eq!(device.obry_frames, host.obry_frames);
        assert_eq!(device.obrs, host.obrs);
        assert_eq!(device.obpo, host.obpo);
        assert!(matches!(
            prove(&Fault::Terminal).err().as_deref(),
            Some(OboroError::Ir(IrError::InvalidCqis {
                reason: "inconsistent device fold terminals"
            }))
        ));
        assert!(matches!(
            prove(&Fault::Strip).err().as_deref(),
            Some(OboroError::Verify(
                VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
            ))
        ));
    }

    #[test]
    fn nc29_signed_carry_holes_duplicate_and_post_claim_shift_rejected() {
        use oboro::public_bf16_projection::succinct::{
            SuccinctSessionCohort, SuccinctVerifyCohort,
        };
        const K: usize = 512;
        // 255 = 127 + 128. Only the second window overflows, with both signs.
        let w = [vec![0x437f; K], vec![0xc37f; K], vec![0; K]].concat();
        let packed = [127i8, 1].map(|d| [vec![d; K], vec![-d; K], vec![0; 2 * K]].concat());
        let Registered {
            w,
            anchor,
            packed_weights,
            tree,
            columns,
        } = registered_planes(w, K, packed);
        // 5+4 checks unequal point lengths. 7+6 leaves a final padded tail.
        for short in [4usize, 6] {
            let x: Vec<_> = (0..=2 * short)
                .map(|p| {
                    let mut a = vec![0; K];
                    a[..if p <= short { 1 } else { K }].fill(0x437f);
                    a
                })
                .collect();
            let y: Vec<Vec<_>> = x
                .iter()
                .map(|a| {
                    w.chunks_exact(K)
                        .map(|b| bf16_dot(a, b).unwrap().bits)
                        .collect()
                })
                .collect();
            let d: Vec<_> = (0..=2 * short)
                .map(|p| {
                    let n = if p <= short { 1 } else { K as i32 };
                    [127 * 127, 254, 1, -127 * 127, -254, -1, 0, 0, 0].map(|v| v * n)
                })
                .collect();
            let context = PublicProjectionContext {
                registry_sha512: [1; 64],
                request_sha512: [2; 64],
                source_slot: 0,
                output_row_offset: 0,
            };
            let limits = WireLimits::default();
            let receipt = anchor
                .prove_windowed_session_tile(
                    &[SuccinctSessionCohort {
                        context,
                        activations: &x,
                        served_outputs: &y,
                        diagonals: &d,
                    }],
                    1,
                    5,
                    &CpuReferenceGpuBackend,
                    &packed_weights,
                    &tree,
                    &columns.as_slice(),
                    &mut TestSalts(0),
                    &limits,
                )
                .unwrap();
            let frame = &receipt.obry_frames[0];
            let pinned = [SuccinctVerifyCohort {
                context,
                activations: &x,
                obry: frame,
                pinned_obry_digest: obry_v2_frame_digest(frame),
            }];
            let verify = |r: &[u8]| {
                anchor
                    .verify_windowed_session_tile(&pinned, 1, r, &receipt.obpo, &limits)
                    .map_err(Box::new)
            };
            let r = &receipt.obrs;
            assert_eq!(verify(r).unwrap().windows(), 2);
            let read = |at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap()) as usize;
            let second = 24 + read(20);
            let end = second + 4 + read(second);
            let start = end - short * 2 * 4;
            for i in 0..short {
                assert_eq!(read(start + 8 * i), 4 * i);
                assert_eq!(read(start + 8 * i + 4), (1 << 31) | (4 * i + 1));
            }
            // Opposite-sign duplicate, live but wrong location, hole, trailing
            // pad or next column, nonexistent carry, and a valid location with a changed sign.
            for (at, word) in [
                (start + 4, 1u32 << 31),
                (start + 4, 2),
                (start + 4, 3),
                (end - 4, 4 * short as u32),
                (end - 4, 1 << 27),
                (end - 4, 4 * short as u32 - 3),
            ] {
                let mut bad = r.clone();
                bad[at..at + 4].copy_from_slice(&word.to_le_bytes());
                assert!(verify(&bad).is_err());
            }
            let mut bad = r.clone();
            bad[4] = 5;
            assert!(verify(&bad).is_err());
        }
    }

    #[test]
    fn nc26_2_ragged_window_stack_order_and_both_openings_bound() {
        use oboro::public_bf16_projection::succinct::{
            SuccinctSessionCohort, SuccinctVerifyCohort,
        };
        let Registered {
            w,
            mut anchor,
            packed_weights,
            tree,
            columns,
        } = registered();
        let x: Vec<_> = (0..9)
            .map(|p| {
                if p % 2 == 0 {
                    vec![0x3f80, 0x3f80, 0, 0x3f80]
                } else {
                    vec![0x4300, 0, 0x3f00, 0xbf80]
                }
            })
            .collect();
        let y: Vec<Vec<_>> = x
            .iter()
            .map(|a| {
                w.chunks_exact(4)
                    .map(|b| bf16_dot(a, b).unwrap().bits)
                    .collect()
            })
            .collect();
        let d: Vec<_> = (0..9)
            .map(|p| {
                if p % 2 == 0 {
                    vec![5, 1, 1, 0]
                } else {
                    vec![-5, 2, 0, 0, -3, 0]
                }
            })
            .collect();
        // Four and five positions across two replies. The first window crosses
        // the reply boundary. Its padded domain has twice as many rows.
        let cohorts = [0..4, 4..9].map(|r| SuccinctSessionCohort {
            context: PublicProjectionContext {
                registry_sha512: [1; 64],
                request_sha512: [2 + r.start as u8; 64],
                source_slot: 0,
                output_row_offset: 0,
            },
            activations: &x[r.clone()],
            served_outputs: &y[r.clone()],
            diagonals: &d[r],
        });
        let limits = WireLimits::default();
        let receipt = anchor
            .prove_windowed_session_tile(
                &cohorts,
                2,
                4,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &tree,
                &columns.as_slice(),
                &mut TestSalts(0),
                &limits,
            )
            .unwrap();
        let mut pinned: Vec<_> = cohorts
            .iter()
            .zip(&receipt.obry_frames)
            .map(|(c, frame)| SuccinctVerifyCohort {
                context: c.context,
                activations: c.activations,
                obry: frame,
                pinned_obry_digest: obry_v2_frame_digest(frame),
            })
            .collect();
        let obrs = &receipt.obrs;
        let obpo = &receipt.obpo;
        let verify =
            |a: &Bf16ProjectionAnchor, c: &[SuccinctVerifyCohort<'_>], r: &[u8], p: &[u8]| {
                a.verify_windowed_session_tile(c, 2, r, p, &limits)
                    .map_err(Box::new)
            };
        use oboro::public_bf16_projection::succinct::windowed::split_windowed_opening;
        let mut archive = [obrs.as_slice(), obpo.as_slice()].concat();
        let (r, p) = split_windowed_opening(&archive, &limits).unwrap();
        assert_eq!((r, p), (obrs.as_slice(), obpo.as_slice()));
        let budget = verify(&anchor, &pinned, r, p).unwrap();
        let exact = WireLimits {
            max_obp_bytes: archive.len(),
            ..limits
        };
        let at_limit = anchor
            .verify_windowed_session_tile(&pinned, 2, r, p, &exact)
            .unwrap();
        assert_eq!(at_limit.windows(), budget.windows());
        assert_eq!(
            at_limit.interactive_bits().to_bits(),
            budget.interactive_bits().to_bits()
        );
        // NC-28: the original tail is still bound, even though its
        // replacement derives solely from the validated first level.
        let mut changed = anchor.clone();
        changed.levels[1].q_queries += 1;
        assert!(verify(&changed, &pinned, r, p).is_err());
        changed.levels[1].q_queries = 1;
        assert!(verify(&changed, &pinned, r, p).is_err());
        let mut changed = anchor.clone();
        changed.levels[0].q_queries = 1;
        assert!(verify(&changed, &pinned, r, p).is_err());
        changed = anchor.clone();
        changed.source_ids[0] = u32::MAX;
        assert!(verify(&changed, &pinned, r, p).is_err());
        assert!(split_windowed_opening(&archive[..obrs.len()], &limits).is_err());
        assert!(split_windowed_opening(
            &archive,
            &WireLimits {
                max_obp_bytes: archive.len() - 1,
                ..limits
            }
        )
        .is_err());
        archive.push(0);
        assert!(split_windowed_opening(&archive, &limits).is_err());
        archive.pop();
        archive[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(split_windowed_opening(&archive, &limits).is_err());
        assert_eq!(budget.windows(), 2);
        for small in [
            WireLimits {
                max_sumcheck_blocks: 3,
                ..limits
            },
            WireLimits {
                max_sumcheck_rounds: 4,
                ..limits
            },
            WireLimits {
                max_obp_bytes: obrs.len().max(obpo.len()),
                ..limits
            },
        ] {
            assert!(anchor
                .verify_windowed_session_tile(&pinned, 2, obrs, obpo, &small)
                .is_err());
        }
        assert!(budget.interactive_bits() >= 360.0);
        let mut total = budget;
        for _ in 1..336 {
            total.include(budget).unwrap();
        }
        assert_eq!(total.windows(), 672);
        assert!(total.interactive_bits() >= 360.0);
        loop {
            let previous = total;
            if total.include(previous).is_err() {
                assert_eq!(total.windows(), previous.windows());
                assert_eq!(total.interactive_bits(), previous.interactive_bits());
                break;
            }
        }
        let read_len = |i: usize| u32::from_le_bytes(obrs[i..i + 4].try_into().unwrap()) as usize;
        let second = 24 + read_len(20);
        let pcs = second + 4 + read_len(second);
        for at in [
            4,
            5,
            7,
            8,
            16,
            17,
            18,
            19,
            20,
            27,
            28,
            32,
            36,
            100,
            164,
            second - 1,
            second + 7,
            second + 16,
            second + 80,
            pcs - 1,
            pcs,
            obrs.len() - 1,
        ] {
            let mut bad = obrs.clone();
            bad[at] ^= 1;
            assert!(
                verify(&anchor, &pinned, &bad, obpo).is_err(),
                "accepted OBRS edit {at}"
            );
        }
        let swapped = [
            &obrs[..20],
            &obrs[second..pcs],
            &obrs[20..second],
            &obrs[pcs..],
        ]
        .concat();
        assert!(verify(&anchor, &pinned, &swapped, obpo).is_err());
        let mut bad = obpo.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(verify(&anchor, &pinned, obrs, &bad).is_err());

        let single = anchor
            .prove_windowed_session_tile(
                &cohorts,
                2,
                5,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &tree,
                &columns.as_slice(),
                &mut TestSalts(0),
                &limits,
            )
            .unwrap();
        assert_eq!(
            verify(&anchor, &pinned, &single.obrs, &single.obpo)
                .unwrap()
                .windows(),
            1
        );
        assert!(verify(&anchor, &pinned, obrs, &single.obpo).is_err());
        assert_eq!(single.obrs[4], 6);
        let mut downgrade = single.obrs.clone();
        for version in [1, 2, 3, 4, 5, 7] {
            downgrade[4] = version;
            assert!(verify(&anchor, &pinned, &downgrade, &single.obpo).is_err());
        }
        downgrade[4] = 2;
        assert!(
            oboro::public_bf16_projection::succinct::decode_obrs_v2(&downgrade, &limits).is_err()
        );
        pinned.swap(0, 1);
        assert!(verify(&anchor, &pinned, obrs, obpo).is_err());
        pinned.swap(0, 1);
        // Keep the pass-one pins in request order but feed another history's
        // authentic frame to the second reply on the opening pass.
        assert_ne!(pinned[0].obry, pinned[1].obry);
        pinned[1].obry = pinned[0].obry;
        assert!(matches!(
            verify(&anchor, &pinned, obrs, obpo).err().as_deref(),
            Some(OboroError::Verify(VerifyError::MalformedPayload {
                reason: "OBRY v2 frame changed between Pass-1 replay and Pass-2 opening"
            }))
        ));
        pinned[1].obry = &receipt.obry_frames[1];
        pinned[1].pinned_obry_digest[0] ^= 1;
        assert!(verify(&anchor, &pinned, obrs, obpo).is_err());
        pinned[1].pinned_obry_digest[0] ^= 1;
        anchor.root[0] ^= 1;
        assert!(verify(&anchor, &pinned, obrs, obpo).is_err());
    }
}

#[test]
fn nc17_15_closed_upper_midpoint_with_nonzero_lower_limb_rejected() {
    // At e0 = -23, 514 * 128² is the upper midpoint of 1.0.
    let diags = vec![vec![0, 0, 514]; 2];
    let served = [0x3f80; 2];
    let e0s = [-23; 2];
    let w = build_carry_collapse_witness(&diags, &e0s, 4, &served, false).unwrap();
    assert_eq!(w.u_limbs, 1);
    assert_eq!(w.aux, [M31::ONE; 2]);
    let oracle = build_oracle(&served, &e0s, 4, &[3; 2], w.u_limbs, w.carry_depth);
    let tag = b"nc17-upper-midpoint-with-sticky";
    let (v, proof) = prove_and_verify_raw(&w, &oracle, &diags, tag).unwrap();
    let sticky = [vec![1, 0, 514], vec![1, 0, 514]];
    assert!(build_carry_collapse_witness(&sticky, &e0s, 4, &served, false).is_err());
    // Changing the constant coefficient of every row by one changes V_W by one.
    assert!(
        verify_succinct_bf16_rounding(&mut make_transcript(tag), &proof, &oracle, v + F::ONE)
            .is_err()
    );
}

#[test]
fn nc17_16_lookup_dimensions_checked_before_row_expansion() {
    let n = MAX_LOOKUP_PARTITION_SIZE / 4;
    assert_eq!(
        CarryRegime::Narrow16.lookup_lengths(n, 2, 0).unwrap(),
        (4 * n, 0)
    );
    assert!(CarryRegime::Narrow16.lookup_lengths(n + 1, 2, 0).is_err());
    // Only the Wide23 range-14 table crosses the limit.
    assert_eq!(
        CarryRegime::Narrow16.lookup_lengths(n / 2, 7, 3).unwrap(),
        (4 * n, 2 * n)
    );
    assert!(CarryRegime::Wide23.lookup_lengths(n / 2, 7, 3).is_err());
    assert!(CarryRegime::Wide23
        .lookup_lengths(usize::MAX, 7, 3)
        .is_err());
}

#[test]
fn nc26_1_window_claim_shifts_and_late_fold_messages_rejected() {
    use oboro::ir::native_fp::carry_collapse::{
        eval_mle_m31_lsb, prove_windowed_bf16_rounding, verify_windowed_bf16_rounding,
        HostRoundingProver, RoundingOutputOracle,
    };
    let diags = [vec![vec![2, 4]; 3], vec![vec![0, 0, 514]; 2]];
    let a = build_carry_collapse_witness(&diags[0], &[-9; 3], 4, &[0x3f80; 3], false).unwrap();
    let b = build_carry_collapse_witness(&diags[1], &[-23; 2], 4, &[0x3f80; 2], true).unwrap();
    let witnesses = [a, b];
    let oracles: Vec<_> = witnesses
        .iter()
        .map(|w| {
            PublicServedOutputOracle::from_cells(
                w.live_rows,
                w.u_limbs,
                w.carry_depth,
                w.cells.clone(),
            )
            .unwrap()
        })
        .collect();
    let refs: Vec<&dyn RoundingOutputOracle> = oracles.iter().map(|o| o as _).collect();
    let tr = || make_transcript(b"nc26-window-fold");
    let (proof, opening, _) = prove_windowed_bf16_rounding(
        &mut tr(),
        &witnesses,
        [0x73; 64],
        1,
        &HostRoundingProver,
        |r, z| {
            Ok(vec![
                eval_diagonals_vw(&diags[0], r, z),
                eval_diagonals_vw(&diags[1], &r[..1], z),
            ])
        },
    )
    .unwrap();
    let verify = |p: &[SuccinctRoundingProof<ProductProof>], v: &[F]| {
        verify_windowed_bf16_rounding(&mut tr(), p, v, &refs)
    };
    let p = proof.windows;
    let v = proof.weight_values;
    assert_eq!(verify(&p, &v).unwrap(), opening);
    let eval = |w: &CarryCollapseWitness| {
        let r = &opening.claim.r_pcs[..w.padded_rows.ilog2() as usize];
        w.committed_columns()
            .iter()
            .zip(powers(opening.claim.eta_col, w.committed_column_count()))
            .fold(F::ZERO, |acc, (col, power)| {
                acc + power * eval_mle_m31_lsb(col, r)
            })
    };
    assert_eq!(
        opening.claim.value,
        eval(&witnesses[0]) + opening.gamma * eval(&witnesses[1])
    );
    assert!(verify(&p, &[v[0] + F::ONE, v[1] - F::ONE]).is_err());
    assert!(verify(&p[..1], &v).is_err());
    // Replay a valid wide window's range14 tree in a window with no such queries.
    assert!(p[0].range14_gkr.is_none() && p[1].range14_gkr.is_some());
    let mut forged = p.clone();
    forged[0].range14_gkr = p[1].range14_gkr.clone();
    assert!(matches!(
        verify(&forged, &v),
        Err(IrError::InvalidCqis {
            reason: "unexpected presence or absence of range_14 GKR proof"
        })
    ));
    let mut forged = p.clone();
    forged[1].wit_root[5] ^= 0x80;
    assert!(verify(&forged, &v).is_err());
    let mut forged = p.clone();
    forged[1].mu_stack_root = forged[0].mu_stack_root;
    assert!(verify(&forged, &v).is_err());
    // Changing only the shorter window's g(2) keeps both g(0)+g(1)
    // equations intact. The longer window must see the changed challenge.
    let mut forged = p.clone();
    forged[1].fold_rounds[0][2] += F::ONE;
    assert!(verify(&forged, &v).is_err());
    let mut forged = p;
    forged[1].fold_rounds.clear();
    assert!(verify(&forged, &v).is_err());
}

#[test]
fn nc26_3_faulty_range_backend_swapping_siblings_rejected_at_issuance() {
    use oboro::ir::native_fp::carry_collapse::{
        prove_windowed_bf16_rounding, HostRoundingProver, RangeLookupGkrProof, RoundingProver,
    };
    struct Swap;
    impl RoundingProver for Swap {
        fn prove_range(
            &self,
            tr: &mut Transcript512,
            label: &[u8],
            q: &[M31],
            live: usize,
            alpha: F,
        ) -> Result<(RangeLookupGkrProof, Vec<F>), IrError> {
            let (mut tree, point) = HostRoundingProver.prove_range(tr, label, q, live, alpha)?;
            let children = &mut tree.layers.last_mut().unwrap().children;
            assert_ne!(children[0], children[1]);
            children.swap(0, 1);
            Ok((tree, point))
        }
    }
    let diags = vec![vec![2, 4], vec![0, 4]];
    let w = build_carry_collapse_witness(&diags, &[-9; 2], 4, &[0x3f80; 2], false).unwrap();
    let result = prove_windowed_bf16_rounding::<RangeLookupGkrProof>(
        &mut make_transcript(b"nc26-final-children"),
        &[w],
        [7; 64],
        1,
        &Swap,
        |r, z| Ok(vec![eval_diagonals_vw(&diags, r, z)]),
    );
    assert!(matches!(
        result,
        Err(IrError::InvalidCqis {
            reason: "range prover returned an inconsistent terminal leaf"
        })
    ));
}

#[test]
fn nc27_1_product_roots_ordered_children_and_quadratic_shifts_rejected() {
    use oboro::ir::native_fp::carry_collapse::{
        prove_windowed_bf16_rounding, verify_windowed_bf16_rounding, HostRoundingProver,
    };
    let ds = vec![vec![0, 0, 514], vec![1, 0, 512], vec![0, 0, 516]];
    let w =
        build_carry_collapse_witness(&ds, &[-23; 3], 4, &[0x3f80, 0x3f80, 0x3f81], true).unwrap();
    let oracle = PublicServedOutputOracle::from_cells(
        w.live_rows,
        w.u_limbs,
        w.carry_depth,
        w.cells.clone(),
    )
    .unwrap();
    let tr = || make_transcript(b"nc27-public-products");
    let (proof, opening, _) = prove_windowed_bf16_rounding::<ProductProof>(
        &mut tr(),
        &[w],
        [7; 64],
        1,
        &HostRoundingProver,
        |r, z| Ok(vec![eval_diagonals_vw(&ds, r, z)]),
    )
    .unwrap();
    let verify = |p: &SuccinctRoundingProof<ProductProof>| {
        verify_windowed_bf16_rounding(
            &mut tr(),
            std::slice::from_ref(p),
            &proof.weight_values,
            &[&oracle],
        )
    };
    let proof = &proof.windows[0];
    assert_eq!(verify(proof).unwrap(), opening);
    for range14 in [false, true] {
        let forge = |alter: fn(&mut ProductProof)| {
            let mut p = proof.clone();
            alter(if range14 {
                p.range14_gkr.as_mut().unwrap()
            } else {
                &mut p.range16_gkr
            });
            assert!(verify(&p).is_err());
        };
        forge(|t| t.root += F::ONE);
        forge(|t| {
            let last = &mut t.layers.last_mut().unwrap().children;
            assert_ne!(last[0], last[1]);
            last.swap(0, 1);
        });
        forge(|t| {
            let msg = &mut t.layers[1].rounds[0];
            msg[0] += F::ONE;
            msg[1] -= F::ONE;
        });
        forge(|t| {
            t.layers[1].rounds.pop();
        });
    }
}

#[test]
fn nc27_2_equal_sum_out_of_range_and_rehashed_histogram_rejected() {
    use oboro::ir::native_fp::carry_collapse::{
        hash_mu_stack, prove_windowed_bf16_rounding, verify_windowed_bf16_rounding,
        HostRoundingProver,
    };
    let ds = vec![vec![256, 2]; 2];
    let w = build_carry_collapse_witness(&ds, &[-9; 2], 4, &[0x3f80; 2], false).unwrap();
    let oracle = PublicServedOutputOracle::from_cells(
        w.live_rows,
        w.u_limbs,
        w.carry_depth,
        w.cells.clone(),
    )
    .unwrap();
    let tr = || make_transcript(b"nc27-fake-histogram");
    let (proof, opening, _) = prove_windowed_bf16_rounding::<ProductProof>(
        &mut tr(),
        std::slice::from_ref(&w),
        [0x34; 64],
        1,
        &HostRoundingProver,
        |r, z| Ok(vec![eval_diagonals_vw(&ds, r, z)]),
    )
    .unwrap();
    let verify = |p: &SuccinctRoundingProof<ProductProof>| {
        verify_windowed_bf16_rounding(
            &mut tr(),
            std::slice::from_ref(p),
            &proof.weight_values,
            &[&oracle],
        )
    };
    let p = &proof.windows[0];
    assert!(p.range14_gkr.is_none());
    assert_eq!(verify(p).unwrap(), opening);
    // Independently reconstruct the challenge, including the singleton product domain.
    let mut t = tr();
    t.absorb_bytes(b"rfc0018-public-products", &[]).unwrap();
    t.absorb_u64(b"rfc0015-live-rows", p.live_rows as u64)
        .unwrap();
    t.absorb_u64(b"rfc0015-k-width", p.k_width as u64).unwrap();
    t.absorb_bytes(b"rfc0015-carry-regime", &[p.regime as u8])
        .unwrap();
    t.absorb_u64(b"rfc0015-carry-depth", p.carry_depth as u64)
        .unwrap();
    t.absorb_u64(b"rfc0015-u-limbs", p.u_limbs as u64).unwrap();
    t.absorb_phase1_root(b"rounding-witness-root", &p.wit_root)
        .unwrap();
    t.begin_lookup_phase(&p.mu_stack_root, 0).unwrap();
    let alpha: F = t.squeeze_lookup_challenge(b"rfc0015-alpha-16").unwrap();
    let product = |q: &[M31]| q.iter().fold(F::ONE, |r, &x| r * (alpha - F::from_m31(x)));
    let mut q = w.build_range16_queries().unwrap();
    assert_eq!(product(&q), p.range16_gkr.root);
    let sum = q[0].value() + q[1].value();
    assert!(sum >= 65536);
    q[0] = M31::new(65536);
    q[1] = M31::new(sum - 65536);
    let mut bad = p.clone();
    bad.range16_gkr.root = product(&q);
    assert!(matches!(
        verify(&bad),
        Err(IrError::InvalidLookup {
            reason: "range product differs from histogram"
        })
    ));
    // Keep a canonical sparse histogram and total, and recompute its SHA-512.
    let mut bad = p.clone();
    let mut mu = w.mu_16.clone();
    let i = mu.iter().position(|&x| x != M31::ZERO).unwrap();
    mu[i] -= M31::ONE;
    mu[i + 1] += M31::ONE;
    bad.mu_16_sparse = mu
        .iter()
        .enumerate()
        .filter(|(_, x)| **x != M31::ZERO)
        .map(|(i, x)| (i as u16, x.value()))
        .collect();
    bad.mu_stack_root = hash_mu_stack(&mu, &w.mu_14);
    assert!(verify(&bad).is_err());
}

#[test]
fn nc17_17_open_inverse_product_preserving_swap_rejected() {
    // At grid -9 the odd word's open cell is (514, 518). Residuals are 2 and 3.
    let diags = vec![vec![4, 4], vec![5, 4]];
    let served = [0x3f81; 2];
    let e0s = [-9; 2];
    let w = build_carry_collapse_witness(&diags, &e0s, 2, &served, false).unwrap();
    let inverses = [2, 3].map(|x| M31::new(x).inv().unwrap());
    assert_eq!(w.aux, inverses);
    let oracle = build_oracle(&served, &e0s, 2, &[2; 2], w.u_limbs, w.carry_depth);
    let tag = b"nc17-17-open-inverse-swap";
    let (v, mut proof) = prove_and_verify_raw(&w, &oracle, &diags, tag).unwrap();
    // For two rows, swapping the auxiliary entries maps A(s) to A(0)+A(1)-A(s).
    // Their product still inverts 2*3, but neither row has its own inverse.
    let aux = &mut proof.col_evals_at_s[w.u_limbs + 1];
    let swapped = F::from_m31(inverses[0] + inverses[1]) - *aux;
    assert_ne!(*aux, swapped);
    *aux = swapped;
    assert!(matches!(
        verify_succinct_bf16_rounding(&mut make_transcript(tag), &proof, &oracle, v),
        Err(IrError::InvalidCqis {
            reason: "unified rounding sumcheck terminal identity failed"
        })
    ));
}
