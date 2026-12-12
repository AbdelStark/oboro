use super::*;
use crate::native_fp::carry_collapse::{RoundingOutputOracle, MAX_CARRY_DEPTH, MAX_M_TOP};

fn scalar(i: usize) -> F {
    F::from_m31_limbs(std::array::from_fn(|limb| {
        let v = (i * 16 + limb + 3) as u32;
        M31::new(v.wrapping_mul(2_654_435_761).rotate_left(limb as u32))
    }))
}

fn oracle(live: usize, limbs: usize, depth: usize) -> PublicServedOutputOracle {
    let cells = (0..live)
        .map(|i| {
            let (l_start, l_digits) = match i % 4 {
                0 => (MAX_CARRY_DEPTH - 1, [0; 3]),
                1 => (depth - 1, [-127, 0, 0]),
                2 => (depth - 2, [127, 1, 0]),
                _ => (0, [-11, -109, if depth > 2 { -7 } else { 0 }]),
            };
            Bf16RoundingCell {
                l_start,
                l_digits,
                u_top: (17 * i + 3) % (limbs + 1),
                m_top: [1, MAX_M_TOP, 191][(i / 5) % 3],
                mode: [
                    CellBoundaryMode::ClosedOpen,
                    CellBoundaryMode::ClosedClosed,
                    CellBoundaryMode::OpenOpen,
                ][i % 3],
            }
        })
        .collect();
    PublicServedOutputOracle::from_cells(live, limbs, depth, cells).unwrap()
}

// Direct sums of the ten defining expressions. In particular this does
// not use grouped digits, u_top histograms or split equality products.
fn dense(oracle: &PublicServedOutputOracle, points: [&[F]; 4], z: F) -> CellMleEvals {
    let [r, tau, s, lut] = points.map(build_eq_table_lsb);
    let zp = powers(z, oracle.carry_depth);
    let mut out = CellMleEvals {
        v_l: F::ZERO,
        eq_live: F::ZERO,
        h_dtop: F::ZERO,
        h_aux: F::ZERO,
        h_co: F::ZERO,
        h_cc: F::ZERO,
        h_oo: F::ZERO,
        h_ge_u: vec![F::ZERO; oracle.u_limbs],
        h_lt_u: vec![F::ZERO; oracle.u_limbs],
        m_top_minus_one_at_lut16: F::ZERO,
    };
    for (i, c) in oracle.cells().iter().enumerate() {
        let wt = tau[i] * s[i];
        for u in 0..oracle.u_limbs {
            if u >= c.u_top {
                out.h_ge_u[u] += wt;
            } else {
                out.h_lt_u[u] += wt;
            }
        }
        out.m_top_minus_one_at_lut16 += lut[i].scale_m31(M31::new(c.m_top - 1));
        if i >= oracle.live_rows {
            out.h_co += wt;
            continue;
        }
        let wr = r[i] * s[i];
        for (j, &power) in zp.iter().enumerate() {
            let digit = c.l_digit_at(j);
            if digit != 0 {
                out.v_l += (r[i] * power).scale_m31(M31::from_i64(i64::from(digit)));
            }
        }
        out.eq_live += wr;
        out.h_dtop += wr * zp[2 * c.u_top];
        match c.mode {
            CellBoundaryMode::ClosedOpen => out.h_co += wt,
            CellBoundaryMode::ClosedClosed => {
                out.h_cc += wt;
                out.h_aux += (wr * zp[2 * c.u_top]).scale_m31(M31::new(c.m_top));
            }
            CellBoundaryMode::OpenOpen => out.h_oo += wt,
        }
    }
    out
}

fn compare(oracle: &PublicServedOutputOracle, points: &[Vec<F>; 4], z: F) {
    let [r, tau, s, lut] = points.each_ref().map(Vec::as_slice);
    let expected = dense(oracle, [r, tau, s, lut], z);
    let actual = oracle.evaluate_cell_mles(r, z, tau, s, lut).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn public_selectors_match_direct_sums_across_splits_and_partial_blocks() {
    for (live, limbs, depth) in [
        (1, 0, 2),
        (DENSE_ROWS, 4, 11),
        (DENSE_ROWS + 1, 0, 2),
        (1087, 2, 5),
        (1088, 2, 5),
        (1089, 2, 5),
        (4096, 6, 14),
        (8191, 39, MAX_CARRY_DEPTH),
    ] {
        let oracle = oracle(live, limbs, depth);
        let d = oracle.padded_rows().ilog2() as usize;
        let points = std::array::from_fn(|j| (0..d).map(|i| scalar(j * d + i)).collect());
        compare(&oracle, &points, scalar(4 * d));
    }
}

#[test]
fn zero_and_one_coordinates_select_exact_live_and_padded_rows() {
    let oracle = oracle(1089, 4, 11);
    let d = oracle.padded_rows().ilog2();
    let at = |i: usize| {
        (0..d)
            .map(|b| if i & (1 << b) == 0 { F::ZERO } else { F::ONE })
            .collect::<Vec<_>>()
    };
    for i in [0, 1, 2, 63, 64, 1088, 1089, 2047] {
        compare(&oracle, &std::array::from_fn(|_| at(i)), F::ONE);
    }
    compare(&oracle, &[at(1), at(1088), at(64), at(3)], F::ZERO);
}

#[test]
fn malformed_point_and_padding_extents_fail_before_evaluation() {
    let oracle = oracle(1089, 4, 11);
    let cells = oracle.cells();
    let check = |cells, live, points| {
        PublicServedOutputOracle::evaluate_points(cells, live, 4, 11, F::ONE, points)
    };
    let p = &[F::ONE; 11][..];
    for i in 0..4 {
        let mut points = [p; 4];
        points[i] = &p[..10];
        assert!(check(cells, 1089, points).is_err());
    }
    assert!(check(cells, 0, [p; 4]).is_err());
    assert!(check(cells, 1024, [p; 4]).is_err());
    assert!(check(&cells[..1089], 1089, [p; 4]).is_err());
}
