//! One fixed query set and nonzero projection coin; all inputs are public test vectors.
use super::*;

const POINTS: [usize; 3] = [2, 11, 253];

// Translate the original four prefix tapes to keep every opened symbol unchanged,
// then compensate the full physical difference using independent extension PSCs.
fn translate<F: ExtensionField>(
    token: &[Vec<M31>],
    target: &[Vec<M31>],
    masks: &[Vec<M31>],
    y: F,
) -> (Vec<Vec<M31>>, Vec<Vec<M31>>) {
    let mut next = token.to_vec();
    let mut psc = masks.to_vec();
    let start = assignment().layout.mask_len();
    let gen = CirclePoint::subgroup_generator(u32::from(DEPTH) + 1).unwrap();
    let p = POINTS.map(|q| gen.mul_scalar(2 * q as u64 + 1));
    let dx = [p[1].x - p[0].x, p[2].x - p[0].x];
    let dy = [p[1].y - p[0].y, p[2].y - p[0].y];
    let inv = (dy[0] * dx[1] - dy[1] * dx[0]).inv().unwrap();
    let neg_y_inv = -y.inv().unwrap();
    for (row, want) in next.iter_mut().zip(target) {
        row[start..start + T].copy_from_slice(&want[start..start + T]);
    }
    let before = physical_columns(token, DEPTH);
    let after = physical_columns(&next, DEPTH);
    for (r, row) in next.iter_mut().enumerate() {
        // First three basis elements are 1,y,x. Three distinct Circle points
        // cannot lie on a line; this also works with a conjugate point in Q.
        let d = POINTS.map(|q| before[q][r] - after[q][r]);
        let sy = ((d[1] - d[0]) * dx[1] - (d[2] - d[0]) * dx[0]) * inv;
        let sx = (dy[0] * (d[2] - d[0]) - dy[1] * (d[1] - d[0])) * inv;
        row[0] += d[0] - sy * p[0].y - sx * p[0].x;
        row[1] += sy;
        row[2] += sx;
        for (c, &v) in row.iter().enumerate() {
            let diff = neg_y_inv.scale_m31(v - token[r][c]);
            for (limb, shift) in unpack(diff).into_iter().enumerate() {
                psc[r * F::DEGREE + limb][c] += shift;
            }
        }
    }
    (next, psc)
}

fn masked<F: ExtensionField>(t: &[Vec<M31>], p: &[Vec<M31>], y: F) -> Vec<Vec<F>> {
    t.iter()
        .enumerate()
        .map(|(r, row)| {
            row.iter()
                .enumerate()
                .map(|(c, &v)| {
                    F::from_m31(v)
                        + y * pack::<F>(p[r * F::DEGREE..(r + 1) * F::DEGREE].iter().map(|l| l[c]))
                })
                .collect()
        })
        .collect()
}

fn run<F: ExtensionField>(y: F) {
    let g = 2;
    let t = materials::<F>(g);
    let start = assignment().layout.mask_len();
    let masks = &t.base.witness[g * T + (g + 2) * F::DEGREE..];
    let mut target = t.token.clone();
    // Distinct stream of the same bucket, distinct boundary and selected outputs.
    for row in &mut target {
        row[start..start + T].fill(M31::ZERO);
    }
    target[0][start..start + 19].fill(M31::ONE);
    target[1][start + 11..start + 19].fill(M31::ONE);
    target[2][start + 13] = M31::ONE;
    target[2][start + 17] = M31::ONE;
    for (i, w) in target[3][start..start + 19].iter_mut().enumerate() {
        *w = M31::new(72 + 3 * i as u32);
    }
    let (b, p) = translate(&t.token, &target, masks, y);
    assert_eq!(masked(&t.token, masks, y), masked(&b, &p, y));
    for (a, b) in [(&t.token[..], &b[..]), (masks, &p[..])] {
        let a = physical_columns(a, DEPTH);
        let b = physical_columns(b, DEPTH);
        for q in POINTS {
            assert_eq!(a[q], b[q]);
        }
    }
    assert_eq!(
        translate(&b, &t.token, &p, y),
        (t.token.clone(), masks.to_vec())
    );

    let coord = start + 8;
    let a = F::from_m31(t.token[0][coord]);
    let token = F::from_m31(t.token[3][coord]);
    let mask = pack::<F>(masks[..F::DEGREE].iter().map(|l| l[coord]));
    let first = token + y * mask;
    // Same physical block used for two roles: subtract the masked flags/IDs.
    assert_eq!(first - (a + y * mask), token - a);
    // A second release with a different nonzero projection recovers the clear token.
    let z = y + F::ONE;
    let second = token + z * mask;
    assert_eq!((z * first - y * second) * (z - y).inv().unwrap(), token);
}
#[test]
fn nc_token_psc_fixed_coin_joint_translation_and_reused_block_disclosure() {
    run::<Ext12M31>(Ext12M31::W);
    let mut w = [0; 64];
    w[4] = 1;
    run::<Ext16M31>(Ext16M31::read_le_bytes(&w).unwrap());
}
