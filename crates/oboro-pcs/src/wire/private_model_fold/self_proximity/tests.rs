use super::*;
use crate::{mask_prefix::MaskPrefixLayout, CommittedWitnessRows};
use oboro_core::{ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags};
type F = Ext12M31;

#[test]
fn out_of_range_codeword_passes_but_changed_response_and_swapped_roles_fail() {
    let l = MaskPrefixLayout::new(16, 11, 12, 1950, 1, 3).unwrap();
    let n = 1 << 12;
    let fft = CircleFftPlan::new(12).unwrap();
    let p = l.mask_len();
    let used = p + l.message_len();
    let d = F::DEGREE;
    let mut cols = vec![vec![M31::ZERO; 1 + 2 * d]; n];
    let mut data = vec![M31::ZERO; l.width()];
    data[0] = M31::new(51);
    data[p] = M31::from_i64(-128);
    data[p + 2] = M31::new(127);
    // A genuine low-degree row can encode 333. Self-proximity must accept
    // this input; only a separate range_8 relation may certify signed bytes.
    data[p + 3] = M31::new(333);
    assert!(i8::try_from(333i16).is_err());
    let mut base = vec![M31::ZERO; n];
    fft.forward_eval_m31(&data, &mut base).unwrap();
    for (col, &x) in cols.iter_mut().zip(&base) {
        col[0] = x;
    }
    let mut masks = Vec::new();
    for role in 0..2 {
        let mut row = vec![F::ZERO; l.width()];
        row[0] = F::W;
        row[p] = F::W * F::from_i64(3 + role as i64);
        row[p + role + 1] = F::from_i64(31);
        let mut eval = vec![F::ZERO; n];
        fft.forward_eval_ext(&row, &mut eval).unwrap();
        for (col, x) in cols.iter_mut().zip(eval) {
            let mut bytes = Vec::new();
            x.write_le_bytes(&mut bytes);
            for (j, w) in bytes.chunks_exact(4).enumerate() {
                col[1 + role * d + j] = M31::new(u32::from_le_bytes(w.try_into().unwrap()));
            }
        }
        masks.push(row);
    }
    let salts = || {
        (0..n)
            .map(|i| {
                let mut b = [73; 64];
                b[..4].copy_from_slice(&(i as u32).to_le_bytes());
                b
            })
            .collect()
    };
    let tree = CommittedWitnessRows::commit_columns(43, Redacted::new(cols), salts()).unwrap();
    let (radius, error) = crate::udr::matrix_tuple_bound::<F>(l.width(), n, 2, 1950).unwrap();
    let mut check = PrivateMatrixSelfRegistrationV1::<F> {
        header: ObroHeader {
            version: 2,
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            flags: RegimeFlags::default_zk_cached(),
            payload_len: 0,
        }
        .encode(),
        manifest: [12; 64],
        plan: PrivateSingletonModelPlanV2 {
            registered_ir: [28; 64],
            source_id: 43,
            rows_data: 1,
            epochs: 1,
            raw_draws: 3,
            coefficients: l,
        },
        geometry: Q44SegmentGeometry {
            source_id: 43,
            active_rows: (1 + 2 * d) as u32,
            tree_depth: 12,
            cap_depth: 4,
        },
        root: tree.root(),
        limits: WireLimits::default(),
        draws: 1950,
        radius,
        error,
        field: std::marker::PhantomData,
    };
    let slope = check.begin().unwrap().slope();
    assert_ne!(slope, F::ZERO);
    assert_ne!(slope, F::ONE);
    // Construct independently in ascending polynomial order W + s*online + s²*registration.
    let moment = |s: F| {
        (0..used)
            .map(|i| F::from_m31(data[i]) + s * masks[1][i] + s * s * masks[0][i])
            .collect::<Vec<_>>()
    };
    let response = moment(slope);
    let packet =
        |check: &PrivateMatrixSelfRegistrationV1<F>, tree: &CommittedWitnessRows, row: &[F]| {
            let mut bytes = MARKER.to_vec();
            for &x in row {
                x.write_le_bytes(&mut bytes);
            }
            let q = check.queries(check.begin().unwrap(), &bytes[8..]).unwrap();
            bytes.extend(
                tree.open_q44(4, &q)
                    .unwrap()
                    .encode_segment(check.geometry, &q, &check.limits)
                    .unwrap(),
            );
            (bytes, q)
        };
    let original = |row: &[F]| packet(&check, &tree, row);
    let (bytes, q) = original(&response);
    let honest = check.verify(&bytes).unwrap();
    assert_eq!(
        honest.artifact_sha512(),
        check
            .verify_original_tape(&tree, &masks[0])
            .unwrap()
            .artifact_sha512()
    );
    for cell in [0, p, p + 1] {
        let mut wrong = response.clone();
        wrong[cell] += F::ONE;
        let (forged, other_q) = original(&wrong);
        assert_ne!(other_q, q);
        assert!(matches!(
            check.verify(&forged),
            Err(VerifyError::ModelCodewordConsistencyFailed { .. })
        ));
    }
    let wrong: Vec<_> = (0..used)
        .map(|i| F::from_m31(data[i]) + slope * masks[0][i] + slope * slope * masks[1][i])
        .collect();
    assert!(matches!(
        check.verify(&original(&wrong).0),
        Err(VerifyError::ModelCodewordConsistencyFailed { .. })
    ));
    assert!(matches!(
        check.verify_original_tape(&tree, &masks[1]),
        Err(VerifyError::ModelCodewordConsistencyFailed { .. })
    ));
    let mut noncanonical = bytes.clone();
    noncanonical[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(check.verify(&noncanonical).is_err());
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(check.verify(&extra).is_err());
    assert!(check.verify(&bytes[..bytes.len() - 1]).is_err());
    // Change e+1 data symbols after encoding, then genuinely recommit all
    // columns. Every other data codeword is at distance >= D-(e+1)>e.
    let mut broken = tree.committed_columns().to_vec();
    for col in &mut broken[..=radius] {
        col[0] += M31::ONE;
    }
    let altered = CommittedWitnessRows::commit_columns(43, Redacted::new(broken), salts()).unwrap();
    check.root = altered.root();
    let response = moment(check.begin().unwrap().slope());
    let (forged, raw) = packet(&check, &altered, &response);
    assert!(raw.iter().any(|&i| i <= radius));
    assert!(matches!(
        check.verify(&forged),
        Err(VerifyError::ModelCodewordConsistencyFailed { query_index }) if query_index <= radius
    ));
    eprintln!(
        "OBSP/1 e={radius} d=2 bytes={} error={error:e}",
        bytes.len()
    );
}

#[test]
fn fixed_coin_registration_mask_cancels_the_whole_row_but_a_second_projection_recovers_a_logical_cell(
) {
    use crate::{circle::eval_circle_coeff_row_ext, CirclePoint};
    let g = CirclePoint::subgroup_generator(6).unwrap();
    let pts = [g, g.mul_scalar(63)];
    assert_eq!(pts[0].x, pts[1].x);
    let row = [F::from_i64(7), F::W, F::from_i64(-31), F::ONE];
    let online = [F::W, F::from_i64(12), F::from_i64(23), F::from_i64(-2)];
    let reg = [F::from_i64(8), F::W, F::from_i64(-5), F::ONE];
    let s = F::from_i64(2);
    let y = F::from_i64(4);
    let delta = [-F::from_m31(pts[0].x), F::ZERO, F::ONE, F::ZERO];
    let mix = |w: F, c: F, p: F, s: F| w + s * c + s * s * p;
    let mut changed = [[F::ZERO; 4]; 3];
    for i in 0..4 {
        let dw = delta[i];
        let dc = -dw * y.inv().unwrap();
        let dp = -(dw + s * dc) * (s * s).inv().unwrap();
        changed[0][i] = row[i] + dw;
        changed[1][i] = online[i] + dc;
        changed[2][i] = reg[i] + dp;
        assert_eq!(
            mix(row[i], online[i], reg[i], s),
            mix(changed[0][i], changed[1][i], changed[2][i], s)
        );
        assert_eq!(row[i] + y * online[i], changed[0][i] + y * changed[1][i]);
        assert_eq!(
            [changed[0][i] - dw, changed[1][i] - dc, changed[2][i] - dp],
            [row[i], online[i], reg[i]]
        );
        let q = row[i] + y * online[i];
        let a = mix(row[i], online[i], reg[i], s) - q;
        let b = mix(row[i], online[i], reg[i], F::from_i64(3)) - q;
        let recovered_pad = (b + b - a) * F::from_i64(14).inv().unwrap();
        assert_eq!(q - y * (F::from_i64(9) * recovered_pad - b), row[i]);
    }
    for (old, new) in [row, online, reg].iter().zip(changed) {
        for pt in pts {
            assert_eq!(
                eval_circle_coeff_row_ext(old, 2, pt),
                eval_circle_coeff_row_ext(&new, 2, pt)
            );
        }
    }
}
