use super::*;
use crate::{
    mask_prefix::MaskPrefixLayout,
    wire::{ObmCertificate, ObmDecodeMode, PrivateDigitProjectionV2, PrivateTokenQ44SourceV2},
    CommittedWitnessRows,
};
use oboro_core::{
    wire::{IoDescriptors, PrivateInferenceInputV2},
    Ext12M31, ExtensionField,
};
#[path = "../../../../../../tests/support/private_v2.rs"]
mod private_v2;

const LOG: u32 = 12;
const N: usize = 1 << LOG;
const ROWS: usize = 2;
const DRAW: usize = 900;
const ID: u32 = 992;
fn source(id: u32, data: &[Vec<M31>], rows: usize, salt: u8) -> CommittedWitnessRows {
    let fft = CircleFftPlan::new(LOG).unwrap();
    let mut cols = vec![vec![M31::ZERO; rows]; N];
    let mut code = vec![M31::ZERO; N];
    for (i, r) in data.iter().enumerate() {
        fft.forward_eval_m31(r, &mut code).unwrap();
        for (col, &x) in cols.iter_mut().zip(&code) {
            col[i] = x;
        }
    }
    // Explicit deterministic padding and salts are private test data only.
    let salts = (0..N)
        .map(|i| {
            let mut b = [salt; 64];
            b[..4].copy_from_slice(&(i as u32).to_le_bytes());
            b
        })
        .collect();
    CommittedWitnessRows::commit_columns(id, Redacted::new(cols), salts).unwrap()
}
struct Setup {
    io: PrivateInferenceInputV2,
    obm: Vec<u8>,
    gate: PrivateDigitProjectionV2,
    token: PrivateTokenQ44SourceV2,
}
impl Setup {
    fn new(model: [u8; 64], q: usize) -> Self {
        let (mut io, template) = private_v2::manifest_inputs();
        let mut m = ObmCertificate::from_obm_bytes(template, ObmDecodeMode::VerifierOnly).unwrap();
        let token = PrivateTokenQ44SourceV2 {
            source_id: 952,
            layout: MaskPrefixLayout::new(64, 7, LOG, 0, 1, 2).unwrap(),
            cap_depth: 4,
            draws: 2,
        };
        let gate = PrivateDigitProjectionV2 {
            source_id: m.sources[0].source_id,
            block_id: 7,
            groups: 2,
            input_width: 8,
            output_width: 4,
        };
        let layout = MaskPrefixLayout::new(16, 10, LOG, q, 1, 2).unwrap();
        m.blueprint.ir_static_digest =
            PrivateTokenFoldVerifierV2::registered_ir(&[33; 64], 951, token);
        m.blueprint.q_cert = q as u32;
        m.blueprint.q_open = 2;
        m.blueprint.epochs_p = 1;
        m.blueprint.r_rand = layout.mask_len() as u32;
        m.blueprint.uniform_log_cols_m0 = 10;
        m.blueprint.blowup_bits = 2;
        m.sources[0].rows_data = ROWS as u32;
        m.sources[0].cols_msg = 16;
        m.sources[0].rows_mask = (2 * Ext12M31::DEGREE) as u32;
        m.sources[0].root = model;
        let obm = m.to_verifier_obm_bytes().unwrap();
        io.statement.ir_static_digest = m.blueprint.ir_static_digest;
        io.statement.model_manifest_digest = sha512(&obm);
        io.statement.e_epoch = 0;
        io.token_sources.truncate(1);
        let IoDescriptors::PZk(req) = &mut io.statement.io_descriptors else {
            unreachable!()
        };
        req.truncate(1);
        Self {
            io,
            obm,
            gate,
            token,
        }
    }
    fn verifier(&self) -> PrivateTokenFoldVerifierV2<'_> {
        PrivateTokenFoldVerifierV2::from_verifier_manifest(
            &self.io,
            &self.obm,
            [33; 64],
            self.gate,
            951,
            self.token,
            &WireLimits::default(),
        )
        .unwrap()
    }
}
fn packet(
    check: &PrivateMatrixCenterCheckV1,
    prefix: &[u8],
    model: &CommittedWitnessRows,
    approved: &CommittedWitnessRows,
) -> Vec<u8> {
    let q = check.queries(prefix).unwrap();
    let mut bytes = MARKER.to_vec();
    bytes.extend(prefix);
    for (src, geom) in [(model, check.geometry), (approved, check.center_geometry())] {
        let bundle = src.open_q44(geom.cap_depth, &q).unwrap();
        bytes.extend(bundle.encode_segment(geom, &q, &check.limits).unwrap());
    }
    bytes
}
#[test]
fn original_source_matches_exact_approved_center_only_through_a_mask_prefix_difference() {
    let seed = Setup::new([76; 64], DRAW);
    let id = seed.gate.source_id;
    let layout = MaskPrefixLayout::new(16, 10, LOG, DRAW, 1, 2).unwrap();
    let p = layout.mask_len();
    let mut reference = vec![vec![M31::ZERO; layout.width()]; ROWS];
    let mut candidate = reference.clone();
    let mut prefix = Vec::new();
    for i in 0..ROWS {
        for j in 0..p {
            let d = M31::new((1 + i * 3 + j * 5) as u32);
            reference[i][j] = M31::new((9 + i + j * 7) as u32);
            candidate[i][j] = reference[i][j] + d;
            prefix.extend(d.value().to_le_bytes());
        }
        for j in 0..16 {
            let x = M31::from_i64((i * 16 + j) as i64 - 15);
            reference[i][p + j] = x;
            candidate[i][p + j] = x;
        }
    }
    let approved = source(ID, &reference, ROWS, 11);
    let center = ApprovedMatrixCenterV1 {
        source_id: ID,
        root: approved.root(),
    };
    let model = source(id, &candidate, ROWS + 24, 13);
    let setup = Setup::new(model.root(), DRAW);
    let v = setup.verifier();
    let check = PrivateMatrixCenterCheckV1::new(&v, center, ROWS * N).unwrap();
    let bytes = packet(&check, &prefix, &model, &approved);
    let out = check.verify(&bytes).unwrap();
    assert_eq!(out.radius(), 1023);
    assert_eq!(*out.artifact_sha512(), sha512(&bytes));
    out.check_source(&v, center).unwrap();
    // A genuine alternate model encodes a different signed logical weight.
    // Both paths and the tested prefix polynomial are valid; the equation fails.
    candidate[0][p] += M31::ONE;
    let changed = source(id, &candidate, ROWS + 24, 14);
    let changed_setup = Setup::new(changed.root(), DRAW);
    let changed_verifier = changed_setup.verifier();
    let chk = PrivateMatrixCenterCheckV1::new(&changed_verifier, center, ROWS * N).unwrap();
    let forged = packet(&chk, &prefix, &changed, &approved);
    assert!(matches!(
        chk.verify(&forged),
        Err(VerifyError::ModelCodewordConsistencyFailed { .. })
    ));
    assert!(check
        .verify(&bytes)
        .unwrap()
        .check_source(&changed_verifier, center)
        .is_err());
    let mut switched = prefix.clone();
    switched[..4].copy_from_slice(&0u32.to_le_bytes());
    assert_ne!(
        check.queries(&prefix).unwrap(),
        check.queries(&switched).unwrap()
    );
    assert!(matches!(
        check.verify(&packet(&check, &switched, &model, &approved)),
        Err(VerifyError::ModelCodewordConsistencyFailed { .. })
    ));
    let mut unrelated = bytes.clone();
    unrelated[5] = 1;
    assert!(check.verify(&unrelated).is_err());
    assert!(check.verify(&bytes[..bytes.len() - 1]).is_err());
    unrelated = bytes.clone();
    unrelated.push(0);
    assert!(check.verify(&unrelated).is_err());
    let low = Setup::new(model.root(), 2);
    assert!(PrivateMatrixCenterCheckV1::new(&low.verifier(), center, ROWS * N).is_err());
    assert!(PrivateMatrixCenterCheckV1::new(&v, center, ROWS * N - 1).is_err());
    eprintln!(
        "reference-center N={N} rows={ROWS} q={DRAW} e=1023 bytes={}",
        bytes.len()
    );
}

#[test]
fn shared_prefix_translation_hides_the_data_only_with_a_joint_lifetime_budget() {
    use crate::{circle::eval_circle_coeff_row, CirclePoint};
    // One logical coefficient follows the three base prefix coefficients.
    // The fourth independent point would reveal the complete four-scalar row.
    let gen = CirclePoint::subgroup_generator(6).unwrap();
    let pts = [0, 1, 2, 3].map(|q| gen.mul_scalar(2 * q + 1));
    fn solve<const N: usize>(mut a: [[M31; N]; N], mut rhs: [M31; N]) -> [M31; N] {
        for i in 0..N {
            let j = (i..N)
                .find(|&r| a[r][i] != M31::ZERO)
                .expect("independent test points");
            a.swap(i, j);
            rhs.swap(i, j);
            let inv = a[i][i].inv().unwrap();
            for x in &mut a[i] {
                *x *= inv;
            }
            rhs[i] *= inv;
            let pivot = a[i];
            let pivot_rhs = rhs[i];
            for (r, row) in a.iter_mut().enumerate() {
                if r != i {
                    let t = row[i];
                    for (cell, value) in row.iter_mut().zip(pivot) {
                        *cell -= t * value;
                    }
                    rhs[r] -= t * pivot_rhs;
                }
            }
        }
        rhs
    }
    let basis = |p: CirclePoint| [M31::ONE, p.y, p.x, p.y * p.x];
    let obs = |r: &[M31; 4], q| eval_circle_coeff_row(r, 2, pts[q]);
    let center = [3, 8, 2, 31].map(M31::new);
    let mut candidate = center;
    for (i, x) in candidate[..3].iter_mut().enumerate() {
        *x += M31::new((i + 9) as u32);
    }
    let diff = std::array::from_fn::<_, 4, _>(|i| candidate[i] - center[i]);
    let translate = |value: M31| {
        let a = std::array::from_fn(|i| std::array::from_fn(|j| basis(pts[i])[j]));
        let d = solve::<3>(a, std::array::from_fn(|i| -value * basis(pts[i])[3]));
        [d[0], d[1], d[2], value]
    };
    let d = translate(M31::new(47));
    let back = translate(-M31::new(47));
    let moved = |r: &[M31; 4]| std::array::from_fn(|i| r[i] + d[i]);
    assert_eq!(
        std::array::from_fn::<_, 4, _>(|i| moved(&candidate)[i] - moved(&center)[i]),
        diff
    );
    for r in [&candidate, &center] {
        for q in 0..3 {
            assert_eq!(obs(r, q), obs(&moved(r), q));
        }
        assert_eq!(
            std::array::from_fn::<_, 4, _>(|i| moved(r)[i] + back[i]),
            *r
        );
    }
    // The verifier saw candidate observations at three points and one extra
    // independent center point from a different use. The disclosed difference
    // converts that extra center observation into a fourth candidate equation.
    let observations = [
        obs(&candidate, 0),
        obs(&candidate, 1),
        obs(&candidate, 2),
        obs(&center, 3) + obs(&diff, 3),
    ];
    assert_eq!(solve(pts.map(basis), observations), candidate);
}
