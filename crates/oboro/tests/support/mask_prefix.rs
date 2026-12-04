use oboro_core::{
    secret::{EntropyError, EntropySource},
    Ext12M31, M31,
};
use oboro_pcs::{mask_prefix::MaskPrefixLayout, CircleFftPlan};

// Deterministic coefficient tapes for basis tests.
struct Words(std::array::IntoIter<u32, 3>);

impl EntropySource for Words {
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
        dst.copy_from_slice(&self.0.next().expect("exact mask dimension").to_le_bytes());
        Ok(())
    }
}

#[test]
fn nc_mask_prefix_preserves_rank_and_rejects_insufficient_lifetime_capacity() {
    // Registration and two epochs consume three columns in total. The five
    // message coefficients do not start at a power-of-two boundary.
    let layout = MaskPrefixLayout::new(5, 3, 5, 1, 2, 1).unwrap();
    let fft = CircleFftPlan::new(layout.log_domain()).unwrap();
    let message = [2, 5, 7, 11, 13].map(M31::new);
    let weights = [3, 4, 1, 8, 2].map(Ext12M31::from_i64);
    let lifted = layout.lift_weights(&weights).unwrap();
    let expected_claim = message
        .iter()
        .zip(weights)
        .fold(Ext12M31::ZERO, |s, (&m, w)| s + w.scale_m31(m));
    let encode = |tape: [u32; 3]| {
        let row = layout
            .encode_row(&message, &mut Words(tape.into_iter()))
            .unwrap();
        let physical_claim = row
            .expose_secret()
            .iter()
            .zip(&lifted)
            .fold(Ext12M31::ZERO, |s, (&m, w)| s + w.scale_m31(m));
        assert_eq!(physical_claim, expected_claim);
        let mut encoded = vec![M31::ZERO; fft.domain_size()];
        fft.forward_eval_m31(row.expose_secret(), &mut encoded)
            .unwrap();
        encoded
    };
    let origin = encode([0; 3]);
    let columns = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(|tape| {
        encode(tape)
            .iter()
            .zip(&origin)
            .map(|(&x, &y)| x - y)
            .collect::<Vec<_>>()
    });
    let [a, b, c] = &columns;
    for i in 0..origin.len() {
        for j in i + 1..origin.len() {
            for k in j + 1..origin.len() {
                let det = a[i] * (b[j] * c[k] - b[k] * c[j]) - b[i] * (a[j] * c[k] - a[k] * c[j])
                    + c[i] * (a[j] * b[k] - a[k] * b[j]);
                assert_ne!(det, M31::ZERO);
            }
        }
    }
    // A fourth draw rounds up to five mask coefficients. A width-eight
    // commitment could no longer bind all five logical message coefficients.
    assert!(MaskPrefixLayout::new(5, 3, 5, 1, 3, 1).is_err());
    assert!(layout.lift_weights(&weights[..4]).is_err());
}
