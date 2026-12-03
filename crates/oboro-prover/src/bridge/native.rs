//! Host-side replay of a registered-format projection against a serving capture.

use crate::ProverError;
use core::fmt;
use oboro_core::{ArithmeticProfile, ZeroizeOnDrop};
use oboro_ir::native_fp::{
    bf16_dot, fp8_dot_bf16, mx_dot_bf16, Bf16Unary, NativeFpError, MAX_NATIVE_DOT_LEN,
};
use oboro_zeroize::zeroize_with;

/// Raw matrix or activation operand in stored row order. Scale entries follow
/// the same row order, one per 128 E4M3 lanes or 32 unpacked E2M1 nibbles.
/// The owner erases the initialized values and scales on drop.
#[derive(PartialEq, Eq)]
pub enum NativeOperand {
    Bf16(Vec<u16>),
    /// Scale words are the exact bits of signed binary32 multipliers.
    Fp8 {
        values: Vec<u8>,
        scales: Vec<u32>,
    },
    /// Each value occupies one byte in 0..=15. Scales are OCP E8M0.
    MxFp4 {
        values: Vec<u8>,
        scales: Vec<u8>,
    },
}

impl fmt::Debug for NativeOperand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted:NativeOperand>")
    }
}

impl ZeroizeOnDrop for NativeOperand {
    fn zeroize_in_place(&mut self) {
        match self {
            Self::Bf16(values) => zeroize_with(values, 0),
            Self::Fp8 { values, scales } => {
                values.zeroize_in_place();
                scales.zeroize_in_place();
            }
            Self::MxFp4 { values, scales } => {
                values.zeroize_in_place();
                scales.zeroize_in_place();
            }
        }
    }
}

impl Drop for NativeOperand {
    fn drop(&mut self) {
        self.zeroize_in_place();
    }
}

/// The application supplies this matrix, its dimensions, and the optional unary
/// operation independently of the capture. Each output row uses the same op.
#[derive(Debug)]
pub struct NativeProjection<'a> {
    pub rows: usize,
    pub cols: usize,
    pub weights: &'a NativeOperand,
    pub unary: Option<Bf16Unary>,
}

/// One actual serving input, its BF16 dot results, its final served values and
/// the served greedy winner. Both value arrays use matrix row order, including
/// when the application configures an identity output.
pub struct NativeRequestTrace {
    input: NativeOperand,
    projected: Vec<u16>,
    served: Vec<u16>,
    winner: u32,
}

impl NativeRequestTrace {
    /// Takes ownership of the captured buffers. The projection guard checks
    /// their shapes and contents against the independently configured request.
    pub fn new(input: NativeOperand, projected: Vec<u16>, served: Vec<u16>, winner: u32) -> Self {
        Self {
            input,
            projected,
            served,
            winner,
        }
    }

    pub fn input(&self) -> &NativeOperand {
        &self.input
    }

    pub fn projected(&self) -> &[u16] {
        &self.projected
    }

    pub fn served(&self) -> &[u16] {
        &self.served
    }

    pub fn winner(&self) -> u32 {
        self.winner
    }

    fn erase_outputs(&mut self) {
        zeroize_with(&mut self.projected, 0);
        zeroize_with(&mut self.served, 0);
        self.winner.zeroize_in_place();
    }
}

impl fmt::Debug for NativeRequestTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted:NativeRequestTrace>")
    }
}

impl ZeroizeOnDrop for NativeRequestTrace {
    fn zeroize_in_place(&mut self) {
        self.input.zeroize_in_place();
        self.erase_outputs();
    }
}

impl Drop for NativeRequestTrace {
    fn drop(&mut self) {
        self.erase_outputs();
        // The input has its own erasing destructor.
    }
}

impl NativeOperand {
    fn has_shape(&self, profile: ArithmeticProfile, rows: usize, cols: usize) -> bool {
        let Some(cells) = rows.checked_mul(cols) else {
            return false;
        };
        match (profile, self) {
            (ArithmeticProfile::NativeBf16Ziv, Self::Bf16(values)) => values.len() == cells,
            (ArithmeticProfile::NativeFp8Ziv, Self::Fp8 { values, scales }) => {
                cols % 128 == 0 && values.len() == cells && scales.len() == cells / 128
            }
            (ArithmeticProfile::NativeMxfp4Ziv, Self::MxFp4 { values, scales }) => {
                cols % 32 == 0 && values.len() == cells && scales.len() == cells / 32
            }
            _ => false,
        }
    }

    fn project_row(&self, input: &Self, index: usize, cols: usize) -> Result<u16, NativeFpError> {
        // check_request established the dimensions for every slice, including
        // the scale rows and the total product on the current host.
        fn row<T>(matrix: &[T], index: usize, width: usize) -> &[T] {
            &matrix[index * width..(index + 1) * width]
        }
        match (self, input) {
            (Self::Bf16(w), Self::Bf16(x)) => Ok(bf16_dot(x, row(w, index, cols))?.bits),
            (
                Self::Fp8 {
                    values: w,
                    scales: sw,
                },
                Self::Fp8 {
                    values: x,
                    scales: sx,
                },
            ) => fp8_dot_bf16(x, row(w, index, cols), sx, row(sw, index, cols / 128)),
            (
                Self::MxFp4 {
                    values: w,
                    scales: sw,
                },
                Self::MxFp4 {
                    values: x,
                    scales: sx,
                },
            ) => mx_dot_bf16(x, row(w, index, cols), sx, row(sw, index, cols / 32)),
            _ => Err(NativeFpError::Shape),
        }
    }
}

pub(super) fn check_request(
    expected_profile: ArithmeticProfile,
    projection: &NativeProjection<'_>,
    expected_input: &NativeOperand,
    trace: &NativeRequestTrace,
) -> Result<(), ProverError> {
    let rows = projection.rows;
    let cols = projection.cols;
    if rows == 0
        || !(1..=MAX_NATIVE_DOT_LEN).contains(&cols)
        || !projection.weights.has_shape(expected_profile, rows, cols)
        || !expected_input.has_shape(expected_profile, 1, cols)
        || &trace.input != expected_input
        || trace.projected.len() != rows
        || trace.served.len() != rows
    {
        return Err(ProverError::ServingDriftDetected);
    }

    let mut best = i32::MIN;
    let mut winner = 0;
    for (index, (&projected, &served)) in trace.projected.iter().zip(&trace.served).enumerate() {
        let reference = projection
            .weights
            .project_row(expected_input, index, cols)
            .map_err(|_| ProverError::ServingDriftDetected)?;
        if projected != reference {
            return Err(ProverError::ServingDriftDetected);
        }
        match projection.unary {
            Some(op) => op
                .check(reference, served)
                .map_err(|_| ProverError::ServingDriftDetected)?,
            None if served != reference => return Err(ProverError::ServingDriftDetected),
            None => {}
        }
        // Both admission paths require finite BF16. The magnitudes increase
        // with real magnitude; both zero encodings receive key zero.
        let magnitude = i32::from(served & 0x7fff);
        let key = if served & 0x8000 == 0 {
            magnitude
        } else {
            -magnitude
        };
        if key > best {
            best = key;
            winner = index;
        }
    }
    if usize::try_from(trace.winner).ok() != Some(winner) {
        return Err(ProverError::ServingDriftDetected);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{ErrorCode, OboroErrorCode};

    use ArithmeticProfile::{NativeBf16Ziv as BF16, NativeFp8Ziv as FP8, NativeMxfp4Ziv as MX};

    fn drift(result: Result<(), ProverError>) {
        let error = result.unwrap_err();
        assert!(matches!(error, ProverError::ServingDriftDetected));
        assert_eq!(error.code(), ErrorCode::PRVR_004);
    }

    #[test]
    fn rounds_once_and_checks_losing_rows_and_exact_inputs() {
        // 1 + 1/256 + 1/256 = the successor of 1 in BF16. Rounding
        // separately on each addition would yield 1 twice.
        let weights = NativeOperand::Bf16(vec![0x3f80, 0x3b80, 0x3b80, 0xbf80, 0xbf80, 0xbf80]);
        let input = NativeOperand::Bf16(vec![0x3f80; 3]);
        let projection = NativeProjection {
            weights: &weights,
            rows: 2,
            cols: 3,
            unary: None,
        };
        let expected = vec![0x3f81, 0xc040];
        let mut trace = NativeRequestTrace::new(
            NativeOperand::Bf16(vec![0x3f80; 3]),
            expected.clone(),
            expected,
            0,
        );
        check_request(BF16, &projection, &input, &trace).unwrap();
        trace.projected[0] = 0x3f80;
        drift(check_request(BF16, &projection, &input, &trace));
        trace.projected[0] = 0x3f81;
        for invalid in [0xc041, 0xff80, 0x7f81] {
            trace.served[1] = invalid;
            drift(check_request(BF16, &projection, &input, &trace));
        }
        trace.served[1] = 0xc040;
        trace.input = NativeOperand::Bf16(vec![0x4000; 3]);
        trace.projected.copy_from_slice(&[0x4001, 0xc0c0]);
        trace.served.copy_from_slice(&trace.projected);
        drift(check_request(BF16, &projection, &input, &trace));
    }

    #[test]
    fn compares_finite_signed_logits_and_retains_first_zero() {
        // Minimum subnormal times [-1,-1/2,0,-2] -> [-min,-0,+0,-2min].
        let weights = NativeOperand::Bf16(vec![0xbf80, 0xbf00, 0, 0xc000]);
        let projection = NativeProjection {
            weights: &weights,
            rows: 4,
            cols: 1,
            unary: None,
        };
        let input = NativeOperand::Bf16(vec![1]);
        let bits = vec![0x8001, 0x8000, 0x0000, 0x8002];
        let mut trace =
            NativeRequestTrace::new(NativeOperand::Bf16(vec![1]), bits.clone(), bits, 1);
        check_request(BF16, &projection, &input, &trace).unwrap();
        for wrong_winner in [0, 2, 3, u32::MAX] {
            trace.winner = wrong_winner;
            drift(check_request(BF16, &projection, &input, &trace));
        }
        trace.winner = 1;
        trace.served[1] = 0; // A numeric tie preserves the winner, but the raw dot still differs.
        drift(check_request(BF16, &projection, &input, &trace));
    }

    #[test]
    fn winner_uses_the_admitted_served_values_of_the_authorized_unary() {
        // sigmoid(-3/512) is within half its served ULP at both neighbors of this binade.
        let weights = NativeOperand::Bf16(vec![0xbbc0; 2]);
        let input = NativeOperand::Bf16(vec![0x3f80]);
        let projection = NativeProjection {
            weights: &weights,
            rows: 2,
            cols: 1,
            unary: Some(Bf16Unary::Sigmoid),
        };
        let mut trace = NativeRequestTrace::new(
            NativeOperand::Bf16(vec![0x3f80]),
            vec![0xbbc0; 2],
            vec![0x3eff, 0x3f00],
            1,
        );
        check_request(BF16, &projection, &input, &trace).unwrap();
        trace.winner = 0;
        drift(check_request(BF16, &projection, &input, &trace));
        trace.served.swap(0, 1);
        check_request(BF16, &projection, &input, &trace).unwrap();
        trace.served[1] = 0x3efd; // Two steps below the lowest admitted value in a losing row.
        drift(check_request(BF16, &projection, &input, &trace));
        trace.served[1] = 0x3f00;
        trace.projected[1] = 0;
        drift(check_request(BF16, &projection, &input, &trace));
        trace.projected[1] = 0xbbc0;
        let different_op = NativeProjection {
            unary: Some(Bf16Unary::Exp),
            ..projection
        };
        drift(check_request(BF16, &different_op, &input, &trace));
    }

    #[test]
    fn fp8_checks_signed_scales_per_tile_and_row() {
        let operand = || NativeOperand::Fp8 {
            values: vec![0x38; 256],
            scales: vec![0x3f80_0000, 0x4000_0000],
        };
        let weights = NativeOperand::Fp8 {
            values: vec![0x38; 512],
            scales: vec![0x3f80_0000, 0x3f00_0000, 0xbf80_0000, 0x3f80_0000],
        };
        let projection = NativeProjection {
            weights: &weights,
            rows: 2,
            cols: 256,
            unary: None,
        };
        let mut trace =
            NativeRequestTrace::new(operand(), vec![0x4380, 0x4300], vec![0x4380, 0x4300], 0);
        check_request(FP8, &projection, &operand(), &trace).unwrap();
        drift(check_request(MX, &projection, &operand(), &trace));
        drift(check_request(BF16, &projection, &operand(), &trace));
        if let NativeOperand::Fp8 { scales, .. } = &mut trace.input {
            scales.swap(0, 1);
        }
        drift(check_request(FP8, &projection, &operand(), &trace));

        for (invalid, bad_scale) in [(0x7f, 0x3f80_0000), (0, 0x7f80_0000)] {
            let mut values = vec![0x38; 512];
            values[511] = invalid;
            let bad = NativeOperand::Fp8 {
                values,
                scales: vec![0x3f80_0000, 0x3f00_0000, 0xbf80_0000, bad_scale],
            };
            let proj = NativeProjection {
                weights: &bad,
                ..projection
            };
            trace.input = operand();
            drift(check_request(FP8, &proj, &operand(), &trace));
        }
    }

    #[test]
    fn mx_checks_each_e8m0_block_nibble_and_geometry() {
        let operand = || NativeOperand::MxFp4 {
            values: vec![2; 64],
            scales: vec![127, 128],
        };
        let weights = NativeOperand::MxFp4 {
            values: vec![2; 128],
            scales: vec![127, 126, 127, 127],
        };
        let projection = NativeProjection {
            weights: &weights,
            rows: 2,
            cols: 64,
            unary: None,
        };
        let trace =
            NativeRequestTrace::new(operand(), vec![0x4280, 0x42c0], vec![0x4280, 0x42c0], 1);
        check_request(MX, &projection, &operand(), &trace).unwrap();
        for (code, scale) in [(16, 127), (2, 255)] {
            let mut values = vec![2; 128];
            values[127] = code;
            let bad = NativeOperand::MxFp4 {
                values,
                scales: vec![127, 126, 127, scale],
            };
            let proj = NativeProjection {
                weights: &bad,
                ..projection
            };
            drift(check_request(MX, &proj, &operand(), &trace));
        }
        for (rows, cols) in [(0, 64), (1, 128), (2, 63), (2, 0), (usize::MAX, 64)] {
            let proj = NativeProjection {
                rows,
                cols,
                ..projection
            };
            drift(check_request(MX, &proj, &operand(), &trace));
        }
        let no_weight_scales = NativeOperand::MxFp4 {
            values: vec![2; 128],
            scales: vec![],
        };
        let proj = NativeProjection {
            weights: &no_weight_scales,
            ..projection
        };
        drift(check_request(MX, &proj, &operand(), &trace));
    }

    #[test]
    fn capture_formats_and_erases_operand_scale_and_output_storage() {
        for input in [
            NativeOperand::Bf16(vec![0x51ab]),
            NativeOperand::Fp8 {
                values: vec![71],
                scales: vec![0xfeedabcd],
            },
            NativeOperand::MxFp4 {
                values: vec![10],
                scales: vec![91],
            },
        ] {
            let mut trace = NativeRequestTrace::new(input, vec![0x4321], vec![0x5432], 1234);
            assert_eq!(format!("{trace:?}"), "<redacted:NativeRequestTrace>");
            assert_eq!(format!("{:?}", trace.input), "<redacted:NativeOperand>");
            trace.zeroize_in_place();
            assert_eq!(
                (&trace.projected, &trace.served, trace.winner),
                (&vec![0], &vec![0], 0)
            );
            match &trace.input {
                NativeOperand::Bf16(values) => assert_eq!(values, &[0]),
                NativeOperand::Fp8 { values, scales } => {
                    assert_eq!(values, &[0]);
                    assert_eq!(scales, &[0]);
                }
                NativeOperand::MxFp4 { values, scales } => {
                    assert_eq!(values, &[0]);
                    assert_eq!(scales, &[0]);
                }
            }
        }
    }
}
