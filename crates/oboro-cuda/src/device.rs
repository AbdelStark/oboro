//! Safe synchronous dispatch to an authenticated device image.

use crate::gemv_tc::{check_dot_lengths, check_shape, reserved_vec};
use crate::{circle_merkle, CudaError, FftDirection, GpuKernelBackend};
use oboro_core::{Ext12M31, Ext16M31, ExtensionField, Redacted, M31, M31_PRIME};
use oboro_cuda_sys::{CudaDevice, DeviceError};
use oboro_pcs::circle::CircleFftPlan;

/// An opened CUDA device capable of running the embedded kernel image.
/// Construction fails when the driver, device architecture or image is unavailable.
pub struct CudaKernelBackend {
    device: CudaDevice,
}

impl CudaKernelBackend {
    pub fn open(ordinal: u32) -> Result<Self, CudaError> {
        Ok(Self {
            device: CudaDevice::open(ordinal).map_err(device_error)?,
        })
    }

    /// Compute capability of the device reported by the CUDA driver (90 for Hopper).
    pub fn sm(&self) -> u32 {
        self.device.sm()
    }

    /// Device model as reported by cuDeviceGetName.
    pub fn name(&self) -> &str {
        self.device.name()
    }

    fn gemv<F: ExtensionField, const D: usize>(
        &self,
        x: &[F],
        weights: &[i8],
        cols: usize,
        to_limbs: fn(F) -> [M31; D],
        from_limbs: fn([M31; D]) -> F,
    ) -> Result<Vec<F>, CudaError> {
        check_shape(x.len(), weights.len(), cols)?;
        let output_words = cols.checked_mul(D).ok_or(CudaError::AllocationFailed)?;
        let mut coordinates = Redacted::new(reserved_vec(x.len() * D)?);
        for &value in x {
            coordinates
                .expose_secret_mut()
                .extend(to_limbs(value).map(M31::value));
        }
        let raw = Redacted::new(
            self.device
                .gemv(coordinates.expose_secret(), weights, cols, D)
                .map_err(device_error)?,
        );
        let raw = raw.expose_secret();
        if raw.len() != output_words || raw.iter().any(|&v| v >= M31_PRIME) {
            return Err(CudaError::KernelLaunchFailed {
                reason: "noncanonical GEMV result or incorrect output length",
            });
        }
        let mut result = reserved_vec(cols)?;
        for row in raw.chunks_exact(D) {
            result.push(from_limbs(std::array::from_fn(|i| M31::new(row[i]))));
        }
        Ok(result)
    }
}

impl GpuKernelBackend for CudaKernelBackend {
    fn tensor_core_split_gemv_ext12(
        &self,
        x: &[Ext12M31],
        weights: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        self.gemv(
            x,
            weights,
            cols,
            Ext12M31::to_m31_limbs,
            Ext12M31::from_m31_limbs,
        )
    }
    fn tensor_core_split_gemv_ext16(
        &self,
        x: &[Ext16M31],
        weights: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        self.gemv(
            x,
            weights,
            cols,
            Ext16M31::to_m31_limbs,
            Ext16M31::from_m31_limbs,
        )
    }

    fn circle_fft_batch_m31(
        &self,
        rows: &mut [M31],
        row_len: usize,
        direction: FftDirection,
    ) -> Result<(), CudaError> {
        let log = circle_merkle::circle_log(rows.len(), row_len)?;
        self.device
            .check_circle_len(rows.len(), row_len)
            .map_err(device_error)?;
        if rows.is_empty() {
            return Ok(());
        }
        let plan = CircleFftPlan::new(log).map_err(circle_merkle::circle_error)?;
        let twiddles = match direction {
            FftDirection::Forward => plan.forward_twiddles(),
            FftDirection::Inverse => plan.inverse_twiddles(),
        };
        let mut table = reserved_vec(twiddles.len())?;
        table.extend(twiddles.iter().map(|t| t.value()));
        let mut words = canonical_words(rows)?;
        self.device
            .circle_fft(
                words.expose_secret_mut(),
                row_len,
                direction == FftDirection::Inverse,
                &table,
            )
            .map_err(device_error)?;
        if words.expose_secret().iter().any(|&v| v >= M31_PRIME) {
            return Err(CudaError::KernelLaunchFailed {
                reason: "noncanonical Circle FFT output",
            });
        }
        for (out, &v) in rows.iter_mut().zip(words.expose_secret()) {
            *out = M31::new(v);
        }
        Ok(())
    }

    fn sha512_merkle_layer(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        circle_merkle::check_parents(children.len(), out.len())?;
        self.device
            .sha512_parents(children, out)
            .map_err(device_error)
    }

    fn sha512_salted_leaves(
        &self,
        source_id: u32,
        active_rows: u32,
        first_col: u64,
        columns: &[M31],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), CudaError> {
        circle_merkle::check_leaves(
            active_rows,
            first_col,
            columns.len(),
            salts.len(),
            out.len(),
        )?;
        self.device
            .check_leaf_shape(active_rows, first_col, columns.len(), out.len())
            .map_err(device_error)?;
        let words = canonical_words(columns)?;
        self.device
            .sha512_leaves(
                source_id,
                active_rows,
                first_col,
                words.expose_secret(),
                salts,
                out,
            )
            .map_err(device_error)
    }

    fn try_lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> Result<M31, CudaError> {
        check_dot_lengths(a.len(), b.len())?;
        // Apply the selected GPU's actual three-buffer limit before copying
        // either input into host staging memory.
        self.device.check_dot_len(a.len()).map_err(device_error)?;
        let lhs = canonical_words(a)?;
        let rhs = canonical_words(b)?;
        let value = self
            .device
            .dot_m31(lhs.expose_secret(), rhs.expose_secret())
            .map_err(device_error)?;
        M31::from_canonical_checked(value).ok_or(CudaError::KernelLaunchFailed {
            reason: "noncanonical dot result",
        })
    }

    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31 {
        self.try_lazy_dot_m31(a, b)
            .expect("CUDA dot failed; use try_lazy_dot_m31 to handle device errors")
    }
}

fn canonical_words(values: &[M31]) -> Result<Redacted<Vec<u32>>, CudaError> {
    let mut out = Redacted::new(reserved_vec(values.len())?);
    out.expose_secret_mut()
        .extend(values.iter().map(|v| v.value()));
    Ok(out)
}

fn device_error(e: DeviceError) -> CudaError {
    use DeviceError::*;
    match e {
        Unavailable | UnsupportedArchitecture => CudaError::DeviceNotAvailable,
        ArtifactMismatch => CudaError::KernelLaunchFailed {
            reason: "CUDA image authentication failed",
        },
        Shape => CudaError::KernelLaunchFailed {
            reason: "CUDA device rejected checked input geometry",
        },
        AccumulatorOverflow => CudaError::KernelLaunchFailed {
            reason: "CUDA device rejected the checked reduction bound",
        },
        HbmBudgetExceeded {
            requested_bytes,
            limit_bytes,
        } => CudaError::HbmBudgetExceeded {
            bytes_per_gpu: requested_bytes,
            cap_bytes: limit_bytes,
        },
        Allocation => CudaError::AllocationFailed,
        ContextStateUncertain => CudaError::KernelLaunchFailed {
            reason: "CUDA context restoration failed; retire the calling thread",
        },
        Launch => CudaError::KernelLaunchFailed {
            reason: "CUDA execution failed",
        },
    }
}
