use oboro::core::{Ext12M31, Ext16M31, M31};
use oboro::cuda::{CpuReferenceGpuBackend, CudaError, GpuKernelBackend};
use oboro::ir::native_fp::NativeFpError;
use oboro::prover::{native_projection::project_bf16_with_backend, ProverError};

enum Fault {
    Active(i64),
    Padding,
    Truncate,
    Unavailable,
}

impl GpuKernelBackend for Fault {
    fn tensor_core_split_gemv_ext12(
        &self,
        _: &[Ext12M31],
        _: &[i8],
        _: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        unreachable!("BF16 digit contractions use Ext16")
    }
    fn lazy_dot_m31(&self, _: &[M31], _: &[M31]) -> M31 {
        unreachable!()
    }
    fn tensor_core_split_gemv_ext16(
        &self,
        x: &[Ext16M31],
        w: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext16M31>, CudaError> {
        if matches!(self, Self::Unavailable) {
            return Err(CudaError::DeviceNotAvailable);
        }
        let mut v = CpuReferenceGpuBackend.tensor_core_split_gemv_ext16(x, w, cols)?;
        let mut limbs = v[0].to_m31_limbs();
        match self {
            Self::Active(n) => limbs[0] = M31::from_i64(*n),
            Self::Padding => limbs[15] = M31::ONE,
            Self::Truncate => {
                v.pop();
                return Ok(v);
            }
            Self::Unavailable => unreachable!(),
        }
        v[0] = Ext16M31::from_m31_limbs(limbs);
        Ok(v)
    }
}

#[test]
fn nc_bf16_digit_gemv_rejects_forged_centered_residues_and_padding() {
    let check = |fault| project_bf16_with_backend(&fault, &[0x3f80, 0xbf80], &[0x3f80; 2]);
    for n in [2 * 127 * 127 + 1, -(2 * 127 * 127 + 1)] {
        assert!(matches!(
            check(Fault::Active(n)),
            Err(ProverError::NativeFp(NativeFpError::Bound))
        ));
    }
    for fault in [Fault::Padding, Fault::Truncate] {
        assert!(matches!(
            check(fault),
            Err(ProverError::Cuda(CudaError::KernelLaunchFailed { .. }))
        ));
    }
    assert!(matches!(
        check(Fault::Unavailable),
        Err(ProverError::Cuda(CudaError::DeviceNotAvailable))
    ));
}
