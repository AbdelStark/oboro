//! Safe slice-based operations on one private CUDA driver context.
//! Set `OBORO_CUDA_ARCH` (`sm_90a`, `sm_100a`, `sm_120`, or `sm_120a`) at build
//! time to embed the compiled device image. Without it, opening a device returns
//! [`DeviceError::Unavailable`]. The loader checks the embedded fatbin against
//! its SHA-512 digest from the same trusted build. Authenticating the release
//! binary belongs to the deployer.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(oboro_hopper_image)]
mod driver;
mod hbm;
pub use hbm::{HbmArena, HbmBudgetGuard, HbmUsage};
#[cfg(target_os = "linux")]
mod direct;
#[cfg(target_os = "linux")]
pub use direct::DirectReadError;
mod carry_collapse;
pub use carry_collapse::{
    CarryCollapseLeavesOutput, CarryCollapseMeta, CarryCollapseOutput, StageBCommittedLeavesOutput,
    CC_ERR_MASK, CC_FLAG_NEEDS_WIDE23, CC_REGIME_FLAG_COMMIT_Y_COL, CC_REGIME_NARROW16,
    CC_REGIME_WIDE23,
};
mod pcs;
#[cfg(test)]
mod ptxas;

const MAX_K: usize = 65_793;
use oboro_core::M31_PRIME as PRIME;
const MAX_HBM_BYTES: u64 = 32_000_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceError {
    Unavailable,
    UnsupportedArchitecture,
    ArtifactMismatch,
    Shape,
    AccumulatorOverflow,
    HbmBudgetExceeded {
        requested_bytes: u64,
        limit_bytes: u64,
    },
    Allocation,
    Launch,
    /// The driver could not confirm the original CUDA context on the calling
    /// OS thread. Retire that thread from CUDA and discard this device handle.
    ContextStateUncertain,
}

/// Owns a private driver context and serializes calls on that context. The
/// shared physical-device arena admits all explicit buffer payloads allocated
/// through this crate in this process. Driver/context overhead and external
/// residency require separate device measurements.
pub struct CudaDevice {
    #[cfg(oboro_hopper_image)]
    driver: driver::Driver,
    arena: HbmArena,
    sm: u32,
    name: String,
}

impl CudaDevice {
    /// Check the embedded image digest, probe the chosen device, and resolve
    /// every required kernel before returning a usable context.
    pub fn open(ordinal: u32) -> Result<Self, DeviceError> {
        #[cfg(oboro_hopper_image)]
        {
            let (driver, arena, sm, name) = driver::Driver::open(ordinal)?;
            Ok(Self {
                driver,
                arena,
                sm,
                name,
            })
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = ordinal;
            Err(DeviceError::Unavailable)
        }
    }

    /// Physical-device arena shared by all handles to this GPU within this process.
    pub fn hbm_arena(&self) -> &HbmArena {
        &self.arena
    }

    /// Numeric compute capability reported by the CUDA driver (e.g. 90 for
    /// Hopper, 100 for Blackwell datacenter, 120 for Blackwell workstation).
    pub fn sm(&self) -> u32 {
        self.sm
    }

    /// Model name reported by the selected CUDA device.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Exact row-major matrix contraction on canonical M31 coordinates. The
    /// challenge is K by degree, signed weights are K by cols, and output is
    /// cols by degree. Degrees 12 and 16 use the same integer kernel.
    pub fn gemv(
        &self,
        challenge: &[u32],
        weights: &[i8],
        cols: usize,
        degree: usize,
    ) -> Result<Vec<u32>, DeviceError> {
        let (k, out_len) = gemv_shape(challenge.len(), weights.len(), cols, degree)?;
        check_bytes(
            [challenge.len(), weights.len(), out_len],
            [4, 1, 4],
            self.arena.cap_bytes(),
        )?;
        canonical(challenge)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(out_len)
            .map_err(|_| DeviceError::Allocation)?;
        output.resize(out_len, 0);
        if k == 0 || cols == 0 {
            return Ok(output);
        }
        #[cfg(oboro_hopper_image)]
        {
            self.driver.gemv(
                challenge,
                weights,
                &mut output,
                k as u32,
                cols as u32,
                degree as u32,
            )?;
            Ok(output)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            Err(DeviceError::Unavailable)
        }
    }

    /// Signed digit diagonals of `planes` weight digit planes against byte lanes.
    /// Plane `d` holds `rows` rows starting `d * plane_rows` rows into `weights`.
    /// Position `p` owns `digits[p]` consecutive lanes, each carrying digit + 128;
    /// one final lane of ones follows them all. The result concatenates, for each
    /// position, `[rows][planes + digits[p] - 1]` exact sums: lane `j` of plane `d`
    /// lands on diagonal `d + j`. Fails if any sum leaves `i32`.
    #[allow(clippy::too_many_arguments)]
    pub fn diagonals(
        &self,
        lanes: &[u8],
        weights: &[i8],
        k: usize,
        stride: usize,
        rows: usize,
        plane_rows: usize,
        planes: usize,
        digits: &[usize],
    ) -> Result<Vec<i32>, DeviceError> {
        let plane = rows.checked_mul(stride).ok_or(DeviceError::Shape)?;
        let (_, width) = gemm_shape(lanes.len(), plane, k, stride)?;
        let spacing = plane_rows.checked_mul(stride).ok_or(DeviceError::Shape)?;
        if !(1..=255).contains(&planes)
            || rows == 0
            || !plane_rows.is_power_of_two()
            || plane_rows < rows
            || (planes - 1)
                .checked_mul(spacing)
                .and_then(|n| n.checked_add(plane))
                != Some(weights.len())
            || digits.contains(&0)
            || digits.iter().sum::<usize>() + 1 != width
        {
            return Err(DeviceError::Shape);
        }
        // Lane j of position p meets cell offset + row * pitch + d + j. With
        // j < pitch, the lanes of one plane meet distinct cells.
        let mut table = Vec::new();
        table
            .try_reserve_exact(2 * (width - 1))
            .map_err(|_| DeviceError::Allocation)?;
        let mut cells = 0usize;
        for &g in digits {
            for j in 0..g {
                table.push((cells + j) as u64);
            }
            cells = (planes + g - 1)
                .checked_mul(rows)
                .and_then(|n| n.checked_add(cells))
                .ok_or(DeviceError::Shape)?;
        }
        for &g in digits {
            table.extend(std::iter::repeat((planes + g - 1) as u64).take(g));
        }
        let raw = width.checked_mul(rows).ok_or(DeviceError::Shape)?;
        let work = raw
            .checked_mul(4)
            .map(|n| n.next_multiple_of(8))
            .and_then(|n| cells.checked_mul(8).and_then(|c| c.checked_add(n)))
            .ok_or(DeviceError::Shape)?;
        check_bytes(
            [lanes.len(), weights.len(), cells + 1, table.len(), work],
            [1, 1, 4, 8, 1],
            self.arena.cap_bytes(),
        )?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(cells + 1)
            .map_err(|_| DeviceError::Allocation)?;
        output.resize(cells + 1, 0);
        #[cfg(oboro_hopper_image)]
        {
            let packed =
                stride as u64 | (planes as u64) << 32 | u64::from(plane_rows.ilog2()) << 40;
            let shape = [k as u32, rows as u32, width as u32];
            self.driver
                .diagonals(lanes, weights, &table, &mut output, shape, packed, work)?;
            if output.pop() != Some(0) {
                return Err(DeviceError::AccumulatorOverflow);
            }
            Ok(output)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (table, work, output);
            Err(DeviceError::Unavailable)
        }
    }

    /// Exact `i32` products of every signed weight row with every unsigned byte
    /// lane, as `[lane][row]`. Rows of both operands are `stride` bytes apart and
    /// only their first `k` bytes are read.
    pub fn gemm(
        &self,
        lanes: &[u8],
        weights: &[i8],
        k: usize,
        stride: usize,
    ) -> Result<Vec<i32>, DeviceError> {
        let (rows, width) = gemm_shape(lanes.len(), weights.len(), k, stride)?;
        let out_len = rows.checked_mul(width).ok_or(DeviceError::Shape)?;
        check_bytes(
            [lanes.len(), weights.len(), out_len],
            [1, 1, 4],
            self.arena.cap_bytes(),
        )?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(out_len)
            .map_err(|_| DeviceError::Allocation)?;
        output.resize(out_len, 0);
        if out_len == 0 {
            return Ok(output);
        }
        #[cfg(oboro_hopper_image)]
        {
            let shape = [k as u32, rows as u32, width as u32];
            self.driver
                .gemm(lanes, weights, &mut output, shape, stride as u64)?;
            Ok(output)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            Err(DeviceError::Unavailable)
        }
    }

    /// Admit the two inputs and one output before callers stage host copies.
    pub fn check_dot_len(&self, len: usize) -> Result<(), DeviceError> {
        u32::try_from(len).map_err(|_| DeviceError::Shape)?;
        if len == 0 {
            return Ok(());
        }
        check_bytes([len, len, 1], [4, 4, 4], self.arena.cap_bytes())
    }

    /// Dot product of canonical M31 values, reduced on the device.
    pub fn dot_m31(&self, a: &[u32], b: &[u32]) -> Result<u32, DeviceError> {
        if a.len() != b.len() {
            return Err(DeviceError::Shape);
        }
        self.check_dot_len(a.len())?;
        if a.is_empty() {
            return Ok(0);
        }
        canonical(a)?;
        canonical(b)?;
        #[cfg(oboro_hopper_image)]
        {
            self.driver.dot(a, b)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            Err(DeviceError::Unavailable)
        }
    }
}

fn gemv_shape(
    words: usize,
    weights: usize,
    cols: usize,
    degree: usize,
) -> Result<(usize, usize), DeviceError> {
    if !matches!(degree, 12 | 16) || words % degree != 0 {
        return Err(DeviceError::Shape);
    }
    let k = words / degree;
    if k > MAX_K {
        return Err(DeviceError::AccumulatorOverflow);
    }
    if u32::try_from(cols).is_err() || k.checked_mul(cols) != Some(weights) {
        return Err(DeviceError::Shape);
    }
    Ok((k, cols.checked_mul(degree).ok_or(DeviceError::Shape)?))
}

/// Weight rows and lanes of a byte product whose rows are `stride` apart.
fn gemm_shape(
    lanes: usize,
    weights: usize,
    k: usize,
    stride: usize,
) -> Result<(usize, usize), DeviceError> {
    if k > MAX_K {
        return Err(DeviceError::AccumulatorOverflow);
    }
    // The kernel moves aligned 16-byte pieces, so a row extends to a whole piece.
    if k == 0 || stride < k || stride % 16 != 0 || lanes % stride != 0 || weights % stride != 0 {
        return Err(DeviceError::Shape);
    }
    let (rows, width) = (weights / stride, lanes / stride);
    if u32::try_from(rows).is_err() || u32::try_from(width).is_err() {
        return Err(DeviceError::Shape);
    }
    Ok((rows, width))
}

#[cfg(any(test, oboro_hopper_image))]
fn verify_image(bytes: &[u8], expected: &[u8; 64]) -> Result<(), DeviceError> {
    if bytes.is_empty() || oboro_core::sha512(bytes) != *expected {
        return Err(DeviceError::ArtifactMismatch);
    }
    Ok(())
}

fn canonical(words: &[u32]) -> Result<(), DeviceError> {
    if words.iter().any(|&x| x >= PRIME) {
        return Err(DeviceError::Shape);
    }
    Ok(())
}

fn check_bytes<const N: usize>(
    counts: [usize; N],
    widths: [u64; N],
    limit: u64,
) -> Result<(), DeviceError> {
    let total = counts
        .into_iter()
        .zip(widths)
        .try_fold(0u64, |sum, (n, width)| {
            sum.checked_add(u64::try_from(n).ok()?.checked_mul(width)?)
        })
        .ok_or(DeviceError::Shape)?;
    let limit = MAX_HBM_BYTES.min(limit);
    if total > limit {
        return Err(DeviceError::HbmBudgetExceeded {
            requested_bytes: total,
            limit_bytes: limit,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_geometry_and_buffer_cap_are_checked_before_launch() {
        for degree in [12, 16] {
            assert_eq!(
                gemv_shape(MAX_K * degree, MAX_K * 3, 3, degree),
                Ok((MAX_K, 3 * degree))
            );
            assert_eq!(
                gemv_shape((MAX_K + 1) * degree, 0, 0, degree),
                Err(DeviceError::AccumulatorOverflow)
            );
            assert_eq!(
                gemv_shape(degree + 1, 1, 1, degree),
                Err(DeviceError::Shape)
            );
            assert_eq!(gemv_shape(degree, 0, 1, degree), Err(DeviceError::Shape));
        }
        assert_eq!(gemm_shape(3 * 65_808, 65_808, MAX_K, 65_808), Ok((1, 3)));
        assert_eq!(
            gemm_shape(65_808, 65_808, MAX_K + 1, 65_808),
            Err(DeviceError::AccumulatorOverflow)
        );
        for (lanes, weights, k, stride) in [
            (16, 16, 0, 16),
            (16, 16, 17, 16),
            (24, 24, 5, 24),
            (17, 16, 5, 16),
            (16, 8, 5, 16),
        ] {
            assert_eq!(
                gemm_shape(lanes, weights, k, stride),
                Err(DeviceError::Shape)
            );
        }
        assert_eq!(check_bytes([3, 5, 7], [4, 1, 4], 45), Ok(()));
        assert_eq!(
            check_bytes([3, 5, 7], [4, 1, 4], 44),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: 45,
                limit_bytes: 44
            })
        );
        assert_eq!(canonical(&[0, PRIME - 1]), Ok(()));
        assert_eq!(canonical(&[PRIME]), Err(DeviceError::Shape));
    }
    #[test]
    fn embedded_image_requires_the_exact_build_digest() {
        let expected = oboro_core::sha512(b"public loader test");
        assert_eq!(verify_image(b"public loader test", &expected), Ok(()));
        assert_eq!(
            verify_image(b"changed loader test", &expected),
            Err(DeviceError::ArtifactMismatch)
        );
        assert_eq!(
            verify_image(b"", &oboro_core::sha512(b"")),
            Err(DeviceError::ArtifactMismatch)
        );
    }
    #[cfg(not(oboro_hopper_image))]
    #[test]
    fn absent_image_is_unavailable() {
        assert!(matches!(CudaDevice::open(0), Err(DeviceError::Unavailable)));
    }
}
