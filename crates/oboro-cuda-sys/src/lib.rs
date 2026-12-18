//! Safe slice-based operations on one private CUDA driver context.
//! Set `OBORO_CUDA_ARCH` (`sm_90a`, `sm_100a`, `sm_103a`, `sm_120`, or `sm_120a`) at build
//! time to embed the compiled device image. Without it, opening a device returns
//! [`DeviceError::Unavailable`]. The loader checks the embedded fatbin against
//! its SHA-512 digest from the same trusted build. Authenticating the release
//! binary belongs to the deployer.
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(oboro_hopper_image)]
mod driver;
/// Timing of serialized device calls for public issuer profiling.
#[doc(hidden)]
pub mod driver_profile;
mod hbm;
mod indexed_claims;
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
mod resident_gkr;
mod resident_quad;
mod resident_unified;
pub use resident_gkr::{ResidentGkr, ResidentProduct};
pub use resident_quad::{indexed::ResidentIndexed, ResidentQuad};
pub use resident_unified::ResidentUnified;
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

/// Signed GEMV entries or the same digits stored with a bias of 128.
pub enum GemvRows<'a> {
    Signed(&'a [i8]),
    Biased(&'a [u8]),
}

impl GemvRows<'_> {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Signed(w) => w.len(),
            Self::Biased(w) => w.len(),
        }
    }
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
    sm_count: u32,
    name: String,
}

impl CudaDevice {
    /// Check the embedded image digest, probe the chosen device, and resolve
    /// every required kernel before returning a usable context.
    pub fn open(ordinal: u32) -> Result<Self, DeviceError> {
        #[cfg(oboro_hopper_image)]
        {
            let (driver, arena, sm, sm_count, name) = driver::Driver::open(ordinal)?;
            Ok(Self {
                driver,
                arena,
                sm,
                sm_count,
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

    /// Number of streaming multiprocessors reported by
    /// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` (e.g. `132` on H100, `160` on B200).
    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    /// Model name reported by the selected CUDA device.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Pre-allocate a persistent 256-byte-aligned GPU HBM scratch slab charged
    /// against [`Self::hbm_arena`] so subsequent kernel launches that fit inside
    /// the slab execute with zero `cuMemAlloc`/`cuMemFree` driver calls while
    /// still unconditionally zeroizing every touched byte before returning.
    pub fn enable_scratch_arena(&self, min_bytes: usize) -> Result<usize, DeviceError> {
        #[cfg(oboro_hopper_image)]
        {
            self.driver.enable_scratch_arena(min_bytes)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            if min_bytes == 0 {
                return Err(DeviceError::Shape);
            }
            Err(DeviceError::Unavailable)
        }
    }

    /// Unconditionally zeroize and release any persistent HBM scratch arena.
    pub fn release_scratch_arena(&self) -> Result<(), DeviceError> {
        #[cfg(oboro_hopper_image)]
        {
            self.driver.release_scratch_arena()
        }
        #[cfg(not(oboro_hopper_image))]
        {
            Ok(())
        }
    }

    /// Current byte capacity of the persistent HBM scratch arena (`0` when disabled).
    pub fn scratch_arena_bytes(&self) -> usize {
        #[cfg(oboro_hopper_image)]
        {
            self.driver.scratch_arena_bytes()
        }
        #[cfg(not(oboro_hopper_image))]
        {
            0
        }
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
        self.gemv_rows(challenge, GemvRows::Signed(weights), cols, degree)
    }

    /// Like [`Self::gemv`] with an explicit row encoding.
    pub fn gemv_rows(
        &self,
        challenge: &[u32],
        weights: GemvRows<'_>,
        cols: usize,
        degree: usize,
    ) -> Result<Vec<u32>, DeviceError> {
        let (k, out_len) = gemv_shape(challenge.len(), weights.byte_len(), cols, degree)?;
        check_bytes(
            [challenge.len(), weights.byte_len(), out_len],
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
            let shape = [k as u32, cols as u32, degree as u32];
            match weights {
                GemvRows::Signed(w) => {
                    self.driver
                        .gemv::<i8, false>(challenge, w, &mut output, shape)
                }
                GemvRows::Biased(w) => {
                    self.driver
                        .gemv::<u8, true>(challenge, w, &mut output, shape)
                }
            }?;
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
        let DiagonalPlan {
            shape,
            packed,
            table,
            work,
            cells,
        } = self.diagonal_plan(lanes, weights, k, stride, rows, plane_rows, planes, digits)?;
        let out_len = cells + 1;
        let mut output = Vec::new();
        output
            .try_reserve_exact(out_len)
            .map_err(|_| DeviceError::Allocation)?;
        output.resize(out_len, 0);
        #[cfg(oboro_hopper_image)]
        {
            self.driver
                .diagonals(lanes, weights, &table, &mut output, shape, packed, work)?;
            if output.pop() != Some(0) {
                return Err(DeviceError::AccumulatorOverflow);
            }
            Ok(output)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (shape, packed, table, work, output);
            Err(DeviceError::Unavailable)
        }
    }

    /// Append OBPC v3 payloads in position order for public projections.
    /// A false return leaves all positions untouched for the regular encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn packed_diagonals(
        &self,
        lanes: &[u8],
        weights: &[i8],
        k: usize,
        stride: usize,
        rows: usize,
        plane_rows: usize,
        planes: usize,
        digits: &[usize],
        positions: &mut [Vec<u8>],
    ) -> Result<bool, DeviceError> {
        if positions.len() != digits.len() {
            return Err(DeviceError::Shape);
        }
        let mut plan =
            self.diagonal_plan(lanes, weights, k, stride, rows, plane_rows, planes, digits)?;
        if !plan.enable_packing(planes, digits)? {
            return Ok(false);
        }
        // Cap staging at five eighths of the diagonal extent. A longer
        // encoding retries on the ordinary path, preserving its exact bytes.
        let raw = 4 * plan.cells;
        let size = raw / 8 * 5 + plan.directory_bytes();
        match check_bytes(
            [
                lanes.len(),
                rows * stride * planes,
                size,
                plan.table.len(),
                raw,
            ],
            [1, 1, 1, 8, 1],
            self.arena.cap_bytes(),
        ) {
            Err(DeviceError::HbmBudgetExceeded { .. }) => return Ok(false),
            other => other?,
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut out = Vec::new();
            out.try_reserve_exact(size)
                .map_err(|_| DeviceError::Allocation)?;
            out.resize(size, 0);
            let mut lengths = Vec::new();
            lengths
                .try_reserve_exact(positions.len())
                .map_err(|_| DeviceError::Allocation)?;
            lengths.resize(positions.len(), 0usize);
            match self
                .driver
                .packed_diagonals(lanes, weights, &plan, &mut out, &mut lengths)
            {
                // Other callers may have reserved part of the arena.
                // Launch, download and cleanup errors remain fatal.
                Err(DeviceError::HbmBudgetExceeded { .. } | DeviceError::Allocation) => {
                    return Ok(false)
                }
                result => result?,
            }
            if out[..4] == [0; 4] {
                return Ok(false);
            }
            // Reserve every destination before publishing the first byte.
            for (position, &len) in positions.iter_mut().zip(&lengths) {
                position
                    .try_reserve(len)
                    .map_err(|_| DeviceError::Allocation)?;
            }
            let mut start = plan.directory_bytes();
            for (position, len) in positions.iter_mut().zip(lengths) {
                position.extend_from_slice(&out[start..start + len]);
                start += len;
            }
            Ok(true)
        }
        #[cfg(not(oboro_hopper_image))]
        Err(DeviceError::Unavailable)
    }

    #[allow(clippy::too_many_arguments)]
    fn diagonal_plan(
        &self,
        lanes: &[u8],
        weights: &[i8],
        k: usize,
        stride: usize,
        rows: usize,
        plane_rows: usize,
        planes: usize,
        digits: &[usize],
    ) -> Result<DiagonalPlan, DeviceError> {
        let plane = rows.checked_mul(stride).ok_or(DeviceError::Shape)?;
        let (_, width) = gemm_shape(lanes.len(), plane, k, stride)?;
        let spacing = plane_rows.checked_mul(stride).ok_or(DeviceError::Shape)?;
        if !(1..=255).contains(&planes)
            || rows == 0
            || u32::try_from(stride).is_err()
            || !plane_rows.is_power_of_two()
            || plane_rows < rows
            || (planes - 1)
                .checked_mul(spacing)
                .and_then(|n| n.checked_add(plane))
                != Some(weights.len())
            || digits.contains(&0)
            || digits.iter().copied().try_fold(1usize, usize::checked_add) != Some(width)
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
        let ones = &lanes[(width - 1) * stride..][..k];
        let work = diagonal_work_bytes(ones, width, rows, planes, digits, cells)?;
        let out_len = cells.checked_add(1).ok_or(DeviceError::Shape)?;
        // Only `rows` rows of each host plane are uploaded. Since spacing
        // covers at least those rows, the packed size cannot exceed weights.
        check_bytes(
            [lanes.len(), plane * planes, out_len, table.len(), work],
            [1, 1, 4, 8, 1],
            self.arena.cap_bytes(),
        )?;

        Ok(DiagonalPlan {
            shape: [k as u32, rows as u32, width as u32],
            packed: stride as u64 | (planes as u64) << 32 | u64::from(plane_rows.ilog2()) << 40,
            table,
            work,
            cells,
        })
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

/// Wave-quantized Split-K factor for `oboro_gemv_splitk*_sm90`.
///
/// Small-column GEMVs (e.g. GQA K/V tiles with `cols = 1024`, `16` column CTAs)
/// underutilize wide GPUs (`132` SMs on H100, `160` SMs on B200). Splitting `K`
/// into `floor(sm_count / col_blocks)` slices fills one SM wave with zero tail
/// wave while preserving at least `4` `32`-row K-tiles (`128` rows) per slice.
pub fn choose_split_k(sm_count: u32, k: u32, cols: u32) -> u32 {
    const MAX_SPLIT_K: u32 = 32;
    const MIN_TILES_PER_SLICE: u32 = 4;
    if sm_count <= 1 || k == 0 || cols == 0 {
        return 1;
    }
    let col_blocks = cols.div_ceil(64);
    let k_tiles = k.div_ceil(32);
    if col_blocks >= sm_count || k_tiles < 2 * MIN_TILES_PER_SLICE {
        return 1;
    }
    let wave_target = sm_count / col_blocks;
    let k_cap = k_tiles / MIN_TILES_PER_SLICE;
    wave_target.min(k_cap).clamp(1, MAX_SPLIT_K)
}

#[cfg(any(oboro_hopper_image, test))]
pub(crate) fn align256(bytes: usize) -> Option<usize> {
    bytes.checked_add(255).map(|v| v & !255)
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

struct DiagonalPlan {
    shape: [u32; 3],
    packed: u64,
    table: Vec<u64>,
    work: usize,
    cells: usize,
}

impl DiagonalPlan {
    // Only the proved direct i32 path may repurpose the overflow status.
    fn enable_packing(&mut self, planes: usize, digits: &[usize]) -> Result<bool, DeviceError> {
        let rows = self.shape[1] as usize;
        if self.work != 0
            || rows % 256 != 0
            || self.cells > u32::MAX as usize / 4
            || digits.iter().any(|&g| planes + g - 1 > 16)
        {
            return Ok(false);
        }
        self.table
            .try_reserve_exact(digits.len())
            .map_err(|_| DeviceError::Allocation)?;
        let mut offset = 0usize;
        for &g in digits {
            let pitch = planes + g - 1;
            self.table.push((pitch as u64) << 32 | offset as u64);
            offset += pitch * rows;
        }
        Ok(true)
    }

    fn directory_bytes(&self) -> usize {
        let positions = self.table.len() - 2 * (self.shape[2] as usize - 1);
        4 * (1 + positions * (self.shape[1] as usize / 256))
    }

    #[cfg(any(oboro_hopper_image, test))]
    fn valid_blocks(&self, out: &[u8], lengths: &mut [usize]) -> bool {
        let header = self.directory_bytes();
        let Some((dir, _)) = out.split_at_checked(header) else {
            return false;
        };
        let mut words = dir
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()) as usize);
        let used = words.next().unwrap();
        if used == 0 {
            return true;
        } // Raw retry. No records will be read.
        let desc = &self.table[2 * (self.shape[2] as usize - 1)..];
        if used > out.len() || lengths.len() != desc.len() {
            return false;
        }
        let mut start = 0;
        for (len, &word) in lengths.iter_mut().zip(desc) {
            let pitch = (word >> 32) as usize;
            let position = start;
            for _ in 0..self.shape[1] / 256 {
                let end = words.next().unwrap();
                let Some(n) = end.checked_sub(start) else {
                    return false;
                };
                if n < pitch || n > 1024 * pitch - 4 {
                    return false;
                }
                start = end;
            }
            *len = start - position;
        }
        used.checked_sub(header) == Some(start)
    }
}

/// A zero workspace selects the direct i32 GEMM epilogue. Subtracting
/// 128 with a genuine unit lane maps every byte into -128..=127.
/// Every diagonal (including each partial sum) contains at most K times
/// min(planes, digits[p]) products, each bounded in magnitude by 128².
/// A CTA handles 63 digit lanes and one replicated unit lane.
fn diagonal_work_bytes(
    ones: &[u8],
    width: usize,
    rows: usize,
    planes: usize,
    digits: &[usize],
    cells: usize,
) -> Result<usize, DeviceError> {
    let overlap = planes.min(digits.iter().copied().max().unwrap_or(0));
    if (2..=1 + 65_535 * 63).contains(&width)
        && ones.len() * overlap <= i32::MAX as usize / (128 * 128)
        && ones.iter().all(|&x| x == 1)
    {
        return Ok(0);
    }
    // Keep wide accumulation and checked narrowing for all other requests.
    width
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_next_multiple_of(8))
        .and_then(|n| cells.checked_mul(8)?.checked_add(n))
        .ok_or(DeviceError::Shape)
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

/// Borrow the raw words for a read-only driver input without staging a second copy.
pub fn m31_words(values: &[oboro_core::M31]) -> &[u32] {
    // SAFETY: M31 is repr(transparent) over u32. The shared slice keeps
    // the same allocation, alignment, element count and borrow lifetime.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len()) }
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
    fn m31_words_borrows_the_exact_slice() {
        let values = [7, 0, 1, PRIME - 1, PRIME, u32::MAX].map(oboro_core::M31::new);
        let rows = &values[1..];
        let words = m31_words(rows);
        assert_eq!(words.as_ptr(), rows.as_ptr().cast::<u32>());
        assert_eq!(words, &[0, 1, PRIME - 1, 0, 1]);
        assert_eq!(canonical(words), Ok(()));
        assert!(m31_words(&rows[..0]).is_empty());
    }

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

    #[test]
    fn wave_quantized_split_k_eliminates_tail_waves() {
        // H100 (132 SMs): K/V (1024 cols => 16 CTAs) -> split_k = 8 (128 CTAs, 1 wave, 97% SM util)
        assert_eq!(choose_split_k(132, 4096, 1024), 8);
        // H100 GQA narrow K/V (512 cols => 8 CTAs) -> split_k = 16 (128 CTAs, 1 wave)
        assert_eq!(choose_split_k(132, 4096, 512), 16);
        // H100 Q/O (4096 cols => 64 CTAs) -> split_k = 2 (128 CTAs, 1 wave)
        assert_eq!(choose_split_k(132, 4096, 4096), 2);
        // H100 Down / Maverick wide projection -> already fills >= 1 wave -> unsplit
        assert_eq!(choose_split_k(132, 4096, 8192), 1);
        assert_eq!(choose_split_k(132, 4096, 14336), 1);
        // B200 (160 SMs): K/V (1024 cols => 16 CTAs) -> split_k = 10 (160 CTAs, 100% SM util!)
        assert_eq!(choose_split_k(160, 4096, 1024), 10);
        // B200 Maverick (5120 cols => 80 CTAs) -> split_k = 2 (160 CTAs, 100% SM util!)
        assert_eq!(choose_split_k(160, 5120, 5120), 2);
        // Tiny cols capped at MAX_SPLIT_K = 32
        assert_eq!(choose_split_k(132, 4096, 64), 32);
        // Short K (< 8 tiles = 256 rows) stays unsplit; moderate K respects MIN_TILES_PER_SLICE = 4
        assert_eq!(choose_split_k(132, 224, 1024), 1);
        assert_eq!(choose_split_k(132, 512, 1024), 4);
        // Degenerate shapes stay 1
        assert_eq!(choose_split_k(0, 4096, 1024), 1);
        assert_eq!(choose_split_k(1, 4096, 1024), 1);
        assert_eq!(choose_split_k(132, 0, 1024), 1);
        assert_eq!(choose_split_k(132, 4096, 0), 1);

        assert_eq!(align256(0), Some(0));
        assert_eq!(align256(1), Some(256));
        assert_eq!(align256(256), Some(256));
        assert_eq!(align256(257), Some(512));
        assert_eq!(align256(usize::MAX), None);
    }

    #[test]
    fn packed_diagonals_bound_every_downloaded_group_before_assembly() {
        let mut plan = DiagonalPlan {
            shape: [16, 512, 4],
            packed: 16,
            table: vec![0; 6],
            work: 0,
            cells: 512 * 5,
        };
        assert!(plan.enable_packing(2, &[1, 2]).unwrap());
        assert_eq!(&plan.table[6..], &[2 << 32, (3 << 32) + 1024]);
        let mut out = vec![0u8; plan.directory_bytes() + 10];
        for (item, value) in out.chunks_exact_mut(4).zip([30u32, 2, 4, 7, 10]) {
            item.copy_from_slice(&value.to_le_bytes());
        }
        let mut sizes = [0; 2];
        assert!(plan.valid_blocks(&out, &mut sizes));
        assert_eq!(sizes, [4, 6]);
        assert!(!plan.valid_blocks(&out[..29], &mut sizes));
        for (at, value) in [
            (0, 29u32),
            (0, 31),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 9),
            (4, u32::MAX),
        ] {
            let mut corrupt = out.clone();
            corrupt[4 * at..4 * at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(!plan.valid_blocks(&corrupt, &mut sizes));
        }
        out[..4].fill(0);
        assert!(plan.valid_blocks(&out, &mut sizes));
        plan.cells = u32::MAX as usize / 4 + 1;
        assert!(!plan.enable_packing(2, &[1, 2]).unwrap());
        plan.cells = 512 * 5;
        plan.work = 8;
        assert!(!plan.enable_packing(2, &[1, 2]).unwrap());
        plan.work = 0;
        assert!(!plan.enable_packing(16, &[1, 2]).unwrap());
        plan.shape[1] = 511;
        assert!(!plan.enable_packing(2, &[1, 2]).unwrap());
    }

    #[test]
    fn diagonal_workspace_uses_signed_partial_sum_and_grid_bounds() {
        let work = |k, planes, digits: &[usize]| {
            let width = 1 + digits.iter().sum::<usize>();
            let cells = width - 1 + (planes - 1) * digits.len();
            diagonal_work_bytes(&vec![1; k], width, 1, planes, digits, cells).unwrap()
        };
        assert_eq!(work(16_384, 5, &[2, 5, 6]), 0);
        assert_eq!(work(16_384, 8, &[7]), 0);
        // Eight overlapping all-(-128) digit pairs can attain 2^31.
        assert_eq!(work(16_384, 8, &[8]), 40 + 15 * 8);
        assert_eq!(work(65_535, 2, &[2]), 0);
        assert_ne!(work(65_536, 2, &[2]), 0);
        assert_eq!(work(MAX_K, 1, &[65_535 * 63]), 0);
        assert_ne!(work(MAX_K, 1, &[65_535 * 63 + 1]), 0);
        assert_ne!(diagonal_work_bytes(&[1, 2], 2, 1, 1, &[1], 1), Ok(0));
    }
}
