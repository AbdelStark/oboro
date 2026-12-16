//! Compute exact contractions for an ordered cohort sharing one authenticated weight tile.
use oboro::cuda::GpuKernelBackend;
use oboro::ir::native_fp::{input_slices::GroupedInput, Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::public_bf16_projection::{profile, Bf16ProjectionAnchor};
use std::borrow::Cow;
use std::error::Error;

// Chunking heuristic in single-plane GEMM bytes. A whole reply has about
// 4,000 lanes and every extra chunk re-uploads them. The backend checks the
// actual HBM cost, including every plane, diagonal, table and workspace.
const CHUNK_TARGET_BYTES: usize = 256 << 20;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
/// One cohort's activations and the outputs expected for them, by position.
pub(super) type Cohort<'a, O = Vec<u16>> = (&'a [Vec<u16>], &'a [O]);

/// The caller checks the root before exposing `Bf16DigitSource::packed`.
/// Each returned vector is ordered by output row and then convolution diagonal.
pub(super) fn check_cohort(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    activations: &[Vec<u16>],
    expected: &[Vec<u16>],
) -> Result<Vec<Vec<i32>>> {
    let mut all = check_cohorts(backend, anchor, packed, &[(activations, expected)])?;
    let diagonals = all.pop().expect("one cohort");
    for ((x, sums), outputs) in activations.iter().zip(&diagonals).zip(expected) {
        Bf16ProjectionContractions::verify_diagonal_outputs(
            anchor.weight_grid,
            Bf16DigitGrid::from_words(x)?,
            anchor.k,
            anchor.rows,
            sums,
            outputs,
        )
        .map_err(|_| "joint projection differs from expected BF16 output")?;
    }
    Ok(diagonals)
}

/// The diagonals of every cohort, in order. Each weight digit's rows go to the
/// backend once per output chunk for all positions of all cohorts. The outputs fix
/// the extents only: the opening that absorbs the diagonals checks them against
/// the outputs before its first challenge, and `check_cohort` checks them here.
pub(super) fn check_cohorts<O: AsRef<[u16]>>(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    cohorts: &[Cohort<'_, O>],
) -> Result<Vec<Vec<Vec<i32>>>> {
    let sums = contract_cohorts(backend, anchor, packed, cohorts)?;
    let mut flat = sums.into_owned().into_iter();
    Ok(cohorts
        .iter()
        .map(|c| flat.by_ref().take(c.0.len()).collect())
        .collect())
}

/// A whole tile can be borrowed directly from the backend result. Only a
/// split tile requires joining the row chunks of each position.
pub(crate) enum PositionSums {
    Tile {
        cells: Vec<i32>,
        offsets: Vec<usize>,
    },
    Joined(Vec<Vec<i32>>),
}

impl PositionSums {
    pub(crate) fn slices(&self) -> Vec<&[i32]> {
        match self {
            Self::Tile { cells, offsets } => {
                offsets.windows(2).map(|w| &cells[w[0]..w[1]]).collect()
            }
            Self::Joined(rows) => rows.iter().map(Vec::as_slice).collect(),
        }
    }

    pub(super) fn into_owned(self) -> Vec<Vec<i32>> {
        if let Self::Joined(rows) = self {
            return rows;
        }
        let started = profile::start();
        let rows = self.slices().into_iter().map(<[i32]>::to_vec).collect();
        profile::add(profile::SUMS_COPY, started);
        rows
    }
}

/// As in `check_cohorts`, with position slices in cohort order.
pub(super) fn contract_cohorts<O: AsRef<[u16]>>(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &[i8],
    cohorts: &[Cohort<'_, O>],
) -> Result<PositionSums> {
    prepare(backend, anchor, packed, cohorts, None)?.sums()
}

/// One group of projections with byte-identical inputs in session order.
pub(super) struct IndexedInputs<'a> {
    pub(super) rows: Vec<GroupedInput<'a>>,
    lanes: Vec<u8>,
    digits: Vec<usize>,
}

impl<'a> IndexedInputs<'a> {
    pub(super) fn new(
        anchor: &Bf16ProjectionAnchor,
        cohorts: impl IntoIterator<Item = &'a [Vec<u16>]>,
    ) -> Result<Self> {
        let mut inputs = Vec::new();
        for xs in cohorts {
            anchor.joint_receipt_prefix_bytes(xs)?;
            inputs.extend(xs.iter().map(Vec::as_slice));
        }
        let started = profile::start();
        let (rows, lanes) = GroupedInput::pack(&inputs)?;
        let digits = rows.iter().map(|r| r.grid().len()).collect();
        profile::add(profile::DIGIT_LANES, started);
        Ok(Self {
            rows,
            lanes,
            digits,
        })
    }
}

pub(super) struct Contraction<'a> {
    backend: &'a dyn GpuKernelBackend,
    packed: &'a [i8],
    dw: usize,
    plane: usize,
    rows: usize,
    chunk_rows: usize,
    padded_k: usize,
    lanes: Cow<'a, [u8]>,
    digits: Cow<'a, [usize]>,
}

pub(super) fn prepare<'a, O: AsRef<[u16]>>(
    backend: &'a dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &'a [i8],
    cohorts: &[Cohort<'_, O>],
    indexed: Option<&'a IndexedInputs<'_>>,
) -> Result<Contraction<'a>> {
    for (activations, expected) in cohorts {
        // The portable statement checks the entire prefix budget, T, K, and each
        // input's exact extent before allocating the potentially large result.
        anchor.joint_receipt_prefix_bytes(activations)?;
        if activations.len() != expected.len() {
            return Err("incorrect joint projection output extent".into());
        }
    }
    let activations: Vec<_> = cohorts
        .iter()
        .flat_map(|c| c.0)
        .map(Vec::as_slice)
        .collect();
    let expected: Vec<&[u16]> = cohorts
        .iter()
        .flat_map(|c| c.1.iter().map(AsRef::as_ref))
        .collect();
    check_chunks(
        backend,
        anchor,
        packed,
        &activations,
        &expected,
        CHUNK_TARGET_BYTES,
        indexed,
    )
}

fn check_chunks<'a>(
    backend: &'a dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    packed: &'a [i8],
    activations: &[&[u16]],
    expected: &[&[u16]],
    chunk_bytes: usize,
    indexed: Option<&'a IndexedInputs<'_>>,
) -> Result<Contraction<'a>> {
    if expected.iter().any(|out| out.len() != anchor.rows) {
        return Err("incorrect joint projection output extent".into());
    }
    let (k, rows, dw) = (anchor.k, anchor.rows, anchor.weight_grid.len());
    let padded_k = k.next_power_of_two();
    let plane = padded_k
        .checked_mul(rows.next_power_of_two())
        .ok_or("weight plane overflow")?;
    if plane.checked_mul(dw.next_power_of_two()) != Some(packed.len()) {
        return Err("incorrect registered weight plane extent".into());
    }
    let (lanes, digits) = if let Some(data) = indexed {
        if data.rows.len() != activations.len()
            || data
                .rows
                .iter()
                .zip(activations)
                .any(|(r, x)| !r.matches(x))
        {
            return Err("indexed activation changed".into());
        }
        (
            Cow::Borrowed(data.lanes.as_slice()),
            Cow::Borrowed(data.digits.as_slice()),
        )
    } else {
        let grids = activations
            .iter()
            .map(|x| Bf16DigitGrid::from_words(x))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let started = profile::start();
        let lanes = Bf16DigitGrid::pack_lanes(activations, &grids, k)?;
        profile::add(profile::DIGIT_LANES, started);
        let digits = grids.iter().map(|g| g.len()).collect();
        (Cow::Owned(lanes), Cow::Owned(digits))
    };
    let width = lanes.len() / padded_k;
    // Scale by one plane and one raw product per lane. Actual per-row data
    // takes dw*padded_k weight bytes and 4*sum(dw+g-1) output bytes.
    let chunk_rows = (chunk_bytes / (padded_k + size_of::<i32>() * width)).clamp(1, rows);
    Ok(Contraction {
        backend,
        packed,
        dw,
        plane,
        rows,
        chunk_rows,
        padded_k,
        lanes,
        digits,
    })
}

impl<'a> Contraction<'a> {
    pub(super) fn try_indexed(&self) -> Result<Option<oboro::cuda::IndexedSession<'a>>> {
        let start = profile::start();
        let session = self.backend.resident_indexed(
            self.weights(0, self.rows),
            self.dw,
            self.rows,
            &self.lanes,
            self.padded_k,
            &self.digits,
        )?;
        profile::add(profile::DEVICE_SUMS, start);
        Ok(session)
    }

    fn weights(&self, first: usize, count: usize) -> &[i8] {
        let start = first * self.padded_k;
        &self.packed[start..(self.dw - 1) * self.plane + start + count * self.padded_k]
    }

    /// The OBPC kernel handles complete 256-row groups. On a raw retry,
    /// discard any earlier chunks and keep the already prepared digit lanes.
    pub(super) fn try_pack(&self) -> Result<Option<Vec<Vec<u8>>>> {
        let chunk = self.chunk_rows / 256 * 256;
        if chunk == 0 || self.rows % 256 != 0 || self.digits.is_empty() {
            return Ok(None);
        }
        let mut positions = vec![Vec::new(); self.digits.len()];
        for first in (0..self.rows).step_by(chunk) {
            let rows = chunk.min(self.rows - first);
            let start = profile::start();
            let encoded = self.backend.try_pack_obpc(
                self.weights(first, rows),
                self.plane,
                self.dw,
                rows,
                &self.lanes,
                self.padded_k,
                &self.digits,
                &mut positions,
            )?;
            profile::add(profile::DEVICE_SUMS, start);
            if !encoded {
                return Ok(None);
            }
        }
        Ok(Some(positions))
    }

    pub(super) fn sums(&self) -> Result<PositionSums> {
        let (rows, dw, chunk_rows) = (self.rows, self.dw, self.chunk_rows);
        let digits = &self.digits[..];
        if digits.is_empty() {
            return Ok(PositionSums::Joined(Vec::new()));
        }
        let run = |first: usize, count: usize| -> Result<Vec<i32>> {
            let started = profile::start();
            let sums = self.backend.int8_diagonals(
                self.weights(first, count),
                self.plane,
                dw,
                count,
                &self.lanes,
                self.padded_k,
                digits,
            )?;
            profile::add(profile::DEVICE_SUMS, started);
            Ok(sums)
        };
        if chunk_rows == rows {
            let cells = run(0, rows)?;
            let mut offsets = Vec::with_capacity(digits.len() + 1);
            let mut end = 0usize;
            offsets.push(end);
            for &g in digits {
                end = end
                    .checked_add(rows * (dw + g - 1))
                    .ok_or("joint diagonal extent overflow")?;
                offsets.push(end);
            }
            if end != cells.len() {
                return Err("incorrect joint diagonal extent".into());
            }
            return Ok(PositionSums::Tile { cells, offsets });
        }

        // Row chunks arrive in order, so every position's sums are appended once.
        let mut result: Vec<_> = digits
            .iter()
            .map(|&g| Vec::with_capacity(rows * (dw + g - 1)))
            .collect();
        for first in (0..rows).step_by(chunk_rows) {
            let count = chunk_rows.min(rows - first);
            let sums = run(first, count)?;
            let started = profile::start();
            let mut sums = sums.as_slice();
            for (diagonals, &g) in result.iter_mut().zip(digits) {
                let pitch = dw + g - 1;
                let (chunk, rest) = sums
                    .split_at_checked(count * pitch)
                    .ok_or("incorrect joint diagonal extent")?;
                diagonals.extend_from_slice(chunk);
                sums = rest;
            }
            if !sums.is_empty() {
                return Err("incorrect joint diagonal extent".into());
            }
            profile::add(profile::SUMS_COPY, started);
        }
        Ok(PositionSums::Joined(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::core::WireLimits;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::pcs::LigeritoLevelSpec;

    #[test]
    fn ragged_digit_planes_match_independent_per_position_dots() {
        let weights = [
            0x3f80, 0xc300, 0x3fc0, 0, 0x4080, 0xc000, 0x8000, 0x3f80, 0x4300, 0, 0xbe80, 0x3f00,
            0xc000, 0x4040, 0x4000,
        ];
        let xs = vec![
            vec![0x4000, 0xbf80, 0x8000, 0x4000, 0x3f80],
            vec![0x0080, 0x3f80, 0xbe80, 0, 0xc040],
            vec![0; 5],
        ];
        let grid = Bf16DigitGrid::from_words(&weights).unwrap();
        assert_eq!(grid.len(), 2);
        let level = |level, log_cols| LigeritoLevelSpec {
            level,
            log_cols,
            log_rows: 1,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        };
        let anchor = Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512: [0; 64],
            weight_grid: grid,
            rows: 3,
            k: 5,
            low_output_bits: 2,
            levels: vec![level(0, 5), level(1, 4)],
            source_ids: vec![19, 20],
        };
        let mut packed = vec![0; 2 * 4 * 8];
        for (r, row) in weights.chunks_exact(5).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                let mut digits = [0; 2];
                grid.digits(v, &mut digits).unwrap();
                for (d, &cell) in digits.iter().enumerate() {
                    packed[d * 32 + r * 8 + i] = cell;
                }
            }
        }
        let reference: Vec<_> = xs
            .iter()
            .map(|x| Bf16ProjectionContractions::from_operands(&weights, x).unwrap())
            .collect();
        let ys: Vec<_> = reference.iter().map(|c| c.output_bits.clone()).collect();
        let ds: Vec<_> = reference.iter().map(|c| c.diagonals().unwrap()).collect();
        let backend = CpuReferenceGpuBackend;
        assert_eq!(
            check_cohort(&backend, &anchor, &packed, &xs, &ys).unwrap(),
            ds
        );
        // Force two output chunks (2 real rows, then 1).
        let cells: usize = reference.iter().map(|c| c.input_grid.len()).sum();
        let bytes = 2 * (8 + size_of::<i32>() * (cells + 1));
        let (x_refs, y_refs): (Vec<_>, Vec<&[u16]>) = (
            xs.iter().map(Vec::as_slice).collect(),
            ys.iter().map(Vec::as_slice).collect(),
        );
        let chunk_plan =
            check_chunks(&backend, &anchor, &packed, &x_refs, &y_refs, bytes, None).unwrap();
        assert!(chunk_plan.try_pack().unwrap().is_none());
        assert!(chunk_plan.try_indexed().unwrap().is_none());
        let chunks = chunk_plan.sums().unwrap();
        assert!(matches!(chunks, PositionSums::Joined(_)));
        assert_eq!(chunks.slices(), ds);
        assert_eq!(chunks.into_owned(), ds);
        // Two cohorts share the chunks and come back in their own order and sizes.
        let cohorts = [(&xs[..1], &ys[..1]), (&xs[1..], &ys[1..])];
        // The middle position spans more than the eight indexed planes.
        assert!(IndexedInputs::new(&anchor, cohorts.iter().map(|c| c.0)).is_err());
        let prepared = IndexedInputs::new(&anchor, [&xs[..1], &xs[2..]]).unwrap();
        let other = xs.clone();
        let reused = [(&other[..1], &ys[..1]), (&other[2..], &ys[2..])];
        let plan = prepare(&backend, &anchor, &packed, &reused, Some(&prepared)).unwrap();
        assert_eq!(plan.lanes.as_ptr(), prepared.lanes.as_ptr());
        assert_eq!(
            plan.sums().unwrap().slices(),
            [ds[0].as_slice(), ds[2].as_slice()]
        );
        for changed in [vec![reused[1]], vec![reused[1], reused[0]]] {
            assert!(prepare(&backend, &anchor, &packed, &changed, Some(&prepared)).is_err());
        }
        let split = check_cohorts(&backend, &anchor, &packed, &cohorts).unwrap();
        assert_eq!(split, [ds[..1].to_vec(), ds[1..].to_vec()]);
        // A whole tile is one allocation. Borrowing its mixed-width positions
        // must preserve canonical bytes and digest for both cohorts.
        let tile = contract_cohorts(&backend, &anchor, &packed, &cohorts).unwrap();
        let positions = tile.slices();
        let PositionSums::Tile { cells, .. } = &tile else {
            panic!("whole tile was copied");
        };
        assert_eq!(positions[0].as_ptr(), cells.as_ptr());
        assert_eq!(positions, ds);
        let mut frame = Vec::new();
        let limits = WireLimits::default();
        for range in [0..1, 1..xs.len()] {
            let (expected, digest) = anchor
                .claims_frame(&xs[range.clone()], &ds[range.clone()], &limits)
                .unwrap();
            let got = anchor
                .claims_frame_slices_into(
                    &xs[range.clone()],
                    &positions[range],
                    &limits,
                    &mut frame,
                )
                .unwrap();
            assert_eq!(frame, expected);
            assert_eq!(got, digest);
        }
        assert!(anchor
            .claims_frame_slices_into(&xs[..1], &[&positions[0][1..]], &limits, &mut frame)
            .is_err());
        // The many-cohort entry fixes extents. Its caller's opening checks the outputs.
        assert!(check_cohorts(&backend, &anchor, &packed, &[(&xs[..1], &ys[..2])]).is_err());
        let mut wrong = ys.clone();
        wrong[1][2] ^= 1;
        assert!(check_cohort(&backend, &anchor, &packed, &xs, &wrong).is_err());
        assert!(check_cohort(&backend, &anchor, &packed[1..], &xs, &ys).is_err());
        assert!(check_cohort(&backend, &anchor, &packed, &xs, &ys[..2]).is_err());
    }
}
