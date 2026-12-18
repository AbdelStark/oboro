//! Signed products stay in the alternate quadratic buffer until expansion.
//! Only public frames with mask offsets and the small folds cross the bus.
use super::{field, indexed_prefix, CudaDevice, DeviceError, QuadOp, ResidentQuad, F};
use crate::indexed_claims::{payload_len, Panel, MASKS, MAX_WIDTH, PANEL_POSITIONS, POSITIONS};
use crate::DiagonalPlan;
use oboro_core::check_integer_span;

// Private driver shape flag, never serialized. See QUAD_QUARTER in resident_quad.h.
const QUARTER: u32 = 1 << 31;

#[repr(C)]
pub(crate) struct IndexedShape {
    pub(crate) quad: [u32; 4],
    header: [u32; 4],
    words: u32,
    k: u32,
    planes: u32,
    lanes: u32,
}

#[cfg_attr(not(oboro_hopper_image), allow(dead_code))]
pub(crate) enum IndexedStep<'a> {
    Contract(&'a [u8], &'a [i8], &'a [u64]),
    Pack(&'a [[i32; 18]], u32, &'a mut [u32]),
    Download(usize, &'a mut [u8]),
    Fold(&'a [F], &'a [[u32; 3]], u32),
    Expand(&'a [F], &'a [[F; MASKS]]),
}

/// One pass over public OBIC frames followed by a rank fold and expansion.
pub struct ResidentIndexed<'a> {
    quad: ResidentQuad<'a>,
    layout: IndexedShape,
    directory: Vec<[u32; 3]>,
    scratch: Vec<u8>,
    packed: usize,
    folded: bool,
}

/// The compact payload stays in this quad's scratch space until the next step.
pub struct IndexedDownload<'s, 'd> {
    quad: &'s mut ResidentQuad<'d>,
    layout: &'s IndexedShape,
    packed: &'s mut usize,
    count: usize,
    offset: usize,
    remaining: usize,
}

impl IndexedDownload<'_, '_> {
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    pub fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), DeviceError> {
        let left = self
            .remaining
            .checked_sub(dst.len())
            .ok_or(DeviceError::Shape)?;
        if !dst.is_empty() {
            let op = IndexedStep::Download(self.offset, dst);
            self.quad.index_step(self.layout, op, &mut [])?;
            self.offset += dst.len();
            self.remaining = left;
            if left == 0 {
                *self.packed += self.count;
            }
        }
        Ok(())
    }
}

impl IndexedShape {
    // diagonal_plan proved the i32 epilogue and derived the per-lane
    // offsets. Insert one column of ranks before each position's products.
    fn plan(
        plan: &mut DiagonalPlan,
        planes: usize,
        digits: &[usize],
    ) -> Option<(Self, Vec<[u32; 3]>)> {
        let [k, rows, lanes] = plan.shape;
        let stride = rows.next_power_of_two();
        let count = digits.len() as u32;
        let width = planes + digits.iter().max()? - 1;
        let n = stride * count.next_power_of_two();
        if plan.work != 0 || n < 4096 || width > MAX_WIDTH {
            return None;
        }
        let start = 4 + 16 * (stride as usize + width) + (3 + 16 * MASKS) * digits.len();
        let words = start + plan.cells + rows as usize * digits.len();
        if words > 16 * n as usize || words > u32::MAX as usize / 4 {
            return None;
        }
        let dims = n.ilog2();
        let prefix = indexed_prefix(dims, stride, count, words).ok()?;
        let stored = if prefix == 0 { n } else { prefix } as usize;
        let stage = (lanes as usize + stride as usize * planes) * k as usize + 8 * plan.table.len();
        if stage > 128 * stored || (MASKS + 1) * width * digits.len() > stored {
            return None;
        }
        // The raw table shares its final three quarters with the expanded pair.
        // Leave room for one reverse stripe above all read-only metadata.
        let scratch = 16 * stored;
        let pack = (72 + 4 * MASKS + 2 * Panel::<POSITIONS>::pitch(rows as usize, width))
            * POSITIONS.min(digits.len());
        let quarter = stage <= 64 * stored + scratch
            && 4 * start + 64 * stride as usize <= scratch
            && pack <= scratch
            && 64 * (MASKS + 1) * width * digits.len() <= scratch;
        let mut directory = Vec::with_capacity(digits.len());
        let mut lane = 0;
        for (i, &g) in digits.iter().enumerate() {
            let shift = start + i * rows as usize;
            let base = shift + plan.table[lane] as usize;
            directory.push([base as u32, (planes + g - 1) as u32, 0]);
            for offset in &mut plan.table[lane..lane + g] {
                *offset += (shift + rows as usize) as u64;
            }
            lane += g;
        }
        let layout = Self {
            quad: [dims, 1, 0, prefix | if quarter { QUARTER } else { 0 }],
            header: [stride, rows, count, width as u32],
            words: words as u32,
            k,
            planes: planes as u32,
            lanes,
        };
        Some((layout, directory))
    }
}

impl CudaDevice {
    /// Contract a public tile into the storage later used by its sumcheck.
    /// K is padded to the spacing of the input rows. Weight planes have
    /// next_power_of_two(rows) rows between their starts.
    pub fn resident_indexed(
        &self,
        lanes: &[u8],
        weights: &[i8],
        k: usize,
        rows: usize,
        planes: usize,
        digits: &[usize],
    ) -> Result<Option<ResidentIndexed<'_>>, DeviceError> {
        if !(8..=8192).contains(&rows)
            || !(1..=8192).contains(&digits.len())
            || !(1..=16384).contains(&k)
            || !(1..=8).contains(&planes)
            || digits.iter().any(|g| !(1..=8).contains(g))
        {
            return Ok(None);
        }
        let mut plan = self.diagonal_plan(
            lanes,
            weights,
            k,
            k,
            rows,
            rows.next_power_of_two(),
            planes,
            digits,
        )?;
        let Some((layout, directory)) = IndexedShape::plan(&mut plan, planes, digits) else {
            return Ok(None);
        };
        let mut quad = ResidentQuad {
            device: self,
            slot: None,
            shape: layout.quad,
            round: 0,
            next: None,
        };
        let op = IndexedStep::Contract(lanes, weights, &plan.table);
        match quad.index_step(&layout, op, &mut []) {
            Ok(()) => Ok(Some(ResidentIndexed {
                quad,
                layout,
                directory,
                scratch: Vec::new(),
                packed: 0,
                folded: false,
            })),
            Err(DeviceError::HbmBudgetExceeded { .. } | DeviceError::Allocation) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl ResidentQuad<'_> {
    fn index_step(
        &mut self,
        layout: &IndexedShape,
        op: IndexedStep<'_>,
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        #[cfg(oboro_hopper_image)]
        {
            if let Err(e) = self
                .device
                .driver
                .index_step(&mut self.slot, layout, op, out)
            {
                let cleanup = self.close();
                if e != DeviceError::ContextStateUncertain {
                    cleanup?;
                }
                return Err(e);
            }
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (layout, op, out);
            Err(DeviceError::Unavailable)
        }
    }
}

impl<'a> ResidentIndexed<'a> {
    fn scratch_bytes(&self) -> usize {
        let [dims, _, _, shape] = self.layout.quad;
        let prefix = shape & !QUARTER;
        let stored = if prefix == 0 { 1 << dims } else { prefix } as usize;
        let scratch = if shape & QUARTER == 0 { 64 } else { 16 };
        scratch * stored
    }

    /// Maximum contiguous positions at this tile's worst-case row pitch.
    pub fn pack_limit(&self) -> usize {
        let [_, rows, _, width] = self.layout.header;
        let pitch = Panel::<POSITIONS>::pitch(rows as usize, width as usize);
        (self.scratch_bytes() / (72 + 4 * MASKS + 2 * pitch)).min(PANEL_POSITIONS)
    }

    /// Pack the next contiguous positions. A tenth distinct mask requires
    /// discarding this whole session before the existing exact retry.
    /// Each layout holds the length, then up to nine relative mask offsets.
    pub fn pack(
        &mut self,
        rows: usize,
        positions: &[(&[i32], i32)],
        layout: &mut [[u32; MASKS + 1]],
    ) -> Result<Option<&[u8]>, DeviceError> {
        // Keep the contiguous host API for callers that require one slice.
        let mut buf = std::mem::take(&mut self.scratch);
        let Some(mut panel) = self.pack_panel(rows, positions, layout)? else {
            return Ok(None);
        };
        let len = panel.remaining();
        buf.try_reserve_exact(len.saturating_sub(buf.len()))
            .map_err(|_| DeviceError::Allocation)?;
        buf.resize(len, 0);
        panel.read_exact(&mut buf)?;
        self.scratch = buf;
        Ok(Some(&self.scratch))
    }

    /// Check all lengths before exposing the next contiguous panel.
    pub fn pack_panel(
        &mut self,
        rows: usize,
        positions: &[(&[i32], i32)],
        layout: &mut [[u32; MASKS + 1]],
    ) -> Result<Option<IndexedDownload<'_, 'a>>, DeviceError> {
        if self.folded
            || rows != self.layout.header[1] as usize
            || positions.len() != layout.len()
            || positions.len() > self.directory.len() - self.packed
        {
            return Err(DeviceError::Shape);
        }
        let entries = &self.directory[self.packed..self.packed + positions.len()];
        let mut panel = Panel::<PANEL_POSITIONS>::describe(
            rows,
            positions
                .iter()
                .zip(entries)
                .map(|(&(bounds, e), entry)| (bounds, e, rows * entry[1] as usize)),
        )?;
        for (desc, entry) in panel.fields.iter_mut().zip(entries) {
            desc[0] = (entry[0] + rows as u32) as i32;
        }
        let slots = panel.pitch * panel.count;
        let bytes = slots + 4 * MASKS * panel.count;
        if slots + bytes + 72 * panel.count > self.scratch_bytes() {
            return Ok(None);
        }
        let mut directory = [0u32; PANEL_POSITIONS * (MASKS + 1)];
        let directory = &mut directory[..panel.count * (MASKS + 1)];
        let op = IndexedStep::Pack(&panel.fields[..panel.count], panel.pitch as u32, directory);
        self.quad.index_step(&self.layout, op, &mut [])?;
        let (lengths, offsets) = directory.split_at(panel.count);
        let Some(len) = payload_len(lengths.iter().copied().map(u32::from_le), panel.pitch)? else {
            return Ok(None);
        };
        for ((dst, &size), block) in layout
            .iter_mut()
            .zip(lengths)
            .zip(offsets.chunks_exact(MASKS))
        {
            dst[0] = u32::from_le(size);
            for (slot, &offset) in dst[1..].iter_mut().zip(block) {
                *slot = u32::from_le(offset);
            }
        }
        Ok(Some(IndexedDownload {
            quad: &mut self.quad,
            layout: &self.layout,
            packed: &mut self.packed,
            count: panel.count,
            offset: 72 * panel.count + bytes,
            remaining: len,
        }))
    }

    /// Per position return nine raw rank folds, then the grouped
    /// fold by start column. All rows are zero padded to the widest grid.
    pub fn fold(&mut self, alpha: &[F], k: usize) -> Result<Vec<F>, DeviceError> {
        let [stride, _, count, width] = self.layout.header;
        if self.folded
            || self.packed != count as usize
            || alpha.len() != stride as usize
            || k == 0
            || k > self.layout.k as usize
        {
            return Err(DeviceError::Shape);
        }
        let bound = 2 * k as u32 * 127 * 127;
        check_integer_span(2 * i128::from(bound)).map_err(|_| DeviceError::Shape)?;
        // The schedule checks span + |claim| <= HALF_M31 and span >= |claim|.
        check_integer_span(2 * ((1 << 29) - 1)).map_err(|_| DeviceError::Shape)?;
        let n = (MASKS + 1) * (count * width) as usize;
        let mut raw = Vec::new();
        raw.try_reserve_exact(n)
            .map_err(|_| DeviceError::Allocation)?;
        raw.resize(n, [0; 16]);
        let op = IndexedStep::Fold(alpha, &self.directory, bound);
        self.quad.index_step(&self.layout, op, &mut raw)?;
        self.folded = true;
        Ok(raw.into_iter().map(field).collect())
    }

    /// The caller checks the middle coefficient before supplying powers.
    pub fn expand(
        mut self,
        powers: &[F],
        scales: &[[F; MASKS]],
    ) -> Result<ResidentQuad<'a>, DeviceError> {
        let width = self.layout.header[3] as usize;
        if !self.folded || powers.len() < width || scales.len() != self.directory.len() {
            return Err(DeviceError::Shape);
        }
        let op = IndexedStep::Expand(&powers[..width], scales);
        self.quad.index_step(&self.layout, op, &mut [])?;
        self.quad.next = Some(QuadOp::Round);
        Ok(self.quad)
    }

    /// Confirm the wipe before switching to the portable path.
    pub fn close(mut self) -> Result<(), DeviceError> {
        self.quad.close()
    }
}

#[test]
fn product_and_rank_ranges_partition_the_alternate_buffer() {
    // Ragged live rows, partial final cohort, and a compact prefix.
    let digits: Vec<_> = (0..65).map(|p| 1 + p % 3).collect();
    let mut table = Vec::new();
    let mut cells = 0;
    for &g in &digits {
        table.extend((0..g).map(|j| (cells + j) as u64));
        cells += 39 * (g + 1);
    }
    let lanes = table.len();
    let pitches: Vec<_> = digits
        .iter()
        .flat_map(|&g| std::iter::repeat((g + 1) as u64).take(g))
        .collect();
    table.extend_from_slice(&pitches);
    let mut plan = DiagonalPlan {
        shape: [32, 39, 1 + lanes as u32],
        packed: 0,
        table,
        work: 1,
        cells,
    };
    assert!(IndexedShape::plan(&mut plan, 2, &digits).is_none());
    plan.work = 0;
    let (layout, directory) = IndexedShape::plan(&mut plan, 2, &digits).unwrap();
    assert_eq!(layout.quad, [13, 1, 0, 4224]);
    assert_eq!(layout.header, [64, 39, 65, 4]);
    assert_eq!(plan.table[lanes..], pitches);
    let mut next = 4 + 16 * (64 + 4) + (3 + 144) * 65;
    let mut offsets = plan.table[..lanes].iter();
    for (&g, desc) in digits.iter().zip(directory) {
        assert_eq!(desc, [next, (g + 1) as u32, 0]);
        next += 39;
        for j in 0..g {
            assert_eq!(offsets.next(), Some(&(u64::from(next) + j as u64)));
        }
        next += 39 * (g + 1) as u32;
    }
    assert!(offsets.next().is_none());
    assert_eq!(next, layout.words);
    assert!(next <= 16 * layout.quad[3]);
}

#[test]
fn quarter_scratch_requires_room_for_both_upload_and_rank_output() {
    fn shape(k: u32, g: usize) -> [u32; 4] {
        let lanes = 128 * g;
        let mut plan = DiagonalPlan {
            shape: [k, 127, 1 + lanes as u32],
            packed: 0,
            table: vec![0; 2 * lanes],
            work: 0,
            cells: 127 * 128 * (1 + g),
        };
        IndexedShape::plan(&mut plan, 2, &[g; 128]).unwrap().0.quad
    }
    // With three diagonals, 513*K + 4096 bytes must fit 80*16384.
    assert_eq!(shape(2544, 2), [14, 1, 0, QUARTER]);
    assert_eq!(shape(2560, 2), [14, 1, 0, 0]);
    // The fourth diagonal crosses the 16*16384-byte rank scratch cap.
    assert_eq!(shape(32, 3), [14, 1, 0, 0]);
}
