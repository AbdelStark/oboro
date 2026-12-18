//! Bounded staging for public OBIC frames.
use super::{check_bytes, CudaDevice, DeviceError};
use oboro_core::check_integer_span;

const BOUND: i32 = 2 * 16384 * 127 * 127;
pub(crate) const MASKS: usize = 9;
pub(crate) const POSITIONS: usize = 32;
pub(crate) const PANEL_POSITIONS: usize = 8 * POSITIONS;
pub(crate) const MAX_WIDTH: usize = 15;

pub(crate) struct Panel<const LIMIT: usize = POSITIONS> {
    pub(crate) fields: [[i32; 18]; LIMIT],
    pub(crate) count: usize,
    cells: usize,
    pub(crate) pitch: usize,
}

impl Panel {
    fn new(rows: usize, positions: &[(&[i32], i32, &[i32])]) -> Result<Self, DeviceError> {
        Self::describe(rows, positions.iter().map(|&(b, e, v)| (b, e, v.len())))
    }
}

impl<const LIMIT: usize> Panel<LIMIT> {
    pub(crate) fn describe<'a>(
        rows: usize,
        positions: impl ExactSizeIterator<Item = (&'a [i32], i32, usize)>,
    ) -> Result<Self, DeviceError> {
        let count = positions.len();
        if !(1..=8192).contains(&rows) || !(1..=LIMIT).contains(&count) {
            return Err(DeviceError::Shape);
        }
        check_integer_span(2 * i128::from(BOUND)).map_err(|_| DeviceError::Shape)?;
        let mut fields = [[0; 18]; LIMIT];
        let mut cells = 0;
        let mut widest = 0;
        for (desc, (bounds, exponent, len)) in fields.iter_mut().zip(positions) {
            let d = bounds.len();
            if !(1..=MAX_WIDTH).contains(&d)
                || !(-266..=254).contains(&exponent)
                || bounds.iter().any(|b| !(0..=BOUND).contains(b))
                || len != d * rows
            {
                return Err(DeviceError::Shape);
            }
            desc[..3].copy_from_slice(&[cells as i32, d as i32, exponent]);
            desc[3..3 + d].copy_from_slice(bounds);
            cells += len;
            widest = widest.max(d);
        }
        Ok(Self {
            fields,
            count,
            cells,
            pitch: Self::pitch(rows, widest),
        })
    }

    pub(crate) fn pitch(rows: usize, widest: usize) -> usize {
        // Raw32 always fits. Each rank boundary adds at most one block
        // per column. Include the length word, tags, masks and alignment.
        let blocks = rows.div_ceil(256);
        let tags = blocks + (blocks + MASKS - 1) * widest;
        (4 + 4 * rows * (1 + widest) + 2 * MASKS + tags).next_multiple_of(4)
    }

    fn output_size(&self, limit: u64) -> Result<usize, DeviceError> {
        let n = self.pitch * self.count;
        check_bytes([self.cells, self.count, n], [4, 18 * 4, 1], limit)?;
        Ok(n)
    }
}

#[cfg(any(oboro_hopper_image, test))]
fn compact(mut out: Vec<u8>, pitch: usize) -> Result<Option<Vec<u8>>, DeviceError> {
    let directory = out.len() - 4 * (out.len() / pitch);
    let lengths = out[directory..]
        .chunks_exact(4)
        .map(|p| u32::from_le_bytes(p.try_into().unwrap()));
    Ok(payload_len(lengths, pitch)?.map(|len| {
        out.truncate(len);
        out
    }))
}

pub(crate) fn payload_len(
    lengths: impl Iterator<Item = u32>,
    pitch: usize,
) -> Result<Option<usize>, DeviceError> {
    let mut at = 0;
    let mut retry = false;
    for size in lengths {
        let size = size as usize;
        // Never let one unsupported dictionary hide a different invalid row.
        if size == 0 {
            retry = true;
        } else if size > pitch - 4 {
            return Err(DeviceError::Launch);
        } else {
            at += size;
        }
    }
    Ok((!retry).then_some(at))
}

impl CudaDevice {
    /// Encode a public frame body from (diagonal bounds, grid exponent,
    /// row-major products) per position. None requests CPU packing when
    /// any position needs more than nine distinct masks.
    pub fn indexed_claims(
        &self,
        rows: usize,
        positions: &[(&[i32], i32, &[i32])],
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        let panel = Panel::new(rows, positions)?;
        let size = panel.output_size(self.arena.cap_bytes())?;
        #[cfg(oboro_hopper_image)]
        {
            let mut cells = Vec::new();
            cells
                .try_reserve_exact(panel.cells)
                .map_err(|_| DeviceError::Allocation)?;
            for &(_, _, sums) in positions {
                cells.extend_from_slice(sums);
            }
            let mut out = Vec::new();
            out.try_reserve_exact(size)
                .map_err(|_| DeviceError::Allocation)?;
            out.resize(size, 0);
            self.driver.indexed_claims(
                &cells,
                &panel.fields[..panel.count],
                &mut out,
                rows,
                panel.pitch,
            )?;
            compact(out, panel.pitch)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (size, panel.fields);
            Err(DeviceError::Unavailable)
        }
    }
}

#[test]
fn largest_frame_fits_the_indexed_issuer_scratch() {
    let bounds = [BOUND; MAX_WIDTH];
    let row_sums = vec![0; 8192 * MAX_WIDTH];
    let panel = Panel::new(
        8192,
        &[(bounds.as_slice(), -266, row_sums.as_slice()); POSITIONS],
    )
    .unwrap();
    let output = panel.output_size(32 << 20).unwrap();
    let bytes: usize = [
        4 * panel.cells,
        std::mem::size_of_val(&panel.fields),
        output,
    ]
    .map(|n| super::align256(n).unwrap())
    .into_iter()
    .sum();
    assert_eq!(bytes, 32_529_152);
    assert!(bytes <= 32 << 20);
}

#[test]
fn validate_every_descriptor_before_launch() {
    let one = [1];
    let tall = [BOUND; MAX_WIDTH];
    let all = [0; 2 * MAX_WIDTH];
    let input = [(&one[..], -266, &[1, -1][..]), (&tall[..], 254, &all[..])];
    let p = Panel::new(2, &input).unwrap();
    assert_eq!(p.fields[1][..3], [2, 15, 254]);
    assert_eq!(p.fields[1][3..], tall);
    assert_eq!(p.cells, 32);
    let bytes = 4 * p.cells + 72 * p.count + p.pitch * p.count;
    assert!(p.output_size(bytes as u64 - 1).is_err());
    assert_eq!(p.output_size(bytes as u64).unwrap(), p.pitch * p.count);
    assert!(Panel::new(0, &input).is_err());
    assert!(Panel::new(8193, &input).is_err());
    assert!(Panel::new(2, &[]).is_err());
    assert!(Panel::new(2, &[input[0]; 33]).is_err());
    for (bounds, e, values) in [
        (&[BOUND + 1][..], 0, &[1, 2][..]),
        (&[-1], 0, &[1, 2]),
        (&one, 255, &[1, 2]),
        (&one, -267, &[1, 2]),
        (&one, 0, &[0]),
        (&[0; 16], 0, &[0; 32]),
        (&[], 0, &[]),
    ] {
        assert!(Panel::new(2, &[input[0], (bounds, e, values)]).is_err());
    }
}

#[test]
fn retry_does_not_hide_an_error_in_another_position() {
    let pair = |x: u32, y: u32| {
        let mut bytes: Vec<_> = (1..=8).collect();
        bytes.extend(x.to_le_bytes());
        bytes.extend(y.to_le_bytes());
        compact(bytes, 8)
    };
    assert_eq!(pair(4, 3).unwrap(), Some((1..=7).collect()));
    assert_eq!(pair(0, 4).unwrap(), None);
    assert_eq!(pair(0, u32::MAX), Err(DeviceError::Launch));
    assert_eq!(pair(5, 0), Err(DeviceError::Launch));
}

#[test]
fn resident_panels_check_every_position_across_frame_boundaries() {
    let full = [BOUND; MAX_WIDTH];
    let row = (&full[..], -266, MAX_WIDTH * 8192);
    let mut inputs = [row; PANEL_POSITIONS + 1];
    let describe = |n| Panel::<PANEL_POSITIONS>::describe(8192, inputs[..n].iter().copied());
    assert!(describe(0).is_err() && describe(PANEL_POSITIONS + 1).is_err());
    let panel = describe(PANEL_POSITIONS).unwrap();
    assert_eq!(panel.fields[255][0], 255 * MAX_WIDTH as i32 * 8192);
    assert_eq!(panel.cells, PANEL_POSITIONS * MAX_WIDTH * 8192);
    assert!(panel.count * (panel.pitch * 2 + 72 + 4 * MASKS) <= 16 * 8192 * 5115);
    inputs[254].2 -= 1;
    assert!(Panel::<PANEL_POSITIONS>::describe(8192, inputs[..255].iter().copied()).is_err());
}
