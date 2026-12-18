//! One checked HBM allocation for a lockstep multi-window quadratic fold.
use crate::{CudaDevice, DeviceError};
use oboro_core::{Ext16M31 as F, Redacted, M31};

pub(crate) mod indexed;

// Aligned with enum quad_op in resident_quad.h.
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub(crate) enum QuadOp {
    Build,
    Round,
    Terminals,
    Combine,
    Expand,
}

pub(crate) enum QuadInput<'a> {
    Fields(&'a [F]),
    Indexed(&'a [u32], &'a [&'a [i32]]),
}

/// All windows have the same number of variables and share each coordinate.
pub struct ResidentQuad<'a> {
    device: &'a CudaDevice,
    slot: Option<usize>,
    // Logical log2(rows), window count, column count (zero for a dense
    // pair) and indexed prefix (zero for full), with bit 31 for quarter scratch.
    shape: [u32; 4],
    round: u32,
    next: Option<QuadOp>,
}

fn field(words: [u32; 16]) -> F {
    // All limbs were checked under the context lock.
    F::from_m31_limbs(words.map(M31::new))
}

// The first six bindings each need an even number of output rows.
// Retain full storage when the alternate buffer must stage a larger upload.
fn indexed_prefix(
    dims: u32,
    stride: u32,
    positions: u32,
    words: usize,
) -> Result<u32, DeviceError> {
    let n = 1u32 << dims;
    let live = stride.checked_mul(positions).ok_or(DeviceError::Shape)?;
    if live <= n / 2 || live > n {
        return Err(DeviceError::Shape);
    }
    let stored = live.next_multiple_of(128).max(4096);
    Ok(if stored < n && words <= 16 * stored as usize {
        stored
    } else {
        0
    })
}

#[test]
fn shorter_indexed_tables_must_still_hold_the_upload() {
    let live = 8192 * 5115;
    let words = 16 * live as usize;
    assert_eq!(indexed_prefix(26, 8192, 5115, words), Ok(live));
    assert_eq!(indexed_prefix(26, 8192, 5115, words + 1), Ok(0));
    assert_eq!(indexed_prefix(13, 64, 65, 1), Ok(4224));
    assert_eq!(indexed_prefix(13, 64, 128, 1), Ok(0));
    for n in [0, 64, 129, u32::MAX] {
        assert!(indexed_prefix(13, 64, n, 1).is_err());
    }
}

impl CudaDevice {
    /// Each layout entry is [column count, point count]. Concatenate
    /// columns window-major. Controls are the shared column powers followed
    /// for each window by all points' low eq factors, then all high factors.
    pub fn cc_quad_session(
        &self,
        dims: u32,
        layout: &[[u32; 2]],
        columns: &[&[M31]],
        controls: &[F],
    ) -> Result<ResidentQuad<'_>, DeviceError> {
        if !(12..=21).contains(&dims) || !(1..=20).contains(&layout.len()) {
            return Err(DeviceError::Shape);
        }
        let mut max_cols = 0;
        let mut total = 0;
        let mut points = 0;
        for &[c, p] in layout {
            if !(1..=197).contains(&c) || !(2..=3).contains(&p) {
                return Err(DeviceError::Shape);
            }
            max_cols = max_cols.max(c);
            total += c as usize;
            points += p as usize;
        }
        let low = dims.div_ceil(2).max(7);
        let factors = (1usize << low) + (1usize << (dims - low));
        if columns.len() != total
            || columns.iter().any(|c| c.len() != 1usize << dims)
            || controls.len() != max_cols as usize + points * factors
            || controls[0] != F::ONE
        {
            return Err(DeviceError::Shape);
        }
        self.begin_quad(
            [dims, layout.len() as u32, max_cols, 0],
            layout,
            columns,
            QuadInput::Fields(controls),
        )
    }

    /// Upload two concatenated extension-field tables. Their opening ends at
    /// terminals, with no retained witness for a later combination.
    pub fn cc_quad_pair(&self, tables: &[F]) -> Result<Option<ResidentQuad<'_>>, DeviceError> {
        if tables.len() < 2 || !tables.len().is_power_of_two() {
            return Err(DeviceError::Shape);
        }
        let dims = tables.len().ilog2() - 1;
        if !(12..=26).contains(&dims) {
            return Ok(None);
        }
        self.begin_quad([dims, 1, 0, 0], &[], &[], QuadInput::Fields(tables))
            .map(Some)
    }

    /// Expand the packed public RFC 0023 inputs in the alternate buffer.
    /// The driver checks every region before starting the fold.
    pub fn cc_quad_indexed(
        &self,
        dims: u32,
        words: &[u32],
    ) -> Result<ResidentQuad<'_>, DeviceError> {
        self.cc_quad_indexed_slices(dims, words, &[])
    }

    /// With a nonempty slice list, the directory still addresses the full
    /// device image. Only the product words are absent from `words`. All
    /// host slices are consumed synchronously by the initial upload.
    pub fn cc_quad_indexed_slices(
        &self,
        dims: u32,
        words: &[u32],
        products: &[&[i32]],
    ) -> Result<ResidentQuad<'_>, DeviceError> {
        if !(12..=26).contains(&dims)
            || words.len() < 4
            || words[2] > 8192
            || (!products.is_empty() && products.len() != words[2] as usize)
        {
            return Err(DeviceError::Shape);
        }
        let total = products
            .iter()
            .try_fold(words.len(), |n, p| n.checked_add(p.len()))
            .filter(|&n| n <= 16usize << dims)
            .ok_or(DeviceError::Shape)?;
        let prefix = indexed_prefix(dims, words[0], words[2], total)?;
        self.begin_quad(
            [dims, 1, 0, prefix],
            &[],
            &[],
            QuadInput::Indexed(words, products),
        )
    }

    fn begin_quad(
        &self,
        shape: [u32; 4],
        layout: &[[u32; 2]],
        columns: &[&[M31]],
        controls: QuadInput<'_>,
    ) -> Result<ResidentQuad<'_>, DeviceError> {
        let op = match controls {
            QuadInput::Fields(fields) if !fields.is_empty() => QuadOp::Build,
            QuadInput::Indexed(words, products)
                if !words.is_empty() && products.iter().all(|p| !p.is_empty()) =>
            {
                QuadOp::Expand
            }
            _ => return Err(DeviceError::Shape),
        };
        let mut s = ResidentQuad {
            device: self,
            slot: None,
            shape,
            round: 0,
            next: Some(op),
        };
        s.step(op, layout, columns, controls, &mut [])?;
        s.next = Some(QuadOp::Round);
        Ok(s)
    }
}

impl ResidentQuad<'_> {
    fn close(&mut self) -> Result<(), DeviceError> {
        if let Some(slot) = self.slot.take() {
            #[cfg(oboro_hopper_image)]
            self.device.driver.release_resident(slot)?;
            #[cfg(not(oboro_hopper_image))]
            let _ = slot;
        }
        Ok(())
    }

    fn step(
        &mut self,
        op: QuadOp,
        layout: &[[u32; 2]],
        columns: &[&[M31]],
        input: QuadInput<'_>,
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        if self.next != Some(op) {
            return Err(DeviceError::Shape);
        }
        #[cfg(oboro_hopper_image)]
        {
            if let Err(e) = self.device.driver.quad_step(
                &mut self.slot,
                &self.shape,
                self.round,
                op,
                layout,
                columns,
                input,
                out,
            ) {
                self.next = None;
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
            let _ = (self.device, layout, columns, input, out);
            Err(DeviceError::Unavailable)
        }
    }

    /// Bind the previous coordinate (absent on round zero), then download
    /// just the two free evaluations of each window's polynomial.
    pub fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, DeviceError> {
        if previous.is_some() != (self.round != 0) {
            return Err(DeviceError::Shape);
        }
        let mut words = Redacted::new([[0u32; 16]; 40]);
        let raw = &mut words.expose_secret_mut()[..2 * self.shape[1] as usize];
        self.step(
            QuadOp::Round,
            &[],
            &[],
            QuadInput::Fields(previous.as_slice()),
            raw,
        )?;
        self.round += 1;
        if self.round == self.shape[0] {
            self.next = Some(QuadOp::Terminals);
        }
        Ok(raw
            .chunks_exact(2)
            .map(|p| [field(p[0]), field(p[1])])
            .collect())
    }

    /// Bind the final coordinate and download each terminal witness.
    pub fn terminals(&mut self, last: F) -> Result<Vec<F>, DeviceError> {
        let mut words = Redacted::new([[0u32; 16]; 20]);
        let raw = &mut words.expose_secret_mut()[..self.shape[1] as usize];
        self.step(QuadOp::Terminals, &[], &[], QuadInput::Fields(&[last]), raw)?;
        if self.shape[2] == 0 {
            self.next = None;
            self.close()?;
        } else {
            self.next = Some(QuadOp::Combine);
        }
        Ok(raw.iter().copied().map(field).collect())
    }

    /// Combine the original batched vectors after gamma, releasing and
    /// confirming erasure of the slab before returning the low coefficients.
    pub fn combine(&mut self, weights: &[F]) -> Result<Vec<F>, DeviceError> {
        let n = 1usize << self.shape[0];
        let count = self.shape[1] as usize;
        let strips = weights.len() / count;
        if self.next != Some(QuadOp::Combine)
            || !strips.is_power_of_two()
            || strips > n
            || strips * count != weights.len()
        {
            return Err(DeviceError::Shape);
        }
        let width = n / strips;
        let mut out = Vec::new();
        out.try_reserve_exact(width)
            .map_err(|_| DeviceError::Allocation)?;
        let mut raw = Redacted::new(Vec::new());
        raw.expose_secret_mut()
            .try_reserve_exact(width)
            .map_err(|_| DeviceError::Allocation)?;
        raw.expose_secret_mut().resize(width, [0; 16]);
        self.step(
            QuadOp::Combine,
            &[],
            &[],
            QuadInput::Fields(weights),
            raw.expose_secret_mut(),
        )?;
        self.next = None;
        self.close()?;
        out.extend(raw.expose_secret().iter().copied().map(field));
        Ok(out)
    }
}

impl Drop for ResidentQuad<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
