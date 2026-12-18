//! RFC 0023 public inputs for one indexed quadratic fold.
use crate::{CudaError, QuadSession};
use oboro_core::Ext16M31 as F;

/// Maximum local mask count in a resident OBIC position.
pub const INDEXED_RANKS: usize = 9;

/// A device-owned set of signed public products for one indexed tile.
/// Frames are packed in position order before the first row challenge.
pub type IndexedSession<'a> = Box<dyn IndexedProducts<'a> + 'a>;

type Transfer<'s> = dyn FnMut(&mut [u8]) -> Result<(), CudaError> + 's;

/// A single compact panel. The producer stays borrowed until its last read.
pub struct IndexedPanel<'s> {
    remaining: usize,
    transfer: Box<Transfer<'s>>,
}

impl<'s> IndexedPanel<'s> {
    /// Use a contiguous host panel with the same bounded reads as a device panel.
    pub fn from_bytes(mut bytes: &'s [u8]) -> Self {
        Self::new(bytes.len(), move |dst| {
            let (src, rest) = bytes.split_at(dst.len());
            dst.copy_from_slice(src);
            bytes = rest;
            Ok(())
        })
    }

    pub(crate) fn new(
        remaining: usize,
        transfer: impl FnMut(&mut [u8]) -> Result<(), CudaError> + 's,
    ) -> Self {
        Self {
            remaining,
            transfer: Box::new(transfer),
        }
    }

    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Reject an overrun before transferring any part of the destination.
    pub fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), CudaError> {
        let left = self
            .remaining
            .checked_sub(dst.len())
            .ok_or(CudaError::InvalidKernelShape {
                reason: "indexed read exceeds the compact panel",
            })?;
        if !dst.is_empty() {
            (self.transfer)(dst)?;
            self.remaining = left;
        }
        Ok(())
    }
}

pub trait IndexedProducts<'a> {
    /// Number of contiguous positions that fit the current pack buffer.
    fn pack_limit(&self) -> usize {
        32
    }

    /// Set each position's byte length and nine relative mask offsets (zero
    /// when absent). Return None only when the caller must retry the tile.
    fn pack(
        &mut self,
        rows: usize,
        positions: &[(&[i32], i32)],
        layout: &mut [[u32; INDEXED_RANKS + 1]],
    ) -> Result<Option<&[u8]>, CudaError>;
    /// Stage one contiguous panel for direct reads into the final frames.
    fn pack_panel(
        &mut self,
        rows: usize,
        positions: &[(&[i32], i32)],
        layout: &mut [[u32; INDEXED_RANKS + 1]],
    ) -> Result<Option<IndexedPanel<'_>>, CudaError> {
        Ok(self
            .pack(rows, positions, layout)?
            .map(IndexedPanel::from_bytes))
    }
    /// Per position, nine raw rank folds followed by the grouped claims
    /// fold by start column. Each vector is padded to the largest width.
    fn fold(&mut self, alpha: &[F], k: usize) -> Result<Vec<F>, CudaError>;
    /// Consume the products after the middle coefficient has been checked.
    fn expand(
        self: Box<Self>,
        powers: &[F],
        scales: &[[F; INDEXED_RANKS]],
    ) -> Result<Box<dyn QuadSession + 'a>, CudaError>;
    /// Confirm cleanup before a retry.
    fn close(self: Box<Self>) -> Result<(), CudaError>;
}

/// For each row, ranks select local entries and ids select shared multipliers.
/// The signed products are row-major with a common width within the position.
pub struct IndexedQuadPosition<'a> {
    pub ranks: &'a [u16],
    pub ids: &'a [u16],
    pub lambda: F,
    pub products: &'a [i32],
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn pack(
    alpha: &[F],
    powers: &[F],
    multipliers: &[F],
    positions: &[IndexedQuadPosition<'_>],
) -> Result<Option<Vec<u32>>, crate::CudaError> {
    const BAD: crate::CudaError = crate::CudaError::InvalidKernelShape {
        reason: "invalid indexed quadratic tables",
    };
    let stride = alpha.len();
    let rows = positions.first().ok_or(BAD)?.ranks.len();
    if !(1..=8192).contains(&rows)
        || rows.next_power_of_two() != stride
        || positions.len() > 8192
        || !(1..=15).contains(&powers.len())
    {
        return Err(BAD);
    }
    let n = stride * positions.len().next_power_of_two();
    // After the header, row weights and powers, each position records
    // [word offset, diagonal width, number of local ranks].
    let directory = 4 + 16 * (stride + powers.len());
    let start = directory + 3 * positions.len();
    let mut metadata = start;
    let mut products = 0;
    for p in positions {
        if p.ranks.len() != rows
            || !(1..=rows).contains(&p.ids.len())
            || p.products.is_empty()
            || p.products.len() > rows * powers.len()
            || p.products.len() % rows != 0
            || p.ranks.iter().any(|&rank| usize::from(rank) >= p.ids.len())
            || p.ids.iter().any(|&id| usize::from(id) >= multipliers.len())
        {
            return Err(BAD);
        }
        // At most 8192 positions of 8192 rows with 16+1+15 words per row.
        metadata += 16 * p.ids.len() + rows;
        products += p.products.len();
    }
    // The device still needs room for all products in the interleaved layout.
    let words = metadata + products;
    if stride < 8 || n < 4096 || words > 16 * n {
        return Ok(None);
    }
    let mut data = crate::gemv_tc::reserved_vec(metadata)?;
    data.extend([
        stride as u32,
        rows as u32,
        positions.len() as u32,
        powers.len() as u32,
    ]);
    let limbs = |x: F| x.to_m31_limbs().map(|m| m.value());
    for &v in alpha.iter().chain(powers) {
        data.extend(limbs(v));
    }
    data.resize(start, 0);
    // Directory offsets address the device image. Each signed row block
    // follows its ranks there, but stays in the caller's buffer on the host.
    let mut offset = 0;
    for (p, entry) in positions.iter().zip((directory..start).step_by(3)) {
        data[entry] = (data.len() + offset) as u32;
        data[entry + 1] = (p.products.len() / rows) as u32;
        data[entry + 2] = p.ids.len() as u32;
        for &id in p.ids {
            data.extend(limbs(p.lambda * multipliers[usize::from(id)]));
        }
        data.extend(p.ranks.iter().copied().map(u32::from));
        offset += p.products.len();
    }
    debug_assert_eq!(data.len(), metadata);
    debug_assert_eq!(offset, products);
    Ok(Some(data))
}

#[test]
fn check_local_ranks_before_declining_large_or_tiny_layouts() {
    let a = [F::ONE; 64];
    let ids = [1, 0];
    let make = |n: usize| {
        (0..n)
            .map(|p| IndexedQuadPosition {
                ranks: &[0; 64],
                ids: &ids,
                lambda: F::from_i64(2 + p as i64),
                products: &[-1; 64],
            })
            .collect::<Vec<_>>()
    };
    let scales = [F::ONE, -F::ONE];
    let encode = |v: &[IndexedQuadPosition<'_>]| pack(&a, &a[..15], &scales, v);
    let mut pos = make(64);
    assert!(encode(&pos[..1]).unwrap().is_none());
    let data = encode(&pos).unwrap().unwrap();
    let dir = 4 + 16 * (64 + 15);
    let start = dir + 3 * pos.len();
    assert_eq!(&data[dir..dir + 3], &[start as u32, 1, 2]);
    assert_eq!(data[start], oboro_core::M31_PRIME - 2);
    assert_eq!(data[start + 16], 2);
    assert_eq!(data.len(), start + pos.len() * (2 * 16 + 64));
    assert_eq!(data.last(), Some(&0));
    // Width changes affect the device offsets, never the metadata stride.
    pos[0].products = &[i32::MIN; 64 * 3];
    let varied = encode(&pos).unwrap().unwrap();
    assert_eq!(data.len(), varied.len());
    for i in 1..pos.len() {
        let base = dir + 3 * i;
        assert_eq!(varied[base], data[base] + 128);
        assert_eq!(data[base] as usize, start + i * (32 + 64 + 64));
    }
    // With no row or position padding all fifteen diagonals and ranks
    // fill the entire scratch table before any multipliers fit.
    for p in &mut pos {
        p.products = &[1; 64 * 15];
    }
    assert!(encode(&pos).unwrap().is_none());
    pos[63].ranks = &[2; 64];
    assert!(encode(&pos).is_err());
    pos[0].ids = &[2];
    assert!(encode(&pos[..1]).is_err());
    pos[0].ids = &ids;
    pos[0].products = &[1; 63];
    assert!(encode(&pos[..1]).is_err());
}
