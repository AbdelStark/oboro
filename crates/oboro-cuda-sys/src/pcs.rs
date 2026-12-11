//! Checked slice geometry for batched Circle transforms and SHA-512 Merkle layers.
use super::{canonical, check_bytes, CudaDevice, DeviceError};
#[cfg(oboro_hopper_image)]
use oboro_core::ZeroizeOnDrop;

impl CudaDevice {
    /// Check the full batched device data and twiddle allocation before staging
    /// host buffers. Both transform directions use the same in-place geometry.
    pub fn check_circle_len(&self, words: usize, row_len: usize) -> Result<(), DeviceError> {
        circle_shape(words, row_len, self.arena.cap_bytes()).map(|_| ())
    }

    /// Transform complete contiguous rows. The caller supplies the chosen
    /// directional twiddles from its trusted Circle plan, with each stage of
    /// half-width h at indices h−1..2h−1. The checked high-level backend binds
    /// this table to the standard coset. An error preserves the input rows.
    pub fn circle_fft(
        &self,
        words: &mut [u32],
        row_len: usize,
        inverse: bool,
        twiddles: &[u32],
    ) -> Result<(), DeviceError> {
        let rows = circle_shape(words.len(), row_len, self.arena.cap_bytes())?;
        if rows == 0 && twiddles.is_empty() {
            return Ok(());
        }
        if twiddles.len() != row_len - 1 || twiddles.contains(&0) {
            return Err(DeviceError::Shape);
        }
        canonical(twiddles)?;
        canonical(words)?;
        if rows == 0 {
            return Ok(());
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut output = initialized(words.len(), 0)?;
            self.driver
                .fft(words, twiddles, &mut output, row_len.ilog2(), rows, inverse)?;
            words.copy_from_slice(&output);
            output.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = inverse;
            Err(DeviceError::Unavailable)
        }
    }

    /// Salted leaf hashes of the Circle codeword of signed digit rows. Each row
    /// of `width` coefficients is zero-extended to `salts.len()`, a power of two,
    /// and transformed with the caller's forward twiddles. Leaf `j` hashes
    /// evaluation `j` of every row. The codeword stays on the device.
    pub fn source_leaves(
        &self,
        source_id: u32,
        packed: &[i8],
        width: usize,
        twiddles: &[u32],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        if salts.len() != out.len() {
            return Err(DeviceError::Shape);
        }
        let n = salts.len();
        let (shape, work_bytes) = source_shape(
            packed.len(),
            1,
            width,
            twiddles,
            n,
            128 * n,
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut staged = initialized(n, [0; 64])?;
            self.driver.source(
                packed,
                twiddles,
                salts,
                &mut staged,
                (true, shape, u64::from(source_id)),
                work_bytes,
            )?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (source_id, shape, work_bytes);
            Err(DeviceError::Unavailable)
        }
    }

    /// The requested evaluation columns of the same codeword, each over every
    /// row, flattened in request order. Indices lie below `twiddles.len() + 1`.
    pub fn source_columns(
        &self,
        packed: &[i8],
        width: usize,
        twiddles: &[u32],
        indices: &[u32],
    ) -> Result<Vec<u32>, DeviceError> {
        let n = twiddles.len() + 1;
        let rows = packed.len().checked_div(width).unwrap_or(0);
        let out_len = indices
            .len()
            .checked_mul(rows)
            .filter(|_| u32::try_from(indices.len()).is_ok())
            .ok_or(DeviceError::Shape)?;
        if indices.is_empty() || indices.iter().any(|&i| i as usize >= n) {
            return Err(DeviceError::Shape);
        }
        let aux_bytes = out_len
            .checked_add(indices.len())
            .and_then(|v| v.checked_mul(4))
            .ok_or(DeviceError::Shape)?;
        let (shape, work_bytes) = source_shape(
            packed.len(),
            1,
            width,
            twiddles,
            n,
            aux_bytes,
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut out = initialized(out_len, 0u32)?;
            self.driver.source(
                packed,
                twiddles,
                indices,
                &mut out,
                (false, shape, indices.len() as u64),
                work_bytes,
            )?;
            if out.iter().any(|&x| x >= super::PRIME) {
                out.zeroize_in_place();
                return Err(DeviceError::Launch);
            }
            Ok(out)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (shape, work_bytes);
            Err(DeviceError::Unavailable)
        }
    }

    /// Salted leaf hashes of the Circle codeword of canonical `M31` witness rows
    /// (`u32`). Each row of `width` coefficients is zero-extended to `salts.len()`
    /// in HBM and evaluated with fused bit-reversal and zero-tail skip.
    pub fn witness_source_leaves(
        &self,
        source_id: u32,
        words: &[u32],
        width: usize,
        twiddles: &[u32],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        if salts.len() != out.len() {
            return Err(DeviceError::Shape);
        }
        canonical(words)?;
        let n = salts.len();
        let (shape, work_bytes) = source_shape(
            words.len(),
            4,
            width,
            twiddles,
            n,
            128 * n,
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut staged = initialized(n, [0; 64])?;
            self.driver.witness_source(
                words,
                twiddles,
                salts,
                &mut staged,
                (true, shape, u64::from(source_id)),
                work_bytes,
            )?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (source_id, shape, work_bytes);
            Err(DeviceError::Unavailable)
        }
    }

    /// Requested evaluation columns of the Circle codeword of canonical `M31`
    /// witness rows (`u32`), flattened in request order.
    pub fn witness_source_columns(
        &self,
        words: &[u32],
        width: usize,
        twiddles: &[u32],
        indices: &[u32],
    ) -> Result<Vec<u32>, DeviceError> {
        canonical(words)?;
        let n = twiddles.len() + 1;
        let rows = words.len().checked_div(width).unwrap_or(0);
        let out_len = indices
            .len()
            .checked_mul(rows)
            .filter(|_| u32::try_from(indices.len()).is_ok())
            .ok_or(DeviceError::Shape)?;
        if indices.is_empty() || indices.iter().any(|&i| i as usize >= n) {
            return Err(DeviceError::Shape);
        }
        let aux_bytes = out_len
            .checked_add(indices.len())
            .and_then(|v| v.checked_mul(4))
            .ok_or(DeviceError::Shape)?;
        let (shape, work_bytes) = source_shape(
            words.len(),
            4,
            width,
            twiddles,
            n,
            aux_bytes,
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut out = initialized(out_len, 0u32)?;
            self.driver.witness_source(
                words,
                twiddles,
                indices,
                &mut out,
                (false, shape, indices.len() as u64),
                work_bytes,
            )?;
            if out.iter().any(|&x| x >= super::PRIME) {
                out.zeroize_in_place();
                return Err(DeviceError::Launch);
            }
            Ok(out)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (shape, work_bytes);
            Err(DeviceError::Unavailable)
        }
    }
}

/// Kernel scalars and scratch bytes of a source encoding, after charging the
/// source rows (`cell_bytes` per cell), twiddles, codeword and `aux_bytes`.
fn source_shape(
    cells: usize,
    cell_bytes: usize,
    width: usize,
    twiddles: &[u32],
    n: usize,
    aux_bytes: usize,
    limit: u64,
) -> Result<([u32; 3], usize), DeviceError> {
    if !n.is_power_of_two()
        || !(2..=1 << 23).contains(&n)
        || twiddles.len() != n - 1
        || twiddles.contains(&0)
        || !(1..=n).contains(&width)
        || cells == 0
        || cells % width != 0
    {
        return Err(DeviceError::Shape);
    }
    canonical(twiddles)?;
    let rows = u32::try_from(cells / width).map_err(|_| DeviceError::Shape)?;
    let words = (rows as usize).checked_mul(n).ok_or(DeviceError::Shape)?;
    let input_bytes = cells.checked_mul(cell_bytes).ok_or(DeviceError::Shape)?;
    let host_aux = input_bytes
        .checked_add(aux_bytes)
        .ok_or(DeviceError::Shape)?;
    check_bytes([words, host_aux, n - 1], [4, 1, 4], limit)?;
    Ok(([n.ilog2(), rows, width as u32], 4 * words))
}

impl CudaDevice {
    /// Check leaf metadata and device memory before converting host columns.
    pub fn check_leaf_shape(
        &self,
        active_rows: u32,
        first_index: u64,
        words: usize,
        leaves: usize,
    ) -> Result<(), DeviceError> {
        leaf_shape(
            active_rows,
            first_index,
            words,
            leaves,
            self.arena.cap_bytes(),
        )
    }

    /// Hash contiguous columns with the RFC-0003 VZP prefix and a separate
    /// caller-supplied 64-byte salt for every leaf. A zero-row leaf still hashes
    /// its prefix. Outputs are updated together after a successful operation.
    pub fn sha512_leaves(
        &self,
        source_id: u32,
        active_rows: u32,
        first_index: u64,
        columns: &[u32],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        if salts.len() != out.len() {
            return Err(DeviceError::Shape);
        }
        self.check_leaf_shape(active_rows, first_index, columns.len(), salts.len())?;
        canonical(columns)?;
        if out.is_empty() {
            return Ok(());
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut staged = initialized(out.len(), [0; 64])?;
            self.driver.leaves(
                columns,
                salts,
                &mut staged,
                source_id,
                active_rows,
                first_index,
            )?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = source_id;
            Err(DeviceError::Unavailable)
        }
    }

    /// Hash each ordered pair of child digests with the same domain as the
    /// reference Merkle tree. An even number of children is required.
    pub fn sha512_parents(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        if out.len().checked_mul(2) != Some(children.len()) || u32::try_from(out.len()).is_err() {
            return Err(DeviceError::Shape);
        }
        check_bytes(
            [children.len(), 0, out.len()],
            [64, 0, 64],
            self.arena.cap_bytes(),
        )?;
        if out.is_empty() {
            return Ok(());
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut staged = initialized(out.len(), [0; 64])?;
            self.driver.parents(children, &mut staged)?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            Err(DeviceError::Unavailable)
        }
    }
}

fn circle_shape(words: usize, width: usize, limit: u64) -> Result<u32, DeviceError> {
    if !width.is_power_of_two() || !(2..=1 << 23).contains(&width) || words % width != 0 {
        return Err(DeviceError::Shape);
    }
    let rows = u32::try_from(words / width).map_err(|_| DeviceError::Shape)?;
    if rows != 0 {
        check_bytes([words, width - 1, 0], [4, 4, 0], limit)?;
    }
    Ok(rows)
}

fn leaf_shape(
    rows: u32,
    first: u64,
    words: usize,
    count: usize,
    limit: u64,
) -> Result<(), DeviceError> {
    let n = u32::try_from(count).map_err(|_| DeviceError::Shape)?;
    if count.checked_mul(rows as usize) != Some(words)
        || (n > 0 && first.checked_add(u64::from(n - 1)).is_none())
    {
        return Err(DeviceError::Shape);
    }
    check_bytes([words, count, count], [4, 64, 64], limit)
}

#[cfg(oboro_hopper_image)]
fn initialized<T: Clone>(len: usize, zero: T) -> Result<Vec<T>, DeviceError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| DeviceError::Allocation)?;
    out.resize(len, zero);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizing_admits_last_indices_and_charges_all_live_buffers() {
        assert_eq!(
            circle_shape(1 << 23, 1 << 23, (2 * (1 << 23) - 1) * 4),
            Ok(1)
        );
        assert_eq!(
            circle_shape(12, 4, 59),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: 60,
                limit_bytes: 59
            })
        );
        for (n, w) in [(0, 0), (0, 1), (3, 2), (4, 3), (0, 1 << 24)] {
            assert_eq!(circle_shape(n, w, u64::MAX), Err(DeviceError::Shape));
        }
        assert_eq!(circle_shape(0, 8, 0), Ok(0));
        assert_eq!(leaf_shape(4, u64::MAX, 0, 0, 0), Ok(()));
        assert_eq!(leaf_shape(0, u64::MAX, 0, 1, 128), Ok(()));
        assert_eq!(
            leaf_shape(1, u64::MAX, 1, 1, 131),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: 132,
                limit_bytes: 131
            })
        );
        assert_eq!(leaf_shape(0, u64::MAX, 0, 2, 256), Err(DeviceError::Shape));
        assert_eq!(leaf_shape(2, 0, 2, 2, u64::MAX), Err(DeviceError::Shape));

        // Witness u32 M31 source charges 4 bytes/cell + codeword + twiddles + aux.
        let tw = [1u32; 7]; // n = 8
        let expected_bytes = 2 * 8 * 4 + 2 * 4 * 4 + 128 * 8 + 7 * 4;
        assert_eq!(
            source_shape(8, 4, 4, &tw, 8, 128 * 8, expected_bytes as u64),
            Ok(([3, 2, 4], 64))
        );
        assert_eq!(
            source_shape(8, 4, 4, &tw, 8, 128 * 8, (expected_bytes - 1) as u64),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: expected_bytes as u64,
                limit_bytes: (expected_bytes - 1) as u64,
            })
        );
        assert_eq!(canonical(&[0, super::super::PRIME - 1]), Ok(()));
        assert_eq!(canonical(&[super::super::PRIME]), Err(DeviceError::Shape));
    }
}
