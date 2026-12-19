//! Checked slice geometry for batched Circle transforms and SHA-512 Merkle layers.
use super::{canonical, check_bytes, CudaDevice, DeviceError};
#[cfg(oboro_hopper_image)]
use oboro_core::ZeroizeOnDrop;
use oboro_core::M31;

#[cfg(any(oboro_hopper_image, test))]
const STRIP: usize = 128;

// The caller validates the whole source before splitting it. Each launch
// returns query-major columns, including repeated indices in request order.
#[cfg(any(oboro_hopper_image, test))]
fn source_strips(
    packed: &[i8],
    out: &mut [u32],
    block: &mut [u32],
    rows: usize,
    mut fetch: impl FnMut(&[i8], &mut [u32]) -> Result<(), DeviceError>,
) -> Result<(), DeviceError> {
    let width = packed.len() / rows;
    for (i, part) in packed.chunks_exact(STRIP * width).enumerate() {
        fetch(part, block)?;
        for (col, piece) in out.chunks_exact_mut(rows).zip(block.chunks_exact(STRIP)) {
            col[i * STRIP..(i + 1) * STRIP].copy_from_slice(piece);
        }
    }
    Ok(())
}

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
    /// evaluation `j` of every row. The driver wipes the codeword before
    /// returning. A later column query re-encodes the packed rows.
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
                (shape, u64::from(source_id)),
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
            // One 128-row FFT uses 256 MiB before input, twiddles and output.
            // Keep the full shape and budget checks above for either dispatch.
            if matches!(shape, [19, 256 | 512 | 1024, 262144])
                && indices.len() <= 1500
                && self.sm() == 90
                && (256 << 20..=292 << 20).contains(&self.scratch_arena_bytes())
            {
                let rows = shape[1] as usize;
                let mut block = initialized(STRIP * indices.len(), 0u32)?;
                let result = source_strips(packed, &mut out, &mut block, rows, |part, values| {
                    self.driver.source(
                        part,
                        twiddles,
                        indices,
                        values,
                        ([shape[0], STRIP as u32, shape[2]], indices.len() as u64),
                        work_bytes / rows * STRIP,
                    )
                });
                block.zeroize_in_place();
                if let Err(e) = result {
                    out.zeroize_in_place();
                    return Err(e);
                }
                return Ok(out);
            }
            self.driver.source(
                packed,
                twiddles,
                indices,
                &mut out,
                (shape, indices.len() as u64),
                work_bytes,
            )?;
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
                (shape, u64::from(source_id)),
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
                (shape, indices.len() as u64),
                work_bytes,
            )?;
            Ok(out)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (shape, work_bytes);
            Err(DeviceError::Unavailable)
        }
    }
}

impl CudaDevice {
    /// Hash the padded witness codeword from borrowed live M31 rows. Each
    /// complete leaf uses one logical VZP header, irrespective of tile count.
    pub fn witness_strips_leaves(
        &self,
        source_id: u32,
        strips: &[&[M31]],
        twiddles: &[u32],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        if salts.len() != out.len() || salts.len() != twiddles.len() + 1 {
            return Err(DeviceError::Shape);
        }
        let aux = salts.len().checked_mul(128).ok_or(DeviceError::Shape)?;
        let (shape, work) = witness_tiles(strips, twiddles, aux, self.arena.cap_bytes())?;
        #[cfg(oboro_hopper_image)]
        {
            self.driver
                .witness_strips(strips, twiddles, salts, out, (shape, source_id), work)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (source_id, shape, work);
            Err(DeviceError::Unavailable)
        }
    }

    /// Gather live cells in requested column order. Implicit zero rows
    /// require neither FFT work nor device transfer.
    pub fn witness_strips_columns(
        &self,
        strips: &[&[M31]],
        twiddles: &[u32],
        indices: &[u32],
    ) -> Result<Vec<u32>, DeviceError> {
        let count = u32::try_from(indices.len()).map_err(|_| DeviceError::Shape)?;
        if count == 0 || indices.iter().any(|&i| i as usize > twiddles.len()) {
            return Err(DeviceError::Shape);
        }
        let len = indices
            .len()
            .checked_mul(strips.len())
            .ok_or(DeviceError::Shape)?;
        let aux = len
            .checked_add(indices.len())
            .and_then(|v| v.checked_mul(4))
            .ok_or(DeviceError::Shape)?;
        let (shape, work) = witness_tiles(strips, twiddles, aux, self.arena.cap_bytes())?;
        #[cfg(oboro_hopper_image)]
        {
            let mut out = initialized(len, 0u32)?;
            self.driver.witness_strips(
                strips,
                twiddles,
                indices,
                &mut out,
                (shape, count),
                work,
            )?;
            Ok(out)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (shape, work);
            Err(DeviceError::Unavailable)
        }
    }
}

fn witness_tiles(
    strips: &[&[M31]],
    twiddles: &[u32],
    aux: usize,
    limit: u64,
) -> Result<([u32; 3], usize), DeviceError> {
    let width = strips.first().ok_or(DeviceError::Shape)?.len();
    if strips.len() > oboro_core::WireLimits::default().max_active_rows as usize
        || strips.iter().any(|row| row.len() != width)
    {
        return Err(DeviceError::Shape);
    }
    let n = twiddles.len() + 1;
    // At most 2 GiB of FFT data. Every non-final tile has a whole
    // number of 32-cell SHA-512 message blocks, including at n = 2^23.
    let tile = strips.len().min(128).min((1 << 29) / n);
    let cells = width.checked_mul(tile).ok_or(DeviceError::Shape)?;
    let (mut shape, fft_bytes) = source_shape(cells, 4, width, twiddles, n, aux, limit)?;
    shape[1] = strips.len() as u32;
    let work = fft_bytes.checked_add(cells * 4).ok_or(DeviceError::Shape)?;
    Ok((shape, work))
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

    /// Collapse `levels` (`1..=6`) Merkle tree levels in a single SMEM subtree
    /// kernel launch (`2..=64` children -> `1` parent per subtree).
    /// When `emit_all_levels` is `false`, `out` receives `children.len() >> levels`
    /// subtree roots; when `true`, `out` receives every intermediate layer
    /// contiguously (`children.len() - (children.len() >> levels)` digests).
    pub fn sha512_merkle_subtree(
        &self,
        children: &[[u8; 64]],
        levels: u32,
        emit_all_levels: bool,
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        let num_subtrees = subtree_shape(
            children.len(),
            levels,
            emit_all_levels,
            out.len(),
            self.arena.cap_bytes(),
        )?;
        if num_subtrees == 0 {
            return Ok(());
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut staged = initialized(out.len(), [0; 64])?;
            self.driver.sha512_subtree(
                children,
                &mut staged,
                num_subtrees,
                levels,
                emit_all_levels,
            )?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (levels, emit_all_levels);
            Err(DeviceError::Unavailable)
        }
    }

    /// Transform complete contiguous `Ext16M31` rows (16 canonical `M31` words
    /// per element) on the standard odd Circle coset.
    /// `mode`: `0` = Forward, `1` = Inverse, `2` = Transpose (`G^T`).
    pub fn circle_fft_ext16(
        &self,
        words: &mut [u32],
        row_len: usize,
        mode: u32,
        twiddles: &[u32],
    ) -> Result<(), DeviceError> {
        if mode > 2 {
            return Err(DeviceError::Shape);
        }
        let rows = circle_ext16_shape(words.len(), row_len, self.arena.cap_bytes())?;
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
                .fft_ext16(words, twiddles, &mut output, row_len.ilog2(), rows, mode)?;
            words.copy_from_slice(&output);
            output.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = mode;
            Err(DeviceError::Unavailable)
        }
    }

    /// Fold pairs of `Ext16M31` rows: `out[p * width + b] = a + challenge * (b - a)`.
    pub fn ext16_fold_rows(
        &self,
        src: &[u32],
        challenge: &[u32; 16],
        width: usize,
        out: &mut [u32],
    ) -> Result<(), DeviceError> {
        let (pairs, width_u32) =
            ext16_fold_shape(src.len(), out.len(), width, self.arena.cap_bytes())?;
        canonical(src)?;
        canonical(challenge)?;
        if pairs == 0 {
            return Ok(());
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut staged = initialized(out.len(), 0)?;
            self.driver
                .ext16_fold_rows(src, challenge, &mut staged, pairs, width_u32)?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = width_u32;
            Err(DeviceError::Unavailable)
        }
    }

    /// Evaluate `[dot(a, u), dot(b, v), dot(2b - a, 2v - u)]` over `Ext16M31`
    /// row pairs in a single fused GPU pass using 4-product `u64` + `Acc96`.
    pub fn ext16_row_round(
        &self,
        data: &[u32],
        weights: &[u32],
        width: usize,
    ) -> Result<[u32; 48], DeviceError> {
        let (pairs, width_u32) =
            ext16_row_round_shape(data.len(), weights.len(), width, self.arena.cap_bytes())?;
        canonical(data)?;
        canonical(weights)?;
        if pairs == 0 {
            return Ok([0u32; 48]);
        }
        #[cfg(oboro_hopper_image)]
        {
            let mut out = [0u32; 48];
            self.driver
                .ext16_row_round(data, weights, &mut out, pairs, width_u32)?;
            Ok(out)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = width_u32;
            Err(DeviceError::Unavailable)
        }
    }

    /// Compute `out = running + (G^T * sparse(indices, betas))[..running.len()]`
    /// entirely inside device HBM.
    pub fn ext16_batched_weights(
        &self,
        log_domain: u32,
        running: &[u32],
        indices: &[u32],
        betas: &[u32],
        twiddles: &[u32],
        out: &mut [u32],
    ) -> Result<(), DeviceError> {
        let (prefix_len, betas_offset, aux_bytes, work_bytes) = ext16_batched_weights_shape(
            log_domain,
            running.len(),
            indices,
            betas.len(),
            twiddles,
            out.len(),
            self.arena.cap_bytes(),
        )?;
        canonical(running)?;
        canonical(betas)?;
        canonical(twiddles)?;
        #[cfg(oboro_hopper_image)]
        {
            let mut aux = initialized(aux_bytes, 0u8)?;
            for (i, &idx) in indices.iter().enumerate() {
                aux[4 * i..4 * i + 4].copy_from_slice(&idx.to_le_bytes());
            }
            for (i, &w) in betas.iter().enumerate() {
                let off = betas_offset + 4 * i;
                aux[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
            let mut staged = initialized(out.len(), 0u32)?;
            let res = self.driver.ext16_batched_weights(
                running,
                twiddles,
                &aux,
                &mut staged,
                log_domain,
                prefix_len,
                indices.len() as u32,
                betas_offset as u64,
                work_bytes,
            );
            aux.zeroize_in_place();
            res?;
            out.copy_from_slice(&staged);
            staged.zeroize_in_place();
            Ok(())
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (prefix_len, betas_offset, aux_bytes, work_bytes);
            Err(DeviceError::Unavailable)
        }
    }
}

fn subtree_shape(
    children: usize,
    levels: u32,
    emit_all_levels: bool,
    out_len: usize,
    limit: u64,
) -> Result<u32, DeviceError> {
    if !(1..=6).contains(&levels) {
        return Err(DeviceError::Shape);
    }
    let factor = 1usize << levels;
    if children % factor != 0 {
        return Err(DeviceError::Shape);
    }
    let num_subtrees = children >> levels;
    let num_u32 = u32::try_from(num_subtrees).map_err(|_| DeviceError::Shape)?;
    let expected_out = if emit_all_levels {
        children - num_subtrees
    } else {
        num_subtrees
    };
    if out_len != expected_out {
        return Err(DeviceError::Shape);
    }
    if num_subtrees != 0 {
        check_bytes([children, out_len], [64, 64], limit)?;
    }
    Ok(num_u32)
}

fn circle_ext16_shape(words: usize, width: usize, limit: u64) -> Result<u32, DeviceError> {
    if !width.is_power_of_two() || !(2..=1 << 20).contains(&width) {
        return Err(DeviceError::Shape);
    }
    let row_words = width.checked_mul(16).ok_or(DeviceError::Shape)?;
    if words % row_words != 0 {
        return Err(DeviceError::Shape);
    }
    let rows = u32::try_from(words / row_words).map_err(|_| DeviceError::Shape)?;
    if rows != 0 {
        check_bytes([words, width - 1, 0], [4, 4, 0], limit)?;
    }
    Ok(rows)
}

fn ext16_fold_shape(
    src_words: usize,
    out_words: usize,
    width: usize,
    limit: u64,
) -> Result<(u32, u32), DeviceError> {
    if width == 0 {
        return Err(DeviceError::Shape);
    }
    let width_u32 = u32::try_from(width).map_err(|_| DeviceError::Shape)?;
    let pair_words = width.checked_mul(32).ok_or(DeviceError::Shape)?;
    if src_words % pair_words != 0 || out_words != src_words / 2 {
        return Err(DeviceError::Shape);
    }
    let pairs = u32::try_from(src_words / pair_words).map_err(|_| DeviceError::Shape)?;
    if pairs != 0 {
        check_bytes([src_words, 16, out_words], [4, 4, 4], limit)?;
    }
    Ok((pairs, width_u32))
}

fn ext16_row_round_shape(
    data_words: usize,
    weight_words: usize,
    width: usize,
    limit: u64,
) -> Result<(u32, u32), DeviceError> {
    if width == 0 || data_words != weight_words {
        return Err(DeviceError::Shape);
    }
    let width_u32 = u32::try_from(width).map_err(|_| DeviceError::Shape)?;
    let pair_words = width.checked_mul(32).ok_or(DeviceError::Shape)?;
    if data_words % pair_words != 0 {
        return Err(DeviceError::Shape);
    }
    let pairs = u32::try_from(data_words / pair_words).map_err(|_| DeviceError::Shape)?;
    if u64::from(pairs).saturating_mul(u64::from(width_u32)) > u64::from(u32::MAX) {
        return Err(DeviceError::Shape);
    }
    if pairs != 0 {
        check_bytes([data_words, weight_words, 48], [4, 4, 4], limit)?;
    }
    Ok((pairs, width_u32))
}

fn ext16_batched_weights_shape(
    log_domain: u32,
    running_words: usize,
    indices: &[u32],
    betas_words: usize,
    twiddles: &[u32],
    out_words: usize,
    limit: u64,
) -> Result<(u32, usize, usize, usize), DeviceError> {
    if !(1..=20).contains(&log_domain) {
        return Err(DeviceError::Shape);
    }
    let n = 1usize << log_domain;
    if twiddles.len() != n - 1 || twiddles.contains(&0) {
        return Err(DeviceError::Shape);
    }
    if running_words == 0 || running_words % 16 != 0 || out_words != running_words {
        return Err(DeviceError::Shape);
    }
    let prefix_len = running_words / 16;
    if !prefix_len.is_power_of_two() || prefix_len > n {
        return Err(DeviceError::Shape);
    }
    let q_count = indices.len();
    if u32::try_from(q_count).is_err()
        || betas_words != q_count.checked_mul(16).ok_or(DeviceError::Shape)?
        || indices.iter().any(|&i| i as usize >= n)
    {
        return Err(DeviceError::Shape);
    }
    let idx_bytes = q_count.checked_mul(4).ok_or(DeviceError::Shape)?;
    let betas_offset = idx_bytes.next_multiple_of(16);
    let betas_bytes = betas_words.checked_mul(4).ok_or(DeviceError::Shape)?;
    let aux_bytes = betas_offset
        .checked_add(betas_bytes)
        .ok_or(DeviceError::Shape)?;
    let work_bytes = n.checked_mul(64).ok_or(DeviceError::Shape)?;
    check_bytes(
        [running_words, n - 1, out_words, aux_bytes, work_bytes],
        [4, 4, 4, 1, 1],
        limit,
    )?;
    Ok((prefix_len as u32, betas_offset, aux_bytes, work_bytes))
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
    fn strip_fetch_preserves_duplicate_query_order_and_propagates_errors() {
        for rows in [256, 512, 1024] {
            let packed: Vec<i8> = (0..rows).map(|i| (i % 127) as i8).collect();
            let requested = [7u32, 0, 7, 4];
            let mut out = vec![0; rows * requested.len()];
            let mut block = vec![0; STRIP * requested.len()];
            let mut calls = 0;
            source_strips(&packed, &mut out, &mut block, rows, |part, values| {
                assert_eq!(part.len(), STRIP);
                for (col, q) in values.chunks_exact_mut(STRIP).zip(requested) {
                    for (dst, x) in col.iter_mut().zip(part) {
                        *dst = 128 * q + *x as u32;
                    }
                }
                calls += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(calls, rows / STRIP);
            for (col, q) in out.chunks_exact(rows).zip(requested) {
                for (v, x) in col.iter().zip(&packed) {
                    assert_eq!(*v, 128 * q + *x as u32);
                }
            }
            calls = 0;
            let bad = source_strips(&packed, &mut out, &mut block, rows, |_, _| {
                calls += 1;
                if calls == 2 {
                    Err(DeviceError::Allocation)
                } else {
                    Ok(())
                }
            });
            assert_eq!(bad, Err(DeviceError::Allocation));
            assert_eq!(calls, 2);
        }
    }

    #[test]
    fn witness_tiles_charge_the_two_live_buffers_once() {
        let row = &[M31::ONE; 8][..];
        let tw = &[1u32; 31];
        let strips = &[row; 257];
        let work = 128 * (32 + 8) * 4;
        let aux = 128 * 32;
        let total = (work + aux + 31 * 4) as u64;
        assert_eq!(
            witness_tiles(strips, tw, aux, total),
            Ok(([5, 257, 8], work))
        );
        assert!(matches!(
            witness_tiles(strips, tw, aux, total - 1),
            Err(DeviceError::HbmBudgetExceeded { .. })
        ));
        assert_eq!(
            witness_tiles(&[row, &row[..7]], tw, aux, total),
            Err(DeviceError::Shape)
        );
        assert_eq!(witness_tiles(&[], tw, aux, total), Err(DeviceError::Shape));
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn tiled_shape_admits_a_stack_larger_than_the_device_budget() {
        // Repeat one row by reference. No dense witness or codeword is allocated.
        let (width, n) = (1 << 20, 1 << 22);
        let row = vec![M31::ONE; width];
        let strips = vec![row.as_slice(); 1_500];
        let tw = vec![1u32; n - 1];
        let aux = 128 * n;
        let limit = crate::MAX_HBM_BYTES;
        let cells = strips.len().next_power_of_two() * width;
        assert_eq!(
            source_shape(cells, 4, width, &tw, n, aux, limit),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: 43_503_321_084,
                limit_bytes: limit,
            })
        );
        let (shape, work) = witness_tiles(&strips, &tw, aux, limit).unwrap();
        assert_eq!(shape, [22, 1_500, 1 << 20]);
        assert_eq!(work + 4 * tw.len() + aux, 3_238_002_684);
    }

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

        // Subtree Merkle shape checks (levels 1..=6, root-only and emit_all_levels).
        assert_eq!(subtree_shape(64, 6, false, 1, 65 * 64), Ok(1));
        assert_eq!(subtree_shape(64, 6, true, 63, 127 * 64), Ok(1));
        assert_eq!(
            subtree_shape(64, 6, true, 63, 127 * 64 - 1),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: 127 * 64,
                limit_bytes: 127 * 64 - 1,
            })
        );
        assert_eq!(
            subtree_shape(64, 0, false, 64, u64::MAX),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            subtree_shape(128, 7, false, 1, u64::MAX),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            subtree_shape(65, 6, false, 1, u64::MAX),
            Err(DeviceError::Shape)
        );

        // Ext16M31 Circle FFT, fold_rows, row_round, and batched_weights shape checks.
        assert_eq!(circle_ext16_shape(16 * 512 * 2, 512, u64::MAX), Ok(2));
        assert_eq!(
            circle_ext16_shape(16 * (1 << 21), 1 << 21, u64::MAX),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            ext16_fold_shape(2 * 4 * 16, 4 * 16, 4, u64::MAX),
            Ok((1, 4))
        );
        assert_eq!(
            ext16_fold_shape(2 * 4 * 16, 3 * 16, 4, u64::MAX),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            ext16_row_round_shape(4 * 8 * 16, 4 * 8 * 16, 8, u64::MAX),
            Ok((2, 8))
        );
        assert_eq!(
            ext16_batched_weights_shape(3, 4 * 16, &[0, 7], 2 * 16, &tw, 4 * 16, u64::MAX),
            Ok((4, 16, 16 + 2 * 64, 8 * 64))
        );
        assert_eq!(
            ext16_batched_weights_shape(3, 4 * 16, &[8], 16, &tw, 4 * 16, u64::MAX),
            Err(DeviceError::Shape)
        );
    }
}
