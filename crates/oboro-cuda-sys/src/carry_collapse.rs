//! Checked host dispatch for the in-HBM RFC-0015 BF16 Carry-Collapse witness
//! builder (`oboro_carry_collapse_sm90`) and zero-PCIe-round-trip fused
//! Carry-Collapse -> Circle FFT -> SHA-512 salted-leaf commitment pipeline.

use super::{canonical, check_bytes, CudaDevice, DeviceError};
#[cfg(oboro_hopper_image)]
use oboro_core::ZeroizeOnDrop;

/// `Narrow16` carry regime byte (`q_s in [-32_768, 32_767]`, 1 M31 cell/carry).
pub const CC_REGIME_NARROW16: u8 = 0x01;
/// `Wide23` carry regime byte (`q_s in [-2^22, 2^22 - 1]`, 2 M31 cells/carry).
pub const CC_REGIME_WIDE23: u8 = 0x02;
/// Stage B bit OR'd into the regime byte (`packed_cfg[31]`): appends the
/// committed `y_words` column at `y_col_index = inner_cols` (`0` on padded rows)
/// and folds `y_words` into `range_16` (`mu_16`).
pub const CC_REGIME_FLAG_COMMIT_Y_COL: u8 = 0x80;

/// Status bit in `CarryCollapseMeta::status_flags`: at least one honest carry
/// exceeded `Narrow16` (`[-32_768, 32_767]`) and requires `Wide23` escalation.
pub const CC_FLAG_NEEDS_WIDE23: u32 = 1 << 0;
/// Bitmask of all hard fail-closed error flags in `CarryCollapseMeta::status_flags`.
pub const CC_ERR_MASK: u32 = !CC_FLAG_NEEDS_WIDE23;

const MAX_K_WIDTH: usize = 16_384;
const MAX_DIAGONALS: usize = 75;
const MAX_CARRY_DEPTH: usize = 79;
const MAX_LOOKUP_PARTITION_SIZE: usize = 1 << 27;
const RANGE16_TABLE_LEN: usize = 1 << 16;
const RANGE14_TABLE_LEN: usize = 1 << 14;
const META_U32_LEN: usize = 8;

/// Metadata and fail-closed status flags returned by `oboro_carry_collapse_sm90`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CarryCollapseMeta {
    pub max_u_top: u32,
    pub max_l_idx: u32,
    pub max_tight_carry_depth: u32,
    pub status_flags: u32,
    pub max_fixed_carry_depth: u32,
}

impl CarryCollapseMeta {
    #[cfg(any(oboro_hopper_image, test))]
    pub(crate) fn from_words(words: &[u32]) -> Self {
        Self {
            max_u_top: words[0],
            max_l_idx: words[1],
            max_tight_carry_depth: words[2],
            status_flags: words[3],
            max_fixed_carry_depth: words[4],
        }
    }

    pub const fn needs_wide23(self) -> bool {
        (self.status_flags & CC_FLAG_NEEDS_WIDE23) != 0
    }

    pub const fn has_hard_error(self) -> bool {
        (self.status_flags & CC_ERR_MASK) != 0
    }
}

/// Output of [`CudaDevice::carry_collapse_witness`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarryCollapseOutput {
    pub meta: CarryCollapseMeta,
    pub served_words: Vec<u16>,
    pub mu_16: Vec<u32>,
    pub mu_14: Vec<u32>,
    /// Column-major canonical `M31` witness matrix (`num_cols * padded_rows`).
    pub witness_cols: Vec<u32>,
}

/// Output of [`CudaDevice::carry_collapse_witness_leaves`] (zero `W_wit` PCIe D2H).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarryCollapseLeavesOutput {
    pub meta: CarryCollapseMeta,
    pub served_words: Vec<u16>,
    pub mu_16: Vec<u32>,
    pub mu_14: Vec<u32>,
    pub leaves: Vec<[u8; 64]>,
}

/// Output of [`CudaDevice::stage_b_carry_collapse_witness_leaves`] (Stage B hidden
/// layers: zero `W_wit` AND zero `Y[p,o]` PCIe D2H — only 32 B metadata, histograms,
/// and salted Merkle leaves cross PCIe).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageBCommittedLeavesOutput {
    pub meta: CarryCollapseMeta,
    pub mu_16: Vec<u32>,
    pub mu_14: Vec<u32>,
    pub leaves: Vec<[u8; 64]>,
}

fn check_common_inputs(
    diagonals: &[i32],
    e0_per_row: &[i32],
    served_words_in: Option<&[u16]>,
    k_width: usize,
    s_p: usize,
) -> Result<(usize, usize), DeviceError> {
    let live_rows = e0_per_row.len();
    if live_rows == 0
        || !(1..=MAX_K_WIDTH).contains(&k_width)
        || !(1..=MAX_DIAGONALS).contains(&s_p)
        || diagonals.len() != live_rows.checked_mul(s_p).ok_or(DeviceError::Shape)?
        || served_words_in.is_some_and(|w| w.len() != live_rows)
        || e0_per_row.iter().any(|&e| !(-266..=254).contains(&e))
    {
        return Err(DeviceError::Shape);
    }
    let padded_rows = live_rows
        .checked_next_power_of_two()
        .filter(|&p| u32::try_from(p).is_ok())
        .ok_or(DeviceError::Shape)?;
    Ok((live_rows, padded_rows))
}

fn check_emit_geometry(
    padded_rows: usize,
    u_limbs: usize,
    carry_depth: usize,
    regime: u8,
    commit_y_col: bool,
) -> Result<usize, DeviceError> {
    if !(2..=MAX_CARRY_DEPTH).contains(&carry_depth)
        || 2 * u_limbs >= carry_depth
        || (regime != CC_REGIME_NARROW16 && regime != CC_REGIME_WIDE23)
    {
        return Err(DeviceError::Shape);
    }
    let num_carries = carry_depth - 1;
    let cols_16 = num_carries + if commit_y_col { 3 } else { 2 };
    let padded_cols_16 = cols_16.next_power_of_two();
    let cols_14 = if regime == CC_REGIME_WIDE23 {
        u_limbs + 2 * num_carries
    } else {
        u_limbs
    };
    let padded_cols_14 = if cols_14 > 0 {
        cols_14.next_power_of_two()
    } else {
        0
    };
    if padded_cols_16
        .checked_mul(padded_rows)
        .map_or(true, |n| n > MAX_LOOKUP_PARTITION_SIZE)
        || padded_cols_14
            .checked_mul(padded_rows)
            .map_or(true, |n| n > MAX_LOOKUP_PARTITION_SIZE)
    {
        return Err(DeviceError::Shape);
    }
    let carry_cols = if regime == CC_REGIME_WIDE23 {
        2 * num_carries
    } else {
        num_carries
    };
    Ok(u_limbs + 2 + carry_cols + usize::from(commit_y_col))
}

#[cfg(any(oboro_hopper_image, test))]
fn unpack_served_words_from_u32(words: &[u32], live_rows: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(live_rows);
    for (idx, &w) in words.iter().enumerate() {
        let lo = (w & 0xFFFF) as u16;
        out.push(lo);
        if 2 * idx + 1 < live_rows {
            out.push((w >> 16) as u16);
        }
    }
    out.truncate(live_rows);
    out
}

#[cfg(any(oboro_hopper_image, test))]
fn read_u32_le_slice(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(any(oboro_hopper_image, test))]
fn read_u16_le_slice(bytes: &[u8], count: usize) -> Vec<u16> {
    bytes[..count * 2]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

impl CudaDevice {
    /// Probe minimal `(max_u_top, max_l_idx, max_tight_carry_depth, status_flags,
    /// max_fixed_carry_depth)` and derive/verify BF16 `served_words` in HBM without
    /// allocating `W_wit`.
    pub fn carry_collapse_probe(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
    ) -> Result<(CarryCollapseMeta, Vec<u16>), DeviceError> {
        let (live_rows, padded_rows) =
            check_common_inputs(diagonals, e0_per_row, served_words_in, k_width, s_p)?;
        let y_u32_words = live_rows.div_ceil(2);
        let out_u32_words = META_U32_LEN
            .checked_add(y_u32_words)
            .ok_or(DeviceError::Shape)?;
        let served_in = served_words_in.unwrap_or(&[]);
        check_bytes(
            [
                diagonals.len(),
                e0_per_row.len(),
                out_u32_words,
                served_in.len(),
            ],
            [4, 4, 4, 2],
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut raw = Vec::new();
            raw.try_reserve_exact(out_u32_words)
                .map_err(|_| DeviceError::Allocation)?;
            raw.resize(out_u32_words, 0u32);
            let packed_cfg = (s_p as u32) | (u32::from(CC_REGIME_WIDE23) << 24);
            self.driver.carry_collapse(
                diagonals,
                e0_per_row,
                served_in,
                &mut raw,
                live_rows as u32,
                k_width as u32,
                packed_cfg,
                u64::from(padded_rows as u32),
            )?;
            let meta = CarryCollapseMeta::from_words(&raw[..META_U32_LEN]);
            let served_words = unpack_served_words_from_u32(
                &raw[META_U32_LEN..META_U32_LEN + y_u32_words],
                live_rows,
            );
            raw.zeroize_in_place();
            Ok((meta, served_words))
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (live_rows, padded_rows);
            Err(DeviceError::Unavailable)
        }
    }

    /// 32-byte metadata-only probe for Stage B hidden layers (`served_words_out == NULL`,
    /// zero `Y[p,o]` D2H transfer).
    pub fn carry_collapse_probe_meta_only(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
    ) -> Result<CarryCollapseMeta, DeviceError> {
        let (live_rows, padded_rows) =
            check_common_inputs(diagonals, e0_per_row, served_words_in, k_width, s_p)?;
        let served_in = served_words_in.unwrap_or(&[]);
        check_bytes(
            [
                diagonals.len(),
                e0_per_row.len(),
                META_U32_LEN,
                served_in.len(),
            ],
            [4, 4, 4, 2],
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut raw = vec![0u32; META_U32_LEN];
            let packed_cfg = (s_p as u32) | (u32::from(CC_REGIME_WIDE23) << 24);
            let packed_index = u64::from(padded_rows as u32) | (1u64 << 32);
            self.driver.carry_collapse(
                diagonals,
                e0_per_row,
                served_in,
                &mut raw,
                live_rows as u32,
                k_width as u32,
                packed_cfg,
                packed_index,
            )?;
            let meta = CarryCollapseMeta::from_words(&raw[..META_U32_LEN]);
            raw.zeroize_in_place();
            Ok(meta)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (live_rows, padded_rows);
            Err(DeviceError::Unavailable)
        }
    }

    /// Build the exact RFC-0015 Carry-Collapse `M31` witness columns, `mu_16`/`mu_14`
    /// lookup histograms, and served BF16 words on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn carry_collapse_witness(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        u_limbs: usize,
        carry_depth: usize,
        regime: u8,
    ) -> Result<CarryCollapseOutput, DeviceError> {
        self.carry_collapse_witness_inner(
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            regime,
            false,
        )
    }

    /// Build the RFC-0015 Stage B committed-`Y` Carry-Collapse witness matrix
    /// (`[inner_cols..., y_words]` with `y_words == 0` on padded rows) and combined
    /// Stage B `mu_16` / `mu_14` histograms on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_b_carry_collapse_witness(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        u_limbs: usize,
        carry_depth: usize,
        regime: u8,
    ) -> Result<CarryCollapseOutput, DeviceError> {
        self.carry_collapse_witness_inner(
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            regime,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn carry_collapse_witness_inner(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        u_limbs: usize,
        carry_depth: usize,
        regime: u8,
        commit_y_col: bool,
    ) -> Result<CarryCollapseOutput, DeviceError> {
        let (live_rows, padded_rows) =
            check_common_inputs(diagonals, e0_per_row, served_words_in, k_width, s_p)?;
        let num_cols =
            check_emit_geometry(padded_rows, u_limbs, carry_depth, regime, commit_y_col)?;
        let y_u32_words = live_rows.div_ceil(2);
        let wit_words = num_cols
            .checked_mul(padded_rows)
            .ok_or(DeviceError::Shape)?;
        let out_u32_words = META_U32_LEN
            .checked_add(y_u32_words)
            .and_then(|n| n.checked_add(RANGE16_TABLE_LEN + RANGE14_TABLE_LEN))
            .and_then(|n| n.checked_add(wit_words))
            .ok_or(DeviceError::Shape)?;
        let served_in = served_words_in.unwrap_or(&[]);
        check_bytes(
            [
                diagonals.len(),
                e0_per_row.len(),
                out_u32_words,
                served_in.len(),
            ],
            [4, 4, 4, 2],
            self.arena.cap_bytes(),
        )?;
        #[cfg(oboro_hopper_image)]
        {
            let mut raw = Vec::new();
            raw.try_reserve_exact(out_u32_words)
                .map_err(|_| DeviceError::Allocation)?;
            raw.resize(out_u32_words, 0u32);
            let regime_byte = regime
                | if commit_y_col {
                    CC_REGIME_FLAG_COMMIT_Y_COL
                } else {
                    0
                };
            let packed_cfg = (s_p as u32)
                | ((u_limbs as u32) << 8)
                | ((carry_depth as u32) << 16)
                | (u32::from(regime_byte) << 24);
            self.driver.carry_collapse(
                diagonals,
                e0_per_row,
                served_in,
                &mut raw,
                live_rows as u32,
                k_width as u32,
                packed_cfg,
                u64::from(padded_rows as u32),
            )?;
            let meta = CarryCollapseMeta::from_words(&raw[..META_U32_LEN]);
            let y_end = META_U32_LEN + y_u32_words;
            let mu16_end = y_end + RANGE16_TABLE_LEN;
            let mu14_end = mu16_end + RANGE14_TABLE_LEN;
            let served_words = unpack_served_words_from_u32(&raw[META_U32_LEN..y_end], live_rows);
            let mu_16 = raw[y_end..mu16_end].to_vec();
            let mu_14 = raw[mu16_end..mu14_end].to_vec();
            let witness_cols = raw[mu14_end..].to_vec();
            raw.zeroize_in_place();
            Ok(CarryCollapseOutput {
                meta,
                served_words,
                mu_16,
                mu_14,
                witness_cols,
            })
        }
        #[cfg(not(oboro_hopper_image))]
        {
            Err(DeviceError::Unavailable)
        }
    }

    /// Fused zero-PCIe-round-trip HBM Carry-Collapse -> `M31` witness lift ->
    /// forward Circle FFT -> salted SHA-512 Merkle leaves. Neither `W_wit` nor
    /// its Circle codeword ever leaves device HBM.
    #[allow(clippy::too_many_arguments)]
    pub fn carry_collapse_witness_leaves(
        &self,
        source_id: u32,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        u_limbs: usize,
        carry_depth: usize,
        regime: u8,
        twiddles: &[u32],
        salts: &[[u8; 64]],
    ) -> Result<CarryCollapseLeavesOutput, DeviceError> {
        self.carry_collapse_witness_leaves_inner(
            source_id,
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            regime,
            false,
            false,
            twiddles,
            salts,
        )
    }

    /// Fused Stage B hidden-layer HBM Carry-Collapse (with committed `y_words`
    /// column + `range_16` inclusion) -> `M31` witness lift -> forward Circle FFT ->
    /// salted SHA-512 Merkle leaves. Neither `W_wit`, its Circle codeword, nor
    /// `Y[p,o]` ever leaves device HBM.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_b_carry_collapse_witness_leaves(
        &self,
        source_id: u32,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        u_limbs: usize,
        carry_depth: usize,
        regime: u8,
        twiddles: &[u32],
        salts: &[[u8; 64]],
    ) -> Result<StageBCommittedLeavesOutput, DeviceError> {
        let out = self.carry_collapse_witness_leaves_inner(
            source_id,
            diagonals,
            e0_per_row,
            served_words_in,
            k_width,
            s_p,
            u_limbs,
            carry_depth,
            regime,
            true,
            true,
            twiddles,
            salts,
        )?;
        Ok(StageBCommittedLeavesOutput {
            meta: out.meta,
            mu_16: out.mu_16,
            mu_14: out.mu_14,
            leaves: out.leaves,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn carry_collapse_witness_leaves_inner(
        &self,
        source_id: u32,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_words_in: Option<&[u16]>,
        k_width: usize,
        s_p: usize,
        u_limbs: usize,
        carry_depth: usize,
        regime: u8,
        commit_y_col: bool,
        omit_served_out: bool,
        twiddles: &[u32],
        salts: &[[u8; 64]],
    ) -> Result<CarryCollapseLeavesOutput, DeviceError> {
        let (live_rows, padded_rows) =
            check_common_inputs(diagonals, e0_per_row, served_words_in, k_width, s_p)?;
        let num_cols =
            check_emit_geometry(padded_rows, u_limbs, carry_depth, regime, commit_y_col)?;
        let n = salts.len();
        if n < 2
            || !n.is_power_of_two()
            || n < padded_rows
            || twiddles.len() != n - 1
            || twiddles.contains(&0)
        {
            return Err(DeviceError::Shape);
        }
        canonical(twiddles)?;

        let e0_aligned = live_rows
            .checked_mul(4)
            .and_then(|v| v.checked_next_multiple_of(64))
            .ok_or(DeviceError::Shape)?;
        let salts_bytes = n.checked_mul(64).ok_or(DeviceError::Shape)?;
        let served_in_bytes = served_words_in
            .map(|w| w.len().checked_mul(2).ok_or(DeviceError::Shape))
            .transpose()?
            .unwrap_or(0);
        let aux_bytes = e0_aligned
            .checked_add(salts_bytes)
            .and_then(|v| v.checked_add(served_in_bytes))
            .ok_or(DeviceError::Shape)?;

        let hdr_bytes = if omit_served_out {
            64
        } else {
            live_rows
                .checked_mul(2)
                .and_then(|v| v.checked_add(32))
                .and_then(|v| v.checked_next_multiple_of(64))
                .ok_or(DeviceError::Shape)?
        };
        let mu_bytes = (RANGE16_TABLE_LEN + RANGE14_TABLE_LEN) * 4;
        let out_bytes = hdr_bytes
            .checked_add(mu_bytes)
            .and_then(|v| v.checked_add(salts_bytes))
            .ok_or(DeviceError::Shape)?;

        let wit_bytes = num_cols
            .checked_mul(padded_rows)
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| v.checked_next_multiple_of(64))
            .ok_or(DeviceError::Shape)?;
        let cw_bytes = num_cols
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or(DeviceError::Shape)?;
        let work_bytes = wit_bytes.checked_add(cw_bytes).ok_or(DeviceError::Shape)?;

        check_bytes(
            [
                diagonals.len(),
                twiddles.len(),
                out_bytes,
                aux_bytes,
                work_bytes,
            ],
            [4, 4, 1, 1, 1],
            self.arena.cap_bytes(),
        )?;

        #[cfg(oboro_hopper_image)]
        {
            let mut packed_aux = Vec::new();
            packed_aux
                .try_reserve_exact(aux_bytes)
                .map_err(|_| DeviceError::Allocation)?;
            packed_aux.resize(aux_bytes, 0u8);
            for (dst, &e) in packed_aux[..live_rows * 4]
                .chunks_exact_mut(4)
                .zip(e0_per_row)
            {
                dst.copy_from_slice(&e.to_le_bytes());
            }
            for (dst, salt) in packed_aux[e0_aligned..e0_aligned + salts_bytes]
                .chunks_exact_mut(64)
                .zip(salts)
            {
                dst.copy_from_slice(salt);
            }
            if let Some(words) = served_words_in {
                let start = e0_aligned + salts_bytes;
                for (dst, &w) in packed_aux[start..start + served_in_bytes]
                    .chunks_exact_mut(2)
                    .zip(words)
                {
                    dst.copy_from_slice(&w.to_le_bytes());
                }
            }

            let mut raw = Vec::new();
            raw.try_reserve_exact(out_bytes)
                .map_err(|_| DeviceError::Allocation)?;
            raw.resize(out_bytes, 0u8);

            let regime_byte = regime
                | if commit_y_col {
                    CC_REGIME_FLAG_COMMIT_Y_COL
                } else {
                    0
                };
            let packed_cfg = (s_p as u32)
                | ((u_limbs as u32) << 8)
                | ((carry_depth as u32) << 16)
                | (u32::from(regime_byte) << 24);
            let packed_index = u64::from(source_id)
                | (u64::from(n.ilog2()) << 32)
                | (u64::from(padded_rows.ilog2()) << 40)
                | (u64::from(u8::from(served_words_in.is_some())) << 48)
                | (u64::from(u8::from(omit_served_out)) << 49);

            let launch_res = self.driver.carry_collapse_leaves(
                diagonals,
                twiddles,
                &packed_aux,
                &mut raw,
                live_rows as u32,
                k_width as u32,
                packed_cfg,
                packed_index,
                work_bytes,
            );
            packed_aux.zeroize_in_place();
            launch_res?;

            let meta_words = read_u32_le_slice(&raw[..32]);
            let meta = CarryCollapseMeta::from_words(&meta_words);
            let served_words = if omit_served_out {
                Vec::new()
            } else {
                read_u16_le_slice(&raw[32..], live_rows)
            };
            let mu16_end = hdr_bytes + RANGE16_TABLE_LEN * 4;
            let mu14_end = mu16_end + RANGE14_TABLE_LEN * 4;
            let mu_16 = read_u32_le_slice(&raw[hdr_bytes..mu16_end]);
            let mu_14 = read_u32_le_slice(&raw[mu16_end..mu14_end]);
            let mut leaves = Vec::new();
            leaves
                .try_reserve_exact(n)
                .map_err(|_| DeviceError::Allocation)?;
            for chunk in raw[mu14_end..mu14_end + salts_bytes].chunks_exact(64) {
                let mut leaf = [0u8; 64];
                leaf.copy_from_slice(chunk);
                leaves.push(leaf);
            }
            raw.zeroize_in_place();
            Ok(CarryCollapseLeavesOutput {
                meta,
                served_words,
                mu_16,
                mu_14,
                leaves,
            })
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = source_id;
            Err(DeviceError::Unavailable)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carry_collapse_geometry_and_unpacking_checks() {
        assert_eq!(check_common_inputs(&[0, 1], &[0], None, 16, 2), Ok((1, 1)));
        assert_eq!(
            check_common_inputs(&[0; 6], &[0, 0, 0], None, 16, 2),
            Ok((3, 4))
        );
        assert_eq!(
            check_common_inputs(&[0; 2], &[-267], None, 16, 2),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            check_common_inputs(&[0; 2], &[255], None, 16, 2),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            check_common_inputs(&[0; 2], &[0], None, 16_385, 2),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            check_common_inputs(&[0; 76], &[0], None, 16, 76),
            Err(DeviceError::Shape)
        );

        assert_eq!(
            check_emit_geometry(4, 2, 5, CC_REGIME_NARROW16, false),
            Ok(8)
        );
        assert_eq!(
            check_emit_geometry(4, 2, 5, CC_REGIME_WIDE23, false),
            Ok(12)
        );
        assert_eq!(
            check_emit_geometry(4, 2, 5, CC_REGIME_NARROW16, true),
            Ok(9)
        );
        assert_eq!(check_emit_geometry(4, 2, 5, CC_REGIME_WIDE23, true), Ok(13));
        // 2 * u_limbs must be strictly less than carry_depth.
        assert_eq!(
            check_emit_geometry(4, 2, 4, CC_REGIME_NARROW16, false),
            Err(DeviceError::Shape)
        );
        // Unknown regime byte rejected.
        assert_eq!(
            check_emit_geometry(4, 0, 2, 0x03, false),
            Err(DeviceError::Shape)
        );
        // Partition cap 2^27 enforced (and Stage B extra range_16 column hits cap at boundary).
        assert_eq!(
            check_emit_geometry(1 << 25, 0, 5, CC_REGIME_NARROW16, false),
            Err(DeviceError::Shape)
        );
        assert_eq!(
            check_emit_geometry(1 << 25, 0, 3, CC_REGIME_NARROW16, false),
            Ok(4)
        );
        assert_eq!(
            check_emit_geometry(1 << 25, 0, 3, CC_REGIME_NARROW16, true),
            Err(DeviceError::Shape)
        );

        let packed = [0x3F80u32 | (0xBF80u32 << 16), 0x8000u32];
        assert_eq!(
            unpack_served_words_from_u32(&packed, 3),
            vec![0x3F80, 0xBF80, 0x8000]
        );
        let meta = CarryCollapseMeta::from_words(&[3, 7, 10, CC_FLAG_NEEDS_WIDE23, 12, 0, 0, 0]);
        assert!(meta.needs_wide23());
        assert!(!meta.has_hard_error());
        assert_eq!(
            read_u32_le_slice(&[0x78, 0x56, 0x34, 0x12, 0x01, 0x00, 0x00, 0x00]),
            vec![0x1234_5678, 1]
        );
        assert_eq!(
            read_u16_le_slice(&[0x80, 0x3F, 0x80, 0xBF, 0x00, 0x80], 3),
            vec![0x3F80, 0xBF80, 0x8000]
        );
    }
}
