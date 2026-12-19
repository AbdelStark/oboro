use super::{DeviceError, HbmArena, HbmBudgetGuard, PRIME};
use oboro_core::ZeroizeOnDrop;
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::Mutex;

const BYTES: &[u8; include_bytes!(concat!(env!("OUT_DIR"), "/oboro-hopper.fatbin")).len()] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oboro-hopper.fatbin"));
#[repr(align(16))]
struct Aligned([u8; BYTES.len()]);
static IMAGE: Aligned = Aligned(*BYTES);
const HASH: &[u8; 64] = include_bytes!(concat!(env!("OUT_DIR"), "/oboro-hopper.sha512"));

extern "C" {
    fn oboro_hopper_open(
        ordinal: c_int,
        image: *const u8,
        handle: *mut *mut c_void,
        total: *mut u64,
        sm_out: *mut u32,
        sm_count_out: *mut u32,
        name: *mut u8,
        pci: *mut u8,
    ) -> c_int;
    fn oboro_hopper_close(handle: *mut c_void) -> c_int;
    fn oboro_hopper_arena_reserve(
        handle: *mut c_void,
        bytes: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_arena_release(
        handle: *mut c_void,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_run(
        handle: *mut c_void,
        op: u32,
        input0: *const c_void,
        size0: usize,
        input1: *const c_void,
        size1: usize,
        out: *mut c_void,
        out_size: usize,
        k: u32,
        cols: u32,
        degree: u32,
        first_index: u64,
        input2: *const c_void,
        size2: usize,
        work_size: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
}

type Change = unsafe extern "C" fn(*mut c_void) -> c_int;
type AccountChange = unsafe extern "C" fn(*mut c_void, usize, c_int, Change, *mut c_void) -> c_int;

unsafe extern "C" fn account_change(
    ticket: *mut c_void,
    bytes: usize,
    free: c_int,
    action: Change,
    change: *mut c_void,
) -> c_int {
    // SAFETY: run passes its unique guard to the synchronous shim. Each change
    // is the current cuMemAlloc or the matching free of one of this call's buffers.
    let guard = unsafe { &mut *ticket.cast::<HbmBudgetGuard>() };
    guard.native_change(bytes as u64, free != 0, || unsafe { action(change) })
}

// Keep these discriminants aligned with enum kernel in driver.c.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Kernel {
    Gemv = 0,
    Dot = 1,
    Leaves = 2,
    Parents = 3,
    Circle = 4,
    SourceLeaves = 5,
    SourceColumns = 6,
    Gemm = 7,
    Diagonals = 8,
    WitnessLeaves = 9,
    WitnessColumns = 10,
    CarryCollapse = 11,
    CarryCollapseLeaves = 12,
    Sha512Subtree = 13,
    CircleExt16 = 14,
    Ext16FoldRows = 15,
    Ext16RowRound = 16,
    Ext16BatchedWeights = 17,
    CcExpandEq = 18,
    CcEvalM31Cols = 19,
    CcFoldExt16 = 20,
    CcFoldM31ToExt16 = 21,
    CcUnifiedCubic = 22,
    CcGkrLeafJoin = 23,
    CcGkrLayerJoin = 24,
    CcGkrCubic = 25,
    CcGkrLeafFold0 = 26,
    CcQuadRound = 27,
    WitnessStripLeaves = 28,
    WitnessStripColumns = 29,
    CcEvalM31Points = 30,
    PackedDiagonals = 31,
    IndexedClaims = 32,
}

struct Session {
    raw: NonNull<c_void>,
    failed: bool,
    unconfirmed: Vec<HbmBudgetGuard>,
    scratch_arena: Option<(usize, HbmBudgetGuard)>,
    resident_slabs: Vec<Option<resident_native::Slab>>,
}
// SAFETY: the C shim pops its private CUDA context before returning and pushes
// it on the calling thread for each operation. The Mutex prevents overlapping
// use. The driver library and module stay live for the lifetime of the handle.
unsafe impl Send for Session {}

impl Session {
    fn release_arena_locked(&mut self) -> Result<(), DeviceError> {
        let Some((_, mut ticket)) = self.scratch_arena.take() else {
            return Ok(());
        };
        // SAFETY: `self.raw` is a live session handle serialized by the mutex,
        // and `ticket` owns the exact persistent slab reservation.
        let code = unsafe {
            oboro_hopper_arena_release(
                self.raw.as_ptr(),
                (&mut ticket as *mut HbmBudgetGuard).cast(),
                account_change,
            )
        };
        if let Some(retained) = ticket.after_cleanup() {
            self.unconfirmed.push(retained);
        }
        let result = status(code);
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        for i in 0..self.resident_slabs.len() {
            let _ = self.release_resident_locked(i);
        }
        let _ = self.release_arena_locked();
        // SAFETY: open transferred unique ownership, and no call can overlap Drop.
        let closed = unsafe { oboro_hopper_close(self.raw.as_ptr()) == 0 };
        for ticket in self.unconfirmed.drain(..) {
            ticket.destroy_context(|| closed);
        }
    }
}

pub(super) struct Driver {
    session: Mutex<Session>,
    arena: HbmArena,
    sm_count: u32,
}

fn status(value: c_int) -> Result<(), DeviceError> {
    match value {
        0 => Ok(()),
        1 => Err(DeviceError::Unavailable),
        2 => Err(DeviceError::UnsupportedArchitecture),
        3 => Err(DeviceError::ArtifactMismatch),
        4 => Err(DeviceError::Allocation),
        6 => Err(DeviceError::ContextStateUncertain),
        _ => Err(DeviceError::Launch),
    }
}

impl Driver {
    pub(super) fn open(ordinal: u32) -> Result<(Self, HbmArena, u32, u32, String), DeviceError> {
        super::verify_image(&IMAGE.0, HASH)?;
        let ordinal = c_int::try_from(ordinal).map_err(|_| DeviceError::Shape)?;
        let mut raw = std::ptr::null_mut();
        let mut total = 0;
        let mut sm = 0u32;
        let mut sm_count = 0u32;
        let mut name = [0u8; 256];
        let mut pci = [0u8; 32];
        // SAFETY: IMAGE is an intact, build-verified, static NVIDIA fatbin.
        // All out parameters are disjoint, initialized, and live throughout the call.
        status(unsafe {
            oboro_hopper_open(
                ordinal,
                IMAGE.0.as_ptr(),
                &mut raw,
                &mut total,
                &mut sm,
                &mut sm_count,
                name.as_mut_ptr(),
                pci.as_mut_ptr(),
            )
        })?;
        let session = Session {
            raw: NonNull::new(raw).ok_or(DeviceError::Launch)?,
            failed: false,
            unconfirmed: Vec::new(),
            scratch_arena: None,
            resident_slabs: Vec::new(),
        };
        let end = name
            .iter()
            .position(|&b| b == 0)
            .ok_or(DeviceError::Launch)?;
        let model = std::str::from_utf8(&name[..end]).map_err(|_| DeviceError::Launch)?;
        let end = pci
            .iter()
            .position(|&b| b == 0)
            .filter(|&n| n != 0)
            .ok_or(DeviceError::Unavailable)?;
        pci[end..].fill(0);
        let arena = HbmArena::for_device(pci, total)?;
        let sm_count = sm_count.max(1);
        Ok((
            Self {
                session: Mutex::new(session),
                arena: arena.clone(),
                sm_count,
            },
            arena,
            sm,
            sm_count,
            model.to_owned(),
        ))
    }

    /// Pre-allocate a 256-byte-aligned persistent GPU HBM scratch slab charged
    /// through the shared physical-device [`HbmArena`]. Reuses the existing slab
    /// if its capacity already matches; otherwise zeroizes and replaces it.
    pub(super) fn enable_scratch_arena(&self, min_bytes: usize) -> Result<usize, DeviceError> {
        if min_bytes == 0 {
            return Err(DeviceError::Shape);
        }
        let aligned = super::align256(min_bytes).ok_or(DeviceError::Shape)?;
        let mut session = self.session.lock().map_err(|_| DeviceError::Launch)?;
        if session.failed {
            return Err(DeviceError::Launch);
        }
        if session
            .scratch_arena
            .as_ref()
            .is_some_and(|(cap, _)| *cap == aligned)
        {
            return Ok(aligned);
        }
        session.release_arena_locked()?;
        let mut ticket = self.arena.reserve(aligned as u64)?;
        // SAFETY: `session.raw` is exclusively locked, `aligned` is nonzero and
        // 256-byte aligned, and `ticket` holds the matching HbmArena reservation.
        let code = unsafe {
            oboro_hopper_arena_reserve(
                session.raw.as_ptr(),
                aligned,
                (&mut ticket as *mut HbmBudgetGuard).cast(),
                account_change,
            )
        };
        match status(code) {
            Ok(()) => {
                session.scratch_arena = Some((aligned, ticket));
                Ok(aligned)
            }
            Err(error) => {
                if let Some(retained) = ticket.after_cleanup() {
                    session.unconfirmed.push(retained);
                }
                if error != DeviceError::Allocation {
                    session.failed = true;
                }
                Err(error)
            }
        }
    }

    /// Unconditionally zeroize and release the persistent HBM scratch arena.
    pub(super) fn release_scratch_arena(&self) -> Result<(), DeviceError> {
        let mut session = self.session.lock().map_err(|_| DeviceError::Launch)?;
        session.release_arena_locked()
    }

    /// Current capacity in bytes of the persistent HBM scratch arena (`0` when disabled).
    pub(super) fn scratch_arena_bytes(&self) -> usize {
        self.session
            .lock()
            .ok()
            .and_then(|s| s.scratch_arena.as_ref().map(|(cap, _)| *cap))
            .unwrap_or(0)
    }

    pub(super) fn gemv<Byte, const BIASED: bool>(
        &self,
        a: &[u32],
        b: &[Byte],
        out: &mut [u32],
        [k, cols, degree]: [u32; 3],
    ) -> Result<(), DeviceError> {
        let encoding = u64::from(BIASED) << 9;
        let split_k = super::choose_split_k(self.sm_count, k, cols);
        let use_packed = k >= 512 && cols >= 16_384;
        if split_k > 1 || use_packed {
            let pack_bytes = if use_packed {
                super::align256(k.div_ceil(32) as usize * 2048).ok_or(DeviceError::Shape)?
            } else {
                0
            };
            let partials_bytes = if split_k > 1 {
                (split_k as usize)
                    .checked_mul(cols as usize)
                    .and_then(|n| n.checked_mul(degree as usize))
                    .and_then(|n| n.checked_mul(std::mem::size_of::<u32>()))
                    .ok_or(DeviceError::Shape)?
            } else {
                0
            };
            let scratch = pack_bytes
                .checked_add(partials_bytes)
                .ok_or(DeviceError::Shape)?;
            let flags = u64::from(split_k) | (u64::from(use_packed) << 8) | encoding;
            let launch = (Kernel::Gemv, [k, cols, degree], flags);
            match self.run_with(a, b, out, launch, valid_words, &[] as &[u8], scratch) {
                // Both allocation failures leave the original scratch-free path available.
                Err(DeviceError::HbmBudgetExceeded { .. } | DeviceError::Allocation) => {}
                result => return result,
            }
        }
        let launch = (Kernel::Gemv, [k, cols, degree], 1 | encoding);
        self.run(a, b, out, launch, valid_words)
    }

    /// `lanes` and `weights` hold rows of `stride` bytes, `out` the `shape[1]`
    /// weight-row sums of each of the `shape[2]` lanes in turn. `shape[0]` is K.
    pub(super) fn gemm(
        &self,
        lanes: &[u8],
        weights: &[i8],
        out: &mut [i32],
        shape: [u32; 3],
        stride: u64,
    ) -> Result<(), DeviceError> {
        self.run(lanes, weights, out, (Kernel::Gemm, shape, stride), |_| true)
    }

    /// Lanes and digit planes in, diagonal cells and a trailing overflow count
    /// out. `table` holds every lane's first cell, then every lane's pitch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diagonals(
        &self,
        lanes: &[u8],
        weights: &[i8],
        table: &[u64],
        out: &mut [i32],
        shape: [u32; 3],
        packed: u64,
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        self.run_with(
            lanes,
            weights,
            out,
            (Kernel::Diagonals, shape, packed),
            |_| true,
            table,
            work_bytes,
        )
    }

    pub(super) fn indexed_claims(
        &self,
        cells: &[i32],
        plans: &[[i32; 18]],
        out: &mut [u8],
        rows: usize,
        pitch: usize,
    ) -> Result<(), DeviceError> {
        self.run(
            cells,
            plans,
            out,
            (
                Kernel::IndexedClaims,
                [rows as u32, plans.len() as u32, pitch as u32],
                0,
            ),
            |_| true,
        )
    }

    pub(super) fn packed_diagonals(
        &self,
        lanes: &[u8],
        weights: &[i8],
        plan: &super::DiagonalPlan,
        out: &mut [u8],
        lengths: &mut [usize],
    ) -> Result<(), DeviceError> {
        self.run_with(
            lanes,
            weights,
            out,
            (Kernel::PackedDiagonals, plan.shape, plan.packed),
            |bytes| plan.valid_blocks(bytes, lengths),
            &plan.table,
            4 * plan.cells,
        )
    }

    pub(super) fn dot(&self, a: &[u32], b: &[u32]) -> Result<u32, DeviceError> {
        let mut out = [0u32];
        self.run(
            a,
            b,
            &mut out,
            (Kernel::Dot, [a.len() as u32, 0, 0], 0),
            valid_words,
        )?;
        Ok(out[0])
    }

    pub(super) fn leaves(
        &self,
        columns: &[u32],
        salts: &[[u8; 64]],
        out: &mut [[u8; 64]],
        source_id: u32,
        rows: u32,
        first_index: u64,
    ) -> Result<(), DeviceError> {
        self.run(
            columns,
            salts,
            out,
            (
                Kernel::Leaves,
                [source_id, rows, salts.len() as u32],
                first_index,
            ),
            |_| true,
        )
    }

    pub(super) fn parents(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
    ) -> Result<(), DeviceError> {
        let count = out.len() as u32;
        self.run(
            children,
            &[] as &[u8],
            out,
            (Kernel::Parents, [count, 0, 0], 0),
            |_| true,
        )
    }

    pub(super) fn sha512_subtree(
        &self,
        children: &[[u8; 64]],
        out: &mut [[u8; 64]],
        num_subtrees: u32,
        levels: u32,
        emit_all_levels: bool,
    ) -> Result<(), DeviceError> {
        self.run(
            children,
            &[] as &[u8],
            out,
            (
                Kernel::Sha512Subtree,
                [num_subtrees, levels, u32::from(emit_all_levels)],
                0,
            ),
            |_| true,
        )
    }

    pub(super) fn fft_ext16(
        &self,
        words: &[u32],
        twiddles: &[u32],
        out: &mut [u32],
        log_n: u32,
        rows: u32,
        mode: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            words,
            twiddles,
            out,
            (Kernel::CircleExt16, [log_n, rows, mode], 0),
            valid_words,
        )
    }

    pub(super) fn ext16_fold_rows(
        &self,
        src: &[u32],
        challenge: &[u32; 16],
        out: &mut [u32],
        pairs: u32,
        width: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            src,
            challenge.as_slice(),
            out,
            (Kernel::Ext16FoldRows, [pairs, width, 0], 0),
            valid_words,
        )
    }

    pub(super) fn ext16_row_round(
        &self,
        data: &[u32],
        weights: &[u32],
        out: &mut [u32; 48],
        pairs: u32,
        width: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            data,
            weights,
            out.as_mut_slice(),
            (Kernel::Ext16RowRound, [pairs, width, 0], 0),
            valid_words,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn ext16_batched_weights(
        &self,
        running: &[u32],
        twiddles: &[u32],
        aux: &[u8],
        out: &mut [u32],
        log_domain: u32,
        prefix_len: u32,
        q_count: u32,
        betas_offset: u64,
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        self.run_with(
            running,
            twiddles,
            out,
            (
                Kernel::Ext16BatchedWeights,
                [log_domain, prefix_len, q_count],
                betas_offset,
            ),
            valid_words,
            aux,
            work_bytes,
        )
    }

    pub(super) fn fft(
        &self,
        words: &[u32],
        twiddles: &[u32],
        out: &mut [u32],
        log_n: u32,
        rows: u32,
        inverse: bool,
    ) -> Result<(), DeviceError> {
        self.run(
            words,
            twiddles,
            out,
            (Kernel::Circle, [log_n, rows, u32::from(inverse)], 0),
            valid_words,
        )
    }

    /// Encode `shape[1]` digit rows of `shape[2]` coefficients at width
    /// `2^shape[0]` in `work_bytes` of device scratch. `aux` holds the leaf salts
    /// or the requested column indices, and `out` their hashes or columns.
    pub(super) fn source<O: SourceOutput>(
        &self,
        packed: &[i8],
        twiddles: &[u32],
        aux: &[O],
        out: &mut [O],
        launch: ([u32; 3], u64),
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        let (shape, first_index) = launch;
        let kernel = if O::LEAVES {
            Kernel::SourceLeaves
        } else {
            Kernel::SourceColumns
        };
        self.run_with(
            packed,
            twiddles,
            out,
            (kernel, shape, first_index),
            O::valid,
            aux,
            work_bytes,
        )
    }

    /// Encode `shape[1]` canonical M31 witness rows (`u32`) of `shape[2]`
    /// coefficients at width `2^shape[0]` in `work_bytes` of device scratch.
    pub(super) fn witness_source<O: SourceOutput>(
        &self,
        words: &[u32],
        twiddles: &[u32],
        aux: &[O],
        out: &mut [O],
        launch: ([u32; 3], u64),
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        let (shape, first_index) = launch;
        let kernel = if O::LEAVES {
            Kernel::WitnessLeaves
        } else {
            Kernel::WitnessColumns
        };
        self.run_with(
            words,
            twiddles,
            out,
            (kernel, shape, first_index),
            O::valid,
            aux,
            work_bytes,
        )
    }

    pub(super) fn witness_strips<O: SourceOutput>(
        &self,
        strips: &[&[oboro_core::M31]],
        twiddles: &[u32],
        aux: &[O],
        out: &mut [O],
        launch: ([u32; 3], u32),
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        let (shape, param) = launch;
        if strips.len() != shape[1] as usize || strips.iter().any(|r| r.len() != shape[2] as usize)
        {
            return Err(DeviceError::Shape);
        }
        let kernel = if O::LEAVES {
            Kernel::WitnessStripLeaves
        } else {
            Kernel::WitnessStripColumns
        };
        // M31 is repr(transparent) over u32. The C shim copies complete rows
        // synchronously and never stores the pointers or sends them to CUDA.
        let ptrs: Vec<*const u32> = strips.iter().map(|r| r.as_ptr().cast()).collect();
        self.run_with(
            &ptrs,
            twiddles,
            out,
            (kernel, shape, u64::from(param)),
            O::valid,
            aux,
            work_bytes,
        )
    }

    /// Run in-HBM Carry-Collapse witness construction (or 32-byte probe when
    /// `carry_depth == 0` in `packed_cfg`). `packed_index` holds `padded_rows`
    /// in bits 0..31 and `omit_served_out` in bit 32.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn carry_collapse(
        &self,
        diagonals: &[i32],
        e0_per_row: &[i32],
        served_in: &[u16],
        out: &mut [u32],
        live_rows: u32,
        k_width: u32,
        packed_cfg: u32,
        packed_index: u64,
    ) -> Result<(), DeviceError> {
        self.run_with(
            diagonals,
            e0_per_row,
            out,
            (
                Kernel::CarryCollapse,
                [live_rows, k_width, packed_cfg],
                packed_index,
            ),
            |_| true,
            served_in,
            0,
        )
    }

    /// Run fused zero-PCIe-round-trip Carry-Collapse -> witness lift -> Circle FFT ->
    /// salted SHA-512 leaves entirely inside HBM scratch `work_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn carry_collapse_leaves(
        &self,
        diagonals: &[i32],
        twiddles: &[u32],
        packed_aux: &[u8],
        out: &mut [u8],
        live_rows: u32,
        k_width: u32,
        packed_cfg: u32,
        packed_index: u64,
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        self.run_with(
            diagonals,
            twiddles,
            out,
            (
                Kernel::CarryCollapseLeaves,
                [live_rows, k_width, packed_cfg],
                packed_index,
            ),
            |_| true,
            packed_aux,
            work_bytes,
        )
    }

    pub(super) fn cc_expand_eq(
        &self,
        r_points: &[u32],
        out_eq: &mut [u32],
        n: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            r_points,
            &[] as &[u8],
            out_eq,
            (Kernel::CcExpandEq, [n, 0, 0], 0),
            valid_words,
        )
    }

    pub(super) fn cc_eval_m31_cols(
        &self,
        w_cols: &[u32],
        eq_words: &[u32],
        out_evals: &mut [u32],
        num_cols: u32,
        padded_rows: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            w_cols,
            eq_words,
            out_evals,
            (Kernel::CcEvalM31Cols, [num_cols, padded_rows, 0], 0),
            valid_words,
        )
    }

    pub(super) fn cc_eval_m31_points(
        &self,
        columns: &[&[oboro_core::M31]],
        factors: &[oboro_core::Ext16M31],
        out: &mut [u32],
        shape: [u32; 3],
        points: u64,
    ) -> Result<(), DeviceError> {
        let rows = shape[0] as usize * shape[1] as usize;
        if columns.len() != shape[2] as usize
            || columns.len() > 198
            || columns.iter().any(|c| c.len() != rows)
        {
            return Err(DeviceError::Shape);
        }
        // M31 is transparent over u32. Ext16M31 is 16 contiguous canonical
        // limbs in the same order used by the resident sumcheck kernels.
        let mut ptrs = [std::ptr::null::<u32>(); 198];
        for (ptr, column) in ptrs.iter_mut().zip(columns) {
            *ptr = column.as_ptr().cast();
        }
        self.run_with(
            &ptrs[..columns.len()],
            factors,
            out,
            (Kernel::CcEvalM31Points, shape, points),
            valid_words,
            &[] as &[u8],
            4 * rows * columns.len(),
        )
    }

    pub(super) fn cc_fold_ext16(
        &self,
        src: &[u32],
        r_words: &[u32; 16],
        dst: &mut [u32],
        num_tables: u32,
        half: u32,
        lanes: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            src,
            r_words.as_slice(),
            dst,
            (Kernel::CcFoldExt16, [num_tables, half, lanes], 0),
            valid_words,
        )
    }

    pub(super) fn cc_fold_m31_to_ext16(
        &self,
        src_m31: &[u32],
        r_words: &[u32; 16],
        dst_ext16: &mut [u32],
        num_tables: u32,
        half: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            src_m31,
            r_words.as_slice(),
            dst_ext16,
            (Kernel::CcFoldM31ToExt16, [num_tables, half, 0], 0),
            valid_words,
        )
    }

    pub(super) fn cc_unified_cubic(
        &self,
        ext_tables: &[u32],
        wit_tables: &[u32],
        out_acc: &mut [u32],
        half: u32,
        u_limbs: u32,
        flags: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            ext_tables,
            wit_tables,
            out_acc,
            (Kernel::CcUnifiedCubic, [half, u_limbs, flags], 0),
            valid_words,
        )
    }

    pub(super) fn cc_gkr_leaf_join(
        &self,
        queries_m31: &[u32],
        alpha_pair: &[u32; 32],
        weights_ext16: &[u32],
        dst_pairs: &mut [u32],
        leaf_pairs: u32,
        build_full_tree: bool,
    ) -> Result<(), DeviceError> {
        self.run_with(
            queries_m31,
            alpha_pair.as_slice(),
            dst_pairs,
            (
                Kernel::CcGkrLeafJoin,
                [leaf_pairs, u32::from(build_full_tree), 0],
                0,
            ),
            valid_words,
            weights_ext16,
            0,
        )
    }

    pub(super) fn cc_gkr_layer_join(
        &self,
        src_pairs: &[u32],
        eta_words: &[u32],
        dst: &mut [u32],
        pairs: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            src_pairs,
            eta_words,
            dst,
            (Kernel::CcGkrLayerJoin, [pairs, 0, 0], 0),
            valid_words,
        )
    }

    pub(super) fn cc_gkr_cubic(
        &self,
        eq_tbl: &[u32],
        state_or_queries: &[u32],
        out_acc: &mut [u32],
        half: u32,
        mode: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            eq_tbl,
            state_or_queries,
            out_acc,
            (Kernel::CcGkrCubic, [half, mode, 0], 0),
            valid_words,
        )
    }

    pub(super) fn cc_gkr_leaf_fold0(
        &self,
        queries_m31: &[u32],
        params: &[u32; 80],
        leaf_state: &mut [u32],
        quads: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            queries_m31,
            params.as_slice(),
            leaf_state,
            (Kernel::CcGkrLeafFold0, [quads, 0, 0], 0),
            valid_words,
        )
    }

    pub(super) fn cc_quad_round(
        &self,
        eq_comb: &[u32],
        w_batched: &[u32],
        out_m02: &mut [u32; 32],
        half: u32,
    ) -> Result<(), DeviceError> {
        self.run(
            eq_comb,
            w_batched,
            out_m02.as_mut_slice(),
            (Kernel::CcQuadRound, [half, 0, 0], 0),
            valid_words,
        )
    }

    fn run<A, B, O: ZeroizeOnDrop>(
        &self,
        a: &[A],
        b: &[B],
        out: &mut [O],
        launch: (Kernel, [u32; 3], u64),
        valid: impl FnOnce(&[O]) -> bool,
    ) -> Result<(), DeviceError> {
        self.run_with(a, b, out, launch, valid, &[] as &[u8], 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with<A, B, C, O: ZeroizeOnDrop>(
        &self,
        a: &[A],
        b: &[B],
        out: &mut [O],
        launch: (Kernel, [u32; 3], u64),
        valid: impl FnOnce(&[O]) -> bool,
        c: &[C],
        work_bytes: usize,
    ) -> Result<(), DeviceError> {
        let (op, shape, first_index) = launch;
        let pending = std::time::Instant::now();
        let mut session = self.session.lock().map_err(|_| DeviceError::Launch)?;
        let _service = crate::driver_profile::held(op as u32, pending);
        if session.failed {
            return Err(DeviceError::Launch);
        }
        let a_bytes = std::mem::size_of_val(a);
        let a_allocation = if matches!(
            op,
            Kernel::WitnessStripLeaves | Kernel::WitnessStripColumns | Kernel::CcEvalM31Points
        ) {
            // Host-only row pointers. The actual input is in work_bytes.
            0
        } else {
            a_bytes
        };
        let b_bytes = std::mem::size_of_val(b);
        let b_allocation = if matches!(op, Kernel::Diagonals | Kernel::PackedDiagonals) {
            // The input is a strided host slice. Only active rows are
            // present on device, packed plane by plane by oboro_hopper_run.
            let stride = first_index as u32 as usize;
            let planes = ((first_index >> 32) & 0xff) as usize;
            stride * shape[1] as usize * planes
        } else {
            b_bytes
        };
        let out_bytes = std::mem::size_of_val(out);
        let output_allocation = if matches!(op, Kernel::Circle | Kernel::CircleExt16) {
            0
        } else {
            out_bytes
        };
        let c_bytes = std::mem::size_of_val(c);
        let sizes = [
            a_allocation,
            b_allocation,
            output_allocation,
            c_bytes,
            work_bytes,
        ];
        let bytes = sizes
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or(DeviceError::Shape)?;
        let aligned_total = sizes.into_iter().try_fold(0usize, |acc, s| {
            if s == 0 {
                Some(acc)
            } else {
                acc.checked_add(super::align256(s)?)
            }
        });
        let fits_arena = session
            .scratch_arena
            .as_ref()
            .zip(aligned_total)
            .is_some_and(|((cap, _), need)| need <= *cap);
        let reserve_bytes = if fits_arena { 0u64 } else { bytes as u64 };
        let mut ticket = self.arena.reserve(reserve_bytes)?;
        // SAFETY: private callers have checked the shape and element types for
        // this kernel. Slice sizes cover all host accesses, including the
        // validated spacing between diagonal planes and the checked witness
        // row pointers borrowed for strip and column operations. cuMemcpy* is synchronous
        // here and the shim never retains the host pointers.
        let code = unsafe {
            oboro_hopper_run(
                session.raw.as_ptr(),
                op as u32,
                a.as_ptr().cast(),
                a_bytes,
                b.as_ptr().cast(),
                b_bytes,
                out.as_mut_ptr().cast(),
                out_bytes,
                shape[0],
                shape[1],
                shape[2],
                first_index,
                c.as_ptr().cast(),
                c_bytes,
                work_bytes,
                (&mut ticket as *mut HbmBudgetGuard).cast(),
                account_change,
            )
        };
        if let Some(retained) = ticket.after_cleanup() {
            session.unconfirmed.push(retained);
        }
        finish_download(&mut session.failed, status(code), out, valid)
    }
}

// Keep the session locked through validation, erasure and retirement.
fn finish_download<O: ZeroizeOnDrop>(
    failed: &mut bool,
    result: Result<(), DeviceError>,
    out: &mut [O],
    valid: impl FnOnce(&[O]) -> bool,
) -> Result<(), DeviceError> {
    let result = result.and_then(|_| valid(out).then_some(()).ok_or(DeviceError::Launch));
    if let Err(error) = result {
        O::zeroize_slice(out);
        if error != DeviceError::Allocation {
            *failed = true;
        }
    }
    result
}

// A source operation has either (salts, digests) or (indices, M31 cells).
// Bind the kernel and its download validation to the same element type.
pub(super) trait SourceOutput: ZeroizeOnDrop + Sized {
    const LEAVES: bool;
    fn valid(values: &[Self]) -> bool;
}

impl SourceOutput for [u8; 64] {
    const LEAVES: bool = true;

    fn valid(_: &[Self]) -> bool {
        true
    }
}

impl SourceOutput for u32 {
    const LEAVES: bool = false;

    fn valid(values: &[Self]) -> bool {
        valid_words(values)
    }
}

fn valid_words(words: &[u32]) -> bool {
    words.iter().all(|&x| x < PRIME)
}

#[test]
fn source_download_retires_corrupt_cells_but_accepts_arbitrary_digests() {
    let mut failed = false;
    let mut hashes = [[0xff; 64]];
    finish_download(&mut failed, Ok(()), &mut hashes, SourceOutput::valid).unwrap();
    assert!(!failed);
    assert_eq!(hashes, [[0xff; 64]]);
    let mut cells = [0, PRIME - 1];
    finish_download(&mut failed, Ok(()), &mut cells, SourceOutput::valid).unwrap();
    assert!(!failed);
    cells[0] = PRIME;
    assert_eq!(
        finish_download(&mut failed, Ok(()), &mut cells, SourceOutput::valid),
        Err(DeviceError::Launch)
    );
    assert!(failed);
    assert_eq!(cells, [0; 2]);
}

#[path = "direct_native.rs"]
mod direct_native;
#[path = "resident_native.rs"]
mod resident_native;
pub(super) fn direct_flag(fd: c_int) -> Result<c_int, crate::DirectReadError> {
    direct_native::flag(fd)
}
