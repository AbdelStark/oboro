//! Driver half of the checked resident proofs. The slab table keeps cleanup
//! tied to the context even if a caller forgets a session. Different proofs
//! can interleave without borrowing each other's scratch or holding a lock
//! while the host absorbs a message.

use super::{
    account_change, status, valid_words, AccountChange, DeviceError, Driver, HbmBudgetGuard,
    Session,
};
use crate::resident_gkr::Op;
use crate::resident_quad::indexed::{IndexedShape, IndexedStep};
use crate::resident_quad::{QuadInput, QuadOp};
use crate::resident_unified::UnifiedOp;
use oboro_core::{Ext16M31 as F, Redacted, M31};
use std::ffi::{c_int, c_void};

extern "C" {
    fn oboro_hopper_resident_release(
        handle: *mut c_void,
        base: *mut u64,
        capacity: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_gkr(
        handle: *mut c_void,
        base: *mut u64,
        capacity: usize,
        n: u32,
        layer: u32,
        round: u32,
        op: u32,
        queries: *const u32,
        query_words: usize,
        input: *const u32,
        input_fields: usize,
        out: *mut u32,
        out_fields: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_product(
        handle: *mut c_void,
        base: *mut u64,
        capacity: usize,
        n: u32,
        layer: u32,
        round: u32,
        op: u32,
        queries: *const u32,
        query_words: usize,
        input: *const u32,
        input_fields: usize,
        out: *mut u32,
        out_fields: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_quad_bytes(shape: *const u32) -> usize;
    fn oboro_hopper_indexed(
        handle: *mut c_void,
        base: *mut u64,
        capacity: usize,
        shape: *const IndexedShape,
        op: u32,
        x: *const c_void,
        nx: usize,
        y: *const c_void,
        ny: usize,
        z: *const c_void,
        nz: usize,
        dst: *mut c_void,
        bytes: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_quad(
        handle: *mut c_void,
        base: *mut u64,
        capacity: usize,
        shape: *const u32,
        op: u32,
        round: u32,
        layout: *const u32,
        window_count: usize,
        columns: *const *const u32,
        col_count: usize,
        input: *const u32,
        input_count: usize,
        out: *mut u32,
        out_fields: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
    fn oboro_hopper_unified_bytes(shape: *const u32) -> usize;
    fn oboro_hopper_unified(
        handle: *mut c_void,
        base: *mut u64,
        capacity: usize,
        shape: *const u32,
        op: u32,
        round: u32,
        cells: *const u32,
        cell_count: usize,
        columns: *const *const u32,
        col_count: usize,
        input: *const u32,
        input_fields: usize,
        out: *mut u32,
        out_fields: usize,
        ticket: *mut c_void,
        account: AccountChange,
    ) -> c_int;
}

pub(super) struct Slab {
    base: u64,
    ticket: HbmBudgetGuard,
}

impl Driver {
    // M31 is repr(transparent) over u32. F is repr(transparent) over
    // [QM31;4] with repr(C) pairs of CM31 and M31, in canonical limb order.
    // Downloads always land in plain u32s. Validate before unlocking so a
    // corrupted result retires the device before another proof can use it.
    fn resident_step(
        &self,
        code: u32,
        slot: &mut Option<usize>,
        reserve: Option<u64>,
        out: &mut [[u32; 16]],
        invoke: impl FnOnce(*mut c_void, &mut Slab, *mut u32, usize) -> c_int,
    ) -> Result<(), DeviceError> {
        let pending = std::time::Instant::now();
        let mut session = self.session.lock().map_err(|_| DeviceError::Launch)?;
        let _service = crate::driver_profile::held(code, pending);
        if session.failed {
            return Err(DeviceError::Launch);
        }
        if let Some(bytes) = reserve {
            if slot.is_some() {
                return Err(DeviceError::Shape);
            }
            let ticket = self.arena.reserve(bytes)?;
            let slabs = &mut session.resident_slabs;
            let index = slabs
                .iter()
                .position(Option::is_none)
                .unwrap_or(slabs.len());
            if index == slabs.len() {
                slabs.try_reserve(1).map_err(|_| DeviceError::Allocation)?;
                slabs.push(None);
            }
            slabs[index] = Some(Slab { base: 0, ticket });
            *slot = Some(index);
        }
        let raw = session.raw;
        let slab = slot
            .and_then(|i| session.resident_slabs.get_mut(i))
            .and_then(Option::as_mut)
            .ok_or(DeviceError::Shape)?;
        let result = status(invoke(
            raw.as_ptr(),
            slab,
            out.as_mut_ptr().cast(),
            out.len(),
        ))
        .and_then(|_| {
            valid_words(out.as_flattened())
                .then_some(())
                .ok_or(DeviceError::Launch)
        });
        if let Err(e) = result {
            if e != DeviceError::Allocation {
                session.failed = true;
            }
        }
        result
    }

    pub(crate) fn tree_step<const ROOT_FIELDS: usize, const N: usize>(
        &self,
        slot: &mut Option<usize>,
        [n, layer, round]: [u32; 3],
        op: Op,
        queries: &[M31],
        input: &[F],
    ) -> Result<[F; N], DeviceError> {
        let bytes = match ROOT_FIELDS {
            1 => 68 * u64::from(n) + 30 * 64,
            2 => 132 * u64::from(n) + 36 * 64,
            _ => return Err(DeviceError::Shape),
        };
        let submit = if ROOT_FIELDS == 1 {
            oboro_hopper_product
        } else {
            oboro_hopper_gkr
        };
        let reserve = matches!(op, Op::Build | Op::ProductPrefix).then_some(bytes);
        let mut out = Redacted::new([[0u32; 16]; N]);
        self.resident_step(
            96 + op as u32,
            slot,
            reserve,
            out.expose_secret_mut(),
            |raw, slab, dst, len| {
                // SAFETY: the session lock serializes the live handle and its matching
                // slab. The shim verifies all lengths and consumes pointers in-call.
                unsafe {
                    submit(
                        raw,
                        &mut slab.base,
                        slab.ticket.bytes() as usize,
                        n,
                        layer,
                        round,
                        op as u32,
                        queries.as_ptr().cast(),
                        queries.len(),
                        input.as_ptr().cast(),
                        input.len(),
                        dst,
                        len,
                        (&mut slab.ticket as *mut HbmBudgetGuard).cast(),
                        account_change,
                    )
                }
            },
        )?;
        Ok(out
            .expose_secret()
            .map(|limbs| F::from_m31_limbs(limbs.map(M31::new))))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn unified_step(
        &self,
        slot: &mut Option<usize>,
        shape: &[u32; 5],
        round: u32,
        op: UnifiedOp,
        cells: &[[u32; 2]],
        columns: &[&[M31]],
        input: &[F],
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        let mut ptrs = [std::ptr::null::<u32>(); 197];
        let reserve = if op == UnifiedOp::Build {
            // SAFETY: the read-only planner consumes exactly five u32s.
            let bytes = unsafe { oboro_hopper_unified_bytes(shape.as_ptr()) };
            if bytes == 0
                || columns.len() > ptrs.len()
                || columns.iter().any(|c| c.len() != 1usize << shape[0])
            {
                return Err(DeviceError::Shape);
            }
            for (p, col) in ptrs.iter_mut().zip(columns) {
                *p = col.as_ptr().cast();
            }
            Some(bytes as u64)
        } else {
            None
        };
        self.resident_step(
            112 + op as u32,
            slot,
            reserve,
            out,
            |raw, slab, dst, len| {
                // SAFETY: the planner bounded every column's row count, each slice
                // was checked above, and the shim checks all remaining lengths
                // before a copy. Nothing borrows these pointers beyond this call.
                unsafe {
                    oboro_hopper_unified(
                        raw,
                        &mut slab.base,
                        slab.ticket.bytes() as usize,
                        shape.as_ptr(),
                        op as u32,
                        round,
                        cells.as_ptr().cast(),
                        cells.len(),
                        ptrs.as_ptr(),
                        columns.len(),
                        input.as_ptr().cast(),
                        input.len(),
                        dst,
                        len,
                        (&mut slab.ticket as *mut HbmBudgetGuard).cast(),
                        account_change,
                    )
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quad_step(
        &self,
        slot: &mut Option<usize>,
        shape: &[u32; 4],
        round: u32,
        op: QuadOp,
        layout: &[[u32; 2]],
        columns: &[&[M31]],
        input: QuadInput<'_>,
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        let mut ptrs = Vec::new();
        let mut lengths = Vec::new();
        let (input, count, layout_ptr, layout_count) = match input {
            QuadInput::Fields(v) if op != QuadOp::Expand => (
                v.as_ptr().cast(),
                v.len(),
                layout.as_ptr().cast(),
                layout.len(),
            ),
            QuadInput::Indexed(v, products)
                if op == QuadOp::Expand && columns.is_empty() && layout.is_empty() =>
            {
                // QUAD_EXPAND pairs each raw pointer with its actual i32 count.
                lengths
                    .try_reserve_exact(products.len())
                    .map_err(|_| DeviceError::Allocation)?;
                ptrs.try_reserve_exact(products.len())
                    .map_err(|_| DeviceError::Allocation)?;
                for p in products {
                    lengths.push(u32::try_from(p.len()).map_err(|_| DeviceError::Shape)?);
                    ptrs.push(p.as_ptr().cast::<u32>());
                }
                (v.as_ptr(), v.len(), lengths.as_ptr(), lengths.len())
            }
            _ => return Err(DeviceError::Shape),
        };
        let reserve = if matches!(op, QuadOp::Build | QuadOp::Expand) {
            // SAFETY: the read-only planner consumes exactly four u32s.
            let bytes = unsafe { oboro_hopper_quad_bytes(shape.as_ptr()) };
            if bytes == 0 || columns.iter().any(|c| c.len() != 1usize << shape[0]) {
                return Err(DeviceError::Shape);
            }
            ptrs.try_reserve_exact(columns.len())
                .map_err(|_| DeviceError::Allocation)?;
            ptrs.extend(columns.iter().map(|c| c.as_ptr().cast::<u32>()));
            Some(bytes as u64)
        } else {
            None
        };
        self.resident_step(80 + op as u32, slot, reserve, out, |raw, slab, dst, len| {
            // SAFETY: dense columns have the padded length checked above.
            // For indexed input C checks the complete directory and every
            // product length before copying. The pointer and length arrays
            // and all source slices stay live for the synchronous uploads.
            // resident_step holds the context lock and matching slab ticket.
            unsafe {
                oboro_hopper_quad(
                    raw,
                    &mut slab.base,
                    slab.ticket.bytes() as usize,
                    shape.as_ptr(),
                    op as u32,
                    round,
                    layout_ptr,
                    layout_count,
                    ptrs.as_ptr(),
                    ptrs.len(),
                    input,
                    count,
                    dst,
                    len,
                    (&mut slab.ticket as *mut HbmBudgetGuard).cast(),
                    account_change,
                )
            }
        })
    }

    pub(crate) fn index_step(
        &self,
        slot: &mut Option<usize>,
        layout: &IndexedShape,
        op: IndexedStep<'_>,
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        fn buffer<T>(s: &[T]) -> (*const c_void, usize) {
            (s.as_ptr().cast(), std::mem::size_of_val(s))
        }
        let empty = buffer::<u8>(&[]);
        let mut reserve = None;
        let mut payload = None;
        let (code, x, y, z) = match op {
            IndexedStep::Contract(lanes, planes, offsets) => {
                // SAFETY: the planner reads the four-word quadratic shape.
                let bytes = unsafe { oboro_hopper_quad_bytes(layout.quad.as_ptr()) };
                if bytes == 0 {
                    return Err(DeviceError::Shape);
                }
                reserve = Some(bytes as u64);
                (0, buffer(lanes), buffer(planes), buffer(offsets))
            }
            IndexedStep::Pack(panel, dst) => {
                payload = Some((dst.as_mut_ptr().cast(), dst.len()));
                (1, buffer(panel), empty, empty)
            }
            IndexedStep::Fold(alpha, directory, ref bound) => (
                2,
                buffer(alpha),
                buffer(directory),
                buffer(std::slice::from_ref(bound)),
            ),
            IndexedStep::Expand(powers, scales) => (3, buffer(powers), buffer(scales), empty),
        };
        self.resident_step(64 + code, slot, reserve, out, |raw, slab, dst, len| {
            let (dst, bytes) = payload.unwrap_or((dst.cast(), 64 * len));
            // SAFETY: the planner bounds every lane and descriptor relative
            // to B. C checks all host slice sizes and the slab geometry.
            // No host memory is retained after the synchronous transfers.
            unsafe {
                oboro_hopper_indexed(
                    raw,
                    &mut slab.base,
                    slab.ticket.bytes() as usize,
                    layout,
                    code,
                    x.0,
                    x.1,
                    y.0,
                    y.1,
                    z.0,
                    z.1,
                    dst,
                    bytes,
                    (&mut slab.ticket as *mut HbmBudgetGuard).cast(),
                    account_change,
                )
            }
        })
    }

    pub(crate) fn release_resident(&self, index: usize) -> Result<(), DeviceError> {
        let pending = std::time::Instant::now();
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let _service = crate::driver_profile::held(128, pending);
        session.release_resident_locked(index)
    }
}

impl Session {
    pub(super) fn release_resident_locked(&mut self, index: usize) -> Result<(), DeviceError> {
        let Some(mut slab) = self.resident_slabs[index].take() else {
            return Ok(());
        };
        // A failed allocation may leave the reserved slot without a device address.
        let result = if slab.base == 0 {
            Ok(())
        } else {
            // SAFETY: the locked context owns this slab and matching reservation.
            status(unsafe {
                oboro_hopper_resident_release(
                    self.raw.as_ptr(),
                    &mut slab.base,
                    slab.ticket.bytes() as usize,
                    (&mut slab.ticket as *mut HbmBudgetGuard).cast(),
                    account_change,
                )
            })
        };
        if let Some(retained) = slab.ticket.after_cleanup() {
            self.unconfirmed.push(retained);
        }
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}
