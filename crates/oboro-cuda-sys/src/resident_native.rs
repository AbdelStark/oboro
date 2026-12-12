//! Driver half of the checked resident descent. The slab table keeps cleanup
//! tied to the context even if a caller forgets a session. Different proofs
//! can interleave without borrowing each other's scratch or holding a lock
//! while the host absorbs a message.

use super::{
    account_change, status, valid_words, AccountChange, DeviceError, Driver, HbmBudgetGuard,
    Session,
};
use crate::resident_gkr::Op;
use oboro_core::{Ext16M31 as F, Redacted, M31};
use std::ffi::{c_int, c_void};

extern "C" {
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
}

pub(super) struct Slab {
    base: u64,
    n: u32,
    ticket: HbmBudgetGuard,
}

impl Slab {
    fn invoke(
        &mut self,
        raw: std::ptr::NonNull<c_void>,
        [layer, round]: [u32; 2],
        op: Op,
        queries: &[M31],
        input: &[F],
        out: &mut [[u32; 16]],
    ) -> Result<(), DeviceError> {
        // SAFETY: the session lock serializes this live handle and its matching
        // reservation. M31 is repr(transparent) over u32. F is repr(transparent)
        // over [QM31;4] with repr(C) pairs of CM31 and M31, in canonical limb
        // order. The shim verifies all lengths and consumes pointers within
        // the call. Untrusted downloads land in plain u32s until validated.
        let code = unsafe {
            oboro_hopper_gkr(
                raw.as_ptr(),
                &mut self.base,
                self.ticket.bytes() as usize,
                self.n,
                layer,
                round,
                op as u32,
                queries.as_ptr().cast(),
                queries.len(),
                input.as_ptr().cast(),
                input.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                (&mut self.ticket as *mut HbmBudgetGuard).cast(),
                account_change,
            )
        };
        status(code)?;
        if !valid_words(out.as_flattened()) {
            return Err(DeviceError::Launch);
        }
        Ok(())
    }
}

impl Driver {
    pub(crate) fn gkr_step<const N: usize>(
        &self,
        slot: &mut Option<usize>,
        [n, layer, round]: [u32; 3],
        op: Op,
        queries: &[M31],
        input: &[F],
    ) -> Result<[F; N], DeviceError> {
        let mut session = self.session.lock().map_err(|_| DeviceError::Launch)?;
        if session.failed {
            return Err(DeviceError::Launch);
        }
        if op == Op::Build {
            if slot.is_some() {
                return Err(DeviceError::Shape);
            }
            // 2N tree fields (including recycled eq and state), query words,
            // 27 control fields and nine cubic accumulators.
            let ticket = self.arena.reserve(132 * u64::from(n) + 36 * 64)?;
            let slabs = &mut session.gkr_slabs;
            let index = slabs
                .iter()
                .position(Option::is_none)
                .unwrap_or(slabs.len());
            if index == slabs.len() {
                slabs.try_reserve(1).map_err(|_| DeviceError::Allocation)?;
                slabs.push(None);
            }
            slabs[index] = Some(Slab { base: 0, n, ticket });
            *slot = Some(index);
        }
        let raw = session.raw;
        let slab = slot
            .and_then(|i| session.gkr_slabs.get_mut(i))
            .and_then(Option::as_mut)
            .filter(|s| s.n == n)
            .ok_or(DeviceError::Shape)?;
        let mut out = Redacted::new([[0u32; 16]; N]);
        let result = slab.invoke(
            raw,
            [layer, round],
            op,
            queries,
            input,
            out.expose_secret_mut(),
        );
        if let Err(e) = result {
            if e != DeviceError::Allocation {
                session.failed = true;
            }
            return Err(e);
        }
        Ok(out
            .expose_secret()
            .map(|limbs| F::from_m31_limbs(limbs.map(M31::new))))
    }

    pub(crate) fn release_gkr(&self, index: usize) -> Result<(), DeviceError> {
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        session.release_gkr_locked(index)
    }
}

impl Session {
    pub(super) fn release_gkr_locked(&mut self, index: usize) -> Result<(), DeviceError> {
        let Some(mut slab) = self.gkr_slabs[index].take() else {
            return Ok(());
        };
        // A failed allocation may leave the reserved slot without a device address.
        let result = if slab.base == 0 {
            Ok(())
        } else {
            slab.invoke(self.raw, [0, 0], Op::Release, &[], &[], &mut [])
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
