//! Process-local accounting for explicit device-buffer payloads.
use crate::{DeviceError, MAX_HBM_BYTES};
use std::sync::{Arc, Mutex};

/// One atomic snapshot. Reservations include bytes admitted before native allocation.
/// Live bytes count successful native allocations until confirmed reclamation.
/// Unconfirmed bytes are the subset still charged after an unsuccessful free.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HbmUsage {
    pub cap_bytes: u64,
    pub reserved_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub unconfirmed_bytes: u64,
}

/// Concurrent admission for CUDA payload allocations. Clones share counters.
/// Driver contexts, kernel code, allocator overhead and other processes require
/// separate device telemetry. Obtain the actual device arena from `CudaDevice`.
#[derive(Clone, Debug)]
pub struct HbmArena {
    cap: u64,
    state: Arc<Mutex<HbmUsage>>,
}

impl HbmArena {
    /// Independent arena for a device capacity or an allocation-planning fixture.
    pub fn new(device_total_bytes: u64) -> Self {
        let cap = MAX_HBM_BYTES.min(device_total_bytes / 5 * 2 + device_total_bytes % 5 * 2 / 5);
        Self {
            cap,
            state: Arc::new(Mutex::new(HbmUsage {
                cap_bytes: cap,
                ..HbmUsage::default()
            })),
        }
    }

    pub fn cap_bytes(&self) -> u64 {
        self.cap
    }

    pub fn usage(&self) -> HbmUsage {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Admit the whole requested allocation set atomically. Dropping the guard
    /// returns its reservation. An unsuccessful admission leaves counters intact.
    pub fn reserve(&self, bytes: u64) -> Result<HbmBudgetGuard, DeviceError> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let requested = state.reserved_bytes.saturating_add(bytes);
        if requested > self.cap {
            return Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: requested,
                limit_bytes: self.cap,
            });
        }
        state.reserved_bytes = requested;
        state.peak_reserved_bytes = state.peak_reserved_bytes.max(requested);
        Ok(HbmBudgetGuard {
            arena: self.clone(),
            reserved: bytes,
            live: 0,
        })
    }

    // PCI domain:bus:device.function identifies the underlying physical device
    // independently of the calling handle's CUDA-visible ordinal. Distinct MIG
    // slices at the same address may report different capacities; reject an
    // inconsistent view instead of treating it as another full-device budget.
    #[cfg(any(oboro_hopper_image, test))]
    pub(crate) fn for_device(pci: [u8; 32], total: u64) -> Result<Self, DeviceError> {
        use std::{collections::HashMap, sync::OnceLock};
        type Registry = HashMap<[u8; 32], (u64, HbmArena)>;
        static ARENAS: OnceLock<Mutex<Registry>> = OnceLock::new();
        let mut devices = ARENAS
            .get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (capacity, arena) = devices
            .entry(pci)
            .or_insert_with(|| (total, Self::new(total)));
        if *capacity != total {
            return Err(DeviceError::Unavailable);
        }
        Ok(arena.clone())
    }
}

/// An exclusively owned reservation. Guards hold no device pointer. The native
/// adapter attaches each CUDA allocation and free to the guard for its call.
#[must_use = "dropping the guard releases the reservation"]
#[derive(Debug)]
pub struct HbmBudgetGuard {
    arena: HbmArena,
    reserved: u64,
    live: u64,
}

impl HbmBudgetGuard {
    /// Size of this guard's outstanding reservation in bytes.
    pub fn bytes(&self) -> u64 {
        self.reserved
    }

    // Serialize only actual allocations/frees, including their return codes, to
    // give overlapping contexts an exact common order for the payload high water.
    #[cfg(any(oboro_hopper_image, test))]
    pub(crate) fn native_change(
        &mut self,
        bytes: u64,
        free: bool,
        action: impl FnOnce() -> i32,
    ) -> i32 {
        let mut state = self.arena.state.lock().unwrap_or_else(|e| e.into_inner());
        // A shape disagreement with the native adapter must never reach CUDA or
        // create a live allocation outside the admitted reservation.
        let available = if free {
            self.live
        } else {
            self.reserved - self.live
        };
        if bytes > available {
            return 1; // CUDA_ERROR_INVALID_VALUE
        }
        let result = action();
        if result == 0 {
            if free {
                self.live -= bytes;
                state.live_bytes -= bytes;
            } else {
                self.live += bytes;
                state.live_bytes += bytes;
                state.peak_live_bytes = state.peak_live_bytes.max(state.live_bytes);
            }
        }
        result
    }

    // Any remaining live bytes had an unconfirmed cuMemFree. Keep exactly
    // that part charged while the retired context is still open.
    #[cfg(any(oboro_hopper_image, test))]
    pub(crate) fn after_cleanup(mut self) -> Option<Self> {
        if self.live == 0 {
            return None;
        }
        {
            let mut state = self.arena.state.lock().unwrap_or_else(|e| e.into_inner());
            state.reserved_bytes -= self.reserved - self.live;
            state.unconfirmed_bytes += self.live;
            self.reserved = self.live;
        }
        Some(self)
    }

    // Context destruction can reclaim payloads left behind by a failed free.
    // On an uncertain destroy, leave the bytes charged in the process registry.
    #[cfg(any(oboro_hopper_image, test))]
    pub(crate) fn destroy_context(mut self, destroy: impl FnOnce() -> bool) {
        let mut state = self.arena.state.lock().unwrap_or_else(|e| e.into_inner());
        if destroy() {
            state.unconfirmed_bytes -= self.live;
            state.live_bytes -= self.live;
            state.reserved_bytes -= self.reserved;
        }
        self.live = 0;
        self.reserved = 0;
    }
}

impl Drop for HbmBudgetGuard {
    fn drop(&mut self) {
        let mut state = self.arena.state.lock().unwrap_or_else(|e| e.into_inner());
        // If a native path unwinds with live allocations, keep those bytes
        // charged rather than promising reclamation that did not take place.
        state.reserved_bytes -= self.reserved - self.live;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_exact_groups_and_smaller_devices() {
        let arena = HbmArena::new(80_000_000_000);
        assert_eq!(arena.cap_bytes(), 32_000_000_000);
        assert_eq!(HbmArena::new(17).cap_bytes(), 6);
        assert_eq!(HbmArena::new(u64::MAX).cap_bytes(), 32_000_000_000);
        // Static non-KV floor + 1.25 GiB per group, + 0.3125 GiB asynchronous buffer.
        const GROUP: u64 = 1_342_177_280;
        let base = arena.reserve(11_577_501_850).unwrap();
        let group = arena.reserve(GROUP).unwrap();
        let bounce = arena.reserve(335_544_320).unwrap();
        assert_eq!(arena.usage().reserved_bytes, 13_255_223_450);
        drop(bounce);
        let rest = arena.reserve(14 * GROUP).unwrap();
        assert_eq!(arena.usage().reserved_bytes, 31_710_161_050);
        assert!(matches!(
            arena.reserve(GROUP),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: 33_052_338_330,
                limit_bytes: 32_000_000_000
            })
        ));
        assert!(arena.reserve(335_544_320).is_err());
        drop((base, group, rest));
        assert_eq!(arena.usage().reserved_bytes, 0);
        assert_eq!(arena.usage().peak_reserved_bytes, 31_710_161_050);
        // External/planned reservations never pretend native memory was allocated.
        assert_eq!(arena.usage().peak_live_bytes, 0);
        assert_eq!(
            arena.reserve(32_000_000_000).unwrap().bytes(),
            32_000_000_000
        );
    }

    #[test]
    fn physical_device_handles_share_atomic_admission_and_live_high_water() {
        use std::{sync::Barrier, thread};
        const ID: [u8; 32] = [1; 32];
        let arena = HbmArena::for_device(ID, 1_000).unwrap();
        assert!(HbmArena::for_device(ID, 999).is_err());
        let admitted = Barrier::new(10);
        let allocated = Barrier::new(10);
        thread::scope(|scope| {
            for _ in 0..10 {
                scope.spawn(|| {
                    let same = HbmArena::for_device(ID, 1_000).unwrap();
                    let mut guard = same.reserve(100);
                    admitted.wait();
                    if let Ok(guard) = &mut guard {
                        assert_eq!(guard.native_change(60, false, || 0), 0);
                    }
                    allocated.wait();
                    if let Ok(mut guard) = guard {
                        guard.native_change(60, true, || 0);
                        assert!(guard.after_cleanup().is_none());
                    }
                });
            }
        });
        let usage = arena.usage();
        assert_eq!(
            (usage.peak_reserved_bytes, usage.peak_live_bytes),
            (400, 240)
        );
        assert_eq!((usage.reserved_bytes, usage.live_bytes), (0, 0));
        assert_eq!(
            HbmArena::for_device([2; 32], 1_000)
                .unwrap()
                .usage()
                .peak_reserved_bytes,
            0
        );
    }

    #[cfg(oboro_hopper_image)]
    #[test]
    #[ignore = "requires an explicitly built Hopper image and an H100"]
    fn hopper_handles_share_actual_payload_and_reject_before_allocation() {
        let first = crate::CudaDevice::open(0).unwrap();
        let second = crate::CudaDevice::open(0).unwrap();
        let arena = first.hbm_arena();
        let cap = arena.cap_bytes();
        let guard = arena.reserve(cap - 19).unwrap();
        assert_eq!(
            second.dot_m31(&[3, 5], &[7, 11]),
            Err(DeviceError::HbmBudgetExceeded {
                requested_bytes: cap + 1,
                limit_bytes: cap,
            })
        );
        assert_eq!(arena.usage().peak_live_bytes, 0);
        drop(guard);
        let guard = arena.reserve(cap - 20).unwrap();
        assert_eq!(second.dot_m31(&[3, 5], &[7, 11]), Ok(76));
        let u = second.hbm_arena().usage();
        assert_eq!(
            (u.cap_bytes, u.peak_reserved_bytes, u.peak_live_bytes),
            (cap, cap, 20)
        );
        assert_eq!(
            (u.reserved_bytes, u.live_bytes, u.unconfirmed_bytes),
            (cap - 20, 0, 0)
        );
        drop(guard);
        assert_eq!(arena.usage().reserved_bytes, 0);
    }

    #[test]
    fn partial_allocation_failure_and_unconfirmed_free_or_destroy() {
        for confirmed_destroy in [false, true] {
            let arena = HbmArena::new(100);
            let mut guard = arena.reserve(40).unwrap();
            assert_ne!(
                guard.native_change(41, false, || panic!("over-budget allocation executed")),
                0
            );
            assert_ne!(
                guard.native_change(1, true, || panic!("invalid free executed")),
                0
            );
            assert_eq!(guard.native_change(12, false, || 0), 0);
            assert_eq!(guard.native_change(16, false, || 0), 0);
            // Third allocation fails; none of those twelve bytes were ever live.
            assert_ne!(guard.native_change(12, false, || 2), 0);
            assert_eq!(guard.native_change(12, true, || 0), 0);
            assert_ne!(guard.native_change(16, true, || 1), 0);
            let retained = guard.after_cleanup().unwrap();
            let u = arena.usage();
            assert_eq!(
                (
                    u.live_bytes,
                    u.reserved_bytes,
                    u.unconfirmed_bytes,
                    u.peak_live_bytes
                ),
                (16, 16, 16, 28)
            );
            assert!(arena.reserve(25).is_err());
            retained.destroy_context(|| confirmed_destroy);
            let u = arena.usage();
            let charged = if confirmed_destroy { 0 } else { 16 };
            assert_eq!(
                (u.reserved_bytes, u.live_bytes, u.unconfirmed_bytes),
                (charged, charged, charged)
            );
            assert_eq!((u.peak_reserved_bytes, u.peak_live_bytes), (40, 28));
        }
    }
}
