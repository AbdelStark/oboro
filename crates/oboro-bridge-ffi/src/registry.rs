//! Handles identify sessions within one loaded library instance. The registry
//! owns the sessions through destruction. Foreign values never serve as addresses.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use oboro::ErrorCode;

use super::{backend::Session, SessionHandle};

const MAX_LIVE_SESSIONS: usize = 64;
type Slot = Arc<Mutex<Option<Session>>>;

#[derive(Default)]
struct Table {
    last_id: SessionHandle,
    pending: usize,
    sessions: HashMap<SessionHandle, Slot>,
}

#[derive(Default)]
pub(super) struct Registry(Mutex<Table>);

pub(super) fn sessions() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(Registry::default)
}

// Charge concurrent model registrations before doing their expensive work.
// A failed or panicking initializer also releases its reservation.
struct Reservation<'a> {
    registry: &'a Registry,
    pending: bool,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.pending {
            if let Ok(mut table) = self.registry.lock() {
                table.pending -= 1;
            }
        }
    }
}

impl Registry {
    fn lock(&self) -> Result<MutexGuard<'_, Table>, ErrorCode> {
        self.0.lock().map_err(|_| ErrorCode::FFI_005)
    }

    fn reserve(&self) -> Result<Reservation<'_>, ErrorCode> {
        let mut table = self.lock()?;
        if table.pending + table.sessions.len() >= MAX_LIVE_SESSIONS
            || table.last_id == SessionHandle::MAX
        {
            return Err(ErrorCode::FFI_006);
        }
        table.pending += 1;
        Ok(Reservation {
            registry: self,
            pending: true,
        })
    }

    pub(super) fn create(
        &self,
        make: impl FnOnce() -> Result<Session, ErrorCode>,
    ) -> Result<SessionHandle, ErrorCode> {
        let mut reservation = self.reserve()?;
        let session = Arc::new(Mutex::new(Some(make()?)));
        let mut table = self.lock()?;
        let id = table.last_id.checked_add(1).ok_or(ErrorCode::FFI_006)?;
        table
            .sessions
            .try_reserve(1)
            .map_err(|_| ErrorCode::FFI_006)?;
        table.sessions.insert(id, session);
        table.last_id = id;
        table.pending -= 1;
        reservation.pending = false;
        Ok(id)
    }

    fn lookup(&self, id: SessionHandle) -> Result<Slot, ErrorCode> {
        self.lock()?
            .sessions
            .get(&id)
            .cloned()
            .ok_or(ErrorCode::FFI_002)
    }

    pub(super) fn with<T>(
        &self,
        id: SessionHandle,
        work: impl FnOnce(&mut Session) -> Result<T, ErrorCode>,
    ) -> Result<T, ErrorCode> {
        let slot = self.lookup(id)?;
        let mut state = match slot.lock() {
            Ok(state) => state,
            Err(poisoned) if poisoned.get_ref().is_none() => return Err(ErrorCode::FFI_002),
            Err(_) => return Err(ErrorCode::FFI_005),
        };
        work(state.as_mut().ok_or(ErrorCode::FFI_002)?)
    }

    pub(super) fn free(&self, id: SessionHandle) -> Result<(), ErrorCode> {
        let slot = self.lookup(id)?;
        // A panic disables operations on this session, but free still releases
        // its memory. Operations already waiting on this lock see None.
        let mut state = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        drop(state.take().ok_or(ErrorCode::FFI_002)?);
        self.lock()?.sessions.remove(&id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_initializers_release_capacity_and_ids_never_wrap() {
        let registry = Registry::default();
        let held: Vec<_> = (0..MAX_LIVE_SESSIONS - 1)
            .map(|_| registry.reserve().unwrap())
            .collect();
        assert_eq!(
            registry.create(|| Err(ErrorCode::PRVR_004)),
            Err(ErrorCode::PRVR_004)
        );
        let code = crate::boundary(|| {
            registry
                .create(|| panic!("injected initializer panic"))
                .map(|_| ())
        });
        assert_eq!(code, ErrorCode::FFI_005.numeric_code() as i32);
        let id = registry
            .create(|| Session::new(&[1; 512], &[1; 32], &[1; 64]))
            .unwrap();
        assert_eq!(
            registry.create(|| panic!("over capacity")),
            Err(ErrorCode::FFI_006)
        );
        registry.free(id).unwrap();
        assert!(registry.reserve().is_ok());
        drop(held);

        registry.lock().unwrap().last_id = SessionHandle::MAX;
        assert_eq!(
            registry.create(|| panic!("handle space exhausted")),
            Err(ErrorCode::FFI_006)
        );
    }
}
