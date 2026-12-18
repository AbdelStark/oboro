use std::cell::RefCell;
use std::time::Instant;

struct Trace {
    origin: Instant,
    events: Vec<(u32, Instant, Instant, Instant)>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

/// Start a public tile on this coordinator, using a process-wide origin.
pub fn begin(origin: Instant) {
    TRACE.with(|trace| {
        trace.replace(Some(Trace {
            origin,
            events: Vec::with_capacity(256),
        }));
    });
}

/// Operation, request, acquisition and end of service in nanoseconds.
pub fn finish() -> Vec<[u64; 4]> {
    let Some(t) = TRACE.with(|trace| trace.take()) else {
        return Vec::new();
    };
    let elapsed = |now: Instant| now.duration_since(t.origin).as_nanos() as u64;
    t.events
        .into_iter()
        .map(|(op, request, locked, end)| {
            [
                u64::from(op),
                elapsed(request),
                elapsed(locked),
                elapsed(end),
            ]
        })
        .collect()
}

// Declare this after the lock guard so it records the end before unlock.
#[cfg(any(oboro_hopper_image, test))]
pub(crate) struct Held(u32, Instant, Instant);

#[cfg(any(oboro_hopper_image, test))]
pub(crate) fn held(code: u32, pending: Instant) -> Held {
    Held(code, pending, Instant::now())
}

#[cfg(any(oboro_hopper_image, test))]
impl Drop for Held {
    fn drop(&mut self) {
        let end = Instant::now();
        TRACE.with(|trace| {
            if let Some(t) = trace.borrow_mut().as_mut() {
                t.events.push((self.0, self.1, self.2, end));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, Mutex};

    #[test]
    fn separate_callers_account_for_wait_without_sharing_a_trace() {
        let handle = Mutex::new(());
        let overlap = Barrier::new(2);
        let origin = Instant::now();
        begin(origin);
        let pending = Instant::now();
        let other = std::thread::scope(|s| {
            let t = s.spawn(|| {
                begin(origin);
                {
                    let before = Instant::now();
                    let _driver = handle.lock().unwrap();
                    let _service = held(65, before);
                    overlap.wait();
                }
                finish()
            });
            overlap.wait();
            {
                let _driver = handle.lock().unwrap();
                let _service = held(6, pending);
            }
            t.join().unwrap()
        });
        let mine = finish();
        assert_eq!((mine.len(), other.len()), (1, 1));
        assert_eq!((mine[0][0], other[0][0]), (6, 65));
        let [_, a, b, c] = mine[0];
        let [_, x, y, z] = other[0];
        assert!(a <= x && x <= y && y <= z && z <= b && b <= c);
        drop(held(7, Instant::now()));
        assert!(finish().is_empty());
    }
}
