use super::{DeviceError, PRIME};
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
        name: *mut u8,
    ) -> c_int;
    fn oboro_hopper_close(handle: *mut c_void);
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
    ) -> c_int;
}

// Keep these discriminants aligned with enum kernel in driver.c.
#[repr(u32)]
enum Kernel {
    Gemv = 0,
    Dot = 1,
    Leaves = 2,
    Parents = 3,
    Circle = 4,
}

struct Session {
    raw: NonNull<c_void>,
    failed: bool,
}
// SAFETY: the C shim pops its private CUDA context before returning and pushes
// it on the calling thread for each operation. The Mutex prevents overlapping
// use. The driver library and module stay live for the lifetime of the handle.
unsafe impl Send for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: open transferred unique ownership, and no call can overlap Drop.
        unsafe { oboro_hopper_close(self.raw.as_ptr()) }
    }
}

pub(super) struct Driver(Mutex<Session>);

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
    pub(super) fn open(ordinal: u32) -> Result<(Self, u64, String), DeviceError> {
        super::verify_image(&IMAGE.0, HASH)?;
        let ordinal = c_int::try_from(ordinal).map_err(|_| DeviceError::Shape)?;
        let mut raw = std::ptr::null_mut();
        let mut total = 0;
        let mut name = [0u8; 256];
        // SAFETY: IMAGE is an intact, build-verified, static NVIDIA fatbin.
        // All out parameters are disjoint, initialized, and live throughout the call.
        status(unsafe {
            oboro_hopper_open(
                ordinal,
                IMAGE.0.as_ptr(),
                &mut raw,
                &mut total,
                name.as_mut_ptr(),
            )
        })?;
        let session = Session {
            raw: NonNull::new(raw).ok_or(DeviceError::Launch)?,
            failed: false,
        };
        let end = name
            .iter()
            .position(|&b| b == 0)
            .ok_or(DeviceError::Launch)?;
        let model = std::str::from_utf8(&name[..end]).map_err(|_| DeviceError::Launch)?;
        Ok((Self(Mutex::new(session)), total, model.to_owned()))
    }

    pub(super) fn gemv(
        &self,
        a: &[u32],
        b: &[i8],
        out: &mut [u32],
        k: u32,
        cols: u32,
        degree: u32,
    ) -> Result<(), DeviceError> {
        self.run(a, b, out, (Kernel::Gemv, [k, cols, degree], 0), valid_words)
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

    fn run<A, B, O: ZeroizeOnDrop>(
        &self,
        a: &[A],
        b: &[B],
        out: &mut [O],
        launch: (Kernel, [u32; 3], u64),
        valid: impl FnOnce(&[O]) -> bool,
    ) -> Result<(), DeviceError> {
        let (op, shape, first_index) = launch;
        let mut session = self.0.lock().map_err(|_| DeviceError::Launch)?;
        if session.failed {
            return Err(DeviceError::Launch);
        }
        // SAFETY: private callers have checked the shape and element types for
        // this kernel. Slice sizes describe all allocations exactly. cuMemcpy*
        // is synchronous here; the shim never retains the host pointers.
        let code = unsafe {
            oboro_hopper_run(
                session.raw.as_ptr(),
                op as u32,
                a.as_ptr().cast(),
                std::mem::size_of_val(a),
                b.as_ptr().cast(),
                std::mem::size_of_val(b),
                out.as_mut_ptr().cast(),
                std::mem::size_of_val(out),
                shape[0],
                shape[1],
                shape[2],
                first_index,
            )
        };
        let result = status(code).and_then(|_| {
            if valid(out) {
                Ok(())
            } else {
                Err(DeviceError::Launch)
            }
        });
        if let Err(error) = result {
            O::zeroize_slice(out);
            if error != DeviceError::Allocation {
                session.failed = true;
            }
        }
        result
    }
}

fn valid_words(words: &[u32]) -> bool {
    words.iter().all(|&x| x < PRIME)
}
