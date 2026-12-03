use super::{status, DeviceError, Driver};
use crate::DirectReadError;
use oboro_core::ZeroizeOnDrop;
use std::ffi::{c_int, c_void};

extern "C" {
    fn oboro_hopper_read_direct(
        handle: *mut c_void,
        fd: c_int,
        offsets: *const u64,
        count: u32,
        block_bytes: u32,
        host_budget: usize,
        out: *mut u8,
    ) -> c_int;
    fn oboro_odirect_flag() -> c_int;
    fn oboro_fd_readable(fd: c_int) -> c_int;
}

pub(in crate::driver) fn flag(fd: c_int) -> Result<c_int, DirectReadError> {
    // SAFETY: returns the platform O_DIRECT constant.
    if unsafe { oboro_fd_readable(fd) } == 1 {
        Ok(unsafe { oboro_odirect_flag() })
    } else {
        Err(DirectReadError::Io)
    }
}
impl Driver {
    pub(crate) fn read_direct(
        &self,
        fd: c_int,
        offsets: &[u64],
        block_bytes: u32,
        host_budget: usize,
        out: &mut [u8],
    ) -> Result<(), DirectReadError> {
        let mut session = self.session.lock().map_err(|_| DeviceError::Launch)?;
        if session.failed {
            return Err(DeviceError::Launch.into());
        }
        // SAFETY: all offsets and the exact output length were checked upstream;
        // kernel I/O targets a private mapping, and the C shim does not retain these slices.
        let code = unsafe {
            oboro_hopper_read_direct(
                session.raw.as_ptr(),
                fd,
                offsets.as_ptr(),
                offsets.len() as u32,
                block_bytes,
                host_budget,
                out.as_mut_ptr(),
            )
        };
        let res = if code == 7 {
            Err(DirectReadError::Io) // DIRECT_IO in the native bridge
        } else {
            status(code).map_err(DirectReadError::from)
        };
        if let Err(e) = res {
            u8::zeroize_slice(out);
            if !matches!(
                e,
                DirectReadError::Io | DirectReadError::Device(DeviceError::Allocation)
            ) {
                session.failed = true;
            }
        }
        res
    }
}

#[cfg(test)]
mod tests {
    extern "C" {
        fn oboro_direct_mapping_bytes(bytes: usize, page: usize, budget: usize) -> usize;
    }

    #[test]
    fn direct_host_pages_charge_rounded_bounce_and_result() {
        // SAFETY: this native sizing function uses only its three integer arguments.
        let mapping =
            |bytes, page, budget| unsafe { oboro_direct_mapping_bytes(bytes, page, budget) };
        assert_eq!(mapping(4096, 65536, 69632), 65536);
        assert_eq!(mapping(4096, 65536, 69631), 0);
        assert_eq!(mapping(4096, 4096, 8192), 4096);
        assert_eq!(mapping(65536, 65536, 131072), 65536);
        assert_eq!(mapping(usize::MAX, 65536, usize::MAX), 0);
        assert_eq!(mapping(4096, 0, usize::MAX), 0);
    }
}
