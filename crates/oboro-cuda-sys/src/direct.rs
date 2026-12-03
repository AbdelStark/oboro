//! Synchronous Rust boundary for a private batch of concurrent Linux direct reads.
use super::{CudaDevice, DeviceError};
use std::fs::File;

/// A direct file operation failed, or the CUDA device rejected the request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DirectReadError {
    /// A file, ring or completed read was unsuitable, incomplete or unavailable.
    Io,
    /// Device admission, execution or context management failed.
    Device(DeviceError),
}

impl From<DeviceError> for DirectReadError {
    fn from(error: DeviceError) -> Self {
        Self::Device(error)
    }
}

const PAGE: usize = 4096;
const MAX_REQUESTS: usize = 64;
const MAX_BLOCK: usize = 1024 * 1024;

fn payload_bytes(offsets: &[u64], block: usize, host_budget: usize) -> Result<usize, DeviceError> {
    if offsets.len() > MAX_REQUESTS
        || !(PAGE..=MAX_BLOCK).contains(&block)
        || block % PAGE != 0
        || offsets
            .iter()
            .any(|&off| off % PAGE as u64 != 0 || off > i64::MAX as u64 - block as u64)
    {
        return Err(DeviceError::Shape);
    }
    let bytes = offsets.len() * block;
    // Both the DMA bounce and the host result are live until all completions are checked.
    if bytes * 2 > host_budget {
        return Err(DeviceError::Allocation);
    }
    Ok(bytes)
}

impl CudaDevice {
    /// Open an independent O_DIRECT file description for the same regular file.
    /// This does not change the buffering mode or cursor of any existing handle.
    pub fn open_direct_file(&self, file: &File) -> Result<File, DirectReadError> {
        #[cfg(oboro_hopper_image)]
        {
            use std::os::fd::AsRawFd;
            use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
            let before = file.metadata().map_err(|_| DirectReadError::Io)?;
            if !before.is_file() {
                return Err(DeviceError::Shape.into());
            }
            let copy = File::options()
                .read(true)
                .custom_flags(super::driver::direct_flag(file.as_raw_fd())?)
                .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
                .map_err(|_| DirectReadError::Io)?;
            let after = copy.metadata().map_err(|_| DirectReadError::Io)?;
            if (before.dev(), before.ino()) != (after.dev(), after.ino()) {
                return Err(DirectReadError::Io);
            }
            Ok(copy)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = file;
            Err(DeviceError::Unavailable.into())
        }
    }

    /// Read up to 64 complete equally sized 4-KiB-aligned blocks. The caller's
    /// host payload budget covers the page-rounded pinned bounce and returned bytes. The OS
    /// additionally owns queue metadata. The file must have been opened O_DIRECT.
    pub fn read_direct_blocks(
        &self,
        file: &File,
        offsets: &[u64],
        block_bytes: usize,
        host_payload_budget: usize,
    ) -> Result<Vec<u8>, DirectReadError> {
        let bytes = payload_bytes(offsets, block_bytes, host_payload_budget)?;
        #[cfg(oboro_hopper_image)]
        {
            use std::os::fd::AsRawFd;
            if bytes == 0 {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            out.try_reserve_exact(bytes)
                .map_err(|_| DeviceError::Allocation)?;
            out.resize(bytes, 0);
            self.driver.read_direct(
                file.as_raw_fd(),
                offsets,
                block_bytes as u32,
                host_payload_budget,
                &mut out,
            )?;
            Ok(out)
        }
        #[cfg(not(oboro_hopper_image))]
        {
            let _ = (file, bytes);
            Err(DeviceError::Unavailable.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_read_validates_all_ranges_and_both_host_buffers() {
        assert_eq!(payload_bytes(&[8192, 0], 4096, 16384), Ok(8192));
        assert_eq!(
            payload_bytes(&[8192, 0], 4096, 16383),
            Err(DeviceError::Allocation)
        );
        for (off, block) in [(1, 4096), (0, 4097), (u64::MAX - 4095, 4096), (0, 0)] {
            assert_eq!(
                payload_bytes(&[off], block, usize::MAX),
                Err(DeviceError::Shape)
            );
        }
        assert_eq!(
            payload_bytes(&[0; 65], 4096, usize::MAX),
            Err(DeviceError::Shape)
        );
    }
}
