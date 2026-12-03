//! Exclusive advisory locks for cooperating processes on a local Linux or macOS filesystem.
//!
//! Each contender opens the same persistent file independently. The kernel holds
//! the lock on that open file description until its last descriptor closes, including
//! when a process exits. Cloning a [`std::fs::File`] shares the existing lock.
//! Keep the directory entry in place while other processes can use it. Replacing
//! the file would let a later caller lock a different inode.
//!
//! ```
//! # #[cfg(any(target_os = "linux", target_os = "macos"))] {
//! use oboro_file_lock::lock_exclusive;
//! use std::{fs::OpenOptions, io::Write, path::Path};
//!
//! fn append_record(path: &Path, record: &[u8]) -> std::io::Result<()> {
//!     let mut journal = OpenOptions::new().append(true).open(path)?;
//!     lock_exclusive(&journal)?;
//!     journal.write_all(record)?;
//!     journal.sync_all()
//! }
//! # let path = std::env::temp_dir().join(format!("oboro-flock-doc-{}", std::process::id()));
//! # std::fs::File::create_new(&path)?;
//! # append_record(&path, b"example record\n")?;
//! # assert_eq!(std::fs::read(&path)?, b"example record\n");
//! # std::fs::remove_file(path)?;
//! # }
//! # Ok::<(), std::io::Error>(())
//! ```
#![deny(unsafe_op_in_unsafe_fn)]
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{ffi::c_int, fs::File, io, os::fd::AsRawFd};

// Linux uapi/asm-generic/fcntl.h and Darwin sys/fcntl.h define LOCK_EX = 2.
const LOCK_EX: c_int = 2;

extern "C" {
    fn flock(fd: c_int, operation: c_int) -> c_int;
}

/// Waits for exclusive access to this file, retrying an interrupted system call.
///
/// The borrower retains ownership of the file. The kernel releases the lock
/// when all descriptors for this open file description have closed.
pub fn lock_exclusive(file: &File) -> io::Result<()> {
    apply_lock(file, LOCK_EX)
}

fn apply_lock(file: &File, operation: c_int) -> io::Result<()> {
    loop {
        // SAFETY: the borrow keeps the descriptor open throughout the call.
        // Both supported ABIs take two C ints and return a C int.
        if unsafe { flock(file.as_raw_fd(), operation) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests;
