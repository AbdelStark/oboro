use std::fs::File;
use std::io;
use std::io::Read;
use std::path::Path;

pub(super) fn open_bounded(path: &Path, cap: usize) -> io::Result<File> {
    // The verifier controls the directory while replaying its transferred artifacts.
    // Reject links and special files before opening an untrusted package entry.
    if !std::fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular artifact file",
        ));
    }
    let f = File::open(path)?;
    let metadata = f.metadata()?;
    if !metadata.is_file() || metadata.len() > cap as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds its byte budget",
        ));
    }
    Ok(f)
}

pub(super) fn read_bounded(path: &Path, cap: usize) -> io::Result<Vec<u8>> {
    let f = open_bounded(path, cap)?;
    let mut bytes = Vec::new();
    f.take(cap as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > cap {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file exceeds its byte budget",
        ));
    }
    Ok(bytes)
}
