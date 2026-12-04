use crate::public_files::read_bounded;
use crate::singleton_files::Result;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

// Concurrent retries may publish identical data. A conflicting existing
// artifact always requires a fresh run directory.
pub(crate) fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        match fs::hard_link(&temporary, path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if read_bounded(path, bytes.len())? == bytes {
                    Ok(())
                } else {
                    Err("existing artifact has different content".into())
                }
            }
            Err(e) => Err(e.into()),
        }
    })();
    fs::remove_file(temporary)?;
    result
}
