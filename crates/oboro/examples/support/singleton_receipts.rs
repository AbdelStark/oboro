use super::public_files::read_bounded;
use super::singleton_files::receipt_name;
use oboro::{public_bf16_model::SingletonReceipts, OboroError};
use std::{fs, io, path::PathBuf};

pub(super) struct ReceiptFiles {
    pub dir: PathBuf,
    pub tiles: usize,
    pub bytes: u64,
    pub cap: usize,
}

impl SingletonReceipts for ReceiptFiles {
    fn next_tile(&mut self, slot: u32, offset: u32) -> std::result::Result<Vec<u8>, OboroError> {
        let path = self.dir.join(receipt_name(slot, offset));
        let buf = read_bounded(&path, self.cap)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        self.tiles += 1;
        self.bytes += buf.len() as u64;
        Ok(buf)
    }
    fn finish(&mut self) -> std::result::Result<(), OboroError> {
        // Each required filename was opened in graph order. Reject surplus entries.
        let mut count = 0;
        for entry in fs::read_dir(&self.dir)? {
            if !entry?.file_type()?.is_file() || count == self.tiles {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unexpected singleton receipt entry",
                )
                .into());
            }
            count += 1;
        }
        if count != self.tiles {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incomplete singleton receipts",
            )
            .into());
        }
        Ok(())
    }
}
