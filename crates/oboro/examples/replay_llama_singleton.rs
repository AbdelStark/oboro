//! CPU-only replay of one public Llama 3.1 singleton against a trusted registry.
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/singleton_files.rs"]
mod singleton_files;

use oboro::core::{sha512, WireLimits};
use oboro::public_bf16_model::{ModelRegistry, SingletonReceipts, MAX_REGISTRY_BYTES};
use oboro::OboroError;
use public_files::read_bounded;
use singleton_files::{hex, read_embedding, receipt_name, words_sha512, Result};
use std::fs;
use std::io;
use std::path::PathBuf;

struct ReceiptFiles {
    dir: PathBuf,
    tiles: usize,
    bytes: u64,
    cap: usize,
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

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [dir, expected, token, claimed] = args.as_slice() else {
        return Err("expected public directory, trusted registry SHA-512, input token and claimed output token".into());
    };
    let dir = PathBuf::from(dir);
    let registry_bytes = read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?;
    let digest = sha512(&registry_bytes);
    if hex(&digest) != *expected {
        return Err("registry differs from the independently pinned SHA-512".into());
    }
    let registry = ModelRegistry::decode(&registry_bytes, digest)?;
    let (row, path) = read_embedding(&dir)?;
    let limits = WireLimits::default();
    let mut files = ReceiptFiles {
        dir: dir.join("receipts"),
        tiles: 0,
        bytes: 0,
        cap: limits.max_obp_bytes,
    };
    let token: u32 = token.parse()?;
    let result = registry.verify(token, claimed.parse()?, &row, &path, &mut files, &limits)?;
    println!(
        r#"{{"schema_version":1,"kind":"verified_public_llama31_bf16_singleton","registry_sha512":"{expected}","input_token":{token},"token_id":{},"blocks":{},"projections":225,"tiles":{},"receipt_bytes":{},"logits":{},"logits_sha512":"{}","interactive_soundness_bits":{},"verified":true}}"#,
        result.token_id,
        result.blocks.len(),
        files.tiles,
        files.bytes,
        result.logits.len(),
        hex(&words_sha512(&result.logits)),
        registry.interactive_bits()
    );
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{os::unix::fs::symlink, process::Command};

    #[test]
    fn bounded_public_artifacts_reject_links_pipes_and_excess_bytes() {
        let dir =
            std::env::temp_dir().join(format!("oboro-singleton-file-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let data = dir.join("public");
        fs::write(&data, b"abc").unwrap();
        assert_eq!(read_bounded(&data, 3).unwrap(), b"abc");
        assert!(read_bounded(&data, 2).is_err());
        let link = dir.join("link");
        symlink(&data, &link).unwrap();
        assert!(read_bounded(&link, 3).is_err());
        let pipe = dir.join("pipe");
        assert!(Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap()
            .success());
        assert!(read_bounded(&pipe, 3).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
