//! Seekable source for the receiver's canonical USTAR parts. The adapter checks
//! every header, padding and trailer. Its private index supplies names and lengths,
//! never filenames to open, verdicts, trusted pins, or prover-selected offsets.
use super::{block::ReplyResult, check_directory, public_files, singleton_files, Result};
use oboro::core::WireLimits;
use oboro::public_bf16_model::{ModelRegistry, ReplyRequest, SingletonReceipts};
use oboro::OboroError;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// Claims bytes read, shared by sources on any thread.
type ReadBytes = AtomicU64;

const TILES: usize = 336;
const ROW_BYTES: usize = 20;

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid USTAR member index or extent",
    )
}

struct Part {
    file: Mutex<File>,
    members: BTreeMap<String, (u64, usize)>,
}

impl Part {
    fn open(indices: &Path, proof: &Path, stem: &str, count: usize) -> io::Result<Self> {
        let bytes =
            public_files::read_bounded(&indices.join(format!("{stem}.idx")), count * ROW_BYTES)?;
        let mut file = public_files::open_bounded(
            &proof.join(format!("{stem}.tar")),
            usize::try_from(64u64 << 30).unwrap_or(usize::MAX),
        )?;
        let length = file.metadata()?.len();
        let mut members = BTreeMap::<String, (u64, usize)>::new();
        let mut offset = 0u64;
        if bytes.len() != count * ROW_BYTES {
            return Err(invalid());
        }
        for row in bytes.chunks_exact(ROW_BYTES) {
            let end = row[..16].iter().position(|&b| b == 0).ok_or_else(invalid)?;
            let name = std::str::from_utf8(&row[..end]).map_err(|_| invalid())?;
            let size = u32::from_le_bytes(row[16..].try_into().expect("fixed size field")) as usize;
            if end == 0 || row[end..16].iter().any(|&b| b != 0) || !(1..=32 << 20).contains(&size) {
                return Err(invalid());
            }
            // Cross-check each private index entry against the public archive. Its
            // previous checked member determines this header's offset.
            file.seek(SeekFrom::Start(offset))?;
            let mut header = [0; 512];
            file.read_exact(&mut header)?;
            let octal_size = format!("{size:011o}\0");
            if header[..end] != row[..end]
                || header[end..100].iter().any(|&b| b != 0)
                || header[124..136] != *octal_size.as_bytes()
                || header[156] != b'0'
            {
                return Err(invalid());
            }
            offset += 512;
            // Members stand in the order their issuers finished. A name occurs once.
            if members.insert(name.to_owned(), (offset, size)).is_some() {
                return Err(invalid());
            }
            offset += (size as u64).next_multiple_of(512);
            if offset > length {
                return Err(invalid());
            }
        }
        if (offset + 1024).next_multiple_of(10240) != length {
            return Err(invalid());
        }
        Ok(Self {
            file: Mutex::new(file),
            members,
        })
    }

    fn extent(&self, name: &str, cap: usize) -> io::Result<(u64, usize)> {
        self.members
            .get(name)
            .copied()
            .filter(|&(_, len)| len <= cap)
            .ok_or_else(invalid)
    }

    fn windowed(&self, cap: usize) -> io::Result<bool> {
        let (start, size) = self.extent(&singleton_files::receipt_name(0, 0), cap)?;
        if size < 5 {
            return Err(invalid());
        }
        let mut file = self.file.lock().expect("archive reader");
        file.seek(SeekFrom::Start(start))?;
        let mut prefix = [0; 5];
        file.read_exact(&mut prefix)?;
        match &prefix {
            b"OBRS\x06" => Ok(true),
            b"OBPO\x04" | b"OBPO\x05" => Ok(false),
            _ => Err(invalid()),
        }
    }

    fn read(&self, name: &str, cap: usize) -> io::Result<Vec<u8>> {
        let (start, size) = self.extent(name, cap)?;
        let mut file = self.file.lock().expect("archive reader");
        file.seek(SeekFrom::Start(start))?;
        let mut bytes = vec![0; size];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

struct Source<'a> {
    part: &'a Part,
    cap: usize,
    tiles: usize,
    read: &'a ReadBytes,
}

impl<'a> Source<'a> {
    fn new(part: &'a Part, cap: usize, read: &'a ReadBytes) -> Self {
        Self {
            part,
            cap,
            read,
            tiles: 0,
        }
    }
}

impl SingletonReceipts for Source<'_> {
    fn next_tile(&mut self, slot: u32, offset: u32) -> std::result::Result<Vec<u8>, OboroError> {
        self.next_bounded_tile(slot, offset, self.cap)
    }

    fn next_bounded_tile(
        &mut self,
        slot: u32,
        offset: u32,
        cap: usize,
    ) -> std::result::Result<Vec<u8>, OboroError> {
        let buf = self.part.read(
            &singleton_files::receipt_name(slot, offset),
            cap.min(self.cap),
        )?;
        self.read.fetch_add(buf.len() as u64, Relaxed);
        self.tiles += 1;
        Ok(buf)
    }

    fn finish(&mut self) -> std::result::Result<(), OboroError> {
        if self.tiles != TILES {
            return Err(invalid().into());
        }
        Ok(())
    }
}

/// Verify the replies of one session from their archives. A single reply keeps
/// its `group-GG.tar` parts beside `openings.tar`. Several replies keep theirs in
/// one `BB` folder each, and `indices` mirrors that layout.
pub(super) fn verify(
    indices: &Path,
    proof: &Path,
    registry: &ModelRegistry,
    requests: &[ReplyRequest],
    catalog: Option<&([u8; 64], Vec<u8>)>,
) -> Result<ReplyResult> {
    let folders: Vec<_> = match requests.len() {
        1 => vec![String::new()],
        n => (0..n).map(|b| format!("{b:02}")).collect(),
    };
    let stems: Vec<Vec<String>> = requests
        .iter()
        .map(|r| (0..r.groups()).map(|g| format!("group-{g:02}")).collect())
        .collect();
    let files: Vec<Vec<String>> = stems
        .iter()
        .map(|s| s.iter().map(|stem| format!("{stem}.tar")).collect())
        .collect();
    fn listed(names: &[String], dirs: bool) -> impl Iterator<Item = (&str, bool)> {
        names.iter().map(move |n| (n.as_str(), dirs))
    }
    let mut top = vec![("openings.tar", false)];
    if requests.len() == 1 {
        top.extend(listed(&files[0], false));
    } else {
        top.extend(listed(&folders, true));
        for (folder, files) in folders.iter().zip(&files) {
            let entries: Vec<_> = listed(files, false).collect();
            check_directory(&proof.join(folder), &entries)?;
        }
    }
    check_directory(proof, &top)?;
    let shape = oboro::llama3_1_8b();
    let mut embeddings = Vec::with_capacity(requests.len());
    let mut groups = Vec::with_capacity(requests.len());
    for ((request, folder), stems) in requests.iter().zip(&folders).zip(&stems) {
        let total = request.inputs().len();
        let mut rows = Vec::with_capacity(total);
        let mut parts = Vec::with_capacity(stems.len());
        for (g, stem) in stems.iter().enumerate() {
            let n = (total - 32 * g).min(32);
            let part = Part::open(&indices.join(folder), &proof.join(folder), stem, TILES + n)?;
            for p in 0..n {
                let buf = part.read(&format!("emb-{p}.bin"), 16 << 10)?;
                rows.push(singleton_files::decode_embedding(
                    &buf,
                    shape.d_model,
                    shape.vocab_size,
                )?);
            }
            parts.push(part);
        }
        embeddings.push(rows);
        groups.push(parts);
    }
    let limits = WireLimits::default();
    let cap = limits.max_obp_bytes.min(32 << 20);
    let part = Part::open(indices, proof, "openings", TILES)?;
    let opening_read = ReadBytes::default();
    let mut openings = Source::new(&part, cap, &opening_read);
    let read = ReadBytes::default();
    let replies: Vec<_> = requests
        .iter()
        .zip(&embeddings)
        .map(|(request, rows)| (request, rows.as_slice()))
        .collect();
    let open = |b: usize, g: usize| Ok(Source::new(&groups[b][g], cap, &read));
    let (checked, interactive_bits) = if let Some((pin, bytes)) = catalog {
        registry.verify_indexed_session(&replies, pin, bytes, open, &mut openings, &limits)?
    } else if part.windowed(cap)? {
        let (checked, budget) =
            registry.verify_windowed_session(&replies, open, &mut openings, &limits)?;
        (checked, budget.interactive_bits())
    } else {
        let bits = registry.session_interactive_bits(&requests.iter().collect::<Vec<_>>())?;
        (
            registry.verify_session(&replies, open, &mut openings, &limits)?,
            bits,
        )
    };
    Ok(ReplyResult {
        interactive_bits,
        checked,
        tiles: openings.tiles,
        opening_bytes: openings.read.load(Relaxed),
        claims_bytes: read.into_inner(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn member_sizes_bound_reads_and_indexes_must_agree_with_the_archive() {
        let path = std::env::temp_dir().join(format!("oboro-ustar-index-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        let indices = path.join("part.idx");
        let archive = path.join("part.tar");
        let mut tar = vec![0u8; 10240];
        let mut records = Vec::new();
        // Issuance order, not name order.
        for (i, (name, payload)) in [
            ("emb-0.bin", [5, 0, 7, 0].as_slice()),
            ("000-000000.obpr", b"claims"),
        ]
        .into_iter()
        .enumerate()
        {
            let at = i * 1024;
            tar[at..at + name.len()].copy_from_slice(name.as_bytes());
            tar[at + 124..at + 136].copy_from_slice(format!("{:011o}\0", payload.len()).as_bytes());
            tar[at + 156] = b'0';
            tar[at + 512..at + 512 + payload.len()].copy_from_slice(payload);
            let mut field = [0; 16];
            field[..name.len()].copy_from_slice(name.as_bytes());
            records.extend_from_slice(&field);
            records.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        }
        fs::write(&archive, &tar).unwrap();
        fs::write(&indices, &records).unwrap();
        let open = || Part::open(&path, &path, "part", 2);
        let part = open().unwrap();
        let read = ReadBytes::default();
        let mut source = Source::new(&part, 6, &read);
        assert_eq!(part.read("emb-0.bin", 4).unwrap(), [5, 0, 7, 0]);
        assert!(part.read("emb-0.bin", 3).is_err());
        assert!(source.next_bounded_tile(0, 0, 5).is_err());
        assert_eq!(source.next_tile(0, 0).unwrap(), b"claims");
        assert!(source.next_tile(0, 1).is_err());
        assert!(part.read("000-000000.obpr", 5).is_err());
        assert_eq!(read.load(Relaxed), 6);
        assert!(source.finish().is_err());
        assert!(part.windowed(6).is_err());
        drop(part);
        for (prefix, windowed) in [
            (b"OBRS\x06", true),
            (b"OBPO\x04", false),
            (b"OBPO\x05", false),
        ] {
            let mut changed = tar.clone();
            changed[1536..1541].copy_from_slice(prefix);
            fs::write(&archive, changed).unwrap();
            let part = open().unwrap();
            assert_eq!(part.windowed(6).unwrap(), windowed);
            assert!(part.windowed(5).is_err());
        }
        fs::write(&archive, &tar).unwrap();

        for (at, change) in [(0, b'1'), (15, b'!'), (16, 0), (16, 7), (19, 255)] {
            let mut changed = records.clone();
            changed[at] = change;
            fs::write(&indices, changed).unwrap();
            assert!(open().is_err());
        }
        fs::write(&indices, &records[..records.len() - 1]).unwrap();
        assert!(open().is_err());
        fs::write(&indices, [records.as_slice(), &[0]].concat()).unwrap();
        assert!(open().is_err());
        fs::write(&indices, &records).unwrap();
        fs::write(&archive, &tar[..1024]).unwrap();
        assert!(open().is_err());
        // The same name twice, each time with a matching header.
        let mut repeated = tar.clone();
        repeated.copy_within(..1024, 1024);
        fs::write(&archive, &repeated).unwrap();
        fs::write(&indices, [&records[..20], &records[..20]].concat()).unwrap();
        assert!(open().is_err());
        fs::write(&indices, &records).unwrap();
        tar[156] = b'2';
        fs::write(&archive, &tar).unwrap();
        assert!(open().is_err());
        fs::remove_dir_all(path).unwrap();
    }
}
