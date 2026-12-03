use super::*;
use oboro_core::{sha512, ArithmeticProfile, ErrorCode, OboroErrorCode, RegimeFlags};
use oboro_pcs::wire::manifest::{CodewordShardMap, ObmCertificate, ObmDecodeMode, StorageRegime};
use oboro_pcs::wire::SingleMatrixCertificate;
use std::io::{self, Cursor};

fn entry(id: u32, offset: u64, len: u64, checksum: [u8; 64]) -> CodewordShardEntry {
    CodewordShardEntry {
        shard_id: id,
        source_id_start: id,
        source_id_end: id,
        byte_offset: offset,
        byte_len: len,
        sha512_checksum: checksum,
        uri: format!("file:host/shard-{id}"),
    }
}

#[test]
fn check_two_ranges_from_a_full_section_2_manifest() {
    let mut manifest = SingleMatrixCertificate {
        profile: ArithmeticProfile::ExactCqis12M31WorldB,
        flags: RegimeFlags::default_zk_cached(),
        rows_j: 16,
        cols_k: 32,
        log_cols_c: 6,
        blowup_bits: 2,
        r_rand: 17,
        epochs_p: 8,
        q_open: 872,
        model_root: [1; 64],
    }
    .to_manifest()
    .unwrap();
    let mut second = manifest.sources[0].clone();
    let first_id = second.source_id;
    second.source_id += 1;
    second.root = [2; 64];
    manifest.sources.push(second);
    manifest.blueprint.num_sources = 2;
    let verifier_digest = manifest.model_manifest_digest().unwrap();

    let checksums = [sha512(b"abc"), sha512(b"12345")];
    manifest.shard_map = Some(CodewordShardMap {
        storage_regime: StorageRegime::Cached,
        shards: vec![
            entry(first_id, 2, 3, checksums[0]),
            entry(first_id + 1, 3, 5, checksums[1]),
        ],
        epoch_ledger_uri: "file:host/epochs".into(),
    });
    let bytes = manifest.to_obm_bytes().unwrap();
    let decoded = ObmCertificate::from_obm_bytes(&bytes, ObmDecodeMode::ProverFull).unwrap();
    assert_eq!(decoded.model_manifest_digest().unwrap(), verifier_digest);
    let map = decoded.shard_map.unwrap();
    let sources: [&[u8]; 2] = [b"--abc:trailer", b"---12345:more"];
    for ((record, expected), bytes) in map.shards.iter().zip(&checksums).zip(sources) {
        let mut backing = Cursor::new(bytes);
        backing.set_position(1);
        verify_shard_range(&mut backing, record, expected).unwrap();
        assert_eq!(backing.position(), record.byte_offset + record.byte_len);
    }
}

#[test]
fn mismatched_trust_corruption_and_truncation_each_prevent_success() {
    let trusted = sha512(b"abc");
    let mut backing = Cursor::new(*b"-abc+");
    let record = entry(0, 1, 3, trusted);
    let different = sha512(b"abe");
    let err = verify_shard_range(&mut backing, &record, &different).unwrap_err();
    assert!(matches!(err, ShardError::ShardChecksumMismatch));
    assert_eq!(err.code(), ErrorCode::PRVR_002);
    assert_eq!(backing.position(), 0);

    verify_shard_range(&mut backing, &record, &trusted).unwrap();
    // A previous success says nothing about a new read of a mutable backing.
    backing.get_mut()[3] = b'e';
    let err = verify_shard_range(&mut backing, &record, &trusted).unwrap_err();
    assert!(matches!(err, ShardError::ShardChecksumMismatch));
    assert!(!format!("{err:?} {err}").contains(&record.uri));

    for (offset, len, kind) in [
        (3, 3, ErrorKind::UnexpectedEof),
        (0, 0, ErrorKind::InvalidInput),
        (u64::MAX - 1, 2, ErrorKind::InvalidInput),
    ] {
        let record = entry(0, offset, len, trusted);
        let err = verify_shard_range(&mut backing, &record, &trusted).unwrap_err();
        assert!(matches!(err, ShardError::Io(k) if k == kind));
        assert_eq!(err.code(), ErrorCode::PRVR_002);
    }
}

#[test]
fn hashes_short_reads_at_a_large_offset_with_bounded_scratch() {
    const OFFSET: u64 = 1 << 35;
    const LEN: u64 = 1_100_003;
    // hashlib.sha512(b'\x5a' * 1100003).hexdigest()
    let hex = concat!(
        "d235d844623e0ad166bc3c0a1ad14ff4a375bb237fe3e4237649bfcfbfcc2c0e",
        "75f615fe845144541687c790c5b9bc4fcba8c659a86fb98155230599cc08b222"
    );
    let trusted = std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());

    struct SparseFile {
        position: u64,
        interrupted: bool,
        fail_after_chunk: bool,
    }

    impl Seek for SparseFile {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            assert_eq!(to, SeekFrom::Start(OFFSET));
            self.position = OFFSET;
            Ok(OFFSET)
        }
    }

    impl Read for SparseFile {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            assert!(dst.len() <= 64 * 1024);
            assert!(self.position >= OFFSET);
            assert!(self.position + dst.len() as u64 <= OFFSET + LEN);
            if !self.interrupted {
                self.interrupted = true;
                return Err(ErrorKind::Interrupted.into());
            }
            if self.fail_after_chunk && self.position >= OFFSET + 64 * 1024 {
                return Err(io::Error::new(
                    ErrorKind::PermissionDenied,
                    "private host path",
                ));
            }
            let n = dst.len().min(7_919);
            dst[..n].fill(0x5a);
            self.position += n as u64;
            Ok(n)
        }
    }

    let mut backing = SparseFile {
        position: 0,
        interrupted: false,
        fail_after_chunk: false,
    };
    let record = entry(0, OFFSET, LEN, trusted);
    verify_shard_range(&mut backing, &record, &trusted).unwrap();
    assert_eq!(backing.position, OFFSET + LEN);

    backing.fail_after_chunk = true;
    let err = verify_shard_range(&mut backing, &record, &trusted).unwrap_err();
    assert!(matches!(err, ShardError::Io(ErrorKind::PermissionDenied)));
    assert!(!format!("{err:?} {err}").contains("private host path"));
}
