use super::*;
use oboro_core::{ArithmeticProfile, ErrorCode, OboroErrorCode};
use oboro_pcs::wire::{
    manifest::{CodewordShardEntry, CodewordShardMap, ObmDecodeMode},
    SingleMatrixCertificate, MODEL_MERKLE_SOURCE_ID,
};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const SOURCE: u32 = MODEL_MERKLE_SOURCE_ID;
const SHARD: u32 = 17;
const BUDGET: u64 = 512 * 1024;

struct Fixture {
    path: PathBuf,
    bytes: Vec<u8>,
    manifest: ObmCertificate,
    digest: [u8; 64],
}

impl Fixture {
    fn new(offset: u64) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let mut path;
        let mut file = loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            path = std::env::temp_dir().join(format!("oboro-codeword-{}-{id}", std::process::id()));
            match File::options().write(true).create_new(true).open(&path) {
                Ok(f) => break f,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("cannot create test file: {e}"),
            }
        };
        // 76 rows × 256 columns; column 215 straddles the 64 KiB boundary.
        let bytes: Vec<_> = (0..256 * 76u32).flat_map(u32::to_le_bytes).collect();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(&bytes).unwrap();
        let digest = sha512(&bytes);
        let mut manifest = SingleMatrixCertificate {
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            flags: RegimeFlags::default_zk_cached(),
            rows_j: 16,
            cols_k: 32,
            log_cols_c: 6,
            blowup_bits: 2,
            r_rand: 9,
            epochs_p: 4,
            q_open: 872,
            model_root: [3; 64],
        }
        .to_manifest()
        .unwrap();
        manifest.shard_map = Some(CodewordShardMap {
            storage_regime: StorageRegime::Cached,
            shards: vec![CodewordShardEntry {
                shard_id: SHARD,
                source_id_start: SOURCE,
                source_id_end: SOURCE,
                byte_offset: offset,
                byte_len: bytes.len() as u64,
                sha512_checksum: digest,
                uri: "file:never-open-this-path".into(),
            }],
            epoch_ledger_uri: "".into(),
        });
        let manifest = ObmCertificate::from_obm_bytes(
            &manifest.to_obm_bytes().unwrap(),
            ObmDecodeMode::ProverFull,
        )
        .unwrap();
        Self {
            path,
            bytes,
            manifest,
            digest,
        }
    }

    fn open(&self, budget: u64) -> Result<BufferedCodewordShard, ShardError> {
        BufferedCodewordShard::open(
            File::open(&self.path).unwrap(),
            &self.manifest,
            SOURCE,
            SHARD,
            &self.digest,
            budget,
        )
    }

    fn change(&self, absolute: u64, bytes: &[u8]) {
        let mut f = File::options().write(true).open(&self.path).unwrap();
        f.seek(SeekFrom::Start(absolute)).unwrap();
        f.write_all(bytes).unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).unwrap();
    }
}

#[test]
fn selected_sparse_file_range_uses_sorted_distinct_columns_and_two_block_boundary() {
    let f = Fixture::new(u64::from(u32::MAX) + 171);
    let mut reader = f.open(BUDGET).unwrap();
    let result = reader.read_selected(&[255, 215, 0, 215]).unwrap();
    for (&col, cells) in [0u32, 215, 255].iter().zip(result.iter()) {
        assert_eq!(
            cells.iter().map(|x| x.value()).collect::<Vec<_>>(),
            (76 * col..76 * (col + 1)).collect::<Vec<_>>()
        );
    }
}

#[test]
fn warm_and_online_checks_detect_short_reads_and_same_length_edits() {
    let f = Fixture::new(0);
    let mut reader = f.open(BUDGET).unwrap();
    reader.read_selected(&[215]).unwrap();
    // Same inode, same length, after the successful open AND previous query.
    f.change(MAX_CHUNK_BYTES as u64, &[255]);
    assert!(matches!(
        f.open(BUDGET),
        Err(ShardError::ShardChecksumMismatch)
    ));
    // A genuine Q_col read does not scan the unrelated second block.
    reader.read_selected(&[0]).unwrap();
    assert!(matches!(
        reader.read_selected(&[0, 215]),
        Err(ShardError::ShardChecksumMismatch)
    ));
    File::options()
        .write(true)
        .open(&f.path)
        .unwrap()
        .set_len(f.bytes.len() as u64 - 1)
        .unwrap();
    assert!(matches!(
        reader.read_selected(&[0]),
        Err(ShardError::FileChanged)
    ));
    assert!(matches!(
        f.open(BUDGET),
        Err(ShardError::Io(ErrorKind::UnexpectedEof))
    ));
}

#[test]
fn admission_bounds_trust_and_canonical_cells() {
    let mut f = Fixture::new(0);
    let warm_bytes = MAX_CHUNK_BYTES as u64 + 2 * 64;
    assert!(matches!(
        f.open(warm_bytes - 1),
        Err(ShardError::MemoryLimit)
    ));
    let mut reader = f.open(warm_bytes).unwrap();
    assert!(matches!(
        reader.read_selected(&[0]),
        Err(ShardError::MemoryLimit)
    ));
    for qs in [vec![], vec![256], vec![0; 873]] {
        assert!(matches!(
            reader.read_selected(&qs),
            Err(ShardError::InvalidCodewordGeometry)
        ));
    }
    let rec = &mut f.manifest.shard_map.as_mut().unwrap().shards[0];
    rec.source_id_end += 1;
    assert!(matches!(
        f.open(BUDGET),
        Err(ShardError::InvalidCodewordGeometry)
    ));
    f.manifest.shard_map.as_mut().unwrap().shards[0].source_id_end = SOURCE;
    f.digest[0] ^= 1;
    assert!(matches!(
        f.open(BUDGET),
        Err(ShardError::ShardChecksumMismatch)
    ));

    let noncanonical = oboro_core::M31_PRIME.to_le_bytes();
    f.change(0, &noncanonical);
    f.bytes[..4].copy_from_slice(&noncanonical);
    f.digest = sha512(&f.bytes);
    f.manifest.shard_map.as_mut().unwrap().shards[0].sha512_checksum = f.digest;
    let err = f.open(BUDGET).unwrap().read_selected(&[0]).err().unwrap();
    assert_eq!(err, ShardError::NoncanonicalCodewordCell);
    assert_eq!(err.code(), ErrorCode::PRVR_002);
}

#[derive(Clone, Copy)]
enum Delivery {
    Correct,
    Reordered,
    Missing,
    Short,
    SwallowedMismatch,
    Extra,
}

struct Transport {
    bytes: Vec<u8>,
    mode: Delivery,
}

impl CodewordBlockReader for Transport {
    fn read_blocks(
        &mut self,
        requests: &[CodewordBlock],
        accept: CodewordBlockSink<'_>,
    ) -> Result<(), ShardError> {
        assert_eq!(
            requests,
            &[
                CodewordBlock {
                    offset: 0,
                    len: MAX_CHUNK_BYTES
                },
                CodewordBlock {
                    offset: MAX_CHUNK_BYTES as u64,
                    len: self.bytes.len() - MAX_CHUNK_BYTES
                },
            ]
        );
        let send = |r: &CodewordBlock, accept: CodewordBlockSink<'_>| {
            let i = r.offset as usize;
            accept(r.offset, &self.bytes[i..i + r.len])
        };
        match self.mode {
            Delivery::Reordered => send(&requests[1], accept),
            Delivery::Short => accept(0, &self.bytes[..MAX_CHUNK_BYTES - 1]),
            Delivery::SwallowedMismatch => {
                let _ = accept(0, &self.bytes[1..=MAX_CHUNK_BYTES]);
                Ok(())
            }
            Delivery::Missing => send(&requests[0], accept),
            Delivery::Correct | Delivery::Extra => {
                for request in requests {
                    send(request, accept)?;
                }
                if matches!(self.mode, Delivery::Extra) {
                    send(&requests[1], accept)?;
                }
                Ok(())
            }
        }
    }
}

#[test]
fn injected_transport_authenticates_the_offsets_contents_and_all_completions() {
    let f = Fixture::new(0);
    let mut reader = f.open(BUDGET).unwrap();
    let expected = reader.read_selected(&[215, 0, 255, 215]).unwrap();
    for mode in [
        Delivery::Correct,
        Delivery::Reordered,
        Delivery::Missing,
        Delivery::Short,
        Delivery::SwallowedMismatch,
        Delivery::Extra,
    ] {
        reader.set_block_reader(Box::new(Transport {
            bytes: f.bytes.clone(),
            mode,
        }));
        let got = reader.read_selected(&[215, 0, 255, 215]);
        if matches!(mode, Delivery::Correct) {
            assert_eq!(got.unwrap().as_slice(), expected.as_slice());
        } else {
            assert!(matches!(got, Err(ShardError::InvalidBlockDelivery)));
        }
    }
}

#[test]
fn checksum_and_registered_tree_authenticate_different_boundaries() {
    let mut f = Fixture::new(0);
    let columns: Vec<Vec<M31>> = (0..256)
        .map(|i| (76 * i..76 * (i + 1)).map(M31::new).collect())
        .collect();
    let tree = SaltedMerkleTree512::build(SOURCE, &columns, vec![[1; 64]; 256]).unwrap();
    let mut reader = f.open(BUDGET).unwrap();
    let queries = [255, 215, 0, 215];
    assert!(matches!(
        reader.open_q44(&tree, &queries),
        Err(ProverError::Shard(ShardError::InvalidCodewordGeometry))
    ));
    f.manifest.sources[0].root = tree.root();
    let mut reader = f.open(BUDGET).unwrap();
    assert_eq!(
        reader.open_q44(&tree, &queries).unwrap(),
        tree.open_q44(8, &queries, &columns).unwrap()
    );
    // A consistently checksummed file from a different registration still fails
    // the original salted-leaf check when the changed column is opened.
    f.bytes[0] = 3;
    f.change(0, &f.bytes[..1]);
    f.digest = sha512(&f.bytes);
    f.manifest.shard_map.as_mut().unwrap().shards[0].sha512_checksum = f.digest;
    let err = f
        .open(BUDGET)
        .unwrap()
        .open_q44(&tree, &queries)
        .unwrap_err();
    assert!(matches!(
        err,
        ProverError::Merkle(oboro_pcs::MerkleError::RootMismatch)
    ));
}

#[test]
fn transport_diagnostics_survive_both_error_boundaries() {
    use std::error::Error;
    let err = ProverError::from(ShardError::Transfer(
        oboro_cuda::CudaError::HostDmaTransferFailed,
    ));
    assert_eq!(err.code(), ErrorCode::CUDA_005);
    let shard = err.source().unwrap().downcast_ref::<ShardError>().unwrap();
    assert_eq!(
        shard
            .source()
            .unwrap()
            .downcast_ref::<oboro_cuda::CudaError>(),
        Some(&oboro_cuda::CudaError::HostDmaTransferFailed)
    );
}
