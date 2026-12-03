#![cfg(all(unix, feature = "proving"))]

use oboro::pcs::wire::manifest::{CodewordShardEntry, CodewordShardMap, StorageRegime};
use oboro::prover::{certify::BufferedCodewordShard, prove_public_fixture_with_buffered_shard};
use oboro::{
    commit_model_cached, verify_public_fixture_obp_bytes, ArithmeticProfile, PrivateStepWitness,
    PublicStatement, RegimeFlags,
};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

struct FixtureFile(PathBuf);

impl Drop for FixtureFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

fn prove_from_shard(configure: impl FnOnce(&mut BufferedCodewordShard, &std::path::Path)) {
    let (rows, cols) = (16, 32);
    let mut model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        (0..rows * cols).map(|i| (i * 197 + 128) as i8).collect(),
        rows,
        cols,
        6,
        2,
        9,
        3,
        872,
    )
    .unwrap();
    let statement = PublicStatement {
        model: model.certificate.clone(),
        epoch_index: 0,
        public_io_digest: oboro::core::sha512(b"public buffered codeword integration"),
        world_b_numerator: 347_463,
    };
    let witness = PrivateStepWitness {
        activations_i16: (0..cols).map(|i| i as i16 - 16).collect(),
        moe_router: None,
    };
    // 256 columns, each with 16 registered data rows and 48 mask rows.
    let bytes: Vec<_> = model
        .codeword_columns
        .iter()
        .flatten()
        .flat_map(|v| v.value().to_le_bytes())
        .collect();
    assert_eq!(bytes.len(), 65536);
    let mut manifest = model.certificate.to_manifest().unwrap();
    let source = manifest.sources[0].source_id;
    let digest = oboro::core::sha512(&bytes);
    let mut suffix = 0;
    let (path, mut file) = loop {
        let path =
            std::env::temp_dir().join(format!("oboro-q44-{}-{suffix}.shard", std::process::id()));
        match File::options()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&path)
        {
            Ok(f) => break (FixtureFile(path), f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => suffix += 1,
            Err(e) => panic!("creating public fixture: {e}"),
        }
    };
    file.write_all(&bytes).unwrap();
    manifest.shard_map = Some(CodewordShardMap {
        storage_regime: StorageRegime::Cached,
        shards: vec![CodewordShardEntry {
            shard_id: 7,
            source_id_start: source,
            source_id_end: source,
            byte_offset: 0,
            byte_len: bytes.len() as u64,
            sha512_checksum: digest,
            uri: "file:unused".into(),
        }],
        epoch_ledger_uri: String::new(),
    });
    let mut shard =
        BufferedCodewordShard::open(file, &manifest, source, 7, &digest, 512 * 1024).unwrap();
    configure(&mut shard, &path.0);
    model.evict_cached_columns();
    assert!(model.codeword_columns.is_empty());
    let proof =
        prove_public_fixture_with_buffered_shard(&model, &statement, &witness, &mut shard).unwrap();
    let verified = verify_public_fixture_obp_bytes(&statement, &proof).unwrap();
    assert_eq!(verified.verified_queries, 872);
}

#[test]
fn verifies_public_matrix_after_evicting_resident_codeword_columns() {
    prove_from_shard(|_, _| {});
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires a verified H100 image and Linux direct I/O"]
fn proves_from_authenticated_pinned_direct_reads() {
    use oboro::prover::certify::PinnedDirectShardReader;
    use std::{fs::File, sync::Arc};
    let gpu = Arc::new(oboro::cuda::CudaKernelBackend::open(0).expect("H100 device required"));
    assert!(gpu.name().contains("H100"));
    prove_from_shard(|shard, path| {
        let file = File::open(path).unwrap();
        let direct = PinnedDirectShardReader::new(gpu, &file, 2 * 65536).unwrap();
        shard.set_block_reader(Box::new(direct));
    });
}
