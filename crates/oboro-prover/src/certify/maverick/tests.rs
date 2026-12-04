use super::*;
use oboro_core::sha512;
use oboro_ir::native_fp::bf16_dot;
use std::io::Write;

struct TestDir(std::path::PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "oboro-maverick-adapter-{}-{id}",
                std::process::id()
            ));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("creating catalog fixture: {e}"),
            }
        }
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn entry(name: &str, shape: &[u64]) -> Entry {
    let start = 14;
    let end = start + 2 * shape.iter().product::<u64>();
    Entry {
        tensor: TensorInfo {
            name: name.to_string(),
            dtype: TensorDtype::BF16,
            shape: shape.to_vec(),
            start,
            end,
        },
        shard: 3,
        data_start: 128,
        shard_len: 128 + end,
    }
}

fn schema() -> Vec<Entry> {
    let mut entries = Vec::new();
    inventory::visit(|name, shape| {
        entries.push(entry(name, shape));
        Ok(())
    })
    .unwrap();
    entries
}

#[test]
fn admits_only_exact_language_vision_and_projector_inventory() {
    let c = MaverickBf16Catalog::admit(schema()).unwrap();
    assert_eq!(c.entries.len(), 507);
    assert!(c.tensor("multi_modal_projector.linear_1.weight").is_err());
    assert!(c.tensor("vision_model.class_embedding").is_err());
    assert!(c
        .tensor("language_model.model.layers.1.feed_forward.experts.gate_up_proj")
        .is_err());
    assert_eq!(
        c.tensor("language_model.model.norm.weight").unwrap().rows,
        1
    );
    let emb = c
        .tensor("language_model.model.embed_tokens.weight")
        .unwrap();
    let last = c.embedding(202047).unwrap();
    assert_eq!((last.rows, last.k, last.bytes), (1, 5120, 10240));
    assert_eq!(last.offset + last.bytes, emb.offset + emb.bytes);
    assert!(c.embedding(202048).is_err());
    assert!(c.expert(0, 0, ExpertMatrix::Up).is_err());
    assert!(c.expert(1, 128, ExpertMatrix::Down).is_err());
    let last = c.expert(47, 127, ExpertMatrix::Up).unwrap();
    assert_eq!((last.rows, last.k, last.bytes), (8192, 5120, 167772160));
    assert_eq!(last.selected_expert, Some((127, ExpertMatrix::Up)));
    assert!(last.name.starts_with("language_model.model.layers.47."));
    let down = c.expert(47, 127, ExpertMatrix::Down).unwrap();
    assert_eq!((down.rows, down.k, down.bytes), (5120, 8192, 83886080));

    let mut missing = schema();
    missing.pop();
    assert!(MaverickBf16Catalog::admit(missing).is_err());
    let mut wrong_type = schema();
    wrong_type[0].tensor.dtype = TensorDtype::F16;
    assert!(MaverickBf16Catalog::admit(wrong_type).is_err());
    let mut unknown = schema();
    unknown[0].tensor.name = "language_model.unregistered".into();
    assert!(MaverickBf16Catalog::admit(unknown).is_err());
    let mut duplicate = schema();
    duplicate[0].tensor.name = duplicate[1].tensor.name.clone();
    assert!(MaverickBf16Catalog::admit(duplicate).is_err());
    let mut wrong_bank = schema();
    wrong_bank
        .iter_mut()
        .find(|e| e.tensor.name.ends_with("experts.down_proj"))
        .unwrap()
        .tensor
        .shape
        .swap(1, 2);
    assert!(MaverickBf16Catalog::admit(wrong_bank).is_err());
}

fn bf16(n: usize) -> u16 {
    ((n as f32).to_bits() >> 16) as u16
}

#[test]
fn distinguishes_expert_gate_up_and_transpose_on_ragged_physical_slabs() {
    // Physical slabs have 35 input rows, crossing the 32-row transpose strip.
    let temp = TestDir::new();
    let dir = &temp.0;
    for matrix in [ExpertMatrix::Gate, ExpertMatrix::Up, ExpertMatrix::Down] {
        let cols = if matrix == ExpertMatrix::Down { 3 } else { 6 };
        let bank = entry("test_bank", &[2, 35, cols]);
        let mut shard = vec![0; bank.data_start as usize + bank.tensor.start as usize];
        let value = |id: usize, i: usize, j: usize| bf16(1 + 96 * id + 2 * i + j);
        for id in 0..2 {
            for i in 0..35 {
                for j in 0..cols as usize {
                    shard.extend(value(id, i, j).to_le_bytes());
                }
            }
        }
        let shard_path = dir.join("full");
        fs::write(&shard_path, &shard).unwrap();
        for id in 0..2 {
            let r = range::expert(&bank, id, matrix).unwrap();
            let offset = bank.data_start + bank.tensor.start + u64::from(id) * 35 * cols * 2;
            assert_eq!(r.offset, offset);
            let half = if matrix == ExpertMatrix::Up { 3 } else { 0 };
            let raw = &shard[offset as usize..(offset + r.bytes) as usize];
            let cached = dir.join("selected");
            fs::write(&cached, raw).unwrap();
            let (decoded, digest) = r.read_from_shard(&shard_path).unwrap();
            assert_eq!((decoded.clone(), digest), r.read_words(&cached).unwrap());
            assert_eq!(digest, sha512(raw));
            let x: Vec<_> = (0..35).map(|i| if i == 32 { bf16(1) } else { 0 }).collect();
            for (j, w) in decoded.chunks_exact(35).enumerate() {
                let expected: Vec<_> = (0..35).map(|i| value(id as usize, i, half + j)).collect();
                assert_eq!(w, expected);
                assert_eq!(
                    bf16_dot(w, &x).unwrap().bits,
                    value(id as usize, 32, half + j)
                );
            }
            File::options()
                .append(true)
                .open(&cached)
                .unwrap()
                .write_all(&[0])
                .unwrap();
            assert!(r.read_words(&cached).is_err());
            fs::write(&cached, &raw[1..]).unwrap();
            assert!(r.read_words(&cached).is_err());
            assert!(r.read_from_shard(&cached).is_err());
        }
        assert!(range::expert(&bank, 2, matrix).is_err());
    }
    let raw: Vec<_> = (0..15).flat_map(|v| bf16(v).to_le_bytes()).collect();
    let ordinary = entry("ragged", &[3, 5]);
    let r = range::at(&ordinary, 0, 3, 5, Layout::RowMajor).unwrap();
    let path = dir.join("ordinary");
    fs::write(&path, &raw).unwrap();
    assert_eq!(
        r.read_words(&path).unwrap(),
        ((0..15).map(bf16).collect(), sha512(&raw))
    );
}

#[test]
#[ignore = "requires the 55 pinned detached headers in OBORO_MAVERICK_CATALOG"]
fn opens_upstream_header_catalog_with_exact_extents() {
    let dir = std::env::var_os("OBORO_MAVERICK_CATALOG").expect("detached header directory");
    let c = MaverickBf16Catalog::open(Path::new(&dir)).unwrap();
    let first = c.expert(1, 0, ExpertMatrix::Gate).unwrap();
    assert_eq!(
        (first.shard, first.offset, first.bytes),
        (1, 184, 167772160)
    );
    let last = c.expert(1, 127, ExpertMatrix::Up).unwrap();
    assert_eq!(last.offset + last.bytes, 21_474_836_664);
    let head = c.tensor("language_model.lm_head.weight").unwrap();
    assert_eq!(
        (head.shard, head.offset, head.bytes),
        (55, 144, 2_068_971_520)
    );
}

#[test]
fn rejects_excessive_or_partial_detached_header_before_parsing() {
    let dir = TestDir::new();
    let path = dir.0.join("model-00001-of-00055.safetensors.header");
    fs::write(&path, (MAX_HEADER as u64 + 1).to_le_bytes()).unwrap();
    assert!(matches!(
        MaverickBf16Catalog::open(&dir.0),
        Err(ShardError::MemoryLimit)
    ));
    fs::write(&path, 64u64.to_le_bytes()).unwrap();
    assert!(matches!(
        MaverickBf16Catalog::open(&dir.0),
        Err(ShardError::InvalidHeader(
            "inconsistent detached header extent"
        ))
    ));
}

#[test]
fn full_embedding_registration_selects_the_authorized_physical_range() {
    use oboro_core::secret::{EntropyError, EntropySource};
    use oboro_cuda::CpuReferenceGpuBackend;

    struct TestSalts;
    impl EntropySource for TestSalts {
        fn fill_bytes(&mut self, out: &mut [u8]) -> Result<(), EntropyError> {
            for (i, block) in out.chunks_mut(64).enumerate() {
                block.fill(i as u8);
            }
            Ok(())
        }
    }

    let dir = TestDir::new();
    let mut emb = entry("language_model.model.embed_tokens.weight", &[3, 2]);
    let offset = emb.data_start + emb.tensor.start;
    emb.shard_len += 3;
    let raw: Vec<u8> = [0x3f80u16, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let mut full = vec![0x42; offset as usize];
    full.extend(&raw);
    full.extend([13, 14, 15]);
    let file = dir.0.join("model-00003-of-00055.safetensors");
    fs::write(&file, &full).unwrap();
    let c = MaverickBf16Catalog { entries: vec![emb] };
    let get =
        || c.register_public_embedding_row(&dir.0, 9, 2, &CpuReferenceGpuBackend, &mut TestSalts);
    let registered = get().unwrap();
    assert_eq!(registered.raw_sha512, sha512(&raw));
    assert_eq!(registered.words, [0x40a0, 0x40c0]);
    assert_eq!(registered.path.leaf_index, 2);
    assert_eq!(registered.path.siblings.len(), 2);
    fs::write(&file, &full[..full.len() - 1]).unwrap();
    assert!(get().is_err());
}
