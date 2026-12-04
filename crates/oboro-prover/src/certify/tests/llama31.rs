use super::*;
use std::io::{Seek, SeekFrom};

struct Entry {
    name: String,
    dims: Vec<u64>,
    dtype: &'static str,
}

fn inventory() -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut add = |name, dims| {
        entries.push(Entry {
            name,
            dims,
            dtype: "BF16",
        })
    };
    add("model.embed_tokens.weight".into(), vec![128256, 4096]);
    add("lm_head.weight".into(), vec![128256, 4096]);
    for l in 0..32 {
        for (role, o, i) in [
            ("self_attn.q_proj", 4096, 4096),
            ("self_attn.k_proj", 1024, 4096),
            ("self_attn.v_proj", 1024, 4096),
            ("self_attn.o_proj", 4096, 4096),
            ("mlp.gate_proj", 14336, 4096),
            ("mlp.up_proj", 14336, 4096),
            ("mlp.down_proj", 4096, 14336),
        ] {
            add(format!("model.layers.{l}.{role}.weight"), vec![o, i]);
        }
        for name in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("model.layers.{l}.{name}.weight"), vec![4096]);
        }
    }
    add("model.norm.weight".into(), vec![4096]);
    entries
}

// Keep production payload extents while occupying only header and endpoint blocks.
fn sparse_shard(dir: &TestDir, name: &str, entries: &[Entry]) -> PathBuf {
    let mut offset = 0u64;
    let records: Vec<_> = entries
        .iter()
        .map(|e| {
            let start = offset;
            offset += 2 * e.dims.iter().product::<u64>();
            format!(
                r#""{}":{{"dtype":"{}","shape":{:?},"data_offsets":[{start},{offset}]}}"#,
                e.name, e.dtype, e.dims
            )
        })
        .collect();
    let path = dir.shard(name, &format!("{{{}}}", records.join(",")), &[]);
    let mut f = OpenOptions::new().write(true).open(&path).unwrap();
    let len = f.metadata().unwrap().len() + offset;
    f.set_len(len).unwrap();
    if offset > 0 {
        f.seek(SeekFrom::End(-2)).unwrap();
        f.write_all(&[0x5a, 0x3f]).unwrap();
    }
    path
}

#[test]
fn complete_inventory_streams_data_from_the_validated_handle() {
    let dir = TestDir::new();
    let entries = inventory();
    let paths = [
        sparse_shard(&dir, "first", &entries[..180]),
        sparse_shard(&dir, "last", &entries[180..]),
    ];
    let mut cp = Llama31Bf16Checkpoint::open(&paths, 4 * BUDGET).unwrap();
    assert_eq!(
        (cp.shard_count(), cp.tensor_count(), cp.parameter_count()),
        (2, 291, 8_030_261_248)
    );
    fs::remove_file(&paths[1]).unwrap();
    fs::write(&paths[1], b"replacement").unwrap();
    let mut norm = Vec::new();
    cp.stream_tensor("model.norm.weight", |part| {
        norm.extend_from_slice(part);
        Ok(())
    })
    .unwrap();
    assert_eq!(norm.len(), 8192);
    assert_eq!(&norm[8190..], &[0x5a, 0x3f]);
    let (words, digest) = cp.read_bf16_words("model.norm.weight", 4096).unwrap();
    assert_eq!(words.len(), 4096);
    assert_eq!(words[4095], 0x3f5a);
    assert_eq!(digest, oboro_core::sha512(&norm));
    assert!(cp.read_bf16_words("model.norm.weight", usize::MAX).is_err());
    assert_eq!(
        cp.read_bf16_words("no-such-source", 1),
        Err(ShardError::TensorNotFound)
    );
    File::create(&paths[0]).unwrap();
    assert_eq!(cp.scan_payloads(), Err(ShardError::FileChanged));
}

#[test]
fn embedding_row_seek_uses_the_retained_handle_and_rejects_padding() {
    let dir = TestDir::new();
    let entries = inventory();
    let paths = [
        sparse_shard(&dir, "embedding", &entries[..1]),
        sparse_shard(&dir, "remaining", &entries[1..]),
    ];
    let mut cp = Llama31Bf16Checkpoint::open(&paths, 4 * BUDGET).unwrap();
    let held = dir.0.join("held-embedding");
    fs::rename(&paths[0], &held).unwrap();
    fs::write(&paths[0], b"replacement").unwrap();
    assert_eq!(cp.embedding_row_bytes(0).unwrap(), vec![0; 8192]);
    let mut last = vec![0; 8192];
    last[8190..].copy_from_slice(&0x3f5au16.to_le_bytes());
    assert_eq!(cp.embedding_row_bytes(128255).unwrap(), last);
    assert!(cp.embedding_row_bytes(128256).is_err());
    File::create(held).unwrap();
    assert_eq!(cp.embedding_row_bytes(0), Err(ShardError::FileChanged));
}

#[test]
fn checks_names_shapes_and_dtype_across_shards() {
    let dir = TestDir::new();
    let entries = inventory();
    let first = sparse_shard(&dir, "matrix", &entries[..1]);
    let check = |tail: &[Entry]| {
        Llama31Bf16Checkpoint::open(
            &[first.clone(), sparse_shard(&dir, "other", tail)],
            4 * BUDGET,
        )
        .unwrap_err()
    };
    assert_eq!(
        check(&entries),
        ShardError::InvalidHeader("duplicate tensor across checkpoint shards")
    );
    let mut rest = inventory().split_off(1);
    assert_eq!(
        check(&rest[..rest.len() - 1]),
        ShardError::InvalidHeader("missing required Llama 3.1 8B tensor")
    );
    rest.push(Entry {
        name: "model.vision.weight".into(),
        dims: vec![1],
        dtype: "BF16",
    });
    assert_eq!(
        check(&rest),
        ShardError::InvalidHeader("unexpected tensor in Llama 3.1 8B checkpoint")
    );
    rest.pop();
    rest[0].dtype = "F16";
    assert_eq!(
        check(&rest),
        ShardError::InvalidHeader("Llama 3.1 8B tensor dtype must be BF16")
    );
    rest[0].dtype = "BF16";
    rest[1].dims = vec![2048, 8192];
    assert_eq!(
        check(&rest),
        ShardError::InvalidHeader("wrong Llama 3.1 8B tensor shape")
    );
    let mut all = inventory();
    all[0].dims.reverse();
    assert_eq!(
        Llama31Bf16Checkpoint::open(&[sparse_shard(&dir, "transpose", &all)], 4 * BUDGET)
            .unwrap_err(),
        ShardError::InvalidHeader("wrong Llama 3.1 8B tensor shape")
    );
}

#[test]
fn accounts_for_indices_still_live_while_parsing_the_next_shard() {
    let dir = TestDir::new();
    let entries = inventory();
    let first = sparse_shard(&dir, "first", &entries[..entries.len() / 2]);
    let second = sparse_shard(&dir, "second", &entries[entries.len() / 2..]);
    let admission = |path| {
        let mut f = File::open(path).unwrap();
        let mut len = [0; 8];
        f.read_exact(&mut len).unwrap();
        header::header_workspace_bound(u64::from_le_bytes(len) as usize).unwrap() as u64
    };
    let cap = admission(&first).max(admission(&second)) + (2 * size_of::<SafeTensorsFile>()) as u64;
    assert!(SafeTensorsFile::open(&first, cap).is_ok());
    assert!(SafeTensorsFile::open(&second, cap).is_ok());
    assert_eq!(
        Llama31Bf16Checkpoint::open(&[first, second], cap).unwrap_err(),
        ShardError::MemoryLimit
    );
}
