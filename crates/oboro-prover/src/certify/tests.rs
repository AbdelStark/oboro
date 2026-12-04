use super::*;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("oboro-checkpoint-{}-{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => return Self(dir),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("creating checkpoint test directory: {e}"),
            }
        }
    }

    fn shard(&self, name: &str, header: &str, data: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        let mut file = File::create(&path).unwrap();
        let mut header = header.as_bytes().to_vec();
        header.resize(header.len().div_ceil(8) * 8, b' ');
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(data).unwrap();
        path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

const BUDGET: u64 = 1024 * 1024;

#[cfg(unix)]
mod llama31;

fn bytes(shard: &mut SafeTensorsFile, name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    shard
        .stream_tensor(name, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
    out
}

#[test]
fn reads_two_real_shards_by_name_in_little_endian_storage_order() {
    let dir = TestDir::new();
    let first = dir.shard(
        "model-00001-of-00002.safetensors",
        r#"{
        "weight":{"dtype":"I8","shape":[2,3],"data_offsets":[0,6]},
        "norm":{"data_offsets":[6,10],"shape":[2],"dtype":"BF16"},
        "__metadata__":{"format":"pt"}
    }"#,
        &[128, 9, 0, 3, 10, 255, 0x80, 0x3f, 0xc0, 0x7f],
    );
    let second = dir.shard(
        "model-00002-of-00002.safetensors",
        r#"{
        "scale":{"dtype":"F32","shape":[],"data_offsets":[2,6]},
        "empty":{"dtype":"BF16","shape":[0,16],"data_offsets":[2,2]},
        "fp8":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[0,2]},
        "fp4":{"dtype":"F4","shape":[2],"data_offsets":[6,7]},
        "fp6":{"dtype":"F6_E2M3","shape":[4],"data_offsets":[7,10]}
    }"#,
        &[0x7e, 0xfe, 0, 0, 0x80, 0x3f, 0xab, 0x12, 0x34, 0x56],
    );
    let mut a = SafeTensorsFile::open(first, BUDGET).unwrap();
    let mut b = SafeTensorsFile::open(second, BUDGET).unwrap();
    assert_eq!(
        a.tensors()
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>(),
        ["norm", "weight"]
    );
    assert_eq!(a.tensor("weight").unwrap().shape, [2, 3]);
    assert_eq!(a.tensor("weight").unwrap().dtype, TensorDtype::I8);
    assert_eq!(a.tensor("norm").unwrap().dtype, TensorDtype::BF16);
    assert_eq!(bytes(&mut a, "norm"), [0x80, 0x3f, 0xc0, 0x7f]);
    assert_eq!(bytes(&mut a, "weight"), [128, 9, 0, 3, 10, 255]);
    assert!(a.tensor("scale").is_none());
    assert_eq!(
        a.stream_tensor("scale", |_| panic!("missing tensor")),
        Err(ShardError::TensorNotFound)
    );
    assert_eq!(b.tensor("fp8").unwrap().dtype, TensorDtype::F8E4M3);
    assert!(b.tensor("scale").unwrap().shape.is_empty());
    assert_eq!(bytes(&mut b, "scale"), 1f32.to_le_bytes());
    assert_eq!(bytes(&mut b, "fp8"), [0x7e, 0xfe]);
    assert_eq!(bytes(&mut b, "fp4"), [0xab]);
    assert_eq!(bytes(&mut b, "fp6"), [0x12, 0x34, 0x56]);
    b.stream_tensor("empty", |_| panic!("empty extent"))
        .unwrap();
}

#[test]
fn parser_admission_and_stream_chunks_respect_caller_budget() {
    assert!(matches!(
        scratch_bytes(usize::MAX),
        Err(ShardError::MemoryLimit)
    ));
    let dir = TestDir::new();
    let data: Vec<_> = (0..100_001).map(|i| (i % 251) as u8).collect();
    let path = dir.shard(
        "matrix.safetensors",
        r#"{"x":{"dtype":"U8","shape":[100001],"data_offsets":[0,100001]}}"#,
        &data,
    );
    let header_len = fs::metadata(&path).unwrap().len() - 8 - data.len() as u64;
    let admission = header::header_workspace_bound(header_len as usize).unwrap() as u64;
    let err = SafeTensorsFile::open(&path, admission - 1).unwrap_err();
    assert_eq!(err, ShardError::MemoryLimit);
    assert_eq!(err.code(), ErrorCode::PRVR_007);
    for budget in [admission, BUDGET] {
        let mut reader = SafeTensorsFile::open(&path, budget).unwrap();
        let mut count = 0;
        let mut calls = 0;
        reader
            .stream_tensor("x", |chunk| {
                assert!(!chunk.is_empty());
                assert!(chunk.len() <= MAX_CHUNK_BYTES && chunk.len() < budget as usize);
                assert_eq!(chunk, &data[count..count + chunk.len()]);
                calls += 1;
                count += chunk.len();
                Ok(())
            })
            .unwrap();
        assert_eq!(count, data.len());
        assert!(calls >= 2);
        let abort = reader.stream_tensor("x", |_| Err(io::Error::from(io::ErrorKind::BrokenPipe)));
        assert_eq!(abort, Err(ShardError::Io(io::ErrorKind::BrokenPipe)));
        assert_eq!(bytes(&mut reader, "x"), data);
    }
}

#[test]
fn rejects_truncated_extents_non_tensor_formats_and_nonregular_inputs() {
    let dir = TestDir::new();
    let path = dir.0.join("checkpoint.safetensors");
    for input in [
        b"PK\x03\x04untrusted notebook".as_slice(),
        &[0x80, 4],
        &100u64.to_le_bytes(),
        &u64::MAX.to_le_bytes(),
    ] {
        fs::write(&path, input).unwrap();
        assert_eq!(
            SafeTensorsFile::open(&path, BUDGET).unwrap_err().code(),
            ErrorCode::PRVR_006
        );
    }
    let short = dir.shard(
        "truncated.safetensors",
        r#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[1, 2, 3],
    );
    assert_eq!(
        SafeTensorsFile::open(short, BUDGET).unwrap_err().code(),
        ErrorCode::PRVR_006
    );
    assert_eq!(
        SafeTensorsFile::open(&dir.0, BUDGET).unwrap_err().code(),
        ErrorCode::PRVR_006
    );
}

#[test]
fn file_shortened_during_visit_reports_an_incomplete_read() {
    let dir = TestDir::new();
    let n = 2 * MAX_CHUNK_BYTES;
    let header = format!(r#"{{"w":{{"dtype":"I8","shape":[{n}],"data_offsets":[0,{n}]}}}}"#);
    let path = dir.shard("short-read.safetensors", &header, &vec![23; n]);
    let mut reader = SafeTensorsFile::open(&path, BUDGET).unwrap();
    let writer = OpenOptions::new().write(true).open(path).unwrap();
    let mut count = 0;
    let err = reader
        .stream_tensor("w", |chunk| {
            count += chunk.len();
            writer.set_len(0)
        })
        .unwrap_err();
    assert_eq!(count, MAX_CHUNK_BYTES);
    assert_eq!(err, ShardError::Io(io::ErrorKind::UnexpectedEof));
    assert_eq!(err.code(), ErrorCode::PRVR_002);
    assert_eq!(
        reader.stream_tensor("w", |_| panic!("changed file")),
        Err(ShardError::FileChanged)
    );
}

#[cfg(unix)]
#[test]
fn replacing_path_keeps_reads_on_the_original_handle() {
    let dir = TestDir::new();
    let header = r#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let path = dir.shard("original.safetensors", header, &[42]);
    let replacement = dir.shard("replacement.safetensors", header, &[99]);
    let mut pinned = SafeTensorsFile::open(&path, BUDGET).unwrap();
    fs::rename(replacement, &path).unwrap();
    assert_eq!(bytes(&mut pinned, "w"), [42]);
    assert_eq!(
        bytes(&mut SafeTensorsFile::open(path, BUDGET).unwrap(), "w"),
        [99]
    );
}

#[test]
fn change_during_the_final_callback_cannot_return_success() {
    let dir = TestDir::new();
    let path = dir.shard(
        "one.safetensors",
        r#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
        &[9],
    );
    let mut reader = SafeTensorsFile::open(&path, BUDGET).unwrap();
    let writer = OpenOptions::new().write(true).open(path).unwrap();
    let result = reader.stream_tensor("x", |chunk| {
        assert_eq!(chunk, [9]);
        writer.set_len(0)
    });
    assert_eq!(result, Err(ShardError::FileChanged));
}

#[cfg(unix)]
#[test]
fn seeks_directly_to_a_tensor_past_four_gibibytes() {
    let dir = TestDir::new();
    let offset = (1u64 << 32) + 32;
    let end = offset + 2;
    let header = format!(
        r#"{{
        "prefix":{{"dtype":"U8","shape":[{offset}],"data_offsets":[0,{offset}]}},
        "tail":{{"dtype":"BF16","shape":[1],"data_offsets":[{offset},{end}]}}
    }}"#
    );
    let path = dir.shard("sparse.safetensors", &header, &[]);
    let mut writer = OpenOptions::new().write(true).open(&path).unwrap();
    let data_start = writer.metadata().unwrap().len();
    writer.seek(SeekFrom::Start(data_start + offset)).unwrap();
    writer.write_all(&[0x34, 0x12]).unwrap();
    drop(writer);
    let mut reader = SafeTensorsFile::open(path, BUDGET).unwrap();
    let tail = reader.tensor("tail").unwrap();
    assert_eq!((tail.start, tail.end), (offset, end));
    assert_eq!(bytes(&mut reader, "tail"), [0x34, 0x12]);
}
