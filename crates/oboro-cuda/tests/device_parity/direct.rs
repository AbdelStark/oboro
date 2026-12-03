use oboro_cuda::{CudaError, CudaKernelBackend};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub(super) fn check_pinned_scatter(gpu: &CudaKernelBackend) {
    let path = std::env::temp_dir().join(format!(
        "oboro-direct-{}-{:x}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let _scratch = Scratch(path);
    let block = 65536;
    let input: Vec<_> = (0..9 * block)
        .map(|i| (i % 251 + i / block) as u8)
        .collect();
    file.write_all(&input).unwrap();
    file.sync_all().unwrap();
    let write_only = OpenOptions::new().write(true).open(&_scratch.0).unwrap();
    assert!(matches!(
        gpu.open_direct_file(&write_only),
        Err(CudaError::HostDmaTransferFailed)
    ));
    let pinned = gpu.open_direct_file(&file).unwrap();
    let offsets = [
        (7 * block) as u64,
        0,
        (3 * block) as u64,
        (7 * block) as u64,
    ];
    let budget = 2 * block * offsets.len();
    let wanted = offsets
        .iter()
        .flat_map(|&offset| {
            input[offset as usize..offset as usize + block]
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    let arena = gpu.hbm_arena();
    let before = arena.usage();
    assert_eq!(
        gpu.read_direct_blocks(&pinned, &offsets, block, budget)
            .unwrap(),
        wanted
    );
    assert_eq!(
        gpu.read_direct_blocks(&pinned, &[0, (9 * block) as u64], block, budget),
        Err(CudaError::HostDmaTransferFailed)
    );
    assert_eq!(
        gpu.read_direct_blocks(&file, &[0], block, budget),
        Err(CudaError::HostDmaTransferFailed)
    );
    assert_eq!(
        gpu.read_direct_blocks(&pinned, &offsets, block, budget - 1),
        Err(CudaError::AllocationFailed)
    );
    assert_eq!(
        gpu.read_direct_blocks(&pinned, &offsets, block, budget)
            .unwrap(),
        wanted
    );
    assert_eq!(arena.usage(), before);
}
