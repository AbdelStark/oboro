//! Linux direct-I/O provider for authenticated codeword blocks.
use super::{CodewordBlock, CodewordBlockReader, ShardError};
use oboro_core::Redacted;
use oboro_cuda::CudaKernelBackend;
use std::{fs::File, sync::Arc};

/// Batches aligned codeword reads into CUDA-pinned host bounce pages. The
/// owning shard reader verifies its indexed digests before releasing columns.
pub struct PinnedDirectShardReader {
    device: Arc<CudaKernelBackend>,
    file: File,
    host_payload_budget: usize,
}

impl PinnedDirectShardReader {
    /// Reopen the authorized file for direct I/O. The budget covers temporary
    /// payload buffers, including their host result, for this provider.
    pub fn new(
        device: Arc<CudaKernelBackend>,
        file: &File,
        host_payload_budget: usize,
    ) -> Result<Self, ShardError> {
        let file = device
            .open_direct_file(file)
            .map_err(ShardError::Transfer)?;
        Ok(Self {
            device,
            file,
            host_payload_budget,
        })
    }
}

impl CodewordBlockReader for PinnedDirectShardReader {
    fn read_blocks(
        &mut self,
        mut requests: &[CodewordBlock],
        accept: super::CodewordBlockSink<'_>,
    ) -> Result<(), ShardError> {
        while let Some(first) = requests.first() {
            if first.len == 0 || first.len % 4096 != 0 || first.len > 1024 * 1024 {
                return Err(ShardError::InvalidCodewordGeometry);
            }
            let limit = (self.host_payload_budget / (2 * first.len)).min(64);
            if limit == 0 {
                return Err(ShardError::MemoryLimit);
            }
            let n = requests
                .iter()
                .take(limit)
                .take_while(|r| r.len == first.len)
                .count();
            let (batch, rest) = requests.split_at(n);
            let mut offsets = [0; 64];
            for (slot, request) in offsets.iter_mut().zip(batch) {
                *slot = request.offset;
            }
            let bytes = Redacted::new(
                self.device
                    .read_direct_blocks(
                        &self.file,
                        &offsets[..n],
                        first.len,
                        self.host_payload_budget,
                    )
                    .map_err(ShardError::Transfer)?,
            );
            for (request, block) in batch
                .iter()
                .zip(bytes.expose_secret().chunks_exact(first.len))
            {
                accept(request.offset, block)?;
            }
            requests = rest;
        }
        Ok(())
    }
}
