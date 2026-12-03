//! Public host-storage placement and per-rank cost model for RFC-0010 §6.
//! A plan describes the intended topology and traffic. Execution and hardware
//! qualification require a storage backend, device allocation and transport.

use crate::{
    check_rfc0014_hbm_budget, CudaError, EvidenceClass, RFC0014_4GPU_ASYNC_HBM_BYTES,
    RFC0014_STRICT_80GB_40PCT_CAP_BYTES,
};
use oboro_core::wire::MoeSubMode;

const EXPERTS: u8 = 128;
const ASYNC_BUFFER_BYTES: u64 = 335_544_320;
const GROUP_BYTES: u64 = 5 * (1 << 28); // 1.25 GiB per resident group in the 4-GPU example.
const NVME_PAGE_BYTES: usize = 4096;

/// One 64 × 64 tile of twelve 4-byte coordinates in on-chip shared memory.
pub const B_ASYNC_TILE_SMEM_BYTES: usize = 64 * 64 * 12 * 4;

/// Host storage requested for a cached L0 codeword. These are configuration
/// parameters; constructing a plan does not pin memory or open a device/file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostStorageTier {
    HostDramPinned,
    NvmeRaidDirectIo {
        stripe_bytes: usize,
        queue_depth: u16,
        bounce_ring_bytes: usize,
    },
}

/// A dense or shared projection is replicated on every rank. Each routed
/// expert's projections have exactly one owner in a given layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaverickProjection {
    DenseOrShared,
    RoutedExpert(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupBuffering {
    Single,
    AsyncDouble,
}

/// Checked 1-, 4- or 8-rank placement. The stored full L0 codeword resides on
/// the host. Transient selected columns are separate transfer/working buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiGpuShardPlan {
    num_gpus: u8,
    storage_tier: HostStorageTier,
}

fn invalid(reason: &'static str) -> CudaError {
    CudaError::InvalidKernelShape { reason }
}

impl MultiGpuShardPlan {
    pub fn new(num_gpus: u8, storage_tier: HostStorageTier) -> Result<Self, CudaError> {
        if !matches!(num_gpus, 1 | 4 | 8) {
            return Err(invalid("shard topology requires 1, 4 or 8 GPUs"));
        }
        if let HostStorageTier::NvmeRaidDirectIo {
            stripe_bytes,
            queue_depth,
            bounce_ring_bytes,
        } = storage_tier
        {
            if queue_depth == 0
                || stripe_bytes == 0
                || bounce_ring_bytes == 0
                || stripe_bytes % NVME_PAGE_BYTES != 0
                || bounce_ring_bytes % NVME_PAGE_BYTES != 0
            {
                return Err(invalid(
                    "NVMe requires a nonzero queue and whole 4-KiB pages in stripe and ring",
                ));
            }
        }
        Ok(Self {
            num_gpus,
            storage_tier,
        })
    }

    pub fn num_gpus(&self) -> u8 {
        self.num_gpus
    }
    pub fn storage_tier(&self) -> HostStorageTier {
        self.storage_tier
    }
    /// Absolute plan ceiling. The runtime can impose a smaller per-device cap.
    pub fn hbm_cap_bytes_per_gpu(&self) -> u64 {
        RFC0014_STRICT_80GB_40PCT_CAP_BYTES
    }
    pub fn double_buffer_bytes_per_gpu(&self) -> u64 {
        ASYNC_BUFFER_BYTES
    }
    /// The rank of a routed expert is its zero-based ID modulo this value.
    pub fn expert_partition_modulus(&self) -> u16 {
        u16::from(self.num_gpus)
    }

    /// Physical placement, independent of routing in a particular request.
    pub fn owns_projection(
        &self,
        rank: u8,
        projection: MaverickProjection,
    ) -> Result<bool, CudaError> {
        self.check_rank(rank)?;
        match projection {
            MaverickProjection::DenseOrShared => Ok(true),
            MaverickProjection::RoutedExpert(e) if e < EXPERTS => Ok(e % self.num_gpus == rank),
            _ => Err(invalid("Maverick expert ID must be below 128")),
        }
    }

    /// Routed experts to visit in one layer on one rank. The caller supplies
    /// the authenticated regime, and the declared public touch mask only for
    /// active-touch. Private mode always traverses every owned expert.
    pub fn routed_experts_to_scan(
        &self,
        rank: u8,
        mode: MoeSubMode,
        public_touch: Option<[u64; 2]>,
    ) -> Result<impl Iterator<Item = u8>, CudaError> {
        self.check_rank(rank)?;
        let members = match (mode, public_touch) {
            (MoeSubMode::MoePrivateZk, None) => [u64::MAX; 2],
            (MoeSubMode::MoeActiveTouch, Some(set)) if set != [0; 2] => set,
            _ => {
                return Err(invalid(
                    "invalid routed-expert regime or public touch declaration",
                ))
            }
        };
        Ok((rank..EXPERTS)
            .step_by(self.num_gpus.into())
            .filter(move |&e| members[usize::from(e / 64)] & (1u64 << (e % 64)) != 0))
    }

    fn check_rank(&self, rank: u8) -> Result<(), CudaError> {
        if rank >= self.num_gpus {
            Err(invalid("rank outside the shard topology"))
        } else {
            Ok(())
        }
    }

    /// Admit the published four-GPU residency example for 1..=64 resident
    /// groups. Reserve the static workspace and 1.25 GiB per group, plus the
    /// prefetch buffer only when enabled. The 29.53 GiB figure for 15 groups
    /// excludes prefetch. Other models/topologies need their own byte census.
    pub fn check_reference_hbm(
        &self,
        groups: u8,
        buffering: GroupBuffering,
    ) -> Result<u64, CudaError> {
        if self.num_gpus != 4 || !(1..=64).contains(&groups) {
            return Err(invalid(
                "the residency reference requires four GPUs and 1..=64 groups",
            ));
        }
        let single =
            RFC0014_4GPU_ASYNC_HBM_BYTES - ASYNC_BUFFER_BYTES + u64::from(groups - 1) * GROUP_BYTES;
        let resident = match buffering {
            GroupBuffering::Single => single,
            GroupBuffering::AsyncDouble => single + ASYNC_BUFFER_BYTES,
        };
        check_rfc0014_hbm_budget(resident)?;
        Ok(resident)
    }

    /// Cost one rank's public workload. For the collective, model recursive
    /// doubling: each round exchanges the whole Ext12 partial row with the XOR
    /// partner on a full-duplex link. Rank-local slices of a replicated source
    /// must partition its contribution exactly once when forming these partials.
    /// Link rates are effective directional bytes/s. NVMe read, host-to-device
    /// DMA and collective are serialized in `t_xfer_ms`. HBM and ALU times are
    /// separate. No overlap, measured latency or protocol security is inferred.
    pub fn estimate(&self, work: ShardWork, rates: ShardRates) -> Result<ShardRoofline, CudaError> {
        let host_link_bytes = work
            .systematic_dma_bytes
            .checked_add(work.column_dma_bytes)
            .ok_or(invalid("per-rank host link byte count overflows"))?;
        match self.storage_tier {
            HostStorageTier::HostDramPinned if work.nvme_read_bytes != 0 => {
                return Err(invalid("pinned DRAM reads carry no online NVMe bytes"));
            }
            // Caller supplies the physical, page-rounded storage reads. They
            // can exceed the logical DMA payload for sparse or unaligned ranges.
            HostStorageTier::NvmeRaidDirectIo { .. }
                if work.nvme_read_bytes < work.column_dma_bytes
                    || work.nvme_read_bytes % NVME_PAGE_BYTES as u64 != 0 =>
            {
                return Err(invalid(
                    "NVMe reads must cover selected columns in whole 4-KiB pages",
                ));
            }
            _ => {}
        }
        let rounds = self.num_gpus.ilog2();
        let u1_send_bytes = work
            .u1_ext12_elements
            .checked_mul(48 * u64::from(rounds))
            .ok_or(invalid("per-rank collective byte count overflows"))?;
        let t_nvme_ms = time_ms(work.nvme_read_bytes, rates.nvme_bytes_per_sec)?;
        let t_host_link_ms = time_ms(host_link_bytes, rates.host_link_bytes_per_sec)?;
        let t_u1_ms = time_ms(u1_send_bytes, rates.nvlink_bytes_per_sec)?;
        Ok(ShardRoofline {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            host_link_bytes,
            u1_send_bytes,
            t_nvme_ms,
            t_host_link_ms,
            t_u1_ms,
            t_xfer_ms: t_nvme_ms + t_host_link_ms + t_u1_ms,
            t_hbm_ms: time_ms(work.hbm_bytes, rates.hbm_bytes_per_sec)?,
            t_alu_ms: time_ms(work.alu_ops, rates.alu_ops_per_sec)?,
        })
    }
}

/// Quantities for a single rank. Count the systematic host DMA only when
/// weights cross that link. Column bytes are the actual gathered payload after
/// deduplication. Physical storage reads include page and stripe overhead;
/// systematic weights may come from a separate host cache. The caller provides
/// the complete HBM traffic and ALU work for the modeled rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardWork {
    pub systematic_dma_bytes: u64,
    pub column_dma_bytes: u64,
    pub nvme_read_bytes: u64,
    pub u1_ext12_elements: u64,
    pub hbm_bytes: u64,
    pub alu_ops: u64,
}

/// Assumed sustainable per-rank rates. A resource with zero work may use 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardRates {
    pub nvme_bytes_per_sec: u64,
    pub host_link_bytes_per_sec: u64,
    pub nvlink_bytes_per_sec: u64,
    pub hbm_bytes_per_sec: u64,
    pub alu_ops_per_sec: u64,
}

/// Derived per-rank cost. The u1 send byte count also equals bytes received
/// on the opposite link direction. The slowest rank determines group latency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardRoofline {
    pub evidence: EvidenceClass,
    pub host_link_bytes: u64,
    pub u1_send_bytes: u64,
    pub t_nvme_ms: f64,
    pub t_host_link_ms: f64,
    pub t_u1_ms: f64,
    pub t_xfer_ms: f64,
    pub t_hbm_ms: f64,
    pub t_alu_ms: f64,
}

fn time_ms(units: u64, rate: u64) -> Result<f64, CudaError> {
    if units == 0 {
        return Ok(0.0);
    }
    if rate == 0 {
        return Err(invalid("a nonempty workload needs a positive throughput"));
    }
    Ok(1000.0 * units as f64 / rate as f64)
}

#[cfg(test)]
mod tests;
