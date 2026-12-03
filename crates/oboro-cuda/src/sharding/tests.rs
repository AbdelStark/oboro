use super::*;

const PINNED: HostStorageTier = HostStorageTier::HostDramPinned;
const RAID: HostStorageTier = HostStorageTier::NvmeRaidDirectIo {
    stripe_bytes: 64 * 1024,
    queue_depth: 32,
    bounce_ring_bytes: 1024 * 1024,
};

#[test]
fn each_routed_expert_has_one_owner_and_all_replicas_exist() {
    for gpus in [1, 4, 8] {
        let plan = MultiGpuShardPlan::new(gpus, PINNED).unwrap();
        assert_eq!(plan.num_gpus(), gpus);
        assert_eq!(plan.expert_partition_modulus(), u16::from(gpus));
        let mut owners = [0; 128];
        for rank in 0..gpus {
            assert!(plan
                .owns_projection(rank, MaverickProjection::DenseOrShared)
                .unwrap());
            let visits: Vec<_> = plan
                .routed_experts_to_scan(rank, MoeSubMode::MoePrivateZk, None)
                .unwrap()
                .collect();
            assert_eq!(visits.len(), 128 / usize::from(gpus));
            for expert in 0..128 {
                let owned = plan
                    .owns_projection(rank, MaverickProjection::RoutedExpert(expert))
                    .unwrap();
                assert_eq!(owned, visits.contains(&expert));
                owners[usize::from(expert)] += u8::from(owned);
            }
            // Exactly 0, 64 and 127 are publicly authorized by this layer.
            let touched = [1, 1 | (1 << 63)];
            let active: Vec<_> = plan
                .routed_experts_to_scan(rank, MoeSubMode::MoeActiveTouch, Some(touched))
                .unwrap()
                .collect();
            let expected: Vec<_> = [0, 64, 127]
                .into_iter()
                .filter(|e| e % gpus == rank)
                .collect();
            assert_eq!(active, expected);
            assert!(plan
                .routed_experts_to_scan(rank, MoeSubMode::MoePrivateZk, Some(touched))
                .is_err());
            assert!(plan
                .routed_experts_to_scan(rank, MoeSubMode::MoeActiveTouch, None)
                .is_err());
            assert!(plan
                .routed_experts_to_scan(rank, MoeSubMode::MoeActiveTouch, Some([0; 2]))
                .is_err());
            assert!(plan
                .routed_experts_to_scan(rank, MoeSubMode::DenseNone, None)
                .is_err());
        }
        assert_eq!(owners, [1; 128]);
        assert!(plan
            .owns_projection(gpus, MaverickProjection::DenseOrShared)
            .is_err());
        assert!(plan
            .owns_projection(0, MaverickProjection::RoutedExpert(128))
            .is_err());
        assert!(plan
            .routed_experts_to_scan(gpus, MoeSubMode::MoePrivateZk, None)
            .is_err());
    }
}

#[test]
fn plan_rejects_unsupported_geometry() {
    for gpus in [0, 2, 3, 5, 6, 7, 9] {
        assert!(MultiGpuShardPlan::new(gpus, RAID).is_err());
    }
    for (stripe_bytes, queue_depth, bounce_ring_bytes) in [
        (0, 1, 4096),
        (4095, 1, 4096),
        (4096, 0, 4096),
        (4096, 1, 0),
        (4096, 1, 8193),
    ] {
        assert!(MultiGpuShardPlan::new(
            1,
            HostStorageTier::NvmeRaidDirectIo {
                stripe_bytes,
                queue_depth,
                bounce_ring_bytes
            }
        )
        .is_err());
    }
}

#[test]
fn four_gpu_published_working_set_counts_double_buffer_once() {
    use GroupBuffering::{AsyncDouble, Single};
    let plan = MultiGpuShardPlan::new(4, RAID).unwrap();
    assert_eq!(plan.storage_tier(), RAID);
    assert_eq!(plan.hbm_cap_bytes_per_gpu(), 32_000_000_000);
    assert_eq!(plan.double_buffer_bytes_per_gpu(), 335_544_320);
    assert_eq!(B_ASYNC_TILE_SMEM_BYTES, 196_608);
    assert_eq!(plan.check_reference_hbm(1, AsyncDouble), Ok(13_255_223_450));
    assert_eq!(plan.check_reference_hbm(15, Single), Ok(31_710_161_050));
    for (groups, mode, bytes) in [
        (15, AsyncDouble, 32_045_705_370),
        (16, Single, 33_052_338_330),
    ] {
        assert_eq!(
            plan.check_reference_hbm(groups, mode),
            Err(CudaError::HbmBudgetExceeded {
                bytes_per_gpu: bytes,
                cap_bytes: 32_000_000_000
            })
        );
    }
    assert!(plan.check_reference_hbm(0, Single).is_err());
    assert!(MultiGpuShardPlan::new(8, RAID)
        .unwrap()
        .check_reference_hbm(1, Single)
        .is_err());
}

#[test]
fn transfers_charge_storage_dma_and_full_row_exchange_separately() {
    // Dense 8B joined-tail geometry, 33,792 rows × 616 distinct columns, 4 B each.
    let work = ShardWork {
        systematic_dma_bytes: 4096,
        column_dma_bytes: 33_792 * 616 * 4,
        nvme_read_bytes: 83_275_776,
        u1_ext12_elements: 7,
        hbm_bytes: 17,
        alu_ops: 31,
    };
    assert_eq!(work.column_dma_bytes, 83_263_488);
    let rates = ShardRates {
        nvme_bytes_per_sec: 1000,
        host_link_bytes_per_sec: 1000,
        nvlink_bytes_per_sec: 1000,
        hbm_bytes_per_sec: 1000,
        alu_ops_per_sec: 1000,
    };
    for (gpus, send) in [(1, 0), (4, 672), (8, 1008)] {
        let plan = MultiGpuShardPlan::new(gpus, RAID).unwrap();
        let est = plan.estimate(work, rates).unwrap();
        assert_eq!(est.u1_send_bytes, send);
        assert_eq!(est.host_link_bytes, 83_267_584);
        assert_eq!(est.t_xfer_ms, 83_275_776.0 + 83_267_584.0 + send as f64);
        assert_eq!(est.t_nvme_ms, 83_275_776.0);
        assert_eq!(est.t_host_link_ms, 83_267_584.0);
        assert_eq!(est.t_u1_ms, send as f64);
        assert_eq!((est.t_hbm_ms, est.t_alu_ms), (17.0, 31.0));
        assert_eq!(
            est.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );
        assert!(plan
            .estimate(
                ShardWork {
                    nvme_read_bytes: 0,
                    ..work
                },
                rates
            )
            .is_err());
        assert!(plan
            .estimate(
                ShardWork {
                    nvme_read_bytes: work.nvme_read_bytes + 1,
                    ..work
                },
                rates
            )
            .is_err());
        assert!(plan
            .estimate(
                work,
                ShardRates {
                    host_link_bytes_per_sec: 0,
                    ..rates
                }
            )
            .is_err());
        assert!(plan
            .estimate(
                ShardWork {
                    systematic_dma_bytes: u64::MAX,
                    ..work
                },
                rates
            )
            .is_err());
    }
    let plan = MultiGpuShardPlan::new(4, PINNED).unwrap();
    assert!(plan.estimate(work, rates).is_err());
    let work = ShardWork {
        nvme_read_bytes: 0,
        ..work
    };
    assert!(plan
        .estimate(
            ShardWork {
                u1_ext12_elements: u64::MAX,
                ..work
            },
            rates
        )
        .is_err());
    assert_eq!(
        plan.estimate(
            work,
            ShardRates {
                nvme_bytes_per_sec: 0,
                ..rates
            }
        )
        .unwrap()
        .t_nvme_ms,
        0.0
    );
}
