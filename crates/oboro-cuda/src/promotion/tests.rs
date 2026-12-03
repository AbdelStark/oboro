use super::*;

const SCOPE: WorkloadScope = WorkloadScope::Llama31_8B { tokens: 131_072 };
const DIGEST: [u8; 64] = [9; 64];
const GPU: DevicePeak = DevicePeak {
    rank: 0,
    peak_bytes: 32_000_000_000,
    capacity_bytes: 80_000_000_000,
};
const BANDWIDTH: GemvBandwidth = GemvBandwidth {
    source: TrafficSource::NsightComputeDramCounters,
    limbs: 48,
    r_tau: 2_048,
    achieved_hbm_bytes_per_sec: 700_000_000_000.0,
    reference_peak_bytes_per_sec: 1_000_000_000_000.0,
};
const TRAFFIC: GkrTraffic = GkrTraffic {
    source: TrafficSource::NsightComputeDramCounters,
    k_skip: 3,
    extension_degree: 12,
    elements: 1024,
    dram_bytes: 200 * 1024,
};

fn replay(scope: WorkloadScope, proof_sha512: [u8; 64], world_b_security_bits: f64) -> CpuReplay {
    CpuReplay::StrictAccepted {
        scope,
        proof_sha512,
        world_b_security_bits,
    }
}

// Values on the acceptance boundaries test predicate logic. The test emits no
// hardware evidence and does not execute a prover, device, profiler or verifier.
fn synthetic_inputs() -> GateInputs<'static> {
    GateInputs {
        workload: Some(SCOPE),
        expected_proof_sha512: Some(DIGEST),
        spills: Some(SpillObservation {
            coverage: SpillCoverage::CompleteProverImage,
            max_spill_bytes: 0,
        }),
        gemv_bandwidth: Some(BANDWIDTH),
        gkr_traffic: Some(TRAFFIC),
        peak_hbm: Some(PeakHbm {
            scope: SCOPE,
            source: ResidencySource::EndToEndCuMemGetInfo,
            num_gpus: 1,
            devices: &[GPU],
        }),
        cpu_replay: Some(replay(SCOPE, DIGEST, 128.0)),
    }
}

fn statuses(inputs: &GateInputs<'_>) -> [GateStatus; 5] {
    let a = PromotionGateChecker::assess(inputs);
    let values = [
        a.spills,
        a.gemv_bandwidth,
        a.gkr_traffic,
        a.peak_hbm,
        a.cpu_replay,
    ];
    assert_eq!(a.all_passed(), values == [GateStatus::Passed; 5]);
    values
}

fn assert_one(inputs: &GateInputs<'_>, index: usize, status: GateStatus) {
    let mut expected = [GateStatus::Passed; 5];
    expected[index] = status;
    assert_eq!(statuses(inputs), expected);
}

#[test]
fn five_predicates_at_exact_thresholds_and_each_missing_gate() {
    assert_eq!(statuses(&GateInputs::default()), [GateStatus::Missing; 5]);
    let input = synthetic_inputs();
    assert_eq!(statuses(&input), [GateStatus::Passed; 5]);
    let missing = [
        GateInputs {
            spills: None,
            ..input
        },
        GateInputs {
            gemv_bandwidth: None,
            ..input
        },
        GateInputs {
            gkr_traffic: None,
            ..input
        },
        GateInputs {
            peak_hbm: None,
            ..input
        },
        GateInputs {
            cpu_replay: None,
            ..input
        },
    ];
    for (gate, sample) in missing.iter().enumerate() {
        assert_one(sample, gate, GateStatus::Missing);
    }
}

#[test]
fn spills_require_full_kernel_coverage_and_no_loads_or_stores() {
    let mut input = synthetic_inputs();
    for (coverage, max_spill_bytes) in [
        (SpillCoverage::CompleteProverImage, 1),
        (SpillCoverage::KernelSubset, 0),
    ] {
        input.spills = Some(SpillObservation {
            coverage,
            max_spill_bytes,
        });
        assert_one(&input, 0, GateStatus::Failed);
    }
}

#[test]
fn gemv_needs_sustained_dram_counters_at_the_required_limb_count_and_r_tau() {
    let mut input = synthetic_inputs();
    for fraction in [
        f64::from_bits(0.70f64.to_bits() - 1),
        f64::NAN,
        f64::INFINITY,
        -0.01,
    ] {
        input.gemv_bandwidth = Some(GemvBandwidth {
            achieved_hbm_bytes_per_sec: fraction,
            reference_peak_bytes_per_sec: 1.0,
            ..BANDWIDTH
        });
        assert_one(&input, 1, GateStatus::Failed);
    }
    for (achieved, reference) in [
        (6_305_039_478_318_693.0, 9_007_199_254_740_991.0),
        (f64::from_bits(6), f64::from_bits(10)),
    ] {
        input.gemv_bandwidth = Some(GemvBandwidth {
            achieved_hbm_bytes_per_sec: achieved,
            reference_peak_bytes_per_sec: reference,
            ..BANDWIDTH
        });
        assert_one(&input, 1, GateStatus::Failed);
    }
    input.gemv_bandwidth = Some(GemvBandwidth {
        achieved_hbm_bytes_per_sec: f64::from_bits(7),
        reference_peak_bytes_per_sec: f64::from_bits(10),
        ..BANDWIDTH
    });
    assert!(PromotionGateChecker::assess(&input).all_passed());
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
        input.gemv_bandwidth = Some(GemvBandwidth {
            reference_peak_bytes_per_sec: rate,
            ..BANDWIDTH
        });
        assert_one(&input, 1, GateStatus::Failed);
    }
    for g in [
        GemvBandwidth {
            limbs: 12,
            ..BANDWIDTH
        },
        GemvBandwidth {
            r_tau: 0,
            ..BANDWIDTH
        },
        GemvBandwidth {
            r_tau: 2049,
            ..BANDWIDTH
        },
        GemvBandwidth {
            source: TrafficSource::ModeledOrEmulated,
            ..BANDWIDTH
        },
    ] {
        input.gemv_bandwidth = Some(g);
        assert_one(&input, 1, GateStatus::Failed);
    }
    input.gemv_bandwidth = Some(GemvBandwidth {
        achieved_hbm_bytes_per_sec: BANDWIDTH.reference_peak_bytes_per_sec * 1.0001,
        r_tau: 1,
        ..BANDWIDTH
    });
    assert!(PromotionGateChecker::assess(&input).all_passed());
}

#[test]
fn fused_gkr_requires_nonempty_12_m31_run_and_nsight_measured_traffic() {
    let mut input = synthetic_inputs();
    // This single excess byte vanishes if the gate converts the counters to f64.
    let elements = 1u64 << 46;
    input.gkr_traffic = Some(GkrTraffic {
        elements,
        dram_bytes: 200 * elements + 1,
        ..TRAFFIC
    });
    assert_one(&input, 2, GateStatus::Failed);
    input.gkr_traffic = Some(GkrTraffic {
        elements,
        dram_bytes: 200 * elements,
        ..TRAFFIC
    });
    assert!(PromotionGateChecker::assess(&input).all_passed());
    input.gkr_traffic = Some(GkrTraffic {
        elements: u64::MAX,
        dram_bytes: u64::MAX,
        ..TRAFFIC
    });
    assert!(PromotionGateChecker::assess(&input).all_passed());
    for g in [
        GkrTraffic {
            extension_degree: 16,
            ..TRAFFIC
        },
        GkrTraffic {
            k_skip: 2,
            ..TRAFFIC
        },
        GkrTraffic {
            elements: 0,
            ..TRAFFIC
        },
        GkrTraffic {
            source: TrafficSource::OtherDeviceDramCounters,
            ..TRAFFIC
        },
        GkrTraffic {
            source: TrafficSource::ModeledOrEmulated,
            ..TRAFFIC
        },
    ] {
        input.gkr_traffic = Some(g);
        assert_one(&input, 2, GateStatus::Failed);
    }
    input.gkr_traffic = Some(GkrTraffic {
        dram_bytes: 0,
        ..TRAFFIC
    });
    assert!(PromotionGateChecker::assess(&input).all_passed());
}

#[test]
fn end_to_end_peak_for_every_rank_satisfies_both_integer_caps() {
    let mut input = synthetic_inputs();
    let peaks = input.peak_hbm.unwrap();
    for gpu in [
        DevicePeak {
            peak_bytes: 32_000_000_001,
            capacity_bytes: u64::MAX,
            ..GPU
        },
        DevicePeak {
            capacity_bytes: 79_999_999_999,
            ..GPU
        },
        DevicePeak {
            peak_bytes: 0,
            ..GPU
        },
        DevicePeak {
            capacity_bytes: 0,
            ..GPU
        },
        DevicePeak {
            peak_bytes: u64::MAX,
            capacity_bytes: u64::MAX,
            ..GPU
        },
    ] {
        assert_one(
            &GateInputs {
                peak_hbm: Some(PeakHbm {
                    devices: &[gpu],
                    ..peaks
                }),
                ..input
            },
            3,
            GateStatus::Failed,
        );
    }
    let devices = [
        DevicePeak { rank: 3, ..GPU },
        DevicePeak { rank: 2, ..GPU },
        DevicePeak { rank: 0, ..GPU },
        DevicePeak { rank: 1, ..GPU },
    ];
    let full = PeakHbm {
        num_gpus: 4,
        devices: &devices,
        ..peaks
    };
    assert!(PromotionGateChecker::assess(&GateInputs {
        peak_hbm: Some(full),
        ..input
    })
    .all_passed());
    for bad in [
        PeakHbm {
            devices: &devices[..3],
            ..full
        },
        PeakHbm {
            num_gpus: 2,
            devices: &devices[..2],
            ..full
        },
        PeakHbm {
            devices: &[GPU; 4],
            ..full
        },
        PeakHbm {
            source: ResidencySource::PartialOrModeled,
            ..full
        },
        PeakHbm {
            scope: WorkloadScope::KernelOnly,
            ..full
        },
        PeakHbm {
            scope: WorkloadScope::Maverick {
                batch: 1,
                tokens: 1024,
            },
            ..full
        },
    ] {
        input.peak_hbm = Some(bad);
        assert_one(&input, 3, GateStatus::Failed);
    }
    let off_by_one = DevicePeak {
        rank: 1,
        capacity_bytes: 18,
        peak_bytes: 8,
    };
    let devices = [
        GPU,
        off_by_one,
        DevicePeak { rank: 2, ..GPU },
        DevicePeak { rank: 3, ..GPU },
    ];
    assert_one(
        &GateInputs {
            peak_hbm: Some(PeakHbm {
                devices: &devices,
                ..full
            }),
            ..input
        },
        3,
        GateStatus::Failed,
    );
}

#[test]
fn strict_replay_binds_digest_cpu_policy_and_exact_production_scope() {
    let mut input = synthetic_inputs();
    for outcome in [
        CpuReplay::StrictRejected,
        CpuReplay::PublicFixtureOnly,
        replay(WorkloadScope::PublicMatrixFixture, DIGEST, 128.0),
        replay(SCOPE, [8; 64], 128.0),
        replay(SCOPE, DIGEST, f64::from_bits(128f64.to_bits() - 1)),
        replay(SCOPE, DIGEST, f64::NAN),
        replay(SCOPE, DIGEST, f64::INFINITY),
        replay(
            WorkloadScope::Maverick {
                batch: 64,
                tokens: 131_072,
            },
            DIGEST,
            128.0,
        ),
    ] {
        input.cpu_replay = Some(outcome);
        assert_one(&input, 4, GateStatus::Failed);
    }
    assert_one(
        &GateInputs {
            expected_proof_sha512: None,
            ..synthetic_inputs()
        },
        4,
        GateStatus::Failed,
    );
}

#[test]
fn even_consistent_observations_require_the_declared_rfc_workload_geometry() {
    for (scope, admitted) in [
        (WorkloadScope::PublicMatrixFixture, false),
        (WorkloadScope::KernelOnly, false),
        (WorkloadScope::Llama31_8B { tokens: 131_071 }, false),
        (
            WorkloadScope::Maverick {
                batch: 0,
                tokens: 1024,
            },
            false,
        ),
        (
            WorkloadScope::Maverick {
                batch: 65,
                tokens: 1024,
            },
            false,
        ),
        (
            WorkloadScope::Maverick {
                batch: 1,
                tokens: 1023,
            },
            false,
        ),
        (
            WorkloadScope::Maverick {
                batch: 1,
                tokens: 131_073,
            },
            false,
        ),
        (
            WorkloadScope::Maverick {
                batch: 1,
                tokens: 1024,
            },
            true,
        ),
        (
            WorkloadScope::Maverick {
                batch: 64,
                tokens: 131_072,
            },
            true,
        ),
    ] {
        let mut input = synthetic_inputs();
        input.workload = Some(scope);
        input.peak_hbm.as_mut().unwrap().scope = scope;
        input.cpu_replay = Some(replay(scope, DIGEST, 128.0));
        let assessed = PromotionGateChecker::assess(&input);
        let expected = if admitted {
            GateStatus::Passed
        } else {
            GateStatus::Failed
        };
        assert_eq!(
            (assessed.cpu_replay, assessed.peak_hbm),
            (expected, expected)
        );
        assert_eq!(assessed.all_passed(), admitted);
    }
}

#[test]
fn diagnostics_distinguish_absence_scope_invalid_data_thresholds_and_replay() {
    use GateFailureReason as Reason;
    use PromotionGate as Gate;
    let input = synthetic_inputs();
    let mut broken = input;
    broken.spills.as_mut().unwrap().coverage = SpillCoverage::KernelSubset;
    broken
        .gemv_bandwidth
        .as_mut()
        .unwrap()
        .reference_peak_bytes_per_sec = f64::NAN;
    broken.gkr_traffic.as_mut().unwrap().dram_bytes += 1;
    broken.peak_hbm = None;
    broken.cpu_replay = Some(CpuReplay::StrictRejected);
    let assessment = PromotionGateChecker::assess(&broken);
    for (gate, reason) in [
        (Gate::Spills, Some(Reason::WrongScope)),
        (Gate::GemvBandwidth, Some(Reason::InvalidMetadata)),
        (Gate::GkrTraffic, Some(Reason::ThresholdNotMet)),
        (Gate::PeakHbm, None),
        (Gate::CpuReplay, Some(Reason::StrictReplayRejected)),
    ] {
        assert_eq!(assessment.failure_reason(gate), reason);
        assert!(PromotionGateChecker::assess(&input)
            .failure_reason(gate)
            .is_none());
    }
    for (replay, reason) in [
        (CpuReplay::PublicFixtureOnly, Reason::WrongScope),
        (replay(SCOPE, [8; 64], 128.0), Reason::ProofDigestMismatch),
        (
            replay(SCOPE, DIGEST, f64::INFINITY),
            Reason::InvalidMetadata,
        ),
        (replay(SCOPE, DIGEST, 127.0), Reason::ThresholdNotMet),
    ] {
        let result = PromotionGateChecker::assess(&GateInputs {
            cpu_replay: Some(replay),
            ..input
        });
        assert_eq!(result.failure_reason(Gate::CpuReplay), Some(reason));
    }
}
