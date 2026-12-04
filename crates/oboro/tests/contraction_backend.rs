#![cfg(all(unix, feature = "proving"))]

use oboro::cuda::{CudaError, GpuKernelBackend};
use oboro::{
    commit_model_cached, prove_public_fixture_with_backend, ArithmeticProfile, Ext12M31,
    PrivateStepWitness, ProverError, PublicStatement, RegimeFlags, M31,
};

fn fixture() -> (
    oboro::CertifiedModelArtifact,
    PublicStatement,
    PrivateStepWitness,
) {
    let (rows, cols) = (16, 32);
    let weights = (0..rows * cols).map(|i| (i * 197 + 128) as i8).collect();
    let model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        weights,
        rows,
        cols,
        6,
        2,
        9,
        4,
        872,
    )
    .unwrap();
    let statement = PublicStatement {
        model: model.certificate.clone(),
        epoch_index: 0,
        public_io_digest: oboro::core::sha512(b"public matrix hardware parity"),
        world_b_numerator: 347_463,
    };
    (
        model,
        statement,
        PrivateStepWitness {
            activations_i16: (0..cols).map(|i| i as i16 - 16).collect(),
            moe_router: None,
        },
    )
}

#[test]
fn rejects_an_incomplete_contraction_from_a_backend() {
    struct Short;
    impl GpuKernelBackend for Short {
        fn tensor_core_split_gemv_ext12(
            &self,
            _: &[Ext12M31],
            _: &[i8],
            _: usize,
        ) -> Result<Vec<Ext12M31>, CudaError> {
            Ok(Vec::new())
        }
        fn lazy_dot_m31(&self, _: &[M31], _: &[M31]) -> M31 {
            unreachable!()
        }
    }
    let (model, statement, witness) = fixture();
    assert!(matches!(
        prove_public_fixture_with_backend(&model, &statement, &witness, &Short),
        Err(ProverError::Cuda(CudaError::KernelLaunchFailed { .. }))
    ));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a compiled sm_90a device image and an H100 at ordinal zero"]
fn verifies_a_public_proof_with_a_hopper_contraction() {
    let gpu = oboro::cuda::CudaKernelBackend::open(0).expect("H100 device required");
    assert_eq!(gpu.sm(), 90);
    assert!(gpu.name().contains("H100"));
    let (model, statement, witness) = fixture();
    let proof = prove_public_fixture_with_backend(&model, &statement, &witness, &gpu).unwrap();
    let report = oboro::verify_public_fixture_obp_bytes(&statement, &proof).unwrap();
    assert_eq!(report.proof_bytes, proof.len());
    assert_eq!(report.verified_queries, statement.model.q_open as usize);
    let attempt =
        oboro::hardware_promotion::assess_hardware_promotion(Some((&statement, &proof))).unwrap();
    let replay = attempt.replay.unwrap();
    assert_eq!(replay.candidate_proof_sha512, oboro::core::sha512(&proof));
    assert_eq!(replay.outcome, Err(oboro::ErrorCode::VRFY_013));
    assert_eq!(
        attempt.gates.cpu_replay,
        oboro::cuda::promotion::GateStatus::Failed
    );
    assert!(!attempt.gates.all_passed());
    println!(
        "{} produced a weight contraction for a {}-byte public proof; CPU verified {} query draws",
        gpu.name(),
        report.proof_bytes,
        report.verified_queries
    );
}

#[cfg(feature = "cuda")]
#[path = "support/interlevel.rs"]
mod interlevel;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a compiled sm_90a device image and an H100 at ordinal zero"]
fn verifies_two_level_proofs_with_hopper_encoded_commitments() {
    use oboro::cuda::CudaKernelBackend;
    use oboro_core::{Ext16M31, ExtensionField};

    fn gpu_columns<F: ExtensionField>(
        gpu: &CudaKernelBackend,
        log_domain: u32,
        width: usize,
        input: &[F],
    ) -> Vec<Vec<M31>> {
        let columns =
            oboro_prover::encode_circle_extension_rows(gpu, log_domain, width, input).unwrap();
        assert_eq!(columns, interlevel::cpu_columns(log_domain, width, input));
        println!(
            "{} matched {} M31 cells for Ext{}, {} rows, {} coefficients per row, {} domain points",
            gpu.name(),
            columns.iter().map(Vec::len).sum::<usize>(),
            F::DEGREE,
            input.len() / width,
            width,
            columns.len()
        );
        columns
    }

    let gpu = CudaKernelBackend::open(0).expect("H100 device required");
    assert_eq!(gpu.sm(), 90);
    assert!(gpu.name().contains("H100"));
    interlevel::check_two_levels::<Ext12M31>(
        ArithmeticProfile::ExactCqis12M31WorldB,
        1,
        8,
        |log, width, x| gpu_columns(&gpu, log, width, x),
    );
    interlevel::check_two_levels::<Ext16M31>(
        ArithmeticProfile::ExactCqis16M31Td,
        2,
        9,
        |log, width, x| gpu_columns(&gpu, log, width, x),
    );
}
