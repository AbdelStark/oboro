use oboro::core::{check_integer_span, TranscriptError, WireError};
use oboro::ir::IrError;
use oboro::moe::MoeError;
use oboro::pcs::{CircleError, MaskLedgerError, MerkleError, TailError, UdrError};
use oboro::{OboroError, OboroErrorCode, PcsError, VerifyError};
use std::error::Error;

fn wrap<W, E>(error: E) -> W
where
    W: From<E> + OboroErrorCode,
    E: OboroErrorCode + 'static,
{
    let code = error.code();
    let wrapped = W::from(error);
    assert_eq!(wrapped.code(), code);
    let source = wrapped.source().expect("wrapper must preserve its source");
    assert!(source.is::<E>());
    wrapped
}

#[test]
fn sdk_preserves_codes_and_typed_sources() {
    wrap::<OboroError, _>(WireError::NonZeroReservedByte { byte: 1 });
    wrap::<OboroError, _>(TranscriptError::HeaderNotBound);
    wrap::<OboroError, _>(check_integer_span(i128::MAX).unwrap_err());
    wrap::<OboroError, _>(IrError::DigitOutOfRange { digit: 512 });
    wrap::<OboroError, _>(MoeError::PushforwardResidueMismatch);
    let verify = wrap::<OboroError, _>(VerifyError::from(WireError::NonCanonicalM31 {
        raw: u32::MAX,
    }));
    assert_eq!(verify.error_code(), "OBR-WIRE-010");
    assert_eq!(verify.numeric_code(), 1010);
    assert_eq!(verify.cli_exit_code(), 3);
    assert!(!verify.is_retryable());
    assert!(verify.source().unwrap().source().unwrap().is::<WireError>());

    wrap::<OboroError, _>(wrap::<PcsError, _>(UdrError::ZeroOpeningQueries));
    wrap::<PcsError, _>(CircleError::AntipodalPole);
    wrap::<PcsError, _>(TailError::ZeroRandomizerTail);
    wrap::<PcsError, _>(MerkleError::RootMismatch);
    wrap::<PcsError, _>(MaskLedgerError::NonZeroInteriorConstantTerm { round: 0 });

    let io = wrap::<OboroError, _>(std::io::Error::other("private/backend/path"));
    assert_eq!(io.cli_exit_code(), 4);
    assert!(!io.to_string().contains("private"));
    assert!(!format!("{io:?}").contains("private"));
}

#[cfg(feature = "proving")]
#[test]
fn prover_preserves_codes_and_typed_sources() {
    use oboro::cuda::CudaError;
    use oboro::{EpochError, ProverError};

    let os_error = std::io::Error::from_raw_os_error(5);
    let entropy = wrap::<ProverError, _>(oboro::core::secret::EntropyError::from(os_error));
    assert_eq!(entropy.error_code(), "OBR-PRVR-001");
    assert_eq!(entropy.cli_exit_code(), 4);
    let os_source = entropy
        .source()
        .unwrap()
        .source()
        .unwrap()
        .downcast_ref::<std::io::Error>()
        .unwrap();
    assert_eq!(os_source.raw_os_error(), Some(5));

    let cuda = || CudaError::Int32AccumulatorOverflow {
        k_len: 65_794,
        max_safe_k: 65_793,
    };
    let epoch = || EpochError::EpochBudgetExhausted {
        generation: 0,
        max_epochs_p: 64,
    };
    wrap::<OboroError, _>(cuda());
    assert_eq!(wrap::<OboroError, _>(epoch()).cli_exit_code(), 5);
    assert_eq!(
        EpochError::RollbackDetected {
            observed_epoch: 1,
            expected_min_epoch: 2
        }
        .cli_exit_code(),
        1
    );
    wrap::<ProverError, _>(cuda());
    wrap::<ProverError, _>(epoch());
    wrap::<ProverError, _>(IrError::DigitOutOfRange { digit: 512 });
    wrap::<ProverError, _>(MoeError::PushforwardResidueMismatch);
    wrap::<ProverError, _>(TranscriptError::HeaderNotBound);
    wrap::<ProverError, _>(UdrError::ZeroOpeningQueries);
    wrap::<ProverError, _>(CircleError::AntipodalPole);
    wrap::<ProverError, _>(TailError::ZeroRandomizerTail);
    wrap::<ProverError, _>(MerkleError::RootMismatch);
    wrap::<ProverError, _>(MaskLedgerError::NonZeroInteriorConstantTerm { round: 0 });
    let prover = ProverError::InvalidGeometry {
        reason: "invalid test geometry",
    };
    assert!(prover.source().is_none());
    wrap::<OboroError, _>(prover);
}
