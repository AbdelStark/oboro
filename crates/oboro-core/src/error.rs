//! Stable machine-readable errors for SDK, CLI, and FFI callers.

use crate::{SpanError, TranscriptError, WireError};
use core::fmt;

/// One assigned entry in the machine error registry (specification §11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ErrorCode {
    name: &'static str,
    numeric: u32,
    exit: u8,
    retryable: bool,
}

impl ErrorCode {
    /// Canonical identifier, such as `OBR-WIRE-006`.
    pub const fn as_str(self) -> &'static str {
        self.name
    }
    /// Stable C-ABI/JSON integer, subsystem base plus suffix.
    pub const fn numeric_code(self) -> u32 {
        self.numeric
    }
    /// Process exit status for this error.
    pub const fn cli_exit_code(self) -> u8 {
        self.exit
    }
    /// Whether a retry with fresh operational state can resolve this failure.
    pub const fn is_retryable(self) -> bool {
        self.retryable
    }

    /// The epoch subsystem owns these numeric codes, including unassigned suffixes.
    pub const EPOCH_NAMESPACE: core::ops::RangeInclusive<u32> = 11_001..=11_099;
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

/// Stable classification independent of an error's human-readable message.
pub trait OboroErrorCode: std::error::Error {
    fn code(&self) -> ErrorCode;

    fn error_code(&self) -> &'static str {
        self.code().as_str()
    }
    fn numeric_code(&self) -> u32 {
        self.code().numeric_code()
    }
    fn cli_exit_code(&self) -> u8 {
        self.code().cli_exit_code()
    }
    fn is_retryable(&self) -> bool {
        self.code().is_retryable()
    }
}

// The registry allocates suffixes 001..099 in each subsystem.
const fn suffix_number(suffix: &str) -> u32 {
    let digits = suffix.as_bytes();
    assert!(
        digits.len() == 3
            && digits[0] == b'0'
            && digits[1].is_ascii_digit()
            && digits[2].is_ascii_digit()
    );
    (10 * (digits[1] - b'0') + (digits[2] - b'0')) as u32
}

macro_rules! registry {
    ($( $namespace:ident ($base:literal) { $( $id:ident: $n:literal, $exit:literal, $retry:literal; )+ } )+) => {
        impl ErrorCode {
            $($(
                pub const $id: Self = Self {
                    name: concat!("OBR-", stringify!($namespace), "-", $n),
                    numeric: $base + suffix_number($n),
                    exit: $exit,
                    retryable: $retry,
                };
            )+)+
            /// All assigned identifiers, including allocations for specified future failures.
            pub const ALL: &'static [Self] = &[$($(Self::$id,)+)+];
        }
    };
}

registry! {
    WIRE (1000) {
        WIRE_001: "001", 3, false;
        WIRE_002: "002", 3, false;
        WIRE_003: "003", 3, false;
        WIRE_004: "004", 3, false;
        WIRE_005: "005", 3, false;
        WIRE_006: "006", 3, false;
        WIRE_007: "007", 3, false;
        WIRE_008: "008", 3, false;
        WIRE_009: "009", 3, false;
        WIRE_010: "010", 3, false;
        WIRE_011: "011", 3, false;
        WIRE_012: "012", 3, false;
        WIRE_013: "013", 3, false;
        WIRE_014: "014", 3, false;
        WIRE_015: "015", 3, false;
    }
    TRAN (2000) {
        TRAN_001: "001", 1, false;
        TRAN_002: "002", 1, false;
        TRAN_003: "003", 1, false;
        TRAN_004: "004", 1, false;
        TRAN_005: "005", 1, false;
        TRAN_006: "006", 1, false;
        TRAN_007: "007", 1, false;
        TRAN_008: "008", 1, false;
        TRAN_009: "009", 1, false;
    }
    SPAN (3000) {
        SPAN_001: "001", 1, false;
    }
    PCS (4000) {
        PCS_001: "001", 1, false;
        PCS_002: "002", 1, false;
        PCS_003: "003", 1, false;
        PCS_004: "004", 1, false;
        PCS_005: "005", 1, false;
        PCS_006: "006", 1, false;
        PCS_007: "007", 1, false;
        PCS_008: "008", 1, false;
    }
    MASK (5000) {
        MASK_001: "001", 1, false;
        MASK_002: "002", 1, false;
        MASK_003: "003", 1, false;
        MASK_004: "004", 1, false;
        MASK_005: "005", 1, false;
        MASK_006: "006", 1, false;
        MASK_007: "007", 1, false;
    }
    IR (6000) {
        IR_001: "001", 1, false;
        IR_002: "002", 1, false;
        IR_003: "003", 1, false;
        IR_004: "004", 1, false;
        IR_005: "005", 1, false;
        IR_006: "006", 1, false;
        IR_007: "007", 1, false;
        IR_008: "008", 1, false;
        IR_009: "009", 1, false;
        IR_010: "010", 1, false;
        IR_011: "011", 5, false;
        IR_012: "012", 1, false;
        IR_013: "013", 1, false;
        IR_014: "014", 1, false;
        IR_015: "015", 1, false;
        IR_016: "016", 1, false;
        IR_017: "017", 1, false;
        IR_018: "018", 1, false;
        IR_019: "019", 1, false;
        IR_020: "020", 1, false;
        IR_021: "021", 1, false;
        IR_022: "022", 1, false;
        IR_023: "023", 1, false;
        IR_024: "024", 1, false;
        IR_025: "025", 1, false;
        IR_026: "026", 1, false;
    }
    MOE (7000) {
        MOE_001: "001", 1, false;
        MOE_002: "002", 1, false;
        MOE_003: "003", 1, false;
        MOE_004: "004", 1, false;
        MOE_005: "005", 1, false;
        MOE_006: "006", 1, false;
        MOE_007: "007", 1, false;
        MOE_008: "008", 1, false;
        MOE_009: "009", 1, false;
        MOE_010: "010", 1, false;
        MOE_011: "011", 1, false;
        MOE_012: "012", 1, false;
        MOE_013: "013", 1, false;
        MOE_014: "014", 1, false;
        MOE_015: "015", 1, false;
        MOE_016: "016", 1, false;
        MOE_017: "017", 1, false;
        MOE_018: "018", 1, false;
        MOE_019: "019", 1, false;
        MOE_020: "020", 1, false;
        MOE_021: "021", 1, false;
        MOE_022: "022", 1, false;
        MOE_023: "023", 1, false;
        MOE_024: "024", 1, false;
        MOE_025: "025", 1, false;
        MOE_026: "026", 1, false;
        MOE_027: "027", 1, false;
        MOE_028: "028", 1, false;
    }
    CUDA (8000) {
        CUDA_001: "001", 5, false;
        CUDA_002: "002", 5, false;
        CUDA_003: "003", 6, true;
        CUDA_004: "004", 6, true;
        CUDA_005: "005", 6, true;
        CUDA_006: "006", 6, false;
        CUDA_007: "007", 5, false;
    }
    PRVR (9000) {
        PRVR_001: "001", 4, false;
        PRVR_002: "002", 4, true;
        PRVR_003: "003", 1, false;
        PRVR_004: "004", 1, false;
        PRVR_005: "005", 4, true;
        PRVR_006: "006", 1, false;
        PRVR_007: "007", 5, true;
    }
    VRFY (10000) {
        VRFY_001: "001", 1, false;
        VRFY_002: "002", 1, false;
        VRFY_003: "003", 1, false;
        VRFY_004: "004", 1, false;
        VRFY_005: "005", 1, false;
        VRFY_006: "006", 1, false;
        VRFY_007: "007", 1, false;
        VRFY_008: "008", 1, false;
        VRFY_009: "009", 1, false;
        VRFY_010: "010", 1, false;
        VRFY_011: "011", 1, false;
        VRFY_012: "012", 1, false;
        VRFY_013: "013", 1, false;
        VRFY_020: "020", 1, false;
        VRFY_021: "021", 1, false;
        VRFY_025: "025", 1, false;
        VRFY_026: "026", 1, false;
    }
    EPCH (11000) {
        EPCH_001: "001", 5, true;
        EPCH_002: "002", 1, false;
        EPCH_003: "003", 5, false;
        EPCH_004: "004", 4, false;
        EPCH_005: "005", 1, false;
        EPCH_006: "006", 5, false;
    }
    CLI (12000) {
        CLI_001: "001", 2, false;
    }
    FFI (13000) {
        FFI_001: "001", 2, false;
        FFI_002: "002", 2, false;
        FFI_003: "003", 2, false;
        FFI_004: "004", 5, true;
        FFI_005: "005", 6, false;
        FFI_006: "006", 5, true;
    }
    AUDT (14000) {
        AUDT_001: "001", 1, false;
        AUDT_002: "002", 4, false;
    }
}

impl OboroErrorCode for SpanError {
    fn code(&self) -> ErrorCode {
        ErrorCode::SPAN_001
    }
}

impl OboroErrorCode for std::io::Error {
    fn code(&self) -> ErrorCode {
        ErrorCode::PRVR_005
    }
}

impl OboroErrorCode for WireError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::BufferTooShort { .. } => ErrorCode::WIRE_001,
            Self::InvalidMagic { .. } => ErrorCode::WIRE_002,
            Self::UnsupportedVersion { .. } => ErrorCode::WIRE_003,
            Self::UnknownProfile { .. } => ErrorCode::WIRE_004,
            Self::InvalidRegimeFlags { .. } => ErrorCode::WIRE_005,
            Self::NonZeroReservedByte { .. } => ErrorCode::WIRE_006,
            Self::MissingMandatoryZkTv0Flag => ErrorCode::WIRE_007,
            Self::PayloadLengthMismatch { .. } => ErrorCode::WIRE_008,
            Self::UnexpectedEof { .. }
            | Self::TrailingPayloadBytes { .. }
            | Self::TrailingSectionBytes { .. }
            | Self::ZeroElementWidth => ErrorCode::WIRE_009,
            Self::NonCanonicalM31 { .. } => ErrorCode::WIRE_010,
            Self::PayloadTooLarge { .. }
            | Self::PayloadExceedsMaxSize { .. }
            | Self::VectorLengthExceeded { .. } => ErrorCode::WIRE_011,
            Self::InvalidRegimeCombination { .. } => ErrorCode::WIRE_012,
            Self::UnexpectedSectionId { .. }
            | Self::UnexpectedSectionFlags { .. }
            | Self::NonZeroSectionReserved { .. } => ErrorCode::WIRE_013,
            Self::ProfileScalarWidthMismatch { .. } => ErrorCode::WIRE_014,
            Self::InvalidUtf8OrUri => ErrorCode::WIRE_015,
            Self::EvenCircleTail { .. } => ErrorCode::PCS_004,
        }
    }
}

impl OboroErrorCode for TranscriptError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::GrindForbiddenOnAlgebraicRound { .. } => ErrorCode::TRAN_001,
            Self::OpeningBeforePcsRoot { .. }
            | Self::HeaderNotBound
            | Self::InvalidStageTransition { .. }
            | Self::InvalidPcsLevel { .. }
            | Self::InvalidPcsInterlevel { .. } => ErrorCode::TRAN_002,
            Self::PublicPcsReductionRequired => ErrorCode::VRFY_013,
            Self::WorldBBudgetExceeded { .. } => ErrorCode::TRAN_003,
            Self::InsufficientPqQromSecurity { .. } => ErrorCode::TRAN_004,
            Self::LookupChallengeBeforeMuStack
            | Self::IncompletePushforwardRoots { .. }
            | Self::UnexpectedPushforwardRoot => ErrorCode::TRAN_005,
            Self::PrematureBatchRlcSqueeze { .. } | Self::EmptyClaimBatch => ErrorCode::TRAN_006,
            Self::ChallengeFieldMismatch { .. }
            | Self::DomainNotPowerOfTwo { .. }
            | Self::EmptyRegistrationWindow => ErrorCode::TRAN_007,
            Self::SamplingExhausted => ErrorCode::TRAN_008,
            Self::InvalidPcsError { .. } | Self::InvalidLiftFactor { .. } => ErrorCode::TRAN_009,
            Self::UnknownArithmeticProfile { .. } => ErrorCode::WIRE_004,
            Self::UnknownRegimeFlags { .. } => ErrorCode::WIRE_005,
        }
    }
}
