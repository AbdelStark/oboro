use crate::{core, ir, moe, pcs, verifier};
#[cfg(feature = "proving")]
use crate::{cuda, prover};
use oboro_core::{ErrorCode, OboroErrorCode};
use std::fmt;

// Derive the conversion, source, and machine code from the same variant list.
macro_rules! wrapping_error {
    ($(#[$doc:meta])* pub enum $name:ident {
        $($(#[$attr:meta])* $variant:ident($inner:ty)),* $(,)?
    }) => {
        $(#[$doc])*
        #[non_exhaustive]
        pub enum $name {
            $($(#[$attr])* $variant($inner)),*
        }

        impl OboroErrorCode for $name {
            fn code(&self) -> ErrorCode {
                match self { $($(#[$attr])* Self::$variant(inner) => inner.code()),* }
            }
        }

        impl std::error::Error for $name {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                match self { $($(#[$attr])* Self::$variant(inner) => Some(inner)),* }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.code().fmt(f)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.code().as_str()).finish()
            }
        }

        $($(#[$attr])*
        impl From<$inner> for $name {
            fn from(inner: $inner) -> Self {
                Self::$variant(inner)
            }
        })*
    }
}

wrapping_error! {
    /// Commitment, opening, or masking failure.
    pub enum PcsError {
        Circle(pcs::CircleError),
        Udr(pcs::UdrError),
        Tail(pcs::TailError),
        Merkle(pcs::MerkleError),
        MaskLedger(pcs::MaskLedgerError),
    }
}

wrapping_error! {
    /// SDK error with a stable machine code and the original typed cause.
    pub enum OboroError {
        Wire(core::WireError),
        Transcript(core::TranscriptError),
        Span(core::SpanError),
        Pcs(PcsError),
        Ir(ir::IrError),
        NativeFp(ir::native_fp::NativeFpError),
        Moe(moe::MoeError),
        #[cfg(feature = "proving")]
        Cuda(cuda::CudaError),
        #[cfg(feature = "proving")]
        Epoch(prover::EpochError),
        #[cfg(feature = "proving")]
        Prover(prover::ProverError),
        Verify(verifier::VerifyError),
        Io(std::io::Error),
    }
}
