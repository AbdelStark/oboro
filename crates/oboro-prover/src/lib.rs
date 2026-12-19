//! CPU prover for a public single-matrix Exact-CQIS contraction.
//!
//! [`commit_model_cached`] keeps encoded columns in host memory for online openings.
//! [`commit_model_stream`] saves that space and [`prove_public_fixture`] makes a
//! second systematic weight scan after drawing the opening indices. The prover
//! keeps the [`CertifiedModelArtifact`]; a verifier needs only its public certificate,
//! an independently authorized statement and the proof bytes.
//!
//! [`bridge`] checks captured serving projections against an application's expected
//! matrix and inputs. [`certify`] reads bounded SafeTensors shards. Confidential
//! proving remains unavailable through [`prove_single_pass`].
//!
//! This Unix example uses OS entropy for fresh masks and salts. Its public fixture
//! geometry uses 32 coefficient slots, a 128-column domain and 871 opening draws.
//!
//! ```
//! # #[cfg(unix)] {
//! use oboro_core::{sha512, ArithmeticProfile, RegimeFlags};
//! use oboro_pcs::wire::SingleMatrixStatement;
//! use oboro_prover::{commit_model_cached, prove_public_fixture, PrivateStepWitness};
//!
//! let (rows, cols) = (8, 16);
//! let weights = vec![2_i8; rows * cols];
//! let model = commit_model_cached(
//!     ArithmeticProfile::ExactCqis12M31WorldB, RegimeFlags::default_zk_cached(),
//!     weights, rows, cols, 5, 2, 9, 4, 871,
//! )?;
//! let expected = SingleMatrixStatement {
//!     model: model.certificate.clone(), epoch_index: 0,
//!     public_io_digest: sha512(b"public matrix example"), world_b_numerator: 347_463,
//! };
//! let input = PrivateStepWitness { activations_i16: vec![3; cols], moe_router: None };
//! let proof = prove_public_fixture(&model, &expected, &input)?;
//! assert!(proof.starts_with(b"OBRO"));
//! # }
//! # Ok::<(), oboro_prover::ProverError>(())
//! ```

#![forbid(unsafe_code)]

use core::fmt;
use oboro_core::secret::{
    sample_uniform_ext, sample_uniform_m31, EntropyError, EntropySource, OsCsprng,
};
use oboro_core::{ErrorCode, OboroErrorCode};

pub mod bridge;
pub mod certify;
mod circle_rows;
pub use circle_rows::{encode_circle_extension_rows, StreamedCircleRows};
mod epoch;
pub mod native_projection;
mod observed;
use oboro_core::observability::{AuditChainError, ProverStage};
pub use observed::prove_public_fixture_with_observability;
mod pzk_io;
mod resident_gkr;
pub use resident_gkr::BackendRoundingProver;
mod storage;
mod zeroize;
pub use epoch::{EpochError, EpochLease, EpochStore, EpochStorePolicy};
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use epoch::{
    FsWalEpochStore, PreparationStatus, PreparingEpochStore, RotationPreparationKey,
    RotationSupervisor, RotationWindow,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use pzk_io::{
    PrivateApprovedProjection, PrivateApprovedSingletonModel, PrivateMatrixReference,
    PrivateSelfRegisteredSingletonModel, PrivateSingletonModelGeneration,
    PrivateSingletonModelRegistration, PrivateTokenAwaitingModelOpening, PrivateTokenDrawJournal,
    PrivateTokenDrawReservation, PrivateTokenOpeningGeneration, PrivateTokenPscBurn,
    PrivateTokenPscGeneration,
};
pub use pzk_io::{PrivateOutputChecks, PrivateTokenOpening, PrivateTokenPlan, PzkIoWitness};
use zeroize::SecretVec;

use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext12M31, ObroHeader, QromWorldBBudget, RegimeFlags,
    TranscriptError, M31, WORLD_B_C_LIFT,
};
use oboro_cuda::{CpuReferenceGpuBackend, CudaError, GpuKernelBackend};
use oboro_ir::{
    decompose_signed_digits_narrow,
    digit_rlc::{fold_digit_values, verify_narrow_digit_pair},
    IrError,
};
use oboro_moe::{MoeError, NUM_MAVERICK_EXPERTS};
use oboro_pcs::circle::CircleFftPlan;
use oboro_pcs::udr::require_policy3_security;
use oboro_pcs::wire::manifest::StorageRegime;
use oboro_pcs::wire::{
    begin_single_matrix_transcript, build_eq_table, eval_boolean_mle_ext12,
    eval_packed_stele_u_psc, hash_u1_rows, single_matrix_cap_depth, squeeze_digit_beta,
    supports_single_matrix_mode, PublicMatrixAnchor, Q44DeduplicatedProof,
    SingleMatrixCertificate as ObmCertificate, SingleMatrixProof as ObpProof,
    SingleMatrixStatement as PublicStatement, VerifyError, MODEL_MERKLE_SOURCE_ID,
};
use oboro_pcs::{
    combine_coupled_u1_row, validate_circle_randomizer_tail, CircleError, MaskLedger,
    MaskLedgerError, MaskPayload, MerkleError, RoundFunctional, SaltedMerkleTree512, SteleUMask,
    TailError, UdrError, WitnessMaskSlots, LEAF_SALT_BYTES,
};

#[derive(Debug)]
#[non_exhaustive]
pub enum ProverError {
    Shard(certify::ShardError),
    Audit(AuditChainError),
    /// Captured projection data did not match the independently expected request.
    ServingDriftDetected,
    Artifact(VerifyError),
    /// Confidential proving requires an admitted single-matrix privacy profile.
    ConfidentialProfileUnavailable,
    EntropyFailure(EntropyError),
    Transcript(TranscriptError),
    Udr(UdrError),
    Tail(TailError),
    Circle(CircleError),
    Merkle(MerkleError),
    MaskLedger(MaskLedgerError),
    Ir(IrError),
    NativeFp(oboro_ir::native_fp::NativeFpError),
    Moe(MoeError),
    Cuda(CudaError),
    Epoch(EpochError),
    InvalidGeometry {
        reason: &'static str,
    },
}

impl fmt::Display for ProverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shard(e) => write!(f, "model codeword read failed: {e}"),
            Self::Audit(e) => write!(f, "audit log error: {e}"),
            Self::ServingDriftDetected => f.write_str("serving projection drift detected"),
            Self::Artifact(e) => write!(f, "invalid proof artifact: {e}"),
            Self::ConfidentialProfileUnavailable => f.write_str(
                "confidential single-matrix proving requires an admitted privacy profile",
            ),
            Self::EntropyFailure(e) => write!(f, "prover entropy error: {e}"),
            Self::Udr(e) => write!(f, "PCS UDR soundness error: {e}"),
            Self::Transcript(e) => write!(f, "transcript error: {e}"),
            Self::Tail(e) => write!(f, "Circle tail error: {e}"),
            Self::Circle(e) => write!(f, "Circle error: {e}"),
            Self::Merkle(e) => write!(f, "Merkle error: {e}"),
            Self::MaskLedger(e) => write!(f, "MaskLedger error: {e}"),
            Self::Ir(e) => write!(f, "IR error: {e}"),
            Self::NativeFp(e) => e.fmt(f),
            Self::Moe(e) => write!(f, "MoE error: {e}"),
            Self::Cuda(e) => write!(f, "CUDA/GEMV error: {e}"),
            Self::Epoch(e) => write!(f, "epoch error: {e}"),
            Self::InvalidGeometry { reason } => write!(f, "invalid prover geometry: {reason}"),
        }
    }
}

impl std::error::Error for ProverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Shard(e) => e,
            Self::Audit(e) => e,
            Self::Artifact(e) => e,
            Self::EntropyFailure(e) => e,
            Self::Transcript(e) => e,
            Self::Udr(e) => e,
            Self::Tail(e) => e,
            Self::Circle(e) => e,
            Self::Merkle(e) => e,
            Self::MaskLedger(e) => e,
            Self::Ir(e) => e,
            Self::NativeFp(e) => e,
            Self::Moe(e) => e,
            Self::Cuda(e) => e,
            Self::Epoch(e) => e,
            Self::ConfidentialProfileUnavailable
            | Self::InvalidGeometry { .. }
            | Self::ServingDriftDetected => return None,
        })
    }
}

impl OboroErrorCode for ProverError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::Shard(e) => e.code(),
            Self::Audit(e) => e.code(),
            Self::ServingDriftDetected => ErrorCode::PRVR_004,
            Self::ConfidentialProfileUnavailable => ErrorCode::VRFY_013,
            Self::Artifact(e) => e.code(),
            Self::EntropyFailure(e) => e.code(),
            Self::Transcript(e) => e.code(),
            Self::Udr(e) => e.code(),
            Self::Tail(e) => e.code(),
            Self::Circle(e) => e.code(),
            Self::Merkle(e) => e.code(),
            Self::MaskLedger(e) => e.code(),
            Self::Ir(e) => e.code(),
            Self::NativeFp(e) => e.code(),
            Self::Moe(e) => e.code(),
            Self::Cuda(e) => e.code(),
            Self::Epoch(e) => e.code(),
            Self::InvalidGeometry { .. } => ErrorCode::PRVR_003,
        }
    }
}

impl From<certify::ShardError> for ProverError {
    fn from(error: certify::ShardError) -> Self {
        Self::Shard(error)
    }
}

impl From<VerifyError> for ProverError {
    fn from(error: VerifyError) -> Self {
        Self::Artifact(error)
    }
}

impl From<EntropyError> for ProverError {
    fn from(error: EntropyError) -> Self {
        Self::EntropyFailure(error)
    }
}

impl From<EpochError> for ProverError {
    fn from(error: EpochError) -> Self {
        Self::Epoch(error)
    }
}

impl From<UdrError> for ProverError {
    fn from(error: UdrError) -> Self {
        Self::Udr(error)
    }
}

impl From<TranscriptError> for ProverError {
    fn from(v: TranscriptError) -> Self {
        Self::Transcript(v)
    }
}
impl From<TailError> for ProverError {
    fn from(v: TailError) -> Self {
        Self::Tail(v)
    }
}
impl From<CircleError> for ProverError {
    fn from(v: CircleError) -> Self {
        Self::Circle(v)
    }
}
impl From<MerkleError> for ProverError {
    fn from(v: MerkleError) -> Self {
        Self::Merkle(v)
    }
}
impl From<MaskLedgerError> for ProverError {
    fn from(v: MaskLedgerError) -> Self {
        Self::MaskLedger(v)
    }
}
impl From<IrError> for ProverError {
    fn from(v: IrError) -> Self {
        Self::Ir(v)
    }
}
impl From<MoeError> for ProverError {
    fn from(v: MoeError) -> Self {
        Self::Moe(v)
    }
}
impl From<CudaError> for ProverError {
    fn from(v: CudaError) -> Self {
        Self::Cuda(v)
    }
}

impl From<oboro_ir::native_fp::NativeFpError> for ProverError {
    fn from(error: oboro_ir::native_fp::NativeFpError) -> Self {
        Self::NativeFp(error)
    }
}

/// Offline public-fixture model with the registered coefficients and salted authentication tree.
#[derive(Clone)]
pub struct CertifiedModelArtifact {
    pub certificate: ObmCertificate,
    /// Systematic quantized `s8` weights. Cached proofs read them once, stream proofs twice.
    pub weights_s8: Vec<i8>,
    /// Coefficient-form rows (`total_model_rows x 2^log_cols_c`) including odd `r_rand` tails and
    /// `(1 + P) * 12` epoch mask rows.
    pub coeff_rows: Vec<Vec<M31>>,
    /// Host L0 codeword (`N_0` columns) in cached mode, empty in stream mode.
    pub codeword_columns: Vec<Vec<M31>>,
    pub merkle_tree: SaltedMerkleTree512,
}

impl CertifiedModelArtifact {
    /// Erase and release the resident L0 columns after initializing an authenticated
    /// host shard. The registered Merkle tree, weights and coefficient rows remain
    /// available to [`prove_public_fixture_with_buffered_shard`].
    pub fn evict_cached_columns(&mut self) {
        drop(SecretVec::rows(core::mem::take(&mut self.codeword_columns)));
    }

    /// The caller has validated the certificate geometry and epoch. Check the
    /// backing dimensions before reading weights, tails, or this epoch's mask.
    fn checked_online_epoch_rows(
        &self,
        epoch: u32,
        c_len: usize,
        log_domain: u32,
        shard: Option<&certify::BufferedCodewordShard>,
    ) -> Result<&[Vec<M31>], ProverError> {
        let rows_j = self.certificate.rows_j as usize;
        if rows_j.checked_mul(self.certificate.cols_k as usize) != Some(self.weights_s8.len()) {
            return Err(ProverError::InvalidGeometry {
                reason: "weights_s8 length != rows_j * cols_k",
            });
        }
        let total_rows = self.certificate.total_model_rows();
        if self.coeff_rows.len() as u64 != total_rows {
            return Err(ProverError::InvalidGeometry {
                reason: "model coefficient row count differs from certificate",
            });
        }
        let epoch_start = rows_j + 12 * (1 + epoch as usize);
        let epoch_rows = &self.coeff_rows[epoch_start..epoch_start + 12];
        let cached = self.certificate.flags.contains(RegimeFlags::M_CACHED);
        let mask_rows = if cached {
            epoch_rows
        } else {
            &self.coeff_rows[rows_j..]
        };
        if self.coeff_rows[..rows_j]
            .iter()
            .chain(mask_rows)
            .any(|row| row.len() != c_len)
        {
            return Err(ProverError::InvalidGeometry {
                reason: "model coefficient row width differs from certificate",
            });
        }
        let expected_columns = if cached { 1usize << log_domain } else { 0 };
        if let Some(shard) = shard {
            if !cached {
                return Err(ProverError::InvalidGeometry {
                    reason: "a host codeword shard requires cached storage",
                });
            }
            shard.check_tree(&self.merkle_tree)?;
        } else if self.codeword_columns.len() != expected_columns {
            return Err(ProverError::InvalidGeometry {
                reason: "model codeword column count differs from certificate",
            });
        }
        let tree = &self.merkle_tree;
        if tree.depth() != log_domain
            || u64::from(tree.active_rows()) != total_rows
            || tree.source_id() != MODEL_MERKLE_SOURCE_ID
        {
            return Err(ProverError::InvalidGeometry {
                reason: "model Merkle tree metadata differs from certificate",
            });
        }
        if tree.root() != self.certificate.model_root {
            return Err(ProverError::InvalidGeometry {
                reason: "model Merkle root differs from certificate",
            });
        }
        Ok(epoch_rows)
    }
}

impl fmt::Debug for CertifiedModelArtifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Only the verifier-visible certificate supplies diagnostic dimensions.
        f.debug_struct("CertifiedModelArtifact")
            .field("profile", &self.certificate.profile)
            .field("rows_j", &self.certificate.rows_j)
            .field("cols_k", &self.certificate.cols_k)
            .field("q_open", &self.certificate.q_open)
            .field("payload", &"<REDACTED>")
            .finish()
    }
}

/// Router witness for expert-routing relations. The single-matrix prover rejects this input.
#[derive(Clone)]
pub struct MoeStepWitness {
    pub clamped_logits: [i64; NUM_MAVERICK_EXPERTS],
    pub winner_expert: usize,
    pub max_score: i64,
}

impl fmt::Debug for MoeStepWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MoeStepWitness")
            .field("expert_count", &NUM_MAVERICK_EXPERTS)
            .field("router_state", &"<REDACTED>")
            .finish()
    }
}

/// Private witness for a single-pass proving step.
#[derive(Clone)]
pub struct PrivateStepWitness {
    pub activations_i16: Vec<i16>,
    pub moe_router: Option<MoeStepWitness>,
}

impl fmt::Debug for PrivateStepWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // There is no public length bucket or routing declaration on this type.
        f.debug_struct("PrivateStepWitness")
            .field("witness", &"<REDACTED>")
            .finish()
    }
}

/// A contiguous draw assigns a fresh 64-byte salt to every leaf.
pub fn sample_leaf_salts(
    rng: &mut impl EntropySource,
    leaves: usize,
) -> Result<Vec<[u8; LEAF_SALT_BYTES]>, EntropyError> {
    let mut salts = vec![[0; LEAF_SALT_BYTES]; leaves];
    let bytes = salts.as_flattened_mut();
    if let Err(error) = rng.fill_bytes(bytes) {
        oboro_zeroize::zeroize_bytes(bytes);
        return Err(error);
    }
    Ok(salts)
}

/// Erase every earlier level if a later entropy draw fails. Successful
/// draws transfer to the PCS, which erases each salt with its tree.
pub fn sample_salt_levels(
    rng: &mut impl EntropySource,
    leaf_counts: impl IntoIterator<Item = usize>,
) -> Result<Vec<Vec<[u8; LEAF_SALT_BYTES]>>, EntropyError> {
    let mut levels = oboro_core::Redacted::new(Vec::new());
    for count in leaf_counts {
        levels
            .expose_secret_mut()
            .push(sample_leaf_salts(rng, count)?);
    }
    Ok(core::mem::take(levels.expose_secret_mut()))
}

fn validate_single_matrix_mode(
    profile: ArithmeticProfile,
    flags: RegimeFlags,
) -> Result<(), ProverError> {
    if supports_single_matrix_mode(profile, flags) {
        Ok(())
    } else {
        Err(ProverError::InvalidGeometry {
            reason: "single-matrix prover requires dense Exact-CQIS 12-M31 with ZK_TV0",
        })
    }
}

/// Certifies persistent quantized `s8` weights once offline (`OBRM` `.obm` + `M-Cached` host L0 codeword).
/// Each registration draws fresh OS entropy for its mask rows, odd tails, and leaf salts.
#[allow(clippy::too_many_arguments)]
pub fn commit_model_cached(
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    weights_s8: Vec<i8>,
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    r_rand: usize,
    epochs_p: usize,
    q_open: usize,
) -> Result<CertifiedModelArtifact, ProverError> {
    commit_model(
        StorageRegime::Cached,
        profile,
        flags,
        weights_s8,
        rows_j,
        cols_k,
        log_cols_c,
        blowup_bits,
        r_rand,
        epochs_p,
        q_open,
    )
}

/// Register a public matrix for two-pass model access. The offline commitment transiently
/// encodes the model. The returned artifact keeps the original hash tree, salts, masks and
/// tails and erases the encoded columns before returning.
#[allow(clippy::too_many_arguments)]
pub fn commit_model_stream(
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    weights_s8: Vec<i8>,
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    r_rand: usize,
    epochs_p: usize,
    q_open: usize,
) -> Result<CertifiedModelArtifact, ProverError> {
    commit_model(
        StorageRegime::Stream,
        profile,
        flags,
        weights_s8,
        rows_j,
        cols_k,
        log_cols_c,
        blowup_bits,
        r_rand,
        epochs_p,
        q_open,
    )
}

#[allow(clippy::too_many_arguments)]
fn commit_model(
    storage: StorageRegime,
    profile: ArithmeticProfile,
    flags: RegimeFlags,
    weights_s8: Vec<i8>,
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    r_rand: usize,
    epochs_p: usize,
    q_open: usize,
) -> Result<CertifiedModelArtifact, ProverError> {
    let weights_s8 = SecretVec::new(weights_s8);
    validate_single_matrix_mode(profile, flags)?;
    if flags.contains(RegimeFlags::M_CACHED) != (storage == StorageRegime::Cached) {
        return Err(ProverError::InvalidGeometry {
            reason: "registration storage mode differs from the M_CACHED flag",
        });
    }
    if weights_s8.len() != rows_j.saturating_mul(cols_k) {
        return Err(ProverError::InvalidGeometry {
            reason: "weights_s8 length != rows_j * cols_k",
        });
    }
    checked_obp_payload_bound(rows_j, cols_k, log_cols_c, blowup_bits, epochs_p, q_open)?;
    validate_circle_randomizer_tail(cols_k, r_rand, log_cols_c)?;

    let c_len = 1usize << log_cols_c;
    let log_domain = log_cols_c + blowup_bits;
    let total_rows = rows_j + 12 * (1 + epochs_p);

    let mut rng = OsCsprng::new()?;
    let mut coeff_rows = SecretVec::rows(vec![vec![M31::ZERO; c_len]; total_rows]);

    // 1. Systematic message rows [0..cols_k) + odd Circle randomizer tail [cols_k..cols_k + r_rand).
    for (j, row) in coeff_rows[..rows_j].iter_mut().enumerate() {
        for k in 0..cols_k {
            row[k] = M31::from_i64(i64::from(weights_s8[j * cols_k + k]));
        }
        for slot in &mut row[cols_k..cols_k + r_rand] {
            *slot = sample_uniform_m31(&mut rng)?;
        }
    }

    // 2. Multi-epoch `(1 + P) * 12` randomizer mask rows (`c_W` for registration + each online epoch).
    for mask_row in &mut coeff_rows[rows_j..] {
        for slot in &mut mask_row[..cols_k + r_rand] {
            *slot = sample_uniform_m31(&mut rng)?;
        }
    }

    // 3. Evaluate L0 codeword columns on Circle domain and build 64B-salted SHA-512 Merkle tree.
    let codeword_columns = encode_rows_to_columns(&coeff_rows, log_domain)?;
    let salts = sample_leaf_salts(&mut rng, codeword_columns.len())?;
    let merkle_tree = SaltedMerkleTree512::build(MODEL_MERKLE_SOURCE_ID, &codeword_columns, salts)
        .map_err(ProverError::Merkle)?;

    let certificate = ObmCertificate {
        profile,
        flags,
        rows_j: rows_j as u32,
        cols_k: cols_k as u32,
        log_cols_c: log_cols_c as u8,
        blowup_bits: blowup_bits as u8,
        r_rand: r_rand as u32,
        epochs_p: epochs_p as u32,
        q_open: q_open as u32,
        model_root: merkle_tree.root(),
    };

    Ok(CertifiedModelArtifact {
        certificate,
        weights_s8: weights_s8.into_vec(),
        coeff_rows: coeff_rows.into_vec(),
        codeword_columns: match storage {
            StorageRegime::Cached => codeword_columns.into_vec(),
            StorageRegime::Stream => Vec::new(),
        },
        merkle_tree,
    })
}

/// Requests confidential proving. The single-matrix protocol has no admitted privacy
/// profile, so this call returns [`ProverError::ConfidentialProfileUnavailable`].
pub fn prove_single_pass(
    _model: &CertifiedModelArtifact,
    _stmt: &PublicStatement,
    _witness: &PrivateStepWitness,
) -> Result<Vec<u8>, ProverError> {
    Err(ProverError::ConfidentialProfileUnavailable)
}

/// Proves one dense, cached Exact-CQIS contraction on public weights and inputs.
/// The verifier checks a numerical budget conditional on the declared numerator and PCS model.
/// The reference protocol offers no end-to-end confidentiality guarantee.
/// Every invocation samples fresh masks and salts from an OS-seeded generator.
pub fn prove_public_fixture_single_pass(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
) -> Result<Vec<u8>, ProverError> {
    if !model.certificate.flags.contains(RegimeFlags::M_CACHED) {
        return Err(ProverError::InvalidGeometry {
            reason: "single-pass proving requires cached model columns",
        });
    }
    prove_public_fixture(model, stmt, witness)
}

/// Prove a public single-matrix contraction using the storage regime in its certificate.
/// The caller manages the epoch lifetime. Use [`prove_public_fixture_with_epoch_store`]
/// for durable single-use reservations across calls.
/// The first systematic weight scan folds the matrix. After the PCS root and column draws,
/// M-Cached reads selected host columns and M-Stream makes a second systematic weight scan.
pub fn prove_public_fixture(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
) -> Result<Vec<u8>, ProverError> {
    prove_public_fixture_with_backend(model, stmt, witness, &CpuReferenceGpuBackend)
}

/// Prove the public fixture using registered host-file columns for the Q44
/// opening. The caller manages the epoch lifetime and may first erase the
/// resident L0 with [`CertifiedModelArtifact::evict_cached_columns`].
pub fn prove_public_fixture_with_buffered_shard(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    shard: &mut certify::BufferedCodewordShard,
) -> Result<Vec<u8>, ProverError> {
    prove_with_opening_budget(
        model,
        stmt,
        witness,
        &CpuReferenceGpuBackend,
        Some(shard),
        |_| {},
        public_fixture_budget,
    )
}

/// Generate the public single-matrix proof using the selected backend for its
/// weight contraction. The host executes the transcript, sumcheck and PCS.
/// This low-level entry point uses the caller-managed epoch lifetime.
pub fn prove_public_fixture_with_backend(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    backend: &dyn GpuKernelBackend,
) -> Result<Vec<u8>, ProverError> {
    prove_public_fixture_recording(model, stmt, witness, backend, |_| {})
}

fn prove_public_fixture_recording(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    backend: &dyn GpuKernelBackend,
    completed: impl FnMut(ProverStage),
) -> Result<Vec<u8>, ProverError> {
    prove_with_opening_budget(
        model,
        stmt,
        witness,
        backend,
        None,
        completed,
        public_fixture_budget,
    )
}

fn public_fixture_budget(numerator: u64, eps_pcs: f64) -> Result<(), ProverError> {
    QromWorldBBudget::evaluate_zero_pow_with_pcs(numerator, eps_pcs, WORLD_B_C_LIFT)?;
    require_policy3_security(eps_pcs)?;
    Ok(())
}

/// Reserve a generation-zero epoch, prove the public contraction, and durably record
/// SHA-512 of the exact proof bytes before returning them. A failed proof, mismatched
/// reservation, or completion error spends the reserved slot.
///
/// Pin one authoritative store to the registered model for its entire lifetime.
/// Starting a second journal, restoring an earlier snapshot, or using the low-level
/// unleased prover on the same registration can reuse its masks. A local WAL needs
/// explicit crash-only consent. The fixture has public inputs and weights.
pub fn prove_public_fixture_with_epoch_store(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    store: &dyn EpochStore,
    policy: EpochStorePolicy,
) -> Result<Vec<u8>, ProverError> {
    observed::prove_checked(model, stmt, witness, store, policy, None)
}

/// Generates a test proof for public weights and activations using reduced query counts.
/// Its concrete opening budget may fall below both numerical thresholds.
#[cfg(feature = "insecure-test-policy")]
pub fn prove_public_fixture_reduced_queries_for_testing(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
) -> Result<Vec<u8>, ProverError> {
    prove_with_opening_budget(
        model,
        stmt,
        witness,
        &CpuReferenceGpuBackend,
        None,
        |_| {},
        |numerator, eps_pcs| {
            QromWorldBBudget::zero_pow_error_bound(numerator, eps_pcs, WORLD_B_C_LIFT)?;
            Ok(())
        },
    )
}

/// Compatibility alias for the reduced-query public fixture generator.
#[cfg(feature = "insecure-test-policy")]
pub use prove_public_fixture_reduced_queries_for_testing as prove_reduced_queries_for_testing;

fn prove_with_opening_budget(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    backend: &dyn GpuKernelBackend,
    shard: Option<&mut certify::BufferedCodewordShard>,
    mut completed: impl FnMut(ProverStage),
    check_budget: impl FnOnce(u64, f64) -> Result<(), ProverError>,
) -> Result<Vec<u8>, ProverError> {
    if stmt.model != model.certificate {
        return Err(ProverError::InvalidGeometry {
            reason: "statement certificate differs from the certified model",
        });
    }
    validate_single_matrix_mode(stmt.model.profile, stmt.model.flags)?;
    if witness.moe_router.is_some() {
        return Err(ProverError::InvalidGeometry {
            reason: "the single-matrix relation cannot verify a router witness",
        });
    }

    let rows_j = model.certificate.rows_j as usize;
    let cols_k = model.certificate.cols_k as usize;
    let log_j = rows_j.trailing_zeros() as usize;
    let log_k = cols_k.trailing_zeros() as usize;
    let log_cols_c = u32::from(model.certificate.log_cols_c);
    checked_obp_payload_bound(
        rows_j,
        cols_k,
        log_cols_c,
        u32::from(model.certificate.blowup_bits),
        model.certificate.epochs_p as usize,
        model.certificate.q_open as usize,
    )?;
    if stmt.epoch_index >= model.certificate.epochs_p {
        return Err(EpochError::EpochBudgetExhausted {
            generation: 0,
            max_epochs_p: model.certificate.epochs_p,
        }
        .into());
    }
    let c_len = 1usize << log_cols_c;
    let log_domain = log_cols_c + u32::from(model.certificate.blowup_bits);
    let eps_pcs = model
        .certificate
        .pcs_error(c_len, 1usize << log_domain)
        .map_err(ProverError::Udr)?;
    check_budget(stmt.world_b_numerator, eps_pcs)?;

    let r_rand = model.certificate.r_rand as usize;
    let u_packed_len = 3 * log_k + 4;

    if witness.activations_i16.len() != cols_k {
        return Err(ProverError::InvalidGeometry {
            reason: "activation length differs from cols_k",
        });
    }
    validate_circle_randomizer_tail(cols_k, r_rand, log_cols_c)?;
    let anchor = PublicMatrixAnchor::from_statement(stmt)?;
    let epoch_mask_rows =
        model.checked_online_epoch_rows(stmt.epoch_index, c_len, log_domain, shard.as_deref())?;

    // 1. Decompose activations into narrow integer-pinned digits & quotients (`R1` `+p` guard).
    let mut d0_coeff = SecretVec::new(vec![M31::ZERO; c_len]);
    let mut d1_coeff = SecretVec::new(vec![M31::ZERO; c_len]);
    for (k, &x_i16) in witness.activations_i16.iter().enumerate() {
        let (d0, q0) = decompose_signed_digits_narrow(x_i16);
        verify_narrow_digit_pair(M31::from_i64(i64::from(x_i16)), d0, q0)?;
        d0_coeff[k] = M31::from_i64(d0);
        d1_coeff[k] = M31::from_i64(q0);
    }

    let epoch = u64::from(stmt.epoch_index);
    let req = 0; // the single-matrix relation has exactly one request
    let mut ledger = MaskLedger::new(epoch);
    let mut rng = OsCsprng::new()?;
    for slot in &mut d0_coeff[cols_k..cols_k + r_rand] {
        *slot = sample_uniform_m31(&mut rng)?;
    }
    let base0 = ledger.register(req, MaskPayload::BaseCoeffRow(d0_coeff.into_vec()));
    for slot in &mut d1_coeff[cols_k..cols_k + r_rand] {
        *slot = sample_uniform_m31(&mut rng)?;
    }
    let base1 = ledger.register(req, MaskPayload::BaseCoeffRow(d1_coeff.into_vec()));

    // 2. Sample `PSC(Y)` endpoint mask polynomials `c_d0`, `c_d1`, zero-sum `Stele-U(X)` + `PSC(Y)`,
    //    and subspace-matched OOD mask `R_ood`, registering every mask in `MaskLedger`.
    let mut digit_slot = || -> Result<_, EntropyError> {
        let row = sample_ext12_coeff_row(&mut rng, c_len, cols_k + r_rand)?;
        Ok(ledger.register(req, MaskPayload::CoeffRow(row.into_vec())))
    };
    let digit_slots = [digit_slot()?, digit_slot()?];
    let stele_slot = ledger.register(
        req,
        MaskPayload::SteleU(sample_plain_stele(&mut rng, log_k)?),
    );
    let tail_slot = ledger.register(
        req,
        MaskPayload::CoeffRow(
            sample_packed_suffix(&mut rng, log_k, c_len, cols_k, r_rand)?.into_vec(),
        ),
    );
    // The independent OOD row has exactly the same homogeneous subspace and
    // packing as U. Both rows use the same zero-claim sampler.
    let ood_stele = sample_plain_stele(&mut rng, log_k)?;
    let ood_tail = sample_packed_suffix(&mut rng, log_k, c_len, cols_k, r_rand)?;
    let ood_slot = ledger.register(
        req,
        MaskPayload::OodRow(pack_mask(ood_stele, ood_tail).into_vec()),
    );

    let model_mask_slot = ledger.register(
        req,
        MaskPayload::CoeffRow(extract_ext12_coeff_row(epoch_mask_rows)),
    );
    let wit_salts = sample_leaf_salts(&mut rng, 1usize << log_domain)?;
    let committed_witness = ledger.commit_witness_rows(
        epoch,
        req,
        WitnessMaskSlots {
            base: [base0, base1],
            digits: digit_slots,
            stele: stele_slot,
            packed_tail: tail_slot,
            ood: ood_slot,
        },
        log_domain,
        wit_salts,
    )?;
    let wit_root = committed_witness.root();
    completed(ProverStage::Phase1WitnessCommit);

    // The public matrix transcript binds a normalized length before any query is known.
    // The wire encoder writes the exact payload length once the compact openings exist.
    let header = ObroHeader::new(stmt.model.profile, stmt.model.flags, 0);
    let mut tr = begin_single_matrix_transcript(&header, &anchor, &wit_root)?;
    completed(ProverStage::IntakeAndTranscriptInit);

    let mut r_j = Vec::with_capacity(log_j);
    for bit in 0..log_j {
        r_j.push(tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'j', bit as u8])?);
    }
    let eq_rj = build_eq_table(&r_j);

    // 3. SINGLE-PASS `1.000x` Tensor-Core Split-Accumulator Weight Scan (`oboro-cuda`)!
    // Contracts `eq(r_j, .)` against `model.weights_s8` in ONE pass over systematic weights.
    let w_fold_msg =
        SecretVec::new(backend.tensor_core_split_gemv_ext12(&eq_rj, &model.weights_s8, cols_k)?);
    completed(ProverStage::SinglePassWeightGemv);

    if w_fold_msg.len() != cols_k {
        return Err(CudaError::KernelLaunchFailed {
            reason: "weight contraction returned an incorrect column count",
        }
        .into());
    }

    // Also fold the small `r_rand` Circle randomizer tail across `rows_j` so `u1_model` matches on all `N_0` cols.
    let mut w_fold_full = SecretVec::new(vec![Ext12M31::ZERO; c_len]);
    w_fold_full[..cols_k].copy_from_slice(&w_fold_msg);
    for (k, slot) in w_fold_full.iter_mut().enumerate().skip(cols_k).take(r_rand) {
        let mut acc = Ext12M31::ZERO;
        for (j, &eq_val) in eq_rj.iter().enumerate() {
            acc += eq_val.scale_m31(model.coeff_rows[j][k]);
        }
        *slot = acc;
    }

    // Compute PSC-blinded digit claims [y_0 + r_y0, y_1 + r_y1] (`TV = 0` even when activations == 0).
    let d0_coeff = SecretVec::new(ledger.consume_base_row_once(base0, epoch, req)?);
    let d1_coeff = SecretVec::new(ledger.consume_base_row_once(base1, epoch, req)?);
    let mut y0 = Ext12M31::ZERO;
    let mut y1 = Ext12M31::ZERO;
    for k in 0..cols_k {
        y0 += w_fold_msg[k].scale_m31(d0_coeff[k]);
        y1 += w_fold_msg[k].scale_m31(d1_coeff[k]);
    }
    let psc_tail = SecretVec::new(ledger.consume_row_once(tail_slot, epoch, req)?);
    let digit_claims = [y0 + psc_tail[2], y1 + psc_tail[3]];

    // Absorb blinded claims strictly before squeezing `beta` (`R2` guard).
    let beta = squeeze_digit_beta(&mut tr, digit_claims)?;
    let r_claim_comb = fold_digit_values(beta, &psc_tail[2..4])?;

    // Fold activations in SRAM: A_RLC[k] = d_0[k] + beta * d_1[k].
    let mut a_cur = SecretVec::new(
        (0..cols_k)
            .map(|k| Ext12M31::from_m31(d0_coeff[k]) + beta.scale_m31(d1_coeff[k]))
            .collect(),
    );
    let mut w_cur = w_fold_msg;

    // Consume `Stele-U` obligation once in `MaskLedger`.
    let stele_u = ledger.consume_stele_u_once(stele_slot, epoch, req)?;

    // 4. Masked Sumcheck over `k in {0, 1}^{log_k}` (`0` re-materialized virtual columns).
    let mut sumcheck_rounds = Vec::with_capacity(log_k);
    let mut r_k = Vec::with_capacity(log_k);

    for round_idx in 0..log_k {
        let half = a_cur.len() / 2;
        let mut f0 = Ext12M31::ZERO;
        let mut f1 = Ext12M31::ZERO;
        let mut f2 = Ext12M31::ZERO;
        // Boolean hypercube convention matching `build_eq_table`: bit 0 selects even/odd pair `(2*i, 2*i + 1)`.
        for i in 0..half {
            let a0 = a_cur[2 * i];
            let a1 = a_cur[2 * i + 1];
            let w0 = w_cur[2 * i];
            let w1 = w_cur[2 * i + 1];
            let a2 = a1 + a1 - a0;
            let w2 = w1 + w1 - w0;
            f0 += a0 * w0;
            f1 += a1 * w1;
            f2 += a2 * w2;
        }

        let mut prod_prev_rk = Ext12M31::ONE;
        for &r_prev in &r_k {
            prod_prev_rk *= r_prev;
        }
        let claim_mask_step = r_claim_comb * prod_prev_rk;

        let u_poly = SecretVec::new(stele_u.round_univariate(round_idx, &r_k));
        let u0 = eval_poly(&u_poly, Ext12M31::ZERO);
        let u1_eval = eval_poly(&u_poly, Ext12M31::ONE) + claim_mask_step;
        let u2 =
            eval_poly(&u_poly, Ext12M31::from_m31(M31::TWO)) + claim_mask_step + claim_mask_step;

        let evals = [f0 + u0, f1 + u1_eval, f2 + u2];
        sumcheck_rounds.push(evals);

        tr.absorb_ext12(b"sc_g0", evals[0])?;
        tr.absorb_ext12(b"sc_g1", evals[1])?;
        tr.absorb_ext12(b"sc_g2", evals[2])?;
        let r_round = tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'k', round_idx as u8])?;
        r_k.push(r_round);

        let one_minus = Ext12M31::ONE - r_round;
        let mut next_a = Vec::with_capacity(half);
        let mut next_w = Vec::with_capacity(half);
        for i in 0..half {
            next_a.push(a_cur[2 * i] * one_minus + a_cur[2 * i + 1] * r_round);
            next_w.push(w_cur[2 * i] * one_minus + w_cur[2 * i + 1] * r_round);
        }
        a_cur = SecretVec::new(next_a);
        w_cur = SecretVec::new(next_w);
    }

    let a_at_rk = a_cur[0];
    let w_at_rk = w_cur[0];

    // The packed U basis and its two digit blinds have one authorized opening.
    // Reassemble its row from the consumed allocations for the terminal checks.
    let u_row = pack_mask(stele_u, psc_tail);
    let c_d0 = SecretVec::new(ledger.consume_row_once(digit_slots[0], epoch, req)?);
    let c_d1 = SecretVec::new(ledger.consume_row_once(digit_slots[1], epoch, req)?);
    let c_w = SecretVec::new(ledger.consume_row_once(model_mask_slot, epoch, req)?);
    let r_ood_row = SecretVec::new(ledger.consume_ood_once(ood_slot, epoch, req)?);
    ledger.finalize_epoch()?;

    let c_d0_rk = eval_boolean_mle_ext12(&c_d0[..cols_k], &r_k);
    let c_d1_rk = eval_boolean_mle_ext12(&c_d1[..cols_k], &r_k);
    let c_a_rk = fold_digit_values(beta, &[c_d0_rk, c_d1_rk])?;
    let c_w_rk = eval_boolean_mle_ext12(&c_w[..cols_k], &r_k);

    let psc_y_poly = [
        a_at_rk * w_at_rk
            + eval_packed_stele_u_psc(&u_row[..u_packed_len], &r_k, Ext12M31::ZERO, beta),
        (a_at_rk + c_a_rk) * (w_at_rk + c_w_rk)
            + eval_packed_stele_u_psc(&u_row[..u_packed_len], &r_k, Ext12M31::ONE, beta),
        (a_at_rk + c_a_rk + c_a_rk) * (w_at_rk + c_w_rk + c_w_rk)
            + eval_packed_stele_u_psc(
                &u_row[..u_packed_len],
                &r_k,
                Ext12M31::from_m31(M31::TWO),
                beta,
            ),
    ];

    tr.absorb_ext12(b"psc_y0", psc_y_poly[0])?;
    tr.absorb_ext12(b"psc_y1", psc_y_poly[1])?;
    tr.absorb_ext12(b"psc_y2", psc_y_poly[2])?;
    let r_y = tr.squeeze_nonzero_ext::<Ext12M31>(ChallengePhase::Mask, b"psc_r_y")?;

    let delta_ood = eval_packed_stele_u_psc(&r_ood_row[..u_packed_len], &r_k, r_y, beta);
    tr.absorb_ext12(b"delta_ood", delta_ood)?;
    let gamma = tr.squeeze_nonzero_ext::<Ext12M31>(ChallengePhase::Mask, b"u_ood_gamma")?;

    // 6. Coupled Ligerito `u_1` rows (`MF-2`: never reveals unmasked `d_0, d_1, W_fold, U_row`).
    let u1_d0 = combine_coupled_u1_row(&[&d0_coeff[..]], &[Ext12M31::ONE], &c_d0, r_y)?;
    let u1_d1 = combine_coupled_u1_row(&[&d1_coeff[..]], &[Ext12M31::ONE], &c_d1, r_y)?;
    let u1_model: Vec<Ext12M31> = (0..c_len).map(|i| w_fold_full[i] + r_y * c_w[i]).collect();
    let u1_u: Vec<Ext12M31> = (0..c_len)
        .map(|i| u_row[i] + gamma * r_ood_row[i])
        .collect();

    let u1_barrier = hash_u1_rows(&u1_d0, &u1_d1, &u1_model, &u1_u);
    tr.absorb_pcs_level_root(0, b"u1_pcs_barrier", &u1_barrier)?;
    drop((c_d0, c_d1, c_w, u_row, r_ood_row));

    let query_indices = tr.squeeze_query_indices(
        0,
        b"l0_col_queries",
        committed_witness.domain_size(),
        model.certificate.q_open as usize,
    )?;

    let cap_depth = single_matrix_cap_depth(log_domain as u8);
    let model_opening = match shard {
        Some(shard) => shard.open_q44(&model.merkle_tree, &query_indices)?,
        None => model.open_model_columns(cap_depth, &query_indices)?,
    };
    let witness_opening = committed_witness.open_q44(cap_depth, &query_indices)?;
    completed(ProverStage::CoupledPcsOpeningAndQ44);
    let openings = Q44DeduplicatedProof {
        segments: vec![model_opening, witness_opening],
    };

    let proof = ObpProof {
        header,
        anchor,
        wit_root,
        digit_claims,
        sumcheck_rounds,
        psc_y_poly,
        delta_ood,
        u1_d0,
        u1_d1,
        u1_model,
        u1_u,
        openings,
    };

    Ok(proof.to_obp_bytes()?)
}

fn eval_poly(coeffs: &[Ext12M31], x: Ext12M31) -> Ext12M31 {
    let mut acc = Ext12M31::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn sample_ext12_coeff_row(
    rng: &mut impl EntropySource,
    c_len: usize,
    active_cols: usize,
) -> Result<SecretVec<Ext12M31>, EntropyError> {
    let mut row = SecretVec::new(vec![Ext12M31::ZERO; c_len]);
    for slot in &mut row[..active_cols] {
        *slot = sample_uniform_ext(rng)?;
    }
    Ok(row)
}

fn sample_plain_stele(
    rng: &mut impl EntropySource,
    log_k: usize,
) -> Result<SteleUMask<Ext12M31>, ProverError> {
    let mut free = SecretVec::new(vec![Ext12M31::ZERO; 2 * log_k]);
    for value in free.iter_mut() {
        *value = sample_uniform_ext(rng)?;
    }
    Ok(SteleUMask::homogeneous(
        vec![RoundFunctional::Plain { degree: 2 }; log_k],
        &free,
    )?)
}

/// The suffix contains the two PSC coefficients, the two digit-claim blinds,
/// zero padding up to the message width, and the odd Circle randomizer tail.
fn sample_packed_suffix(
    rng: &mut impl EntropySource,
    log_k: usize,
    c_len: usize,
    cols_k: usize,
    r_rand: usize,
) -> Result<SecretVec<Ext12M31>, EntropyError> {
    let prefix = 3 * log_k;
    // Reserve room for the prefix before sampling so inserting it later
    // cannot leave a previous allocation holding the sampled mask.
    let mut suffix = SecretVec::new(vec![Ext12M31::ZERO; c_len]);
    suffix.truncate(c_len - prefix);
    for slot in &mut suffix[..4] {
        *slot = sample_uniform_ext(rng)?;
    }
    for slot in &mut suffix[cols_k - prefix..cols_k + r_rand - prefix] {
        *slot = sample_uniform_ext(rng)?;
    }
    Ok(suffix)
}

fn pack_mask(stele: SteleUMask<Ext12M31>, mut suffix: SecretVec<Ext12M31>) -> SecretVec<Ext12M31> {
    let prefix = 3 * stele.round_polys().len();
    let suffix_len = suffix.len();
    suffix.resize(prefix + suffix_len, Ext12M31::ZERO);
    suffix.copy_within(..suffix_len, prefix);
    for (out, poly) in suffix[..prefix]
        .chunks_exact_mut(3)
        .zip(stele.round_polys())
    {
        out.copy_from_slice(poly);
    }
    suffix
}

fn extract_ext12_coeff_row(m31_rows_12: &[Vec<M31>]) -> Vec<Ext12M31> {
    let c_len = m31_rows_12[0].len();
    (0..c_len)
        .map(|col| {
            let mut limbs = [M31::ZERO; 12];
            for (slot, row) in limbs.iter_mut().zip(m31_rows_12.iter()) {
                *slot = row[col];
            }
            Ext12M31::from_m31_limbs(limbs)
        })
        .collect()
}

fn encode_rows_to_columns(
    coeff_rows: &[Vec<M31>],
    log_domain: u32,
) -> Result<SecretVec<Vec<M31>>, CircleError> {
    let plan = CircleFftPlan::new(log_domain)?;
    let n = plan.domain_size();
    let mut evals = SecretVec::new(vec![M31::ZERO; n]);
    let mut columns = SecretVec::rows(vec![vec![M31::ZERO; coeff_rows.len()]; n]);
    for (row_index, coeffs) in coeff_rows.iter().enumerate() {
        plan.forward_eval_m31(coeffs, &mut evals)?;
        for (column, &value) in columns.iter_mut().zip(evals.iter()) {
            column[row_index] = value;
        }
    }
    Ok(columns)
}

/// Check the maximum encoded size before constructing either commitment or scanning weights.
fn checked_obp_payload_bound(
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    epochs_p: usize,
    q_open: usize,
) -> Result<(), ProverError> {
    if q_open == 0 {
        return Err(UdrError::ZeroOpeningQueries.into());
    }
    oboro_pcs::wire::checked_obp_payload_bound(
        rows_j,
        cols_k,
        log_cols_c,
        blowup_bits,
        epochs_p,
        q_open,
    )
    .map_err(|reason| ProverError::InvalidGeometry { reason })?;
    SteleUMask::<Ext12M31>::validate_packing(log_cols_c + blowup_bits)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::WireLimits;
    use oboro_pcs::wire::{MAX_OPENINGS, MAX_U1_LOG_COLS};

    #[test]
    fn packed_plain_mask_shields_the_first_endpoint_and_matches_terminal_evaluation() {
        use oboro_pcs::wire::verify_stele_u_homogeneous_subspace;
        let v = |n: i64| Ext12M31::from_m31(M31::from_i64(n));
        // U(x,y) = (-2x)y + y. Its Boolean sum is zero, while its
        // first endpoint U(0,0) + U(0,1) equals one.
        let mask =
            SteleUMask::new_checked(vec![vec![v(0), v(-2), v(0)], vec![v(0), v(1), v(0)]]).unwrap();
        assert_eq!(mask.total_hypercube_sum(), v(0));
        assert_eq!(mask.round_univariate(0, &[])[0], v(1));
        let mut suffix = SecretVec::new(Vec::with_capacity(10));
        suffix.extend([v(0); 4]);
        let packed = pack_mask(mask, suffix);
        assert!(verify_stele_u_homogeneous_subspace(&packed, 2).is_ok());
        let eval = eval_packed_stele_u_psc(&packed, &[v(2), v(3)], v(0), v(0));
        assert_eq!(eval, v(-9));

        // This lies in the old unweighted kernel, but has true sum one.
        let obsolete = [v(0), v(-1), v(0), v(0), v(1), v(0)];
        assert!(verify_stele_u_homogeneous_subspace(&obsolete, 2).is_err());
    }

    #[test]
    fn a_failed_salt_level_aborts_the_whole_draw() {
        struct FailSecond(usize);
        impl EntropySource for FailSecond {
            fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
                self.0 += 1;
                dst.fill(42);
                if self.0 == 2 {
                    Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into())
                } else {
                    Ok(())
                }
            }
        }
        let mut rng = FailSecond(0);
        assert!(sample_salt_levels(&mut rng, [8, 4, 2]).is_err());
        assert_eq!(rng.0, 2);
    }

    #[test]
    fn small_mask_domains_fail_before_model_registration() {
        let result = commit_model_cached(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            vec![0; 16],
            1,
            16,
            5,
            1,
            1,
            1,
            8,
        );
        assert!(matches!(
            result,
            Err(ProverError::MaskLedger(
                MaskLedgerError::MaskCodeRateTooHigh {
                    mask_log_n: 6,
                    min_required: 7
                }
            ))
        ));
    }

    #[test]
    fn fft_columns_match_direct_commitment_inputs() {
        use oboro_pcs::{eval_circle_coeff_row, CirclePoint};

        let rows: Vec<Vec<_>> = (0..3u32)
            .map(|r| (0..8).map(|k| M31::new(173 * (r + 1) + k * k)).collect())
            .collect();
        let columns = encode_rows_to_columns(&rows, 5).unwrap();
        let domain = CirclePoint::standard_coset_domain(5).unwrap();
        let direct: Vec<Vec<_>> = domain
            .iter()
            .map(|&point| {
                rows.iter()
                    .map(|row| eval_circle_coeff_row(row, 3, point))
                    .collect()
            })
            .collect();
        assert_eq!(columns.as_slice(), &direct);
        let salts: Vec<_> = (0..32).map(|i| [i; LEAF_SALT_BYTES]).collect();
        let old_root = SaltedMerkleTree512::build(7, &direct, salts.clone())
            .unwrap()
            .root();
        let fft_root = SaltedMerkleTree512::build(7, &columns, salts)
            .unwrap()
            .root();
        assert_eq!(fft_root, old_root);
    }

    #[cfg(not(unix))]
    #[test]
    fn registration_fails_closed_without_a_supported_os_entropy_source() {
        let error = commit_model_cached(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            vec![0; 16],
            1,
            16,
            5,
            2,
            1,
            1,
            360,
        )
        .unwrap_err();
        assert_eq!(error.code(), ErrorCode::PRVR_001);
        assert!(matches!(error, ProverError::EntropyFailure(_)));
    }

    #[test]
    fn commitment_rejects_geometry_that_cannot_round_trip() {
        let limits = WireLimits::default();
        for (log_cols, blowup, epochs, queries, reason) in [
            (
                5,
                2,
                1,
                MAX_OPENINGS + 1,
                "q_open outside supported wire range",
            ),
            (5, 2, usize::MAX, 1, "model column exceeds wire row limit"),
            (
                5,
                2,
                limits.max_active_rows as usize / 12,
                1,
                "model column exceeds wire row limit",
            ),
            (
                5,
                2,
                5453,
                MAX_OPENINGS,
                "proof exceeds artifact byte limit",
            ),
            (
                u32::from(MAX_U1_LOG_COLS) + 1,
                2,
                1,
                1,
                "coefficient or Circle domain exceeds supported geometry",
            ),
            (
                5,
                u32::MAX,
                1,
                1,
                "coefficient or Circle domain exceeds supported geometry",
            ),
        ] {
            let result = commit_model_cached(
                ArithmeticProfile::ExactCqis12M31WorldB,
                RegimeFlags::default_zk_cached(),
                vec![0; 16],
                1,
                16,
                log_cols,
                blowup,
                1,
                epochs,
                queries,
            );
            assert!(
                matches!(result, Err(ProverError::InvalidGeometry { reason: got }) if got == reason)
            );
        }
    }
}
