//! Single-pass `1.000x` `Regime M-Cached` prover engine combining `JointClaimBatch + Digit-RLC`,
//! `Stele-U(X) + PSC(Y)` `MaskLedger` zero-materialization ZK (`TV = 0`), and `Policy 3 D/3` UDR
//! Circle-Ligerito openings into real `.obm` (`OBRM`) and `.obp` (`OBRO`) binary artifacts.

#![forbid(unsafe_code)]

use core::fmt;
use oboro_core::secret::{
    sample_uniform_ext, sample_uniform_m31, EntropyError, EntropySource, OsCsprng,
};
use oboro_core::{ErrorCode, OboroErrorCode};

mod epoch;
mod zeroize;
pub use epoch::EpochError;
use zeroize::SecretVec;

use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext12M31, ObroHeader, QromWorldBBudget, RegimeFlags,
    TranscriptError, WireLimits, M31, WIRE_HEADER_LEN, WORLD_B_C_LIFT,
};
use oboro_cuda::{CpuReferenceGpuBackend, CudaError, GpuKernelBackend};
use oboro_ir::{decompose_signed_digits_narrow, digit_rlc::verify_narrow_digit_pair, IrError};
use oboro_moe::{MoeError, NUM_MAVERICK_EXPERTS};
use oboro_pcs::circle::CircleFftPlan;
use oboro_pcs::udr::require_policy3_security;
use oboro_pcs::wire::{
    begin_single_matrix_transcript, build_eq_table, eval_boolean_mle_ext12,
    eval_packed_stele_u_psc, hash_u1_rows, squeeze_digit_beta, supports_single_matrix_mode,
    ObmCertificate, ObpProof, OpenedColumnPair, PublicStatement, MAX_OPENINGS, MAX_U1_LOG_COLS,
    MODEL_MERKLE_SOURCE_ID, WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID,
};
use oboro_pcs::{
    validate_circle_randomizer_tail, CircleError, MaskLedger, MaskLedgerError, MerkleError,
    SaltedMerkleTree512, SteleUMask, TailError, UdrError, LEAF_SALT_BYTES,
};

#[derive(Debug)]
#[non_exhaustive]
pub enum ProverError {
    EntropyFailure(EntropyError),
    Transcript(TranscriptError),
    Udr(UdrError),
    Tail(TailError),
    Circle(CircleError),
    Merkle(MerkleError),
    MaskLedger(MaskLedgerError),
    Ir(IrError),
    Moe(MoeError),
    Cuda(CudaError),
    Epoch(EpochError),
    InvalidGeometry { reason: &'static str },
}

impl fmt::Display for ProverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EntropyFailure(e) => write!(f, "prover entropy error: {e}"),
            Self::Udr(e) => write!(f, "PCS UDR soundness error: {e}"),
            Self::Transcript(e) => write!(f, "transcript error: {e}"),
            Self::Tail(e) => write!(f, "Circle tail error: {e}"),
            Self::Circle(e) => write!(f, "Circle error: {e}"),
            Self::Merkle(e) => write!(f, "Merkle error: {e}"),
            Self::MaskLedger(e) => write!(f, "MaskLedger error: {e}"),
            Self::Ir(e) => write!(f, "IR error: {e}"),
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
            Self::EntropyFailure(e) => e,
            Self::Transcript(e) => e,
            Self::Udr(e) => e,
            Self::Tail(e) => e,
            Self::Circle(e) => e,
            Self::Merkle(e) => e,
            Self::MaskLedger(e) => e,
            Self::Ir(e) => e,
            Self::Moe(e) => e,
            Self::Cuda(e) => e,
            Self::Epoch(e) => e,
            Self::InvalidGeometry { .. } => return None,
        })
    }
}

impl OboroErrorCode for ProverError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::EntropyFailure(e) => e.code(),
            Self::Transcript(e) => e.code(),
            Self::Udr(e) => e.code(),
            Self::Tail(e) => e.code(),
            Self::Circle(e) => e.code(),
            Self::Merkle(e) => e.code(),
            Self::MaskLedger(e) => e.code(),
            Self::Ir(e) => e.code(),
            Self::Moe(e) => e.code(),
            Self::Cuda(e) => e.code(),
            Self::Epoch(e) => e.code(),
            Self::InvalidGeometry { .. } => ErrorCode::PRVR_003,
        }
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

/// Persistent offline model artifact (`Regime M-Cached`: host NVMe/DRAM L0 codeword, `0 B` GPU HBM).
#[derive(Clone)]
pub struct CertifiedModelArtifact {
    pub certificate: ObmCertificate,
    /// Systematic quantized `s8` weights (`rows_j * cols_k`) scanned `1.000x` once per proof/batch.
    pub weights_s8: Vec<i8>,
    /// Coefficient-form rows (`total_model_rows x 2^log_cols_c`) including odd `r_rand` tails and
    /// `(1 + P) * 12` epoch mask rows.
    pub coeff_rows: Vec<Vec<M31>>,
    /// Host `M-Cached` L0 codeword columns (`N_0` columns) + salted `SHA-512` Merkle tree.
    pub codeword_columns: Vec<Vec<M31>>,
    pub merkle_tree: SaltedMerkleTree512,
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
fn sample_leaf_salts(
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

fn validate_single_matrix_mode(
    profile: ArithmeticProfile,
    flags: RegimeFlags,
) -> Result<(), ProverError> {
    if supports_single_matrix_mode(profile, flags) {
        Ok(())
    } else {
        Err(ProverError::InvalidGeometry {
            reason: "single-matrix prover requires dense M-Cached Exact-CQIS 12-M31 with ZK_TV0",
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
    let weights_s8 = SecretVec::new(weights_s8);
    validate_single_matrix_mode(profile, flags)?;
    if !rows_j.is_power_of_two() || !cols_k.is_power_of_two() {
        return Err(ProverError::InvalidGeometry {
            reason: "rows_j and cols_k must be powers of two",
        });
    }
    if weights_s8.len() != rows_j.saturating_mul(cols_k) {
        return Err(ProverError::InvalidGeometry {
            reason: "weights_s8 length != rows_j * cols_k",
        });
    }
    checked_obp_payload_len(rows_j, cols_k, log_cols_c, blowup_bits, epochs_p, q_open)?;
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
        codeword_columns: codeword_columns.into_vec(),
        merkle_tree,
    })
}

/// Proves one dense, cached Exact-CQIS linear contraction and enforces the concrete
/// World B and Policy 3 soundness budgets before scanning the model weights.
/// Every invocation samples fresh masks and salts from an OS-seeded generator.
pub fn prove_single_pass(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
) -> Result<Vec<u8>, ProverError> {
    prove_with_opening_budget(model, stmt, witness, |numerator, eps_pcs| {
        QromWorldBBudget::evaluate_zero_pow_with_pcs(numerator, eps_pcs, WORLD_B_C_LIFT)?;
        require_policy3_security(eps_pcs)?;
        Ok(())
    })
}

/// Generates a reduced-query fixture. Its concrete opening budget can fall below
/// both production thresholds. The strict prover and verifier still reject such fixtures.
#[cfg(feature = "insecure-test-policy")]
pub fn prove_reduced_queries_for_testing(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
) -> Result<Vec<u8>, ProverError> {
    prove_with_opening_budget(model, stmt, witness, |numerator, eps_pcs| {
        QromWorldBBudget::zero_pow_error_bound(numerator, eps_pcs, WORLD_B_C_LIFT)?;
        Ok(())
    })
}

fn prove_with_opening_budget(
    model: &CertifiedModelArtifact,
    stmt: &PublicStatement,
    witness: &PrivateStepWitness,
    check_budget: impl FnOnce(u64, f64) -> Result<(), ProverError>,
) -> Result<Vec<u8>, ProverError> {
    if stmt.model != model.certificate {
        return Err(ProverError::InvalidGeometry {
            reason: "statement certificate differs from the certified model",
        });
    }
    if stmt.epoch_index >= model.certificate.epochs_p {
        return Err(EpochError::EpochBudgetExhausted {
            generation: 0,
            max_epochs_p: model.certificate.epochs_p,
        }
        .into());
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
    let exact_payload_len = checked_obp_payload_len(
        rows_j,
        cols_k,
        log_cols_c,
        u32::from(model.certificate.blowup_bits),
        model.certificate.epochs_p as usize,
        model.certificate.q_open as usize,
    )?;
    let c_len = 1usize << log_cols_c;
    let log_domain = log_cols_c + u32::from(model.certificate.blowup_bits);
    let eps_pcs = model
        .certificate
        .pcs_error(c_len, 1usize << log_domain)
        .map_err(ProverError::Udr)?;
    check_budget(stmt.world_b_numerator, eps_pcs)?;

    let r_rand = model.certificate.r_rand as usize;
    let u_packed_len = 3 * log_k + 4;

    if witness.activations_i16.len() != cols_k || u_packed_len > cols_k {
        return Err(ProverError::InvalidGeometry {
            reason: "activation length != cols_k or cols_k < 3*log_k + 4",
        });
    }
    validate_circle_randomizer_tail(cols_k, r_rand, log_cols_c)?;

    // 1. Decompose activations into narrow integer-pinned digits & quotients (`R1` `+p` guard).
    let mut d0_coeff = SecretVec::new(vec![M31::ZERO; c_len]);
    let mut d1_coeff = SecretVec::new(vec![M31::ZERO; c_len]);
    for (k, &x_i16) in witness.activations_i16.iter().enumerate() {
        let (d0, q0) = decompose_signed_digits_narrow(x_i16);
        verify_narrow_digit_pair(M31::from_i64(i64::from(x_i16)), d0, q0)?;
        d0_coeff[k] = M31::from_i64(d0);
        d1_coeff[k] = M31::from_i64(q0);
    }

    let mut rng = OsCsprng::new()?;
    for k in cols_k..cols_k + r_rand {
        d0_coeff[k] = sample_uniform_m31(&mut rng)?;
        d1_coeff[k] = sample_uniform_m31(&mut rng)?;
    }

    // 2. Sample `PSC(Y)` endpoint mask polynomials `c_d0`, `c_d1`, zero-sum `Stele-U(X)` + `PSC(Y)`,
    //    and subspace-matched OOD mask `R_ood`, registering every mask in `MaskLedger`.
    let mut ledger = MaskLedger::new(u64::from(stmt.epoch_index));

    let c_d0 = sample_ext12_coeff_row(&mut rng, c_len, cols_k + r_rand)?;
    let c_d1 = sample_ext12_coeff_row(&mut rng, c_len, cols_k + r_rand)?;
    let slot_cd0 = ledger.register_slot(c_d0[0]);
    let slot_cd1 = ledger.register_slot(c_d1[0]);

    let (stele_u, u_row) = sample_zero_sum_stele_u_row(&mut rng, log_k, c_len, cols_k, r_rand)?;
    let (_, r_ood_row) = sample_zero_sum_stele_u_row(&mut rng, log_k, c_len, cols_k, r_rand)?;
    let slot_stele_u = ledger.register_slot(u_row[0]);
    let slot_ry0 = ledger.register_slot(u_row[3 * log_k + 2]);
    let slot_ry1 = ledger.register_slot(u_row[3 * log_k + 3]);
    let slot_ood = ledger.register_slot(r_ood_row[0]);

    let epoch_mask_offset = rows_j + 12 * (1 + stmt.epoch_index as usize);
    let c_w = SecretVec::new(extract_ext12_coeff_row(
        &model.coeff_rows[epoch_mask_offset..epoch_mask_offset + 12],
    ));
    let slot_cw = ledger.register_slot(c_w[0]);

    // Build 50-row witness matrix and commit with 64B leaf salts (`SaltedMerkleTree512`).
    let mut wit_rows = SecretVec::rows(Vec::with_capacity(WITNESS_COMMITTED_ROWS));
    wit_rows.push(d0_coeff.clone());
    wit_rows.push(d1_coeff.clone());
    append_ext12_as_12_m31_rows(&mut wit_rows, &c_d0);
    append_ext12_as_12_m31_rows(&mut wit_rows, &c_d1);
    append_ext12_as_12_m31_rows(&mut wit_rows, &u_row);
    append_ext12_as_12_m31_rows(&mut wit_rows, &r_ood_row);
    debug_assert_eq!(wit_rows.len(), WITNESS_COMMITTED_ROWS);

    let wit_codeword_cols = encode_rows_to_columns(&wit_rows, log_domain)?;
    drop(wit_rows);
    let wit_salts = sample_leaf_salts(&mut rng, wit_codeword_cols.len())?;
    let wit_tree =
        SaltedMerkleTree512::build(WITNESS_MERKLE_SOURCE_ID, &wit_codeword_cols, wit_salts)
            .map_err(ProverError::Merkle)?;
    let wit_root = wit_tree.root();

    let real_header = ObroHeader::new(
        stmt.model.profile,
        stmt.model.flags,
        exact_payload_len as u64,
    );

    let mut tr = begin_single_matrix_transcript(&real_header, stmt, &wit_root)?;

    let mut r_j = Vec::with_capacity(log_j);
    for bit in 0..log_j {
        r_j.push(tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'j', bit as u8])?);
    }
    let eq_rj = build_eq_table(&r_j);

    // 3. SINGLE-PASS `1.000x` Tensor-Core Split-Accumulator Weight Scan (`oboro-cuda`)!
    // Contracts `eq(r_j, .)` against `model.weights_s8` in ONE pass over systematic weights.
    let gpu = CpuReferenceGpuBackend;
    let w_fold_msg =
        SecretVec::new(gpu.tensor_core_split_gemv_ext12(&eq_rj, &model.weights_s8, cols_k)?);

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
    let mut y0 = Ext12M31::ZERO;
    let mut y1 = Ext12M31::ZERO;
    for k in 0..cols_k {
        y0 += w_fold_msg[k].scale_m31(d0_coeff[k]);
        y1 += w_fold_msg[k].scale_m31(d1_coeff[k]);
    }
    let r_y0 = ledger.consume_once(slot_ry0, u64::from(stmt.epoch_index))?;
    let r_y1 = ledger.consume_once(slot_ry1, u64::from(stmt.epoch_index))?;
    let digit_claims = [y0 + r_y0, y1 + r_y1];

    // Absorb blinded claims strictly before squeezing `beta` (`R2` guard).
    let beta = squeeze_digit_beta(&mut tr, digit_claims)?;
    let r_claim_comb = r_y0 + beta * r_y1;

    // Fold activations in SRAM: A_RLC[k] = d_0[k] + beta * d_1[k].
    let mut a_cur = SecretVec::new(
        (0..cols_k)
            .map(|k| Ext12M31::from_m31(d0_coeff[k]) + beta.scale_m31(d1_coeff[k]))
            .collect(),
    );
    let mut w_cur = w_fold_msg;

    // Consume `Stele-U` obligation once in `MaskLedger`.
    let _ = ledger.consume_once(slot_stele_u, u64::from(stmt.epoch_index))?;

    // 4. Masked Sumcheck over `k in {0, 1}^{log_k}` (`0` re-materialized virtual columns).
    let mut sumcheck_rounds = Vec::with_capacity(log_k);
    let mut r_k = Vec::with_capacity(log_k);

    for round_idx in 0..log_k {
        let half = a_cur.len() / 2;
        let mut f0 = Ext12M31::ZERO;
        let mut f1 = Ext12M31::ZERO;
        let mut f2 = Ext12M31::ZERO;
        let two = Ext12M31::from_m31(M31::TWO);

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
            let _ = two;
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

    // 5. `PSC(Y)` endpoint-blinding round (`at_zero(3)`), consuming `c_d0, c_d1, c_W, ood` exactly once!
    let _ = ledger.consume_once(slot_cd0, u64::from(stmt.epoch_index))?;
    let _ = ledger.consume_once(slot_cd1, u64::from(stmt.epoch_index))?;
    let _ = ledger.consume_once(slot_cw, u64::from(stmt.epoch_index))?;
    let _ = ledger.consume_once(slot_ood, u64::from(stmt.epoch_index))?;
    ledger.finalize_epoch()?;

    let c_d0_rk = eval_boolean_mle_ext12(&c_d0[..cols_k], &r_k);
    let c_d1_rk = eval_boolean_mle_ext12(&c_d1[..cols_k], &r_k);
    let c_a_rk = c_d0_rk + beta * c_d1_rk;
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
    let gamma = tr.squeeze_ext12(ChallengePhase::Mask, b"u_ood_gamma")?;

    // 6. Coupled Ligerito `u_1` rows (`MF-2`: never reveals unmasked `d_0, d_1, W_fold, U_row`).
    let u1_d0: Vec<Ext12M31> = (0..c_len)
        .map(|i| Ext12M31::from_m31(d0_coeff[i]) + r_y * c_d0[i])
        .collect();
    let u1_d1: Vec<Ext12M31> = (0..c_len)
        .map(|i| Ext12M31::from_m31(d1_coeff[i]) + r_y * c_d1[i])
        .collect();
    let u1_model: Vec<Ext12M31> = (0..c_len).map(|i| w_fold_full[i] + r_y * c_w[i]).collect();
    let u1_u: Vec<Ext12M31> = (0..c_len)
        .map(|i| u_row[i] + gamma * r_ood_row[i])
        .collect();

    let u1_barrier = hash_u1_rows(&u1_d0, &u1_d1, &u1_model, &u1_u);
    tr.absorb_pcs_level_root(0, b"u1_pcs_barrier", &u1_barrier)?;
    drop((stele_u, c_d0, c_d1, c_w, u_row, r_ood_row));

    let query_indices = tr.squeeze_query_indices(
        0,
        b"l0_col_queries",
        wit_codeword_cols.len(),
        model.certificate.q_open as usize,
    )?;

    let mut openings = Vec::with_capacity(query_indices.len());
    for q_idx in query_indices {
        let model_path = model.merkle_tree.open(q_idx).map_err(ProverError::Merkle)?;
        let witness_path = wit_tree.open(q_idx).map_err(ProverError::Merkle)?;
        openings.push(OpenedColumnPair {
            query_index: q_idx,
            model_column: model.codeword_columns[q_idx].clone(),
            model_path,
            witness_column: wit_codeword_cols[q_idx].clone(),
            witness_path,
        });
    }

    let proof = ObpProof {
        header: real_header,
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

    let bytes = proof.to_obp_bytes();
    debug_assert_eq!(bytes.len(), 16 + exact_payload_len);
    Ok(bytes)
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

fn sample_zero_sum_stele_u_row(
    rng: &mut impl EntropySource,
    log_k: usize,
    c_len: usize,
    cols_k: usize,
    r_rand: usize,
) -> Result<(SteleUMask, SecretVec<Ext12M31>), ProverError> {
    let mut round_polys = SecretVec::rows(Vec::with_capacity(log_k));
    let mut running_sum = Ext12M31::ZERO;
    for round in 0..log_k {
        let w1 = sample_uniform_ext(rng)?;
        let w2 = sample_uniform_ext(rng)?;
        if round + 1 < log_k {
            // w0 = 0; w(0) + w(1) = w1 + w2.
            running_sum += w1 + w2;
            round_polys.push(vec![Ext12M31::ZERO, w1, w2]);
        } else {
            // Solve 2 * w_{m-1, 0} + w1 + w2 + running_sum == 0 -> w_{m-1, 0} = -(running_sum + w1 + w2) / 2.
            let target = -(running_sum + w1 + w2);
            let w0 = Ext12M31([
                target.0[0].halve(),
                target.0[1].halve(),
                target.0[2].halve(),
            ]);
            round_polys.push(vec![w0, w1, w2]);
        }
    }
    let stele_u = SteleUMask::new_checked(round_polys.into_vec())?;
    debug_assert_eq!(stele_u.total_hypercube_sum(), Ext12M31::ZERO);

    let mut row = SecretVec::new(vec![Ext12M31::ZERO; c_len]);
    for (l, poly) in stele_u.round_polys.iter().enumerate() {
        row[3 * l] = poly[0];
        row[3 * l + 1] = poly[1];
        row[3 * l + 2] = poly[2];
    }
    row[3 * log_k] = sample_uniform_ext(rng)?; // u_{Y, 1}
    row[3 * log_k + 1] = sample_uniform_ext(rng)?; // u_{Y, 2}
    row[3 * log_k + 2] = sample_uniform_ext(rng)?; // r_y0 digit-claim mask
    row[3 * log_k + 3] = sample_uniform_ext(rng)?; // r_y1 digit-claim mask

    // Odd Circle randomizer tail in [cols_k..cols_k + r_rand).
    for slot in &mut row[cols_k..cols_k + r_rand] {
        *slot = sample_uniform_ext(rng)?;
    }
    Ok((stele_u, row))
}

fn append_ext12_as_12_m31_rows(dst: &mut Vec<Vec<M31>>, ext_row: &[Ext12M31]) {
    let c_len = ext_row.len();
    for coord in 0..12 {
        let mut r = Vec::with_capacity(c_len);
        for &elem in ext_row {
            r.push(elem.to_m31_limbs()[coord]);
        }
        dst.push(r);
    }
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

/// Check the exact encoded size before constructing either commitment or scanning weights.
fn checked_obp_payload_len(
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    epochs_p: usize,
    q_open: usize,
) -> Result<usize, ProverError> {
    let limits = WireLimits::default();
    if !(1..=MAX_OPENINGS).contains(&q_open) {
        return Err(ProverError::InvalidGeometry {
            reason: "q_open outside supported wire range",
        });
    }
    let tree_depth = u64::from(log_cols_c) + u64::from(blowup_bits);
    if log_cols_c > u32::from(MAX_U1_LOG_COLS) || tree_depth > 30 {
        return Err(ProverError::InvalidGeometry {
            reason: "coefficient or Circle domain exceeds supported geometry",
        });
    }
    let total_model_rows = epochs_p
        .saturating_add(1)
        .saturating_mul(12)
        .saturating_add(rows_j);
    if total_model_rows > limits.max_active_rows as usize {
        return Err(ProverError::InvalidGeometry {
            reason: "model column exceeds wire row limit",
        });
    }
    let c_len = 1u64 << log_cols_c;
    let log_k = u64::from(cols_k.trailing_zeros());
    let fixed_prefix = 64 // wit_root
        + 2 * 48 // digit_claims
        + 4 // sumcheck_rounds len
        + log_k * 3 * 48 // sumcheck_rounds
        + 3 * 48 // psc_y_poly
        + 48; // delta_ood
    let u1_bytes = 4 * (4 + c_len * 48);
    let per_opening = 4 // query_index
        + (4 + total_model_rows as u64 * 4)
        + (LEAF_SALT_BYTES as u64 + 4 + tree_depth * 64)
        + (4 + WITNESS_COMMITTED_ROWS as u64 * 4)
        + (LEAF_SALT_BYTES as u64 + 4 + tree_depth * 64);
    let payload_len = fixed_prefix + u1_bytes + 4 + q_open as u64 * per_opening;
    if WIRE_HEADER_LEN as u64 + payload_len > limits.max_obp_bytes as u64 {
        return Err(ProverError::InvalidGeometry {
            reason: "proof exceeds artifact byte limit",
        });
    }
    Ok(payload_len as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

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
            (5, 2, 100, MAX_OPENINGS, "proof exceeds artifact byte limit"),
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
