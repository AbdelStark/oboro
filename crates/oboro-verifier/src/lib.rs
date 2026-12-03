//! Lightweight zero-weight-access verifier for Oboro `.obm` (`OBRM`) model commitments and
//! `.obp` (`OBRO`) zero-knowledge inference proofs.

#![forbid(unsafe_code)]

use core::fmt;

use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext12M31, ObrmHeader, ObroHeader, QromWorldBBudget,
    RegimeFlags, Transcript512, TranscriptError, WireError, M31,
};
use oboro_pcs::{
    compute_policy3_udr_pcs_error, eval_circle_coeff_row, validate_circle_randomizer_tail,
    CircleError, CirclePoint, MerkleAuthPath512, MerkleError, SaltedMerkleTree512, TailError,
    UdrError, LEAF_SALT_BYTES,
};

/// Source ID tags bound into VZP `SaltedMerkleTree512` leaf headers.
pub const MODEL_MERKLE_SOURCE_ID: u32 = 1;
pub const WITNESS_MERKLE_SOURCE_ID: u32 = 2;

/// Number of base `M31` rows in the witness commitment:
/// - `0`: `d_0` narrow digit row
/// - `1`: `d_1` narrow quotient row
/// - `2..14`: `PSC` mask `c_d0` (`12` `M31` limbs)
/// - `14..26`: `PSC` mask `c_d1` (`12` `M31` limbs)
/// - `26..38`: `Stele-U + PSC` packed mask polynomial `U_row` (`12` `M31` limbs)
/// - `38..50`: OOD blinding polynomial `R_ood` (`12` `M31` limbs)
pub const WITNESS_COMMITTED_ROWS: usize = 50;

/// Public model commitment certificate serialized inside `.obm` (`OBRM`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObmCertificate {
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub rows_j: u32,
    pub cols_k: u32,
    pub log_cols_c: u8,
    pub blowup_bits: u8,
    pub r_rand: u32,
    pub epochs_p: u32,
    pub q_open: u32,
    pub model_root: [u8; 64],
}

impl ObmCertificate {
    pub const PAYLOAD_BYTES: usize = 4 + 4 + 1 + 1 + 4 + 4 + 4 + 64; // 86 bytes

    pub fn to_obm_bytes(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(Self::PAYLOAD_BYTES);
        payload.extend_from_slice(&self.rows_j.to_le_bytes());
        payload.extend_from_slice(&self.cols_k.to_le_bytes());
        payload.push(self.log_cols_c);
        payload.push(self.blowup_bits);
        payload.extend_from_slice(&self.r_rand.to_le_bytes());
        payload.extend_from_slice(&self.epochs_p.to_le_bytes());
        payload.extend_from_slice(&self.q_open.to_le_bytes());
        payload.extend_from_slice(&self.model_root);

        let hdr = ObrmHeader::new(self.profile, self.flags, payload.len() as u64);
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&hdr.encode());
        out.extend_from_slice(&payload);
        out
    }

    pub fn from_obm_bytes(bytes: &[u8]) -> Result<Self, VerifyError> {
        let (hdr, body) = ObrmHeader::decode_prefix(bytes)?;
        if body.len() != Self::PAYLOAD_BYTES {
            return Err(VerifyError::MalformedPayload {
                reason: "invalid .obm payload length",
            });
        }
        let rows_j = read_u32(&body[0..4]);
        let cols_k = read_u32(&body[4..8]);
        let log_cols_c = body[8];
        let blowup_bits = body[9];
        let r_rand = read_u32(&body[10..14]);
        let epochs_p = read_u32(&body[14..18]);
        let q_open = read_u32(&body[18..22]);
        if q_open == 0 {
            return Err(VerifyError::Udr(UdrError::ZeroOpeningQueries));
        }
        let mut model_root = [0u8; 64];
        model_root.copy_from_slice(&body[22..86]);

        validate_circle_randomizer_tail(cols_k as usize, r_rand as usize, u32::from(log_cols_c))?;

        Ok(Self {
            profile: hdr.profile,
            flags: hdr.flags,
            rows_j,
            cols_k,
            log_cols_c,
            blowup_bits,
            r_rand,
            epochs_p,
            q_open,
            model_root,
        })
    }

    pub const fn total_model_rows(&self) -> usize {
        (self.rows_j as usize) + 12 * (1 + self.epochs_p as usize)
    }
}

/// Public statement verified by `verify_obp` (`0` private weight or activation access).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicStatement {
    pub model: ObmCertificate,
    pub epoch_index: u32,
    pub public_io_digest: [u8; 64],
    pub world_b_numerator: u64,
}

/// Opened column bundle at a single `Transcript512`-squeezed Circle domain index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenedColumnPair {
    pub query_index: usize,
    pub model_column: Vec<M31>,
    pub model_path: MerkleAuthPath512,
    pub witness_column: Vec<M31>,
    pub witness_path: MerkleAuthPath512,
}

/// Complete structured Oboro proof payload serialized after the 16-byte `OBRO` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObpProof {
    pub header: ObroHeader,
    pub wit_root: [u8; 64],
    pub digit_claims: [Ext12M31; 2],
    /// Degree-2 round polynomials `[g_l(0), g_l(1), g_l(2)]` for `l in 0..log_k`.
    pub sumcheck_rounds: Vec<[Ext12M31; 3]>,
    /// Final `PSC(Y)` degree-2 polynomial `[g_Y(0), g_Y(1), g_Y(2)]`.
    pub psc_y_poly: [Ext12M31; 3],
    /// OOD mask scalar `delta_ood = sum_i basis[i] * R_ood[i]`.
    pub delta_ood: Ext12M31,
    /// Coupled `PSC`-masked coefficient rows (`len = 2^log_cols_c` each, in `Ext12M31`):
    /// `u1_d0 = d_0 + r_Y * c_d0`, `u1_d1 = d_1 + r_Y * c_d1`, `u1_model = W_fold + r_Y * c_W`,
    /// and `u1_u = U_row + gamma * R_ood`.
    pub u1_d0: Vec<Ext12M31>,
    pub u1_d1: Vec<Ext12M31>,
    pub u1_model: Vec<Ext12M31>,
    pub u1_u: Vec<Ext12M31>,
    pub openings: Vec<OpenedColumnPair>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerificationReport {
    pub pq_qrom_bits: f64,
    pub verified_queries: usize,
    pub proof_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    Wire(WireError),
    Transcript(TranscriptError),
    Tail(TailError),
    Circle(CircleError),
    Merkle(MerkleError),
    Udr(UdrError),
    HeaderMismatchWithStatement,
    EpochOutOfBounds {
        epoch: u32,
        max_epochs: u32,
    },
    MalformedPayload {
        reason: &'static str,
    },
    SumcheckRoundConsistencyFailed {
        round: usize,
    },
    PscAtZeroCheckFailed,
    SteleUZeroSumViolated,
    TerminalPscIdentityFailed,
    U1CoefficientValueMismatch,
    QueryIndexMismatch {
        slot: usize,
        expected: usize,
        actual: usize,
    },
    ModelCodewordConsistencyFailed {
        query_index: usize,
    },
    WitnessCodewordConsistencyFailed {
        query_index: usize,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => write!(f, "wire error: {e}"),
            Self::Transcript(e) => write!(f, "transcript/QROM error: {e}"),
            Self::Tail(e) => write!(f, "Circle tail error: {e}"),
            Self::Circle(e) => write!(f, "Circle geometry error: {e}"),
            Self::Merkle(e) => write!(f, "salted Merkle verification error: {e}"),
            Self::Udr(e) => write!(f, "PCS UDR soundness error: {e}"),
            Self::HeaderMismatchWithStatement => {
                write!(f, "proof header profile/flags mismatch public statement")
            }
            Self::EpochOutOfBounds { epoch, max_epochs } => {
                write!(f, "epoch {epoch} >= certified epoch budget {max_epochs}")
            }
            Self::MalformedPayload { reason } => write!(f, "malformed proof payload: {reason}"),
            Self::SumcheckRoundConsistencyFailed { round } => {
                write!(f, "sumcheck round {round} failed g(0) + g(1) == claim")
            }
            Self::PscAtZeroCheckFailed => {
                write!(f, "PSC(Y) at_zero check g_Y(0) == claim_m failed")
            }
            Self::SteleUZeroSumViolated => {
                write!(
                    f,
                    "committed Stele-U polynomial violates zero hypercube sum"
                )
            }
            Self::TerminalPscIdentityFailed => {
                write!(f, "terminal PSC(Y) masked contraction identity failed")
            }
            Self::U1CoefficientValueMismatch => {
                write!(
                    f,
                    "u1 Circle coefficient row mismatch against packed U + gamma * R_ood"
                )
            }
            Self::QueryIndexMismatch {
                slot,
                expected,
                actual,
            } => write!(
                f,
                "PCS query #{slot} mismatch: transcript squeezed {expected}, proof opened {actual}"
            ),
            Self::ModelCodewordConsistencyFailed { query_index } => write!(
                f,
                "model Circle codeword linear combination failed at column {query_index}"
            ),
            Self::WitnessCodewordConsistencyFailed { query_index } => write!(
                f,
                "witness Circle codeword linear combination failed at column {query_index}"
            ),
        }
    }
}

impl std::error::Error for VerifyError {}

impl From<WireError> for VerifyError {
    fn from(v: WireError) -> Self {
        Self::Wire(v)
    }
}
impl From<TranscriptError> for VerifyError {
    fn from(v: TranscriptError) -> Self {
        Self::Transcript(v)
    }
}
impl From<TailError> for VerifyError {
    fn from(v: TailError) -> Self {
        Self::Tail(v)
    }
}
impl From<CircleError> for VerifyError {
    fn from(v: CircleError) -> Self {
        Self::Circle(v)
    }
}
impl From<MerkleError> for VerifyError {
    fn from(v: MerkleError) -> Self {
        Self::Merkle(v)
    }
}
impl From<UdrError> for VerifyError {
    fn from(v: UdrError) -> Self {
        Self::Udr(v)
    }
}

impl ObpProof {
    pub fn to_obp_bytes(&self) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(&self.wit_root);
        for c in &self.digit_claims {
            body.extend_from_slice(&c.to_le_bytes());
        }
        body.extend_from_slice(&(self.sumcheck_rounds.len() as u32).to_le_bytes());
        for round in &self.sumcheck_rounds {
            for eval in round {
                body.extend_from_slice(&eval.to_le_bytes());
            }
        }
        for eval in &self.psc_y_poly {
            body.extend_from_slice(&eval.to_le_bytes());
        }
        body.extend_from_slice(&self.delta_ood.to_le_bytes());

        write_ext12_vec(&mut body, &self.u1_d0);
        write_ext12_vec(&mut body, &self.u1_d1);
        write_ext12_vec(&mut body, &self.u1_model);
        write_ext12_vec(&mut body, &self.u1_u);

        body.extend_from_slice(&(self.openings.len() as u32).to_le_bytes());
        for op in &self.openings {
            body.extend_from_slice(&(op.query_index as u32).to_le_bytes());
            write_m31_vec(&mut body, &op.model_column);
            write_auth_path(&mut body, &op.model_path);
            write_m31_vec(&mut body, &op.witness_column);
            write_auth_path(&mut body, &op.witness_path);
        }

        let hdr = ObroHeader::new(self.header.profile, self.header.flags, body.len() as u64);
        let mut wire = Vec::with_capacity(16 + body.len());
        wire.extend_from_slice(&hdr.encode());
        wire.extend_from_slice(&body);
        wire
    }

    pub fn from_obp_bytes(bytes: &[u8], require_zk_tv0: bool) -> Result<Self, VerifyError> {
        let (header, body) = ObroHeader::decode_prefix(bytes, require_zk_tv0)?;
        let mut cur = Cursor::new(body);

        let wit_root = cur.read_digest()?;
        let digit_claims = [cur.read_ext12()?, cur.read_ext12()?];
        let num_rounds = cur.read_u32()? as usize;
        if num_rounds > 30 {
            return Err(VerifyError::MalformedPayload {
                reason: "sumcheck rounds > MAX_VARS (30)",
            });
        }
        let mut sumcheck_rounds = Vec::with_capacity(num_rounds);
        for _ in 0..num_rounds {
            sumcheck_rounds.push([cur.read_ext12()?, cur.read_ext12()?, cur.read_ext12()?]);
        }
        let psc_y_poly = [cur.read_ext12()?, cur.read_ext12()?, cur.read_ext12()?];
        let delta_ood = cur.read_ext12()?;

        let u1_d0 = cur.read_ext12_vec()?;
        let u1_d1 = cur.read_ext12_vec()?;
        let u1_model = cur.read_ext12_vec()?;
        let u1_u = cur.read_ext12_vec()?;

        let num_openings = cur.read_u32()? as usize;
        let mut openings = Vec::with_capacity(num_openings);
        for _ in 0..num_openings {
            let query_index = cur.read_u32()? as usize;
            let model_column = cur.read_m31_vec()?;
            let model_path = cur.read_auth_path(query_index)?;
            let witness_column = cur.read_m31_vec()?;
            let witness_path = cur.read_auth_path(query_index)?;
            openings.push(OpenedColumnPair {
                query_index,
                model_column,
                model_path,
                witness_column,
                witness_path,
            });
        }

        if !cur.is_empty() {
            return Err(VerifyError::MalformedPayload {
                reason: "trailing unparsed bytes in .obp payload",
            });
        }

        Ok(Self {
            header,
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
        })
    }
}

/// Cryptographically verifies a binary `.obp` proof against `stmt` with `0` weight/witness access.
pub fn verify_obp_bytes(
    stmt: &PublicStatement,
    proof_bytes: &[u8],
) -> Result<VerificationReport, VerifyError> {
    // 1. Validate 16-byte OBRO wire header (mandatory ZK_TV0 bit, reserved == 0x00, exact payload_len).
    let proof = ObpProof::from_obp_bytes(proof_bytes, true)?;
    if proof.header.profile != stmt.model.profile || proof.header.flags != stmt.model.flags {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }
    if stmt.epoch_index >= stmt.model.epochs_p {
        return Err(VerifyError::EpochOutOfBounds {
            epoch: stmt.epoch_index,
            max_epochs: stmt.model.epochs_p,
        });
    }

    // 2. Validate odd Circle randomizer tail, geometry, and concrete Policy 3 D/3 UDR PCS + World B QROM soundness.
    let rows_j = stmt.model.rows_j as usize;
    let cols_k = stmt.model.cols_k as usize;
    if !rows_j.is_power_of_two() || !cols_k.is_power_of_two() {
        return Err(VerifyError::MalformedPayload {
            reason: "rows_j and cols_k must be powers of two",
        });
    }
    let log_j = rows_j.trailing_zeros() as usize;
    let log_k = cols_k.trailing_zeros() as usize;
    let log_cols_c = u32::from(stmt.model.log_cols_c);
    let c_len = 1usize << log_cols_c;
    let log_domain = log_cols_c + u32::from(stmt.model.blowup_bits);
    let domain_size = 1usize << log_domain;
    validate_circle_randomizer_tail(cols_k, stmt.model.r_rand as usize, log_cols_c)?;

    let total_model_rows = stmt.model.total_model_rows();
    let max_rows = total_model_rows.max(WITNESS_COMMITTED_ROWS);
    let log_total_rows = max_rows.next_power_of_two().trailing_zeros();
    let eps_pcs = compute_policy3_udr_pcs_error(
        c_len,
        domain_size,
        log_total_rows,
        stmt.model.q_open as usize,
    )?;
    let qrom = QromWorldBBudget::evaluate_zero_pow_with_pcs(stmt.world_b_numerator, eps_pcs)?;

    if proof.sumcheck_rounds.len() != log_k
        || proof.u1_d0.len() != c_len
        || proof.u1_d1.len() != c_len
        || proof.u1_model.len() != c_len
        || proof.u1_u.len() != c_len
        || proof.openings.len() != stmt.model.q_open as usize
    {
        return Err(VerifyError::MalformedPayload {
            reason: "proof vector dimensions mismatch model geometry",
        });
    }

    // Packing layout for U_row: [w_{0,0..2}, ..., w_{m-1,0..2}, u_{Y,1}, u_{Y,2}, r_y0, r_y1] -> 3*log_k + 4 <= cols_k.
    let u_packed_len = 3 * log_k + 4;
    if u_packed_len > cols_k {
        return Err(VerifyError::MalformedPayload {
            reason: "cols_k too small for packed Stele-U + PSC + digit-claim mask coefficients",
        });
    }

    // 4. Replay linear non-Clone Transcript512 with strict post-claim (r_b, beta) & NC-0630 ordering.
    let mut tr = Transcript512::new(b"OBRO-v1-proof");
    tr.absorb_bytes(b"obro_header", &proof.header.encode());
    tr.absorb_pcs_root(b"model_root", &stmt.model.model_root);
    tr.absorb_u64(b"epoch_index", u64::from(stmt.epoch_index));
    tr.absorb_digest(b"public_io_digest", &stmt.public_io_digest);
    tr.absorb_pcs_root(b"wit_root", &proof.wit_root);

    let mut r_j = Vec::with_capacity(log_j);
    for bit in 0..log_j {
        r_j.push(tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'j', bit as u8])?);
    }

    // Post-absorb beta (defeats R2 K-basis kernel forgery).
    tr.absorb_ext12(b"digit_claim:0", proof.digit_claims[0]);
    tr.absorb_ext12(b"digit_claim:1", proof.digit_claims[1]);
    let beta = tr.squeeze_ext12(ChallengePhase::Rlc, b"digit_rlc_beta")?;

    let mut current_claim = proof.digit_claims[0] + beta * proof.digit_claims[1];
    let mut r_k = Vec::with_capacity(log_k);
    for (round_idx, evals) in proof.sumcheck_rounds.iter().enumerate() {
        if evals[0] + evals[1] != current_claim {
            return Err(VerifyError::SumcheckRoundConsistencyFailed { round: round_idx });
        }
        tr.absorb_ext12(b"sc_g0", evals[0]);
        tr.absorb_ext12(b"sc_g1", evals[1]);
        tr.absorb_ext12(b"sc_g2", evals[2]);
        let r_round = tr.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', b'k', round_idx as u8])?;
        current_claim = eval_deg2_from_012(evals, r_round);
        r_k.push(r_round);
    }

    // Final PSC(Y) at_zero round: g_Y(0) == claim_m.
    if proof.psc_y_poly[0] != current_claim {
        return Err(VerifyError::PscAtZeroCheckFailed);
    }
    tr.absorb_ext12(b"psc_y0", proof.psc_y_poly[0]);
    tr.absorb_ext12(b"psc_y1", proof.psc_y_poly[1]);
    tr.absorb_ext12(b"psc_y2", proof.psc_y_poly[2]);
    let mut r_y = tr.squeeze_ext12(ChallengePhase::Mask, b"psc_r_y")?;
    if r_y == Ext12M31::ZERO {
        r_y = Ext12M31::ONE;
    }
    let g_y_at_ry = eval_deg2_from_012(&proof.psc_y_poly, r_y);

    // OOD mask fold for packed U_row + gamma * R_ood (preserves TV = 0 on Stele-U coefficients).
    tr.absorb_ext12(b"delta_ood", proof.delta_ood);
    let gamma = tr.squeeze_ext12(ChallengePhase::Mask, b"u_ood_gamma")?;

    // Evaluate MLE of u1_d0, u1_d1, u1_model on message prefix [0..cols_k) at r_k.
    let m_d0 = eval_boolean_mle_ext12(&proof.u1_d0[..cols_k], &r_k);
    let m_d1 = eval_boolean_mle_ext12(&proof.u1_d1[..cols_k], &r_k);
    let m_w = eval_boolean_mle_ext12(&proof.u1_model[..cols_k], &r_k);

    // Both `U_row` and `R_ood` lie in the homogeneous zero-sum subspace on `[0..3*log_k)`,
    // so `u1_u = U_row + gamma * R_ood` preserves that subspace invariant while hiding all
    // round-polynomial, PSC(Y), and digit-claim blinding scalars (`r_y0, r_y1`).
    verify_stele_u_homogeneous_subspace(&proof.u1_u[..3 * log_k], log_k)?;

    let u_eval_u1 = eval_packed_stele_u_psc(&proof.u1_u[..u_packed_len], &r_k, r_y, beta);
    let u_val = u_eval_u1 - gamma * proof.delta_ood;

    if g_y_at_ry != (m_d0 + beta * m_d1) * m_w + u_val {
        return Err(VerifyError::TerminalPscIdentityFailed);
    }

    // 5. Absorb u1 digest barrier (`PcsLevelRoot`), then squeeze `q_open` column indices (`NC-0630`).
    let u1_barrier = hash_u1_rows(&proof.u1_d0, &proof.u1_d1, &proof.u1_model, &proof.u1_u);
    tr.absorb_pcs_root(b"u1_pcs_barrier", &u1_barrier);

    let expected_queries =
        tr.squeeze_query_indices(b"l0_col_queries", domain_size, stmt.model.q_open as usize)?;

    let domain = CirclePoint::standard_coset_domain(log_domain)?;
    let eq_rj = build_eq_table(&r_j);
    let epoch_mask_offset = rows_j + 12 * (1 + stmt.epoch_index as usize);

    for (slot, (op, &expected_q)) in proof
        .openings
        .iter()
        .zip(expected_queries.iter())
        .enumerate()
    {
        if op.query_index != expected_q {
            return Err(VerifyError::QueryIndexMismatch {
                slot,
                expected: expected_q,
                actual: op.query_index,
            });
        }
        if op.model_column.len() != total_model_rows
            || op.witness_column.len() != WITNESS_COMMITTED_ROWS
        {
            return Err(VerifyError::MalformedPayload {
                reason: "opened column row count mismatch",
            });
        }

        // Authenticate both 64B-salted SHA-512 Merkle paths.
        SaltedMerkleTree512::verify_opening(
            &stmt.model.model_root,
            MODEL_MERKLE_SOURCE_ID,
            total_model_rows as u32,
            log_domain,
            &op.model_column,
            &op.model_path,
        )?;
        SaltedMerkleTree512::verify_opening(
            &proof.wit_root,
            WITNESS_MERKLE_SOURCE_ID,
            WITNESS_COMMITTED_ROWS as u32,
            log_domain,
            &op.witness_column,
            &op.witness_path,
        )?;

        let pt = domain[op.query_index];

        // Check coupled model row fold: sum_j eq(r_j, j) * W[j, q] + r_y * c_W[q] == Enc(u1_model)[q].
        let mut folded_model_col = Ext12M31::ZERO;
        for (j, &eq_val) in eq_rj.iter().enumerate() {
            folded_model_col += eq_val.scale_m31(op.model_column[j]);
        }
        let c_w_q = pack_12_m31(&op.model_column[epoch_mask_offset..epoch_mask_offset + 12]);
        folded_model_col += r_y * c_w_q;
        let rhs_model = eval_ext12_circle_coeff_row(&proof.u1_model, log_cols_c, pt);
        if folded_model_col != rhs_model {
            return Err(VerifyError::ModelCodewordConsistencyFailed {
                query_index: op.query_index,
            });
        }

        // Check coupled witness row folds:
        // u1_d0[q] == d_0[q] + r_y * c_d0[q]
        // u1_d1[q] == d_1[q] + r_y * c_d1[q]
        // u1_u[q]  == U_row[q] + gamma * R_ood[q]
        let d0_q = Ext12M31::from_m31(op.witness_column[0]);
        let d1_q = Ext12M31::from_m31(op.witness_column[1]);
        let c_d0_q = pack_12_m31(&op.witness_column[2..14]);
        let c_d1_q = pack_12_m31(&op.witness_column[14..26]);
        let u_row_q = pack_12_m31(&op.witness_column[26..38]);
        let r_ood_q = pack_12_m31(&op.witness_column[38..50]);

        if d0_q + r_y * c_d0_q != eval_ext12_circle_coeff_row(&proof.u1_d0, log_cols_c, pt)
            || d1_q + r_y * c_d1_q != eval_ext12_circle_coeff_row(&proof.u1_d1, log_cols_c, pt)
            || u_row_q + gamma * r_ood_q != eval_ext12_circle_coeff_row(&proof.u1_u, log_cols_c, pt)
        {
            return Err(VerifyError::WitnessCodewordConsistencyFailed {
                query_index: op.query_index,
            });
        }
    }

    Ok(VerificationReport {
        pq_qrom_bits: qrom.security_bits,
        verified_queries: proof.openings.len(),
        proof_bytes: proof_bytes.len(),
    })
}

/// Evaluates a degree-2 polynomial given `[g(0), g(1), g(2)]` at `x in Ext12M31`:
/// `g(X) = c0 + c1 X + c2 X^2`, where `c0 = g(0)`, `c2 = (g(2) - 2 g(1) + g(0)) / 2`, `c1 = g(1) - g(0) - c2`.
pub fn eval_deg2_from_012(evals: &[Ext12M31; 3], x: Ext12M31) -> Ext12M31 {
    let g0 = evals[0];
    let g1 = evals[1];
    let g2 = evals[2];
    let num_c2 = g2 - (g1 + g1) + g0;
    let c2 = halve_ext12(num_c2);
    let c1 = g1 - g0 - c2;
    g0 + x * (c1 + x * c2)
}

pub fn halve_ext12(x: Ext12M31) -> Ext12M31 {
    Ext12M31([x.0[0].halve(), x.0[1].halve(), x.0[2].halve()])
}

pub fn build_eq_table(r: &[Ext12M31]) -> Vec<Ext12M31> {
    let mut table = vec![Ext12M31::ONE];
    for &ri in r {
        let mut next = Vec::with_capacity(table.len() * 2);
        let one_minus = Ext12M31::ONE - ri;
        for &v in &table {
            next.push(v * one_minus);
        }
        for &v in &table {
            next.push(v * ri);
        }
        table = next;
    }
    table
}

pub fn eval_boolean_mle_ext12(evals: &[Ext12M31], r: &[Ext12M31]) -> Ext12M31 {
    let eq = build_eq_table(r);
    assert_eq!(evals.len(), eq.len());
    let mut sum = Ext12M31::ZERO;
    for (&v, &e) in evals.iter().zip(eq.iter()) {
        sum += v * e;
    }
    sum
}

pub fn verify_stele_u_homogeneous_subspace(
    packed: &[Ext12M31],
    log_k: usize,
) -> Result<(), VerifyError> {
    let mut total_sum = Ext12M31::ZERO;
    for round in 0..log_k {
        let w0 = packed[3 * round];
        let w1 = packed[3 * round + 1];
        let w2 = packed[3 * round + 2];
        if round + 1 < log_k && w0 != Ext12M31::ZERO {
            return Err(VerifyError::SteleUZeroSumViolated);
        }
        // w(0) + w(1) = w0 + (w0 + w1 + w2) = 2*w0 + w1 + w2.
        total_sum += w0 + w0 + w1 + w2;
    }
    if total_sum != Ext12M31::ZERO {
        return Err(VerifyError::SteleUZeroSumViolated);
    }
    Ok(())
}

pub fn eval_packed_stele_u_psc(
    packed: &[Ext12M31],
    r_k: &[Ext12M31],
    r_y: Ext12M31,
    beta: Ext12M31,
) -> Ext12M31 {
    let m = r_k.len();
    let mut acc = Ext12M31::ZERO;
    let mut prod_all_rk = Ext12M31::ONE;
    for &rk in r_k {
        prod_all_rk *= rk;
    }
    for l in 0..m {
        let w0 = packed[3 * l];
        let w1 = packed[3 * l + 1];
        let w2 = packed[3 * l + 2];
        let wl_val = w0 + r_k[l] * (w1 + r_k[l] * w2);
        let mut other = Ext12M31::ONE;
        for (j, &rj) in r_k.iter().enumerate() {
            if j != l {
                other *= rj;
            }
        }
        acc += wl_val * other;
    }
    let u_y1 = packed[3 * m];
    let u_y2 = packed[3 * m + 1];
    let r_y0 = packed[3 * m + 2];
    let r_y1 = packed[3 * m + 3];
    acc + (r_y0 + beta * r_y1) * prod_all_rk + r_y * (u_y1 + r_y * u_y2)
}

pub fn eval_ext12_circle_coeff_row(
    coeffs: &[Ext12M31],
    log_cols: u32,
    point: CirclePoint,
) -> Ext12M31 {
    let mut out_limbs = [M31::ZERO; 12];
    for (coord, slot) in out_limbs.iter_mut().enumerate() {
        let slice: Vec<M31> = coeffs.iter().map(|c| c.to_m31_limbs()[coord]).collect();
        *slot = eval_circle_coeff_row(&slice, log_cols, point);
    }
    Ext12M31::from_m31_limbs(out_limbs)
}

pub fn hash_u1_rows(
    u1_d0: &[Ext12M31],
    u1_d1: &[Ext12M31],
    u1_model: &[Ext12M31],
    u1_u: &[Ext12M31],
) -> [u8; 64] {
    let mut h = oboro_core::Sha512::new();
    h.update(b"OBORO-U1-ROWS-V1:");
    for row in [u1_d0, u1_d1, u1_model, u1_u] {
        h.update(&(row.len() as u64).to_le_bytes());
        for &x in row {
            h.update(&x.to_le_bytes());
        }
    }
    h.finalize()
}

fn pack_12_m31(slice: &[M31]) -> Ext12M31 {
    let mut arr = [M31::ZERO; 12];
    arr.copy_from_slice(&slice[..12]);
    Ext12M31::from_m31_limbs(arr)
}

fn read_u32(b: &[u8]) -> u32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&b[..4]);
    u32::from_le_bytes(raw)
}

fn write_ext12_vec(out: &mut Vec<u8>, v: &[Ext12M31]) {
    out.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn write_m31_vec(out: &mut Vec<u8>, v: &[M31]) {
    out.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        out.extend_from_slice(&x.value().to_le_bytes());
    }
}

fn write_auth_path(out: &mut Vec<u8>, path: &MerkleAuthPath512) {
    out.extend_from_slice(&path.salt);
    out.extend_from_slice(&(path.siblings.len() as u32).to_le_bytes());
    for sib in &path.siblings {
        out.extend_from_slice(sib);
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn is_empty(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], VerifyError> {
        if self.pos.saturating_add(n) > self.buf.len() {
            return Err(VerifyError::MalformedPayload {
                reason: "unexpected EOF in .obp payload",
            });
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, VerifyError> {
        Ok(read_u32(self.take(4)?))
    }

    fn read_digest(&mut self) -> Result<[u8; 64], VerifyError> {
        let mut out = [0u8; 64];
        out.copy_from_slice(self.take(64)?);
        Ok(out)
    }

    fn read_ext12(&mut self) -> Result<Ext12M31, VerifyError> {
        let mut raw = [0u8; 48];
        raw.copy_from_slice(self.take(48)?);
        Ext12M31::from_le_bytes(&raw).ok_or(VerifyError::MalformedPayload {
            reason: "non-canonical M31 limb in Ext12M31",
        })
    }

    fn read_ext12_vec(&mut self) -> Result<Vec<Ext12M31>, VerifyError> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len.min(4096));
        for _ in 0..len {
            out.push(self.read_ext12()?);
        }
        Ok(out)
    }

    fn read_m31_vec(&mut self) -> Result<Vec<M31>, VerifyError> {
        let len = self.read_u32()? as usize;
        let mut out = Vec::with_capacity(len.min(4096));
        for _ in 0..len {
            let raw = self.read_u32()?;
            let m = M31::from_canonical_checked(raw).ok_or(VerifyError::MalformedPayload {
                reason: "non-canonical M31 element in opened column",
            })?;
            out.push(m);
        }
        Ok(out)
    }

    fn read_auth_path(&mut self, leaf_index: usize) -> Result<MerkleAuthPath512, VerifyError> {
        let mut salt = [0u8; LEAF_SALT_BYTES];
        salt.copy_from_slice(self.take(LEAF_SALT_BYTES)?);
        let depth = self.read_u32()? as usize;
        if depth > 32 {
            return Err(VerifyError::MalformedPayload {
                reason: "Merkle path depth > 32",
            });
        }
        let mut siblings = Vec::with_capacity(depth);
        for _ in 0..depth {
            siblings.push(self.read_digest()?);
        }
        Ok(MerkleAuthPath512 {
            leaf_index,
            salt,
            siblings,
        })
    }
}
