//! Shared containers, codecs, and polynomial evaluations for the single-matrix proof.

mod error;
pub use error::VerifyError;

mod single_matrix;
pub use single_matrix::{
    begin_single_matrix_transcript, checked_obp_payload_len, squeeze_digit_beta,
    supports_single_matrix_mode,
};

use crate::{
    eval_circle_coeff_row, validate_circle_randomizer_tail, CirclePoint, MerkleAuthPath512,
    UdrError, LEAF_SALT_BYTES,
};
use oboro_core::wire::{WireCursor, WireLimits};
use oboro_core::{
    ArithmeticProfile, Ext12M31, ObrmHeader, ObroHeader, RegimeFlags, WireError, M31,
};

/// Statement carrying the certified single-matrix model geometry.
pub type PublicStatement = oboro_core::wire::SingleMatrixStatement<ObmCertificate>;

// Single-matrix proof limits from docs/spec/10-data-model.md §6.
pub const MAX_OPENINGS: usize = 8_192;
pub const MAX_U1_LOG_COLS: u8 = 20;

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
        let mut cur = WireCursor::new(body);
        let rows_j = cur.read_u32()?;
        let cols_k = cur.read_u32()?;
        let log_cols_c = cur.read_u8()?;
        let blowup_bits = cur.read_u8()?;
        let r_rand = cur.read_u32()?;
        let epochs_p = cur.read_u32()?;
        let q_open = cur.read_u32()?;
        let model_root = cur.read_digest512()?;
        let cert = Self {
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
        };
        cert.validate_geometry()?;
        Ok(cert)
    }

    /// Check all dimensions required to commit and open one matrix proof.
    pub fn validate_geometry(&self) -> Result<(), VerifyError> {
        if self.q_open == 0 {
            return Err(UdrError::ZeroOpeningQueries.into());
        }
        let log_cols = u32::from(self.log_cols_c);
        let blowup = u32::from(self.blowup_bits);
        checked_obp_payload_len(
            self.rows_j as usize,
            self.cols_k as usize,
            log_cols,
            blowup,
            self.epochs_p as usize,
            self.q_open as usize,
        )
        .map_err(|reason| VerifyError::MalformedPayload { reason })?;
        crate::SteleUMask::<Ext12M31>::validate_packing(log_cols + blowup)?;
        validate_circle_randomizer_tail(self.cols_k as usize, self.r_rand as usize, log_cols)?;
        Ok(())
    }

    /// Numerical union bound using uncertified model and witness geometries.
    /// Applying the tensor-folding proximity theorem to the prototype's coupled
    /// mask challenges requires a separate argument.
    pub fn pcs_error(&self, c_cols: usize, n_domain: usize) -> Result<f64, UdrError> {
        let column_bits = u32::from(self.log_cols_c);
        let domain_bits = column_bits + u32::from(self.blowup_bits);
        if 1usize.checked_shl(column_bits) != Some(c_cols)
            || 1usize.checked_shl(domain_bits) != Some(n_domain)
        {
            return Err(UdrError::InvalidCodeGeometry { c_cols, n_domain });
        }
        let table_error = |rows: u64| {
            crate::compute_policy3_udr_pcs_error(
                c_cols,
                n_domain,
                rows.next_power_of_two().trailing_zeros(),
                self.q_open as usize,
            )
        };
        let model = table_error(self.total_model_rows())?;
        let witness = table_error(WITNESS_COMMITTED_ROWS as u64)?;
        Ok(oboro_core::transcript::round_error_up(model + witness))
    }

    /// Exact data and mask row count, including on 32-bit hosts.
    pub const fn total_model_rows(&self) -> u64 {
        self.rows_j as u64 + 12 * (1 + self.epochs_p as u64)
    }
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
        let limits = WireLimits::default();
        let mut cur = WireCursor::new(body);
        let wit_root = cur.read_digest512()?;
        let digit_claims = [cur.read_ext12()?, cur.read_ext12()?];
        let sumcheck_rounds =
            cur.read_vec_bounded(usize::from(limits.max_sumcheck_rounds), 3 * 48, |cur| {
                Ok([cur.read_ext12()?, cur.read_ext12()?, cur.read_ext12()?])
            })?;
        let psc_y_poly = [cur.read_ext12()?, cur.read_ext12()?, cur.read_ext12()?];
        let delta_ood = cur.read_ext12()?;
        let mut read_u1 = || cur.read_vec_bounded(1 << MAX_U1_LOG_COLS, 48, WireCursor::read_ext12);
        let u1_d0 = read_u1()?;
        let u1_d1 = read_u1()?;
        let u1_model = read_u1()?;
        let u1_u = read_u1()?;

        // Each opening contains an index, two column lengths, two salts and two path lengths.
        let min_opening_bytes = 5 * 4 + 2 * LEAF_SALT_BYTES;
        let openings = cur.read_vec_bounded(MAX_OPENINGS, min_opening_bytes, |cur| {
            let query_index = cur.read_u32()? as usize;
            let model_column =
                cur.read_vec_bounded(limits.max_active_rows as usize, 4, WireCursor::read_m31)?;
            let model_path = read_auth_path(cur, query_index)?;
            let witness_column =
                cur.read_vec_bounded(limits.max_active_rows as usize, 4, WireCursor::read_m31)?;
            let witness_path = read_auth_path(cur, query_index)?;
            Ok(OpenedColumnPair {
                query_index,
                model_column,
                model_path,
                witness_column,
                witness_path,
            })
        })?;
        cur.ensure_empty(None)?;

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
    let prefix = log_k
        .checked_mul(3)
        .and_then(|len| packed.get(..len))
        .ok_or(VerifyError::MalformedPayload {
            reason: "truncated packed Stele-U coefficients",
        })?;
    let mut total_sum = Ext12M31::ZERO;
    // The Plain reduction of each earlier absent variable contributes
    // phi(1) = 2. Thus round j contributes 2^j * (w_j(0) + w_j(1)).
    for (round, w) in prefix.chunks_exact(3).enumerate().rev() {
        if round + 1 < log_k && w[0] != Ext12M31::ZERO {
            return Err(VerifyError::SteleUZeroSumViolated);
        }
        total_sum = total_sum + total_sum + w[0] + w[0] + w[1] + w[2];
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
    // Each w_l(X_l) is multiplied by the product of the subsequent X_j.
    for (&rk, w) in r_k.iter().zip(packed.chunks_exact(3)) {
        let w_at_r = w[0] + rk * (w[1] + rk * w[2]);
        acc = acc * rk + w_at_r;
        prod_all_rk *= rk;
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

fn read_auth_path(
    cur: &mut WireCursor<'_>,
    leaf_index: usize,
) -> Result<MerkleAuthPath512, WireError> {
    let salt = cur.read_digest512()?;
    let siblings = cur.read_vec_bounded(32, 64, WireCursor::read_digest512)?;
    Ok(MerkleAuthPath512 {
        leaf_index,
        salt,
        siblings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certificate_budget_uses_its_own_geometry_and_wide_row_count() {
        let mut cert = ObmCertificate {
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            flags: RegimeFlags::default_zk_cached(),
            rows_j: 8,
            cols_k: 16,
            log_cols_c: 5,
            blowup_bits: 2,
            r_rand: 9,
            epochs_p: 4,
            q_open: 871,
            model_root: [0; 64],
        };
        assert!(cert.pcs_error(32, 128).is_ok());
        assert!(cert.pcs_error(32, 256).is_err());
        assert!(cert.pcs_error(16, 128).is_err());
        cert.log_cols_c = u8::MAX;
        assert!(cert.pcs_error(32, 128).is_err());
        cert.epochs_p = u32::MAX;
        cert.rows_j = u32::MAX;
        assert_eq!(cert.total_model_rows(), 55_834_574_847);
    }

    #[test]
    fn opening_count_requires_space_for_both_salted_paths() {
        // Root, six extension elements, and the five empty round/row vectors.
        let mut payload = vec![0; 64 + 6 * 48 + 5 * 4];
        payload.extend_from_slice(&1u32.to_le_bytes());
        let header = ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            payload.len() as u64,
        );
        let bytes = [header.encode().as_slice(), &payload].concat();
        assert_eq!(
            ObpProof::from_obp_bytes(&bytes, true),
            Err(VerifyError::Wire(WireError::UnexpectedEof {
                needed: 148,
                remaining: 0,
            }))
        );
    }
}
