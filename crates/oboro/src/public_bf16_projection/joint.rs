//! OBPR v2 for one registered source tile and all positions of an ordered request.
use super::wire::{check_size, invalid, open_frame, HEADER_BYTES, RECEIPT, TAG_BYTES};
use super::*;
use oboro_pcs::{interlevel::composed_recursive_error, udr::require_policy3_security};

const MAX_POSITIONS: usize = 32;
const MAX_FRAME: usize = 32 << 20;
const MAX_INPUT_DIGITS: u32 = 38;

struct Layout {
    grids: Vec<Bf16DigitGrid>,
    prefix: usize,
}

impl Bf16ProjectionAnchor {
    /// Conservative interactive error for one tile including all recursive
    /// levels and the joint contraction. Reserve the full finite activation grid.
    pub fn joint_interactive_error(&self, positions: usize) -> Result<f64, OboroError> {
        if !(1..=MAX_POSITIONS).contains(&positions) {
            return Err(invalid("invalid joint projection position count"));
        }
        let degree = self.row_bits()? + self.weight_grid.len() as u32 - 1
            + (MAX_INPUT_DIGITS - 1)
            + u32::from(positions > 1);
        Ok(composed_recursive_error::<F>(&self.levels, degree)?)
    }

    fn joint_layout(
        &self,
        activations: &[Vec<u16>],
        limits: &WireLimits,
    ) -> Result<Layout, OboroError> {
        self.validate_portable(limits)?;
        let error = self.joint_interactive_error(activations.len())?;
        require_policy3_security(error).map_err(VerifyError::from)?;
        if activations.len() > usize::from(limits.max_batch_size)
            || self
                .source_ids
                .windows(2)
                .any(|s| s[0].checked_add(1) != Some(s[1]))
        {
            return Err(invalid(
                "invalid joint projection source IDs or cohort limit",
            ));
        }
        let mut grids = Vec::with_capacity(activations.len());
        let mut prefix = HEADER_BYTES + TAG_BYTES;
        for x in activations {
            if x.len() != self.k {
                return Err(invalid("joint activation width differs from source"));
            }
            let grid = Bf16DigitGrid::from_words(x)?;
            let stride = 2 + 4 * (self.weight_grid.len() + grid.len() - 1);
            prefix = self
                .rows
                .checked_mul(stride)
                .and_then(|n| prefix.checked_add(n))
                .ok_or_else(|| invalid("joint projection prefix overflow"))?;
            grids.push(grid);
        }
        check_size(prefix, limits.max_obp_bytes.min(MAX_FRAME))?;
        Ok(Layout { grids, prefix })
    }

    /// Bytes occupied by the v2 header, context, serving words and diagonals.
    pub fn joint_receipt_prefix_bytes(
        &self,
        activations: &[Vec<u16>],
    ) -> Result<usize, OboroError> {
        Ok(self
            .joint_layout(activations, &WireLimits::default())?
            .prefix)
    }

    fn joint_context(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        grids: &[Bf16DigitGrid],
    ) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"OBORO-OBPR2-context");
        h.update(&context.registry_sha512);
        h.update(&0u64.to_le_bytes()); // Immutable registration epoch.
        h.update(&context.request_sha512);
        h.update(&context.source_slot.to_le_bytes());
        h.update(&context.output_row_offset.to_le_bytes());
        h.update(&oboro_core::sha512(&self.canonical_payload()));
        h.update(&(activations.len() as u32).to_le_bytes());
        for (p, (x, grid)) in activations.iter().zip(grids).enumerate() {
            h.update(&(p as u32).to_le_bytes());
            h.update(&grid.exponent().to_le_bytes());
            h.update(&[grid.len() as u8]);
            h.update(&digest(x.iter().map(|w| w.to_le_bytes())));
        }
        h.finalize()
    }

    fn prepare_joint(
        &self,
        binding: &[u8; 64],
        activations: &[Vec<u16>],
        grids: &[Bf16DigitGrid],
        outputs: &[Vec<u16>],
        diagonals: &[Vec<i32>],
    ) -> Result<Prepared, OboroError> {
        if outputs.len() != activations.len() || diagonals.len() != activations.len() {
            return Err(invalid("joint claims omit or add a position"));
        }
        let mut h = Sha512::new();
        h.update(b"OBORO-OBPR2-claims");
        h.update(binding);
        for (p, ((&grid, y), sums)) in grids.iter().zip(outputs).zip(diagonals).enumerate() {
            Bf16ProjectionContractions::verify_diagonal_outputs(
                self.weight_grid,
                grid,
                self.k,
                self.rows,
                sums,
                y,
            )?;
            h.update(&(p as u32).to_le_bytes());
            h.update(&digest(y.iter().map(|w| w.to_le_bytes())));
            h.update(&digest(sums.iter().map(|w| w.to_le_bytes())));
        }

        let mut tr = Transcript512::new(b"OBORO-public-bf16-joint-diagonal-ext16-v1");
        let flags = RegimeFlags::from_bits_checked(0).expect("public digit projection");
        tr.absorb_wire_header(
            &ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode(),
        )?;
        tr.absorb_phase1_root(b"registered-digit-codeword", &self.root)?;
        tr.absorb_digest(b"joint-context", binding)?;
        tr.absorb_digest(b"joint-claims", &h.finalize())?;
        let lo = equality(&mut tr, self.low_output_bits, b"low-output-coordinate")?;
        let hi = equality(
            &mut tr,
            self.row_bits()? - self.low_output_bits,
            b"high-output-coordinate",
        )?;
        let z: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"joint-digit-point")?;
        let dw = self.weight_grid.len();
        let dx_max = grids
            .iter()
            .map(|g| g.len())
            .max()
            .expect("nonempty cohort");
        let z_powers = powers(z, dw + dx_max - 1);
        let mut rows: Vec<_> = z_powers[..dw]
            .iter()
            .flat_map(|&w| hi.iter().map(move |&h| w * h))
            .collect();
        rows.resize(dw.next_power_of_two() * hi.len(), F::ZERO);
        let mut input = vec![F::ZERO; self.k.next_power_of_two()];
        let mut digits = vec![0i8; dx_max];
        let mut value = F::ZERO;
        for (p, ((x, &grid), sums)) in activations.iter().zip(grids).zip(diagonals).enumerate() {
            let lambda: F = if p == 0 {
                F::ONE
            } else {
                tr.squeeze_ext(ChallengePhase::Sumcheck, b"position-coefficient")?
            };
            for (dst, &word) in input.iter_mut().zip(x) {
                let digits = &mut digits[..grid.len()];
                grid.digits(word, digits)?;
                let at_z = digits
                    .iter()
                    .zip(&z_powers)
                    .fold(F::ZERO, |s, (&digit, &power)| {
                        s + power.scale_m31(M31::from_i64(i64::from(digit)))
                    });
                *dst += lambda * at_z;
            }
            let mut at_position = F::ZERO;
            for (o, row) in sums.chunks_exact(dw + grid.len() - 1).enumerate() {
                let at_z = row.iter().zip(&z_powers).fold(F::ZERO, |s, (&n, &power)| {
                    s + power.scale_m31(M31::from_i64(i64::from(n)))
                });
                at_position += at_z * lo[o % lo.len()] * hi[o / lo.len()];
            }
            value += lambda * at_position;
        }
        let columns = lo
            .iter()
            .flat_map(|&l| input.iter().map(move |&v| l * v))
            .collect();
        Ok(Prepared {
            transcript: tr,
            rows,
            columns,
            value,
        })
    }

    /// Verify the ordered outputs of one OBPR v2 tile. The caller authenticates
    /// the request/registry pins and derives each position's true graph activation.
    pub fn verify_joint_receipt(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<u16>>, OboroError> {
        let mut cur = open_frame(bytes, RECEIPT, 2, limits.max_obp_bytes.min(MAX_FRAME))?;
        let layout = self.joint_layout(activations, limits)?;
        let binding = self.joint_context(context, activations, &layout.grids);
        if cur.read_digest512()? != binding {
            return Err(invalid("joint projection binding mismatch"));
        }
        let nested = WireLimits {
            max_obp_bytes: bytes
                .len()
                .checked_sub(layout.prefix)
                .ok_or_else(|| invalid("truncated joint projection claims"))?,
            ..*limits
        };
        // Prove the entire public prefix and mandatory recursive messages fit
        // before allocating rows/diagonals from the untrusted frame.
        self.validate_portable(&nested)?;
        let mut outputs = Vec::with_capacity(activations.len());
        let mut diagonals = Vec::with_capacity(activations.len());
        for grid in &layout.grids {
            let words = cur.read_exact(self.rows * 2)?;
            let sums = cur.read_exact(self.rows * (self.weight_grid.len() + grid.len() - 1) * 4)?;
            outputs.push(
                words
                    .chunks_exact(2)
                    .map(|w| u16::from_le_bytes([w[0], w[1]]))
                    .collect(),
            );
            diagonals.push(
                sums.chunks_exact(4)
                    .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes")))
                    .collect(),
            );
        }
        let body = cur.read_exact(nested.max_obp_bytes)?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = self.prepare_joint(&binding, activations, &layout.grids, &outputs, &diagonals)?;
        self.claim(&rows, &columns, value)
            .verify_encoded(&mut transcript, body, &nested)?;
        Ok(outputs)
    }

    /// Issue a public joint receipt using one authenticated base and independent
    /// fresh salts for each successor leaf. The hook starts the encoding timer.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_joint_receipt(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        outputs: &[Vec<u16>],
        diagonals: &[Vec<i32>],
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<Vec<u8>, OboroError> {
        let layout = self.joint_layout(activations, limits)?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let nested = WireLimits {
            max_obp_bytes: cap - layout.prefix,
            ..*limits
        };
        self.validate_portable(&nested)?;
        let binding = self.joint_context(context, activations, &layout.grids);
        let prepared =
            self.prepare_joint(&binding, activations, &layout.grids, outputs, diagonals)?;
        let proof = prepared.open(
            self,
            backend,
            packed_weights,
            tree,
            columns,
            successor_salts,
        )?;
        start_encoding();
        let body = proof.encode(&self.levels, &self.source_ids, SourceKind::M31, &nested)?;
        let mut frame =
            super::wire::begin_frame(RECEIPT, 2, layout.prefix - HEADER_BYTES + body.len(), cap)?;
        frame.extend(binding);
        for (y, sums) in outputs.iter().zip(diagonals) {
            for w in y {
                frame.extend(w.to_le_bytes());
            }
            for n in sums {
                frame.extend(n.to_le_bytes());
            }
        }
        frame.extend(body);
        Ok(frame)
    }
}
