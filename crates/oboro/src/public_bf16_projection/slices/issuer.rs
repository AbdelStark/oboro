//! Public OBPX issuance. Reuse a registered tile across cohorts, and
//! contract every nonzero byte lane of a plane in one signed × unsigned
//! GEMM. Only an authenticated opening can establish these products.
use super::*;
use oboro_ir::native_fp::{input_slices::SliceSchedule, NativeFpError};
use oboro_prover::native_projection::Bf16DigitSource;

/// A registered tile keeps either its whole codeword or just the
/// coefficients and tree needed to re-encode after the root barrier.
#[derive(Clone, Copy)]
pub enum SliceSource<'a> {
    Materialized(&'a Bf16DigitSource),
    Streamed(&'a Bf16ResidentSource),
}

impl<'a> From<&'a Bf16DigitSource> for SliceSource<'a> {
    fn from(source: &'a Bf16DigitSource) -> Self {
        Self::Materialized(source)
    }
}

impl<'a> From<&'a Bf16ResidentSource> for SliceSource<'a> {
    fn from(source: &'a Bf16ResidentSource) -> Self {
        Self::Streamed(source)
    }
}

impl<'a> SliceSource<'a> {
    pub(super) fn parts(self) -> (&'a [i8], &'a SaltedMerkleTree512) {
        match self {
            Self::Materialized(s) => (&s.packed, &s.tree),
            Self::Streamed(s) => (&s.packed, &s.tree),
        }
    }
}

/// A prepared public source. The root check here selects the right tree.
/// The verifier still checks the opening against the registered root.
pub struct SliceIssuer<'a> {
    tile: &'a RegisteredTile<'a>,
    packed: &'a [i8],
}

/// Independent caller inputs for one public claims frame.
#[derive(Clone, Copy)]
pub struct CohortInputs<'a> {
    pub activations: &'a [Vec<u16>],
    pub expected: &'a [Vec<u16>],
}

/// Provisional public OBPX frames and the total work spent issuing them.
/// Counts include retries. One lane is one full matrix-vector product
/// for one weight plane. A correction lane is shared across positions.
pub struct IssuedClaims {
    pub frames: Vec<Vec<u8>>,
    pub byte_lanes: usize,
    pub correction_lanes: usize,
    pub retries: usize,
}

impl RegisteredTile<'_> {
    /// Check the packed extent and digit domain once before issuing cohorts.
    pub fn issuer<'a>(
        &'a self,
        source: impl Into<SliceSource<'a>>,
    ) -> Result<SliceIssuer<'a>, OboroError> {
        let (packed, tree) = source.into().parts();
        let a = self.anchor;
        let size = a.rows.next_power_of_two() * a.k.next_power_of_two();
        if tree.root() != a.root
            || packed.len() != size * a.weight_grid.len().next_power_of_two()
            || packed.contains(&i8::MIN)
        {
            return Err(invalid("wrong registered slice planes"));
        }
        // K is padded to the next power of two, with zero activation
        // coefficients. Even two worst-case uncorrected partials fit.
        const _: () = assert!(
            MAX_NATIVE_DOT_LEN.is_power_of_two()
                && MAX_NATIVE_DOT_LEN <= oboro_cuda::MAX_SAFE_INT32_K
        );
        oboro_core::check_integer_span(2 * 127 * 255 * MAX_NATIVE_DOT_LEN as i128)
            .map_err(|_| invalid("slice product exceeds the integer span"))?;
        Ok(SliceIssuer { tile: self, packed })
    }
}

struct Attempt {
    position: usize,
    schedule: Option<SliceSchedule>,
    plan: InputSlices,
}

struct Lane {
    start: usize,
    signed: bool,
    scale: i64,
}

// Cells within each lane are contiguous. Row padding in the packed
// matrix is ignored. Every activation and the shared unit lane have
// zero column padding, including when a signed byte denotes zero.
struct Batch {
    stride: usize,
    bytes: Vec<u8>,
    lanes: Vec<Lane>,
}

impl Batch {
    fn new(k: usize) -> Self {
        let stride = k.next_power_of_two();
        let mut bytes = vec![0; stride];
        bytes[..k].fill(1);
        Self {
            stride,
            bytes,
            lanes: Vec::new(),
        }
    }

    fn push(&mut self, start: usize, signed: bool, scale: i64, v: impl Iterator<Item = u8>) {
        let end = self.bytes.len() + self.stride;
        self.bytes.extend(v);
        self.bytes.resize(end, 0);
        self.lanes.push(Lane {
            start,
            signed,
            scale,
        });
    }

    fn factor(&mut self, start: usize, x: &[i16]) {
        if x.iter().all(|&x| x == 0) {
            return;
        }
        if x.iter().all(|&x| i8::try_from(x).is_ok()) {
            self.push(start, true, 1, x.iter().map(|&x| (x as u8) ^ 128));
            return;
        }
        // x = (x mod 256) + 256 floor(x/256), including i16::MIN.
        if x.iter().any(|&x| x as u8 != 0) {
            self.push(start, false, 1, x.iter().map(|&x| x as u8));
        }
        if x.iter().any(|&x| x >> 8 != 0) {
            self.push(start, true, 256, x.iter().map(|&x| ((x >> 8) as u8) ^ 128));
        }
    }

    fn add(
        self,
        backend: &dyn GpuKernelBackend,
        weights: &[i8],
        sums: &mut [i64],
        counts: &mut IssuedClaims,
    ) -> Result<(), OboroError> {
        if self.lanes.is_empty() {
            return Ok(());
        }
        let rows = weights.len() / self.stride;
        let products = backend.int8_gemm(weights, &self.bytes, self.stride)?;
        if products.len() != rows * (1 + self.lanes.len()) {
            return Err(invalid("wrong slice product extent"));
        }
        counts.byte_lanes += 1 + self.lanes.len();
        counts.correction_lanes += 1;
        let (ones, dots) = products.split_at(rows);
        // Unbias only signed lanes. Reassemble in Z, never in M31.
        // Each live dot has magnitude <= 127 * 32768 * K per plane.
        // Even arbitrary i32 backend results stay below 2^51 across
        // eight planes, two lanes each, including scaled corrections.
        for (lane, dot) in self.lanes.iter().zip(dots.chunks_exact(rows)) {
            let bias = if lane.signed { 128 } else { 0 };
            let dst = &mut sums[lane.start..lane.start + rows];
            for ((acc, &y), &one) in dst.iter_mut().zip(dot).zip(ones) {
                *acc += lane.scale * (i64::from(y) - bias * i64::from(one));
            }
        }
        Ok(())
    }
}

struct RowClaims {
    schedule: Option<SliceSchedule>,
    sums: Vec<i32>,
}

impl SliceIssuer<'_> {
    fn contract(
        &self,
        backend: &dyn GpuKernelBackend,
        attempts: &[Attempt],
        counts: &mut IssuedClaims,
    ) -> Result<Vec<i64>, OboroError> {
        let a = self.tile.anchor;
        let size = a.rows.next_power_of_two() * a.k.next_power_of_two();
        let groups: usize = attempts.iter().map(|p| p.plan.groups().len()).sum();
        let mut sums = vec![0; a.rows * groups];
        for (i, plane) in self
            .packed
            .chunks_exact(size)
            .take(a.weight_grid.len())
            .enumerate()
        {
            let mut batch = Batch::new(a.k);
            for (g, x) in attempts.iter().flat_map(|p| p.plan.groups()).enumerate() {
                batch.factor(g * a.rows, &x[i * a.k..(i + 1) * a.k]);
            }
            let weights = &plane[..a.rows * batch.stride];
            batch.add(backend, weights, &mut sums, counts)?;
        }
        Ok(sums)
    }

    /// Issue one cohort of public claims. Compare every delivered BF16
    /// word before returning. If a proposed interval was ambiguous, use
    /// exact diagonals for that position before publication. No failed
    /// output comparison or failed proof can trigger this retry.
    pub fn issue(
        &self,
        backend: &dyn GpuKernelBackend,
        activations: &[Vec<u16>],
        expected: &[Vec<u16>],
        limits: &WireLimits,
    ) -> Result<IssuedClaims, OboroError> {
        self.issue_cohorts(
            backend,
            &[CohortInputs {
                activations,
                expected,
            }],
            limits,
        )
    }

    /// Share a weight upload across at most eight cohorts. The device
    /// sees at most 256 positions × 15 groups × two byte lanes, plus
    /// one correction, per plane. A retry replaces a subset of positions.
    /// Each frame independently obeys the wire limits. All frames stay
    /// local until every output comparison and size check has succeeded.
    pub fn issue_cohorts(
        &self,
        backend: &dyn GpuKernelBackend,
        cohorts: &[CohortInputs<'_>],
        limits: &WireLimits,
    ) -> Result<IssuedClaims, OboroError> {
        if !(1..=8).contains(&cohorts.len()) {
            return Err(invalid("wrong slice issuer cohort count"));
        }
        let a = self.tile.anchor;
        let mut pairs = Vec::new();
        for &CohortInputs {
            activations,
            expected,
        } in cohorts
        {
            check_cohort(activations, a.k, limits)?;
            if activations.len() != expected.len() || expected.iter().any(|e| e.len() != a.rows) {
                return Err(invalid("wrong slice output shape"));
            }
            // A tentative schedule can be wider than its exact retry.
            // Charge the minimum possible frame now. pack_checked checks
            // both actual extents after all retries.
            check_size(
                HEADER_BYTES + activations.len() * (2 + 4 * a.rows),
                cap(limits),
            )?;
            pairs.extend(activations.iter().zip(expected));
        }
        let mut attempts = Vec::with_capacity(pairs.len());
        let mut slots = Vec::with_capacity(pairs.len());
        for (position, &(input, _)) in pairs.iter().enumerate() {
            let (schedule, plan) =
                SliceSchedule::suggest_with_plan(a.weight_grid, &self.tile.norms, input, a.rows)?;
            attempts.push(Attempt {
                position,
                schedule,
                plan,
            });
            slots.push(None);
        }
        let mut result = IssuedClaims {
            frames: Vec::new(),
            byte_lanes: 0,
            correction_lanes: 0,
            retries: 0,
        };
        while !attempts.is_empty() {
            let values = self.contract(backend, &attempts, &mut result)?;
            let mut data = values.as_slice();
            let mut retry = Vec::new();
            for Attempt {
                position,
                schedule,
                plan,
            } in attempts
            {
                let groups = plan.groups().len();
                let (columns, rest) = data.split_at(groups * a.rows);
                data = rest;
                let mut sums = vec![0; columns.len()];
                for (g, col) in columns.chunks_exact(a.rows).enumerate() {
                    for (dst, &x) in sums[g..].iter_mut().step_by(groups).zip(col) {
                        *dst = i32::try_from(x).map_err(|_| invalid("wide slice result"))?;
                    }
                }
                match plan.unverified_outputs(a.rows, &sums) {
                    Ok(words) if &words == pairs[position].1 => {
                        // Store only accepted claims. Each slot retains its
                        // own schedule through retries in other positions.
                        slots[position] = Some(RowClaims { schedule, sums });
                    }
                    Ok(_) => return Err(invalid("slice output disagrees with capture")),
                    Err(NativeFpError::EnclosureMismatch | NativeFpError::Overflow)
                        if schedule.is_some() =>
                    {
                        let plan = InputSlices::diagonals(a.weight_grid, pairs[position].0)?;
                        retry.push(Attempt {
                            position,
                            schedule: None,
                            plan,
                        });
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            result.retries += retry.len();
            attempts = retry;
        }
        let positions = slots
            .iter()
            .map(|slot| {
                let entry = slot
                    .as_ref()
                    .ok_or_else(|| invalid("missing slice position"))?;
                let (cut, widths) = match &entry.schedule {
                    Some(s) => (s.cut, s.widths.as_slice()),
                    None => (0, &[][..]),
                };
                Ok(PositionClaims {
                    cut,
                    widths,
                    sums: &entry.sums,
                })
            })
            .collect::<Result<Vec<_>, OboroError>>()?;
        let mut claims = positions.as_slice();
        for group in cohorts {
            let (own, rest) = claims.split_at(group.activations.len());
            result.frames.push(self.tile.pack_checked(own, limits)?);
            claims = rest;
        }
        debug_assert!(claims.is_empty());
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_cuda::CpuReferenceGpuBackend;

    fn contract_for_test(weights: &[i8], inputs: &[Vec<i16>]) -> Vec<i64> {
        let k = inputs[0].len();
        let mut batch = Batch::new(k);
        let rows = weights.len() / batch.stride;
        for (i, factor) in inputs.iter().enumerate() {
            batch.factor(rows * i, factor);
        }
        let mut actual = vec![0; rows * inputs.len()];
        let mut counts = IssuedClaims {
            frames: vec![],
            byte_lanes: 0,
            correction_lanes: 0,
            retries: 0,
        };
        batch
            .add(&CpuReferenceGpuBackend, weights, &mut actual, &mut counts)
            .unwrap();
        let mut expected = Vec::new();
        for v in inputs {
            for w in weights.chunks_exact(k.next_power_of_two()) {
                expected.push(
                    w.iter()
                        .zip(v)
                        .map(|(&w, &x)| i64::from(w) * i64::from(x))
                        .sum::<i64>(),
                );
            }
        }
        assert_eq!(actual, expected);
        actual
    }

    #[test]
    fn exact_retry_can_be_smaller_than_the_tentative_schedule() {
        // This is a local contraction test. No PCS tree or proof is used.
        let k = MAX_NATIVE_DOT_LEN;
        let mut row = vec![0x42feu16; k];
        row[k - 4..].fill(0);
        let mut x = [0x4640u16, 0xc640].repeat(k / 2);
        x[k - 4..].copy_from_slice(&[0x3f80, 0x4000, 0, 0]);
        let grid = Bf16DigitGrid::from_words(&row).unwrap();
        let norms = PlaneNorm::from_tile(grid, &row.repeat(2), k).unwrap();
        let s = SliceSchedule::suggest(grid, &norms, &x, 2)
            .unwrap()
            .unwrap();
        assert_eq!((s.cut, s.widths), (1, vec![11, 16]));
        let anchor = Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512: [0; 64],
            rows: 2,
            k,
            weight_grid: grid,
            low_output_bits: 0,
            levels: vec![],
            source_ids: vec![],
        };
        let tile = RegisteredTile {
            anchor: &anchor,
            registry: [0; 64],
            pin: [0; 64],
            slot: 0,
            offset: 0,
            norms,
        };
        let mut packed = vec![127i8; k];
        packed[k - 4..].fill(0);
        let packed = packed.repeat(2);
        let issuer = SliceIssuer {
            tile: &tile,
            packed: &packed,
        };
        // At cut 1 the interval straddles zero. Complete diagonals
        // need only two header bytes and four restored i32 values.
        for n in [1, 2] {
            let inputs = vec![x.clone(); n];
            let out = vec![vec![0; 2]; n];
            let exact = WireLimits {
                max_obp_bytes: 16 + 18 * n,
                ..WireLimits::default()
            };
            let short = WireLimits {
                max_obp_bytes: exact.max_obp_bytes - 1,
                ..exact
            };
            let issue =
                |limits: &WireLimits| issuer.issue(&CpuReferenceGpuBackend, &inputs, &out, limits);
            let broad = issue(&WireLimits::default()).unwrap();
            assert_eq!(broad.retries, n);
            assert_eq!(broad.frames[0].len(), 16 + 4 * n);
            assert_eq!(
                tile.unverified_outputs(&inputs, &broad.frames[0], &exact)
                    .unwrap(),
                out
            );
            assert!(tile
                .unverified_outputs(&inputs, &broad.frames[0], &short)
                .is_err());
            assert!(issue(&short).is_err());
            assert_eq!(issue(&exact).unwrap().frames[0], broad.frames[0]);
        }
    }

    #[test]
    fn exact_extrema_and_all_signed_high_and_low_byte_pairs() {
        let k = MAX_NATIVE_DOT_LEN;
        let weights = [
            vec![-127; k],
            vec![127; k],
            (0..k).map(|j| (j as i32 % 255 - 127) as i8).collect(),
        ]
        .concat();
        let mut arrays: Vec<Vec<i16>> =
            [i16::MIN, i16::MAX, -128, -1, 0, 1, 127, 128, 255, 256, -256]
                .into_iter()
                .map(|x| vec![x; k])
                .collect();
        let pairs = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
        arrays.extend(pairs.chunks_exact(k).map(<[i16]>::to_vec));
        let out = contract_for_test(&weights, &arrays);
        assert!(out[0] > i64::from(i32::MAX));
        assert_eq!(out[0], -out[1]);
    }

    #[test]
    fn asymmetric_signed_rows_ignore_column_padding() {
        // Nonzero padding catches treating padded signed-zero lanes
        // as 128 while the corresponding correction is zero, or vice versa.
        let w = [3, -4, 8, -126, 6, -52, 1, 123, -1, 127, 99, 77];
        let x = [
            vec![0; 3],
            vec![-127, 0, 127],
            vec![1, 255, 128],
            vec![0, 256, -256],
            vec![i16::MIN, -257, i16::MAX],
        ];
        contract_for_test(&w, &x);
        contract_for_test(&w, &[vec![0; 3]]);
    }
}
