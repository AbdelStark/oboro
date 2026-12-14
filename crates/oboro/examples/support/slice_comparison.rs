//! Paired issuance for the public input-slice diagnostic.
use oboro::core::WireLimits;
use oboro::public_bf16_projection::{
    slices::{CohortInputs, RegisteredTile, RetainedDiagonals},
    Bf16ProjectionAnchor,
};

// The session's single-cohort helpers are useful here only in tests.
#[cfg_attr(not(test), allow(dead_code))]
#[path = "joint_contractions.rs"]
mod joint_contractions;
pub(super) use joint_contractions::PositionSums;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    ReplayDiagonals,
    DiagonalsFirst,
    AlternativeFirst,
}

impl Order {
    pub(super) fn run<A, B>(
        self,
        diagonal: impl FnOnce() -> Result<A, Box<dyn std::error::Error>>,
        alternative: impl FnOnce() -> Result<B, Box<dyn std::error::Error>>,
    ) -> Result<(A, B), Box<dyn std::error::Error>> {
        if self == Self::AlternativeFirst {
            let b = alternative()?;
            Ok((diagonal()?, b))
        } else {
            Ok((diagonal()?, alternative()?))
        }
    }
}

fn pairs<'a>(
    inputs: &[CohortInputs<'a>],
) -> Result<Vec<joint_contractions::Cohort<'a>>, Box<dyn std::error::Error>> {
    if !(1..=8).contains(&inputs.len()) {
        return Err("expected one to eight cohorts".into());
    }
    Ok(inputs.iter().map(|g| (g.activations, g.expected)).collect())
}

pub(super) struct ClaimPanel {
    pub(super) frames: Vec<Vec<u8>>,
    pub(super) retained: Vec<RetainedDiagonals>,
    pub(super) contraction_us: u128,
    pub(super) device_frames: usize,
    pub(super) device_submissions: usize,
    // Keep the raw sums until the caller can audit them outside the timer.
    pub(super) products: PositionSums,
}

impl ClaimPanel {
    /// Include the omitted digits in the comparison. Return positions and raw bytes.
    pub(super) fn audit(
        &self,
        anchor: &Bf16ProjectionAnchor,
        panel: &[super::Group],
        limits: &WireLimits,
    ) -> Result<(usize, usize), Box<dyn std::error::Error>> {
        let positions = self.products.slices();
        let mut raw = positions.iter().copied();
        let mut bytes = 0;
        for g in panel {
            for saved in anchor.read_cohort_claims(&g.activations, &g.original, limits)? {
                if raw.next() != Some(saved.as_slice()) {
                    return Err("products differ from complete diagonals".into());
                }
                bytes += std::mem::size_of_val(saved.as_slice());
            }
        }
        if raw.next().is_some() || self.frames.len() != panel.len() {
            return Err("claim panel extent mismatch".into());
        }
        Ok((positions.len(), bytes))
    }
}

pub(super) fn claim_panel(
    backend: &dyn oboro::cuda::GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    tile: &RegisteredTile<'_>,
    weights: &[i8],
    inputs: &[CohortInputs<'_>],
    limits: &WireLimits,
    format: super::Format,
) -> Result<ClaimPanel, Box<dyn std::error::Error>> {
    let start = std::time::Instant::now();
    let products = joint_contractions::contract_cohorts(backend, anchor, weights, &pairs(inputs)?)?;
    let contraction_us = start.elapsed().as_micros();
    let positions = products.slices();
    if format == super::Format::Indexed {
        let groups: Vec<_> = inputs.iter().map(|g| g.activations).collect();
        let panel = joint_contractions::indexed_frames(backend, tile, &groups, &positions, limits)?;
        return Ok(ClaimPanel {
            frames: panel.frames,
            retained: Vec::new(),
            contraction_us,
            device_frames: panel.device_frames,
            device_submissions: panel.device_submissions,
            products,
        });
    }
    if format != super::Format::Grouped {
        return Err("slices require a separate issuer".into());
    }
    let mut raw = positions.as_slice();
    let mut frames = Vec::with_capacity(inputs.len());
    let mut retained = Vec::new();
    for g in inputs {
        let (sums, tail) = raw
            .split_at_checked(g.activations.len())
            .ok_or("missing product position")?;
        let (frame, cells) = tile.retain_grouped_claims(g.activations, sums, limits)?;
        retained.push(cells);
        frames.push(frame);
        raw = tail;
    }
    if !raw.is_empty() {
        return Err("extra product position".into());
    }
    Ok(ClaimPanel {
        frames,
        retained,
        device_frames: 0,
        device_submissions: 0,
        contraction_us,
        products,
    })
}

pub(super) struct DiagonalPanel {
    pub(super) frames: Vec<(Vec<u8>, [u8; 64])>,
    pub(super) device_packed: bool,
}

// Use the session's contraction and device packing, including the raw retry.
// Keep both sorts of frame in memory until the timer stops.
pub(super) fn diagonal_panel(
    backend: &dyn oboro::cuda::GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    weights: &[i8],
    inputs: &[CohortInputs<'_>],
    limits: &WireLimits,
) -> Result<DiagonalPanel, Box<dyn std::error::Error>> {
    let plan = joint_contractions::prepare(backend, anchor, weights, &pairs(inputs)?)?;
    let blocks = plan.try_pack()?;
    let sums;
    let raw = if blocks.is_none() {
        sums = plan.sums()?;
        sums.slices()
    } else {
        Vec::new()
    };
    drop(plan);
    let mut frames = Vec::with_capacity(inputs.len());
    let mut first = 0;
    for g in inputs {
        let end = first + g.activations.len();
        let mut frame = Vec::new();
        let digest = if let Some(packed) = &blocks {
            anchor.packed_claims_frame_into(
                g.activations,
                packed.get(first..end).ok_or("missing device position")?,
                limits,
                &mut frame,
            )?
        } else {
            anchor.claims_frame_slices_into(
                g.activations,
                raw.get(first..end).ok_or("missing diagonal position")?,
                limits,
                &mut frame,
            )?
        };
        first = end;
        frames.push((frame, digest));
    }
    if first != blocks.as_ref().map_or(raw.len(), Vec::len) {
        return Err("extra diagonal position".into());
    }
    Ok(DiagonalPanel {
        frames,
        device_packed: blocks.is_some(),
    })
}

#[cfg(test)]
#[test]
fn paired_diagonals_respect_cohort_boundaries_and_partial_tiles() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
    use oboro::pcs::LigeritoLevelSpec;

    let w = [
        0x3f80, 0xc300, 0x3fc0, 0, 0x4080, 0xc000, 0x8000, 0x3f80, 0x4300, 0, 0xbe80, 0x3f00,
        0xc000, 0x4040, 0x4000,
    ];
    let level = |level, log_cols| LigeritoLevelSpec {
        level,
        log_cols,
        log_rows: 1,
        blowup_bits: 1,
        cap_depth: 2,
        q_queries: 1800,
    };
    let a = Bf16ProjectionAnchor {
        root: [0; 64],
        raw_sha512: [0; 64],
        weight_grid: Bf16DigitGrid::from_words(&w).unwrap(),
        rows: 3,
        k: 5,
        low_output_bits: 2,
        levels: vec![level(0, 5), level(1, 4)],
        source_ids: vec![19, 20],
    };
    let packed = oboro::prover::native_projection::Bf16ResidentSource::planes(
        &w,
        a.k,
        a.weight_grid,
        &a.levels[0],
    )
    .unwrap();
    let xs = [
        vec![0x4000; 5],
        vec![0xbf80; 5],
        vec![0x4a00, 0x3f80, 0, 0, 0],
    ];
    let ys: Vec<_> = xs
        .iter()
        .map(|x| {
            Bf16ProjectionContractions::from_operands(&w, x)
                .unwrap()
                .output_bits
        })
        .collect();
    let mut inputs = [
        CohortInputs {
            activations: &xs[..2],
            expected: &ys[..2],
        },
        CohortInputs {
            activations: &xs[2..],
            expected: &ys[2..],
        },
    ];
    let run = |groups: &[CohortInputs<'_>]| {
        diagonal_panel(
            &CpuReferenceGpuBackend,
            &a,
            &packed,
            groups,
            &WireLimits::default(),
        )
    };
    let limits = WireLimits::default();
    let norms =
        oboro::ir::native_fp::input_slices::PlaneNorm::from_tile(a.weight_grid, &w, a.k).unwrap();
    let mut cat = b"OBNX\x01\0\0\0".to_vec();
    cat.extend(((64 + 9 * norms.len()) as u64).to_le_bytes());
    cat.extend(oboro::core::sha512(&a.encode(&limits).unwrap()));
    for n in norms {
        cat.push(n.max);
        cat.extend(n.one.to_le_bytes());
        cat.extend(n.squared.to_le_bytes());
    }
    let tile = RegisteredTile::single(&a, &oboro::core::sha512(&cat), &cat, &limits).unwrap();
    use super::Format;
    let issue = |groups: &[CohortInputs<'_>], format| {
        claim_panel(
            &CpuReferenceGpuBackend,
            &a,
            &tile,
            &packed,
            groups,
            &limits,
            format,
        )
    };
    let grouped = issue(&inputs, Format::Grouped).unwrap();
    let indexed = issue(&inputs, Format::Indexed).unwrap();
    assert_eq!(grouped.retained.len(), inputs.len());
    assert!(indexed.retained.is_empty());
    assert_eq!(indexed.device_frames, 0);
    assert_eq!(indexed.device_submissions, 0);
    {
        use oboro::core::{Ext12M31, M31};
        use oboro::cuda::{CudaError, GpuKernelBackend, IndexedClaimPosition};
        struct Retry<'a>(&'a [u8], Option<CudaError>);
        impl GpuKernelBackend for Retry<'_> {
            fn try_pack_indexed_panel(
                &self,
                _: usize,
                p: &[IndexedClaimPosition<'_>],
                _: &mut [usize],
            ) -> Result<Option<Vec<u8>>, CudaError> {
                assert_eq!(p.len(), 3);
                self.1.clone().map_or(Ok(None), Err)
            }
            fn try_pack_indexed(
                &self,
                _: usize,
                p: &[IndexedClaimPosition<'_>],
            ) -> Result<Option<Vec<u8>>, CudaError> {
                Ok((p.len() == 2).then(|| self.0.to_vec()))
            }
            fn tensor_core_split_gemv_ext12(
                &self,
                _: &[Ext12M31],
                _: &[i8],
                _: usize,
            ) -> Result<Vec<Ext12M31>, CudaError> {
                unreachable!()
            }
            fn lazy_dot_m31(&self, _: &[M31], _: &[M31]) -> M31 {
                unreachable!()
            }
        }
        let groups = inputs.each_ref().map(|g| g.activations);
        let raw = indexed.products.slices();
        let retry = |error| {
            joint_contractions::indexed_frames(
                &Retry(&indexed.frames[0][16..], error),
                &tile,
                &groups,
                &raw,
                &limits,
            )
        };
        for error in [
            None,
            Some(CudaError::HbmBudgetExceeded {
                bytes_per_gpu: 2,
                cap_bytes: 1,
            }),
        ] {
            let result = retry(error).unwrap();
            assert_eq!(result.frames, indexed.frames);
            assert_eq!((result.device_frames, result.device_submissions), (1, 1));
        }
        assert!(retry(Some(CudaError::HostDmaTransferFailed)).is_err());
        assert!(tile
            .try_indexed_panel(
                &CpuReferenceGpuBackend,
                &groups,
                &raw,
                &WireLimits {
                    max_batch_size: 1,
                    ..limits
                }
            )
            .is_err());
    }
    let mut all = Vec::new();
    let mut original = Vec::new();
    let mut raw_bytes = 0;
    let panel = run(&inputs).unwrap();
    assert!(!panel.device_packed);
    assert_eq!(panel.frames.len(), 2);
    for (i, (input, frame)) in inputs.iter().zip(panel.frames).enumerate() {
        let sums = joint_contractions::check_cohort(
            &CpuReferenceGpuBackend,
            &a,
            &packed,
            input.activations,
            input.expected,
        )
        .unwrap();
        assert_eq!(
            frame,
            a.claims_frame(input.activations, &sums, &WireLimits::default())
                .unwrap()
        );
        assert_eq!(
            grouped.frames[i],
            tile.grouped_claims(input.activations, &sums, &limits)
                .unwrap()
        );
        assert_eq!(
            indexed.frames[i],
            tile.indexed_claims(input.activations, &sums, &limits)
                .unwrap()
        );
        raw_bytes += sums
            .iter()
            .map(|x| std::mem::size_of_val(x.as_slice()))
            .sum::<usize>();
        all.extend(sums);
        original.push(super::Group {
            activations: input.activations.to_vec(),
            original: frame.0,
            alternative: vec![],
            request: [0; 64],
        });
    }
    for result in [&grouped, &indexed] {
        assert_eq!(
            result.audit(&a, &original, &limits).unwrap(),
            (3, raw_bytes)
        );
        assert!(result.audit(&a, &original[..1], &limits).is_err());
        original.swap(0, 1);
        assert!(result.audit(&a, &original, &limits).is_err());
        original.swap(0, 1);
    }
    // Alter a low digit that both formats omit and BF16 rounding hides.
    let x = &original[1].activations;
    let mut changed = a
        .read_cohort_claims(x, &original[1].original, &limits)
        .unwrap();
    changed[0][0] += 1;
    assert_eq!(grouped.frames[1][16] & 1, 0);
    assert_eq!(
        tile.grouped_claims(x, &changed, &limits).unwrap(),
        grouped.frames[1]
    );
    assert_eq!(
        Bf16ProjectionContractions::diagonal_outputs(
            a.weight_grid,
            Bf16DigitGrid::from_words(&x[0]).unwrap(),
            a.k,
            a.rows,
            &changed[0],
        )
        .unwrap(),
        ys[2],
    );
    assert_eq!(
        tile.indexed_claims(x, &changed, &limits).unwrap(),
        indexed.frames[1]
    );
    original[1].original = a.claims_frame(x, &changed, &limits).unwrap().0;
    for result in [&grouped, &indexed] {
        assert_eq!(
            result
                .audit(&a, &original, &limits)
                .unwrap_err()
                .to_string(),
            "products differ from complete diagonals"
        );
    }
    let PositionSums::Tile { cells, .. } = &indexed.products else {
        panic!("one row chunk must retain the backend allocation");
    };
    let views = indexed.products.slices();
    assert_eq!(views, all);
    let mut rest = cells.as_slice();
    for row in views {
        assert_eq!(row.as_ptr(), rest.as_ptr());
        rest = &rest[row.len()..];
    }
    assert!(rest.is_empty());
    inputs[1].expected = &ys[..2];
    for format in [Format::Grouped, Format::Indexed] {
        assert!(issue(&inputs, format).is_err());
        assert!(issue(&[], format).is_err());
    }
    assert!(run(&inputs).is_err());
    assert!(run(&[]).is_err());
}

#[cfg(test)]
#[test]
fn reversing_calls_preserves_result_order() {
    for order in [
        Order::DiagonalsFirst,
        Order::AlternativeFirst,
        Order::ReplayDiagonals,
    ] {
        let n = std::cell::Cell::new(0);
        let next = || Ok(n.replace(n.get() + 1));
        let pair = order.run(next, next).unwrap();
        assert_eq!(
            pair,
            if order == Order::AlternativeFirst {
                (1, 0)
            } else {
                (0, 1)
            }
        );
    }
}
