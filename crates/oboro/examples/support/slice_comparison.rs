//! Paired issuance for the public input-slice diagnostic.
use oboro::core::WireLimits;
use oboro::public_bf16_projection::{slices::CohortInputs, Bf16ProjectionAnchor};

// The session's single-cohort helpers are useful here only in tests.
#[cfg_attr(not(test), allow(dead_code))]
#[path = "joint_contractions.rs"]
mod joint_contractions;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    ReplayDiagonals,
    DiagonalsFirst,
    SlicesFirst,
}

impl Order {
    pub(super) fn run<A, B>(
        self,
        diagonal: impl FnOnce() -> Result<A, Box<dyn std::error::Error>>,
        sliced: impl FnOnce() -> Result<B, Box<dyn std::error::Error>>,
    ) -> Result<(A, B), Box<dyn std::error::Error>> {
        if self == Self::SlicesFirst {
            let b = sliced()?;
            Ok((diagonal()?, b))
        } else {
            Ok((diagonal()?, sliced()?))
        }
    }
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
    if !(1..=8).contains(&inputs.len()) {
        return Err("expected one to eight cohorts".into());
    }
    let pairs: Vec<_> = inputs.iter().map(|g| (g.activations, g.expected)).collect();
    let plan = joint_contractions::prepare(backend, anchor, weights, &pairs)?;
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
    let xs = [vec![0x4000; 5], vec![0xbf80; 5], vec![0x3f80; 5]];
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
    let panel = run(&inputs).unwrap();
    assert!(!panel.device_packed);
    assert_eq!(panel.frames.len(), 2);
    for (input, frame) in inputs.iter().zip(panel.frames) {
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
    }
    inputs[1].expected = &ys[..2];
    assert!(run(&inputs).is_err());
    assert!(run(&[]).is_err());
}

#[cfg(test)]
#[test]
fn reversing_calls_preserves_result_order() {
    for order in [
        Order::DiagonalsFirst,
        Order::SlicesFirst,
        Order::ReplayDiagonals,
    ] {
        let n = std::cell::Cell::new(0);
        let next = || Ok(n.replace(n.get() + 1));
        let pair = order.run(next, next).unwrap();
        assert_eq!(
            pair,
            if order == Order::SlicesFirst {
                (1, 0)
            } else {
                (0, 1)
            }
        );
    }
}
