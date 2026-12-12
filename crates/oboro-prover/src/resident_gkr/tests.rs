use super::*;
use oboro_core::{ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags};
use oboro_cuda::{CpuCarryCollapseGkrSession, CpuReferenceGpuBackend};
use oboro_ir::native_fp::carry_collapse::eval_mle_m31_lsb;
use std::cell::Cell;

const LABEL: &[u8] = b"rfc0015-range16-root";

fn transcript() -> Transcript512 {
    let mut tr = Transcript512::new(b"OBORO-resident-gkr-parity-v1");
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header).unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", &[0x42; 64])
        .unwrap();
    tr
}

fn alpha() -> F {
    F::from_m31_limbs(core::array::from_fn(|i| M31::new(87 + i as u32)))
}

fn queries(len: usize, live: usize) -> Vec<M31> {
    let mut q = vec![M31::ZERO; len];
    for (i, v) in q[..live].iter_mut().enumerate() {
        *v = M31::new(((i * 197 + 31) & 0xffff) as u32);
    }
    q
}

fn check_parity(
    q: &[M31],
    live: usize,
    actual: (RangeLookupGkrProof, Vec<F>),
    tr: &mut Transcript512,
) {
    let mut oracle = transcript();
    let expected = HostRoundingProver
        .prove_range(&mut oracle, LABEL, q, live, alpha())
        .unwrap();
    assert_eq!(actual, expected);
    let after = |t: &mut Transcript512| {
        t.squeeze_ext::<F>(ChallengePhase::Sumcheck, b"after")
            .unwrap()
    };
    assert_eq!(after(tr), after(&mut oracle));
    let (proof, point) = actual;
    if let Some(last) = proof.layers.last() {
        let leaf = last.children[0].mix(last.children[1], point[0]);
        assert_eq!(leaf.num, F::ONE);
        assert_eq!(leaf.den, alpha() - eval_mle_m31_lsb(q, &point));
    }
}

#[test]
fn each_resident_round_and_next_challenge_match_host() {
    for (len, live) in [(2, 2), (4, 3), (8, 8), (16, 1), (64, 40), (128, 99)] {
        let q = queries(len, live);
        let mut session = CpuCarryCollapseGkrSession::new(&q, alpha()).unwrap();
        let mut tr = transcript();
        let proof = prove_resident(&mut tr, LABEL, len.ilog2() as usize, &mut session).unwrap();
        check_parity(&q, live, proof, &mut tr);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    Startup,
    Root,
    Cubic,
    Fold,
    Leaf,
}

struct TestBackend<'a> {
    device: Option<&'a dyn GpuKernelBackend>,
    fault: Fault,
    calls: Cell<usize>,
}

impl GpuKernelBackend for TestBackend<'_> {
    fn evaluate_m31_columns(
        &self,
        columns: &[&[M31]],
        points: &[&[F]],
    ) -> Result<Option<Vec<Vec<F>>>, CudaError> {
        self.calls.set(self.calls.get() + 1);
        if let Some(device) = self.device {
            return Ok(Some(
                device
                    .evaluate_m31_columns(columns, points)?
                    .expect("CUDA evaluations"),
            ));
        }
        Ok(Some(
            points
                .iter()
                .map(|point| {
                    columns
                        .iter()
                        .map(|col| eval_mle_m31_lsb(col, point))
                        .collect()
                })
                .collect(),
        ))
    }

    fn product_session(
        &self,
        q: &[M31],
        padded_len: usize,
        alpha: F,
    ) -> Result<Option<Box<dyn ProductSession + '_>>, CudaError> {
        self.calls.set(self.calls.get() + 1);
        if let Some(device) = self.device {
            return Ok(Some(
                device
                    .product_session(q, padded_len, alpha)?
                    .expect("CUDA product session"),
            ));
        }
        Ok(Some(Box::new(oboro_cuda::CpuProductSession::new(
            q, padded_len, alpha,
        )?)))
    }

    fn quad_session(
        &self,
        windows: &[QuadWindow<'_>],
        col_powers: &[F],
        eta16: F,
        eta14: F,
    ) -> Result<Option<Box<dyn QuadSession + '_>>, CudaError> {
        self.calls.set(self.calls.get() + 1);
        if let Some(device) = self.device {
            return Ok(Some(
                device
                    .quad_session(windows, col_powers, eta16, eta14)?
                    .expect("CUDA quadratic session"),
            ));
        }
        Ok(Some(Box::new(oboro_cuda::CpuQuadSession::new(
            windows, col_powers, eta16, eta14,
        )?)))
    }

    fn unified_session(
        &self,
        input: UnifiedInput<'_>,
    ) -> Result<Option<Box<dyn UnifiedSession + '_>>, CudaError> {
        self.calls.set(self.calls.get() + 1);
        if self.fault == Fault::Startup {
            return Err(CudaError::DeviceNotAvailable);
        }
        if let Some(device) = self.device {
            return Ok(Some(
                device
                    .unified_session(input)?
                    .expect("CUDA unified session"),
            ));
        }
        Ok(Some(Box::new(oboro_cuda::CpuUnifiedSession::new(input)?)))
    }

    fn carry_collapse_gkr_session(
        &self,
        q: &[M31],
        alpha: F,
    ) -> Result<Option<Box<dyn CarryCollapseGkrSession + '_>>, CudaError> {
        self.calls.set(self.calls.get() + 1);
        if self.fault == Fault::Startup {
            return Err(CudaError::DeviceNotAvailable);
        }
        if let Some(device) = self.device {
            return Ok(Some(
                device
                    .carry_collapse_gkr_session(q, alpha)?
                    .expect("CUDA GKR session"),
            ));
        }
        Ok(Some(Box::new(TestSession(
            CpuCarryCollapseGkrSession::new(q, alpha)?,
            self.fault,
        ))))
    }

    fn tensor_core_split_gemv_ext12(
        &self,
        v: &[Ext12M31],
        w: &[i8],
        cols: usize,
    ) -> Result<Vec<Ext12M31>, CudaError> {
        CpuReferenceGpuBackend.tensor_core_split_gemv_ext12(v, w, cols)
    }

    fn lazy_dot_m31(&self, a: &[M31], b: &[M31]) -> M31 {
        CpuReferenceGpuBackend.lazy_dot_m31(a, b)
    }
}

struct TestSession(CpuCarryCollapseGkrSession, Fault);

impl CarryCollapseGkrSession for TestSession {
    fn root(&self) -> (F, F) {
        let (num, den) = self.0.root();
        if self.1 == Fault::Root {
            (num + F::ONE, den)
        } else {
            (num, den)
        }
    }

    fn begin_layer(&mut self, point_lsb: &[F], eta: F) -> Result<(), CudaError> {
        self.0.begin_layer(point_lsb, eta)
    }

    fn round(&mut self) -> Result<[F; 3], CudaError> {
        let mut msg = self.0.round()?;
        if self.1 == Fault::Cubic {
            msg[1] += F::ONE;
        }
        Ok(msg)
    }

    fn fold(&mut self, r: F) -> Result<(), CudaError> {
        if self.1 == Fault::Fold {
            return Err(CudaError::HostDmaTransferFailed);
        }
        self.0.fold(r)
    }

    fn children(&mut self) -> Result<[(F, F); 2], CudaError> {
        let [(a, b), (c, d)] = self.0.children()?;
        // Preserve the root join exactly while forging both unit numerators.
        if self.1 == Fault::Leaf {
            return Ok([(a + a, b + b), (c.halve(), d.halve())]);
        }
        Ok([(a, b), (c, d)])
    }
}

#[test]
fn resident_dispatch_respects_domain_and_padding() {
    let backend = TestBackend {
        device: None,
        fault: Fault::None,
        calls: Cell::new(0),
    };
    let prover = BackendRoundingProver(&backend);
    let n = MIN_RESIDENT_QUERIES;
    let q = queries(n, n - 8);
    let mut tr = transcript();
    let proof = prover
        .prove_range(&mut tr, LABEL, &q, n - 8, alpha())
        .unwrap();
    assert_eq!(backend.calls.get(), 1);
    check_parity(&q, n - 8, proof, &mut tr);
    for (len, live) in [(n, 0), (n, n + 1), (n, n - 9), (3, 3)] {
        assert!(prover
            .prove_range(&mut transcript(), LABEL, &q[..len], live, alpha())
            .is_err());
    }
    let mut tr = transcript();
    let proof = prover
        .prove_range(&mut tr, LABEL, &q[..1], 1, alpha())
        .unwrap();
    check_parity(&q[..1], 1, proof, &mut tr);
    assert_eq!(backend.calls.get(), 1);
}

#[test]
fn fallback_requires_an_explicitly_unsupported_session() {
    let q = queries(MIN_RESIDENT_QUERIES, MIN_RESIDENT_QUERIES);
    let mut tr = transcript();
    let proof = BackendRoundingProver(&CpuReferenceGpuBackend)
        .prove_range(&mut tr, LABEL, &q, q.len(), alpha())
        .unwrap();
    check_parity(&q, q.len(), proof, &mut tr);
    for fault in [Fault::Startup, Fault::Fold] {
        let backend = TestBackend {
            device: None,
            fault,
            calls: Cell::new(0),
        };
        assert!(BackendRoundingProver(&backend)
            .prove_range(&mut transcript(), LABEL, &q, q.len(), alpha())
            .is_err());
        assert_eq!(backend.calls.get(), 1);
    }
}

#[test]
fn forged_endpoints_and_rounds_fail_closed() {
    for (fault, len) in [(Fault::Root, 4), (Fault::Cubic, 8), (Fault::Leaf, 2)] {
        let q = queries(len, len);
        let mut session = TestSession(CpuCarryCollapseGkrSession::new(&q, alpha()).unwrap(), fault);
        assert!(
            prove_resident(&mut transcript(), LABEL, len.ilog2() as usize, &mut session).is_err()
        );
    }
    let mut singular = CpuCarryCollapseGkrSession::new(&[M31::ZERO; 2], F::ZERO).unwrap();
    assert!(prove_resident(&mut transcript(), LABEL, 1, &mut singular).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a matching CUDA image and device"]
fn device_resident_gkr_matches_host_transcript() {
    let gpu = oboro_cuda::CudaKernelBackend::open(0).unwrap();
    let live = 3 << 14;
    let q = queries(1 << 16, live);
    let mut session = gpu
        .carry_collapse_gkr_session(&q, alpha())
        .unwrap()
        .expect("resident CUDA session");
    let mut tr = transcript();
    let proof = prove_resident(&mut tr, LABEL, 16, session.as_mut()).unwrap();
    check_parity(&q, live, proof, &mut tr);
}

fn check_unified_session(backend: &dyn GpuKernelBackend) {
    use oboro_ir::native_fp::carry_collapse::{
        build_carry_collapse_witness, build_eq_table_lsb, prove_windowed_bf16_rounding,
    };
    // Two windows with distinct padding, digit depths and carry regimes.
    let live = MIN_RESIDENT_QUERIES - 3;
    // Upper even tie, interior, negative and odd (open-open) cells.
    let samples = [
        (2, 4, 0x3f80),
        (0, 4, 0x3f80),
        (0, -4, 0xbf80),
        (4, 4, 0x3f81),
    ];
    let rows = samples.into_iter().cycle().take(live);
    let words: Vec<_> = rows.clone().map(|(_, _, y)| y).collect();
    let narrow: Vec<_> = rows.clone().map(|(lo, hi, _)| vec![lo, hi]).collect();
    let wide: Vec<_> = rows.map(|(lo, hi, _)| vec![0, 0, lo + 128 * hi]).collect();
    let a = build_carry_collapse_witness(&narrow, &vec![-9; live], 4, &words, false).unwrap();
    let b = build_carry_collapse_witness(&wide, &vec![-23; live], 4, &words, true).unwrap();
    let witnesses = [a, b];
    let values = |r: &[F], z: F| {
        let eq = build_eq_table_lsb(r);
        let eval = |diags: &[Vec<i32>]| {
            diags.iter().zip(&eq).fold(F::ZERO, |acc, (row, &w)| {
                acc + w * row
                    .iter()
                    .rev()
                    .fold(F::ZERO, |p, &d| p * z + F::from_i64(d.into()))
            })
        };
        Ok(vec![eval(&narrow), eval(&wide)])
    };
    let check_fold = |opening: oboro_ir::native_fp::carry_collapse::WindowedRoundingOpening,
                      folded: Option<Vec<F>>| {
        let high = build_eq_table_lsb(&opening.claim.r_pcs[9..]);
        let mut reference = vec![F::ZERO; 512];
        for (w, mut weight) in witnesses.iter().zip([F::ONE, opening.gamma]) {
            for col in w.committed_columns() {
                for (strip, &factor) in col.chunks_exact(512).zip(&high) {
                    for (sum, &x) in reference.iter_mut().zip(strip) {
                        *sum += (weight * factor).scale_m31(x);
                    }
                }
                weight *= opening.claim.eta_col;
            }
        }
        assert_eq!(folded.unwrap(), reference);
    };
    macro_rules! compare {
        ($tree:ty) => {{
            let prove = |engine: &dyn RoundingProver| {
                let mut tr = transcript();
                let (proof, opening, folded) = prove_windowed_bf16_rounding::<$tree>(
                    &mut tr, &witnesses, [0x73; 64], 9, engine, values,
                )?;

                let after = tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, b"after")?;
                Ok::<_, IrError>(((proof.windows, proof.weight_values, opening, after), folded))
            };
            let (expected, none) = prove(&HostRoundingProver).unwrap();
            assert!(none.is_none());
            let (actual, folded) = prove(&BackendRoundingProver(backend)).unwrap();
            assert_eq!(actual, expected);
            check_fold(actual.2, folded);
            let fail = TestBackend {
                device: None,
                fault: Fault::Startup,
                calls: Cell::new(0),
            };
            assert!(prove(&BackendRoundingProver(&fail)).is_err());
            assert_eq!(fail.calls.get(), 1);
        }};
    }
    compare!(RangeLookupGkrProof);
    compare!(oboro_ir::native_fp::carry_collapse::ProductProof);
}

#[test]
fn unified_and_gkr_match_every_message_and_next_challenge() {
    let backend = TestBackend {
        device: None,
        fault: Fault::None,
        calls: Cell::new(0),
    };
    check_unified_session(&backend);
    // Per protocol: two unified descents, three trees, two column batches and a joint fold.
    assert_eq!(backend.calls.get(), 16);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a matching CUDA image and device"]
fn device_unified_and_gkr_match_host_transcript() {
    let device = oboro_cuda::CudaKernelBackend::open(0).unwrap();
    let backend = TestBackend {
        device: Some(&device),
        calls: Cell::new(0),
        fault: Fault::None,
    };
    check_unified_session(&backend);
    assert_eq!(backend.calls.get(), 16);
}
