//! Small public RFC 0023 examples with real recursive openings.
use super::*;
use oboro::ir::native_fp::Bf16ProjectionContractions;
use oboro::public_bf16_projection::slices::TileSource;

pub(crate) fn batch_and_padding() {
    let limits = WireLimits::default();
    for d in [1, 3, 8] {
        let f = fixture(d);
        let tile = tile(&f);
        let x = inputs(&f);
        let weights = fixture_weights(d, 1);
        let mut products = Vec::new();
        let frames: Vec<_> = x
            .iter()
            .map(|pos| {
                let full = Bf16ProjectionContractions::from_operands(&weights, &pos[0])
                    .unwrap()
                    .diagonals()
                    .unwrap();
                let frame = tile
                    .indexed_claims(pos, std::slice::from_ref(&full), &limits)
                    .unwrap();
                assert_eq!(&frame[..8], b"OBIC\x01\0\0\0");
                products.push(full);
                frame
            })
            .collect();
        let c = cohorts(&f, &tile, &x, &frames);
        // Both axes have padding, with five live rows and three live positions.
        let batch = [&c[..2], &c[2..3]];
        let prove = |p: &[Vec<i32>]| {
            tile.prove_indexed_opening(
                &batch,
                p,
                &CpuReferenceGpuBackend,
                TileSource::Materialized(&f.source),
                salts(),
                &limits,
            )
            .map_err(Box::new)
        };
        let proof = prove(&products[..3]).unwrap();
        assert_eq!(&proof[..8], b"OBIO\x01\0\0\0");
        let verified = tile
            .verify_indexed_opening(&batch, &proof, &limits)
            .unwrap();
        assert_eq!(
            verified.into_iter().flatten().flatten().collect::<Vec<_>>(),
            f.expected[..3]
        );
        assert!(tile
            .verify_indexed_opening(&[&c[..1], &c[1..3]], &proof, &limits)
            .is_err());
        assert!(tile
            .verify_indexed_opening(&[&c[2..3], &c[..2]], &proof, &limits)
            .is_err());
        assert!(tile
            .verify_grouped_opening(&batch, &proof, &limits)
            .is_err());
        assert!(prove(&products).is_err());
        assert!(prove(&products[..2]).is_err());
        products[1].pop();
        assert!(prove(&products[..3]).is_err());
        for byte in [
            4,
            6,
            8,
            16,
            16 + 14 * 64,
            16 + 29 * 64,
            16 + 39 * 64,
            proof.len() - 1,
        ] {
            let mut bad = proof.clone();
            bad[byte] ^= 1;
            assert!(tile.verify_indexed_opening(&batch, &bad, &limits).is_err());
        }
    }
}

// The five dots are 1024, 1026, 1024, 1024, 1024. Rank 0 reports
// the high diagonal 8. Rank 1 reports the exact merged sum 1026.
fn mixed(selected: u8) -> Vec<u8> {
    let mut frame = vec![1, 1 << selected, 2, 0, 5];
    let packed = (0..4).fold(0u32, |v, _| (v << 5) | 16);
    frame.extend(&packed.to_le_bytes()[..3]);
    frame.extend([1, 0, 12, 4, 8]);
    envelope(b"OBIC", &frame)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Honest,
    EarlyPoint,
    EarlyRound,
    WrongSum,
    WrongTerminal,
    HiddenProduct,
    NonzeroPadding,
    FirstFoldAlias,
    CrossRank,
    PaddedFirstRank,
    BiasedInput,
    BiasedPadding,
}

struct Query {
    tr: Transcript512,
    point: Vec<F>,
    rows: Vec<F>,
    columns: Vec<F>,
    value: F,
    message: Vec<F>,
}

// Independent scalar arithmetic on one real five-row tile. Changing
// the selected row to zero preserves every rank count and rounded bit.
fn query(f: &Fixture, c: &Cohort<'_>, order: Order) -> Query {
    use oboro::pcs::{interlevel::row_equality, wire::eval_deg2_from_012};
    let mut tr = two_plane_transcript(b"OBORO-public-bf16-indexed-diagonals-v1", f, c);
    let lo = equality(&mut tr, 1, b"low-output-coordinate");
    let hi = equality(&mut tr, 2, b"high-output-coordinate");
    let alpha = F::outer_product(&hi, &lo);
    let draw = |t: &mut Transcript512, label: &[u8]| {
        t.squeeze_ext::<F>(ChallengePhase::Sumcheck, label).unwrap()
    };
    let gamma = draw(&mut tr, b"group-start");
    for _ in 2..15 {
        draw(&mut tr, b"group-start");
    }
    let selected = usize::from(matches!(
        order,
        Order::Honest
            | Order::HiddenProduct
            | Order::NonzeroPadding
            | Order::FirstFoldAlias
            | Order::CrossRank
            | Order::PaddedFirstRank
            | Order::BiasedInput
            | Order::BiasedPadding
    ));
    let mut q = [F::ZERO; 29];
    let mut low = [F::ZERO; 8];
    let mut high = [F::ZERO; 8];
    let mut constant = [F::ZERO; 8];
    let eight = F::from_i64(8);
    for o in 0..ROWS {
        // M(T) = low T^13 + high T^14; C(T) = constant + 8T.
        if o == selected {
            low[o] = alpha[o] * F::from_i64(128);
            high[o] = alpha[o];
        } else {
            low[o] = alpha[o] * gamma;
        }
        if o == 0 && order == Order::HiddenProduct {
            constant[o] = F::ONE;
        }
        if o == 1 {
            constant[o] = F::from_i64(2);
        }
        q[13] += low[o] * constant[o];
        q[14] += low[o] * eight + high[o] * constant[o];
        q[15] += high[o] * eight;
    }
    let mut z = (order == Order::EarlyPoint).then(|| draw(&mut tr, b"indexed-point"));
    if selected == 0 {
        let delta = alpha[0] * F::from_i64(2);
        assert_ne!(delta, F::ZERO);
        q[14] += delta;
        if let Some(known) = z {
            q[13] -= delta * known;
        }
    }
    let mut message = q.to_vec();
    let bytes: Vec<_> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
    tr.absorb_bytes(b"indexed-polynomial", &bytes).unwrap();
    let z = *z.get_or_insert_with(|| draw(&mut tr, b"indexed-point"));
    let p13 = (0..13).fold(F::ONE, |v, _| v * z);
    let mut sum = p13 * (q[13] + z * (q[14] + z * q[15]));
    let mut a = [F::ZERO; 8];
    let mut b = [F::ZERO; 8];
    for i in 0..ROWS {
        a[i] = p13 * (low[i] + z * high[i]);
        b[i] = constant[i] + z * eight;
    }
    if order == Order::CrossRank {
        // Offset the two ranks by opposite cross products. The sum and B stay honest.
        assert_ne!(b[0], b[1]);
        a[0] += b[1];
        a[1] -= b[0];
        assert_eq!(F::dot(&a, &b), sum);
    }
    if order == Order::PaddedFirstRank {
        // Treat every padded row as a live rank-zero row. B stays zero there.
        for i in ROWS..a.len() {
            assert_eq!(b[i], F::ZERO);
            a[i] = p13 * gamma * alpha[i];
            assert_ne!(a[i], F::ZERO);
        }
        assert_eq!(F::dot(&a, &b), sum);
    }
    if order == Order::NonzeroPadding {
        // The extra selector contributes zero to Q but changes the first
        // cross term. B still opens honestly at the resulting point.
        assert_eq!(b[ROWS], F::ZERO);
        a[ROWS] = F::ONE;
        assert_eq!(F::dot(&a, &b), sum);
    }
    let mut point = Vec::new();
    for n in [8, 4, 2] {
        let mut g = [F::ZERO; 3];
        for i in (0..n).step_by(2) {
            g[0] += a[i] * b[i];
            g[1] += a[i + 1] * b[i + 1];
            g[2] += (a[i + 1] + a[i + 1] - a[i]) * (b[i + 1] + b[i + 1] - b[i]);
        }
        let mut r = None;
        if n == 8 && order == Order::EarlyRound {
            // Adding delta (t-r)(2t-1) changes g(0)+g(1) by delta but fixes g(r).
            let known = draw(&mut tr, b"indexed-coordinate");
            let delta = sum - (g[0] + g[1]);
            assert_ne!(delta, F::ZERO);
            g[0] += delta * known;
            g[2] += delta * (F::from_i64(2) - known) * F::from_i64(3);
            r = Some(known);
        }
        g[1] = sum - g[0];
        for value in [g[0], g[2]] {
            message.push(value);
            tr.absorb_bytes(b"indexed-round", &value.to_le_bytes())
                .unwrap();
        }
        let r = r.unwrap_or_else(|| draw(&mut tr, b"indexed-coordinate"));
        sum = eval_deg2_from_012(&g, r);
        point.push(r);
        for table in [&mut a, &mut b] {
            for i in 0..n / 2 {
                table[i] = table[2 * i] + r * (table[2 * i + 1] - table[2 * i]);
            }
        }
        if n == 8 && order == Order::FirstFoldAlias {
            // A premature dense store of the second group's folded pair
            // overwrites selector inputs 2 and 3 before the first group reads.
            assert_eq!(a[3], F::ZERO);
            assert_eq!(F::dot(&a[..4], &b[..4]), sum);
            a[1] = (F::ONE - r) * a[2] + r * a[3];
            assert_ne!(F::dot(&a[..4], &b[..4]), sum);
        }
    }
    let value = if order == Order::WrongTerminal {
        let forged = sum * a[0].inv().unwrap();
        assert_ne!(forged, b[0]);
        forged
    } else {
        b[0]
    };
    assert_eq!(
        a[0] * value == sum,
        !matches!(order, Order::WrongSum | Order::FirstFoldAlias)
    );
    tr.absorb_bytes(b"indexed-terminal", &value.to_le_bytes())
        .unwrap();
    message.push(value);
    let mut input = [F::ZERO; 8];
    input[..3].copy_from_slice(&[eight * z, F::ONE, -F::ONE]);
    if order == Order::BiasedInput {
        // Treat digit+128 as i8 without undoing the bias. Keep the
        // padded column at zero. The low digit at index 2 is -1.
        for value in &mut input[..K] {
            *value -= F::from_i64(128) * (F::ONE + z);
        }
        input[2] += F::from_i64(256);
    }
    if order == Order::BiasedPadding {
        // A zero pad byte decodes to -128. Its registered weight is zero,
        // so the dot alone cannot distinguish this forged input.
        input[K] = F::from_i64(-128) * (F::ONE + z);
    }
    Query {
        tr,
        rows: row_equality(&point[1..]),
        columns: F::outer_product(&row_equality(&point[..1]), &input),
        point,
        value,
        message,
    }
}

fn reissue(f: &Fixture, c: &Cohort<'_>, order: Order) -> Vec<u8> {
    let mut q = query(f, c, order);
    let mut folded = vec![F::ZERO; q.columns.len()];
    for (row, &w) in f.source.packed.chunks_exact(q.columns.len()).zip(&q.rows) {
        for (v, &x) in folded.iter_mut().zip(row) {
            *v += w * F::from_i64(i64::from(x));
        }
    }
    let truth = F::dot(&folded, &q.columns);
    assert_eq!(
        q.value == truth,
        !matches!(
            order,
            Order::WrongTerminal | Order::BiasedInput | Order::HiddenProduct
        )
    );
    let statement = claim(&f.registry, &q.rows, &q.columns, truth);
    let proof = statement
        .open(
            &mut q.tr,
            &folded,
            &f.source.tree,
            &f.source.columns,
            salts(),
        )
        .unwrap();
    let mut check = query(f, c, order);
    statement.verify(&mut check.tr, &proof).unwrap();
    let a = &f.registry.anchor;
    let mut body: Vec<_> = q.message.iter().flat_map(|u| u.to_le_bytes()).collect();
    body.extend(
        proof
            .encode_compact(
                &a.levels,
                &a.source_ids,
                SourceKind::M31,
                Some(a.compact_l0_layout().unwrap()),
                &WireLimits::default(),
            )
            .unwrap(),
    );
    envelope(b"OBIO", &body)
}

pub(crate) fn challenge_order() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1), mixed(0)];
    let good = cohorts(&f, &tile, &inputs, &frames[..1]);
    let bad = cohorts(&f, &tile, &inputs, &frames[1..]);
    let full = vec![vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]];
    let honest = reissue(&f, &good[0], Order::Honest);
    assert_eq!(
        tile.verify_indexed_opening(&[&good], &honest, &limits)
            .unwrap()[0][0][0],
        vec![0x4480; ROWS]
    );
    assert_eq!(
        tile.prove_indexed_opening(
            &[&good],
            &full,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits
        )
        .unwrap(),
        honest
    );
    for mode in [
        Order::EarlyPoint,
        Order::EarlyRound,
        Order::WrongSum,
        Order::WrongTerminal,
    ] {
        let forged = reissue(&f, &bad[0], mode);
        assert!(tile
            .verify_indexed_opening(&[&bad], &forged, &limits)
            .is_err());
    }
}

pub(crate) fn checked_digit_suffix() {
    use oboro::ir::native_fp::NativeFpError;
    use oboro::prover::{native_projection::Bf16ResidentSource, ProverError};
    use oboro::OboroError;

    let limits = WireLimits::default();
    let backend = CpuReferenceGpuBackend;
    for d in [3, 5, 6, 7] {
        let f = fixture(d);
        let a = &f.registry.anchor;
        let tile = tile(&f);
        let x = inputs(&f);
        let products =
            [
                Bf16ProjectionContractions::from_operands(&fixture_weights(d, 1), &x[0][0])
                    .unwrap()
                    .diagonals()
                    .unwrap(),
            ];
        let frames = [tile.indexed_claims(&x[0], &products, &limits).unwrap()];
        let c = cohorts(&f, &tile, &x[..1], &frames);
        let full = tile
            .prove_indexed_opening(
                &[&c],
                &products,
                &backend,
                TileSource::Materialized(&f.source),
                salts(),
                &limits,
            )
            .unwrap();
        let mut resident = Bf16ResidentSource::from_planes(
            &backend,
            f.source.packed.clone(),
            &a.levels[0],
            a.source_ids[0],
            (0..32u8).map(|i| sha512(&[16, i])).collect(),
        )
        .unwrap();
        let check = |s: &Bf16ResidentSource| {
            tile.prove_indexed_opening(
                &[&c],
                &products,
                &backend,
                TileSource::Streamed(s),
                salts(),
                &limits,
            )
            .map_err(Box::new)
        };
        let streamed = check(&resident).unwrap();
        assert_eq!(streamed, full);
        tile.verify_indexed_opening(&[&c], &streamed, &limits)
            .unwrap();
        // Five outputs leave interior holes. Only the final digit planes may disappear.
        let first = d * 8 * 8;
        let last = resident.packed.len() - 1;
        for i in [first, (first + last) / 2, last] {
            resident.packed[i] = -1;
            assert!(matches!(
                *check(&resident).unwrap_err(),
                OboroError::Prover(ProverError::NativeFp(NativeFpError::Shape))
            ));
            resident.packed[i] = 0;
        }
        let mut changed = streamed;
        *changed.last_mut().unwrap() ^= 1;
        assert!(tile
            .verify_indexed_opening(&[&c], &changed, &limits)
            .is_err());
    }
}

pub(crate) fn hidden_product() {
    use oboro::prover::native_projection::Bf16ResidentSource;
    use oboro::{OboroError, VerifyError};

    let f = fixture(1);
    let tile = tile(&f);
    let a = &f.registry.anchor;
    let backend = CpuReferenceGpuBackend;
    let streamed = Bf16ResidentSource::from_planes(
        &backend,
        f.source.packed.clone(),
        &a.levels[0],
        a.source_ids[0],
        (0..32u8).map(|i| sha512(&[16, i])).collect(),
    )
    .unwrap();
    let limits = WireLimits::default();
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1)];
    let c = cohorts(&f, &tile, &inputs, &frames);
    let honest = reissue(&f, &c[0], Order::Honest);
    tile.verify_indexed_opening(&[&c], &honest, &limits)
        .unwrap();
    // The omitted low digit changes the terminal but not the reported middle coefficient.
    let forged = reissue(&f, &c[0], Order::HiddenProduct);
    assert!(tile
        .verify_indexed_opening(&[&c], &forged, &limits)
        .is_err());
    for low in [0, 1] {
        for source in [
            TileSource::Materialized(&f.source),
            TileSource::Streamed(&streamed),
        ] {
            let result = tile.prove_indexed_opening(
                &[&c],
                &[vec![low, 8, 2, 8, 0, 8, 0, 8, 0, 8]],
                &backend,
                source,
                salts(),
                &limits,
            );
            if low == 0 {
                assert_eq!(result.unwrap(), honest);
            } else {
                assert!(matches!(
                    result,
                    Err(OboroError::Verify(
                        VerifyError::SumcheckRoundConsistencyFailed { round: 0 }
                    ))
                ));
            }
        }
    }
}

pub(crate) fn stale_registered_tree() {
    // All weights, activations and claims are identical. Only the L0 salts change.
    let old = fixture(1);
    let mut new = fixture(1);
    let a = &mut new.registry.anchor;
    new.source = Bf16DigitSource::build(
        &CpuReferenceGpuBackend,
        &fixture_weights(1, 1),
        K,
        a.weight_grid,
        &a.levels[0],
        a.source_ids[0],
        (0..32u8).map(|i| sha512(&[99, i])).collect(),
    )
    .unwrap();
    a.root = new.source.tree.root();
    new.registry.pin = pin(a, &new.registry.norms);
    assert_ne!(old.registry.anchor.root, a.root);
    assert_eq!(old.source.packed, new.source.packed);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1)];
    let limits = WireLimits::default();
    let earlier = tile(&old);
    let current = tile(&new);
    let first = cohorts(&old, &earlier, &inputs, &frames);
    let second = cohorts(&new, &current, &inputs, &frames);
    let past = reissue(&old, &first[0], Order::Honest);
    let fresh = reissue(&new, &second[0], Order::Honest);
    assert_eq!(
        earlier
            .verify_indexed_opening(&[&first], &past, &limits)
            .unwrap(),
        current
            .verify_indexed_opening(&[&second], &fresh, &limits)
            .unwrap()
    );
    // Retain every fresh product message. Swap only the recursive opening.
    let offset = 16 + 64 * query(&new, &second[0], Order::Honest).message.len();
    let forged = envelope(b"OBIO", &[&fresh[16..offset], &past[offset..]].concat());
    let error = current
        .verify_indexed_opening(&[&second], &forged, &limits)
        .unwrap_err();
    assert_eq!(error.to_string(), "OBR-PCS-005");
}

/// Move one whole position between two cohorts. The concatenated
/// activation words and claims payload are unchanged.
pub(crate) fn panel_boundary(split: bool) {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0];
    let groups = [vec![x.clone()], vec![x.clone(); 32], vec![x.clone()]];
    let shifted = [vec![x.clone()], vec![x.clone(); 31], vec![x; 2]];
    let frame = |n| envelope(b"OBIC", &mixed(1)[16..].repeat(n));
    let frames = [frame(1), frame(32), frame(1)];
    let bad = [frame(1), frame(31), frame(2)];
    let good = cohorts(&f, &tile, &groups, &frames);
    let other = cohorts(&f, &tile, &shifted, &bad);
    use oboro::cuda::{CudaError, IndexedProducts, QuadSession};
    use oboro::ir::native_fp::input_slices::IndexedInputs;

    use std::cell::Cell;

    enum Fault<'a> {
        Clean,
        Corrupt,
        Retry(&'a Cell<bool>),
    }
    struct Pack<'a> {
        split: bool,
        call: usize,
        fault: Fault<'a>,
        data: Vec<u8>,
    }
    impl<'a> IndexedProducts<'a> for Pack<'_> {
        fn pack_limit(&self) -> usize {
            if self.split {
                32
            } else {
                256
            }
        }
        fn pack(
            &mut self,
            rows: usize,
            positions: &[(&[i32], i32)],
            layout: &mut [[u32; 10]],
        ) -> Result<Option<&[u8]>, CudaError> {
            let n = if self.split {
                [1, 32, 1][self.call]
            } else {
                34
            };
            assert_eq!((rows, positions.len(), layout.len()), (ROWS, n, n));
            self.call += 1;
            layout.fill([13, 2, 8, 0, 0, 0, 0, 0, 0, 0]);
            match self.fault {
                Fault::Corrupt if !self.split => {
                    layout[32][0] += 1;
                    layout[33][0] -= 1;
                }
                Fault::Corrupt if self.call == 3 => layout[0][2] = 9,
                Fault::Retry(_) if self.call == 3 => return Ok(None),
                _ => {}
            }
            Ok(Some(&self.data[..13 * n]))
        }
        fn fold(&mut self, _: &[F], _: usize) -> Result<Vec<F>, CudaError> {
            unreachable!()
        }
        fn expand(
            self: Box<Self>,
            _: &[F],
            _: &[[F; 9]],
        ) -> Result<Box<dyn QuadSession + 'a>, CudaError> {
            unreachable!()
        }
        fn close(self: Box<Self>) -> Result<(), CudaError> {
            if let Fault::Retry(closed) = self.fault {
                assert_eq!(self.call, 3);
                closed.set(true);
            }
            Ok(())
        }
    }

    let inputs: Vec<_> = good.iter().map(|c| (c.context, c.activations)).collect();
    let rows: Vec<_> = groups.iter().flatten().map(Vec::as_slice).collect();
    let prepared = IndexedInputs::pack(&rows).unwrap();
    let closed = Cell::new(false);
    let packed = |fault| {
        Box::new(Pack {
            split,
            call: 0,
            fault,
            data: mixed(1)[16..].repeat(34),
        })
    };
    let issued = tile
        .try_resident_indexed_claims(packed(Fault::Clean), &inputs, &prepared, &limits)
        .unwrap()
        .unwrap();
    assert_eq!(&issued.frames()[..], &frames);
    assert!(tile
        .try_resident_indexed_claims(packed(Fault::Corrupt), &inputs, &prepared, &limits)
        .is_err());
    if split {
        assert!(tile
            .try_resident_indexed_claims(packed(Fault::Retry(&closed)), &inputs, &prepared, &limits)
            .unwrap()
            .is_none());
        assert!(closed.get());
    }
    let products = vec![vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]; 34];
    let prove = |c: &[Cohort<'_>]| {
        tile.prove_indexed_opening(
            &[&c[..1], &c[1..]],
            &products,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap()
    };
    let verify = |c: &[Cohort<'_>], proof: &[u8]| {
        tile.verify_indexed_opening(&[&c[..1], &c[1..]], proof, &limits)
            .is_ok()
    };
    let proof = prove(&good);
    assert!(verify(&good, &proof));
    assert!(verify(&other, &prove(&other)));
    assert!(!verify(&other, &proof));
    assert!(!verify(&cohorts(&f, &tile, &groups, &bad), &proof));
}

pub(crate) fn terminal_bias() {
    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1)];
    let c = cohorts(&f, &tile, &inputs, &frames);
    let honest = reissue(&f, &c[0], Order::Honest);
    let offset = 16 + 64 * query(&f, &c[0], Order::Honest).message.len();
    let limits = WireLimits::default();
    tile.verify_indexed_opening(&[&c], &honest, &limits)
        .unwrap();
    for fault in [Order::BiasedInput, Order::BiasedPadding] {
        let forged = reissue(&f, &c[0], fault);
        assert_eq!(&forged[16..offset], &honest[16..offset]);
        assert_ne!(&forged[offset..], &honest[offset..]);
        let err = tile
            .verify_indexed_opening(&[&c], &forged, &limits)
            .unwrap_err();
        assert_eq!(err.to_string(), "OBR-VRFY-001");
    }
}

pub(crate) fn nonzero_padding() {
    reject_selector(Order::NonzeroPadding);
}

pub(crate) fn first_fold_alias() {
    reject_selector(Order::FirstFoldAlias);
}

pub(crate) fn cross_rank() {
    reject_selector(Order::CrossRank);
}

pub(crate) fn padded_first_rank() {
    reject_selector(Order::PaddedFirstRank);
}

fn reject_selector(fault: Order) {
    use oboro::{OboroError, VerifyError};
    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1)];
    let c = cohorts(&f, &tile, &inputs, &frames);
    let forged = reissue(&f, &c[0], fault);
    let error = tile
        .verify_indexed_opening(&[&c], &forged, &WireLimits::default())
        .unwrap_err();
    assert!(matches!(
        error,
        OboroError::Verify(VerifyError::MalformedPayload {
            reason: "indexed product sumcheck mismatch"
        })
    ));
}

pub(crate) fn framing() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let full = vec![vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]];
    // One dense rank column, one mask, one column of high sums.
    let exact = WireLimits {
        max_obp_bytes: 16 + 4 * ROWS + 2 + 4 * ROWS,
        ..limits
    };
    let frame = tile.indexed_claims(&x[0], &full, &exact).unwrap();
    let short = WireLimits {
        max_obp_bytes: exact.max_obp_bytes - 1,
        ..limits
    };
    assert!(frame.len() < short.max_obp_bytes);
    assert!(tile.indexed_claims(&x[0], &full, &short).is_err());
    let prove = |frame: &[u8], caps: &WireLimits| {
        let frames = [frame.to_vec()];
        let c = cohorts(&f, &tile, &x, &frames);
        tile.prove_indexed_opening(
            &[&c],
            &full,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            caps,
        )
        .map_err(Box::new)
    };
    let valid = mixed(1);
    let proof = prove(&valid, &limits).unwrap();
    let frames = [valid.clone()];
    let c = cohorts(&f, &tile, &x, &frames);
    let verify = |p: &[u8], caps: &WireLimits| tile.verify_indexed_opening(&[&c], p, caps).is_ok();
    assert!(verify(&proof, &limits));
    for caps in [
        WireLimits {
            max_sumcheck_rounds: 2,
            ..limits
        },
        WireLimits {
            max_sumcheck_blocks: 1,
            ..limits
        },
        WireLimits {
            max_obp_bytes: proof.len() - 1,
            ..limits
        },
    ] {
        assert!(prove(&valid, &caps).is_err());
        assert!(!verify(&proof, &caps));
    }
    for i in [0, 4, 5, 6, 7, 8, 15, 16, proof.len() - 1] {
        let mut bad = proof.clone();
        bad[i] ^= 1;
        assert!(!verify(&bad, &limits));
    }
    for i in [0, 14, 29, 35] {
        let mut bad = proof.clone();
        let start = 16 + 64 * i;
        bad[start..start + 4].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
        assert!(!verify(&bad, &limits));
    }
    for n in [16, 79, 16 + 36 * 64, proof.len() - 1, proof.len() + 1] {
        let mut bad = proof.clone();
        bad.resize(n, 0);
        bad[8..16].copy_from_slice(&((n - 16) as u64).to_le_bytes());
        assert!(!verify(&bad, &limits));
    }

    // Equivalent true sums can still have an invalid dictionary. Reissue
    // under each new digest so a mismatch with the old proof cannot mask it.
    let bytes = &valid[16..];
    let mut reversed = vec![1, 0b11101];
    reversed.extend(&bytes[8..]);
    reversed.extend(&bytes[2..8]);
    let mut duplicate = bytes[..8].to_vec();
    duplicate.extend([2, 0, 5, 16]);
    let mut gap = vec![2, 0xaa, 0x02];
    gap.extend(&bytes[2..]);
    let mut high = vec![32];
    high.extend([0xff; ROWS * 4]); // i32::MIN decodes to rank u32::MAX.
    high.extend(&bytes[2..]);
    for body in [
        reversed,
        duplicate,
        gap,
        high,
        [bytes, &[0]].concat(),
        bytes[..bytes.len() - 1].to_vec(),
    ] {
        let bad = envelope(b"OBIC", &body);
        assert!(prove(&bad, &limits).is_err());
    }
    for (i, v) in [
        (0, 0),
        (4, 2),
        (7, 1),
        (8, 0),
        (17, 0x82),
        (18, 0),
        (18, 4),
        (19, 0x80),
    ] {
        let mut bad = valid.clone();
        bad[i] = v;
        assert!(prove(&bad, &limits).is_err());
    }
}

pub(crate) fn local_mask_order() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let mut x = vec![vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]; 2];
    x.push(vec![vec![0x4480, 0, 0, 0, 0, 0, 0]]);
    let mut full = vec![vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]; 2];
    full.push(vec![1; ROWS]);
    // Here rank zero reports 1024, 1026, 1024, 1024. The last row
    // reports the high sum 8. The two masks traded ranks since mixed(1).
    let exact = |high: u8| {
        let mut frame = vec![1, 1 << high, 1, 0, 12];
        frame.extend([0, 0x48, 0x80, 0, 8, 0x80]);
        frame.extend([2, 0, 5, 16]);
        envelope(b"OBIC", &frame)
    };
    let prove = |c: &[Cohort<'_>]| {
        tile.prove_indexed_opening(
            &[c],
            &full[..c.len()],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .map_err(Box::new)
    };
    let mut frames = vec![mixed(1), exact(4)];
    let c = cohorts(&f, &tile, &x, &frames);
    let proof = prove(&c).unwrap();
    let outputs = tile.verify_indexed_opening(&[&c], &proof, &limits).unwrap();
    assert_eq!(outputs, vec![vec![vec![vec![0x4480; ROWS]]; 2]]);
    // Dense RFC 0023 prover at 0856067, with the same deterministic test salts.
    assert_eq!(
        sha512(&proof),
        [
            80, 12, 240, 151, 20, 102, 109, 76, 232, 199, 9, 102, 149, 161, 209, 6, 242, 117, 103,
            230, 176, 58, 55, 125, 105, 51, 117, 6, 19, 188, 117, 12, 48, 163, 164, 32, 236, 21,
            215, 73, 154, 209, 225, 71, 245, 165, 3, 87, 254, 80, 240, 151, 143, 11, 191, 47, 208,
            43, 65, 203, 245, 250, 52, 205
        ]
    );
    // Preserve all rounded words and counts, but assign 1026 to row 2.
    let forged = [mixed(1), exact(1)];
    let bad = cohorts(&f, &tile, &x, &forged);
    assert!(tile
        .verify_indexed_opening(&[&bad], &proof, &limits)
        .is_err());
    assert!(prove(&bad).is_err());

    // Mask 1 now spans a single plane instead of the earlier two.
    frames.push(tile.indexed_claims(&x[2], &full[2..], &limits).unwrap());
    let three = cohorts(&f, &tile, &x, &frames);
    let next = prove(&three).unwrap();
    let outputs = tile
        .verify_indexed_opening(&[&three], &next, &limits)
        .unwrap();
    assert_eq!(outputs, vec![vec![vec![vec![0x4480; ROWS]]; 3]]);
}

pub(crate) fn resident_failures() {
    use oboro::core::{Ext12M31, M31};
    use oboro::cuda::{CudaError, GpuKernelBackend, QuadSession};
    use oboro::{OboroError, VerifyError};

    #[derive(Clone, Copy)]
    enum Fault {
        Upload,
        Stop,
        ExtraRound,
        MissingTerminal,
        Shift,
    }
    #[derive(Clone, Copy)]
    struct Replay<'a> {
        fault: Fault,
        words: &'a [F],
        point: &'a [F],
    }

    impl GpuKernelBackend for Replay<'_> {
        fn indexed_quad_session(
            &self,
            alpha: &[F],
            powers: &[F],
            _: &[F],
            positions: &[oboro::cuda::IndexedQuadPosition<'_>],
        ) -> Result<Option<Box<dyn QuadSession + '_>>, CudaError> {
            assert_eq!((alpha.len(), powers.len(), positions.len()), (8, 15, 1));
            assert_eq!(positions[0].ranks, [0, 1, 0, 0, 0]);
            assert_eq!(positions[0].products, [0, 8, 2, 8, 0, 8, 0, 8, 0, 8]);
            match self.fault {
                Fault::Upload => Err(CudaError::HostDmaTransferFailed),
                Fault::Shift => Ok(Some(Box::new(*self))),
                _ => Ok(None),
            }
        }
        fn quad_pair_session(
            &self,
            tables: &[F],
        ) -> Result<Option<Box<dyn QuadSession + '_>>, CudaError> {
            assert!(!matches!(self.fault, Fault::Shift | Fault::Upload));
            assert_eq!(tables.len(), 16);
            for table in tables.chunks_exact(8) {
                assert_eq!(&table[ROWS..], &[F::ZERO; 3]);
            }
            Ok(Some(Box::new(*self)))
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

    impl QuadSession for Replay<'_> {
        fn round(&mut self, previous: Option<F>) -> Result<Vec<[F; 2]>, CudaError> {
            let round = (7 - self.words.len()) / 2;
            assert_eq!(previous, self.point[..round].last().copied());
            let pair = [self.words[0], self.words[1]];
            self.words = &self.words[2..];
            match (self.fault, previous) {
                (Fault::Stop, Some(_)) => Err(CudaError::HostDmaTransferFailed),
                (Fault::ExtraRound, Some(_)) => Ok(vec![pair, pair]),
                _ => Ok(vec![pair]),
            }
        }
        fn terminals(&mut self, last: F) -> Result<Vec<F>, CudaError> {
            assert_eq!(self.point.last(), Some(&last));
            assert_eq!(self.words.len(), 1);
            Ok(match self.fault {
                Fault::MissingTerminal => vec![],
                Fault::Shift => vec![self.words[0] + F::ONE],
                _ => unreachable!(),
            })
        }
        fn combine(&mut self, _: &[F]) -> Result<Vec<F>, CudaError> {
            unreachable!()
        }
    }

    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1)];
    let c = cohorts(&f, &tile, &inputs, &frames);
    // Replay the independent scalar messages after Q, then interrupt or corrupt the fold.
    let expected = query(&f, &c[0], Order::Honest);
    let issue = |fault| {
        tile.prove_indexed_opening(
            &[&c],
            &[vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]],
            &Replay {
                fault,
                words: &expected.message[29..],
                point: &expected.point,
            },
            TileSource::Materialized(&f.source),
            salts(),
            &WireLimits::default(),
        )
        .unwrap_err()
    };
    for fault in [Fault::Upload, Fault::Stop] {
        assert!(matches!(
            issue(fault),
            OboroError::Cuda(CudaError::HostDmaTransferFailed)
        ));
    }
    for (fault, why) in [
        (Fault::ExtraRound, "wrong indexed round count"),
        (Fault::MissingTerminal, "wrong indexed terminal count"),
        (Fault::Shift, "indexed product sumcheck mismatch"),
    ] {
        assert!(
            matches!(issue(fault), OboroError::Verify(VerifyError::MalformedPayload {reason}) if reason == why)
        );
    }
}

pub(crate) fn isolated_cut() {
    use oboro::ir::native_fp::NativeFpError;
    use oboro::OboroError;

    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    // 1024 + 896 + 1 in every row except row 1, which subtracts 896.
    let x = [vec![vec![0x4480, 0, 0x4460, 0x3f80, 0, 0, 0]]];
    let full = [vec![1, 15, 1, 1, 1, 15, 1, 15, 1, 15]];
    let frames = [tile.indexed_claims(&x[0], &full, &limits).unwrap()];
    assert_eq!(&frames[0][16..20], &[1, 2, 2, 0]);
    let c = cohorts(&f, &tile, &x, &frames);
    let proof = tile
        .prove_indexed_opening(
            &[&c],
            &full,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    let words = tile.verify_indexed_opening(&[&c], &proof, &limits).unwrap();
    assert_eq!(words[0][0][0], [0x44f0, 0x4301, 0x44f0, 0x44f0, 0x44f0]);

    // Give row 1 its neighbors' cut with every high digit correct.
    // Its endpoints 127 and 129 disagree before any proof comparison.
    let mut body = vec![0, 2, 0, 5];
    let packed = [15, 1, 15, 15, 15]
        .iter()
        .rev()
        .fold(0u32, |v, x| (v << 5) | (2 * x));
    body.extend(packed.to_le_bytes());
    let forged = [envelope(b"OBIC", &body)];
    let bad = cohorts(&f, &tile, &x, &forged);
    assert!(matches!(
        tile.verify_indexed_opening(&[&bad], &proof, &limits),
        Err(OboroError::NativeFp(NativeFpError::EnclosureMismatch))
    ));
}

pub(crate) fn uneven_chunks() {
    let limits = WireLimits::default();
    let f = fixture(1);
    let tile = tile(&f);
    let weights = fixture_weights(1, 1);
    let a = vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0];
    let b = vec![0x4480, 0, 0, 0, 0, 0, 0];
    let c = vec![0x4480, 0, 0x4460, 0x3f80, 0, 0, 0];
    // Five cohorts split 2/2/1 at four workers, with global offsets 0/3/7.
    let x = [
        vec![b.clone()],
        vec![a.clone(), c.clone()],
        vec![c.clone(), a.clone(), b],
        vec![c],
        vec![a],
    ];
    let mut full = Vec::new();
    let mut expected = Vec::new();
    let mut frames = Vec::new();
    for group in &x {
        let start = full.len();
        for row in group {
            full.push(
                Bf16ProjectionContractions::from_operands(&weights, row)
                    .unwrap()
                    .diagonals()
                    .unwrap(),
            );
            expected.push(
                weights
                    .chunks_exact(K)
                    .map(|w| bf16_dot(w, row).unwrap().bits)
                    .collect::<Vec<_>>(),
            );
        }
        frames.push(tile.indexed_claims(group, &full[start..], &limits).unwrap());
    }
    frames[4] = mixed(1);
    let mut work = cohorts(&f, &tile, &x[..4], &frames[..4]);
    work.extend(cohorts(&f, &tile, &x[4..], &frames[4..]));
    work[4].context.request_sha512 = sha512(&[3, 0]);
    // The row fold and quadratic tables must share one snapshot.
    struct View<'a>(std::cell::Cell<Option<&'a [i32]>>);
    impl AsRef<[i32]> for View<'_> {
        fn as_ref(&self) -> &[i32] {
            self.0.take().expect("product view read twice")
        }
    }
    let prove = |items: &[Cohort<'_>], rows: &[Vec<i32>]| {
        let views: Vec<_> = rows
            .iter()
            .map(|r| View(std::cell::Cell::new(Some(r))))
            .collect();
        tile.prove_indexed_opening(
            &[&items[..1], &items[1..]],
            &views,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .map_err(Box::new)
    };
    let verify = |items: &[Cohort<'_>], proof: &[u8]| {
        tile.verify_indexed_opening(&[&items[..1], &items[1..]], proof, &limits)
            .map_err(Box::new)
    };
    let proof = prove(&work, &full).unwrap();
    assert!(prove(&work, &vec![Vec::new(); 5 * 32 * 32 + 1]).is_err());
    let got = verify(&work, &proof).unwrap();
    assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), [1, 4]);
    assert_eq!(
        got.into_iter().flatten().flatten().collect::<Vec<_>>(),
        expected
    );
    // Serial cec78b8 with the same deterministic test salts.
    assert_eq!(
        sha512(&proof),
        [
            222, 245, 229, 120, 133, 149, 134, 41, 167, 76, 149, 87, 135, 58, 65, 120, 236, 154,
            53, 200, 86, 60, 44, 190, 102, 54, 42, 158, 109, 182, 59, 132, 230, 81, 16, 30, 175,
            126, 83, 81, 227, 141, 171, 25, 1, 194, 33, 113, 0, 152, 144, 27, 113, 96, 62, 79, 238,
            203, 37, 126, 138, 67, 52, 151
        ]
    );

    // A noncontiguous rank at the last position still has to check every product.
    let mut extreme = full.clone();
    *extreme.last_mut().unwrap().last_mut().unwrap() = i32::MIN;
    assert!(matches!(
        *prove(&work, &extreme).unwrap_err(),
        oboro::OboroError::Verify(oboro::VerifyError::MalformedPayload {
            reason: "indexed product exceeds integer bound"
        })
    ));

    // Position 3 crosses a chunk boundary with two to four workers.
    // Position 6 is the immediate neighbor. Both have the same grid width.
    for i in [3, 6] {
        let mut wrong = full.clone();
        wrong.swap(i, 7);
        assert!(prove(&work, &wrong).is_err());
    }
    // Exchange the two ranks in the last cohort without changing any rounded word.
    let forged = mixed(0);
    work[4].frame = &forged;
    assert!(prove(&work, &full).is_err());
    assert!(verify(&work, &proof).is_err());
}

// A device can return a well-formed directory with the correct rounded
// words but the wrong row carrying the exact low digit.
pub(crate) fn packed_rank_swap() {
    use oboro::core::{Ext12M31, M31};
    use oboro::cuda::{CudaError, GpuKernelBackend, IndexedClaimPosition};
    use oboro::OboroError;

    struct Pack(Result<Option<Vec<u8>>, CudaError>);
    impl GpuKernelBackend for Pack {
        fn try_pack_indexed(
            &self,
            rows: usize,
            positions: &[IndexedClaimPosition<'_>],
        ) -> Result<Option<Vec<u8>>, CudaError> {
            assert_eq!(rows, ROWS);
            assert_eq!(positions.len(), 1);
            assert_eq!(positions[0].bounds.len(), 2);
            assert_eq!(positions[0].products, [0, 8, 2, 8, 0, 8, 0, 8, 0, 8]);
            self.0.clone()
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

    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let full = [vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]];
    let pack = |response, cap: &WireLimits| {
        tile.try_indexed_claims(&Pack(response), &x[0], &full, cap)
            .map_err(Box::new)
    };
    let fail = Err(CudaError::HostDmaTransferFailed);
    assert!(matches!(
        *pack(fail.clone(), &limits).unwrap_err(),
        OboroError::Cuda(CudaError::HostDmaTransferFailed)
    ));
    let tight = WireLimits {
        max_obp_bytes: 16 + 4 * ROWS + 2 + 4 * ROWS,
        ..limits
    };
    assert!(pack(fail, &tight).unwrap().is_none());
    assert!(tile.indexed_claims(&x[0], &full, &tight).is_ok());
    let limited = WireLimits {
        max_obp_bytes: 16 + 14 * ROWS,
        ..limits
    };
    assert!(pack(Ok(Some(vec![0; 14 * ROWS + 1])), &limited).is_err());
    let frames = [1, 0].map(|row| {
        pack(Ok(Some(mixed(row)[16..].to_vec())), &limits)
            .unwrap()
            .unwrap()
    });
    let honest = cohorts(&f, &tile, &x, &frames[..1]);
    let changed = cohorts(&f, &tile, &x, &frames[1..]);
    let proof = reissue(&f, &honest[0], Order::Honest);
    assert!(tile
        .verify_indexed_opening(&[&honest], &proof, &limits)
        .is_ok());
    assert!(tile
        .verify_indexed_opening(&[&changed], &proof, &limits)
        .is_err());
    assert!(tile
        .prove_indexed_opening(
            &[&changed],
            &full,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .is_err());
}

// Seventeen unequal frame lengths exercise complete four-message groups
// and a final remainder. Change only the last position of one frame.
pub(crate) fn ordered_hashes() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let (registry_sha512, source_slot, output_row_offset) = tile.location();
    let inputs = vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]; 32];
    let body = &mixed(1)[16..];
    let frames: Vec<_> = (16..=32)
        .map(|n| envelope(b"OBIC", &body.repeat(n)))
        .collect();
    let mut batch: Vec<_> = frames
        .iter()
        .enumerate()
        .map(|(i, frame)| Cohort {
            context: PublicProjectionContext {
                registry_sha512,
                source_slot,
                output_row_offset,
                request_sha512: sha512(&[i as u8]),
            },
            activations: &inputs[..16 + i],
            frame,
        })
        .collect();
    let full = vec![vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]; (16..=32).sum()];
    let proof = tile
        .prove_indexed_opening(
            &[&batch],
            &full,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    let outputs = tile
        .verify_indexed_opening(&[&batch], &proof, &limits)
        .unwrap();
    assert_eq!(outputs[0].len(), 17);
    assert!(outputs[0]
        .iter()
        .flatten()
        .all(|row| row == &[0x4480; ROWS]));
    // Serial frame hashes at 6bcdcef with fixed test salts.
    assert_eq!(
        sha512(&proof),
        [
            33, 155, 33, 137, 238, 90, 203, 251, 169, 84, 194, 78, 79, 80, 145, 159, 235, 229, 85,
            156, 189, 227, 207, 34, 149, 165, 26, 146, 82, 225, 210, 174, 24, 199, 59, 192, 159,
            242, 54, 59, 153, 108, 46, 44, 33, 92, 113, 148, 99, 92, 111, 77, 79, 179, 40, 97, 97,
            55, 167, 168, 94, 41, 41, 84
        ]
    );

    for i in [0, 1, 2, 3, 4, 15, 16] {
        let mut bad = frames[i].clone();
        let start = bad.len() - body.len();
        bad[start..].copy_from_slice(&mixed(0)[16..]);
        let mut forged = batch
            .iter()
            .map(|c| Cohort {
                context: c.context,
                activations: c.activations,
                frame: c.frame,
            })
            .collect::<Vec<_>>();
        forged[i].frame = &bad;
        assert!(tile
            .verify_indexed_opening(&[&forged], &proof, &limits)
            .is_err());
    }
    batch[16].context.request_sha512[0] ^= 1;
    assert!(tile
        .verify_indexed_opening(&[&batch], &proof, &limits)
        .is_err());
}

/// Two requests of 1 and 33 positions. For zero inputs a different
/// cut on the last group can legally report the very same BF16 words.
pub(crate) fn session_tail() {
    let limits = WireLimits::default();
    let f = fixture(3);
    let tile = tile(&f);
    let groups = [vec![vec![0; K]], vec![vec![0; K]; 32], vec![vec![0; K]]];
    let products = vec![vec![0; ROWS * 3]; 34];
    let frames: Vec<_> = groups
        .iter()
        .map(|x| {
            tile.indexed_claims(x, &products[..x.len()], &limits)
                .unwrap()
        })
        .collect();
    let mut c = cohorts(&f, &tile, &groups, &frames);
    let alternate = |mask: u16| {
        let mut frame = b"OBIC\x01\0\0\0".to_vec();
        frame.extend(4u64.to_le_bytes());
        frame.push(0); // Five ranks, all zero.
        frame.extend(mask.to_le_bytes());
        frame.push(0); // One zero group sum per row.
        frame
    };
    let a = alternate(4);
    let b = alternate(2);
    let prove = |c: &[Cohort<'_>]| {
        tile.prove_indexed_opening(
            &[&c[..1], &c[1..]],
            &products,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap()
    };
    let verify = |c: &[Cohort<'_>], proof: &[u8]| {
        tile.verify_indexed_opening(&[&c[..1], &c[1..]], proof, &limits)
            .map_err(Box::new)
    };
    c[2].frame = &a;
    let original = prove(&c);
    let words = verify(&c, &original).unwrap();
    assert_eq!(words[1][1], [vec![0; ROWS]]);
    c[2].frame = &b;
    assert!(verify(&c, &original).is_err());
    let changed = prove(&c);
    assert_eq!(verify(&c, &changed).unwrap(), words);
    c.swap(0, 2);
    assert!(verify(&c, &changed).is_err());
    c.swap(0, 2);
    let mut short = c[2].activations.to_vec();
    short.push(vec![0; K]);
    c[2].activations = &short;
    assert!(verify(&c, &changed).is_err());
}

enum Fault {
    Rank(usize),
    Claims,
    Sparse,
    Padding,
    Directory(usize, u32),
    StaleInput,
}

fn reject_resident(fault: Fault, why: &str) {
    use oboro::cuda::{CudaError, IndexedProducts, QuadSession};
    use oboro::{OboroError, VerifyError};

    struct Forged(Fault, Vec<u8>);
    impl<'a> IndexedProducts<'a> for Forged {
        fn pack(
            &mut self,
            rows: usize,
            positions: &[(&[i32], i32)],
            layout: &mut [[u32; 10]],
        ) -> Result<Option<&[u8]>, CudaError> {
            assert_eq!((rows, positions.len(), layout.len()), (ROWS, 1, 1));
            layout[0] = [13, 2, 8, 0, 0, 0, 0, 0, 0, 0];
            if let Fault::Directory(i, v) = self.0 {
                layout[0][i] = v;
            } else if matches!(self.0, Fault::Padding) {
                self.1[17] |= 0x80;
            } else if matches!(self.0, Fault::Sparse) {
                self.1.splice(16..18, [33, 1, 0, 1]);
                layout[0][..3].copy_from_slice(&[15, 4, 10]);
            }
            Ok(Some(&self.1[16..]))
        }
        fn fold(&mut self, alpha: &[F], _: usize) -> Result<Vec<F>, CudaError> {
            let mut out = vec![F::ZERO; 20];
            for (row, &weight) in alpha[..ROWS].iter().enumerate() {
                let rank = usize::from(row == 1);
                out[2 * rank + 1] += weight * F::from_i64(8);
            }
            out[2] = alpha[1] * F::from_i64(2);
            out[18] = alpha[1] * F::from_i64(1026);
            out[19] = out[1];
            // Keep each raw column total or the total of both grouped claims.
            match self.0 {
                Fault::Rank(rank) => {
                    out[2] -= F::ONE;
                    out[2 * rank] += F::ONE;
                }
                Fault::Claims => {
                    out[18] += F::ONE;
                    out[19] -= F::ONE;
                }
                Fault::Directory(..) | Fault::Sparse | Fault::Padding | Fault::StaleInput => {
                    panic!("invalid input reached the fold")
                }
            }
            Ok(out)
        }
        fn expand(
            self: Box<Self>,
            _: &[F],
            _: &[[F; 9]],
        ) -> Result<Box<dyn QuadSession + 'a>, CudaError> {
            panic!("a forged fold reached the post-coefficient challenge")
        }
        fn close(self: Box<Self>) -> Result<(), CudaError> {
            Ok(())
        }
    }
    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let frames = [mixed(1)];
    let c = cohorts(&f, &tile, &inputs, &frames);
    let parts = [(c[0].context, c[0].activations)];
    let mut previous = inputs[0][0].clone();
    if matches!(fault, Fault::StaleInput) {
        previous[3] = 0x8000;
    }
    let prepared = oboro::ir::native_fp::input_slices::IndexedInputs::pack(&[&previous]).unwrap();
    let limits = WireLimits::default();
    let forged = |f| Box::new(Forged(f, mixed(1)));
    let result = if matches!(fault, Fault::Padding) {
        let cache = oboro::public_bf16_projection::slices::IndexedActivationCache::new(&prepared);
        // First retain the canonical frame, seeding the row hashes.
        let _first = tile
            .try_shared_indexed_claims(forged(Fault::Rank(1)), &parts, &cache, &limits)
            .unwrap()
            .unwrap();
        tile.try_shared_indexed_claims(forged(fault), &parts, &cache, &limits)
    } else {
        tile.try_resident_indexed_claims(forged(fault), &parts, &prepared, &limits)
    };
    let err = match result {
        Err(err) => err,
        Ok(retained) => retained
            .unwrap()
            .prove(
                &[1],
                &CpuReferenceGpuBackend,
                TileSource::Materialized(&f.source),
                salts(),
            )
            .unwrap_err(),
    };
    assert!(
        matches!(err, OboroError::Verify(VerifyError::MalformedPayload {reason}) if reason == why),
        "{err:?}"
    );
}

fn reject_rank_wire(mutate: impl FnOnce(&mut Vec<u8>), why: &str) {
    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let mut frames = [mixed(1)];
    let limits = WireLimits::default();
    let c = cohorts(&f, &tile, &inputs, &frames);
    let proof = tile
        .prove_indexed_opening(
            &[&c],
            &[vec![0, 8, 2, 8, 0, 8, 0, 8, 0, 8]],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    tile.verify_indexed_opening(&[&c], &proof, &limits).unwrap();
    mutate(&mut frames[0]);
    let c = cohorts(&f, &tile, &inputs, &frames);
    assert!(matches!(
        tile.verify_indexed_opening(&[&c], &proof, &limits),
        Err(oboro::OboroError::Verify(
            oboro::VerifyError::MalformedPayload { reason }
        )) if reason == why
    ));
}

pub(crate) fn noncanonical_binary_ranks() {
    // Exactly the same one at row 1 in an overlong sparse block.
    reject_rank_wire(
        |f| *f = envelope(b"OBIC", &[&[33, 1, 0, 1][..], &f[18..]].concat()),
        "invalid OBPC PFOR-Index header",
    );
    reject_resident(Fault::Sparse, "noncanonical OBPC binary block");
}

pub(crate) fn cached_rank_padding() {
    // Five real rows. Bit seven cannot describe any position.
    reject_rank_wire(|f| f[17] |= 0x80, "nonzero OBPC bit-packed padding");
    reject_resident(Fault::Padding, "nonzero OBPC padding");
}

pub(crate) fn resident_rank_shift() {
    reject_resident(Fault::Rank(0), "indexed middle coefficient mismatch");
    reject_resident(Fault::Rank(2), "wrong indexed rank count");
}

pub(crate) fn unused_ninth_rank() {
    // The total raw column is unchanged, but rank eight owns no rows.
    reject_resident(Fault::Rank(8), "wrong indexed rank count");
    reject_resident(Fault::Directory(9, 8), "invalid resident mask directory");
}

pub(crate) fn resident_claim_shift() {
    reject_resident(Fault::Claims, "indexed middle coefficient mismatch");
    reject_resident(Fault::Directory(0, 14), "wrong resident position length");
    reject_resident(Fault::Directory(2, 4), "invalid resident mask directory");
    reject_resident(Fault::Directory(3, 8), "invalid resident mask directory");
}

/// Two layers held by one worker can produce the same frame at the same row.
pub(crate) fn cross_layer(left_row: usize, right_row: usize) {
    let limits = WireLimits::default();
    let first = fixture_with_negative_row(1, left_row);
    let next = fixture_with_negative_row(1, right_row);
    assert_ne!(first.registry.anchor.root, next.registry.anchor.root);
    let a = tile(&first);
    let b = tile(&next);
    let x = [vec![vec![0; K]]];
    let products = [vec![0; ROWS]];
    let frames = [a.indexed_claims(&x[0], &products, &limits).unwrap()];
    assert_eq!(
        frames[0],
        b.indexed_claims(&x[0], &products, &limits).unwrap()
    );
    let left = cohorts(&first, &a, &x, &frames);
    let right = cohorts(&next, &b, &x, &frames);
    let issue = |source| {
        a.prove_indexed_opening(
            &[&left],
            &products,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(source),
            salts(),
            &limits,
        )
        .map_err(Box::new)
    };
    let proof = issue(&first.source).unwrap();
    a.verify_indexed_opening(&[&left], &proof, &limits).unwrap();
    assert!(b
        .verify_indexed_opening(&[&right], &proof, &limits)
        .is_err());
    assert!(matches!(
        *issue(&next.source).unwrap_err(),
        oboro::OboroError::Verify(oboro::VerifyError::MalformedPayload {
            reason: "wrong registered slice source"
        })
    ));
}

/// Independent activation groups can have identical products and frames.
pub(crate) fn cross_member(columns: &[usize]) {
    use oboro::{OboroError, VerifyError};

    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    // Columns 1, 3 and 5 have equal weights in every row.
    let inputs: Vec<_> = columns
        .iter()
        .map(|&col| {
            let mut x = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
            x[0][0].swap(1, col);
            x
        })
        .collect();
    let products = |a: &[u16]| {
        Bf16ProjectionContractions::from_operands(&fixture_weights(1, 1), a)
            .unwrap()
            .diagonals()
            .unwrap()
    };
    let sums = [products(&inputs[0][0][0])];
    let frames = [tile.indexed_claims(&inputs[0][0], &sums, &limits).unwrap()];
    let groups: Vec<_> = inputs
        .iter()
        .map(|x| {
            assert_eq!(sums[0], products(&x[0][0]));
            assert_eq!(
                frames[0],
                tile.indexed_claims(&x[0], &sums, &limits).unwrap()
            );
            cohorts(&f, &tile, x, &frames)
        })
        .collect();
    let open = |c: &[Cohort<'_>]| {
        tile.prove_indexed_opening(
            &[c],
            &sums,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap()
    };
    let proofs: Vec<_> = std::thread::scope(|s| {
        let pending: Vec<_> = groups.iter().map(|g| s.spawn(|| open(g))).collect();
        pending.into_iter().map(|p| p.join().unwrap()).collect()
    });
    let expected = tile
        .verify_indexed_opening(&[&groups[0]], &proofs[0], &limits)
        .unwrap();
    for (i, input) in groups.iter().enumerate() {
        assert_eq!(
            tile.verify_indexed_opening(&[input], &proofs[i], &limits)
                .unwrap(),
            expected
        );
        for (j, swapped) in proofs.iter().enumerate() {
            if i == j {
                continue;
            }
            let error = tile
                .verify_indexed_opening(&[input], swapped, &limits)
                .unwrap_err();
            let OboroError::Verify(VerifyError::MalformedPayload { reason }) = error else {
                panic!("unexpected error {error:?}");
            };
            assert_eq!(reason, "indexed middle coefficient mismatch");
        }
    }
}

pub(crate) fn changed_activation() {
    // The biased lanes and all the norms coincide. The original words do not.
    use oboro::ir::native_fp::input_slices::IndexedInputs;
    reject_resident(Fault::StaleInput, "indexed activation changed");
    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let mut other = inputs.clone();
    other[0][0][3] = 0x8000;
    assert_eq!(
        IndexedInputs::pack(&[&inputs[0][0]]).unwrap().lanes(),
        IndexedInputs::pack(&[&other[0][0]]).unwrap().lanes()
    );
    let frames = [mixed(1)];
    let c = cohorts(&f, &tile, &inputs, &frames);
    let opening = reissue(&f, &c[0], Order::Honest);
    let verify = |x: &[Cohort<'_>]| {
        tile.verify_indexed_opening(&[x], &opening, &WireLimits::default())
            .is_ok()
    };
    assert!(verify(&c));
    assert!(!verify(&cohorts(&f, &tile, &other, &frames)));
}

pub(crate) fn reordered_prefix() {
    // At 31|32 swap two signed zeros. The grouped integers and the full
    // rounded output are identical, but the history supplied different words.
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0];
    let mut groups = [vec![x.clone(); 32], vec![x.clone()]];
    groups[1][0][3] = 0x8000;
    let weights = fixture_weights(1, 1);
    let full = Bf16ProjectionContractions::from_operands(&weights, &x)
        .unwrap()
        .diagonals()
        .unwrap();
    let products = vec![full; 33];
    let frames = [
        tile.indexed_claims(&groups[0], &products[..32], &limits)
            .unwrap(),
        tile.indexed_claims(&groups[1], &products[32..], &limits)
            .unwrap(),
    ];
    let prove = |rows: &[Vec<Vec<u16>>]| {
        tile.prove_indexed_opening(
            &[&cohorts(&f, &tile, rows, &frames)],
            &products,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap()
    };
    let verify = |rows: &[Vec<Vec<u16>>], proof: &[u8]| {
        tile.verify_indexed_opening(&[&cohorts(&f, &tile, rows, &frames)], proof, &limits)
            .map_err(Box::new)
    };
    let proof = prove(&groups);
    let original = verify(&groups, &proof).unwrap();
    groups[0][31][3] = 0x8000;
    groups[1][0][3] = 0;
    let reordered = prove(&groups);
    assert_eq!(verify(&groups, &reordered).unwrap(), original);
    assert!(verify(&groups, &proof).is_err());
}

pub(crate) fn retained_sum_differs_from_wire() {
    use oboro::ir::native_fp::{input_slices::GroupedDiagonals, NativeFpError};
    use oboro::{OboroError, VerifyError};

    let f = fixture(1);
    let tile = tile(&f);
    let inputs = [vec![vec![0x4480, 0x3f80, 0xbf80, 0, 0, 0, 0]]];
    let plan = GroupedDiagonals::new(
        f.registry.anchor.weight_grid,
        &f.registry.norms,
        &inputs[0][0],
    )
    .unwrap();
    let group = plan.schedule(1).unwrap();
    let limits = WireLimits::default();
    for claim in [1026, 1027, 1025] {
        // Keep 1026 in the raw product and the retained fold. Encode another
        // sum on the wire and bind that exact frame, including in the real PCS.
        let mut frames = [mixed(1)];
        assert_eq!(&frames[0][26..], &[12, 4, 8]);
        frames[0][27..].copy_from_slice(&u16::try_from(2 * claim).unwrap().to_le_bytes());
        let c = cohorts(&f, &tile, &inputs, &frames);
        let opening = reissue(&f, &c[0], Order::Honest);
        let result = tile.verify_indexed_opening(&[&c], &opening, &limits);
        let rounded = plan.unverified_outputs(1, group, &[claim]);
        match claim {
            1026 => assert_eq!(result.unwrap()[0][0][0], vec![0x4480; ROWS]),
            1027 => {
                assert_eq!(rounded, Err(NativeFpError::Bound));
                assert!(matches!(
                    result,
                    Err(OboroError::NativeFp(NativeFpError::Bound))
                ));
            }
            _ => {
                assert_eq!(rounded.unwrap(), [0x4480]);
                assert!(matches!(
                    result,
                    Err(OboroError::Verify(VerifyError::MalformedPayload {
                        reason: "indexed middle coefficient mismatch"
                    }))
                ));
            }
        }
    }
}

pub(crate) enum FrameUse {
    Fresh,
    Stale,
    Interleaved,
    Handoff,
    Cached,
}

/// Four same-sized frames and one final frame with its own mask and context.
/// Every raw digit, product evaluation and folded claim is zero.
pub(crate) fn resident_digests(mode: FrameUse) {
    use oboro::cuda::{CudaError, IndexedProducts, QuadSession};
    use oboro::ir::native_fp::input_slices::IndexedInputs;

    #[derive(Default)]
    struct Zero(usize, std::rc::Rc<std::cell::Cell<bool>>);
    impl Drop for Zero {
        fn drop(&mut self) {
            self.1.set(self.0 == usize::MAX);
        }
    }
    impl<'a> IndexedProducts<'a> for Zero {
        fn pack(
            &mut self,
            _: usize,
            xs: &[(&[i32], i32)],
            layout: &mut [[u32; 10]],
        ) -> Result<Option<&[u8]>, CudaError> {
            assert_eq!(xs.len(), 1);
            layout[0] = [4, 1, 0, 0, 0, 0, 0, 0, 0, 0];
            self.0 += 1;
            Ok(Some(if self.0 == 5 {
                &[0, 2, 0, 0]
            } else {
                &[0, 4, 0, 0]
            }))
        }
        fn fold(&mut self, _: &[F], _: usize) -> Result<Vec<F>, CudaError> {
            Ok(vec![F::ZERO; self.0 * 10 * 3])
        }
        fn expand(
            self: Box<Self>,
            _: &[F],
            _: &[[F; 9]],
        ) -> Result<Box<dyn QuadSession + 'a>, CudaError> {
            Ok(self)
        }
        fn close(self: Box<Self>) -> Result<(), CudaError> {
            Ok(())
        }
    }
    impl QuadSession for Zero {
        fn round(&mut self, _: Option<F>) -> Result<Vec<[F; 2]>, CudaError> {
            Ok(vec![[F::ZERO; 2]])
        }
        fn terminals(&mut self, _: F) -> Result<Vec<F>, CudaError> {
            self.0 = usize::MAX;
            Ok(vec![F::ZERO])
        }
        fn combine(&mut self, _: &[F]) -> Result<Vec<F>, CudaError> {
            unreachable!()
        }
    }

    let limits = WireLimits::default();
    let f = fixture(3);
    let tile = tile(&f);
    let (registry_sha512, source_slot, output_row_offset) = tile.location();
    let zero = [vec![0; K]];
    let mut inputs: Vec<_> = (0..5)
        .map(|i| {
            (
                PublicProjectionContext {
                    registry_sha512,
                    source_slot,
                    output_row_offset,
                    request_sha512: sha512(&[i]),
                },
                zero.as_slice(),
            )
        })
        .collect();
    let data = IndexedInputs::pack(&[zero[0].as_slice(); 5]).unwrap();
    let cache = oboro::public_bf16_projection::slices::IndexedActivationCache::new(&data);
    let released = std::rc::Rc::new(std::cell::Cell::new(false));
    let issue = || {
        tile.try_shared_indexed_claims(
            Box::new(Zero(0, released.clone())),
            &inputs,
            &cache,
            &limits,
        )
        .unwrap()
        .unwrap()
    };
    let issued = issue();
    let frames = issued.frames().clone();
    let source = || TileSource::Materialized(&f.source);
    let backend = CpuReferenceGpuBackend;
    let groups = &[2, 3];
    let mut second = None;
    let mut changed = inputs.clone();
    let mut signed = zero.clone();
    signed[0][K - 1] = 0x8000;
    let handoff = matches!(mode, FrameUse::Handoff);
    if handoff {
        changed[4].1 = &signed;
    } else {
        changed[4].0.request_sha512 = sha512(b"next tile");
    }
    let proof = if handoff || matches!(mode, FrameUse::Interleaved) {
        let early = issue().prove_releasing(&[2, 2], &backend, source(), salts(), || {
            panic!("released before binding the final cohort")
        });
        assert!(early.is_err());
        assert!(!released.get());
        let mut started = false;
        let late = issue().prove_releasing(groups, &backend, source(), Vec::new(), || {
            started = true;
        });
        assert!(started && late.is_err() && released.replace(false));
        let proof = issued
            .prove_releasing(groups, &backend, source(), salts(), || {
                assert!(released.get(), "product storage still live");
                let own;
                let other;
                let next_cache = if handoff {
                    // Same request and frame, distinct final activation word.
                    assert!(tile
                        .try_shared_indexed_claims(
                            Box::<Zero>::default(),
                            &changed,
                            &cache,
                            &limits,
                        )
                        .is_err());
                    let mut rows = [zero[0].as_slice(); 5];
                    rows[4] = &signed[0];
                    own = IndexedInputs::pack(&rows).unwrap();
                    other =
                        oboro::public_bf16_projection::slices::IndexedActivationCache::new(&own);
                    &other
                } else {
                    &cache
                };
                let next = tile
                    .try_shared_indexed_claims(
                        Box::<Zero>::default(),
                        &changed,
                        next_cache,
                        &limits,
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(next.frames(), &frames);
                second = Some(next.prove(groups, &backend, source(), salts()).unwrap());
            })
            .unwrap();
        assert!(second.is_some());
        proof
    } else {
        issued.prove(groups, &backend, source(), salts()).unwrap()
    };
    let mut refs: Vec<_> = inputs
        .iter()
        .zip(frames.iter())
        .map(|(&(context, activations), frame)| Cohort {
            context,
            activations,
            frame,
        })
        .collect();
    let batch = [&refs[..2], &refs[2..]];
    let independent = tile
        .prove_indexed_opening(
            &batch,
            &vec![vec![0; ROWS * 3]; 5],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    assert_eq!(proof, independent);
    let verify = |r: &[Cohort<'_>]| {
        tile.verify_indexed_opening(&[&r[..2], &r[2..]], &proof, &limits)
            .is_ok()
    };
    assert!(verify(&refs));
    if let Some(other) = second {
        let verify_other = |r: &[Cohort<'_>]| {
            tile.verify_indexed_opening(&[&r[..2], &r[2..]], &other, &limits)
                .is_ok()
        };
        assert!(!verify_other(&refs));
        refs[4].context = changed[4].0;
        refs[4].activations = changed[4].1;
        assert!(verify_other(&refs));
        assert!(!verify(&refs));
        refs[4].context = inputs[4].0;
        refs[4].activations = inputs[4].1;
    }
    if matches!(mode, FrameUse::Cached) {
        // The products and frame bytes do not distinguish signed zeros.
        changed[4].0 = inputs[4].0;
        changed[4].1 = &signed;
        assert!(tile
            .try_shared_indexed_claims(Box::<Zero>::default(), &changed, &cache, &limits,)
            .is_err());
        let again = issue().prove(groups, &backend, source(), salts()).unwrap();
        assert_eq!(again, proof);
        refs[4].activations = &signed;
        assert!(!verify(&refs));
        return;
    }
    if matches!(mode, FrameUse::Stale) {
        let mut header = frames[4].clone();
        header[7] = 1;
        let mut tail = frames[0].clone();
        tail.resize(8192, 0xee);
        for stale in [&header, &frames[0], &tail] {
            refs[4].frame = stale;
            assert!(!verify(&refs));
        }
        return;
    }
    refs[4].frame = &frames[0];
    assert!(!verify(&refs));
    refs[4].frame = &frames[4];
    refs[4].context.request_sha512 = inputs[0].0.request_sha512;
    assert!(!verify(&refs));

    inputs[4].0.output_row_offset += 1;
    assert!(tile
        .try_resident_indexed_claims(Box::<Zero>::default(), &inputs, &data, &limits)
        .is_err());
}
