//! Independent, tiny RFC 0022 reference. Reissue real compact openings
//! under both the proposed order and two deliberately premature draws.
use super::*;
use oboro::public_bf16_projection::slices::TileSource;

fn envelope(magic: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = magic.to_vec();
    out.extend([1, 0, 0, 0]);
    out.extend((data.len() as u64).to_le_bytes());
    out.extend(data);
    out
}

// Single raw, fixed-width column. Every live row has the same value.
fn raw_frame(columns: [(u16, u64, usize); 2]) -> Vec<u8> {
    let mut data = Vec::new();
    for (mask, word, bits) in columns {
        data.extend(mask.to_le_bytes());
        data.push(bits as u8);
        let packed = (0..ROWS).fold(0u64, |x, _| (x << bits) | word);
        data.extend(&packed.to_le_bytes()[..(bits * ROWS).div_ceil(8)]);
    }
    envelope(b"OBDC", &data)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Order {
    Correct,
    EarlySchedule,
    EarlyPoint,
}

struct Query {
    tr: Transcript512,
    rows: Vec<F>,
    columns: Vec<F>,
    claimed: F,
    aux: [F; 2],
}

fn point(f: &Fixture, c: &Cohort<'_>, order: Order, first: i64, supplied: Option<[F; 2]>) -> Query {
    let mut tr = Transcript512::new(b"OBORO-public-bf16-grouped-diagonals-v1");
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    tr.absorb_wire_header(&ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode())
        .unwrap();
    tr.absorb_bytes(
        b"public-arithmetic",
        &[ArithmeticProfile::NativeBf16Ziv as u8],
    )
    .unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", &f.registry.anchor.root)
        .unwrap();
    tr.absorb_digest(b"norm-catalog", &sha512(&catalog(f)))
        .unwrap();
    tr.absorb_u64(b"session-replies", 1).unwrap();
    tr.absorb_u64(b"reply-cohorts", 1).unwrap();
    let mut ctx = b"OBORO-OBPR2-context".to_vec();
    ctx.extend(c.context.registry_sha512);
    ctx.extend(0u64.to_le_bytes());
    ctx.extend(c.context.request_sha512);
    ctx.extend(c.context.source_slot.to_le_bytes());
    ctx.extend(c.context.output_row_offset.to_le_bytes());
    let anchor = f.registry.anchor.encode(&WireLimits::default()).unwrap();
    ctx.extend(sha512(&anchor[16..]));
    ctx.extend(2u32.to_le_bytes());
    for (p, x) in c.activations.iter().enumerate() {
        ctx.extend((p as u32).to_le_bytes());
        ctx.extend(0i32.to_le_bytes());
        ctx.push(2);
        ctx.extend(sha512(
            &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        ));
    }
    tr.absorb_digest(b"joint-context", &sha512(&ctx)).unwrap();
    tr.absorb_digest(b"joint-claims", &sha512(c.frame)).unwrap();
    let lo = equality(&mut tr, 1, b"low-output-coordinate");
    let hi = equality(&mut tr, 2, b"high-output-coordinate");
    let live = F::outer_product(&hi, &lo)[..ROWS]
        .iter()
        .fold(F::ZERO, |a, &x| a + x);
    assert_ne!(live, F::ZERO);
    let draw = |tr: &mut Transcript512, label: &[u8]| {
        tr.squeeze_ext::<F>(ChallengePhase::Sumcheck, label)
            .unwrap()
    };
    let lambda = draw(&mut tr, b"position");
    let mut mu = (order == Order::EarlySchedule).then(|| draw(&mut tr, b"schedule"));
    let mut z = (order == Order::EarlyPoint).then(|| draw(&mut tr, b"joint-digit-point"));
    let radix = F::from_i64(128);
    let eight = F::from_i64(8);
    let aux = supplied.unwrap_or_else(|| {
        // The first position reports 1024 instead of 1025. An early
        // schedule mix permits +live / mu in the other bucket. An
        // early digit point permits +live / (z - 128) in this one.
        let mut words = [live * eight, live * lambda];
        if let Some(r) = mu {
            words[1] += live * r.inv().unwrap()
        }
        if let Some(r) = z {
            words[0] += live * (r - radix).inv().unwrap()
        }
        words
    });
    let encoded: Vec<_> = aux.iter().flat_map(|u| u.to_le_bytes()).collect();
    tr.absorb_bytes(b"grouped-auxiliaries", &encoded).unwrap();
    let mu = *mu.get_or_insert_with(|| draw(&mut tr, b"schedule"));
    let z = *z.get_or_insert_with(|| draw(&mut tr, b"joint-digit-point"));
    let claimed = live * F::from_i64(first)
        + (z - radix) * aux[0]
        + mu * (aux[1] + z * live * lambda * eight);
    let mut x = [F::ZERO; 8];
    x[1] = F::ONE + mu * lambda;
    x[0] = eight * z * x[1];
    Query {
        tr,
        rows: hi,
        columns: F::outer_product(&lo, &x),
        claimed,
        aux,
    }
}

fn reissue(
    f: &Fixture,
    c: &Cohort<'_>,
    order: Order,
    first: i64,
    aux: Option<[F; 2]>,
) -> (Vec<u8>, [F; 2]) {
    let mut q = point(f, c, order, first, aux);
    let mut folded = vec![F::ZERO; q.columns.len()];
    for (w, &alpha) in f.source.packed.chunks_exact(q.columns.len()).zip(&q.rows) {
        for (dst, &v) in folded.iter_mut().zip(w) {
            *dst += alpha * F::from_i64(i64::from(v));
        }
    }
    let truth = F::dot(&folded, &q.columns);
    let agrees = order != Order::Correct || first == 1025;
    assert_eq!(truth == q.claimed, agrees);
    let proof = claim(&f.registry, &q.rows, &q.columns, truth)
        .open(
            &mut q.tr,
            &folded,
            &f.source.tree,
            &f.source.columns,
            salts(),
        )
        .unwrap();

    // Rebuild the linear transcript from the beginning. Authentication
    // must succeed under the premature draw even for the altered dot.
    let mut v = point(f, c, order, first, Some(q.aux));
    assert_eq!(
        claim(&f.registry, &v.rows, &v.columns, v.claimed)
            .verify(&mut v.tr, &proof)
            .is_ok(),
        agrees
    );
    let a = &f.registry.anchor;
    let mut body: Vec<_> = q.aux.iter().flat_map(|u| u.to_le_bytes()).collect();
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
    (envelope(b"OBDO", &body), q.aux)
}

pub(crate) fn challenge_order() {
    // All five live rows begin with two ones, three padding rows have
    // zero weight. The inputs have C=(1,8) and the true dot is 1025.
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = vec![0x4480, 0x3f80, 0, 0, 0, 0, 0];
    let inputs = [vec![x.clone(), x]];
    let frames = [
        raw_frame([(1, 2050, 12), (2, 16, 5)]),
        raw_frame([(1, 2048, 12), (2, 16, 5)]),
    ];
    let good = cohorts(&f, &tile, &inputs, &frames[..1]);
    let bad = cohorts(&f, &tile, &inputs, &frames[1..]);
    let (honest, _) = reissue(&f, &good[0], Order::Correct, 1025, None);
    let words = tile
        .verify_grouped_opening(&[&good], &honest, &limits)
        .unwrap();
    assert_eq!(words[0][0], vec![vec![0x4480; ROWS]; 2]);
    for order in [Order::EarlySchedule, Order::EarlyPoint] {
        let (early, correction) = reissue(&f, &bad[0], order, 1024, None);
        assert!(tile
            .verify_grouped_opening(&[&bad], &early, &limits)
            .is_err());
        let (late, _) = reissue(&f, &bad[0], Order::Correct, 1024, Some(correction));
        assert!(tile
            .verify_grouped_opening(&[&bad], &late, &limits)
            .is_err());
    }
    // Both altered encodings pass the integer and rounding checks.
    // Even fresh authentic source coordinates cannot certify the shift.
    let proof = tile
        .prove_grouped_opening(
            &[&bad],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    assert!(tile
        .verify_grouped_opening(&[&bad], &proof, &limits)
        .is_err());
}

pub(crate) fn batch_and_padding() {
    use oboro::ir::native_fp::Bf16ProjectionContractions;
    use oboro::prover::native_projection::Bf16ResidentSource;
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();
    for d in [1, 3, 8] {
        let f = fixture(d);
        let tile = tile(&f);
        let inputs = inputs(&f);
        let w = fixture_weights(d, 1);
        let mut saved = Vec::new();
        let frames: Vec<_> = inputs
            .iter()
            .map(|x| {
                let contractions = Bf16ProjectionContractions::from_operands(&w, &x[0]).unwrap();
                let diagonals = contractions.diagonals().unwrap();
                let full = [diagonals];
                let (frame, cache) = tile.retain_grouped_claims(x, &full, &limits).unwrap();
                saved.push(cache);
                assert_eq!(frame, tile.grouped_claims(x, &full, &limits).unwrap());
                frame
            })
            .collect();
        let c = cohorts(&f, &tile, &inputs, &frames);
        let replies = [&c[..2], &c[2..]];
        let proof = tile
            .prove_grouped_opening(
                &replies,
                &backend,
                TileSource::Materialized(&f.source),
                salts(),
                &limits,
            )
            .unwrap();
        let outputs = tile
            .verify_grouped_opening(&replies, &proof, &limits)
            .unwrap();
        assert_eq!(
            outputs.into_iter().flatten().flatten().collect::<Vec<_>>(),
            f.expected
        );
        assert!(tile.verify_opening(&replies, &proof, &limits).is_err());
        assert!(tile
            .verify_grouped_opening(&[&c[..1], &c[1..]], &proof, &limits)
            .is_err());
        assert!(tile
            .verify_grouped_opening(&[&c[2..], &c[..2]], &proof, &limits)
            .is_err());

        let a = &f.registry.anchor;
        let mut src = Bf16ResidentSource::from_planes(
            &backend,
            f.source.packed.clone(),
            &a.levels[0],
            a.source_ids[0],
            (0..32u8).map(|i| sha512(&[16, i])).collect(),
        )
        .unwrap();
        let issue = |source: &Bf16ResidentSource| {
            tile.prove_grouped_opening(
                &replies,
                &backend,
                TileSource::Streamed(source),
                salts(),
                &limits,
            )
            .map_err(Box::new)
        };
        assert_eq!(issue(&src).unwrap(), proof);
        let retained = tile
            .prove_retained_grouped_opening(
                &replies,
                saved,
                &backend,
                TileSource::Streamed(&src),
                salts(),
                &limits,
            )
            .unwrap();
        assert_eq!(retained, proof);
        // All arithmetic in the live submatrix stays unchanged.
        // The committed columns still include the padded K coordinate.
        src.packed[K] = 1;
        if let Ok(changed) = issue(&src) {
            assert!(tile
                .verify_grouped_opening(&replies, &changed, &limits)
                .is_err());
        }
    }
}

pub(crate) fn framing() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = [vec![vec![0x4480, 0x3f80, 0, 0, 0, 0, 0]; 2]];
    let full = vec![[1, 8].repeat(ROWS); 2];
    let exact = WireLimits {
        max_obp_bytes: 16 + 2 * (2 + 4 * ROWS),
        ..limits
    };
    let short = WireLimits {
        max_obp_bytes: exact.max_obp_bytes - 1,
        ..limits
    };
    let claims = tile.grouped_claims(&x[0], &full, &exact).unwrap();
    assert!(claims.len() < short.max_obp_bytes);
    assert!(tile.grouped_claims(&x[0], &full, &short).is_err());
    let frames = [claims];
    let cohorts_for = |frames: &[Vec<u8>]| {
        let c = cohorts(&f, &tile, &x, frames);
        tile.prove_grouped_opening(
            &[&c],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .map_err(Box::new)
    };
    let p = cohorts_for(&frames).unwrap();
    let c = cohorts(&f, &tile, &x, &frames);
    assert_eq!(
        tile.verify_grouped_opening(&[&c], &p, &limits).unwrap()[0][0],
        vec![vec![0x4480; ROWS]; 2]
    );
    for at in [0, 4, 5, 6, 7, 8, 15, 16, 79, 80, p.len() - 1] {
        let mut changed = p.clone();
        changed[at] ^= 1;
        assert!(tile
            .verify_grouped_opening(&[&c], &changed, &limits)
            .is_err());
    }
    let mut invalid = p.clone();
    invalid[16..20].copy_from_slice(&0x7fffffffu32.to_le_bytes());
    assert!(tile
        .verify_grouped_opening(&[&c], &invalid, &limits)
        .is_err());
    for n in [16, 79, 80, p.len() - 1, p.len() + 1] {
        let mut changed = p.clone();
        changed.resize(n, 0);
        changed[8..16].copy_from_slice(&((n - 16) as u64).to_le_bytes());
        assert!(tile
            .verify_grouped_opening(&[&c], &changed, &limits)
            .is_err());
    }
    for mask in [0, 4, 0x8002] {
        let mut bad = frames.clone();
        bad[0][16..18].copy_from_slice(&u16::to_le_bytes(mask));
        assert!(cohorts_for(&bad).is_err());
    }
    let mut trailing = frames.clone();
    trailing[0].push(0);
    let n = trailing[0].len() - 16;
    trailing[0][8..16].copy_from_slice(&(n as u64).to_le_bytes());
    assert!(cohorts_for(&trailing).is_err());
    let small = WireLimits {
        max_obp_bytes: p.len() - 1,
        ..limits
    };
    assert!(tile.verify_grouped_opening(&[&c], &p, &small).is_err());
    let mut foreign = cohorts(&f, &tile, &x, &frames);
    foreign[0].context.request_sha512[0] ^= 1;
    assert!(tile
        .verify_grouped_opening(&[&foreign], &p, &limits)
        .is_err());
    // Changing the catalog pin changes the Fiat-Shamir context even
    // when the same group schedule still fits the altered bounds.
    let mut cat = catalog(&f);
    cat[81..85].copy_from_slice(&6u32.to_le_bytes());
    cat[85..89].copy_from_slice(&6u32.to_le_bytes());
    let altered = RegisteredTile::single(&f.registry.anchor, &sha512(&cat), &cat, &limits).unwrap();
    assert!(altered.verify_grouped_opening(&[&c], &p, &limits).is_err());
}

#[test]
fn no_free_terms_still_authenticates_the_whole_matrix() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = [vec![vec![0x3f80, 0, 0, 0, 0, 0, 0]]];
    let (frame, empty) = tile
        .retain_grouped_claims(&x[0], &[vec![1; ROWS]], &limits)
        .unwrap();
    assert_eq!(empty.coefficient_bytes(), 0);
    let frames = [frame];
    let c = cohorts(&f, &tile, &x, &frames);
    let p = tile
        .prove_grouped_opening(
            &[&c],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    let cached = tile
        .prove_retained_grouped_opening(
            &[&c],
            vec![empty],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    assert_eq!(p, cached);
    assert_eq!(
        tile.verify_grouped_opening(&[&c], &p, &limits).unwrap()[0][0][0],
        [0x3f80; ROWS]
    );
}

pub(crate) fn retained_coordinates() {
    // All five live rows have C=(1,8). The low integer can change
    // without changing the registered input, sent high sum or word.
    let f = fixture(1);
    let tile = tile(&f);
    let x = [vec![vec![0x4480, 0x3f80, 0, 0, 0, 0, 0]; 2]];
    let limits = WireLimits::default();
    let make = |low| {
        let mut d = vec![[1, 8].repeat(ROWS); 2];
        d[1][0] = low;
        tile.retain_grouped_claims(&x[0], &d, &limits).unwrap()
    };
    let (frame, correct) = make(1);
    let (same, shifted) = make(0);
    assert_eq!(frame, same);
    assert_eq!(correct.coefficient_bytes(), 2 * ROWS * 4);
    let frames = [frame];
    let c = cohorts(&f, &tile, &x, &frames);
    let prove = |data| {
        tile.prove_retained_grouped_opening(
            &[&c],
            data,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .map_err(Box::new)
    };
    let proof = prove(vec![correct]).unwrap();
    let reference = tile
        .prove_grouped_opening(
            &[&c],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    assert_eq!(proof, reference);
    tile.verify_grouped_opening(&[&c], &proof, &limits).unwrap();
    let altered = prove(vec![shifted]).unwrap();
    assert_ne!(proof, altered);
    assert!(tile
        .verify_grouped_opening(&[&c], &altered, &limits)
        .is_err());
    assert!(prove(Vec::new()).is_err());
    assert!(prove(vec![make(1).1, make(1).1]).is_err());
    let other = tile
        .retain_grouped_claims(&x[0], &[[1, 7].repeat(ROWS), [1, 7].repeat(ROWS)], &limits)
        .unwrap();
    assert_ne!(other.0, frames[0]);
    assert!(prove(vec![other.1]).is_err());
}

#[test]
fn retained_groups_follow_canonical_schedule_order_across_positions() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = [vec![
        vec![0x4480, 0x3f80, 0, 0, 0, 0, 0],
        vec![0xc300, 0x3f80, 0, 0, 0, 0, 0],
    ]];
    let full = [[1, 8].repeat(ROWS), [1, -1].repeat(ROWS)];
    let (frame, cache) = tile.retain_grouped_claims(&x[0], &full, &limits).unwrap();
    // The omitted prefix (mask 2) comes before the negative merged
    // pair (mask 1). The message must traverse them in reverse order.
    assert_eq!(frame, raw_frame([(2, 16, 5), (1, 253, 8)]));
    let frames = [frame];
    let c = cohorts(&f, &tile, &x, &frames);
    let reference = tile
        .prove_grouped_opening(
            &[&c],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    let saved = tile
        .prove_retained_grouped_opening(
            &[&c],
            vec![cache],
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    assert_eq!(saved, reference);
    let words = tile.verify_grouped_opening(&[&c], &saved, &limits).unwrap();
    assert_eq!(words[0][0], [vec![0x4480; ROWS], vec![0xc2fe; ROWS]]);
}

pub(crate) fn chunk_boundary() {
    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    let x = vec![vec![vec![0x4480, 0x3f80, 0, 0xbf80, 0, 0, 0]]; 4];
    // Exactly 1024 in every row. The wider input norm permits either
    // low digit without changing the high sum or the rounded word.
    let issue = |low: [i32; 4]| {
        x.iter()
            .zip(low)
            .map(|(input, v)| {
                let mut d = [0, 8].repeat(ROWS);
                d[0] = v;
                tile.retain_grouped_claims(input, &[d], &limits).unwrap()
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    };
    let (frames, honest) = issue([0; 4]);
    let c = cohorts(&f, &tile, &x, &frames);
    let replies = [&c[..2], &c[2..]];
    let open = |cache| {
        tile.prove_retained_grouped_opening(
            &replies,
            cache,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap()
    };
    let reference = tile
        .prove_grouped_opening(
            &replies,
            &CpuReferenceGpuBackend,
            TileSource::Materialized(&f.source),
            salts(),
            &limits,
        )
        .unwrap();
    assert_eq!(open(honest), reference);
    assert_eq!(&reference[16..80], &[0; 64]);
    let words = tile
        .verify_grouped_opening(&replies, &reference, &limits)
        .unwrap();
    assert_eq!(words, vec![vec![vec![vec![0x4480; ROWS]]; 2]; 2]);
    // Positions 0 and 2 start different chunks with two or four workers.
    // Giving both coefficient one would cancel the opposite errors.
    let (same, forged) = issue([1, 0, -1, 0]);
    assert_eq!(same, frames);
    let changed = open(forged);
    assert_ne!(&changed[16..80], &reference[16..80]);
    assert!(tile
        .verify_grouped_opening(&replies, &changed, &limits)
        .is_err());
    // SHA-512 of the serial proof with the fixed salts above.
    assert_eq!(
        sha512(&reference),
        [
            0x5e, 0xab, 0xbc, 0x0b, 0xbd, 0x5f, 0x84, 0x96, 0xe3, 0x85, 0x63, 0xd3, 0x81, 0xe3,
            0x5c, 0xeb, 0xb9, 0x8b, 0x17, 0x52, 0x04, 0x8e, 0xe5, 0x19, 0x4e, 0x31, 0x4f, 0x48,
            0xfa, 0x63, 0x6d, 0x1b, 0x97, 0xbb, 0x9a, 0x27, 0xec, 0x5e, 0x7c, 0xba, 0xf8, 0xf6,
            0x6b, 0x6f, 0xba, 0x6f, 0x7f, 0x37, 0x92, 0x99, 0xed, 0x4e, 0x89, 0x94, 0x0d, 0x40,
            0xa2, 0x85, 0x36, 0x57, 0x7e, 0xb3, 0x7f, 0x2d
        ]
    );
}

pub(crate) fn finite_zero_cut() {
    use oboro::ir::native_fp::{input_slices::GroupedDiagonals, NativeFpError};

    let f = fixture(1);
    let tile = tile(&f);
    let limits = WireLimits::default();
    for sign in [0u16, 0x8000] {
        let factor = if sign == 0 { 1 } else { -1 };
        for (magnitude, overflow) in [(0x7e80, false), (0x7f00, true)] {
            // Both columns contain +1. On the overflow case, forge
            // finite early rows so only the last row reaches ±2^128.
            let mut full = [vec![2 * factor; ROWS]];
            if overflow {
                full[0][..ROWS - 1].fill(factor);
            }
            let x = [vec![sign | magnitude, sign | magnitude, 0, 0, 0, 0, 0]];
            let plan =
                GroupedDiagonals::new(f.registry.anchor.weight_grid, &f.registry.norms, &x[0])
                    .unwrap();
            let y = plan.unverified_outputs(ROWS, plan.schedule(1).unwrap(), &full[0]);
            let frame = tile.grouped_claims(&x, &full, &limits);
            let kept = tile.retain_grouped_claims(&x, &full, &limits);
            if overflow {
                assert_eq!(y, Err(NativeFpError::Overflow));
                assert!(frame.is_err());
                assert!(kept.is_err());
            } else {
                assert_eq!(y.unwrap(), [sign | 0x7f00; ROWS]);
                let frame = frame.unwrap();
                assert_eq!(&frame[16..18], &1u16.to_le_bytes());
                assert_eq!(frame, kept.unwrap().0);
            }
        }
    }
}
