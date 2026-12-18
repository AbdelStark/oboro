//! Opt-in CUDA replay of indexed, dense and multi-window quadratic folds.
#![cfg(feature = "cuda")]

use oboro_core::{Ext16M31 as F, M31};
use oboro_cuda::{
    CpuQuadSession, CudaError, CudaKernelBackend, GpuKernelBackend, QuadSession, QuadWindow,
};

fn scalar(i: usize) -> F {
    F::from_m31_limbs(core::array::from_fn(|j| {
        M31::from_u64((i as u64 + 13) * (j as u64 + 19) * 965_637_541)
    }))
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn column_evaluations_match_dense_at_session_width() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    let n = 1 << 21;
    let values: Vec<_> = (0..n)
        .map(|i| M31::from_u64((i as u64 + 1) * 747_001_757))
        .collect();
    let minus_one = vec![M31::from_i64(-1); n];
    let columns = [values.as_slice(), minus_one.as_slice()];
    let point: Vec<_> = (0..21).map(scalar).collect();
    let points = [&[F::ZERO; 21][..], point.as_slice(), &[F::ONE; 21][..]];
    let eval = || backend.evaluate_m31_columns(&columns, &points);
    let block = arena
        .reserve(initial.cap_bytes - initial.reserved_bytes)
        .unwrap();
    assert!(matches!(eval(), Err(CudaError::HbmBudgetExceeded { .. })));
    drop(block);
    let actual = eval().unwrap().expect("column evaluator");
    let eq = oboro_cuda::cpu_cc_expand_eq(&point).unwrap();
    assert_eq!(
        actual,
        [
            columns.map(|c| F::from_m31(c[0])).to_vec(),
            columns.map(|c| F::scale_dot_m31(&eq, c)).to_vec(),
            columns.map(|c| F::from_m31(c[n - 1])).to_vec(),
        ]
    );
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn lockstep_messages_terminals_and_retained_witness() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    // At 2^14 rows the first fused round has 4,096 pairs. Every
    // block must traverse four positions at the 1,024-block cap.
    for depth in [12, 14] {
        check_lockstep(&backend, depth);
    }
}

fn check_lockstep(backend: &CudaKernelBackend, depth: usize) {
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    let n = 1 << depth;
    let values: Vec<_> = (0..n * 25)
        .map(|i| match i % 4 {
            0 => M31::ZERO,
            1 => M31::from_i64(-1),
            _ => M31::from_u64(i as u64 * 747_001_757),
        })
        .collect();
    let cols: Vec<_> = values.chunks_exact(n).collect();
    let points: Vec<_> = (0..5 * depth).map(scalar).collect();
    let point = |i: usize| &points[i * depth..(i + 1) * depth];
    let a = QuadWindow {
        columns: &cols[..19],
        s: point(0),
        lut16: point(1),
        lut14: Some(point(2)),
    };
    let b = QuadWindow {
        columns: &cols[19..],
        s: point(3),
        lut16: point(4),
        lut14: None,
    };
    let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * scalar(101)))
        .take(19)
        .collect();
    let open = |ws: &[QuadWindow<'_>]| backend.quad_session(ws, &powers, scalar(102), scalar(103));
    let small: Vec<_> = cols[..19].iter().map(|c| &c[..2048]).collect();
    let short = QuadWindow {
        columns: &small,
        s: &a.s[..11],
        lut16: &a.lut16[..11],
        lut14: None,
    };
    assert!(open(&[short]).unwrap().is_none());
    assert!(open(&[a, short]).unwrap().is_none());
    assert!(open(&[a; 21]).unwrap().is_none());
    assert!(open(&[QuadWindow {
        columns: &small,
        ..a
    }])
    .is_err());
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);

    let held = open(&[a]).unwrap().unwrap();
    let usage = arena.usage();
    assert!(usage.live_bytes > initial.live_bytes);
    let block = arena
        .reserve(usage.cap_bytes - usage.reserved_bytes)
        .unwrap();
    assert!(matches!(
        open(&[a, b]),
        Err(CudaError::HbmBudgetExceeded { .. })
    ));
    drop(block);
    let mut gpu = open(&[a, b]).unwrap().expect("lockstep session");
    let mut cpu = CpuQuadSession::new(&[a, b], &powers, scalar(102), scalar(103)).unwrap();
    let live_bytes = arena.usage().live_bytes;
    assert!(live_bytes > usage.live_bytes);
    let mut r = None;
    for j in 0..depth {
        assert!(gpu.terminals(F::ONE).is_err());
        assert!(gpu
            .round(if j == 0 { Some(F::ZERO) } else { None })
            .is_err());
        assert_eq!(gpu.round(r).unwrap(), cpu.round(r).unwrap());
        r = Some(scalar(600 + j));
        assert_eq!(arena.usage().live_bytes, live_bytes);
    }
    assert!(gpu.round(r).is_err());
    assert_eq!(
        gpu.terminals(r.unwrap()).unwrap(),
        cpu.terminals(r.unwrap()).unwrap()
    );
    assert!(gpu.terminals(F::ZERO).is_err());
    let weights: Vec<_> = (710..726).map(scalar).collect();
    assert!(gpu.combine(&weights[..15]).is_err());
    assert_eq!(
        gpu.combine(&weights).unwrap(),
        cpu.combine(&weights).unwrap()
    );
    assert!(gpu.combine(&weights).is_err());
    assert_eq!(arena.usage().live_bytes, usage.live_bytes);
    drop(held);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn dense_pair_matches_both_messages_and_releases_at_terminal() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    let open = |t: &[F]| backend.quad_pair_session(t);
    for len in [0, 1, 8191] {
        assert!(open(&vec![F::ONE; len]).is_err());
    }
    assert!(open(&vec![F::ONE; 4096]).unwrap().is_none());

    // At depth 22 the first binding already exceeds the multi-window cap.
    for depth in [12, 22] {
        let n = 1 << depth;
        let mut tables: Vec<_> = (0..2 * n)
            .map(|i| match i % 17 {
                0 => F::ZERO,
                1 => -F::ONE,
                _ => scalar(i),
            })
            .collect();
        let held = arena
            .reserve(initial.cap_bytes - initial.reserved_bytes)
            .unwrap();
        assert!(matches!(
            open(&tables),
            Err(CudaError::HbmBudgetExceeded { .. })
        ));
        drop(held);

        let mut gpu = open(&tables).unwrap().unwrap();
        assert_eq!(
            arena.usage().live_bytes - initial.live_bytes,
            64 * (3 + 3 * n as u64)
        );
        assert!(gpu.terminals(F::ONE).is_err());
        assert!(gpu.combine(&[F::ONE]).is_err());
        let (left, right) = tables.split_at_mut(n);
        let mut previous = None;
        for j in 0..depth {
            let len = n >> j;
            let l = &mut left[..len];
            let r = &mut right[..len];
            assert_eq!(
                gpu.round(previous).unwrap(),
                [F::quad_round_interleaved_sum(l, r)]
            );
            let challenge = scalar(37 + j);
            F::fold_interleaved_pairs_in_place(l, challenge);
            F::fold_interleaved_pairs_in_place(r, challenge);
            previous = Some(challenge);
        }
        assert_eq!(gpu.terminals(previous.unwrap()).unwrap(), [right[0]]);
        assert_eq!(arena.usage().live_bytes, initial.live_bytes);
        assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
        assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
        assert!(gpu.terminals(F::ONE).is_err());
        assert!(gpu.combine(&[F::ONE]).is_err());
    }
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn indexed_pair_matches_ragged_signed_dense_oracle() {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    // Include a rounded prefix, a full table, and the five-reply length.
    for (count, stored) in [(51, 4096), (65, 4224), (128, 8192), (5115, 327424)] {
        check_indexed(&backend, count, stored);
    }
}

fn check_indexed(backend: &CudaKernelBackend, count: usize, stored: u64) {
    use oboro_cuda::IndexedQuadPosition;
    let arena = backend.hbm_arena();
    let initial = arena.usage();
    let (rows, stride) = (39, 64);
    let n = stride * count.next_power_of_two();
    let alpha: Vec<_> = (0..stride).map(scalar).collect();
    let powers: Vec<_> = (101..116).map(scalar).collect();
    let scales: Vec<_> = (200..204).map(scalar).collect();
    let products: Vec<Vec<i32>> = (0..count)
        .map(|p| {
            (0..rows * (1 + p % 15))
                .map(|k| match k % 5 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => -1,
                    3 => 0,
                    _ => i32::try_from(101 + k + p * 31).unwrap(),
                })
                .collect()
        })
        .collect();
    let ranks: Vec<_> = (0..rows).map(|i| (i % 3) as u16).collect();
    let pos: Vec<_> = products
        .iter()
        .enumerate()
        .map(|(p, cells)| IndexedQuadPosition {
            ranks: &ranks,
            ids: if p % 2 == 0 { &[0, 3, 1] } else { &[3, 0, 2] },
            lambda: scalar(p + 300),
            products: cells,
        })
        .collect();

    let mut left = vec![F::ZERO; n];
    let mut right = vec![F::ZERO; n];
    for (p, slot) in pos.iter().enumerate() {
        for (i, row) in slot.products.chunks_exact(1 + p % 15).enumerate() {
            let at = p * stride + i;
            let id = slot.ids[ranks[i] as usize];
            left[at] = alpha[i] * slot.lambda * scales[id as usize];
            for (&x, &power) in row.iter().zip(&powers) {
                right[at] += power * F::from_i64(i64::from(x));
            }
        }
    }
    let open = || backend.indexed_quad_session(&alpha, &powers, &scales, &pos);
    let held = arena
        .reserve(initial.cap_bytes - initial.reserved_bytes)
        .unwrap();
    assert!(matches!(open(), Err(CudaError::HbmBudgetExceeded { .. })));
    drop(held);
    let mut gpu = open().unwrap().expect("compact upload");
    assert_eq!(
        arena.usage().live_bytes - initial.live_bytes,
        192 * (1 + stored)
    );
    check_pair(&mut *gpu, &mut left, &mut right);
    assert_eq!(arena.usage().live_bytes, initial.live_bytes);
    assert_eq!(arena.usage().reserved_bytes, initial.reserved_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, initial.unconfirmed_bytes);
}

fn check_pair(gpu: &mut dyn QuadSession, left: &mut Vec<F>, right: &mut Vec<F>) {
    let mut previous = None;
    for j in 0..left.len().ilog2() as usize {
        assert_eq!(
            gpu.round(previous).unwrap(),
            [F::quad_round_interleaved_sum(left, right)]
        );
        let r = scalar(601 + j);
        for table in [&mut *left, &mut *right] {
            F::fold_interleaved_pairs_in_place(table, r);
            table.truncate(table.len() / 2);
        }
        previous = Some(r);
    }
    assert_eq!(gpu.terminals(previous.unwrap()).unwrap(), [right[0]]);
}

#[test]
#[ignore = "requires an authenticated CUDA image and a device"]
fn indexed_contractions_survive_packing_and_both_folds() {
    // The small stride needs a full scratch table for its ten folds.
    check_indexed_contractions(39, 65, 192);
    check_indexed_contractions(39, 257, 192);
    check_indexed_contractions(129, 131, 144);
    check_indexed_contractions(127, 128, 144);
    check_mask_limit(9);
    check_mask_limit(10);
}

// A single product 127 at h leaves exactly h-1 low diagonals out.
// With equal frequencies the (unsigned) mask breaks every rank tie.
fn check_mask_limit(n: usize) {
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let (rows, stride, count, k) = (180, 256, 17, 32);
    let mut weights = vec![0i8; (7 * stride + rows) * k];
    let mut lanes = vec![128u8; count * 8 * k];
    for input in lanes.chunks_exact_mut(8 * k) {
        input[0] = 129;
        input[7 * k + 1] = 129;
    }
    lanes.resize(lanes.len() + k, 1);
    let mut masks = Vec::new();
    for cut in 0..n {
        let mask = (cut..15).step_by(4).fold(0u16, |m, j| m | 1 << j);
        masks.push((mask, cut));
        let h = cut + 1;
        let (plane, col) = if h < 8 { (h, 0) } else { (h - 7, 1) };
        for i in (cut..rows).step_by(n) {
            weights[(plane * stride + i) * k + col] = 127;
        }
    }
    masks.sort_unstable();
    let mut session = backend
        .resident_indexed(&weights, 8, rows, &lanes, k, &[8; 17])
        .unwrap()
        .unwrap();
    let alpha: Vec<_> = (0..stride).map(scalar).collect();
    let z: Vec<_> = (90..105).map(scalar).collect();
    let scales: Vec<[F; 9]> = (0..count)
        .map(|p| std::array::from_fn(|r| scalar(200 + p * 9 + r)))
        .collect();
    let mut expected = vec![F::ZERO; 150 * count];
    let mut left = vec![F::ZERO; (stride * count).next_power_of_two()];
    let mut right = left.clone();
    assert!(session.pack_limit() >= 1);
    for p in 0..count {
        let mut meta = [[0u32; 10]];
        let body = session.pack(rows, &[(&[127; 15], -90)], &mut meta).unwrap();
        if n == 10 {
            assert!(body.is_none());
            session.close().unwrap();
            return;
        }
        let bytes = body.unwrap();
        assert_eq!(meta[0][0] as usize, bytes.len());
        for (r, &(mask, cut)) in masks.iter().enumerate() {
            let at = meta[0][r + 1] as usize;
            assert_eq!(&bytes[at..at + 2], &mask.to_le_bytes());
            for i in (cut..rows).step_by(n) {
                expected[(p * 10 + r) * 15 + cut + 1] += alpha[i] * F::from_i64(127);
                expected[(p * 10 + 9) * 15 + cut] += alpha[i] * F::from_i64(127 * 128);
                left[p * stride + i] = alpha[i] * scales[p][r];
                right[p * stride + i] = z[cut + 1] * F::from_i64(127);
            }
        }
    }
    assert_eq!(session.fold(&alpha, k).unwrap(), expected);
    check_pair(
        &mut *session.expand(&z, &scales).unwrap(),
        &mut left,
        &mut right,
    );
}

fn check_indexed_contractions(rows: usize, count: usize, bytes: u64) {
    use oboro_cuda::IndexedClaimPosition;
    let backend = CudaKernelBackend::open(0).expect("CUDA device");
    let arena = backend.hbm_arena();
    let before = arena.usage();
    let (stride, k) = (rows.next_power_of_two(), 32usize);
    let mut weights = vec![0i8; (stride + rows) * k];
    // Two cuts in every position. The rarer rows keep the lower digit.
    for i in 0..rows {
        if i % 3 == 0 {
            weights[i * k] = 2;
            weights[(stride + i) * k] = 1;
        } else {
            weights[(stride + i) * k] = 8;
        }
    }
    let digits: Vec<_> = (0..count).map(|p| 1 + p % 2).collect();
    let mut lanes = Vec::new();
    let mut raw = Vec::new();
    let mut expected = vec![F::ZERO; count * 10 * 3];
    let alpha: Vec<_> = (0..stride).map(scalar).collect();
    let z: Vec<_> = (90..105).map(scalar).collect();
    let scales: Vec<[F; 9]> = (0..count)
        .map(|p| std::array::from_fn(|r| scalar(200 + p * 9 + r)))
        .collect();
    let n = stride * count.next_power_of_two();
    let mut left = vec![F::ZERO; n];
    let mut right = vec![F::ZERO; n];
    for (p, &g) in digits.iter().enumerate() {
        let sign = if p % 4 < 2 { 1 } else { -1 };
        lanes.resize(lanes.len() + g * k, 128);
        let last = lanes.len() - k;
        lanes[last] = (128 + sign) as u8;
        let mut cells = vec![0; rows * (g + 1)];
        for i in 0..rows {
            let rank = usize::from(i % 3 == 0);
            let j = g - rank;
            let value = sign * if rank == 0 { 8 } else { 2 };
            cells[i * (g + 1) + j] = value;
            let digit = F::from_i64(i64::from(value));
            expected[(p * 10 + rank) * 3 + j] += alpha[i] * digit;
            left[p * stride + i] = alpha[i] * scales[p][rank];
            right[p * stride + i] = z[j] * digit;
            let mut group = digit;
            if rank == 1 {
                cells[i * (g + 1) + g] = sign;
                let top = F::from_i64(i64::from(sign));
                expected[(p * 10 + rank) * 3 + g] += alpha[i] * top;
                right[p * stride + i] += z[g] * top;
                group += F::from_i64(128) * top;
            }
            expected[(p * 10 + 9) * 3 + j] += alpha[i] * group;
        }
        raw.push(cells);
    }
    lanes.resize(lanes.len() + k, 1);
    let open = || backend.resident_indexed(&weights, 2, rows, &lanes, k, &digits);
    let held = arena
        .reserve(before.cap_bytes - before.reserved_bytes)
        .unwrap();
    assert!(open().unwrap().is_none());
    drop(held);
    let mut bad = open().unwrap().unwrap();
    assert!(bad.pack(rows, &[(&[2, 7], 0)], &mut [[0; 10]]).is_err());
    bad.close().unwrap();
    assert_eq!(arena.usage().live_bytes, before.live_bytes);

    let mut session = open().unwrap().unwrap();
    assert_eq!(
        arena.usage().live_bytes - before.live_bytes,
        192 + bytes * (stride * count).next_multiple_of(128) as u64
    );
    assert!(session.fold(&alpha, k).is_err());
    assert!(session.pack(rows, &[(&[2], 0)], &mut [[0; 10]]).is_err());
    let positions: Vec<_> = digits
        .iter()
        .zip(&raw)
        .map(|(&g, products)| IndexedClaimPosition {
            bounds: &[0, 2, 8][2 - g..],
            exponent: 0,
            products,
        })
        .collect();
    let mut concatenated = Vec::new();
    let mut directory = Vec::new();
    for frame in positions.chunks(32) {
        let descriptors: Vec<_> = frame.iter().map(|pos| (pos.bounds, pos.exponent)).collect();
        let mut layout = vec![[0; 10]; frame.len()];
        assert!(session.pack(rows, &descriptors, &mut []).is_err());
        let body = session
            .pack(rows, &descriptors, &mut layout)
            .unwrap()
            .unwrap();
        let mut rest = body;
        for (meta, position) in layout.iter().zip(frame) {
            let (encoded, tail) = rest.split_at(meta[0] as usize);
            rest = tail;
            assert!(0 < meta[1] && meta[1] < meta[2]);
            for rank in 0..2 {
                let at = meta[rank + 1] as usize;
                assert_eq!(
                    &encoded[at..at + 2],
                    &[1 << (position.bounds.len() - 1 - rank), 0]
                );
            }
            assert_eq!(meta[3..], [0; 7]);
        }
        assert!(rest.is_empty());
        concatenated.extend_from_slice(body);
        directory.extend(layout);
        assert_eq!(
            body,
            backend.try_pack_indexed(rows, frame).unwrap().unwrap()
        );
    }
    assert!(session.pack(rows, &[(&[2, 8], 0)], &mut [[0; 10]]).is_err());
    assert_eq!(session.fold(&alpha, k).unwrap(), expected);
    assert!(session.fold(&alpha, k).is_err());
    let mut gpu = session.expand(&z, &scales).unwrap();
    check_pair(&mut *gpu, &mut left, &mut right);
    assert_eq!(arena.usage().live_bytes, before.live_bytes);

    // Compare every boundary, including the last short panel. The
    // quarter scratch region may hold less than an entire tile.
    let mut panel = open().unwrap().unwrap();
    let limit = panel.pack_limit();
    assert!((32..=256).contains(&limit));
    let mut again = Vec::new();
    let mut meta = Vec::new();
    for chunk in positions.chunks(limit) {
        let descriptors: Vec<_> = chunk.iter().map(|pos| (pos.bounds, pos.exponent)).collect();
        let mut layout = vec![[0; 10]; chunk.len()];
        if meta.len() + chunk.len() == count {
            let mut short = panel
                .pack_panel(rows, &descriptors, &mut layout)
                .unwrap()
                .unwrap();
            assert!(short.remaining() > 1);
            short.read_exact(&mut [0]).unwrap();
            drop(short);
            assert!(panel.fold(&alpha, k).is_err());
        }
        let mut transfer = panel
            .pack_panel(rows, &descriptors, &mut layout)
            .unwrap()
            .unwrap();
        let size = layout.iter().map(|m| m[0] as usize).sum::<usize>();
        assert_eq!(transfer.remaining(), size);
        let mut body = vec![77; size + 1];
        assert!(transfer.read_exact(&mut body).is_err());
        assert!(body.iter().all(|&b| b == 77));
        let cut = layout[0][0] as usize;
        transfer.read_exact(&mut body[..cut]).unwrap();
        assert_eq!(transfer.remaining(), size - cut);
        transfer.read_exact(&mut body[cut..size]).unwrap();
        assert_eq!(transfer.remaining(), 0);
        assert!(transfer.read_exact(&mut body[size..]).is_err());
        assert_eq!(body[size], 77);
        again.extend_from_slice(&body[..size]);
        meta.extend(layout);
    }
    assert_eq!(again, concatenated);
    assert_eq!(meta, directory);
    assert_eq!(panel.fold(&alpha, k).unwrap(), expected);
    panel.close().unwrap();
    assert_eq!(arena.usage().live_bytes, before.live_bytes);
    assert_eq!(arena.usage().reserved_bytes, before.reserved_bytes);
    assert_eq!(arena.usage().unconfirmed_bytes, before.unconfirmed_bytes);
}
