//! Byte parity for the optional RFC 0023 packer, with no checkpoint.
use super::*;
use oboro_cuda::{CudaKernelBackend, IndexedClaimPosition};

fn single_rank(rows: usize, mask: u16, sums: &[i32]) -> Vec<u8> {
    let mut body = Vec::new();
    assert!(packed::write(&mut body, &vec![0; rows], 1, MAX_FRAME));
    body.extend(mask.to_le_bytes());
    assert!(packed::write(
        &mut body,
        sums,
        mask.count_ones() as usize,
        MAX_FRAME
    ));
    body
}

#[test]
#[ignore = "requires a compiled CUDA image and matching device"]
fn device_indexed_partial_blocks_and_extreme_bounds() {
    let gpu = CudaKernelBackend::open(0).unwrap();
    let pack = |bounds: &[i32], exponent, products: &[i32], n| {
        gpu.try_pack_indexed(
            n,
            &[IndexedClaimPosition {
                bounds,
                exponent,
                products,
            }],
        )
    };
    const B: i32 = 2 * 16384 * 127 * 127;
    for n in (1..=256).chain([257, 513, 8191, 8192]) {
        let v: Vec<_> = (0..n)
            .map(|i| match i % 23 {
                0 => -B,
                1 => B,
                2 => 1 << (i % 24),
                _ => i as i32 % 7 - 3,
            })
            .collect();
        let body = pack(&[B], -130, &v, n).unwrap().unwrap();
        assert_eq!(body, single_rank(n, 1, &v), "rows {n}");
    }

    // Several short positions can exceed the spent input even though
    // each fits its own slot. Keep their masks and sums in wire order.
    let values = [[0i32], [1], [-1], [B]];
    let bounds = [B];
    let small: Vec<_> = values
        .iter()
        .map(|products| IndexedClaimPosition {
            bounds: &bounds,
            exponent: -130,
            products,
        })
        .collect();
    let expected: Vec<_> = values.iter().flat_map(|v| single_rank(1, 1, v)).collect();
    assert!(expected.len() > 4 * values.len());
    assert_eq!(gpu.try_pack_indexed(1, &small).unwrap().unwrap(), expected);

    // One additional unit forces a split at the last admissible M31 span.
    for sign in [-1, 1] {
        let bounds = [1, 268_435_456, 2_097_152];
        for (low, mask) in [(268_435_455, 2), (268_435_456, 6)] {
            let row = [sign, low * sign, 2_097_152 * sign];
            let sums = if mask == 2 {
                vec![536_870_911 * sign]
            } else {
                row[1..].to_vec()
            };
            assert_eq!(
                pack(&bounds, -36, &row, 1).unwrap().unwrap(),
                single_rank(1, mask, &sums)
            );
        }
        let row = [B * sign; 15];
        assert_eq!(
            pack(&[B; 15], -266, &row, 1).unwrap().unwrap(),
            single_rank(1, 1 << 14, &[B * sign])
        );
        assert!(pack(&[1], 128, &[sign], 1).is_err());
    }
    assert!(pack(&[B], 0, &[i32::MIN], 1).is_err());

    // Tied counts order masks by value, even when mask 2 appears first.
    let mut expected = Vec::new();
    assert!(packed::write(&mut expected, &[-1, 0], 1, MAX_FRAME));
    for (mask, sum) in [(1u16, 0), (2, 8)] {
        expected.extend(mask.to_le_bytes());
        assert!(packed::write(&mut expected, &[sum], 1, MAX_FRAME));
    }
    assert_eq!(
        pack(&[2, 8], 0, &[0, 8, 0, 0], 2).unwrap().unwrap(),
        expected
    );

    // A full warp beats a singleton even when the singleton has the smaller mask.
    let mut majority = [0, 8].repeat(32);
    majority.extend([0, 0]);
    let mut labels = [0; 33];
    labels[32] = -1;
    let mut expected = Vec::new();
    assert!(packed::write(&mut expected, &labels, 1, MAX_FRAME));
    for (mask, sums) in [(2u16, &[8; 32][..]), (1, &[0][..])] {
        expected.extend(mask.to_le_bytes());
        assert!(packed::write(&mut expected, sums, 1, MAX_FRAME));
    }
    assert_eq!(pack(&[2, 8], 0, &majority, 33).unwrap().unwrap(), expected);

    // A partial Rice block with one escaped value in the last lane group.
    let v: Vec<_> = (0..32).map(|i| i % 3 - 1).chain([5]).collect();
    assert_eq!(
        pack(&[5], 0, &v, 33).unwrap().unwrap(),
        single_rank(33, 1, &v)
    );

    // Nonzero terms in successive columns force ten different cuts.
    let mut matrix = [0; 10 * 15];
    for i in 0..10 {
        matrix[15 * i + i + 1] = 1024;
    }
    for n in [8, 9] {
        assert!(pack(&[1024; 15], 0, &matrix[..n * 15], n)
            .unwrap()
            .is_some());
    }
    assert!(pack(&[1024; 15], 0, &matrix, 10).unwrap().is_none());
    // A bad row in a partial warp must override a full dictionary retry.
    let mut mixed = matrix.repeat(4);
    mixed[32 * 15] = 1025;
    assert!(pack(&[1024; 15], 0, &mixed[..33 * 15], 33).is_err());
    matrix[0] = 1025;
    assert!(pack(&[1024; 15], 0, &matrix[..9 * 15], 9).is_err());
}

#[test]
#[ignore = "requires a compiled CUDA image and matching device"]
fn device_indexed_reuses_scratch_for_maximum_frames() {
    const B: i32 = 2 * 16384 * 127 * 127;
    let gpu = CudaKernelBackend::open(0).unwrap();
    assert_eq!(gpu.enable_scratch_arena(32 << 20).unwrap(), 32 << 20);
    for value in [B, -B] {
        let products = vec![value; 8192 * 15];
        let positions: Vec<_> = (0..32)
            .map(|_| IndexedClaimPosition {
                bounds: &[B; 15],
                exponent: -266,
                products: &products,
            })
            .collect();
        let body = gpu.try_pack_indexed(8192, &positions).unwrap().unwrap();
        let expected = single_rank(8192, 1 << 14, &vec![value; 8192]);
        assert!(body == expected.repeat(32));
    }
    gpu.release_scratch_arena().unwrap();
    assert_eq!(gpu.scratch_arena_bytes(), 0);
}

#[test]
#[ignore = "requires a compiled CUDA image and matching device"]
fn device_indexed_frames_match_scalar_for_mixed_grids() {
    let gpu = CudaKernelBackend::open(0).unwrap();
    let limits = WireLimits::default();
    let mut state = 0xa420_f03d_u32;
    for w in 1..=8 {
        for exponent in [-133, -62] {
            let a = Bf16ProjectionAnchor {
                root: [0; 64],
                raw_sha512: [0; 64],
                weight_grid: Bf16DigitGrid::from_descriptor(exponent, w).unwrap(),
                rows: 513,
                k: 16,
                low_output_bits: 0,
                levels: vec![],
                source_ids: vec![],
            };
            let tile = RegisteredTile {
                anchor: &a,
                registry: [0; 64],
                pin: [0; 64],
                slot: 0,
                offset: 0,
                norms: vec![
                    PlaneNorm {
                        max: 127,
                        one: 16 * 127,
                        squared: 16 * 127 * 127
                    };
                    w
                ],
            };
            let mut x = Vec::new();
            let mut products = Vec::new();
            for d in 1..=8 {
                let v: Vec<_> = (0..a.k)
                    .map(|i| ((126 + 7 * (i % d)) << 7) as u16)
                    .collect();
                let plan = GroupedDiagonals::new(a.weight_grid, &tile.norms, &v).unwrap();
                let (bounds, _) = plan.encoding_bounds();
                assert_eq!(bounds.len(), w + d - 1);
                let mut full = Vec::new();
                for i in 0..a.rows {
                    for &b in bounds {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        full.push(match i % 11 {
                            0 => 0,
                            1 => -b,
                            2 => b,
                            _ => (state % (2 * b + 1) as u32) as i32 - b,
                        });
                    }
                }
                x.push(v);
                products.push(full);
            }
            let cpu = tile.indexed_claims(&x, &products, &limits).unwrap();
            let device = tile
                .try_indexed_claims(&gpu, &x, &products, &limits)
                .unwrap()
                .unwrap();
            assert!(device == cpu, "weight digits {w}, exponent {exponent}");
        }
    }
}
