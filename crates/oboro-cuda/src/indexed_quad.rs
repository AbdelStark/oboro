//! RFC 0023 public inputs for one indexed quadratic fold.
use oboro_core::Ext16M31 as F;

/// For each row, ranks select local entries and ids select shared multipliers.
/// The signed products are row-major with a common width within the position.
pub struct IndexedQuadPosition<'a> {
    pub ranks: &'a [u16],
    pub ids: &'a [u16],
    pub lambda: F,
    pub products: &'a [i32],
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn pack(
    alpha: &[F],
    powers: &[F],
    multipliers: &[F],
    positions: &[IndexedQuadPosition<'_>],
) -> Result<Option<Vec<u32>>, crate::CudaError> {
    const BAD: crate::CudaError = crate::CudaError::InvalidKernelShape {
        reason: "invalid indexed quadratic tables",
    };
    let stride = alpha.len();
    let rows = positions.first().ok_or(BAD)?.ranks.len();
    if !(1..=8192).contains(&rows)
        || rows.next_power_of_two() != stride
        || positions.len() > 8192
        || !(1..=15).contains(&powers.len())
    {
        return Err(BAD);
    }
    let n = stride * positions.len().next_power_of_two();
    // After the header, row weights and powers, each position records
    // [word offset, diagonal width, number of local ranks].
    let directory = 4 + 16 * (stride + powers.len());
    let start = directory + 3 * positions.len();
    let mut words = start;
    for p in positions {
        if p.ranks.len() != rows
            || !(1..=rows).contains(&p.ids.len())
            || p.products.is_empty()
            || p.products.len() > rows * powers.len()
            || p.products.len() % rows != 0
            || p.ranks.iter().any(|&rank| usize::from(rank) >= p.ids.len())
            || p.ids.iter().any(|&id| usize::from(id) >= multipliers.len())
        {
            return Err(BAD);
        }
        // At most 8192 positions of 8192 rows with 16+1+15 words per row.
        words += 16 * p.ids.len() + rows + p.products.len();
    }
    // Before the first binding the alternate table is free for one upload.
    if stride < 8 || n < 4096 || words > 16 * n {
        return Ok(None);
    }
    let mut data = crate::gemv_tc::reserved_vec(words)?;
    data.extend([
        stride as u32,
        rows as u32,
        positions.len() as u32,
        powers.len() as u32,
    ]);
    let limbs = |x: F| x.to_m31_limbs().map(|m| m.value());
    for &v in alpha.iter().chain(powers) {
        data.extend(limbs(v));
    }
    data.resize(start, 0);
    for (p, entry) in positions.iter().zip((directory..start).step_by(3)) {
        data[entry] = data.len() as u32;
        data[entry + 1] = (p.products.len() / rows) as u32;
        data[entry + 2] = p.ids.len() as u32;
        for &id in p.ids {
            data.extend(limbs(p.lambda * multipliers[usize::from(id)]));
        }
        data.extend(p.ranks.iter().copied().map(u32::from));
        data.extend(p.products.iter().map(|&x| x as u32));
    }
    debug_assert_eq!(data.len(), words);
    Ok(Some(data))
}

#[test]
fn check_local_ranks_before_declining_large_or_tiny_layouts() {
    let a = [F::ONE; 64];
    let ids = [1, 0];
    let make = |n: usize| {
        (0..n)
            .map(|p| IndexedQuadPosition {
                ranks: &[0; 64],
                ids: &ids,
                lambda: F::from_i64(2 + p as i64),
                products: &[-1; 64],
            })
            .collect::<Vec<_>>()
    };
    let scales = [F::ONE, -F::ONE];
    let encode = |v: &[IndexedQuadPosition<'_>]| pack(&a, &a[..15], &scales, v);
    let mut pos = make(64);
    assert!(encode(&pos[..1]).unwrap().is_none());
    let data = encode(&pos).unwrap().unwrap();
    let dir = 4 + 16 * (64 + 15);
    let start = dir + 3 * pos.len();
    assert_eq!(&data[dir..dir + 3], &[start as u32, 1, 2]);
    assert_eq!(data[start], oboro_core::M31_PRIME - 2);
    assert_eq!(data[start + 16], 2);
    assert_eq!(data.last(), Some(&u32::MAX));
    // With no row or position padding all fifteen diagonals and ranks
    // fill the entire scratch table before any multipliers fit.
    for p in &mut pos {
        p.products = &[1; 64 * 15];
    }
    assert!(encode(&pos).unwrap().is_none());
    pos[63].ranks = &[2; 64];
    assert!(encode(&pos).is_err());
    pos[0].ids = &[2];
    assert!(encode(&pos[..1]).is_err());
    pos[0].ids = &ids;
    pos[0].products = &[1; 63];
    assert!(encode(&pos[..1]).is_err());
}
