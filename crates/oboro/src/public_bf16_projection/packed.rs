//! Lossless OBPC v2 representation of the public signed diagonal matrix.
use super::{wire::invalid, OboroError};
use oboro_core::WireCursor;

const BLOCK_ROWS: usize = 128;

/// Append at most one block past the raw frame budget before choosing v1.
#[cfg(feature = "proving")]
pub(super) fn write(dst: &mut Vec<u8>, sums: &[i32], width: usize, budget: usize) -> bool {
    for block in sums.chunks(BLOCK_ROWS * width) {
        for column in 0..width {
            let mut values = [0u32; BLOCK_ROWS];
            let mut union = 0;
            let rows = block.len() / width;
            for (dst, row) in values.iter_mut().zip(block.chunks_exact(width)) {
                let n = row[column];
                *dst = ((n as u32) << 1) ^ ((n >> 31) as u32);
                union |= *dst;
            }
            let bits = u32::BITS - union.leading_zeros();
            dst.push(bits as u8);
            if bits != 0 {
                let (mut buffer, mut used) = (0u64, 0);
                for &value in &values[..rows] {
                    buffer |= u64::from(value) << used;
                    used += bits;
                    while used >= 8 {
                        dst.push(buffer as u8);
                        buffer >>= 8;
                        used -= 8;
                    }
                }
                if used > 0 {
                    dst.push(buffer as u8);
                }
            }
            if dst.len() >= budget {
                return false;
            }
        }
    }
    true
}

pub(super) fn read(
    cur: &mut WireCursor<'_>,
    rows: usize,
    width: usize,
) -> Result<Vec<i32>, OboroError> {
    // joint_layout already bounded the entire expanded frame before this allocation.
    let mut sums = vec![0; rows * width];
    for block in sums.chunks_mut(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for column in 0..width {
            let bits = usize::from(cur.read_u8()?);
            if bits > 32 {
                return Err(invalid("invalid OBPC diagonal bit width"));
            }
            if bits == 0 {
                continue;
            }
            let mut bytes = cur.read_exact((rows * bits).div_ceil(8))?.iter();
            let mask = (1u64 << bits) - 1;
            let (mut buffer, mut used, mut union) = (0u64, 0usize, 0u32);
            for row in block.chunks_exact_mut(width) {
                while used < bits {
                    buffer |= u64::from(*bytes.next().expect("checked block length")) << used;
                    used += 8;
                }
                let value = (buffer & mask) as u32;
                row[column] = ((value >> 1) as i32) ^ -((value & 1) as i32);
                union |= value;
                buffer >>= bits;
                used -= bits;
            }
            if buffer != 0 || (u32::BITS - union.leading_zeros()) as usize != bits {
                return Err(invalid("noncanonical OBPC diagonal block"));
            }
        }
    }
    Ok(sums)
}

#[cfg(all(test, feature = "proving"))]
mod tests {
    use super::*;

    #[test]
    fn exact_all_widths_and_partial_block() {
        let mut sums = Vec::new();
        for r in 0..131 {
            for bits in 0..=32 {
                let unsigned = match (bits, r % 3) {
                    (0, _) | (_, 0) => 0u32,
                    (n, 1) => 1 << (n - 1),
                    (n, _) => u32::MAX >> (32 - n),
                };
                sums.push(((unsigned >> 1) as i32) ^ -((unsigned & 1) as i32));
            }
        }
        let mut out = vec![];
        assert!(write(&mut out, &sums, 33, usize::MAX));
        let mut cursor = WireCursor::new(&out);
        assert_eq!(read(&mut cursor, 131, 33).unwrap(), sums);
        assert_eq!(cursor.remaining(), 0);
        assert!(!write(&mut vec![], &sums, 33, 1));
        for malformed in [&[33][..], &[1], &[1, 0x80], &[2, 1], &[1, 0]] {
            assert!(read(&mut WireCursor::new(malformed), 1, 1).is_err());
        }
        let mut extreme = vec![];
        assert!(write(&mut extreme, &[i32::MIN, i32::MAX], 1, usize::MAX));
        assert_eq!(extreme, [32, 255, 255, 255, 255, 254, 255, 255, 255]);
    }
}
