//! Lossless OBPC v2 representation of the public signed diagonal matrix.
use super::{wire::invalid, OboroError};
use oboro_core::WireCursor;

const BLOCK_ROWS: usize = 128;

/// Append at most one block past the raw frame budget before choosing v1.
pub(super) fn write(dst: &mut Vec<u8>, sums: &[i32], width: usize, budget: usize) -> bool {
    // One column of a block: its width byte, then at most 128 values of 32 bits.
    // The eight spare bytes take the last whole-word store of a full column.
    let mut packed = [0u8; 1 + 4 * BLOCK_ROWS + 8];
    for block in sums.chunks(BLOCK_ROWS * width) {
        let rows = block.len() / width;
        for column in 0..width {
            let mut values = [0u32; BLOCK_ROWS];
            let mut union = 0;
            for (value, row) in values.iter_mut().zip(block.chunks_exact(width)) {
                let n = row[column];
                *value = ((n as u32) << 1) ^ ((n >> 31) as u32);
                union |= *value;
            }
            let bits = u32::BITS - union.leading_zeros();
            packed[0] = bits as u8;
            // Fewer than eight bits wait between values, so each value joins them
            // in one word, and the bytes it completes are final once stored.
            let (mut pending, mut used, mut at) = (0u64, 0u32, 1usize);
            for &value in &values[..if bits == 0 { 0 } else { rows }] {
                pending |= u64::from(value) << used;
                used += bits;
                packed[at..at + 8].copy_from_slice(&pending.to_le_bytes());
                let whole = used / 8;
                at += whole as usize;
                pending >>= 8 * whole;
                used %= 8;
            }
            let end = at + usize::from(used != 0);
            dst.extend_from_slice(&packed[..end]);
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
            let payload = cur.read_exact((rows * bits).div_ceil(8))?;
            let words = payload.chunks_exact(4);
            let mut tail = [0; 4];
            tail[..words.remainder().len()].copy_from_slice(words.remainder());
            let mut words = words
                .map(|w| u32::from_le_bytes(w.try_into().expect("four-byte chunk")))
                .chain(std::iter::once(u32::from_le_bytes(tail)));
            let mask = (1u64 << bits) - 1;
            let (mut buffer, mut used, mut union) = (0u64, 0usize, 0u32);
            for row in block.chunks_exact_mut(width) {
                if used < bits {
                    buffer |= u64::from(words.next().expect("checked block length")) << used;
                    used += 32;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_bytes_match_bitwise_reference() {
        for bits in 1..=32u32 {
            let mask = u32::MAX >> (32 - bits);
            for rows in [1usize, 7, 31, 127, 128] {
                let mut expected = vec![0; 1 + (rows * bits as usize).div_ceil(8)];
                expected[0] = bits as u8;
                let mut sums = vec![];
                for row in 0..rows {
                    let value = mask & 0x9e37_79b9u32.wrapping_mul(row as u32)
                        | u32::from(row == 0) << (bits - 1);
                    sums.push(((value >> 1) as i32) ^ -((value & 1) as i32));
                    for bit in 0..bits as usize {
                        let j = row * bits as usize + bit;
                        expected[1 + j / 8] |= (((value >> bit) & 1) as u8) << (j % 8);
                    }
                }
                let mut actual = vec![];
                assert!(write(&mut actual, &sums, 1, usize::MAX));
                assert_eq!(actual, expected);
                assert_eq!(
                    read(&mut WireCursor::new(&expected), rows, 1).unwrap(),
                    sums
                );
                let last = expected.len() - 1;
                assert!(read(&mut WireCursor::new(&expected[..last]), rows, 1).is_err());
                if (rows * bits as usize) % 8 != 0 {
                    expected[last] |= 0x80;
                    assert!(read(&mut WireCursor::new(&expected), rows, 1).is_err());
                }
            }
        }
    }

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
