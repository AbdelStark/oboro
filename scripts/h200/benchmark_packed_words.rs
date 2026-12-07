//! Driver for benchmark_packed_words.py. The two codec modules come from pinned Git revisions.
use oboro_core::{WireCursor, WireError};
use std::hint::black_box;
use std::time::Instant;

type OboroError = WireError;
mod wire {
    pub fn invalid(reason: &'static str) -> super::OboroError {
        panic!("invalid benchmark fixture: {reason}")
    }
}
mod after;
mod before;

fn main() {
    let path = std::env::args_os().nth(1).expect("fixture path");
    let data = std::fs::read(path).unwrap();
    let mut cursor = WireCursor::new(&data);
    let mut input = Vec::new();
    while cursor.remaining() > 0 {
        let rows = cursor.read_u32().unwrap() as usize;
        let width = cursor.read_u32().unwrap() as usize;
        let sums = cursor
            .read_exact(4 * rows * width)
            .unwrap()
            .chunks_exact(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut packed = Vec::new();
        let mut check = Vec::new();
        assert!(before::write(&mut packed, &sums, width, usize::MAX));
        assert!(after::write(&mut check, &sums, width, usize::MAX));
        assert_eq!(packed, check);
        assert_eq!(
            before::read(&mut WireCursor::new(&packed), rows, width).unwrap(),
            sums
        );
        assert_eq!(
            after::read(&mut WireCursor::new(&packed), rows, width).unwrap(),
            sums
        );
        input.push((rows, width, sums, packed));
    }
    for new in [false, true, true, false] {
        let read = if new { after::read } else { before::read };
        let write = if new { after::write } else { before::write };
        for writing in [false, true] {
            let start = Instant::now();
            for _ in 0..20 {
                for (rows, width, sums, packed) in &input {
                    if writing {
                        let mut out = Vec::with_capacity(packed.len());
                        assert!(write(&mut out, black_box(sums), *width, usize::MAX));
                        black_box(out);
                    } else {
                        let mut cursor = WireCursor::new(black_box(packed));
                        black_box(read(&mut cursor, *rows, *width).unwrap());
                    }
                }
            }
            println!(
                "new={new} write={writing} seconds={}",
                start.elapsed().as_secs_f64()
            );
        }
    }
}
