//! CPU-only timing of the fixed public selector. Read the eight
//! standalone registrations from open-input-slices and the 1,023
//! checked activation lanes from the same public fixture directory.
//! Only use trusted local files. Supply the registration directory
//! and an optional number of positions per tile on the command line.
use oboro_core::sha512;
use oboro_ir::native_fp::{
    input_slices::{InputSlices, PlaneNorm, SliceSchedule},
    Bf16DigitGrid,
};
use std::fmt::Write;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

fn main() {
    let dir = std::env::args().nth(1).unwrap();
    let n: usize = std::env::args()
        .nth(2)
        .map(|s| s.parse().unwrap())
        .unwrap_or(1023);
    assert!((1..=1023).contains(&n));
    for (slot, offset) in [
        (0, 0),
        (1, 0),
        (3, 0),
        (4, 0),
        (6, 0),
        (140, 0),
        (146, 0),
        (224, 122880),
    ] {
        let path = Path::new(&dir).join(format!("{slot:03}-{offset:06}"));
        let descriptor = fs::read(path.join("anchor.obpa")).unwrap();
        let catalog = fs::read(path.join("norms.obnx")).unwrap();
        assert_eq!(&descriptor[..8], b"OBPA\x01\0\0\0");
        assert_eq!(&catalog[..8], b"OBNX\x01\0\0\0");
        assert_eq!(sha512(&descriptor), &catalog[16..80]);
        let rows = u64::from_le_bytes(descriptor[144..152].try_into().unwrap()) as usize;
        let k = u64::from_le_bytes(descriptor[152..160].try_into().unwrap()) as usize;
        let e = i32::from_le_bytes(descriptor[164..168].try_into().unwrap());
        let d = descriptor[168] as usize;
        assert_eq!(catalog.len(), 80 + 9 * d);
        let grid = Bf16DigitGrid::from_descriptor(e, d).unwrap();
        let norms: Vec<_> = catalog[80..]
            .chunks_exact(9)
            .map(|r| PlaneNorm {
                max: r[0],
                one: u32::from_le_bytes(r[1..5].try_into().unwrap()),
                squared: u32::from_le_bytes(r[5..9].try_into().unwrap()),
            })
            .collect();
        let lane = if slot == 1 { 0 } else { slot };
        let raw = fs::read(format!("lanes/{lane}.u16")).unwrap();
        assert_eq!(raw.len(), 1023 * 2 * k);
        let words: Vec<_> = raw
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        let start = Instant::now();
        let candidates: Vec<_> = words
            .chunks_exact(k)
            .take(n)
            .map(|x| SliceSchedule::suggest(grid, &norms, black_box(x), rows).unwrap())
            .collect();
        let selection = start.elapsed().as_nanos();
        let start = Instant::now();
        for (x, c) in words.chunks_exact(k).zip(&candidates) {
            let plan = match c {
                Some(c) => InputSlices::new(grid, &norms, x, c.cut, &c.widths),
                None => InputSlices::diagonals(grid, x),
            }
            .unwrap();
            black_box(plan);
        }
        let planning = start.elapsed().as_nanos();
        let mut bytes = Vec::new();
        let mut widths = [0; 17];
        let mut cuts = [0; 41];
        for c in &candidates {
            if let Some(s) = c {
                cuts[s.cut as usize] += 1;
                bytes.extend([s.cut, s.widths.len() as u8]);
                bytes.extend(&s.widths);
                for &width in &s.widths {
                    widths[width as usize] += 1;
                }
            } else {
                bytes.extend([0, 0]);
            }
        }
        let mut digest = String::new();
        for b in sha512(&bytes) {
            write!(digest, "{b:02x}").unwrap();
        }
        println!("{{\"slot\":{slot},\"offset\":{offset},\"k\":{k},\"rows\":{rows},\"planes\":{d},\"positions\":{n},\"select_ns\":{selection},\"plan_ns\":{planning},\"widths\":{widths:?},\"cuts\":{cuts:?},\"proposal_sha512\":\"{digest}\"}}");
    }
}
