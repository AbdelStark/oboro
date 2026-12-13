//! CPU replay of the public schedules emitted by diagonal-scope --all-slices.
//! Produce diagnostic frame bodies and check the integer arithmetic against
//! the original public diagonals. This is not a verifier for arbitrary files.
use oboro_core::{check_integer_span, sha512, WireCursor, WireError as OboroError};
use oboro_ir::native_fp::{
    input_slices::{InputSlices, PlaneNorm},
    Bf16DigitGrid as Grid, Bf16ProjectionContractions as Reference,
};
use std::fmt::Write;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
mod wire {
    pub fn invalid(reason: &'static str) -> super::OboroError {
        super::OboroError::InvalidRegimeCombination { reason }
    }
}
#[path = "../../crates/oboro/src/public_bf16_projection/packed.rs"]
mod packed;

fn hex(bytes: &[u8]) -> String {
    let mut s = String::new();
    for x in bytes {
        write!(s, "{x:02x}").unwrap();
    }
    s
}
fn decode(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks_exact(2)
        .map(|a| u16::from_le_bytes([a[0], a[1]]))
        .collect()
}
fn pack(wg: Grid, words: &[u16]) -> Vec<Vec<i8>> {
    let mut planes = vec![vec![0; words.len()]; wg.len()];
    for (j, &raw) in words.iter().enumerate() {
        for (i, d) in wg.nonzero_digits(raw).unwrap() {
            planes[i][j] = d
        }
    }
    planes
}

// Independent signed-byte and unsigned-byte products. The largest
// absolute partial sum is K * 127 * 255 (K <= 16384). The caller
// checks twice this value against HALF_M31 before any accumulation.
fn add_plane<T: Copy + Into<i32>>(dst: &mut [i64], weights: &[i8], terms: &[T], scale: i64) {
    assert_eq!(weights.len(), terms.len() * dst.len());
    for (row, sum) in weights.chunks_exact(terms.len()).zip(dst) {
        let s = row
            .iter()
            .zip(terms)
            .map(|(&w, &x)| i32::from(w) * x.into())
            .fold(0i32, i32::wrapping_add);
        *sum += i64::from(s) * scale;
    }
}

fn contract(planes: &[Vec<i8>], plan: &InputSlices, rows: usize, k: usize) -> (Vec<i32>, usize) {
    assert!((1..=16_384).contains(&k));
    check_integer_span(2 * 127 * 255 * k as i128).unwrap();
    let groups = plan.groups().len();
    let mut out = vec![0; rows * groups];
    let mut products = 0;
    for (g, factors) in plan.groups().enumerate() {
        assert_eq!(factors.len(), planes.len() * k);
        let mut sums = vec![0i64; rows];
        for (weights, terms) in planes.iter().zip(factors.chunks_exact(k)) {
            if terms.iter().all(|&x| x == 0) {
                continue;
            }
            if terms.iter().all(|&x| i8::try_from(x).is_ok()) {
                let narrow: Vec<_> = terms.iter().map(|&x| x as i8).collect();
                add_plane(&mut sums, weights, &narrow, 1);
                products += 1;
            } else {
                let low: Vec<_> = terms.iter().map(|&x| x as u8).collect();
                let high: Vec<_> = terms.iter().map(|&x| (x >> 8) as i8).collect();
                if low.iter().any(|&v| v != 0) {
                    add_plane(&mut sums, weights, &low, 1);
                    products += 1;
                }
                if high.iter().any(|&v| v != 0) {
                    add_plane(&mut sums, weights, &high, 256);
                    products += 1;
                }
            }
        }
        for (o, s) in sums.into_iter().enumerate() {
            out[o * groups + g] = i32::try_from(s).unwrap();
        }
    }
    (out, products)
}

fn frame(magic: &[u8; 4], body: &[u8]) -> Vec<u8> {
    assert!(body.len() + 16 <= 32 << 20);
    let mut b = Vec::with_capacity(body.len() + 16);
    b.extend(magic);
    b.extend([1, 0, 0, 0]);
    b.extend((body.len() as u64).to_le_bytes());
    b.extend(body);
    b
}

fn main() {
    let base = Path::new("diagonal-scope/all");
    let dest = Path::new("diagonal-scope/replay");
    let mut args = std::env::args().skip(1);
    let first = args.next().unwrap().parse::<usize>().unwrap();
    let end = args.next().unwrap().parse::<usize>().unwrap();
    assert!(first < end && end <= 225);
    let schedule = fs::read_to_string(args.next().unwrap()).unwrap();
    assert!(args.next().is_none());
    let mut schedule = schedule.lines().skip(1).filter(|line| {
        let slot = line
            .split_whitespace()
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap();
        (first..end).contains(&slot)
    });
    let layout = fs::read_to_string(base.join("layout")).unwrap();
    let index = fs::read_to_string(base.join("index")).unwrap();
    let mut norm_bytes = Vec::new();
    println!("slot offset rows k dw baseline claims schedule obpx proof_message byte_products words_sha512 frame_sha512");
    for slot in first..end {
        let fields: Vec<_> = layout
            .lines()
            .nth(slot)
            .unwrap()
            .split_whitespace()
            .collect();
        let number = |i: usize| fields[i].parse::<usize>().unwrap();
        assert_eq!(number(0), slot);
        let (offset, height, k, shard) = (number(1), number(2), number(3), number(6));
        let mut f = File::open(format!("model/model-{shard:05}-of-00004.safetensors")).unwrap();
        f.seek(SeekFrom::Start(offset as u64)).unwrap();
        let mut raw = vec![0; 2 * height * k];
        f.read_exact(&mut raw).unwrap();
        assert_eq!(hex(&sha512(&raw)), fields[5]);
        let weights = decode(&raw);
        drop(raw);
        let grid = Grid::from_words(&weights).unwrap();
        let inputs = decode(&fs::read(base.join(format!("{slot}.u16"))).unwrap());
        assert_eq!(inputs.len(), 32 * k);
        let mut next = 0;
        for line in index.lines() {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields[2].parse::<usize>().unwrap() != slot {
                continue;
            }
            let start = fields[0][4..10].parse::<usize>().unwrap();
            let rows = fields[1].parse::<usize>().unwrap();
            assert_eq!(start, next);
            next += rows;
            let source = fs::read(base.join(fields[0])).unwrap();
            assert_eq!(&source[..8], b"OBPC\x03\x00\x00\x00");
            assert_eq!(
                u64::from_le_bytes(source[8..16].try_into().unwrap()),
                (source.len() - 16) as u64
            );
            let mut reference = WireCursor::new(&source[16..]);
            let weights = &weights[start * k..next * k];
            let norms = PlaneNorm::from_tile(grid, weights, k).unwrap();
            for n in &norms {
                norm_bytes.push(n.max);
                norm_bytes.extend(n.one.to_le_bytes());
                norm_bytes.extend(n.squared.to_le_bytes());
            }
            let planes = pack(grid, weights);
            let mut body = Vec::new();
            let mut output = Vec::new();
            let (mut count, mut metadata, mut products) = (0, 0, 0);
            for (p, input) in inputs.chunks_exact(k).enumerate() {
                let spec: Vec<_> = schedule.next().unwrap().split_whitespace().collect();
                assert_eq!(spec.len(), 30);
                let n = |i: usize| spec[i].parse::<usize>().unwrap();
                assert_eq!((slot, start, p, rows, k), (n(0), n(1), n(2), n(3), n(4)));
                let xg = Grid::from_words(input).unwrap();
                assert_eq!((grid.len(), xg.len()), (n(5), n(6)));
                let width = grid.len() + xg.len() - 1;
                let diag = packed::read(&mut reference, rows, width).unwrap();
                let expected = Reference::diagonal_outputs(grid, xg, k, rows, &diag).unwrap();
                let cut = u8::try_from(n(24)).unwrap();
                let groups = n(25);
                let code = spec[29].parse::<u128>().unwrap();
                assert!((1..=8).contains(&groups) && code >> (groups * 5) == 0);
                let widths: Vec<_> = (0..groups)
                    .map(|g| ((code >> (g * 5)) & 31) as u8)
                    .collect();
                let plan = InputSlices::new(grid, &norms, input, cut, &widths).unwrap();
                let (sums, byte_count) = contract(&planes, &plan, rows, k);
                assert_eq!(byte_count, n(28));
                products += byte_count * rows * k;
                body.extend([cut, groups as u8]);
                body.extend(&widths);
                metadata += 2 + groups;
                let old = body.len();
                assert!(packed::write(&mut body, &sums, groups, 32 << 20));
                let mut cur = WireCursor::new(&body[old..]);
                let decoded = packed::read(&mut cur, rows, groups).unwrap();
                assert_eq!(cur.remaining(), 0);
                assert_eq!(decoded, sums);
                let actual = plan.unverified_outputs(rows, &decoded).unwrap();
                assert_eq!(actual, expected);
                assert_eq!(body.len() - old, n(26));
                count += n(26);
                output.extend(actual.iter().flat_map(|x| x.to_le_bytes()));
            }
            assert_eq!(reference.remaining(), 0);
            assert_eq!(body.len(), count + metadata);
            let bytes = frame(b"OBPX", &body);
            fs::write(dest.join(format!("{slot:03}-{start:06}.obpx")), &bytes).unwrap();
            println!(
                "{slot} {start} {rows} {k} {} {} {count} {metadata} {} {} {products} {} {}",
                grid.len(),
                source.len(),
                bytes.len(),
                (2 * grid.len() - 1) * 64,
                hex(&sha512(&output)),
                hex(&sha512(&bytes))
            );
        }
        assert_eq!(next, height);
    }
    assert!(schedule.next().is_none());
    fs::write(
        dest.join(format!("norms-{first:03}-{end:03}.bin")),
        norm_bytes,
    )
    .unwrap();
}

#[test]
fn signed_unsigned_limbs_match_every_signed_digit_at_capacity() {
    const K: usize = 16384;
    check_integer_span(2 * 127 * 255 * K as i128).unwrap();
    let input = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
    for w in [127i8, -127] {
        let weights = vec![w; K];
        let mut out = [0i64];
        add_plane(&mut out, &weights, &vec![255u8; K], 1);
        assert_eq!(out, [i64::from(w) * 255 * K as i64]);
        for block in input.chunks_exact(K) {
            let low: Vec<_> = block.iter().map(|&v| v as u8).collect();
            let high: Vec<_> = block.iter().map(|&v| (v >> 8) as i8).collect();
            let mut out = [0i64];
            add_plane(&mut out, &weights, &low, 1);
            add_plane(&mut out, &weights, &high, 256);
            let mut direct = 0i64;
            for (j, &v) in block.iter().enumerate() {
                let mut scalar = [0i64];
                add_plane(&mut scalar, &[w], &[low[j]], 1);
                add_plane(&mut scalar, &[w], &[high[j]], 256);
                assert_eq!(scalar, [i64::from(w) * i64::from(v)]);
                direct += scalar[0];
            }
            assert_eq!(out, [direct]);
        }
    }
}
