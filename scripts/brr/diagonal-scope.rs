//! Byte-count probe on one or all layers of the public session. No new proof or wire type.
//! Compile with Rust 1.95 and the workspace oboro-core and oboro-ir rlibs.
//! The caller supplies the extracted files documented in the measurement.
use oboro_core::{check_integer_span, WireCursor, WireError as OboroError};
use oboro_ir::native_fp::{Bf16DigitGrid as Grid, Bf16ProjectionContractions as Contractions};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};

mod wire {
    pub fn invalid(reason: &'static str) -> super::OboroError {
        super::OboroError::InvalidRegimeCombination { reason }
    }
}
#[path = "../../crates/oboro/src/public_bf16_projection/packed.rs"]
mod packed;
#[path = "diagonal-slices.rs"]
mod slices;

fn words(mut file: File, offset: u64, n: usize) -> Vec<u16> {
    file.seek(SeekFrom::Start(offset)).unwrap();
    let mut bytes = vec![0; n * 2];
    file.read_exact(&mut bytes).unwrap();
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect()
}

// Independently rescale a finite BF16 word to the grid unit.
fn raw(raw: u16, grid: Grid) -> i64 {
    let magnitude = raw & 0x7fff;
    if magnitude == 0 {
        return 0;
    }
    assert!(magnitude < 0x7f80);
    let exp = i32::from(magnitude >> 7);
    let mantissa = i64::from((magnitude & 127) | (u16::from(exp != 0) << 7));
    let shift = exp.max(1) - 134 - grid.exponent();
    let n = if shift < 0 {
        assert!(-shift < 8);
        let x = mantissa >> -shift;
        assert_eq!(x << -shift, mantissa);
        x
    } else {
        assert!(shift < 55);
        mantissa << shift
    };
    if raw >> 15 == 0 {
        n
    } else {
        -n
    }
}

// Round one signed integer times 2^e. Keep the two signs of rounded zero.
fn rounded(value: i128, e: i32) -> u16 {
    if value == 0 {
        return 0;
    }
    let sign = u16::from(value < 0) << 15;
    let v = value.unsigned_abs();
    let shift = (v.ilog2() as i32 - 7).max(-133 - e);
    let mut q = if shift > 0 {
        assert!(shift < 128);
        let q = v >> shift;
        let lost = v - (q << shift);
        let half = 1u128 << (shift - 1);
        q + u128::from(lost > half || (lost == half && q & 1 == 1))
    } else {
        v << -shift
    };
    let mut exponent = e + shift + 134;
    if q == 256 {
        q >>= 1;
        exponent += 1
    }
    if q < 128 {
        assert_eq!(exponent, 1);
        return sign | q as u16;
    }
    assert!(q < 256 && exponent > 0);
    if exponent >= 255 {
        return sign | 0x7f80;
    }
    sign | ((exponent as u16) << 7) | (q as u16 & 127)
}

#[derive(Clone, Copy, Default)]
struct Norm {
    max: u64,
    one: u64,
    squared: u64,
}
impl Norm {
    fn add(&mut self, n: i8) {
        let t = u64::from(n.unsigned_abs());
        self.max = self.max.max(t);
        self.one += t;
        self.squared += t * t;
    }
    fn include(&mut self, row: &Self) {
        self.max = self.max.max(row.max);
        self.one = self.one.max(row.one);
        self.squared = self.squared.max(row.squared);
    }
    fn limit(&self, x: &Self) -> u64 {
        // Each dot is integral, so rounding the Cauchy bound down is safe.
        (self.squared * x.squared)
            .isqrt()
            .min(self.max * x.one)
            .min(x.max * self.one)
    }
}
fn norms(g: Grid, words: &[u16], k: usize) -> Vec<Norm> {
    assert_eq!(words.len() % k, 0);
    let mut bounds = vec![Norm::default(); g.len()];
    for row in words.chunks_exact(k) {
        let mut current = vec![Norm::default(); g.len()];
        for &v in row {
            let (i, a, b) = g.digit_pair(v).unwrap();
            current[i].add(a);
            if b != 0 {
                current[i + 1].add(b)
            }
        }
        for (m, t) in bounds.iter_mut().zip(&current) {
            m.include(t)
        }
    }
    bounds
}
fn limits(weights: &[Norm], x: &[Norm], k: usize) -> Vec<i32> {
    assert!((1..=16_384).contains(&k));
    let worst = 2 * k as u64 * 127 * 127;
    check_integer_span(2 * i128::from(worst)).unwrap();
    let mut bounds = vec![0u64; weights.len() + x.len() - 1];
    for (i, w) in weights.iter().enumerate() {
        for (j, a) in x.iter().enumerate() {
            bounds[i + j] += w.limit(a);
        }
    }
    bounds
        .into_iter()
        .map(|n| i32::try_from(n.min(worst)).unwrap())
        .collect()
}
fn cost(xs: &[i32], width: usize) -> usize {
    if xs.is_empty() {
        return 0;
    }
    assert!(width > 0 && xs.len() % width == 0);
    let mut out = Vec::new();
    assert!(packed::write(&mut out, xs, width, usize::MAX));
    let mut cur = WireCursor::new(&out);
    assert_eq!(packed::read(&mut cur, xs.len() / width, width).unwrap(), xs);
    assert_eq!(cur.remaining(), 0);
    out.len()
}
fn value(xs: &[i32]) -> i128 {
    xs.iter().rev().fold(0i128, |n, &x| n * 128 + i128::from(x))
}

// Exact minimum payload for contiguous groups with a fixed set of bounds.
// The same grouping is used for every output in this tile and position.
// No metadata, additional authentication or proof cost is included.
fn grouped(xs: &[i32], bounds: &[i32]) -> (usize, usize) {
    partition(xs, bounds, false)
}

// The second policy uses the public bound for the true coefficient and
// the actual absolute claim for the other side. This still checks their sum.
fn partition(xs: &[i32], bounds: &[i32], asymmetric: bool) -> (usize, usize) {
    let w = bounds.len();
    let mut dp = vec![(usize::MAX, 0); w + 1];
    dp[0] = (0, 0);
    for a in 0..w {
        for b in a + 1..=w {
            let bound = value(&bounds[a..b]);
            if check_integer_span(if asymmetric { bound } else { 2 * bound }).is_err() {
                break;
            }
            let merged: Vec<_> = xs
                .chunks_exact(w)
                .map(|row| {
                    let z = value(&row[a..b]);
                    assert!(z.abs() <= bound);
                    i32::try_from(z).unwrap()
                })
                .collect();
            let reported = merged.iter().map(|&x| i128::from(x).abs()).max().unwrap();
            if check_integer_span(bound + reported).is_err() {
                assert!(asymmetric);
                continue;
            }
            let price = dp[a].0 + cost(&merged, 1);
            if price < dp[b].0 {
                dp[b] = (price, a)
            }
        }
    }
    let mut total = vec![0i128; xs.len() / w];
    let (mut b, mut groups) = (w, 0);
    while b > 0 {
        let a = dp[b].1;
        assert!(a < b);
        for (s, row) in total.iter_mut().zip(xs.chunks_exact(w)) {
            *s += value(&row[a..b]) << (7 * a);
        }
        b = a;
        groups += 1;
    }
    assert!(total.into_iter().eq(xs.chunks_exact(w).map(value)));
    (dp[w].0, groups)
}

// Count the cost of sending one high suffix for every output plus all low
// diagonals of every ambiguous row. The independent endpoints include all
// values allowed by the integer bounds. No pass authorizes changing a claim.
fn intervals(xs: &[i32], bounds: &[i32], e: i32, expected: &[u16]) -> (usize, usize, usize) {
    let w = bounds.len();
    let mut best = (cost(xs, w), 0, 0);
    for cut in 1..w {
        let limit = value(&bounds[..cut]);
        let mut low = Vec::new();
        let mut high = Vec::new();
        for (row, &word) in xs.chunks_exact(w).zip(expected) {
            let retained = value(&row[cut..]) << (7 * cut);
            let tail = value(&row[..cut]);
            assert!(tail.abs() <= limit);
            high.extend_from_slice(&row[cut..]);
            let (a, b) = (rounded(retained - limit, e), rounded(retained + limit, e));
            if a == b {
                assert_eq!(word, a);
            } else {
                low.extend_from_slice(&row[..cut]);
                assert_eq!(word, rounded(retained + tail, e));
            }
        }
        let price = cost(&high, w - cut) + cost(&low, cut);
        if price < best.0 {
            best = (price, cut, low.len() / cut)
        }
    }
    best
}

// No low digits may be omitted if any output in this block is ambiguous.
// For a cut of c and retained sum H, all possible exact sums lie in
// [128^c H - bound, 128^c H + bound]. Enlarging c nests the intervals.
fn common_cut(xs: &[i32], bounds: &[i32], e: i32, expected: &[u16]) -> [usize; 4] {
    let w = bounds.len();
    let mut best = [0, usize::MAX, usize::MAX, usize::MAX];
    let mut retained = Vec::with_capacity(xs.len());
    for c in 0..w {
        retained.clear();
        let limit = value(&bounds[..c]);
        let mut unique = true;
        for (row, &word) in xs.chunks_exact(w).zip(expected) {
            let h = value(&row[c..]) << (7 * c);
            let tail = value(&row[..c]);
            assert!(tail.abs() <= limit);
            let (lo, hi) = (rounded(h - limit, e), rounded(h + limit, e));
            if lo != hi {
                unique = false;
                break;
            }
            assert_eq!(word, lo);
            retained.extend_from_slice(&row[c..]);
        }
        if !unique {
            break;
        }
        best[0] = c;
        best[1] = best[1].min(cost(&retained, w - c));
        best[2] = best[2].min(partition(&retained, &bounds[c..], false).0);
        best[3] = best[3].min(partition(&retained, &bounds[c..], true).0);
    }
    assert!(best[3] <= best[2] && best[2] <= best[1] && best[1] < usize::MAX);
    best
}
fn main() {
    for raw in 0..=u16::MAX {
        let abs = raw & 0x7fff;
        if abs == 0 || abs >= 0x7f80 {
            continue;
        }
        let grid = Grid::from_words(&[raw]).unwrap();
        assert_eq!(rounded(crate::raw(raw, grid) as i128, grid.exponent()), raw);
    }
    assert_eq!(rounded(-1, -134), 0x8000);
    assert_eq!(rounded(1, -134), 0);
    assert_eq!(rounded(3, -134), 2);
    assert_eq!(rounded(257, -8), 0x3f80);
    assert_eq!(rounded(259, -8), 0x3f82);
    let (full, reslice) = match std::env::args().nth(1).as_deref() {
        Some("--all") => (true, false),
        Some("--slices") => (false, true),
        Some("--all-slices") => (true, true),
        None => (false, false),
        _ => panic!("expected --all, --slices, --all-slices or no arguments"),
    };
    let (claims, lanes, plan) = if full {
        (
            "diagonal-scope/all",
            "diagonal-scope/all",
            "diagonal-scope/all",
        )
    } else {
        ("obpc-fixture", "lanes", "diagonal-scope")
    };
    let widths = fs::read(format!("{claims}/widths.u8")).unwrap();
    let index = fs::read_to_string(format!("{claims}/index")).unwrap();
    let layout = fs::read_to_string(format!("{plan}/layout")).unwrap();
    assert_eq!(widths.len(), 32 * 225);
    assert_eq!(layout.lines().count(), if full { 225 } else { 7 });
    assert_eq!(index.lines().count(), if full { 336 } else { 10 });
    let (mut output_count, mut bytes) = (0, 0);
    let extra = if full && reslice {
        " bit_cut groups_sliced bytes_sliced products_sliced byte_products schedule"
    } else if reslice {
        " bit_cut groups_sliced bytes_sliced products_sliced"
    } else {
        ""
    };
    println!("slot offset pos rows k dw dx base_exp payload safe_groups safe_bytes observed_groups observed_bytes cut ambiguous interval_bytes signed_integer_bits common_cut common_plain common_symmetric common_asymmetric block_plain block_symmetric block_asymmetric{extra}");
    for (n, line) in layout.lines().enumerate() {
        let [slot, off, height, k, act]: [usize; 5] = line
            .split_whitespace()
            .take(5)
            .map(|t| t.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert_eq!(n, slot);
        let shard = if full {
            line.split_whitespace()
                .nth(6)
                .unwrap()
                .parse::<usize>()
                .unwrap()
        } else {
            1
        };
        assert!((1..=4).contains(&shard));
        let tensor = words(
            File::open(format!("model/model-{shard:05}-of-00004.safetensors")).unwrap(),
            off as u64,
            height * k,
        );
        let wg = Grid::from_words(&tensor).unwrap();
        let activations = words(File::open(format!("{lanes}/{act}.u16")).unwrap(), 0, k * 32);
        let mut next = 0;
        for line in index.lines() {
            let mut fields = line.split_whitespace();
            let name = fields.next().unwrap();
            let rows: usize = fields.next().unwrap().parse().unwrap();
            if slot != fields.next().unwrap().parse::<usize>().unwrap() {
                continue;
            }
            let start: usize = name[4..10].parse().unwrap();
            assert_eq!(start, next);
            assert!(rows > 0 && rows % 256 == 0);
            next += rows;
            let weights = &tensor[start * k..(start + rows) * k];
            let weight_norms = norms(wg, weights, k);
            let planes = reslice.then(|| slices::planes(wg, weights));
            let wide: Vec<_> = weights.iter().map(|&x| raw(x, wg)).collect();
            let frame = fs::read(format!("{claims}/{name}")).unwrap();
            assert_eq!(&frame[..8], b"OBPC\x03\x00\x00\x00");
            assert_eq!(
                u64::from_le_bytes(frame[8..16].try_into().unwrap()) as usize,
                frame.len() - 16
            );
            let mut cur = WireCursor::new(&frame[16..]);
            let mut canonical = Vec::new();
            for (p, input) in activations.chunks_exact(k).enumerate() {
                let xg = Grid::from_words(input).unwrap();
                assert_eq!(xg.len(), widths[225 * p + slot] as usize);
                let e = wg.exponent() + xg.exponent();
                let w = wg.len() + xg.len() - 1;
                // The probe is limited to this fixture. It never substitutes
                // i128 for the arbitrary-exponent production accumulator.
                assert!(w <= 13 && wg.len() <= 8 && xg.len() <= 8);
                let bounds = limits(&weight_norms, &norms(xg, input, k), k);
                let diag = packed::read(&mut cur, rows, w).unwrap();
                let base = canonical.len();
                assert!(packed::write(&mut canonical, &diag, w, usize::MAX));
                let payload = canonical.len() - base;
                let output = Contractions::diagonal_outputs(wg, xg, k, rows, &diag).unwrap();
                let x: Vec<_> = input.iter().map(|&v| raw(v, xg)).collect();
                let mut observed = vec![0; w];
                let mut signed_bits = 0usize;
                for ((row, &word), wr) in
                    diag.chunks_exact(w).zip(&output).zip(wide.chunks_exact(k))
                {
                    for ((&z, max), &bound) in row.iter().zip(&mut observed).zip(&bounds) {
                        assert!(z.abs() <= bound);
                        *max = (*max).max(z.abs());
                    }
                    let dot: i128 = wr
                        .iter()
                        .zip(&x)
                        .map(|(&a, &b)| i128::from(a) * i128::from(b))
                        .sum();
                    assert_eq!(value(row), dot);
                    assert_eq!(rounded(dot, e), word);
                    signed_bits += 1 + (128 - dot.unsigned_abs().leading_zeros() as usize);
                }
                let (safe, groups) = grouped(&diag, &bounds);
                let (optimistic, observed_groups) = grouped(&diag, &observed);
                let (interval, cut, exceptions) = intervals(&diag, &bounds, e, &output);
                assert!(optimistic <= safe && safe <= payload && interval <= payload);
                let [common, plain, symmetric, asymmetric] = common_cut(&diag, &bounds, e, &output);
                assert!(symmetric <= safe);
                let mut blocks = [0; 3];
                for (xs, expected) in diag.chunks_exact(256 * w).zip(output.chunks_exact(256)) {
                    let local = common_cut(xs, &bounds, e, expected);
                    for i in 0..3 {
                        blocks[i] += local[i + 1];
                    }
                }
                let [b0, b1, b2] = blocks;
                assert!(b0 <= plain && b1 <= symmetric && b2 <= asymmetric);
                let sample = if let Some(ws) = &planes {
                    let (c, g, b, n, bytes, schedule) =
                        slices::measure(ws, &weight_norms, &x, &diag, w, &output, e);
                    if full {
                        format!(" {c} {g} {b} {n} {bytes} {schedule}")
                    } else {
                        format!(" {c} {g} {b} {n}")
                    }
                } else {
                    String::new()
                };
                println!("{slot} {start} {p} {rows} {k} {} {} {e} {payload} {groups} {safe} {observed_groups} {optimistic} {cut} {exceptions} {interval} {signed_bits} {common} {plain} {symmetric} {asymmetric} {b0} {b1} {b2}{sample}",wg.len(),xg.len());
                output_count += rows;
            }
            assert_eq!(cur.remaining(), 0);
            assert_eq!(canonical, &frame[16..]);
            bytes += canonical.len();
        }
        assert_eq!(next, height);
    }
    assert_eq!(output_count, if full { 48_144_384 } else { 1_376_256 });
    assert_eq!(bytes, if full { 612_938_794 } else { 19_118_643 });
}
