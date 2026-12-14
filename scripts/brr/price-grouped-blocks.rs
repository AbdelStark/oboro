//! Count public claim bytes under hypothetical per-block masks. No proof is checked.
//! Run in the trusted input-slice fixtures with independent registry and norm pins.
use oboro::public_bf16_model::{projection_role, ModelRegistry, PROJECTION_COUNT};
use oboro::public_bf16_projection::{slices::RegisteredTile, Bf16ProjectionAnchor};
use oboro_core::{sha512, WireCursor, WireError as OboroError, WireLimits};
use oboro_ir::native_fp::{
    input_slices::{DiagonalGroups, GroupedDiagonals, PlaneNorm},
    Bf16DigitGrid,
};
use std::fs;

mod wire {
    pub fn invalid(reason: &'static str) -> super::OboroError {
        super::OboroError::InvalidRegimeCombination { reason }
    }
}
#[path = "../../crates/oboro/src/public_bf16_projection/packed.rs"]
mod packed;

fn pin(s: &str) -> [u8; 64] {
    assert!(s.is_ascii() && s.len() == 128);
    std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
}

fn append(
    dst: &mut Vec<u8>,
    plan: &GroupedDiagonals,
    schedule: DiagonalGroups,
    values: &[i32],
    expected: &[u16],
) {
    let start = dst.len();
    let width = schedule.mask().count_ones() as usize;
    dst.extend(schedule.mask().to_le_bytes());
    assert!(packed::write(dst, values, width, usize::MAX));
    let mut r = WireCursor::new(&dst[start..]);
    assert_eq!(plan.schedule(r.read_u16().unwrap()).unwrap(), schedule);
    let rows = expected.len();
    let decoded = packed::read(&mut r, rows, width).unwrap();
    assert_eq!(r.remaining(), 0);
    assert_eq!(decoded, values);
    assert_eq!(
        plan.unverified_outputs(rows, schedule, &decoded).unwrap(),
        expected
    );
}

#[derive(Default)]
struct Indexed {
    bytes: usize,
    indices: usize,
    masks: usize,
    peak: usize,
}

fn shared_ranks(ranks: &[usize], block: usize) -> bool {
    ranks
        .chunks(block)
        .all(|run| run.iter().all(|&rank| rank == run[0]))
}

impl Indexed {
    fn position(
        &mut self,
        plan: &GroupedDiagonals,
        cells: &[i32],
        words: &[u16],
        group_rows: usize,
        block: usize,
    ) {
        let d = cells.len() / words.len();
        let mut buckets = std::collections::BTreeMap::new();
        assert!(block == 1 || block == group_rows);
        for (i, rows) in cells.chunks(group_rows * d).enumerate() {
            let (s, claims) = plan.group(rows.len() / d, rows).unwrap();
            let (blocks, sums) = buckets.entry(s).or_insert_with(|| (Vec::new(), Vec::new()));
            // OBIC still transmits one rank per live row when block == 1.
            let start = i * group_rows / block;
            blocks.extend(start..start + (rows.len() / d).div_ceil(block));
            sums.extend(claims);
        }
        let mut groups: Vec<_> = buckets.into_iter().collect();
        // Give common masks the smallest ZigZag codes, breaking ties by mask.
        groups.sort_by_key(|(_, (blocks, _))| std::cmp::Reverse(blocks.len()));
        let mut ids = vec![0; words.len().div_ceil(block)];
        for (rank, (_, (blocks, _))) in groups.iter().enumerate() {
            let rank = rank as i32;
            for &i in blocks {
                ids[i] = (rank >> 1) ^ -(rank & 1);
            }
        }
        let mut data = Vec::new();
        assert!(packed::write(&mut data, &ids, 1, usize::MAX));
        self.indices += data.len();

        // The row count fixes the index stream. Its distinct ranks give the
        // number of masks and the exact row order and extent of each run.
        let mut r = WireCursor::new(&data);
        let decoded = packed::read(&mut r, ids.len(), 1).unwrap();
        assert_eq!(r.remaining(), 0);
        let ranks: Vec<_> = decoded
            .iter()
            .map(|&v| ((v << 1) ^ (v >> 31)) as usize)
            .collect();
        assert!(shared_ranks(&ranks, group_rows / block));
        let count = ranks.iter().max().unwrap() + 1;
        assert_eq!(count, groups.len());
        let mut members = vec![Vec::new(); count];
        for (i, rank) in ranks.into_iter().enumerate() {
            members[rank].push(i);
        }
        let mut previous = None;
        for (indices, (s, (original, sums))) in members.into_iter().zip(groups) {
            assert_eq!(indices, original);
            let order = (std::cmp::Reverse(indices.len()), s.mask());
            assert!(previous.is_none() || previous < Some(order));
            previous = Some(order);
            let mut expected = Vec::with_capacity(indices.len() * block);
            for i in indices {
                expected.extend_from_slice(&words[i * block..((i + 1) * block).min(words.len())]);
            }
            append(&mut data, plan, s, &sums, &expected);
        }
        self.bytes += data.len();
        self.masks += 2 * count;
        self.peak = self.peak.max(count);
    }
}

fn measure(a: &Bf16ProjectionAnchor, norms: &[PlaneNorm], slot: usize, offset: usize, full: bool) {
    let name = format!("{slot:03}-{offset:06}");
    let (n, act) = if full {
        (
            1023,
            format!("lanes/{}.u16", if slot == 1 { 0 } else { slot }),
        )
    } else {
        (32, format!("diagonal-scope/all/{slot}.u16"))
    };
    let raw = fs::read(act).unwrap();
    assert_eq!(raw.len(), n * 2 * a.k);
    let inputs: Vec<_> = raw
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect();
    let mut totals = [0usize; 9];
    let mut indexed: [Indexed; 4] = Default::default();
    let mut original = 0;
    let mut outputs = Vec::new();
    let mut digests = Vec::new();
    let mut grouped = Vec::new();
    let limits = WireLimits::default();
    for (idx, cohort) in inputs.chunks(32 * a.k).enumerate() {
        let path = if full {
            format!("diagonal-scope/complete/{name}/{idx:02}.obpr")
        } else {
            format!("diagonal-scope/all/{name}.obpr")
        };
        let frame = fs::read(path).unwrap();
        assert_eq!(&frame[..8], b"OBPC\x03\0\0\0");
        let mut reader = a.claims_reader(&frame, &limits).unwrap();
        let mut cur = WireCursor::new(&frame[16..]);
        original += frame.len();
        digests.extend(sha512(&frame));
        let mut bodies: [Vec<u8>; 9] = Default::default();
        for x in cohort.chunks_exact(a.k) {
            let words = a.read_position(&mut reader, x, &limits).unwrap();
            let d = a.weight_grid.len() + Bf16DigitGrid::from_words(x).unwrap().len() - 1;
            let cells = packed::read(&mut cur, a.rows, d).unwrap();
            let plan = GroupedDiagonals::new(a.weight_grid, norms, x).unwrap();
            assert_eq!(cells.len(), a.rows * d);
            assert_eq!(words.len(), a.rows);
            let (whole, pairs) = bodies.split_first_mut().unwrap();
            let (s, values) = plan.group(a.rows, &cells).unwrap();
            let width = s.mask().count_ones() as usize;
            append(whole, &plan, s, &values, &words);
            // Split the same sums at the same boundaries to isolate the codec cost.
            for (pair, m) in pairs.chunks_exact_mut(2).zip([256, 128, 64, 32]) {
                for ((raw, expected), fixed) in cells
                    .chunks(d * m)
                    .zip(words.chunks(m))
                    .zip(values.chunks(width * m))
                {
                    let (local, claims) = plan.group(expected.len(), raw).unwrap();
                    append(&mut pair[0], &plan, local, &claims, expected);
                    append(&mut pair[1], &plan, s, fixed, expected);
                }
            }
            for (counter, (group, block)) in
                indexed.iter_mut().zip([(32, 32), (8, 8), (1, 1), (32, 1)])
            {
                counter.position(&plan, &cells, &words, group, block);
            }
            outputs.extend(words.into_iter().flat_map(u16::to_le_bytes));
        }
        a.finish_claims(reader).unwrap();
        assert_eq!(cur.remaining(), 0);
        for (total, body) in totals.iter_mut().zip(&bodies) {
            *total += 16 + body.len();
        }
        // Only the whole-tile control has an existing claims frame.
        let mut obdc = b"OBDC\x01\0\0\0".to_vec();
        obdc.extend((bodies[0].len() as u64).to_le_bytes());
        obdc.extend(&bodies[0]);
        grouped.extend(sha512(&obdc));
    }
    assert_eq!(outputs.len(), 2 * n * a.rows);
    assert_eq!(
        totals[2],
        totals[0] + 2 * n * (a.rows.div_ceil(packed::BLOCK_ROWS) - 1)
    );
    print!("{slot} {offset} {} {n} {original}", a.rows);
    for value in totals {
        print!(" {value}");
    }
    for data in [digests, grouped, outputs] {
        print!(" ");
        for b in sha512(&data) {
            print!("{b:02x}");
        }
    }
    for x in indexed {
        print!(
            " {} {} {} {}",
            x.bytes + 16 * n.div_ceil(32),
            x.indices,
            x.masks,
            x.peak
        );
    }
    println!();
}

fn main() {
    let mut ranks = [1; 35];
    ranks[..32].fill(0);
    assert!(shared_ranks(&ranks, 32));
    ranks.swap(31, 32);
    assert!(!shared_ranks(&ranks, 32));
    ranks.swap(31, 32);
    ranks[34] = 0;
    assert!(!shared_ranks(&ranks, 32));
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 2);
    let registry = ModelRegistry::decode(
        &fs::read("embedding-archives/prior.bin").unwrap(),
        pin(&args[0]),
    )
    .unwrap();
    let catalog = fs::read("diagonal-scope/replay/registry.obnx").unwrap();
    let tiles =
        RegisteredTile::from_registry(&registry, &pin(&args[1]), &catalog, &WireLimits::default())
            .unwrap();
    assert_eq!(tiles.len(), 336);
    let mut tiles = tiles.into_iter();
    // The pinned OBNX body lists one norm triple per weight plane in registry order.
    let mut r = WireCursor::new(&catalog[80..]);
    println!("slot offset rows positions original whole b256 fixed256 b128 fixed128 b64 fixed64 b32 fixed32 frame_list_sha512 obdc_list_sha512 words_sha512 indexed32 ids32 masks32 peak32 indexed8 ids8 masks8 peak8 indexed1 ids1 masks1 peak1 shared32 live_ids32 live_masks32 live_peak32");
    for slot in 0..PROJECTION_COUNT {
        let mut offset = 0;
        for a in registry.tiles(projection_role(slot).unwrap()).unwrap() {
            assert_eq!(
                tiles.next().unwrap().location(),
                (registry.digest(), slot as u32, offset as u32)
            );
            let norms: Vec<_> = (0..a.weight_grid.len())
                .map(|_| PlaneNorm {
                    max: r.read_u8().unwrap(),
                    one: r.read_u32().unwrap(),
                    squared: r.read_u32().unwrap(),
                })
                .collect();
            measure(a, &norms, slot, offset, false);
            if matches!(
                (slot, offset),
                (0 | 1 | 3 | 4 | 6 | 140 | 146, 0) | (224, 122880)
            ) {
                measure(a, &norms, slot, offset, true);
            }
            offset += a.rows;
        }
    }
    assert!(tiles.next().is_none());
    assert_eq!(r.remaining(), 0);
}
