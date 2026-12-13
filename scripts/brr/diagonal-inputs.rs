//! Recover projection inputs from a pinned, independently verified public archive.
//! This is an offline measurement helper. It does not check PCS openings or
//! Merkle paths and must never be used to approve an untrusted proof.
use oboro::public_bf16_model::{
    projection_role, projection_shape, projection_slot, ModelRegistry, EPSILON_BITS,
    PROJECTION_COUNT,
};
use oboro::public_bf16_singleton::{
    CausalSequence, NormRole, ProjectionRole, SingletonShape, SingletonSource,
};
use oboro_core::{sha512, WireCursor, WireError as OboroError};
use oboro_ir::native_fp::{
    Bf16DigitGrid as Grid, Bf16ProjectionContractions as Contractions, NativeFpError,
};
use std::fmt::Write;
use std::fs;

mod wire {
    pub fn invalid(reason: &'static str) -> super::OboroError {
        super::OboroError::InvalidRegimeCombination { reason }
    }
}
#[path = "../../crates/oboro/src/public_bf16_projection/packed.rs"]
mod packed;

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn le(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Frame {
    bytes: Vec<u8>,
    at: usize,
}

struct Inputs {
    registry: ModelRegistry,
    widths: Vec<u8>,
    frames: Vec<Vec<Frame>>,
    lanes: Vec<Vec<u8>>,
    pos: usize,
    slot: usize,
}

impl SingletonSource for Inputs {
    type Error = NativeFpError;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        let row = fs::read(format!("diagonal-scope/all/emb-{}.bin", self.pos)).unwrap();
        assert_eq!(row.len(), 9348);
        assert_eq!(&row[..4], token.to_le_bytes());
        Ok(row[4..4 + 8192]
            .chunks_exact(2)
            .map(|w| u16::from_le_bytes([w[0], w[1]]))
            .collect())
    }

    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>, Self::Error> {
        Ok(self.registry.gamma(role).unwrap().to_vec())
    }

    fn project(
        &mut self,
        role: ProjectionRole,
        input: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error> {
        let slot = projection_slot(role).unwrap();
        assert_eq!(slot, self.slot);
        self.slot += 1;
        assert_eq!(projection_shape(role).unwrap(), (outputs, input.len()));
        let grid = Grid::from_words(input)?;
        assert_eq!(
            grid.len(),
            usize::from(self.widths[self.pos * PROJECTION_COUNT + slot])
        );
        self.lanes[slot].extend(le(input));
        let anchors = self.registry.tiles(role).unwrap();
        let frames = &mut self.frames[slot];
        assert_eq!(frames.len(), anchors.len());
        let mut out = Vec::with_capacity(outputs);
        for (frame, anchor) in frames.iter_mut().zip(anchors) {
            assert_eq!(anchor.k, input.len());
            let w = anchor.weight_grid.len() + grid.len() - 1;
            let mut cursor = WireCursor::new(&frame.bytes[frame.at..]);
            let sums = packed::read(&mut cursor, anchor.rows, w).unwrap();
            let end = frame.bytes.len() - cursor.remaining();
            let mut canonical = Vec::new();
            assert!(packed::write(&mut canonical, &sums, w, usize::MAX));
            assert_eq!(canonical, &frame.bytes[frame.at..end]);
            frame.at = end;
            out.extend(Contractions::diagonal_outputs(
                anchor.weight_grid,
                grid,
                anchor.k,
                anchor.rows,
                &sums,
            )?);
        }
        assert_eq!(out.len(), outputs);
        Ok(out)
    }
}

fn main() {
    let prior = fs::read("embedding-archives/prior.bin").unwrap();
    let digest = sha512(&prior);
    assert_eq!(
        std::env::args().nth(1).expect("registry SHA-512"),
        hex(&digest)
    );
    let registry = ModelRegistry::decode(&prior, digest).unwrap();
    let mut frames = Vec::new();
    let mut index = String::new();
    let layout = fs::read_to_string("diagonal-scope/all/layout").unwrap();
    assert_eq!(layout.lines().count(), PROJECTION_COUNT);
    for (slot, line) in layout.lines().enumerate() {
        let fields: Vec<_> = line.split_whitespace().collect();
        assert_eq!(fields[0].parse::<usize>().unwrap(), slot);
        let role = projection_role(slot).unwrap();
        let (height, k) = projection_shape(role).unwrap();
        assert_eq!(fields[2].parse::<usize>().unwrap(), height);
        assert_eq!(fields[3].parse::<usize>().unwrap(), k);
        let mut offset = 0;
        let mut group = Vec::new();
        for anchor in registry.tiles(role).unwrap() {
            assert_eq!(hex(&anchor.raw_sha512), fields[5]);
            let name = format!("{slot:03}-{offset:06}.obpr");
            writeln!(index, "{name} {} {slot}", anchor.rows).unwrap();
            let bytes = fs::read(format!("diagonal-scope/all/{name}")).unwrap();
            assert_eq!(&bytes[..8], b"OBPC\x03\x00\x00\x00");
            assert_eq!(
                u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
                (bytes.len() - 16) as u64
            );
            group.push(Frame { bytes, at: 16 });
            offset += anchor.rows;
        }
        assert_eq!(offset, height);
        frames.push(group);
    }
    assert_eq!(index.lines().count(), 336);
    let widths = fs::read("diagonal-scope/all/widths.u8").unwrap();
    assert_eq!(widths.len(), 32 * PROJECTION_COUNT);
    let mut source = Inputs {
        registry,
        frames,
        widths,
        pos: 0,
        slot: 0,
        lanes: vec![Vec::new(); PROJECTION_COUNT],
    };
    let shape = SingletonShape::from_blueprint(&oboro::llama3_1_8b()).unwrap();
    let mut graph = CausalSequence::new(&shape, EPSILON_BITS).unwrap();
    let reference = fs::read_to_string("diagonal-scope/all/expected").unwrap();
    let mut results = reference.lines();
    for p in 0..32 {
        source.pos = p;
        source.slot = 0;
        let expected = results.next().unwrap();
        let token = expected
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u32>()
            .unwrap();
        let result = graph.append(token, &mut source).unwrap();
        assert_eq!(source.slot, PROJECTION_COUNT);
        assert_eq!(result.logits.len(), shape.vocabulary_size);
        assert_eq!(
            expected,
            format!(
                "{p} {token} {} {}",
                result.token_id,
                hex(&sha512(&le(&result.logits)))
            )
        );
        assert_eq!(result.blocks.len(), shape.layers);
        for block in result.blocks {
            assert_eq!(
                results.next().unwrap(),
                format!(
                    "{} {} {}",
                    block.layer,
                    hex(&block.state_sha512),
                    hex(&block.trace_sha512)
                )
            );
        }
    }
    assert!(results.next().is_none());
    for frame in source.frames.iter().flatten() {
        assert_eq!(frame.at, frame.bytes.len());
    }
    for slot in [0, 3, 4, 6, 140, 146, 224] {
        let capture = fs::read(format!("lanes/{slot}.u16")).unwrap();
        assert!(capture.starts_with(&source.lanes[slot]));
    }
    for (slot, lane) in source.lanes.iter().enumerate() {
        fs::write(format!("diagonal-scope/all/{slot}.u16"), lane).unwrap();
    }
    fs::write("diagonal-scope/all/index", index).unwrap();
    println!("225 authenticated weight identities, 336 frames, 32 positions, 1,024 block pairs, 7 captured input prefixes matched");
}
