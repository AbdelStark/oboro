//! Check a transferred layer-zero benchmark package against independent pins.
use super::*;
use oboro::public_bf16_model::{
    BlockInputs, JointBlockFiles, JointTileBytes, SingletonReceipts, MAX_BLOCK_INPUT_BYTES,
};
use oboro::OboroError;
use std::io;
use std::path::PathBuf;

pub(super) enum Format {
    Scalar,
    Joint,
}

struct JointFiles {
    activations: PathBuf,
    activation_bytes: usize,
    frame_bytes: Vec<JointTileBytes>,
    receipts: ReceiptFiles,
}

impl SingletonReceipts for JointFiles {
    fn next_tile(&mut self, slot: u32, offset: u32) -> std::result::Result<Vec<u8>, OboroError> {
        self.receipts.next_tile(slot, offset)
    }
    fn finish(&mut self) -> std::result::Result<(), OboroError> {
        self.receipts.finish()
    }
}

impl JointBlockFiles for JointFiles {
    fn verified_frame(&mut self, bytes: JointTileBytes) {
        self.frame_bytes.push(bytes);
    }
    fn activations(
        &mut self,
        slot: u32,
        positions: usize,
        width: usize,
    ) -> std::result::Result<Vec<Vec<u16>>, OboroError> {
        let row_bytes = 2 * width;
        let size = positions * row_bytes;
        let path = self.activations.join(format!("{slot:03}.bf16"));
        let data = read_bounded(&path, size)?;
        if data.len() != size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "wrong joint activation file extent",
            )
            .into());
        }
        self.activation_bytes += size;
        Ok(data
            .chunks_exact(row_bytes)
            .map(|row| {
                row.chunks_exact(2)
                    .map(|w| u16::from_le_bytes([w[0], w[1]]))
                    .collect()
            })
            .collect())
    }
}

pub(super) fn run(args: &[String], format: Format) -> Result<()> {
    let [directory, registry_pin, input_pin, expected_outputs] = args else {
        return Err("expected PUBLIC REGISTRY_PIN INPUT_PIN EXPECTED_RESIDUALS_SHA512".into());
    };
    let dir = Path::new(directory);
    let inputs = BlockInputs::decode(
        &read_bounded(&dir.join("input.bin"), MAX_BLOCK_INPUT_BYTES)?,
        sha512_pin::parse_digest(input_pin)?,
    )?;
    let registry = ModelRegistry::decode(
        &read_bounded(&dir.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let n = inputs.tokens().len();
    let limits = WireLimits::default();
    let expected = sha512_pin::parse_digest(expected_outputs)?;
    let (kind, audits, tiles, bytes, bits, extra) = match format {
        Format::Scalar => {
            let names = (0..n).map(|i| i.to_string()).collect::<Vec<_>>();
            let mut entries = vec![("registry.bin", false), ("input.bin", false)];
            entries.extend(names.iter().map(|name| (name.as_str(), true)));
            check_directory(dir, &entries)?;
            let mut files = Vec::with_capacity(n);
            for name in names {
                let path = dir.join(name);
                check_directory(&path, &[("receipts", true)])?;
                files.push(ReceiptFiles {
                    dir: path.join("receipts"),
                    tiles: 0,
                    bytes: 0,
                    cap: limits.max_obp_bytes,
                });
            }
            let audits = registry.verify_first_block(&inputs, expected, &mut files, &limits)?;
            (
                "verified_public_llama31_first_block",
                audits,
                files.iter().map(|f| f.tiles).sum::<usize>(),
                files.iter().map(|f| f.bytes).sum::<u64>(),
                registry.first_block_interactive_bits(n)?,
                String::new(),
            )
        }
        Format::Joint => {
            check_directory(
                dir,
                &[
                    ("registry.bin", false),
                    ("input.bin", false),
                    ("activations", true),
                    ("receipts", true),
                ],
            )?;
            let names = (0..7).map(|i| format!("{i:03}.bf16")).collect::<Vec<_>>();
            let entries = names
                .iter()
                .map(|s| (s.as_str(), false))
                .collect::<Vec<_>>();
            let activations = dir.join("activations");
            check_directory(&activations, &entries)?;
            let mut files = JointFiles {
                activations,
                activation_bytes: 0,
                frame_bytes: Vec::new(),
                receipts: ReceiptFiles {
                    dir: dir.join("receipts"),
                    bytes: 0,
                    tiles: 0,
                    cap: limits.max_obp_bytes.min(32 << 20),
                },
            };
            let audits =
                registry.verify_first_block_joint(&inputs, expected, &mut files, &limits)?;
            let frames = files.frame_bytes.iter().map(|f| format!(
                r#"{{"slot":{},"offset":{},"header":16,"context":64,"served":{},"diagonals":{},"recursive_body":{},"openings":1}}"#,
                f.slot, f.row_offset, f.served, f.diagonals, f.recursive_body
            )).collect::<Vec<_>>().join(",");
            let registry_bytes = std::fs::metadata(dir.join("registry.bin"))?.len();
            let input_bytes = std::fs::metadata(dir.join("input.bin"))?.len();
            let extra = format!(
                r#","provisional_activation_bytes":{},"registry_bytes":{registry_bytes},"input_bytes":{input_bytes},"recursive_openings":{},"frame_bytes":[{frames}]"#,
                files.activation_bytes, files.receipts.tiles,
            );
            (
                "verified_public_llama31_joint_first_block",
                audits,
                files.receipts.tiles,
                files.receipts.bytes,
                registry.first_block_joint_interactive_bits(n)?,
                extra,
            )
        }
    };
    let rows = audits
        .iter()
        .map(|a| format!(r#""{}""#, hex(&a.state_sha512)))
        .collect::<Vec<_>>()
        .join(",");
    let traces = audits
        .iter()
        .map(|a| format!(r#""{}""#, hex(&a.trace_sha512)))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","registry_sha512":"{registry_pin}","input_sha512":"{input_pin}","residuals_sha512":"{expected_outputs}","positions":{n},"tokens":{:?},"tiles":{tiles},"receipt_bytes":{bytes},"residual_rows_sha512":[{rows}],"traces_sha512":[{traces}],"interactive_soundness_bits":{bits}{extra},"verified":true}}"#,
        inputs.tokens(),
    );
    Ok(())
}
