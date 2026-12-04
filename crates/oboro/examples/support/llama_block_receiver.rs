//! Check a transferred layer-zero benchmark package against independent pins.
use super::*;
use oboro::public_bf16_model::{BlockInputs, MAX_BLOCK_INPUT_BYTES};

pub(super) fn run(args: &[String]) -> Result<()> {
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
    let names = (0..n).map(|i| i.to_string()).collect::<Vec<_>>();
    let mut entries = vec![("registry.bin", false), ("input.bin", false)];
    entries.extend(names.iter().map(|name| (name.as_str(), true)));
    check_directory(dir, &entries)?;
    let limits = WireLimits::default();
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
    let audits = registry.verify_first_block(
        &inputs,
        sha512_pin::parse_digest(expected_outputs)?,
        &mut files,
        &limits,
    )?;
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
        r#"{{"schema_version":1,"kind":"verified_public_llama31_first_block","registry_sha512":"{registry_pin}","input_sha512":"{input_pin}","residuals_sha512":"{expected_outputs}","positions":{n},"tokens":{:?},"tiles":{},"receipt_bytes":{},"residual_rows_sha512":[{rows}],"traces_sha512":[{traces}],"interactive_soundness_bits":{},"verified":true}}"#,
        inputs.tokens(),
        files.iter().map(|f| f.tiles).sum::<usize>(),
        files.iter().map(|f| f.bytes).sum::<u64>(),
        registry.first_block_interactive_bits(n)?,
    );
    Ok(())
}
