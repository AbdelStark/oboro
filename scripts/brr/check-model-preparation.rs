//! Diagnostic in a disposable export. Read model data only and wait with all
//! raw weights and digit planes resident. Closing stdin releases an orphan.
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/sha512_pin.rs"]
mod sha512_pin;

use oboro::core::WireLimits;
use oboro::prover::{certify::Llama31Bf16Checkpoint, native_projection::Bf16ResidentSource};
use oboro::public_bf16_model::{
    projection_name, projection_role, projection_shape, ModelRegistry, MAX_REGISTRY_BYTES,
    PROJECTION_COUNT,
};
use oboro::public_bf16_projection::slices::RegisteredTile;
use public_files::read_bounded;
use sha512_pin::parse_digest;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [base, pin, catalog, first, end, shards @ ..] = &args[..] else {
        return Err("expected BASE PIN CATALOG START END SHARDS...".into());
    };
    let slots = first.parse::<usize>()?..end.parse::<usize>()?;
    assert!(!slots.is_empty() && slots.end <= PROJECTION_COUNT);
    let base = Path::new(base);
    let registry = ModelRegistry::decode(
        &read_bounded(&base.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        parse_digest(pin)?,
    )?;
    let book = read_bounded(&base.join("norms.bin"), 32 << 20)?;
    let _tiles = RegisteredTile::from_registry(
        &registry,
        &parse_digest(catalog)?,
        &book,
        &WireLimits::default(),
    )?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut weights = Vec::new();
    let mut planes = Vec::new();
    let started = Instant::now();
    for i in slots.clone() {
        let role = projection_role(i)?;
        let (rows, k) = projection_shape(role)?;
        weights.push(cp.read_bf16_words(&projection_name(role), rows * k)?);
    }
    let read = started.elapsed();
    for (i, (words, digest)) in slots.zip(&weights) {
        let mut start = 0;
        for anchor in registry.tiles(projection_role(i)?)? {
            assert_eq!(anchor.raw_sha512, *digest);
            let end = start + anchor.rows * anchor.k;
            planes.push(Bf16ResidentSource::planes(
                &words[start..end],
                anchor.k,
                anchor.weight_grid,
                &anchor.levels[0],
            )?);
            start = end;
        }
        assert_eq!(start, words.len());
    }
    let pack = started.elapsed() - read;
    let raw = weights.iter().map(|(v, _)| 2 * v.len()).sum::<usize>();
    let bytes = planes.iter().map(Vec::len).sum::<usize>();
    println!(
        "{first} {end} {} {raw} {bytes} {} {}",
        planes.len(),
        read.as_micros(),
        pack.as_micros()
    );
    std::io::stdout().flush()?;
    std::io::stdin().read_exact(&mut [0])?;
    std::hint::black_box((&weights, &planes));
    Ok(())
}
