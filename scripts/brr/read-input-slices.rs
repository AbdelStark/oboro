//! Pass --selected first to read the public selector frames instead of the oracle.
//! Verifier-only differential for OBORO-RFC-0021, with no weight access.
//! Compare the words derived from public frames. No opening is verified here.
use oboro::core::{sha512, WireLimits};
use oboro::public_bf16_model::{projection_role, ModelRegistry, PROJECTION_COUNT};
use oboro::public_bf16_projection::slices::RegisteredTile;
use std::fmt::Write;
use std::fs;
use std::path::Path;

fn pin(s: &str) -> [u8; 64] {
    assert!(s.is_ascii() && s.len() == 128);
    std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
}
fn hex(bytes: &[u8]) -> String {
    let mut out = String::new();
    for x in bytes {
        write!(out, "{x:02x}").unwrap();
    }
    out
}
fn main() {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let (claims, args) = match argv.split_first() {
        Some((flag, rest)) if flag == "--selected" => (Path::new("diagonal-scope/selected"), rest),
        _ => (Path::new("diagonal-scope/replay"), argv.as_slice()),
    };
    assert_eq!(
        args.len(),
        2,
        "expected registry SHA-512 and independent catalog SHA-512"
    );
    let registry = ModelRegistry::decode(
        &fs::read("embedding-archives/prior.bin").unwrap(),
        pin(&args[0]),
    )
    .unwrap();
    let limits = WireLimits::default();
    let src = Path::new("diagonal-scope/all");
    let dst = Path::new("diagonal-scope/replay");
    let catalog = fs::read(dst.join("registry.obnx")).unwrap();
    let tiles =
        RegisteredTile::from_registry(&registry, &pin(&args[1]), &catalog, &limits).unwrap();
    assert_eq!(tiles.len(), 336);
    let mut all = tiles.iter();
    let mut hashes = Vec::new();
    let mut count = 0;
    for slot in 0..PROJECTION_COUNT {
        let anchors = registry.tiles(projection_role(slot).unwrap()).unwrap();
        let k = anchors[0].k;
        let input = fs::read(src.join(format!("{slot}.u16"))).unwrap();
        assert_eq!(input.len(), 2 * 32 * k);
        let activations: Vec<Vec<u16>> = input
            .chunks_exact(2 * k)
            .map(|p| {
                p.chunks_exact(2)
                    .map(|v| u16::from_le_bytes([v[0], v[1]]))
                    .collect()
            })
            .collect();
        let mut offset = 0;
        for anchor in anchors {
            let tile = all.next().unwrap();
            assert_eq!(
                tile.location(),
                (registry.digest(), slot as u32, offset as u32)
            );
            let name = format!("{slot:03}-{offset:06}");
            let claims = fs::read(claims.join(format!("{name}.obpx"))).unwrap();
            let original = fs::read(src.join(format!("{name}.obpr"))).unwrap();
            assert!(anchor.claims_reader(&claims, &limits).is_err());
            assert!(tile
                .unverified_outputs(&activations, &original, &limits)
                .is_err());
            let words = tile
                .unverified_outputs(&activations, &claims, &limits)
                .unwrap();
            let mut reader = anchor.claims_reader(&original, &limits).unwrap();
            assert_eq!(words.len(), 32);
            for (position, actual) in activations.iter().zip(&words) {
                let expected = anchor
                    .read_position(&mut reader, position, &limits)
                    .unwrap();
                assert_eq!(*actual, expected);
                count += expected.len();
            }
            anchor.finish_claims(reader).unwrap();
            hashes.extend(sha512(
                &words
                    .iter()
                    .flatten()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            ));
            offset += anchor.rows;
        }
    }
    assert!(all.next().is_none());
    assert_eq!(count, 48_144_384);
    println!("{} {count} {}", tiles.len(), hex(&sha512(&hashes)));
}
