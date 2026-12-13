//! Small public RFC 0023 examples with real recursive openings.
use super::*;
use oboro::ir::native_fp::Bf16ProjectionContractions;
use oboro::public_bf16_projection::slices::TileSource;

pub(crate) fn batch_and_padding() {
    let limits = WireLimits::default();
    for d in [1, 3, 8] {
        let f = fixture(d);
        let tile = tile(&f);
        let x = inputs(&f);
        let weights = fixture_weights(d, 1);
        let mut products = Vec::new();
        let frames: Vec<_> = x
            .iter()
            .map(|pos| {
                let full = Bf16ProjectionContractions::from_operands(&weights, &pos[0])
                    .unwrap()
                    .diagonals()
                    .unwrap();
                let frame = tile
                    .indexed_claims(pos, std::slice::from_ref(&full), &limits)
                    .unwrap();
                assert_eq!(&frame[..8], b"OBIC\x01\0\0\0");
                products.push(full);
                frame
            })
            .collect();
        let c = cohorts(&f, &tile, &x, &frames);
        // Both axes have padding, with five live rows and three live positions.
        let batch = [&c[..2], &c[2..3]];
        let prove = |p: &[Vec<i32>]| {
            tile.prove_indexed_opening(
                &batch,
                p,
                &CpuReferenceGpuBackend,
                TileSource::Materialized(&f.source),
                salts(),
                &limits,
            )
            .map_err(Box::new)
        };
        let proof = prove(&products[..3]).unwrap();
        assert_eq!(&proof[..8], b"OBIO\x01\0\0\0");
        let verified = tile
            .verify_indexed_opening(&batch, &proof, &limits)
            .unwrap();
        assert_eq!(
            verified.into_iter().flatten().flatten().collect::<Vec<_>>(),
            f.expected[..3]
        );
        assert!(tile
            .verify_indexed_opening(&[&c[..1], &c[1..3]], &proof, &limits)
            .is_err());
        assert!(tile
            .verify_indexed_opening(&[&c[2..3], &c[..2]], &proof, &limits)
            .is_err());
        assert!(tile
            .verify_grouped_opening(&batch, &proof, &limits)
            .is_err());
        assert!(prove(&products).is_err());
        assert!(prove(&products[..2]).is_err());
        products[1].pop();
        assert!(prove(&products[..3]).is_err());
        for byte in [
            4,
            6,
            8,
            16,
            16 + 14 * 64,
            16 + 29 * 64,
            16 + 39 * 64,
            proof.len() - 1,
        ] {
            let mut bad = proof.clone();
            bad[byte] ^= 1;
            assert!(tile.verify_indexed_opening(&batch, &bad, &limits).is_err());
        }
    }
}
