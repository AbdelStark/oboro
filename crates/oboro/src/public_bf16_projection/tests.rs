use super::*;
use oboro_core::{sha512, Ext12M31};
use oboro_pcs::{CircleFftPlan, SaltedMerkleTree512, UdrError};

#[cfg(feature = "proving")]
mod streamed;

fn level(level: u8, rows: u32, cols: u32, blowup: u32, q: usize) -> LigeritoLevelSpec {
    LigeritoLevelSpec {
        level,
        log_rows: rows,
        log_cols: cols,
        blowup_bits: blowup,
        cap_depth: 2,
        q_queries: q,
    }
}

#[test]
fn buffered_digest_equals_one_hash_of_the_bytes_across_block_boundaries() {
    for n in [0u16, 1, 2047, 2048, 2049, 5000] {
        let bytes: Vec<u8> = (0..n).flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(digest((0..n).map(|v| v.to_le_bytes())), sha512(&bytes));
        let wide = || (0..n).map(|v| [v as u8; 12]);
        assert_eq!(
            digest(wide()),
            sha512(&wide().flatten().collect::<Vec<_>>())
        );
    }
}

#[test]
fn aggregate_degree_is_charged_on_top_of_both_levels_and_the_reduction() {
    // At this Ext12 boundary only 1261 further field terms fit. The public
    // projection uses Ext16, but its budget function is field-generic.
    let levels = [level(0, 4, 2, 1, 885), level(1, 1, 1, 3, 667)];
    require_composed_recursive_budget::<Ext12M31>(&levels, 1261).unwrap();
    assert!(matches!(
        require_composed_recursive_budget::<Ext12M31>(&levels, 1262),
        Err(VerifyError::Udr(UdrError::InsufficientPolicy3Security))
    ));
}

struct Fixture {
    anchor: Bf16ProjectionAnchor,
    columns: Vec<Vec<M31>>,
    tree: SaltedMerkleTree512,
}

const X: [u16; 4] = [0x3f80, 0x3f80, 0, 0x3f80];
const W: [i8; 4] = [1, -2, 3, 4];

fn fixture() -> Fixture {
    let w = [0x3f80u16, 0xc000, 0x4040, 0x4080];
    let w_grid = Bf16DigitGrid::from_words(&w).unwrap();
    let row = W.map(|v| M31::from_i64(i64::from(v)));
    let mut encoded = vec![M31::ZERO; 8];
    CircleFftPlan::new(3)
        .unwrap()
        .forward_eval_m31(&row, &mut encoded)
        .unwrap();
    let columns: Vec<_> = encoded.into_iter().map(|word| vec![word]).collect();
    let tree = SaltedMerkleTree512::build(19, &columns, vec![[19; 64]; 8]).unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: digest(w.iter().map(|v| v.to_le_bytes())),
        weight_grid: w_grid,
        rows: 1,
        k: 4,
        low_output_bits: 0,
        levels: vec![level(0, 0, 2, 1, 1800), level(1, 1, 1, 1, 1800)],
        source_ids: vec![19, 20],
    };
    Fixture {
        anchor,
        columns,
        tree,
    }
}

#[test]
fn verifies_public_integer_projection_with_only_core_ir_and_pcs() {
    // One finite row [1,-2,3,4], with public activation [1,1,+0,1].
    // Its exact integer dot is 3. This test also runs in verifier-only builds.
    let Fixture {
        anchor,
        columns,
        tree,
    } = fixture();
    let statement = PublicBf16Projection {
        anchor: &anchor,
        activation: &X,
        output_bits: &[0x4040],
        pair_sums: &[3],
    };
    let Prepared {
        mut transcript,
        rows,
        columns: weights,
        value,
    } = statement.prepare(None).unwrap();
    assert_eq!(rows, [F::ONE]);
    assert_eq!(weights, [F::ONE, F::ONE, F::ZERO, F::ONE]);
    assert_eq!(value, F::from_i64(3));
    let proof = anchor
        .claim(&rows, &weights, value)
        .open(
            &mut transcript,
            &W.map(|v| F::from_i64(i64::from(v))),
            &tree,
            &columns,
            vec![vec![[20; 64]; 4]],
        )
        .unwrap();
    statement.verify(&proof).unwrap();
    // Signed zero leaves every contraction and rounded output unchanged, but
    // its original bits are bound as part of the serving input.
    let negative_zero = [0x3f80, 0x3f80, 0x8000, 0x3f80];
    assert!(PublicBf16Projection {
        activation: &negative_zero,
        ..statement
    }
    .verify(&proof)
    .is_err());
}

#[test]
fn anchor_codec_checks_geometry_and_complete_extent() {
    let mut limits = WireLimits::default();
    let anchor = fixture().anchor;
    let bytes = anchor.encode(&limits).unwrap();
    limits.max_obm_bytes = bytes.len();
    let decoded = Bf16ProjectionAnchor::decode(&bytes, &limits).unwrap();
    assert_eq!(decoded.encode(&limits).unwrap(), bytes);
    assert_eq!(decoded.weight_grid, anchor.weight_grid);
    assert_eq!(decoded.source_ids, anchor.source_ids);
    assert_eq!(decoded.levels, anchor.levels);
    for (offset, value) in [
        (0, 0),
        (4, 2),
        (5, 1),
        (6, 1),
        (7, 1),
        (8, 0),
        (168, 0),
        (169, 255),
    ] {
        let mut bad = bytes.clone();
        bad[offset] = value;
        assert!(Bf16ProjectionAnchor::decode(&bad, &limits).is_err());
    }
    let mut forged = bytes.clone();
    forged[144..152].fill(0xff); // oversized output count
    assert!(Bf16ProjectionAnchor::decode(&forged, &limits).is_err());
    for n in [0, 4, 15, bytes.len() - 1] {
        assert!(Bf16ProjectionAnchor::decode(&bytes[..n], &limits).is_err());
    }
    limits.max_obm_bytes -= 1;
    assert!(anchor.encode(&limits).is_err());
    assert!(Bf16ProjectionAnchor::decode(&bytes, &limits).is_err());
    let mut oversized = anchor;
    oversized.rows = 1 << 19;
    oversized.low_output_bits = 19;
    oversized.levels[0].log_cols = 21;
    assert!(oversized.encode(&WireLimits::default()).is_err());
}

#[cfg(feature = "proving")]
#[test]
fn portable_receipt_authenticates_context_and_returns_all_output_words() {
    let Fixture {
        anchor,
        columns,
        tree,
    } = fixture();
    let mut limits = WireLimits::default();
    let context = PublicProjectionContext {
        registry_sha512: [3; 64],
        request_sha512: [7; 64],
        source_slot: 17,
        output_row_offset: 2048,
    };
    let statement = PublicBf16Projection {
        anchor: &anchor,
        activation: &X,
        output_bits: &[0x4040],
        pair_sums: &[3],
    };
    let prove = |ctx: &PublicProjectionContext, limits: &WireLimits| {
        statement.prove_receipt(
            ctx,
            &oboro_cuda::CpuReferenceGpuBackend,
            &W,
            &tree,
            &columns,
            vec![vec![[20; 64]; 4]],
            limits,
        )
    };
    let receipt = prove(&context, &limits).unwrap();
    let a = Bf16ProjectionAnchor::decode(&anchor.encode(&limits).unwrap(), &limits).unwrap();
    limits.max_obp_bytes = receipt.len();
    assert_eq!(
        a.verify_receipt(&context, &X, &receipt, &limits).unwrap(),
        [0x4040]
    );
    assert_eq!(prove(&context, &limits).unwrap(), receipt);
    for ctx in [
        PublicProjectionContext {
            registry_sha512: [5; 64],
            ..context
        },
        PublicProjectionContext {
            request_sha512: [9; 64],
            ..context
        },
        PublicProjectionContext {
            source_slot: 19,
            ..context
        },
        PublicProjectionContext {
            output_row_offset: 0,
            ..context
        },
    ] {
        assert!(a.verify_receipt(&ctx, &X, &receipt, &limits).is_err());
    }
    let other = PublicProjectionContext {
        source_slot: 3,
        ..context
    };
    let fresh = prove(&other, &limits).unwrap();
    let mut splice = receipt.clone();
    splice[16..80].copy_from_slice(&fresh[16..80]);
    assert!(a.verify_receipt(&other, &X, &splice, &limits).is_err());
    let mut changed_x = X;
    changed_x[2] = 0x8000;
    assert!(a
        .verify_receipt(&context, &changed_x, &receipt, &limits)
        .is_err());
    let mut changed_anchor = a.clone();
    changed_anchor.raw_sha512[0] ^= 1;
    assert!(changed_anchor
        .verify_receipt(&context, &X, &receipt, &limits)
        .is_err());
    for i in [0, 4, 5, 6, 7, 8, 16, 80, 82, receipt.len() - 1] {
        let mut bad = receipt.clone();
        bad[i] ^= 1;
        assert!(a.verify_receipt(&context, &X, &bad, &limits).is_err());
    }
    // A truthful outer length must still contain the whole typed vectors and PCS body.
    for n in [79, 81, 85, 86, receipt.len() - 1] {
        let mut short = receipt[..n].to_vec();
        short[8..16].copy_from_slice(&((n - 16) as u64).to_le_bytes());
        assert!(a.verify_receipt(&context, &X, &short, &limits).is_err());
    }
    limits.max_obp_bytes -= 1;
    assert!(a.verify_receipt(&context, &X, &receipt, &limits).is_err());
    assert!(prove(&context, &limits).is_err());
}

#[test]
fn independently_framed_receipt_replays_in_verifier_only_builds() {
    let f = fixture();
    let limits = WireLimits::default();
    let context = PublicProjectionContext {
        registry_sha512: [5; 64],
        request_sha512: [7; 64],
        source_slot: 17,
        output_row_offset: 2048,
    };
    let encoded = f.anchor.encode(&limits).unwrap();
    let mut tag = Sha512::new();
    tag.update(b"OBORO-public-projection-registry-request-v1");
    tag.update(&context.registry_sha512);
    tag.update(&context.request_sha512);
    tag.update(&context.source_slot.to_le_bytes());
    tag.update(&context.output_row_offset.to_le_bytes());
    tag.update(&oboro_core::sha512(&encoded[16..]));
    tag.update(&oboro_core::sha512(&X.map(u16::to_le_bytes).concat()));
    let tag = tag.finalize();
    let statement = PublicBf16Projection {
        anchor: &f.anchor,
        activation: &X,
        output_bits: &[0x4040],
        pair_sums: &[3],
    };
    let Prepared {
        mut transcript,
        rows,
        columns,
        value,
    } = statement.prepare(Some(&tag)).unwrap();
    let proof = f
        .anchor
        .claim(&rows, &columns, value)
        .open(
            &mut transcript,
            &W.map(|v| F::from_i64(i64::from(v))),
            &f.tree,
            &f.columns,
            vec![vec![[20; 64]; 4]],
        )
        .unwrap();
    let pcs = proof
        .encode(
            &f.anchor.levels,
            &f.anchor.source_ids,
            SourceKind::M31,
            &limits,
        )
        .unwrap();
    let mut bytes = b"OBPR\x01\x00\x00\x00".to_vec();
    bytes.extend(((64 + 2 + 4 + pcs.len()) as u64).to_le_bytes());
    bytes.extend(tag);
    bytes.extend(0x4040u16.to_le_bytes());
    bytes.extend(3i32.to_le_bytes());
    bytes.extend(pcs);
    let decoded = Bf16ProjectionAnchor::decode(&encoded, &limits).unwrap();
    assert_eq!(
        decoded
            .verify_receipt(&context, &X, &bytes, &limits)
            .unwrap(),
        [0x4040]
    );
}
