use oboro::core::{sha512, Ext16M31, M31};
use oboro::ir::native_fp::Bf16DigitGrid;
use oboro::pcs::interlevel::{PublicRecursiveProof, PublicReduction};
use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
use oboro::public_bf16_prefix::{Bf16PrefixAnchor, PublicBf16PrefixProof};
use oboro::public_bf16_projection::Bf16ProjectionAnchor;

const WIDTH: usize = 4;
const ONE: u16 = 0x3f80;
const NEG: u16 = 0xbf80;
const EMBEDDINGS: [[u16; WIDTH]; 4] = [
    [ONE; WIDTH],
    [NEG, ONE, NEG, ONE],
    [ONE, NEG, ONE, NEG],
    [0; WIDTH],
];
const GAMMA: [u16; WIDTH] = [0x4000; WIDTH];
const EPSILON: u32 = 0x4040_0000; // 3.0
const REQUEST: [u32; 3] = [0, 2, 1];
const POSITION: usize = 2;

fn raw_digest(words: &[u16]) -> [u8; 64] {
    sha512(
        &words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn registered(
    weights: &[i8; WIDTH * WIDTH],
) -> (
    Bf16PrefixAnchor,
    SaltedMerkleTree512,
    SaltedMerkleTree512,
    Vec<Vec<M31>>,
) {
    let embeddings: Vec<_> = EMBEDDINGS
        .iter()
        .map(|w| w.iter().map(|&v| M31::new(u32::from(v))).collect())
        .collect();
    let embedding_tree = SaltedMerkleTree512::build(9, &embeddings, vec![[9; 64]; 4]).unwrap();
    let w_words: Vec<_> = weights
        .iter()
        .map(|&w| if w == 0 { 0 } else { ONE })
        .collect();
    let n = 2 * WIDTH;
    let mut columns = vec![vec![]; n];
    let fft = CircleFftPlan::new(n.ilog2()).unwrap();
    for row in weights.chunks_exact(WIDTH) {
        let coeffs: Vec<_> = row.iter().map(|&x| M31::from_i64(i64::from(x))).collect();
        let mut encoded = vec![M31::ZERO; n];
        fft.forward_eval_m31(&coeffs, &mut encoded).unwrap();
        for (c, v) in columns.iter_mut().zip(encoded) {
            c.push(v);
        }
    }
    let tree = SaltedMerkleTree512::build(20, &columns, vec![[20; 64]; n]).unwrap();
    let level = |level, log_rows, log_cols| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        blowup_bits: 1,
        cap_depth: 2,
        q_queries: 1800,
    };
    let anchor = Bf16PrefixAnchor {
        embedding_source_id: 9,
        embedding_root: embedding_tree.root(),
        vocabulary_size: 3,
        gamma_sha512: raw_digest(&GAMMA),
        epsilon_bits: EPSILON,
        query: Bf16ProjectionAnchor {
            root: tree.root(),
            raw_sha512: raw_digest(&w_words),
            weight_grid: Bf16DigitGrid::from_words(&w_words).unwrap(),
            rows: WIDTH,
            k: WIDTH,
            low_output_bits: 0,
            levels: vec![level(0, 2, 2), level(1, 1, 1)],
            source_ids: vec![20, 21],
        },
    };
    (anchor, embedding_tree, tree, columns)
}

#[test]
fn public_prefix_checks_token_opening_roles_and_all_normalization_lanes() {
    // All contractions are zero for this registered Q matrix. Its recursive
    // sumcheck messages and terminal vector are therefore known exactly. On
    // these tiny domains the deterministic 1,800 draws cover every column.
    // The test exercises the complete SDK verifier in a verifier-only build.
    let (a, embedding_tree, tree, columns) = registered(&[0; WIDTH * WIDTH]);
    let terminal_columns = vec![vec![M31::ZERO; 2 * 16]; 4];
    let terminal_tree =
        SaltedMerkleTree512::build(21, &terminal_columns, vec![[21; 64]; 4]).unwrap();
    let projection = PublicRecursiveProof {
        reductions: vec![PublicReduction {
            successor_root: terminal_tree.root(),
            predecessor_opening: tree
                .open_q44(2, &[0, 1, 2, 3, 4, 5, 6, 7], &columns)
                .unwrap(),
            rounds: vec![[Ext16M31::ZERO; 3]],
        }],
        terminal: vec![Ext16M31::ZERO; 2],
        terminal_opening: terminal_tree
            .open_q44(2, &[0, 1, 2, 3], &terminal_columns)
            .unwrap(),
    };
    let path = embedding_tree.open(1).unwrap();
    let good = PublicBf16PrefixProof {
        embedding: &EMBEDDINGS[1],
        embedding_path: &path,
        gamma: &GAMMA,
        // 2*x / sqrt(mean(x²)+3) = x for each sign in the chosen row.
        normalized: &EMBEDDINGS[1],
        pair_sums: &[0; WIDTH],
        projection: &projection,
    };
    let expected = [0; WIDTH];
    a.verify(&REQUEST, POSITION, &expected, &good).unwrap();
    assert!(a.verify(&[], 0, &expected, &good).is_err());
    assert!(a.verify(&REQUEST, REQUEST.len(), &expected, &good).is_err());
    assert!(a.verify(&REQUEST, 1, &expected, &good).is_err());
    assert!(a.verify(&[3, 1], 1, &expected, &good).is_err());
    let padded = embedding_tree.open(3).unwrap();
    let padding = PublicBf16PrefixProof {
        embedding: &EMBEDDINGS[3],
        embedding_path: &padded,
        ..good
    };
    assert!(a.verify(&[3], 0, &expected, &padding).is_err());
    let other_path = embedding_tree.open(2).unwrap();
    let other_row = PublicBf16PrefixProof {
        embedding: &EMBEDDINGS[2],
        embedding_path: &other_path,
        ..good
    };
    assert!(a.verify(&REQUEST, POSITION, &expected, &other_row).is_err());
    let failure = |proof: &PublicBf16PrefixProof<'_>| {
        a.verify(&REQUEST, POSITION, &expected, proof).unwrap_err()
    };
    let mut bad_path = path.clone();
    bad_path.siblings.pop();
    assert!(matches!(
        failure(&PublicBf16PrefixProof {
            embedding_path: &bad_path,
            ..good
        }),
        oboro::OboroError::Pcs(oboro::PcsError::Merkle(
            oboro::pcs::MerkleError::InvalidAuthPathDepth { .. }
        ))
    ));
    assert!(matches!(
        failure(&PublicBf16PrefixProof {
            embedding: &EMBEDDINGS[1][..3],
            ..good
        }),
        oboro::OboroError::Verify(oboro::VerifyError::InvalidPolicy { .. })
    ));
    assert!(matches!(
        failure(&PublicBf16PrefixProof {
            embedding: &EMBEDDINGS[0],
            ..good
        }),
        oboro::OboroError::Pcs(oboro::PcsError::Merkle(
            oboro::pcs::MerkleError::RootMismatch
        ))
    ));
    let mut wrong_gamma = GAMMA;
    wrong_gamma[3] = 0x4001;
    assert!(matches!(
        failure(&PublicBf16PrefixProof {
            gamma: &wrong_gamma,
            ..good
        }),
        oboro::OboroError::Verify(oboro::VerifyError::HeaderMismatchWithStatement)
    ));
    // A genuine separately registered identity Q matrix cannot accept this
    // independently registered zero matrix's proof even with identical shapes.
    let identity = std::array::from_fn(|i| i8::from(i / WIDTH == i % WIDTH));
    let other_query = registered(&identity).0;
    assert!(other_query
        .verify(&REQUEST, POSITION, &expected, &good)
        .is_err());
    let changed_epsilon = Bf16PrefixAnchor {
        epsilon_bits: 0x3f80_0000,
        ..a.clone()
    };
    assert!(changed_epsilon
        .verify(&REQUEST, POSITION, &expected, &good)
        .is_err());
    let changed_model = Bf16PrefixAnchor {
        embedding_root: [0; 64],
        ..a.clone()
    };
    assert!(changed_model
        .verify(&REQUEST, POSITION, &expected, &good)
        .is_err());
    let swapped_role = Bf16PrefixAnchor {
        embedding_source_id: a.query.source_ids[0],
        embedding_root: a.query.root,
        ..a
    };
    assert!(swapped_role
        .verify(&REQUEST, POSITION, &expected, &good)
        .is_err());
}

#[cfg(feature = "proving")]
#[test]
fn public_prefix_rejects_splicing_two_valid_token_projection_receipts() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16ProjectionContractions;
    use oboro::public_bf16_projection::PublicBf16Projection;

    let identity = std::array::from_fn(|i| i8::from(i / WIDTH == i % WIDTH));
    let (a, emb, tree, cols) = registered(&identity);
    let w: Vec<_> = identity
        .iter()
        .map(|&w| if w == 0 { 0 } else { ONE })
        .collect();
    let prove = |x: &[u16]| {
        let c = Bf16ProjectionContractions::from_operands(&w, x).unwrap();
        let claim = PublicBf16Projection {
            anchor: &a.query,
            activation: x,
            output_bits: &c.output_bits,
            pair_sums: &c.sums,
        };
        let proof = claim
            .prove(
                &CpuReferenceGpuBackend,
                &identity,
                &tree,
                &cols,
                vec![vec![[21; 64]; 4]],
            )
            .unwrap();
        claim.verify(&proof).unwrap();
        (c, proof)
    };
    let (left_sums, left_q) = prove(&EMBEDDINGS[1]);
    let (right_sums, right_q) = prove(&EMBEDDINGS[2]);
    assert_ne!(left_sums.output_bits, right_sums.output_bits);
    let p1 = emb.open(1).unwrap();
    let p2 = emb.open(2).unwrap();
    let left = PublicBf16PrefixProof {
        embedding: &EMBEDDINGS[1],
        embedding_path: &p1,
        gamma: &GAMMA,
        normalized: &EMBEDDINGS[1],
        pair_sums: &left_sums.sums,
        projection: &left_q,
    };
    let right = PublicBf16PrefixProof {
        embedding: &EMBEDDINGS[2],
        embedding_path: &p2,
        normalized: &EMBEDDINGS[2],
        pair_sums: &right_sums.sums,
        projection: &right_q,
        ..left
    };
    a.verify(&REQUEST, 2, &left_sums.output_bits, &left)
        .unwrap();
    a.verify(&REQUEST, 1, &right_sums.output_bits, &right)
        .unwrap();
    let wrong_prefix = PublicBf16PrefixProof {
        embedding: left.embedding,
        embedding_path: &p1,
        ..right
    };
    assert!(matches!(
        a.verify(&REQUEST, 2, &right_sums.output_bits, &wrong_prefix),
        Err(oboro::OboroError::NativeFp(
            oboro::ir::native_fp::NativeFpError::EnclosureMismatch
        ))
    ));
    let wrong_projection = PublicBf16PrefixProof {
        normalized: left.normalized,
        ..wrong_prefix
    };
    assert!(matches!(
        a.verify(&REQUEST, 2, &right_sums.output_bits, &wrong_projection),
        Err(oboro::OboroError::Verify(_))
    ));
}
