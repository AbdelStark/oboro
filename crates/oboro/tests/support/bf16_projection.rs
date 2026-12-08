use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::Bf16ProjectionContractions;
use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicBf16Projection};
use oboro::{core::sha512, M31};

#[test]
fn altered_projection_and_compensating_digit_transfers_are_rejected() {
    const ROWS: usize = 7;
    const K: usize = 6;
    let input = [0x3f81, 0x3a80, 0xbf80, 0x4000, 0x3f02, 0x3300];
    let words: Vec<u16> = (0..ROWS * K).map(|p| input[(p + p / K) % K]).collect();
    let c = Bf16ProjectionContractions::from_operands(&words, &input).unwrap();
    let dw = c.weight_grid.len();
    let dx = c.input_grid.len();
    assert!(dw >= 2 && dx >= 2);

    let input_stride = K.next_power_of_two();
    let plane_size = ROWS.next_power_of_two() * input_stride;
    let width = 2 * input_stride;
    let n = 2 * width;
    let mut packed = vec![0i8; plane_size * dw.next_power_of_two()];
    let mut digits = vec![0; dw];
    for (j, &word) in words.iter().enumerate() {
        c.weight_grid.digits(word, &mut digits).unwrap();
        for (i, &digit) in digits.iter().enumerate() {
            packed[i * plane_size + (j / K) * input_stride + (j % K)] = digit;
        }
    }
    let plan = CircleFftPlan::new(n.ilog2()).unwrap();
    let mut columns = vec![vec![]; n];
    for row in packed.chunks_exact(width) {
        let w: Vec<_> = row.iter().map(|&x| M31::from_i64(i64::from(x))).collect();
        let mut encoded = vec![M31::ZERO; n];
        plan.forward_eval_m31(&w, &mut encoded).unwrap();
        for (column, v) in columns.iter_mut().zip(encoded) {
            column.push(v);
        }
    }
    let tree = SaltedMerkleTree512::build(31, &columns, vec![[31; 64]; n]).unwrap();
    let level = |level, lr, lc| LigeritoLevelSpec {
        level,
        log_rows: lr,
        log_cols: lc,
        blowup_bits: 1,
        cap_depth: 2,
        q_queries: 1800,
    };
    let anchor = Bf16ProjectionAnchor {
        root: tree.root(),
        raw_sha512: sha512(
            &words
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        weight_grid: c.weight_grid,
        rows: ROWS,
        k: K,
        low_output_bits: 1,
        levels: vec![level(0, columns[0].len().ilog2(), 4), level(1, 2, 2)],
        source_ids: vec![31, 32],
    };
    let statement = PublicBf16Projection {
        anchor: &anchor,
        activation: &input,
        output_bits: &c.output_bits,
        pair_sums: &c.sums,
    };
    let proof = statement
        .prove(
            &CpuReferenceGpuBackend,
            &packed,
            &tree,
            &columns,
            vec![vec![[32; 64]; 8]],
        )
        .unwrap();
    statement.verify(&proof).unwrap();

    let mut shifted = c.sums.clone();
    shifted[1] += 1;
    shifted[dx] -= 1;
    // Both positions have the same dyadic weight. Every rounded output is intact.
    Bf16ProjectionContractions::verify_outputs(
        c.weight_grid,
        c.input_grid,
        K,
        ROWS,
        &shifted,
        &c.output_bits,
    )
    .unwrap();
    let shifted_claim = PublicBf16Projection {
        pair_sums: &shifted,
        ..statement
    };
    assert!(shifted_claim.verify(&proof).is_err());
    // Replay alone could reject solely because the transcript prefix changed.
    // Reproving under the new prefix opens the same weights, so only the
    // verifier's reduction of the shifted digit pairs can refuse it.
    let reproved = shifted_claim
        .prove(
            &CpuReferenceGpuBackend,
            &packed,
            &tree,
            &columns,
            vec![vec![[32; 64]; 8]],
        )
        .unwrap();
    assert!(shifted_claim.verify(&reproved).is_err());
    let mut swapped_input = input;
    swapped_input.swap(0, 1);
    assert!(PublicBf16Projection {
        activation: &swapped_input,
        ..statement
    }
    .verify(&proof)
    .is_err());
    let mut wrong_bits = c.output_bits.clone();
    wrong_bits[3] ^= 1;
    assert!(PublicBf16Projection {
        output_bits: &wrong_bits,
        ..statement
    }
    .verify(&proof)
    .is_err());
    // A genuine receipt for this row set must fail in other requests, registry
    // versions and source slots, even where all matrix dimensions coincide.
    use oboro::core::WireLimits;
    use oboro::public_bf16_projection::PublicProjectionContext;
    let limits = WireLimits::default();
    let encoded_anchor = anchor.encode(&limits).unwrap();
    let registered = Bf16ProjectionAnchor::decode(&encoded_anchor, &limits).unwrap();
    let context = PublicProjectionContext {
        registry_sha512: sha512(&encoded_anchor),
        request_sha512: [2; 64],
        source_slot: 3,
        output_row_offset: 4,
    };
    let receipt = statement
        .prove_receipt(
            &context,
            &CpuReferenceGpuBackend,
            &packed,
            &tree,
            &columns,
            vec![vec![[32; 64]; 8]],
            &limits,
        )
        .unwrap();
    assert_eq!(
        registered
            .verify_receipt(&context, &input, &receipt, &limits)
            .unwrap(),
        c.output_bits
    );
    for substitute in [
        PublicProjectionContext {
            registry_sha512: [1; 64],
            ..context
        },
        PublicProjectionContext {
            request_sha512: [3; 64],
            ..context
        },
        PublicProjectionContext {
            source_slot: 4,
            ..context
        },
        PublicProjectionContext {
            output_row_offset: 5,
            ..context
        },
    ] {
        assert!(registered
            .verify_receipt(&substitute, &input, &receipt, &limits)
            .is_err());
    }
    let short = WireLimits {
        max_obp_bytes: receipt.len() - 1,
        ..limits
    };
    assert!(registered
        .verify_receipt(&context, &input, &receipt, &short)
        .is_err());
    let mut altered = receipt.clone();
    *altered.last_mut().unwrap() ^= 1;
    assert!(registered
        .verify_receipt(&context, &input, &altered, &limits)
        .is_err());
    for bytes in [&receipt[..0], &receipt[..15], &receipt[..receipt.len() - 1]] {
        assert!(registered
            .verify_receipt(&context, &input, bytes, &limits)
            .is_err());
    }
    let mut extra = receipt.clone();
    extra.push(0);
    extra[8..16].copy_from_slice(&((receipt.len() - 15) as u64).to_le_bytes());
    assert!(registered
        .verify_receipt(&context, &input, &extra, &limits)
        .is_err());

    let mut other = anchor;
    other.root[0] ^= 1;
    let substituted = PublicBf16Projection {
        anchor: &other,
        activation: &input,
        output_bits: &c.output_bits,
        pair_sums: &c.sums,
    };
    assert!(substituted.verify(&proof).is_err());
    other.root = tree.root();
    other.raw_sha512[0] ^= 1;
    assert!(PublicBf16Projection {
        anchor: &other,
        activation: &input,
        output_bits: &c.output_bits,
        pair_sums: &c.sums
    }
    .verify(&proof)
    .is_err());
}
