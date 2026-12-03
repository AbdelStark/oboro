use oboro::moe::attention::AttentionTileGraph;
use oboro::moe::{
    compute_nope_chunk_temperature, plan_maverick_attention_tiles, validate_rope_q14_table,
    NopeQueryScales, RopeLanePlan, RopePairLayout, Vocabulary, ROPE_Q14_MAX_PRODUCT_SPAN,
    ROPE_Q14_SHARP_L1_MAX,
};
use oboro::{Ext12M31 as F, HALF_M31};

// Llama 3.1's three wavelength bands: preserve short waves, stretch long
// waves by eight, and interpolate the inverse frequency between them.
fn llama31_frequency(pair: usize) -> f64 {
    let frequency = 500_000_f64.powf(-(pair as f64) / 64.);
    let wavelength = std::f64::consts::TAU / frequency;
    let blend = ((8_192. / wavelength - 1.) / 3.).clamp(0., 1.);
    frequency * (1. + 7. * blend) / 8.
}

fn q14_pair(angle: f64) -> (i16, i16) {
    let (sin, cos) = angle.sin_cos();
    (
        (16_384. * cos).round() as i16,
        (16_384. * sin).round() as i16,
    )
}

#[test]
fn all_128k_by_64_scaled_rope_pairs_satisfy_the_sharp_integer_bound() {
    // This host-math fixture tests the loader. Model registration supplies the
    // exact coefficient bytes independently of the platform's trigonometry.
    let frequencies: [f64; 64] = std::array::from_fn(llama31_frequency);
    // Representatives from the high, transition, and low frequency bands.
    assert_eq!(q14_pair(8_191. * frequencies[0]), (-10_590, -12_501));
    assert_eq!(q14_pair(8_191. * frequencies[30]), (3_920, -15_908));
    assert_eq!(q14_pair(8_191. * frequencies[63]), (16_384, 41));

    let mut max_l1 = 0;
    for t in 0..131_072 {
        let mut cos = [0; 64];
        let mut sin = [0; 64];
        for (pair, &frequency) in frequencies.iter().enumerate() {
            (cos[pair], sin[pair]) = q14_pair(f64::from(t) * frequency);
            let l1 = i64::from(cos[pair]).abs() + i64::from(sin[pair]).abs();
            max_l1 = max_l1.max(l1);
        }
        validate_rope_q14_table(&cos, &sin).unwrap();
    }
    assert_eq!(max_l1, 23_171);
    assert_eq!(max_l1, ROPE_Q14_SHARP_L1_MAX);
    let biased_span = 32_768 * max_l1 + 8_192;
    assert_eq!(ROPE_Q14_MAX_PRODUCT_SPAN, i128::from(biased_span));
    assert_eq!(HALF_M31 - biased_span, 314_466_303);
}

// Evaluate the explicit permuted vector in little-endian lane coordinates.
fn evaluate(mut lanes: [F; 128], point: &[F; 7]) -> F {
    let mut width = lanes.len();
    for &r in point {
        width /= 2;
        for i in 0..width {
            lanes[i] = (F::ONE - r) * lanes[2 * i] + r * lanes[2 * i + 1];
        }
    }
    lanes[0]
}

#[test]
fn lane_involution_equals_the_permutation_matrix_for_both_layouts() {
    let input = std::array::from_fn(|i| F::from_i64((i * i + 11 * i + 17) as i64));
    let point = std::array::from_fn(|i| F::W + F::from_i64(3 * i as i64 + 2));
    for layout in [RopePairLayout::AdjacentBit0, RopePairLayout::HalfHeadBit6] {
        let plan = RopeLanePlan::new(layout, 128).unwrap();
        // Build the single nonzero column in every matrix row from the
        // physical pairs. This also fixes the expected Boolean coordinates.
        let mut columns = [0usize; 128];
        for pair in 0..64 {
            let (left, right) = match layout {
                RopePairLayout::AdjacentBit0 => (2 * pair, 2 * pair + 1),
                RopePairLayout::HalfHeadBit6 => (pair, 64 + pair),
            };
            columns[left] = right;
            columns[right] = left;
        }
        let bits = |lane: usize| std::array::from_fn(|b| F::from_i64(((lane >> b) & 1) as i64));
        for (row, &column) in columns.iter().enumerate() {
            assert_eq!(plan.partner_point(&bits(row)), Some(bits(column)));
        }
        let permuted = std::array::from_fn(|i| input[columns[i]]);
        assert_eq!(plan.partner_mle(&input, &point), evaluate(permuted, &point));
        assert_eq!(
            plan.partner_point(&plan.partner_point(&point).unwrap()),
            Some(point)
        );
    }
}

#[test]
fn the_registered_q14_position_rule_changes_real_integer_scores() {
    // k=8192, q=8193 share a chunk. A common rotation preserves the real
    // dot product, but independent Q14 rotations round each output lane.
    let plan = RopeLanePlan::new(RopePairLayout::AdjacentBit0, 2).unwrap();
    let mut head = [0; 128];
    head[0] = 128;
    let dot = |k: usize, q: usize| {
        let rotated = |t: usize| {
            let (c, s) = q14_pair(t as f64); // first pair has frequency 1
            plan.rotate_q14(&head, &[c], &[s]).unwrap()
        };
        let (key, query) = (rotated(k), rotated(q));
        i32::from(key[0]) * i32::from(query[0]) + i32::from(key[1]) * i32::from(query[1])
    };
    assert_eq!(dot(0, 1), 8_832);
    assert_eq!(dot(8_192, 8_193), 8_821);
}

#[test]
fn emitted_maverick_tiles_match_the_128k_and_1m_reductions() {
    for (tokens, local, global, local_cut, model_cut) in [
        (131_072, 576, 8_256, 28.44, 6.56),
        (1_048_576, 4_608, 524_800, 227.56, 7.79),
    ] {
        let emitted = |layer| {
            AttentionTileGraph::new(Vocabulary::Maverick, layer, tokens)
                .unwrap()
                .tiles()
                .count() as u64
        };
        assert_eq!((emitted(0), emitted(3)), (local, global));
        let plan = plan_maverick_attention_tiles(tokens);
        assert_eq!(
            (plan.tiles_per_irope_layer, plan.tiles_per_nope_layer),
            (local, global)
        );
        assert!((plan.irope_layer_reduction_ratio - local_cut).abs() < 0.005);
        assert!((plan.whole_model_48l_reduction_ratio - model_cut).abs() < 0.005);
    }

    // A one-token tail has one local tile or nine global tiles in block row 8.
    for layer in 0..48 {
        let graph = AttentionTileGraph::new(Vocabulary::Maverick, layer, 8_193).unwrap();
        let last_row = graph.tiles().filter(|coord| coord.q_block == 8).count();
        assert_eq!(last_row, if layer % 4 == 3 { 9 } else { 1 });
    }
}

#[test]
fn nope_temperature_changes_on_the_last_token_of_a_rotary_chunk() {
    assert_eq!(compute_nope_chunk_temperature(8_190), 1.);
    let next = compute_nope_chunk_temperature(8_191);
    assert!((next - 1.069_314_718_055_994_5).abs() < 1e-14);
    assert_eq!(compute_nope_chunk_temperature(8_192), next);
    for (tokens, count, last) in [(131_072, 17, 84_104), (1_048_576, 129, 97_385)] {
        // Choose Q16 only for this reference calibration.
        let scales = NopeQueryScales::compile(tokens, 1., 16).unwrap();
        assert_eq!(scales.multipliers().len(), count);
        for (position, expected) in [
            (8_190, 65_536),
            (8_191, 70_079),
            (8_192, 70_079),
            (tokens - 1, last),
        ] {
            assert_eq!(scales.multiplier_at(position).unwrap(), expected);
        }
        assert!(scales.multiplier_at(tokens).is_err());
    }
}

#[test]
fn registered_table_root_from_independent_section_zero_selects_rotation() {
    use oboro::core::wire::{IoDescriptors, MoeSubMode, PublicRequestIo, PublicStatement};
    use oboro::core::{ObroHeader, WireCursor, WireLimits};
    use oboro::moe::{MoeError, RopeQ14Table};
    use oboro::{ArithmeticProfile, RegimeFlags, Transcript512};

    let model = Vocabulary::Llama3_8B;
    let layout = RopePairLayout::AdjacentBit0;
    let plan = RopeLanePlan::new(layout, 2).unwrap();
    let limits = WireLimits::default();
    let header = ObroHeader::new(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::from_bits_checked(0).unwrap(),
        0,
    );
    let known_cos = [0; 64];
    let known_sin = [16384; 64];
    let registered = RopeQ14Table::new(model, layout, 1, 2, &known_cos, &known_sin).unwrap();
    let expected = PublicStatement {
        session_id: [11; 32],
        trie_edge_id: [12; 32],
        e_epoch: 0,
        t_new: 1,
        t_ctx: 0,
        t_chk: 1,
        world_b_numerator: 1,
        model_manifest_digest: [1; 64],
        ir_static_digest: [2; 64],
        lut_digest: [3; 64],
        rope_2d_root: registered.root(),
        kv_sys_root: [4; 64],
        kv_prev_root: [5; 64],
        kv_next_root: [6; 64],
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
            prompt_tokens: vec![0],
            checked_claims: vec![(0, 1)],
        }]),
    };
    let encoded = expected.encode_section_body(&header, &limits).unwrap();
    let expected =
        PublicStatement::decode_section_body(WireCursor::new(&encoded), &header, &limits).unwrap();
    let mut tr = Transcript512::new(b"registered rotary coefficients");
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr.absorb_bytes(b"expected-inference-statement-v1", &encoded)
        .unwrap();
    let context = usize::try_from(expected.t_ctx.checked_add(expected.t_new).unwrap()).unwrap();
    let mut other_sin = known_sin;
    other_sin[0] = 16383;
    let other = RopeQ14Table::new(model, layout, 1, 2, &known_cos, &other_sin).unwrap();
    assert_eq!(
        other
            .bind(&mut tr, model, plan, context, &expected.rope_2d_root)
            .unwrap_err(),
        MoeError::RopeRootMismatch
    );
    let table = registered
        .bind(&mut tr, model, plan, context, &expected.rope_2d_root)
        .unwrap();
    let mut x = [0; 128];
    x[0] = 10;
    x[1] = 7;
    let y = table.rotate_head(31, 0, &x).unwrap();
    assert_eq!(&y[..2], &[-7, 10]);
}
