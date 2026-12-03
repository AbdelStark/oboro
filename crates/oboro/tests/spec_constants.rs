//! Compare normative cells and prose with values computed by the running workspace.
use oboro::{
    core::{
        transcript::binary64_power_of_two, WORLD_B_C_LIFT, WORLD_B_LOOKUP_BUDGET,
        WORLD_B_MAX_TOTAL_NUMERATOR, WORLD_B_NON_LOOKUP_ROUNDS,
    },
    ir::LayerKind,
    llama3_1_8b, llama4_maverick_17b_128e,
    moe::{
        select_moe_routing_regime, select_vocab_lookup_regime, LookupRegime,
        LLAMA3_8B_VOCAB_SHOUT_MAX_T, MAVERICK_MOE_SHOUT_MAX_T, MAVERICK_VOCAB_SHOUT_MAX_T,
    },
    QromWorldBBudget, M31_PRIME,
};

const AGENTS: &str = include_str!("../../../AGENTS.md");
const STATEMENT: &str = include_str!("../../../docs/spec/01-statement-and-threat-model.md");
const PCS: &str = include_str!("../../../docs/spec/02-field-pcs-and-zk-core.md");
const SECURITY: &str = include_str!("../../../docs/spec/03-pq-qrom-security-accounting.md");
const WEIGHTS: &str = include_str!("../../../docs/spec/04-single-pass-weights-and-maverick-moe.md");
const ATTENTION: &str = include_str!("../../../docs/spec/05-attention-irope-and-kv-cache.md");
const NONLINEAR: &str = include_str!("../../../docs/spec/06-nonlinear-cqis-and-native-fp.md");
const GPU: &str = include_str!("../../../docs/spec/07-gpu-prover-and-roofline-benchmarks.md");

#[track_caller]
fn row(doc: &str, prefix: &str) -> String {
    doc.lines()
        .find(|line| line.trim_start().starts_with(prefix))
        .unwrap_or_else(|| panic!("missing documented row {prefix:?}"))
        .replace("{,}", "")
        .replace([',', '`'], "")
}

#[track_caller]
fn check(row: &str, expected: &[String]) {
    for phrase in expected {
        assert!(row.contains(phrase), "missing {phrase:?} in {row}");
    }
}

#[test]
fn blueprint_counts_match_their_documented_model_and_regime() {
    let a = llama3_1_8b();
    let b = llama4_maverick_17b_128e();
    let LayerKind::MoE {
        num_routed_experts: routed,
        num_shared_experts: shared,
        ..
    } = b.layer_kind(1)
    else {
        panic!("expected MoE on first odd layer")
    };

    let dense = row(AGENTS, "- Llama 3.1 8B:");
    check(
        &dense,
        &[
            format!(": {} sources", a.certified_sources),
            format!(" {} total text params", a.total_text_params),
            format!(
                " {} padded vs {} dyadic",
                a.padded_m0_cells, a.dyadic_m0_cells
            ),
            format!("T_max = {} vocab crossover", a.vocab_shout_crossover_tmax),
        ],
    );
    let moe = row(AGENTS, "- Llama 4 Maverick 17B-128E:");
    check(
        &moe,
        &[
            format!(
                ": {} layers ({} dense + {} MoE {} routed + {} shared)",
                b.num_layers, b.dense_layers, b.moe_layers, routed, shared
            ),
            format!(" {} iRoPE + {} NoPE", b.irope_layers, b.nope_layers),
            format!(
                " {} total vs {} active matrix params",
                b.total_matrix_params, b.active_matrix_params_with_emb
            ),
            format!("T_max = {} vocab crossover", b.vocab_shout_crossover_tmax),
        ],
    );
    check(
        &row(STATEMENT, "| Layers ($L$)"),
        &[
            format!("| {} dense", a.num_layers),
            format!("| {} interleaved layers", b.num_layers),
            format!(": {} even dense", b.dense_layers),
            format!("+ {} odd MoE", b.moe_layers),
        ],
    );
    check(
        &row(STATEMENT, "| FFN / MoE geometry"),
        &[
            format!("odd MoE: {routed} routed"),
            format!("+ {shared} shared"),
        ],
    );
    check(
        &row(STATEMENT, "| Positional & causal law"),
        &[
            format!("| {} iRoPE", b.irope_layers),
            format!("+ {} NoPE", b.nope_layers),
        ],
    );
    check(
        &row(STATEMENT, "| Total vs active parameters"),
        &[
            format!(
                "| {} total text ({} matrix + {} RMSNorm)",
                a.total_text_params, a.total_matrix_params, a.norm_params
            ),
            format!(
                "({} pow2-padded M31 cells; {} dyadic)",
                a.padded_m0_cells, a.dyadic_m0_cells
            ),
            format!(
                "| {} (400.71B) matrix + {} RMSNorm = {} total text",
                b.total_matrix_params, b.norm_params, b.total_text_params
            ),
            format!(
                "vs {} (17.18B w/ Emb+Wh; {} w/o Emb)",
                b.active_matrix_params_with_emb, b.active_matrix_params_no_emb
            ),
        ],
    );
    check(
        &row(WEIGHTS, "Oboro separates online weight-access"),
        &[
            format!(
                "({} raw text parameters across {} weight tensors",
                a.total_text_params, a.certified_sources
            ),
            format!("W_{{\\text{{pad}}}} = {} =", a.padded_m0_cells),
            format!("({} cells under", a.dyadic_m0_cells),
        ],
    );
    check(
        &row(ATTENTION, "## 4. Llama 4 Maverick hybrid"),
        &[format!(
            "iRoPE ({} local linear layers) + NoPE ({} global layers)",
            b.irope_layers, b.nope_layers
        )],
    );
    check(
        &row(NONLINEAR, "| `E4`: Dyadic un-padding"),
        &[format!("| {} -> {} ", a.padded_m0_cells, a.dyadic_m0_cells)],
    );
    check(
        &row(GPU, "| Oboro `M-Cached`"),
        &[format!(
            "| {} (1.000x) / {} |",
            a.padded_m0_cells, a.dyadic_m0_cells
        )],
    );
    check(
        &row(GPU, "| Oboro `MoE-Active-Touch`"),
        &[format!(
            "| {} (16.15B w/o Emb)",
            b.active_matrix_params_with_emb
        )],
    );
}

#[test]
fn routing_switches_at_each_documented_boundary() {
    let a = llama3_1_8b();
    let b = llama4_maverick_17b_128e();
    let t = MAVERICK_MOE_SHOUT_MAX_T;
    assert_eq!(b.moe_shout_crossover_tmax, Some(t));
    check(
        &row(AGENTS, "- Llama 4 Maverick 17B-128E:"),
        &[format!("T <= {t} vs T >= {} MoE crossover", t + 1)],
    );
    check(
        &row(WEIGHTS, "- Short windows"),
        &[format!(r"($T \le {t}$)")],
    );
    check(
        &row(WEIGHTS, "- Long windows"),
        &[format!(r"($T \ge {}$ up to", t + 1)],
    );
    assert!(matches!(
        select_moe_routing_regime(t),
        LookupRegime::Shout { dimension_d: 2, .. }
    ));
    assert!(matches!(
        select_moe_routing_regime(t + 1),
        LookupRegime::WeightedLogUpStar { .. }
    ));
    for (model, t, prefix) in [
        (a, LLAMA3_8B_VOCAB_SHOUT_MAX_T, "- Llama 3.1 8B ($V ="),
        (b, MAVERICK_VOCAB_SHOUT_MAX_T, "- Llama 4 Maverick ($V ="),
    ] {
        assert_eq!(model.vocab_shout_crossover_tmax, t);
        check(
            &row(WEIGHTS, prefix),
            &[format!(
                r"Shout for $T \le {t}$ LogUp* for $T \ge {}$",
                t + 1
            )],
        );
        assert!(matches!(
            select_vocab_lookup_regime(model.vocab_padded, t),
            LookupRegime::Shout { dimension_d: 3, .. }
        ));
        assert!(matches!(
            select_vocab_lookup_regime(model.vocab_padded, t + 1),
            LookupRegime::WeightedLogUpStar { .. }
        ));
    }
}

// Read the exponents from the bound itself. Checking the resulting security
// margin exercises the verifier even when it stores the lift as a single power.
#[test]
fn world_b_budget_matches_the_normative_equation() {
    let assumptions = row(SECURITY, "Fix $Q_");
    let exponent = |prefix| -> i32 {
        assumptions
            .split_once(prefix)
            .unwrap()
            .1
            .split_once('}')
            .unwrap()
            .0
            .parse()
            .unwrap()
    };
    let queries = exponent(r"Q_{\text{RO}} = 2^{");
    let sessions = exponent(r"Q_{\text{sess}} = 2^{");
    let pcs = exponent(r"\varepsilon_{\text{PCS}} \le 2^{");
    check(
        &assumptions,
        &[format!(r"C_{{\text{{lift}}}} = {WORLD_B_C_LIFT}$")],
    );
    check(
        &row(PCS, "Under World B QROM lifting"),
        &[
            format!(
                r"Q_{{\text{{RO}}}} = 2^{{{queries}}} Q_{{\text{{sess}}}} = 2^{{{sessions}}} C_{{\text{{lift}}}} = {WORLD_B_C_LIFT}$"
            ),
            format!(r"\varepsilon_{{\text{{PCS}}}} \le 2^{{{pcs}}}$"),
        ],
    );
    let cap = WORLD_B_MAX_TOTAL_NUMERATOR;
    check(
        &row(AGENTS, "4. Enforce `C4`"),
        &[
            format!("<= {cap} ("),
            format!("Q_RO = 2^{queries} Q_sess = 2^{sessions} C_lift = {WORLD_B_C_LIFT})"),
        ],
    );
    check(
        &row(SECURITY, "$$N_"),
        &[format!(r"N_{{\max\text{{tot}}}} = \mathbf{{{cap}}}")],
    );
    check(
        &row(SECURITY, "With non-lookup sumcheck"),
        &[
            format!(r"N_{{\text{{other}}}} = {WORLD_B_NON_LOOKUP_ROUNDS}$"),
            format!("remaining Zero-PoW lookup numerator budget is {WORLD_B_LOOKUP_BUDGET}."),
        ],
    );
    // Evaluate the equation from the spec directly. The implementation uses a
    // directed upper bound on the lift and a Bernoulli lower bound on p^12.
    let query_factor = 2.0 * binary64_power_of_two(queries) + 1.0;
    let lift =
        WORLD_B_C_LIFT as f64 * binary64_power_of_two(sessions) * query_factor * query_factor;
    let p = f64::from(M31_PRIME);
    let p12 = (0..12).fold(1.0, |product, _| product * p);
    let pcs_error = binary64_power_of_two(pcs);
    let target_error = binary64_power_of_two(-128);
    assert_eq!(
        ((target_error / lift - pcs_error) * p12).floor() as u64,
        cap
    );
    let expected_bits = -(lift * (cap as f64 / p12 + pcs_error)).log2();
    assert!(
        (QromWorldBBudget::evaluate_zero_pow(cap)
            .unwrap()
            .security_bits
            - expected_bits)
            .abs()
            < 1e-10
    );
    assert!(QromWorldBBudget::evaluate_zero_pow(cap + 1).is_err());
}
