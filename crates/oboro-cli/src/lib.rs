//! Shared CLI helpers for `oboro`, `oboro-prove`, and `oboro-verify`.

#![forbid(unsafe_code)]

use std::time::Instant;

use oboro::core::sha512;
use oboro::cuda::{check_rfc0014_hbm_budget, GpuArchSpec, RFC0014_4GPU_ASYNC_HBM_BYTES};
use oboro::moe::{plan_maverick_attention_tiles, NUM_MAVERICK_EXPERTS};
use oboro::pcs::PcsQuerySchedule;
use oboro::{
    commit_model_cached, llama3_1_8b, llama4_maverick_17b_128e, prove_single_pass,
    verify_obp_bytes, ArithmeticProfile, MoeStepWitness, ObmCertificate, PrivateStepWitness,
    PublicStatement, RegimeFlags,
};

pub fn print_models_report() {
    let m8b = llama3_1_8b();
    let mmav = llama4_maverick_17b_128e();
    let sched_b1 = PcsQuerySchedule::certified_model_m18(1).expect("m18 b1 schedule");
    let sched_b2 = PcsQuerySchedule::certified_model_m18(2).expect("m18 b2 schedule");
    let irope_128k = plan_maverick_attention_tiles(131_072);
    let irope_1m = plan_maverick_attention_tiles(1_048_576);

    println!("Oboro (朧) v0.1.0 - Target Model Blueprints");
    println!("================================================================================");
    println!("1. {} ({})", m8b.name, m8b.model_id);
    println!(
        "   Layers: {} dense | d_model: {} | GQA: {}Q/{}KV (d_h={}) | Vocab: {} (pad {})",
        m8b.num_layers,
        m8b.d_model,
        m8b.n_heads_q,
        m8b.n_heads_kv,
        m8b.d_head,
        m8b.vocab_size,
        m8b.vocab_padded
    );
    println!(
        "   Total text params: {} | CertifiedModelSources (m_0={}): {}",
        m8b.total_text_params, m8b.uniform_m0_bits, m8b.certified_sources
    );
    println!(
        "   M_0^reg cells: {} padded (33 * 2^28) | {} exact dyadic (1.100x cut)",
        m8b.padded_m0_cells, m8b.dyadic_m0_cells
    );
    println!(
        "   M-Cached b=1 codeword: {} B (70.87 GB host DRAM/NVMe, 0 B GPU HBM)",
        m8b.m_cached_b1_codeword_bytes
    );
    println!(
        "   PCS Policy 3 D/3 UDR (360b): q_open = {} (b=1) / {} (b=2) | Vocab Shout D=3 T_max = {}",
        sched_b1.q_open, sched_b2.q_open, m8b.vocab_shout_crossover_tmax
    );
    println!();
    println!("2. {} ({})", mmav.name, mmav.model_id);
    println!(
        "   Layers: {} ({} even dense + {} odd MoE: 128 routed + 1 shared, top-1 sigmoid)",
        mmav.num_layers, mmav.dense_layers, mmav.moe_layers
    );
    println!(
        "   Attention: {} iRoPE (8,192-chunk local) + {} NoPE (global chunk-constant tau)",
        mmav.irope_layers, mmav.nope_layers
    );
    println!(
        "   Matrix params: {} total vs {} active w/ Emb+Wh ({:.2}x sparse ratio; {} w/o Emb)",
        mmav.total_matrix_params,
        mmav.active_matrix_params_with_emb,
        mmav.active_parameter_ratio(),
        mmav.active_matrix_params_no_emb
    );
    println!(
        "   Crossovers (TV=0): MoE Shout D=2 T <= {} (LogUp* T >= 70) | Vocab Shout D=3 T <= {}",
        mmav.moe_shout_crossover_tmax.unwrap_or(0),
        mmav.vocab_shout_crossover_tmax
    );
    println!(
        "   iRoPE linear scaling: {:.2}x score cut @ 128K (48L {:.2}x) | {:.2}x @ 1M (48L {:.2}x)",
        irope_128k.irope_layer_reduction_ratio,
        irope_128k.whole_model_48l_reduction_ratio,
        irope_1m.irope_layer_reduction_ratio,
        irope_1m.whole_model_48l_reduction_ratio
    );
}

pub fn print_flashprove_comparison() {
    let h100 = GpuArchSpec::h100_sxm5();
    let b200 = GpuArchSpec::b200_sxm();
    let r_h100 = h100.estimate_single_pass_weight_gemv(8_858_370_048, 1);
    let r_b200 = b200.estimate_single_pass_weight_gemv(8_858_370_048, 1);
    let hbm_gib = check_rfc0014_hbm_budget(RFC0014_4GPU_ASYNC_HBM_BYTES).expect("hbm cap");

    println!("Oboro (朧) vs FlashProve Competitive Matrix (Strict Evidence Separation)");
    println!("================================================================================");
    println!(
        "[Evidence Notice] External timings are measured/author-reported (UNKNOWN_CONVERSION)."
    );
    println!("Oboro pass/cell/bandwidth figures are exact derived/finite-check rooflines");
    println!(
        "(measured_hardware_claims_permitted = false prior to dedicated multi-GPU execution)."
    );
    println!("--------------------------------------------------------------------------------");
    println!("Metric                        | FlashProve v0.16.0       | FlashProve-Next (2611.33741) | Oboro (朧) v1.0");
    println!("------------------------------+--------------------------+------------------------------+--------------------------------");
    println!("Soundness                     | 192b GF(p^3), 71 PoWs,   | Spot-checked: NI-315 2^-40,  | >=128b PQ-QROM (GR-4 World B,");
    println!("                              | 96.23b un-PoW, 2025/2055 | ExtSeed-153 2^-20            | Q_RO=2^100, k=0 Zero-PoW, D/3)");
    println!("Zero-Knowledge & Privacy      | B=1 exact-match only;    | Folded ZK open; Relation 6   | Exact TV=0 (Stele-U + PSC +");
    println!("                              | 688,127-batch depletion  | exposes public weight tiles  | MaskLedger, 0 virtual remat)");
    println!("Arithmetic Semantics          | Custom int (6.81%-9.41%  | Spot-checked BF16/FP8/MXFP4  | Exact-CQIS (0% drift) + Native-FP");
    println!("                              | greedy float mismatch)   |                              | (MXFP4/FP8/BF16 Ziv, 0 spot-chk)");
    println!("Maverick 400B Reads (B=1)     | 3 scans = 1,202.13B      | Spot-checked / public tiles  | 17.18B (Active-Touch, 69.96x) /");
    println!("                              | (+2 extra commits)       |                              | 400.71B 1.000x (Private-ZK, 3x)");
    println!("Maverick 400B Reads (B=24/64) | 6/13 scans = 100.2/81.4B | UNKNOWN_CONVERSION           | B-Sync: 16.70B / 6.26B per req");
    println!("                              | (+25/+65 extra commits)  |                              | (6.0x / 13.0x cut, 0 extra com)");
    println!("Context & KV Scaling          | T <= 1,024 recompute     | Spot-checked KV              | 128K..1M O(T*8192) iRoPE + DLSM");
    println!("GPU HBM Footprint             | 72.9-81.6 GiB (B=64 OOM) | Unspecified                  | {:.3} GiB/GPU (<=40% HBM3 cap)", hbm_gib);
    println!(
        "8B 1.000x s8 Stream Roofline  | N/A (8B absent in v0.16) | UNKNOWN_CONVERSION           | {:.2} ms (H100) / {:.2} ms (B200) [derived]",
        r_h100.bottleneck_ms, r_b200.bottleneck_ms
    );
}

pub fn run_end_to_end_demo(
    out_obm: Option<&str>,
    out_obp: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let rows_j = 16usize;
    let cols_k = 32usize;
    let weights: Vec<i8> = (0..rows_j * cols_k)
        .map(|i| ((i as i32 * 29 - 113).rem_euclid(240) - 120) as i8)
        .collect();

    let flags = RegimeFlags::from_bits_checked(
        RegimeFlags::M_CACHED | RegimeFlags::ACTIVE_MOE | RegimeFlags::ZK_TV0,
    )
    .expect("valid regime flags");

    let t_commit = Instant::now();
    let model = commit_model_cached(
        ArithmeticProfile::ExactCqis12M31WorldB,
        flags,
        weights,
        rows_j,
        cols_k,
        6,   // C_0 = 64 >= 32 + 17
        2,   // b = 2 -> N_0 = 256 (Rate 1/4)
        17,  // odd r_rand!
        8,   // P = 8 online epochs
        360, // Policy 3 D/3 UDR 360-bit q_open ((127/256)^360 <= 2^-360)
        [0x42; 32],
    )?;
    let commit_us = t_commit.elapsed().as_micros();

    let obm_bytes = model.certificate.to_obm_bytes();
    if let Some(path) = out_obm {
        std::fs::write(path, &obm_bytes)?;
    }

    let cert = ObmCertificate::from_obm_bytes(&obm_bytes)?;
    let stmt = PublicStatement {
        model: cert,
        epoch_index: 0,
        public_io_digest: sha512(b"oboro-demo-session-io-v1"),
        world_b_numerator: 347_463, // Q49-1r Zero-PoW k=0 with Vocab LogUp* + Digit-RLC
    };

    let mut logits = [-120i64; NUM_MAVERICK_EXPERTS];
    logits[7] = 5_432;
    logits[64] = 5_432; // exact tie resolved deterministically to lowest index e* = 7

    let witness = PrivateStepWitness {
        activations_i16: (0..cols_k).map(|k| (k as i16) * 257 - 4_000).collect(),
        moe_router: Some(MoeStepWitness {
            clamped_logits: logits,
            winner_expert: 7,
            max_score: 5_432,
        }),
        csprng_seed: [0x99; 32],
    };

    let t_prove = Instant::now();
    let obp_bytes = prove_single_pass(&model, &stmt, &witness)?;
    let prove_us = t_prove.elapsed().as_micros();

    if let Some(path) = out_obp {
        std::fs::write(path, &obp_bytes)?;
    }

    let t_verify = Instant::now();
    let report = verify_obp_bytes(&stmt, &obp_bytes)?;
    let verify_us = t_verify.elapsed().as_micros();

    println!("Oboro (朧) Single-Pass 12-M31 + Stele-U/PSC Zero-Knowledge Demo");
    println!("----------------------------------------------------------------");
    println!(
        "Model cert (.obm): {} bytes (magic OBRM, odd r_rand={}, epochs_p={}) in {} us",
        obm_bytes.len(),
        stmt.model.r_rand,
        stmt.model.epochs_p,
        commit_us
    );
    println!(
        "Proof      (.obp): {} bytes (magic OBRO, 1.000x single weight scan, TV=0) in {} us",
        report.proof_bytes, prove_us
    );
    println!(
        "Verified         : OK in {} us | {} salted SHA-512 Circle openings | {:.2}-bit World B PQ-QROM (k=0 PoW)",
        verify_us, report.verified_queries, report.pq_qrom_bits
    );

    Ok(())
}
