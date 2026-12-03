//! Exact parameter, tensor, codeword, and crossover blueprints for Oboro's target models:
//! - **Llama 3.1 8B Instruct** (`Dense GQA`, `32` layers, `226` `CertifiedModelSource`s)
//! - **Llama 4 Maverick 17B-128E Instruct** (`48` interleaved layers, `128` routed + `1` shared MoE,
//!   `36` `iRoPE` + `12` `NoPE`, `400.71B` total vs `17.18B` active parameters).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Dense {
        d_ff: usize,
    },
    MoE {
        num_routed_experts: usize,
        num_shared_experts: usize,
        top_k: usize,
        d_expert: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionKind {
    ScaledRoPe { theta: u64 },
    IRoPeChunked { theta: u64, chunk_size: usize },
    NoPeTemperatureScaled { floor_scale: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelBlueprint {
    pub name: &'static str,
    pub model_id: &'static str,
    pub num_layers: usize,
    pub dense_layers: usize,
    pub moe_layers: usize,
    pub d_model: usize,
    pub n_heads_q: usize,
    pub n_heads_kv: usize,
    pub d_head: usize,
    pub vocab_size: usize,
    pub vocab_padded: usize,
    pub irope_layers: usize,
    pub nope_layers: usize,
    pub certified_sources: usize,
    pub uniform_m0_bits: u32,
    pub total_matrix_params: u64,
    pub norm_params: u64,
    pub total_text_params: u64,
    pub active_matrix_params_with_emb: u64,
    pub active_matrix_params_no_emb: u64,
    pub padded_m0_cells: u64,
    pub dyadic_m0_cells: u64,
    pub m_cached_b1_codeword_bytes: u64,
    pub vocab_shout_crossover_tmax: usize,
    pub moe_shout_crossover_tmax: Option<usize>,
}

impl ModelBlueprint {
    /// Returns the layer kind (`Dense` vs `MoE`) at index `layer_idx in 0..num_layers`.
    pub fn layer_kind(&self, layer_idx: usize) -> LayerKind {
        assert!(layer_idx < self.num_layers);
        if self.moe_layers == 0 {
            LayerKind::Dense { d_ff: 14_336 }
        } else if layer_idx % 2 == 0 {
            LayerKind::Dense { d_ff: 16_384 }
        } else {
            LayerKind::MoE {
                num_routed_experts: 128,
                num_shared_experts: 1,
                top_k: 1,
                d_expert: 8_192,
            }
        }
    }

    /// Returns the positional / causal attention geometry at `layer_idx in 0..num_layers`.
    pub fn attention_kind(&self, layer_idx: usize) -> AttentionKind {
        assert!(layer_idx < self.num_layers);
        if self.nope_layers == 0 {
            AttentionKind::ScaledRoPe { theta: 500_000 }
        } else if layer_idx % 4 != 3 {
            AttentionKind::IRoPeChunked {
                theta: 500_000,
                chunk_size: 8_192,
            }
        } else {
            AttentionKind::NoPeTemperatureScaled { floor_scale: 8_192 }
        }
    }

    /// Per-request weight read fraction in `Regime B-Sync` (`1.0 / B`, e.g. `0.015625` at `B = 64`).
    pub fn b_sync_passes_per_request(&self, batch_size: usize) -> f64 {
        assert!((1..=64).contains(&batch_size));
        1.0 / (batch_size as f64)
    }

    /// Sparse active-expert parameter speedup ratio `total_matrix_params / active_matrix_params_with_emb`.
    pub fn active_parameter_ratio(&self) -> f64 {
        (self.total_matrix_params as f64) / (self.active_matrix_params_with_emb as f64)
    }
}

/// Exact blueprint for `meta-llama/Llama-3.1-8B-Instruct`.
pub fn llama3_1_8b() -> ModelBlueprint {
    let num_layers = 32usize;
    let d_model = 4_096u64;
    let d_kv = 1_024u64;
    let d_ff = 14_336u64; // 8,192 + 4,096 + 2,048 exact 3-piece dyadic
    let d_ff_padded = 16_384u64; // 2^14
    let vocabulary = oboro_core::Vocabulary::Llama3_8B;
    let vocab_size = vocabulary.size() as u64;
    let vocab_padded = vocabulary.padded() as u64;

    // 1 Emb + 32 * 7 (Wq, Wk, Wv, Wo, Wg, Wu, Wd) + 1 Wh = 226 CertifiedModelSources.
    let certified_sources = 1 + num_layers * 7 + 1;

    let emb_params = vocab_size * d_model; // 525,336,576
    let attn_per_layer = 2 * d_model * d_model + 2 * d_model * d_kv; // 41,943,040
    let ffn_per_layer = 3 * d_model * d_ff; // 176,160,768
    let body_matrix_params = (num_layers as u64) * (attn_per_layer + ffn_per_layer); // 6,979,321,856
    let wh_params = d_model * vocab_size; // 525,336,576
    let total_matrix_params = emb_params + body_matrix_params + wh_params; // 8,029,995,008
    let norm_params = (2 * num_layers as u64 + 1) * d_model; // 65 * 4,096 = 266,240
    let total_text_params = total_matrix_params + norm_params; // 8,030,261,248

    // Padded M_0^{reg} cells (f_pad = 16,384, V_pad = 2^17): 33 * 2^28 = 8,858,370,048.
    let emb_padded = vocab_padded * d_model; // 536,870,912
    let ffn_padded_per_layer = 3 * d_model * d_ff_padded; // 201,326,592
    let padded_m0_cells =
        2 * emb_padded + (num_layers as u64) * (attn_per_layer + ffn_padded_per_layer);
    // Exact dyadic E4 M_0^{reg} cells (f = 14,336 un-padded): 8,053,063,680.
    let dyadic_m0_cells = 2 * emb_padded + body_matrix_params;

    // Rate 1/2 (b = 1) M31 (4 B) codeword on host DRAM/NVMe: 70,866,960,384 B (70.87 GB dec).
    let m_cached_b1_codeword_bytes = padded_m0_cells * 2 * 4;

    // Shout D=3 (64x64x32 -> 160 T) vs LogUp* (2^17 * 12 + 5 T = 1,572,864 + 5 T): floor(1,572,864 / 155) = 10,147.
    let vocab_shout_crossover_tmax = vocabulary.shout_max_tokens();

    ModelBlueprint {
        name: "Llama 3.1 8B Instruct",
        model_id: "meta-llama/Llama-3.1-8B-Instruct",
        num_layers,
        dense_layers: num_layers,
        moe_layers: 0,
        d_model: d_model as usize,
        n_heads_q: 32,
        n_heads_kv: 8,
        d_head: 128,
        vocab_size: vocab_size as usize,
        vocab_padded: vocab_padded as usize,
        irope_layers: 0,
        nope_layers: 0,
        certified_sources,
        uniform_m0_bits: 18,
        total_matrix_params,
        norm_params,
        total_text_params,
        active_matrix_params_with_emb: total_matrix_params,
        active_matrix_params_no_emb: total_matrix_params - emb_params,
        padded_m0_cells,
        dyadic_m0_cells,
        m_cached_b1_codeword_bytes,
        vocab_shout_crossover_tmax,
        moe_shout_crossover_tmax: None,
    }
}

/// Exact blueprint for `meta-llama/Llama-4-Maverick-17B-128E-Instruct` (`llama4_text`).
pub fn llama4_maverick_17b_128e() -> ModelBlueprint {
    let num_layers = 48usize;
    let dense_layers = 24usize;
    let moe_layers = 24usize;
    let irope_layers = 36usize; // l mod 4 != 3
    let nope_layers = 12usize; // l mod 4 == 3

    let d_model = 5_120u64;
    let d_kv = 1_024u64;
    let d_ff_dense = 16_384u64;
    let d_expert = 8_192u64;
    let num_routed = 128u64;
    let vocabulary = oboro_core::Vocabulary::Maverick;
    let vocab_size = vocabulary.size() as u64;
    let vocab_padded = vocabulary.padded() as u64;

    let emb_params = vocab_size * d_model; // 1,034,485,760
    let attn_total = (num_layers as u64) * (2 * d_model * d_model + 2 * d_model * d_kv); // 3,019,898,880
    let dense_ffn_total = (dense_layers as u64) * 3 * d_model * d_ff_dense; // 6,039,797,760
    let router_total = (moe_layers as u64) * d_model * num_routed; // 15,728,640
    let shared_expert_total = (moe_layers as u64) * 3 * d_model * d_expert; // 3,019,898,880
    let routed_experts_total = (moe_layers as u64) * num_routed * 3 * d_model * d_expert; // 386,547,056,640
    let active_routed_total = (moe_layers as u64) * 3 * d_model * d_expert; // 3,019,898,880 (1 of 128)
    let wh_params = d_model * vocab_size; // 1,034,485,760

    let total_matrix_params = emb_params
        + attn_total
        + dense_ffn_total
        + router_total
        + shared_expert_total
        + routed_experts_total
        + wh_params; // 400,711,352,320
    let norm_params = (2 * num_layers as u64 + 1) * d_model; // 97 * 5,120 = 496,640
    let total_text_params = total_matrix_params + norm_params; // 400,711,848,960

    let active_matrix_params_with_emb = emb_params
        + attn_total
        + dense_ffn_total
        + router_total
        + shared_expert_total
        + active_routed_total
        + wh_params; // 17,184,194,560
    let active_matrix_params_no_emb = active_matrix_params_with_emb - emb_params; // 16,149,708,800

    let emb_padded = vocab_padded * d_model; // 1,342,177,280
    let dyadic_m0_cells = 2 * emb_padded
        + attn_total
        + dense_ffn_total
        + router_total
        + shared_expert_total
        + routed_experts_total;
    // If d_model = 5,120 were naively pow2-padded to 8,192 on outer dims vs 2-piece dyadic:
    // here dense f=16,384 and expert fe=8,192 are already exact powers of 2; Emb/Wh pad V -> 2^18.
    let padded_m0_cells = dyadic_m0_cells;
    let m_cached_b1_codeword_bytes = padded_m0_cells * 2 * 4;

    // Certified sources: 1 Emb + 48*4 attn + 24*3 dense + 24*(1 router + 3 shared + 128*3 routed) + 1 Wh = 9,578
    let certified_sources =
        1 + num_layers * 4 + dense_layers * 3 + moe_layers * (1 + 3 + 128 * 3) + 1;

    // Vocab Shout D=3 (64x64x64 = 192 T) vs 4x2^16 LogUp* (2^18 * 12 + 5 T = 3,145,728 + 5 T):
    // floor(3,145,728 / 187) = 16,822.
    let vocab_shout_crossover_tmax = vocabulary.shout_max_tokens();

    // MoE Shout D=2 (16x8 = 24 T/layer) vs LogUp* (128 * 12 + 2 T = 1,536 + 2 T/layer):
    // floor(1,536 / 22) = 69.
    let moe_shout_crossover_tmax = Some((128 * 12) / (24 - 2));

    ModelBlueprint {
        name: "Llama 4 Maverick 17B-128E Instruct",
        model_id: "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        num_layers,
        dense_layers,
        moe_layers,
        d_model: d_model as usize,
        n_heads_q: 40,
        n_heads_kv: 8,
        d_head: 128,
        vocab_size: vocab_size as usize,
        vocab_padded: vocab_padded as usize,
        irope_layers,
        nope_layers,
        certified_sources,
        uniform_m0_bits: 18,
        total_matrix_params,
        norm_params,
        total_text_params,
        active_matrix_params_with_emb,
        active_matrix_params_no_emb,
        padded_m0_cells,
        dyadic_m0_cells,
        m_cached_b1_codeword_bytes,
        vocab_shout_crossover_tmax,
        moe_shout_crossover_tmax,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama3_1_8b_exact_parameter_and_codeword_accounting() {
        let m = llama3_1_8b();
        assert_eq!(m.certified_sources, 226);
        assert_eq!(m.total_matrix_params, 8_029_995_008);
        assert_eq!(m.total_text_params, 8_030_261_248);
        assert_eq!(m.active_matrix_params_with_emb, 8_029_995_008);
        assert_eq!(m.active_matrix_params_no_emb, 7_504_658_432);
        assert!((m.active_parameter_ratio() - 1.0).abs() < 1e-15);
        assert_eq!(m.padded_m0_cells, 8_858_370_048);
        assert_eq!(m.dyadic_m0_cells, 8_053_063_680);
        assert_eq!(m.m_cached_b1_codeword_bytes, 70_866_960_384);
        assert_eq!(m.vocab_shout_crossover_tmax, 10_147);
        assert!((m.b_sync_passes_per_request(64) - 0.015_625).abs() < 1e-12);
    }

    #[test]
    fn llama4_maverick_400b_exact_parameter_and_irope_accounting() {
        let m = llama4_maverick_17b_128e();
        assert_eq!(m.num_layers, 48);
        assert_eq!(m.certified_sources, 9_578);
        assert_eq!(m.dense_layers, 24);
        assert_eq!(m.moe_layers, 24);
        assert_eq!(m.irope_layers, 36);
        assert_eq!(m.nope_layers, 12);
        assert_eq!(m.total_matrix_params, 400_711_352_320);
        assert_eq!(m.total_text_params, 400_711_848_960);
        assert_eq!(m.active_matrix_params_with_emb, 17_184_194_560);
        assert_eq!(m.active_matrix_params_no_emb, 16_149_708_800);
        assert_eq!(m.vocab_shout_crossover_tmax, 16_822);
        assert_eq!(m.moe_shout_crossover_tmax, Some(69));

        let mut irope_cnt = 0;
        let mut nope_cnt = 0;
        for l in 0..48 {
            match m.attention_kind(l) {
                AttentionKind::IRoPeChunked { chunk_size, .. } => {
                    assert_eq!(chunk_size, 8_192);
                    irope_cnt += 1;
                }
                AttentionKind::NoPeTemperatureScaled { floor_scale } => {
                    assert_eq!(floor_scale, 8_192);
                    nope_cnt += 1;
                }
                AttentionKind::ScaledRoPe { .. } => unreachable!(),
            }
        }
        assert_eq!(irope_cnt, 36);
        assert_eq!(nope_cnt, 12);
    }
}
