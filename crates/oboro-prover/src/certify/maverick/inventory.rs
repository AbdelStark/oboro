//! Expected physical parameters in the upstream text, vision and projector modules.
use super::ShardError;

pub(super) fn visit(
    mut tensor: impl FnMut(&str, &[u64]) -> Result<(), ShardError>,
) -> Result<(), ShardError> {
    tensor("language_model.model.embed_tokens.weight", &[202048, 5120])?;
    tensor("language_model.model.norm.weight", &[5120])?;
    tensor("language_model.lm_head.weight", &[202048, 5120])?;
    for l in 0..48 {
        let prefix = format!("language_model.model.layers.{l}");
        for name in ["input_layernorm", "post_attention_layernorm"] {
            tensor(&format!("{prefix}.{name}.weight"), &[5120])?;
        }
        for (name, rows) in [
            ("q_proj", 5120),
            ("k_proj", 1024),
            ("v_proj", 1024),
            ("o_proj", 5120),
        ] {
            tensor(&format!("{prefix}.self_attn.{name}.weight"), &[rows, 5120])?;
        }
        let ff = format!("{prefix}.feed_forward");
        let (base, inner) = if l % 2 == 0 {
            (ff, 16384)
        } else {
            tensor(&format!("{ff}.router.weight"), &[128, 5120])?;
            tensor(&format!("{ff}.experts.gate_up_proj"), &[128, 5120, 16384])?;
            tensor(&format!("{ff}.experts.down_proj"), &[128, 8192, 5120])?;
            (format!("{ff}.shared_expert"), 8192)
        };
        for name in ["gate_proj", "up_proj"] {
            tensor(&format!("{base}.{name}.weight"), &[inner, 5120])?;
        }
        tensor(&format!("{base}.down_proj.weight"), &[5120, inner])?;
    }
    tensor("multi_modal_projector.linear_1.weight", &[5120, 4096])?;
    tensor("vision_model.class_embedding", &[1408])?;
    tensor("vision_model.patch_embedding.linear.weight", &[1408, 588])?;
    tensor("vision_model.positional_embedding_vlm", &[577, 1408])?;
    tensor("vision_model.vision_adapter.mlp.fc1.weight", &[4096, 5632])?;
    tensor("vision_model.vision_adapter.mlp.fc2.weight", &[4096, 4096])?;
    for norm in ["layernorm_pre", "layernorm_post"] {
        for p in ["weight", "bias"] {
            tensor(&format!("vision_model.{norm}.{p}"), &[1408])?;
        }
    }
    for l in 0..34 {
        let base = format!("vision_model.model.layers.{l}");
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            for p in ["weight", "bias"] {
                tensor(&format!("{base}.{norm}.{p}"), &[1408])?;
            }
        }
        for (name, rows, k) in [
            ("self_attn.q_proj", 1408, 1408),
            ("self_attn.k_proj", 1408, 1408),
            ("self_attn.v_proj", 1408, 1408),
            ("self_attn.o_proj", 1408, 1408),
            ("mlp.fc1", 5632, 1408),
            ("mlp.fc2", 1408, 5632),
        ] {
            tensor(&format!("{base}.{name}.weight"), &[rows, k])?;
            tensor(&format!("{base}.{name}.bias"), &[rows])?;
        }
    }
    Ok(())
}
