use super::{CertifiedModelSourceLayout, JoinedTailPlan, StorageRegime};
use crate::{IrError, LayerKind};

impl JoinedTailPlan {
    /// Embedding, then Q/K/V/O/gate/up/down for each layer, then the untied head.
    pub fn llama3_1_8b(storage: StorageRegime) -> Result<Self, IrError> {
        let model = crate::blueprint::llama3_1_8b();
        let hidden = model.d_model;
        let kv = model.n_heads_kv * model.d_head;
        let mut sources = Vec::with_capacity(model.certified_sources);
        sources.push(CertifiedModelSourceLayout::transposed_embedding(
            0,
            hidden,
            model.vocab_size,
        )?);
        for layer in 0..model.num_layers {
            let LayerKind::Dense { d_ff } = model.layer_kind(layer) else {
                return Err(super::invalid("expected a dense Llama 3.1 layer"));
            };
            for (output, input, digits) in [
                (hidden, hidden, 2),
                (kv, hidden, 2),
                (kv, hidden, 2),
                (hidden, hidden, 2),
                (d_ff, hidden, 2),
                (d_ff, hidden, 2),
                (hidden, d_ff, 4),
            ] {
                let id = u32::try_from(sources.len())
                    .map_err(|_| super::invalid("weight source ID overflow"))?;
                sources.push(CertifiedModelSourceLayout::projection(
                    id, output, input, digits,
                )?);
            }
        }
        let head_id = u32::try_from(sources.len())
            .map_err(|_| super::invalid("weight source ID overflow"))?;
        sources.push(CertifiedModelSourceLayout::projection(
            head_id,
            model.vocab_size,
            hidden,
            2,
        )?);
        Self::new_checked(sources, storage)
    }
}
