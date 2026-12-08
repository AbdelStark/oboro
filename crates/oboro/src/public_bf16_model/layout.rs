//! Registered tensor order and Circle digit layouts for the singleton graph.

use super::{invalid, model_shape, Bf16ProjectionAnchor, NormRole, OboroError, ProjectionRole};
use oboro_ir::native_fp::Bf16DigitGrid;
use oboro_pcs::LigeritoLevelSpec;

pub const PROJECTION_COUNT: usize = 225;
/// Input members of one session group: one per distinct projection input.
pub const ACTIVATION_MEMBERS: usize = 4 * (PROJECTION_COUNT - 1) / 7 + 1;
pub const NORM_COUNT: usize = 65;
pub const EMBEDDING_SOURCE_ID: u32 = 4;
pub const EPSILON_BITS: u32 = 0x3727c5ac;
const TILE_CELLS: usize = 1 << 28;

pub fn projection_role(slot: usize) -> Result<ProjectionRole, OboroError> {
    use ProjectionRole::*;
    if slot == PROJECTION_COUNT - 1 {
        return Ok(Head);
    }
    if slot >= PROJECTION_COUNT {
        return Err(invalid("unknown projection slot"));
    }
    let layer = slot / 7;
    Ok([
        Query(layer),
        Key(layer),
        Value(layer),
        AttentionOutput(layer),
        Gate(layer),
        Up(layer),
        Down(layer),
    ][slot % 7])
}

/// The slot whose session member carries this slot's input. Key and Value take
/// the Query input and Up the Gate input: each pair is one RMSNorm output.
pub fn activation_member(slot: usize) -> Result<usize, OboroError> {
    use ProjectionRole::*;
    Ok(match projection_role(slot)? {
        Key(_) | Up(_) => slot - 1,
        Value(_) => slot - 2,
        _ => slot,
    })
}

/// The slots that carry a session input member, in slot order.
pub fn activation_member_slots() -> impl Iterator<Item = usize> {
    (0..PROJECTION_COUNT).filter(|&slot| activation_member(slot).is_ok_and(|m| m == slot))
}

pub fn projection_slot(role: ProjectionRole) -> Result<usize, OboroError> {
    use ProjectionRole::*;
    let (layer, index) = match role {
        Query(l) => (l, 0),
        Key(l) => (l, 1),
        Value(l) => (l, 2),
        AttentionOutput(l) => (l, 3),
        Gate(l) => (l, 4),
        Up(l) => (l, 5),
        Down(l) => (l, 6),
        Head => return Ok(PROJECTION_COUNT - 1),
    };
    if layer >= (PROJECTION_COUNT - 1) / 7 {
        return Err(invalid("projection role outside model"));
    }
    Ok(7 * layer + index)
}

pub fn projection_name(role: ProjectionRole) -> String {
    use ProjectionRole::*;
    let (layer, suffix) = match role {
        Query(l) => (l, "self_attn.q_proj"),
        Key(l) => (l, "self_attn.k_proj"),
        Value(l) => (l, "self_attn.v_proj"),
        AttentionOutput(l) => (l, "self_attn.o_proj"),
        Gate(l) => (l, "mlp.gate_proj"),
        Up(l) => (l, "mlp.up_proj"),
        Down(l) => (l, "mlp.down_proj"),
        Head => return "lm_head.weight".into(),
    };
    format!("model.layers.{layer}.{suffix}.weight")
}

/// Logical (output rows, input coordinates), excluding dyadic padding.
pub fn projection_shape(role: ProjectionRole) -> Result<(usize, usize), OboroError> {
    use ProjectionRole::*;
    projection_slot(role)?;
    let shape = model_shape()?;
    Ok(match role {
        Query(_) | AttentionOutput(_) => (shape.width, shape.width),
        Key(_) | Value(_) => (shape.kv_heads * shape.head_width, shape.width),
        Gate(_) | Up(_) => (shape.ffn_width, shape.width),
        Down(_) => (shape.width, shape.ffn_width),
        Head => (shape.vocabulary_size, shape.width),
    })
}

pub fn norm_role(index: usize) -> Result<NormRole, OboroError> {
    if index == NORM_COUNT - 1 {
        Ok(NormRole::Final)
    } else if index >= NORM_COUNT {
        Err(invalid("unknown norm slot"))
    } else if index % 2 == 0 {
        Ok(NormRole::Input(index / 2))
    } else {
        Ok(NormRole::PostAttention(index / 2))
    }
}

pub(super) fn norm_slot(role: NormRole) -> Result<usize, OboroError> {
    match role {
        NormRole::Input(l) if l < NORM_COUNT / 2 => Ok(2 * l),
        NormRole::PostAttention(l) if l < NORM_COUNT / 2 => Ok(2 * l + 1),
        NormRole::Final => Ok(NORM_COUNT - 1),
        _ => Err(invalid("norm role outside model")),
    }
}

pub fn norm_name(role: NormRole) -> String {
    match role {
        NormRole::Input(l) => format!("model.layers.{l}.input_layernorm.weight"),
        NormRole::PostAttention(l) => format!("model.layers.{l}.post_attention_layernorm.weight"),
        NormRole::Final => "model.norm.weight".into(),
    }
}

/// Canonical consecutive output-row tiles. Register each root against the
/// indicated physical geometry using the *complete* tensor's SHA-512 and
/// digit grid, including when a tile lacks its tensor's least occupied bit.
pub fn tile_templates(
    role: ProjectionRole,
    grid: Bf16DigitGrid,
    raw_sha512: [u8; 64],
) -> Result<Vec<Bf16ProjectionAnchor>, OboroError> {
    let (total_rows, k) = projection_shape(role)?;
    let slot = projection_slot(role)? as u32;
    Ok(digit_tile_templates(
        total_rows,
        k,
        grid,
        raw_sha512,
        16 + slot * 4096,
    ))
}

// Shared source geometry with one sixteen-ID range reserved per tile. The
// fixed model profile assigns a disjoint range large enough for each role.
pub(crate) fn digit_tile_templates(
    total_rows: usize,
    k: usize,
    grid: Bf16DigitGrid,
    raw_sha512: [u8; 64],
    first_source_id: u32,
) -> Vec<Bf16ProjectionAnchor> {
    let k_bits = k.next_power_of_two().ilog2();
    let digit_bits = grid.len().next_power_of_two().ilog2();
    let tile_rows = TILE_CELLS >> (k_bits + digit_bits);
    let mut anchors = Vec::new();
    for (tile, offset) in (0..total_rows).step_by(tile_rows).enumerate() {
        let rows = tile_rows.min(total_rows - offset);
        let row_bits = rows.next_power_of_two().ilog2();
        let col_bits = 18.min(k_bits + row_bits);
        let low_output_bits = col_bits - k_bits;
        let first_id = first_source_id + tile as u32 * 16;
        let level = |level, log_rows, log_cols| LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            q_queries: if level == 0 { 1500 } else { 1000 },
            blowup_bits: if level == 0 { 1 } else { 2 },
            cap_depth: 6.min(log_cols + 1),
        };
        let mut levels = vec![level(0, digit_bits + row_bits - low_output_bits, col_bits)];
        let mut c = col_bits;
        while c > 8 {
            let r = 4.min(c - 6);
            c -= r;
            levels.push(level(levels.len() as u8, r, c));
        }
        let source_ids = (first_id..first_id + levels.len() as u32).collect();
        anchors.push(Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512,
            weight_grid: grid,
            rows,
            k,
            low_output_bits,
            levels,
            source_ids,
        });
    }
    anchors
}
