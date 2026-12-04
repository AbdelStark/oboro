use super::*;
use crate::public_bf16_maverick::FfnMatrix::{self, Down, Gate, Up};
use crate::public_bf16_model::digit_tile_templates;
use oboro_ir::native_fp::Bf16DigitGrid;
use oboro_ir::{llama4_maverick_17b_128e, LayerKind};

pub const PROJECTION_COUNT: usize = 433;
pub const NORM_COUNT: usize = 97;
pub const EMBEDDING_SOURCE_ID: u32 = 0x3fff_ffff;

fn part(m: FfnMatrix) -> usize {
    match m {
        Gate => 0,
        Up => 1,
        Down => 2,
    }
}

pub fn projection_slot(role: ProjectionRole) -> Result<usize, OboroError> {
    use ProjectionRole::*;
    let (l, local) = match role {
        Query(l) => (l, 0),
        Key(l) => (l, 1),
        Value(l) => (l, 2),
        AttentionOutput(l) => (l, 3),
        Dense(l, m) if l % 2 == 0 => (l, 4 + part(m)),
        Router(l) if l % 2 == 1 => (l, 4),
        Routed(l, e, m) if l % 2 == 1 && e < 128 => (l, 5 + part(m)),
        Shared(l, m) if l % 2 == 1 => (l, 8 + part(m)),
        Head => return Ok(PROJECTION_COUNT - 1),
        _ => return Err(invalid("invalid Maverick role or active expert")),
    };
    if l >= 48 {
        return Err(invalid("Maverick projection layer outside model"));
    }
    Ok(18 * (l / 2) + 7 * (l % 2) + local)
}

pub fn projection_role(slot: usize, route: &[u8; 24]) -> Result<ProjectionRole, OboroError> {
    use ProjectionRole::*;
    if slot >= PROJECTION_COUNT {
        return Err(invalid("Maverick projection slot outside model"));
    }
    if slot == PROJECTION_COUNT - 1 {
        return Ok(Head);
    }
    let pair = slot / 18;
    let within = slot % 18;
    let odd = within >= 7;
    let l = 2 * pair + usize::from(odd);
    let local = if odd { within - 7 } else { within };
    Ok(match local {
        0 => Query(l),
        1 => Key(l),
        2 => Value(l),
        3 => AttentionOutput(l),
        4..=6 if !odd => Dense(l, [Gate, Up, Down][local - 4]),
        4 => Router(l),
        5..=7 if route[pair] < 128 => Routed(l, route[pair], [Gate, Up, Down][local - 5]),
        8..=10 => Shared(l, [Gate, Up, Down][local - 8]),
        _ => return Err(invalid("registered Maverick expert outside 0..128")),
    })
}

pub fn projection_shape(role: ProjectionRole) -> Result<(usize, usize), OboroError> {
    use ProjectionRole::*;
    projection_slot(role)?;
    let b = llama4_maverick_17b_128e();
    let LayerKind::Dense { d_ff } = b.layer_kind(0) else {
        return Err(invalid("Maverick dense geometry unavailable"));
    };
    let LayerKind::MoE {
        num_routed_experts,
        d_expert,
        ..
    } = b.layer_kind(1)
    else {
        return Err(invalid("Maverick MoE geometry unavailable"));
    };
    let w = b.d_model;
    Ok(match role {
        Query(_) | AttentionOutput(_) => (w, w),
        Key(_) | Value(_) => (b.d_head * b.n_heads_kv, w),
        Dense(_, Down) => (w, d_ff),
        Dense(_, Gate | Up) => (d_ff, w),
        Shared(_, Down) | Routed(_, _, Down) => (w, d_expert),
        Shared(_, Gate | Up) | Routed(_, _, Gate | Up) => (d_expert, w),
        Router(_) => (num_routed_experts, w),
        Head => (b.vocab_size, w),
    })
}

/// Disjoint source IDs fix model, slot and expert. Each source reserves 512
/// tiles (the 38-digit head requires 395) and 16 levels per tile.
pub fn tile_templates(
    role: ProjectionRole,
    grid: Bf16DigitGrid,
    logical_sha512: [u8; 64],
) -> Result<Vec<Bf16ProjectionAnchor>, OboroError> {
    let slot = projection_slot(role)? as u32;
    let code = match role {
        ProjectionRole::Routed(_, id, _) => 1 + u32::from(id),
        _ => 0,
    };
    let (rows, k) = projection_shape(role)?;
    let first = 0x4000_0000 + (129 * slot + code) * 8192;
    Ok(digit_tile_templates(rows, k, grid, logical_sha512, first))
}

pub fn norm_role(index: usize) -> Result<NormRole, OboroError> {
    match index {
        96 => Ok(NormRole::Final),
        0..=95 if index % 2 == 0 => Ok(NormRole::Input(index / 2)),
        0..=95 => Ok(NormRole::PostAttention(index / 2)),
        _ => Err(invalid("Maverick norm outside model")),
    }
}

pub(super) fn norm_slot(role: NormRole) -> Result<usize, OboroError> {
    match role {
        NormRole::Input(l) if l < 48 => Ok(2 * l),
        NormRole::PostAttention(l) if l < 48 => Ok(2 * l + 1),
        NormRole::Final => Ok(96),
        _ => Err(invalid("Maverick norm outside model")),
    }
}
