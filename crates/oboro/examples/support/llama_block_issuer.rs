//! Scalar receipts for one block, with per-position or shared authenticated weight sources.
use super::*;
use oboro::public_bf16_model::{BlockInputs, MAX_BLOCK_INPUT_BYTES};
use singleton_issuer::{CapturedPosition, IssuanceCounts, RegisteredSlot};
use std::time::{Duration, Instant};

pub(super) fn run(args: &[String], reuse_source: bool) -> Result<()> {
    let [run, private, captures, registry_pin, input_pin, p0, p1, s0, s1, shards @ ..] = args
    else {
        return Err("expected RUN REGISTRATION CAPTURES REGISTRY_PIN INPUT_PIN POS_FIRST POS_END SLOT_FIRST SLOT_END SHARDS...".into());
    };
    let run = Path::new(run);
    let public = run.join("public");
    let registry = ModelRegistry::decode(
        &read_bounded(&public.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let request = BlockInputs::decode(
        &read_bounded(&public.join("input.bin"), MAX_BLOCK_INPUT_BYTES)?,
        sha512_pin::parse_digest(input_pin)?,
    )?;
    let n = request.tokens().len();
    registry.first_block_interactive_bits(n)?;
    let positions = p0.parse::<usize>()?..p1.parse::<usize>()?;
    let slots = s0.parse::<usize>()?..s1.parse::<usize>()?;
    if positions.is_empty() || positions.end > n || slots.is_empty() || slots.end > 7 {
        return Err("worker range outside layer-zero statement".into());
    }
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let gpu = CudaKernelBackend::open(0)?;
    let mut counts = IssuanceCounts::default();
    let mut source_read = Duration::ZERO;
    let mut capture_read = Duration::ZERO;
    let start = Instant::now();
    for slot in slots.clone() {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let t = Instant::now();
        let (weights, logical_sha512) = cp.read_bf16_words(&projection_name(role), rows * k)?;
        source_read += t.elapsed();
        let registered = Path::new(private).join(format!("{slot:03}"));
        let source = RegisteredSlot {
            directory: &registered,
            anchors: registry.tiles(role)?,
            weights: &weights,
            logical_sha512,
        };
        let order: Vec<_> = positions.clone().collect();
        let group_size = if reuse_source { order.len() } else { 1 };
        for group in order.chunks(group_size) {
            let t = Instant::now();
            let captures = group
                .iter()
                .map(|pos| load_capture(&Path::new(captures).join(pos.to_string()), slot, rows, k))
                .collect::<Result<Vec<_>>>()?;
            capture_read += t.elapsed();
            let positions = group
                .iter()
                .zip(&captures)
                .map(|(&position, (input, outputs))| {
                    let receipt_directory = public.join(position.to_string()).join("receipts");
                    fs::create_dir_all(&receipt_directory)?;
                    Ok(CapturedPosition {
                        input,
                        outputs,
                        receipt_directory,
                        context: request.context(&registry, position, slot as u32, 0)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            source.prove(&gpu, &run.join(".receipt-staging"), &positions, &mut counts)?;
        }
    }
    let kind = if reuse_source {
        "llama31_public_source_reuse_block_issuance"
    } else {
        "llama31_public_scalar_block_issuance"
    };
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","positions":{n},"position_range":[{},{}],"slot_range":[{},{}],"base_source_builds":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{},"worker_us":{},"weight_read_us":{},"capture_read_us":{},"base_reconstruction_us":{},"contractions_us":{},"openings_us":{},"encoding_us":{},"publication_us":{}}}"#,
        positions.start,
        positions.end,
        slots.start,
        slots.end,
        counts.base_source_builds,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
        start.elapsed().as_micros(),
        source_read.as_micros(),
        capture_read.as_micros(),
        counts.reconstruct.as_micros(),
        counts.tile_timings.contractions.as_micros(),
        counts.tile_timings.openings.as_micros(),
        counts.tile_timings.encoding.as_micros(),
        counts.publish.as_micros(),
    );
    Ok(())
}
