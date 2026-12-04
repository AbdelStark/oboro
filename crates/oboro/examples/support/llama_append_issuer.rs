//! Issue scalar receipts for one absolute position under a verified prefix.
use super::*;
use singleton_issuer::{CapturedPosition, IssuanceCounts, RegisteredSlot};
use std::time::Instant;

pub(super) fn run(args: &[String]) -> Result<()> {
    let [directory, private, captures, registry_pin, session, prefix_pin, position, winner, logits, first, end, shards @ ..] =
        args
    else {
        return Err("expected RUN REGISTRATION CAPTURES REGISTRY_PIN SESSION PREFIX_PIN POSITION CLAIM LOGITS_SHA512 FIRST END SHARDS...".into());
    };
    let run = Path::new(directory);
    let public = run.join("public");
    let (registry, prefix, claim) = append_files::load(
        &public,
        registry_pin,
        session,
        prefix_pin,
        position,
        winner,
        logits,
    )?;
    let slots = first.parse::<usize>()?..end.parse::<usize>()?;
    if slots.is_empty() || slots.end > PROJECTION_COUNT {
        return Err("append worker range outside the 225 registered roles".into());
    }
    let gpu = CudaKernelBackend::open(0)?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let receipts = public.join("receipts");
    fs::create_dir_all(&receipts)?;
    let capture = Path::new(captures).join(prefix.position().to_string());
    let mut counts = IssuanceCounts::default();
    let started = Instant::now();
    for slot in slots.clone() {
        let role = projection_role(slot)?;
        let (rows, width) = projection_shape(role)?;
        let (weights, logical_sha512) = cp.read_bf16_words(&projection_name(role), rows * width)?;
        let (input, outputs) = load_capture(&capture, slot, rows, width)?;
        RegisteredSlot {
            directory: &Path::new(private).join(format!("{slot:03}")),
            anchors: registry.tiles(role)?,
            weights: &weights,
            logical_sha512,
        }
        .prove(
            &gpu,
            &run.join(".receipt-staging"),
            &[CapturedPosition {
                input: &input,
                outputs: &outputs,
                receipt_directory: receipts.clone(),
                context: registry.append_context(&prefix, claim, slot as u32, 0)?,
            }],
            &mut counts,
        )?;
    }
    println!(
        r#"{{"kind":"llama31_public_append_issuance","position":{},"slot_range":[{},{}],"base_source_builds":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{},"worker_us":{}}}"#,
        prefix.position(),
        slots.start,
        slots.end,
        counts.base_source_builds,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
        started.elapsed().as_micros(),
    );
    Ok(())
}
