//! Issue one OBPR v2 per registered layer-zero tile for all positions in a pinned OBBI.
use super::*;
use oboro::core::WireLimits;
use oboro::public_bf16_model::{BlockInputs, MAX_BLOCK_INPUT_BYTES};
use oboro::public_bf16_projection::PublicProjectionContext;
use singleton_files::receipt_name;
use singleton_issuer::{publish_receipt, IssuanceCounts, RegisteredSlot};
use std::time::{Duration, Instant};

impl RegisteredSlot<'_> {
    #[allow(clippy::too_many_arguments)]
    fn prove_joint(
        &self,
        gpu: &dyn GpuKernelBackend,
        staging: &Path,
        receipts: &Path,
        ctx: PublicProjectionContext,
        activations: &[Vec<u16>],
        outputs: &[Vec<u16>],
        counts: &mut IssuanceCounts,
    ) -> Result<()> {
        let limits = WireLimits::default();
        let k = activations
            .first()
            .ok_or("missing joint activations")?
            .len();
        let rows = outputs.first().ok_or("missing joint outputs")?.len();
        if activations.len() != outputs.len()
            || rows.checked_mul(k) != Some(self.weights.len())
            || outputs.iter().any(|r| r.len() != rows)
        {
            return Err("joint capture has inconsistent dimensions".into());
        }
        let mut offset = 0usize;
        for anchor in self.anchors {
            if anchor.k != k || anchor.raw_sha512 != self.logical_sha512 {
                return Err("checkpoint weight differs from sealed joint source".into());
            }
            anchor.joint_receipt_prefix_bytes(activations)?;
            let end = offset
                .checked_add(anchor.rows)
                .filter(|n| *n <= rows)
                .ok_or("joint tile exceeds output extent")?;
            let context = PublicProjectionContext {
                output_row_offset: u32::try_from(offset)?,
                ..ctx
            };
            let dest = receipts.join(receipt_name(context.source_slot, context.output_row_offset));
            let expected: Vec<_> = outputs.iter().map(|r| r[offset..end].to_vec()).collect();
            let verify_saved = || -> Result<()> {
                let bytes = read_bounded(&dest, limits.max_obp_bytes)?;
                if anchor.verify_joint_receipt(&context, activations, &bytes, &limits)? != expected
                {
                    return Err("existing joint receipt conflicts with capture".into());
                }
                Ok(())
            };
            if dest.try_exists()? {
                verify_saved()?;
                counts.receipts_reused += 1;
            } else {
                let start = Instant::now();
                let source = singleton_tiles::reconstruct(
                    gpu,
                    anchor,
                    &self.weights[offset * k..end * k],
                    &self.directory.join(format!("{offset}.salts")),
                )?;
                counts.reconstruct += start.elapsed();
                counts.base_source_builds += 1;
                let start = Instant::now();
                let diagonals = joint_contractions::check_cohort(
                    gpu,
                    anchor,
                    &source.packed,
                    activations,
                    &expected,
                )?;
                counts.tile_timings.contractions += start.elapsed();
                let start = Instant::now();
                let mut encoding = start;
                let frame = anchor.prove_joint_receipt(
                    &context,
                    activations,
                    &expected,
                    &diagonals,
                    gpu,
                    &source.packed,
                    &source.tree,
                    &source.columns,
                    singleton_tiles::successor_salts(anchor)?,
                    &limits,
                    || encoding = Instant::now(),
                )?;
                counts.tile_timings.openings += encoding.duration_since(start);
                counts.tile_timings.encoding += encoding.elapsed();
                counts.receipts_generated += 1;
                let start = Instant::now();
                if publish_receipt(staging, &dest, &frame, verify_saved)? {
                    counts.receipts_published += 1;
                } else {
                    counts.receipts_reused += 1;
                }
                counts.publish += start.elapsed();
            }
            offset = end;
        }
        if offset != rows {
            return Err("joint tile inventory does not cover captured outputs".into());
        }
        Ok(())
    }
}

pub(super) fn run(args: &[String], generation: bool) -> Result<()> {
    let [run, private, captures, registry_pin, rest @ ..] = args else {
        return Err("expected RUN REGISTRATION CAPTURES REGISTRY_PIN and request arguments".into());
    };
    let (requested, rest) = if generation {
        let (count, rest) = rest.split_first().ok_or("missing requested reply length")?;
        (Some(count.parse::<usize>()?), rest)
    } else {
        (None, rest)
    };
    let [input_pin, s0, s1, shards @ ..] = rest else {
        return Err("expected INPUT_PIN SLOT_FIRST SLOT_END SHARDS...".into());
    };
    let run = Path::new(run);
    let public = run.join("public");
    let staging = run.join(".receipt-staging");
    let receipts = public.join("receipts");
    let sidecars = public.join("activations");
    let registry = ModelRegistry::decode(
        &read_bounded(&public.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    enum Cohort {
        Block(BlockInputs),
        Generation(oboro::public_bf16_model::GenerationRequest),
    }
    let (request, n, last_slot, kind) = match requested {
        Some(count) => {
            let r = super::generation::request(&public.join("request.bin"), count, input_pin)?;
            let n = r.inputs().len();
            registry.generation_interactive_bits(n)?;
            (
                Cohort::Generation(r),
                n,
                PROJECTION_COUNT,
                "llama31_public_joint_generation_issuance",
            )
        }
        None => {
            let r = BlockInputs::decode(
                &read_bounded(&public.join("input.bin"), MAX_BLOCK_INPUT_BYTES)?,
                sha512_pin::parse_digest(input_pin)?,
            )?;
            let n = r.tokens().len();
            registry.first_block_joint_interactive_bits(n)?;
            (
                Cohort::Block(r),
                n,
                7,
                "llama31_public_joint_block_issuance",
            )
        }
    };
    let slots = s0.parse::<usize>()?..s1.parse::<usize>()?;
    if slots.is_empty() || slots.end > last_slot {
        return Err("joint worker slot outside the request's graph".into());
    }
    fs::create_dir_all(&receipts)?;
    fs::create_dir_all(&sidecars)?;
    let gpu = CudaKernelBackend::open(0)?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut counts = IssuanceCounts::default();
    let mut source_read = Duration::ZERO;
    let mut capture_read = Duration::ZERO;
    let started = Instant::now();
    for slot in slots.clone() {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let t = Instant::now();
        let (weights, logical_sha512) = cp.read_bf16_words(&projection_name(role), rows * k)?;
        source_read += t.elapsed();
        let t = Instant::now();
        let (inputs, outputs): (Vec<_>, Vec<_>) = (0..n)
            .map(|p| load_capture(&Path::new(captures).join(p.to_string()), slot, rows, k))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        capture_read += t.elapsed();
        let source = RegisteredSlot {
            directory: &Path::new(private).join(format!("{slot:03}")),
            anchors: registry.tiles(role)?,
            weights: &weights,
            logical_sha512,
        };
        source.prove_joint(
            &gpu,
            &staging,
            &receipts,
            match &request {
                Cohort::Block(r) => r.joint_context(&registry, slot as u32, 0)?,
                Cohort::Generation(r) => registry.generation_context(r, slot as u32, 0)?,
            },
            &inputs,
            &outputs,
            &mut counts,
        )?;
        let t = Instant::now();
        let path = sidecars.join(format!("{slot:03}.bf16"));
        let bytes: Vec<_> = inputs
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        publish_receipt(&staging, &path, &bytes, || {
            if read_exact_file(&path, bytes.len())? != bytes {
                return Err("existing public activation conflicts with the capture".into());
            }
            Ok(())
        })?;
        counts.publish += t.elapsed();
    }
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","positions":{n},"position_range":[0,{n}],"slot_range":[{},{}],"base_source_builds":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{},"worker_us":{},"weight_read_us":{},"capture_read_us":{},"base_reconstruction_us":{},"contractions_us":{},"openings_us":{},"encoding_us":{},"publication_us":{}}}"#,
        slots.start,
        slots.end,
        counts.base_source_builds,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
        started.elapsed().as_micros(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16ProjectionContractions;
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::public_bf16_projection::Bf16ProjectionAnchor;

    #[test]
    fn published_joint_frame_replays_on_retry_before_any_reconstruction() {
        let gpu = CpuReferenceGpuBackend;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("oboro-joint-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let level = |level, log_rows, log_cols| LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        };
        let w = [0x3f80, 0x4300, 0x4040, 0x4080, 0xbf80, 0x4000, 0xc300, 0];
        let raw_sha512 = words_sha512(&w);
        let anchor = Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512,
            weight_grid: Bf16DigitGrid::from_words(&w).unwrap(),
            rows: 2,
            k: 4,
            low_output_bits: 1,
            levels: vec![level(0, 1, 3), level(1, 1, 2)],
            source_ids: vec![19, 20],
        };
        let a = singleton_tiles::register_tile(&gpu, &w, anchor, &dir.join("0.salts")).unwrap();
        let anchors = [a];
        let slot = RegisteredSlot {
            directory: &dir,
            anchors: &anchors,
            weights: &w,
            logical_sha512: raw_sha512,
        };
        let ctx = PublicProjectionContext {
            registry_sha512: [5; 64],
            request_sha512: [7; 64],
            source_slot: 2,
            output_row_offset: 0,
        };
        let x = vec![
            vec![0x3f80, 0x3f80, 0, 0x3f80],
            vec![0x4300, 0, 0x3f00, 0xbf80],
        ];
        let expected: Vec<_> = x
            .iter()
            .map(|x| {
                Bf16ProjectionContractions::from_operands(&w, x)
                    .unwrap()
                    .output_bits
            })
            .collect();
        let staging = dir.join("staging");
        let mut counts = IssuanceCounts::default();
        slot.prove_joint(&gpu, &staging, &dir, ctx, &x, &expected, &mut counts)
            .unwrap();
        assert_eq!(
            (counts.base_source_builds, counts.receipts_published),
            (1, 1)
        );
        fs::rename(dir.join("0.salts"), dir.join("offline-base")).unwrap();
        slot.prove_joint(&gpu, &staging, &dir, ctx, &x, &expected, &mut counts)
            .unwrap();
        assert_eq!((counts.base_source_builds, counts.receipts_reused), (1, 1));
        let other_ctx = PublicProjectionContext {
            request_sha512: [8; 64],
            ..ctx
        };
        assert!(slot
            .prove_joint(&gpu, &staging, &dir, other_ctx, &x, &expected, &mut counts)
            .is_err());
        let mut wrong = expected;
        wrong[1][0] ^= 1;
        assert!(slot
            .prove_joint(&gpu, &staging, &dir, ctx, &x, &wrong, &mut counts)
            .is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
