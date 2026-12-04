//! Matched projection-stage benchmark over a registered block and public captures.
//! Each JSON line describes one real tile. Timing keys are elapsed microseconds.
//! These runs produce no INT8 commitment, proof or end-to-end verifier result.
use super::*;
use oboro::core::Sha512;
use oboro::public_bf16_model::{BlockInputs, MAX_BLOCK_INPUT_BYTES};
use std::time::{Duration, Instant};

#[path = "block_arithmetic/quantized.rs"]
mod quantized;

const WEIGHT_DOMAIN: &[u8] = b"OBORO-195-W8A8-weight-rows-v1\0";
const INPUT_DOMAIN: &[u8] = b"OBORO-195-W8A8-activation-rows-v1\0";

fn digest_rows(rows: &[Vec<u16>]) -> String {
    let mut sha = Sha512::new();
    for row in rows {
        sha.update(&word_bytes(row));
    }
    hex(&sha.finalize())
}

/// Same allocation/worker split and input conventions as block-joint. We
/// independently reopen the raw tensors and reconstruct the registered bases
/// outside the BF16 contraction timer. Each W8A8 comparison starts fresh.
pub(super) fn run(args: &[String]) -> Result<()> {
    let [run, private, captures, registry_pin, input_pin, start, end, shards @ ..] = args else {
        return Err("expected RUN REGISTRATION CAPTURES REGISTRY_PIN INPUT_PIN SLOT_FIRST SLOT_END SHARDS...".into());
    };
    let slots = start.parse::<usize>()?..end.parse::<usize>()?;
    if slots.is_empty() || slots.end > 7 {
        return Err("arithmetic control requires a nonempty layer-zero slot range".into());
    }
    let public = Path::new(run).join("public");
    let registry = ModelRegistry::decode(
        &read_bounded(&public.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let request = BlockInputs::decode(
        &read_bounded(&public.join("input.bin"), MAX_BLOCK_INPUT_BYTES)?,
        sha512_pin::parse_digest(input_pin)?,
    )?;
    let t = request.tokens().len();
    let gpu = CudaKernelBackend::open(0)?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    for slot in slots {
        let role = projection_role(slot)?;
        let name = projection_name(role);
        let (rows, k) = projection_shape(role)?;
        let start = Instant::now();
        let (weights, raw_digest) = cp.read_bf16_words(&name, rows * k)?;
        let mut read = start.elapsed();
        let start = Instant::now();
        let (xs, outputs): (Vec<_>, Vec<_>) = (0..t)
            .map(|p| load_capture(&Path::new(captures).join(p.to_string()), slot, rows, k))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let mut capture = start.elapsed();
        let inputs_digest = digest_rows(&xs);
        let mut offset = 0usize;
        for anchor in registry.tiles(role)? {
            let end = offset
                .checked_add(anchor.rows)
                .filter(|&n| n <= rows)
                .ok_or("tile outside registered role")?;
            if anchor.raw_sha512 != raw_digest || anchor.k != k {
                return Err("checkpoint differs from sealed BF16 matrix".into());
            }
            let tile = &weights[offset * k..end * k];
            let expected: Vec<_> = outputs.iter().map(|y| y[offset..end].to_vec()).collect();
            let start = Instant::now();
            let src = singleton_tiles::reconstruct(
                &gpu,
                anchor,
                tile,
                &Path::new(private).join(format!("{slot:03}/{offset}.salts")),
            )?;
            let bf16_setup = start.elapsed();
            let start = Instant::now();
            let diagonals =
                joint_contractions::check_cohort(&gpu, anchor, &src.packed, &xs, &expected)?;
            let bf16_contractions = start.elapsed();
            let diag_count = diagonals.iter().map(Vec::len).sum::<usize>();
            drop(diagonals);
            drop(src);

            let start = Instant::now();
            let w = quantized::Rows::from_rows(tile.chunks_exact(k), k)?;
            let weight_setup = start.elapsed();
            let start = Instant::now();
            let x = quantized::Rows::from_rows(xs.iter().map(Vec::as_slice), k)?;
            let activation_setup = start.elapsed();
            let out = quantized::project(&gpu, &w, &x)?;
            let start = Instant::now();
            let weight_mapping = hex(&w.mapping_digest(WEIGHT_DOMAIN));
            let activation_mapping = hex(&x.mapping_digest(INPUT_DOMAIN));
            let w8_output = digest_rows(&out.words);
            let bf16_output = digest_rows(&expected);
            let equal = out
                .words
                .iter()
                .flatten()
                .zip(expected.iter().flatten())
                .filter(|(l, r)| l == r)
                .count();
            let mapping_hash = start.elapsed();

            println!(concat!(
                "{{\"schema_version\":1,\"kind\":\"llama31_public_block_arithmetic\",",
                "\"registry_sha512\":\"{}\",\"input_sha512\":\"{}\",\"slot\":{},\"source\":\"{}\",",
                "\"offset\":{},\"rows\":{},\"k\":{},\"positions\":{},\"raw_tensor_sha512\":\"{}\",",
                "\"bf16_root\":\"{}\",\"activations_sha512\":\"{}\",\"bf16_outputs_sha512\":\"{}\",",
                "\"w8a8_weight_map_sha512\":\"{}\",\"w8a8_activation_map_sha512\":\"{}\",",
                "\"w8a8_outputs_sha512\":\"{}\",\"bf16_weight_digits\":{},\"bf16_diagonals\":{},",
                "\"paired_operands\":{},\"bf16_checked_words\":{},\"w8a8_cpu_checked_words\":{},",
                "\"w8a8_words_matching_bf16\":{},\"weight_read_us\":{},\"capture_read_us\":{},",
                "\"bf16_registered_base_us\":{},\"bf16_contractions_us\":{},\"w8a8_weight_setup_us\":{},",
                "\"w8a8_activation_setup_us\":{},\"w8a8_packing_us\":{},\"w8a8_backend_us\":{},",
                "\"w8a8_reconstruction_us\":{},\"w8a8_cpu_oracle_us\":{},\"mapping_report_us\":{}}}"
            ),registry_pin,input_pin,slot,name,offset,anchor.rows,k,t,hex(&raw_digest),
                hex(&anchor.root),inputs_digest,bf16_output,weight_mapping,activation_mapping,
                w8_output,anchor.weight_grid.len(),diag_count,t*tile.len(),t*anchor.rows,
                t*anchor.rows,equal,read.as_micros(),capture.as_micros(),bf16_setup.as_micros(),
                bf16_contractions.as_micros(),weight_setup.as_micros(),activation_setup.as_micros(),
                out.packing.as_micros(),out.kernel.as_micros(),out.reconstruction.as_micros(),
                out.cpu_check.as_micros(),mapping_hash.as_micros());
            // Charge the shared full-role file/capture reads once per worker slot.
            read = Duration::ZERO;
            capture = Duration::ZERO;
            offset = end;
        }
        if offset != rows {
            return Err("incomplete registered role coverage".into());
        }
    }
    Ok(())
}
