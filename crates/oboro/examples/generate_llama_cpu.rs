//! CPU surrogate for the frozen slot. Arguments are a new output directory,
//! five consecutive 512-token LE32 prompts and the four public BF16 shards.
#![forbid(unsafe_code)]

use oboro::core::{sha512, Sha512};
use oboro::ir::{llama3_1_8b, native_fp::Bf16DigitGrid};
use oboro::prover::certify::Llama31Bf16Checkpoint;
use oboro::public_bf16_model::{
    norm_name, norm_role, projection_name, projection_role, projection_shape, projection_slot,
    EPSILON_BITS, NORM_COUNT, PROJECTION_COUNT,
};
use oboro::public_bf16_singleton::{
    project_cpu, CausalSequence, NormRole, ProjectionRole, SingletonShape, SingletonSource,
};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Model {
    shape: SingletonShape,
    embeddings: Vec<u16>,
    norms: Vec<(NormRole, Vec<u16>)>,
    weights: Vec<Vec<u16>>,
}

impl Model {
    fn open(paths: &[PathBuf]) -> Result<Self> {
        let shape = SingletonShape::from_blueprint(&llama3_1_8b())?;
        let mut cp = Llama31Bf16Checkpoint::open(paths, 64 << 20)?;
        let mut read = |name: &str, words| cp.read_bf16_words(name, words).map(|p| p.0);
        let embeddings = read(
            "model.embed_tokens.weight",
            shape.vocabulary_size * shape.width,
        )?;
        let mut norms = Vec::new();
        for index in 0..NORM_COUNT {
            let role = norm_role(index)?;
            norms.push((role, read(&norm_name(role), shape.width)?));
        }
        let mut weights = Vec::new();
        for slot in 0..PROJECTION_COUNT {
            let role = projection_role(slot)?;
            let (rows, k) = projection_shape(role)?;
            weights.push(read(&projection_name(role), rows * k)?);
        }
        Ok(Self {
            shape,
            embeddings,
            norms,
            weights,
        })
    }
}

struct Capture<'a> {
    model: &'a Model,
    file: BufWriter<File>,
    hash: Sha512,
    widths: Vec<u8>,
    buf: Vec<u8>,
}

impl SingletonSource for Capture<'_> {
    type Error = Box<dyn std::error::Error>;

    fn embedding(&mut self, token: u32) -> Result<Vec<u16>> {
        let width = self.model.shape.width;
        let start = token as usize * width;
        Ok(self.model.embeddings[start..start + width].to_vec())
    }

    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>> {
        let (_, words) = self
            .model
            .norms
            .iter()
            .find(|(r, _)| *r == role)
            .ok_or("missing norm")?;
        Ok(words.clone())
    }

    fn project(&mut self, role: ProjectionRole, input: &[u16], rows: usize) -> Result<Vec<u16>> {
        let slot = projection_slot(role)?;
        let weights = &self.model.weights[slot];
        if slot != self.widths.len() % PROJECTION_COUNT || rows * input.len() != weights.len() {
            return Err("wrong capture slot or shape".into());
        }
        let result = project_cpu(weights, input)?;
        self.widths
            .push(Bf16DigitGrid::from_words(input)?.len() as u8);
        self.buf.clear();
        self.buf
            .extend(input.iter().chain(&result).flat_map(|w| w.to_le_bytes()));
        self.file.write_all(&self.buf)?;
        #[cfg(feature = "simd-sha512")]
        self.hash
            .update_with::<oboro_sha512_simd::RuntimeSha512>(&self.buf);
        #[cfg(not(feature = "simd-sha512"))]
        self.hash.update(&self.buf);
        Ok(result)
    }
}

fn hex(hash: [u8; 64]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

fn generate(model: &Model, dir: &Path, prompt: &[u8], index: usize) -> Result<()> {
    fs::create_dir(dir)?;
    let mut source = Capture {
        model,
        file: BufWriter::with_capacity(1 << 20, File::create(dir.join("captures.bf16le"))?),
        hash: Sha512::new(),
        widths: Vec::with_capacity(1023 * PROJECTION_COUNT),
        buf: Vec::new(),
    };
    let mut sequence = CausalSequence::new(&model.shape, EPSILON_BITS)?;
    let mut inputs = prompt
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut reply = Vec::with_capacity(512);
    let mut positions = BufWriter::new(File::create(dir.join("positions.json"))?);
    let mut winner = 0;
    let start = Instant::now();
    for p in 0..1023 {
        let input = inputs.next().unwrap_or(winner);
        let result = sequence.append(input, &mut source)?;
        winner = result.token_id;
        if p >= 511 {
            reply.push(winner);
        }
        let logits: Vec<_> = result.logits.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sep = if p == 0 { '[' } else { ',' };
        write!(
            positions,
            r#"{sep}{{"p":{p},"input":{input},"winner":{winner},"logits_sha512":"{}"}}"#,
            hex(sha512(&logits))
        )?;
        if index == 0 && (p < 3 || (p + 1) % 32 == 0) {
            eprintln!("request 00, {} positions in {:.2?}", p + 1, start.elapsed());
        }
    }
    writeln!(positions, "]")?;
    positions.flush()?;
    source.file.flush()?;
    if source.widths.len() != 1023 * PROJECTION_COUNT {
        return Err("incomplete capture".into());
    }
    fs::write(dir.join("activation-grid-widths.u8"), &source.widths)?;
    fs::write(dir.join("reply.json"), format!("{reply:?}\n"))?;
    let emitted: Vec<_> = reply.iter().flat_map(|v| v.to_le_bytes()).collect();
    let summary = format!(
        r#"{{"evidence_class":"cpu_host_surrogate","measured_hardware_claims_permitted":false,"prompt_le32_sha512":"{}","reply_le32_sha512":"{}","capture_sha512":"{}","activation_grid_sha512":"{}"}}"#,
        hex(sha512(prompt)),
        hex(sha512(&emitted)),
        hex(source.hash.finalize()),
        hex(sha512(&source.widths))
    );
    fs::write(dir.join("summary.json"), summary)?;
    eprintln!("request {index:02} complete in {:.2?}", start.elapsed());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    let [out, prompts, shards @ ..] = args.as_slice() else {
        return Err("expected output, prompts.le32 and four shards".into());
    };
    let mut file = File::open(prompts)?;
    let mut bytes = [0; 5 * 512 * 4];
    file.read_exact(&mut bytes)?;
    if file.read(&mut [0])? != 0 || shards.len() != 4 {
        return Err("incorrect prompt or shard count".into());
    }
    let start = Instant::now();
    fs::create_dir(out)?;
    let model = Model::open(shards)?;
    eprintln!("loaded checkpoint in {:.2?}", start.elapsed());
    std::thread::scope(|scope| {
        let jobs: Vec<_> = bytes
            .chunks_exact(512 * 4)
            .enumerate()
            .map(|(i, prompt)| {
                let dir = out.join(format!("{i:02}"));
                let model = &model;
                scope.spawn(move || generate(model, &dir, prompt, i).map_err(|e| e.to_string()))
            })
            .collect();
        for job in jobs {
            job.join().map_err(|_| "generation panicked")??;
        }
        Ok::<(), String>(())
    })?;
    eprintln!("five fresh CPU requests in {:.2?}", start.elapsed());
    Ok(())
}
