//! Offline profile of clear BF16 operands. Files are contiguous little-endian
//! row-major matrices, each with K columns. The activation matrix is bounded
//! to 256 MiB in RAM. Weights are streamed once in batches of 16 rows.

use oboro_core::Sha512;
use oboro_ir::native_fp::{
    profile_public_bf16_projection, Bf16TieZonePolicy, NativeFpError, PublicBf16ProjectionProfile,
    MAX_NATIVE_DOT_LEN,
};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::ExitCode;

const MAX_ACTIVATION_BYTES: u64 = 256 << 20;
const WEIGHT_BATCH_ROWS: usize = 16;
const USAGE: &str = "usage: profile_bf16 fixture <seed> <regular|sparse|midpoint>\n       profile_bf16 files <k> <fixed|tiered> <input-file> <weight-file>";

#[derive(Debug)]
enum Failure {
    Usage,
    Input(&'static str),
    Arithmetic(NativeFpError),
}

impl From<NativeFpError> for Failure {
    fn from(error: NativeFpError) -> Self {
        Self::Arithmetic(error)
    }
}

fn open_matrix(path: &Path, k: usize, activation: bool) -> Result<(File, usize), Failure> {
    let bad_file = || Failure::Input("expected a readable regular matrix file");
    if !fs::metadata(path).map_err(|_| bad_file())?.is_file() {
        return Err(bad_file());
    }
    let file = File::open(path).map_err(|_| bad_file())?;
    let metadata = file.metadata().map_err(|_| bad_file())?;
    if !metadata.is_file() {
        return Err(bad_file());
    }
    let bytes = metadata.len();
    let row_bytes = (2 * k) as u64;
    if bytes == 0 || bytes % row_bytes != 0 {
        return Err(Failure::Input(
            "matrix length must be a nonzero multiple of 2*K bytes",
        ));
    }
    if activation && bytes > MAX_ACTIVATION_BYTES {
        return Err(Failure::Input("activation matrix exceeds 256 MiB"));
    }
    let rows = usize::try_from(bytes / row_bytes)
        .map_err(|_| Failure::Input("matrix row count exceeds host capacity"))?;
    Ok((file, rows))
}

fn word_buffer(words: usize) -> Result<Vec<u16>, Failure> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(words)
        .map_err(|_| Failure::Input("cannot allocate matrix buffer"))?;
    buffer.resize(words, 0);
    Ok(buffer)
}

fn read_words(file: &mut File, words: &mut [u16], digest: &mut Sha512) -> Result<(), Failure> {
    let mut bytes = [0; 32 * 1024];
    for output in words.chunks_mut(bytes.len() / 2) {
        let data = &mut bytes[..2 * output.len()];
        file.read_exact(data).map_err(|_| {
            Failure::Input("matrix read failed or ended before its declared length")
        })?;
        digest.update(data);
        for (out, pair) in output.iter_mut().zip(data.chunks_exact(2)) {
            *out = u16::from_le_bytes([pair[0], pair[1]]);
        }
    }
    Ok(())
}

fn require_eof(file: &mut File) -> Result<(), Failure> {
    match file.read(&mut [0u8; 1]) {
        Ok(0) => Ok(()),
        Ok(_) => Err(Failure::Input("matrix grew beyond its declared length")),
        Err(_) => Err(Failure::Input("failed to check matrix end")),
    }
}

struct FileProfile {
    profile: PublicBf16ProjectionProfile,
    inputs_sha512: [u8; 64],
    weights_sha512: [u8; 64],
}

fn profile_files(
    k: usize,
    policy: Bf16TieZonePolicy,
    inputs: &Path,
    weights: &Path,
) -> Result<FileProfile, Failure> {
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k) {
        return Err(Failure::Input("K must be between 1 and 16384"));
    }
    let (mut input_file, input_rows) = open_matrix(inputs, k, true)?;
    let (mut weight_file, weight_rows) = open_matrix(weights, k, false)?;
    let outputs = input_rows.checked_mul(weight_rows).ok_or(Failure::Input(
        "projection output count exceeds host capacity",
    ))?;
    let mut inputs_sha512 = Sha512::new();
    let mut weights_sha512 = Sha512::new();
    // input_rows*K words fit by the activation byte limit. The reusable weight
    // batch holds at most 16*16384 words independent of the file's total size.
    let mut a = word_buffer(input_rows * k)?;
    read_words(&mut input_file, &mut a, &mut inputs_sha512)?;
    require_eof(&mut input_file)?;
    let mut w = word_buffer(weight_rows.min(WEIGHT_BATCH_ROWS) * k)?;
    let mut remaining = weight_rows;
    let (mut exact_midpoints, mut interval_fallbacks) = (0, 0);
    while remaining > 0 {
        let n = remaining.min(WEIGHT_BATCH_ROWS);
        let batch = &mut w[..n * k];
        read_words(&mut weight_file, batch, &mut weights_sha512)?;
        let part = profile_public_bf16_projection(&a, batch, k, policy)?;
        // Batches partition the checked Cartesian product of both row counts.
        exact_midpoints += part.exact_midpoints;
        interval_fallbacks += part.interval_fallbacks;
        remaining -= n;
    }
    require_eof(&mut weight_file)?;
    let plan = policy.plan(outputs, interval_fallbacks)?;
    Ok(FileProfile {
        profile: PublicBf16ProjectionProfile {
            input_rows,
            weight_rows,
            reduction_width: k,
            outputs,
            exact_midpoints,
            interval_fallbacks,
            plan,
        },
        inputs_sha512: inputs_sha512.finalize(),
        weights_sha512: weights_sha512.finalize(),
    })
}

struct FixtureRng(u64);

impl FixtureRng {
    fn next(&mut self) -> u64 {
        // SplitMix64. A zero seed is a valid, distinct fixture seed.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn bounded_bf16(&mut self, sparse: bool) -> u16 {
        let bits = self.next();
        if sparse && bits & 7 != 0 {
            return 0;
        }
        let sign = (bits >> 63) as u16;
        let exponent = 124 + ((bits >> 8) % 7) as u16;
        (sign << 15) | (exponent << 7) | ((bits >> 16) as u16 & 127)
    }
}

fn fixture(seed: u64, distribution: &str) -> Result<PublicBf16ProjectionProfile, Failure> {
    let mut rng = FixtureRng(seed);
    let policy = Bf16TieZonePolicy::UniformTiered;
    match distribution {
        "regular" | "sparse" => {
            let sparse = distribution == "sparse";
            let a: Vec<_> = (0..4 * 8).map(|_| rng.bounded_bf16(sparse)).collect();
            let w: Vec<_> = (0..32 * 8).map(|_| rng.bounded_bf16(sparse)).collect();
            Ok(profile_public_bf16_projection(&a, &w, 8, policy)?)
        }
        "midpoint" => {
            // Every pair reduces to ±(1 + 2^-8). Two omitted terms of
            // opposite signs cancel exactly, leaving a true BF16 midpoint.
            let matrix = |rng: &mut FixtureRng, row: [u16; 4], n: usize| {
                let mut words = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    let sign = ((rng.next() >> 63) as u16) << 15;
                    words.extend(row.map(|b| b ^ sign));
                }
                words
            };
            let a = matrix(&mut rng, [0x3f80, 0x3b80, 0x2b80, 0x2b80], 4);
            let w = matrix(&mut rng, [0x3f80, 0x3f80, 0x3f80, 0xbf80], 32);
            Ok(profile_public_bf16_projection(&a, &w, 4, policy)?)
        }
        _ => Err(Failure::Usage),
    }
}

fn hex(digest: &[u8; 64]) -> String {
    let mut result = String::with_capacity(128);
    for b in digest {
        write!(&mut result, "{b:02x}").expect("writing to a String");
    }
    result
}

fn json(profile: &PublicBf16ProjectionProfile, policy: &str, source: &str) -> String {
    let midpoint_rate = profile.exact_midpoints as f64 / profile.outputs as f64;
    let fallback_rate = profile.interval_fallbacks as f64 / profile.outputs as f64;
    format!(
        concat!(
            r#"{{"schema_version":1,"evidence_class":"PublicCpuArithmetic",{},"policy":"{}","#,
            r#""input_rows":{},"weight_rows":{},"reduction_width":{},"outputs":{},"exact_midpoints":{},"#,
            r#""exact_midpoint_rate":{},"interval_fallbacks":{},"interval_fallback_rate":{},"tier":"{:?}","capacity":{}}}"#
        ),
        source,
        policy,
        profile.input_rows,
        profile.weight_rows,
        profile.reduction_width,
        profile.outputs,
        profile.exact_midpoints,
        midpoint_rate,
        profile.interval_fallbacks,
        fallback_rate,
        profile.plan.tier,
        profile.plan.capacity,
    )
}

fn run(args: &[OsString]) -> Result<String, Failure> {
    match args {
        [op, seed, name] if op == "fixture" => {
            let seed = seed
                .to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or(Failure::Usage)?;
            let name = name.to_str().ok_or(Failure::Usage)?;
            let profile = fixture(seed, name)?;
            // fixture only accepts the three literal distribution names.
            let source = format!(r#""source":"fixture","distribution":"{name}","seed":{seed}"#);
            Ok(json(&profile, "tiered", &source))
        }
        [op, k, p, inputs, weights] if op == "files" => {
            let k = k
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or(Failure::Usage)?;
            let (policy, policy_name) = match p.to_str() {
                Some("fixed") => (Bf16TieZonePolicy::FixedComplete, "fixed"),
                Some("tiered") => (Bf16TieZonePolicy::UniformTiered, "tiered"),
                _ => return Err(Failure::Usage),
            };
            let result = profile_files(k, policy, Path::new(inputs), Path::new(weights))?;
            let source = format!(
                r#""source":"files","inputs_sha512":"{}","weights_sha512":"{}""#,
                hex(&result.inputs_sha512),
                hex(&result.weights_sha512)
            );
            Ok(json(&result.profile, policy_name, &source))
        }
        _ => Err(Failure::Usage),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match run(&args) {
        Ok(output) => {
            println!("{output}");
            ExitCode::SUCCESS
        }
        Err(Failure::Usage) => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Err(Failure::Input(reason)) => {
            eprintln!("{reason}");
            ExitCode::FAILURE
        }
        Err(Failure::Arithmetic(error)) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn fixture_entry_point_is_deterministic_and_marks_its_source() {
        let args = ["fixture", "0", "midpoint"].map(OsString::from);
        let output = run(&args).unwrap();
        assert_eq!(output, run(&args).unwrap());
        for item in [
            r#""evidence_class":"PublicCpuArithmetic""#,
            r#""source":"fixture""#,
            r#""seed":0"#,
            r#""exact_midpoints":128"#,
            r#""interval_fallbacks":128"#,
            r#""tier":"Tier3Complete""#,
        ] {
            assert!(output.contains(item));
        }
        for name in ["regular", "sparse"] {
            assert!(run(&["fixture", "3901", name].map(OsString::from)).is_ok());
        }
        for wrong in [["fixture", "x", "midpoint"], ["fixture", "1", "unknown"]] {
            assert!(matches!(
                run(&wrong.map(OsString::from)),
                Err(Failure::Usage)
            ));
        }
        assert!(run(&[]).is_err());
    }

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn streamed_file_entry_checks_all_batches_and_reports_the_original_byte_digests() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = Temp(
            std::env::temp_dir().join(format!("oboro-bf16-profile-{}-{stamp}", std::process::id())),
        );
        fs::create_dir(&dir.0).unwrap();
        let a_file = dir.0.join("activations.bf16");
        let w_file = dir.0.join("weights.bf16");
        let a = [0x3f80u16, 0x3b80, 0x2b80, 0x2b80].repeat(5);
        let mut w = [0x3f80u16, 0x3f80, 0x3f80, 0xbf80].repeat(WEIGHT_BATCH_ROWS + 1);
        // Final (partial) batch has no midpoint or fallback. Include it in the denominator.
        w[4 * WEIGHT_BATCH_ROWS..].fill(0);
        let encode = |words: &[u16]| {
            words
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let ab = encode(&a);
        let wb = encode(&w);
        fs::write(&a_file, &ab).unwrap();
        fs::write(&w_file, &wb).unwrap();
        let args = [
            OsString::from("files"),
            "4".into(),
            "tiered".into(),
            a_file.clone().into_os_string(),
            w_file.clone().into_os_string(),
        ];
        let p =
            profile_public_bf16_projection(&a, &w, 4, Bf16TieZonePolicy::UniformTiered).unwrap();
        let actual = profile_files(4, Bf16TieZonePolicy::UniformTiered, &a_file, &w_file).unwrap();
        assert_eq!(actual.profile, p);
        let output = run(&args).unwrap();
        assert!(output.contains(&hex(&oboro_core::sha512(&ab))));
        assert!(output.contains(&hex(&oboro_core::sha512(&wb))));
        assert!(!output.contains("activations.bf16") && !output.contains("weights.bf16"));
        assert!(!output.contains("seed"));
        let mut fixed = args.clone();
        fixed[2] = "fixed".into();
        assert!(run(&fixed).unwrap().contains(r#""policy":"fixed""#));
        // A nonfinite value in the final batch invalidates the entire report.
        *w.last_mut().unwrap() = 0x7f80;
        fs::write(&w_file, encode(&w)).unwrap();
        assert!(matches!(
            run(&args),
            Err(Failure::Arithmetic(NativeFpError::NonFinite))
        ));
        for bytes in [&[][..], &[0][..], &[0; 6][..]] {
            fs::write(&w_file, bytes).unwrap();
            assert!(matches!(run(&args), Err(Failure::Input(_))));
        }
        let mut wrong = args.clone();
        wrong[1] = "0".into();
        assert!(matches!(run(&wrong), Err(Failure::Input(_))));
        wrong[1] = "4".into();
        wrong[3] = dir.0.clone().into_os_string();
        assert!(matches!(run(&wrong), Err(Failure::Input(_))));
    }
}
