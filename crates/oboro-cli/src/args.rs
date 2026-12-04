//! Shared argument grammar for the three command-line entry points.

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    path::PathBuf,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Program {
    Oboro,
    Prove,
    Verify,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum OutputFormat {
    #[default]
    Text,
    Json,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct Invocation {
    pub command: Command,
    pub format: OutputFormat,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BenchBlueprint {
    Llama8b,
    Maverick,
}

impl BenchBlueprint {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Llama8b => "8b",
            Self::Maverick => "maverick",
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct CandidatePaths {
    pub obm: PathBuf,
    pub statement: PathBuf,
    pub proof: PathBuf,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum Command {
    Help,
    Version,
    Models,
    CompareFlashprove,
    BenchRoofline {
        blueprint: BenchBlueprint,
        batch: u32,
        seq_len: u32,
    },
    BenchMeasured {
        blueprint: Option<BenchBlueprint>,
        batch: Option<u32>,
        seq_len: Option<u32>,
        out_json: Option<PathBuf>,
        candidate: Option<CandidatePaths>,
    },
    InspectCheckpoint {
        shards: Vec<PathBuf>,
    },
    Inspect {
        path: PathBuf,
    },
    Demo {
        init_epoch_store: Option<PathBuf>,
        audit_log: Option<PathBuf>,
        trace: Option<PathBuf>,
        out_obm: Option<PathBuf>,
        out_obp: Option<PathBuf>,
        out_statement: Option<PathBuf>,
    },
    Verify {
        obm: PathBuf,
        proof: PathBuf,
        statement: PathBuf,
    },
    ConfidentialVerify,
    LocalWalNotAllowed,
    Unavailable(&'static str),
}

const PRODUCTION_PROVE_OPTIONS: &[&str] = &[
    "--obm",
    "--shards",
    "--trace",
    "--statement",
    "--regime",
    "--batch-mode",
    "--moe-mode",
    "--backend",
    "--epoch-store",
    "--allow-local-epoch-wal",
];

#[derive(Default)]
struct Options {
    flags: BTreeMap<&'static str, OsString>,
    checkpoint_shards: Vec<PathBuf>,
}

impl Options {
    fn insert(&mut self, name: &'static str, value: OsString) -> Result<(), String> {
        if name == "--shard" {
            self.checkpoint_shards.push(PathBuf::from(value));
            return Ok(());
        }
        if self.flags.insert(name, value).is_some() {
            return Err(format!("duplicate option {name}"));
        }
        Ok(())
    }

    fn has(&self, name: &str) -> bool {
        self.flags.contains_key(name)
    }

    fn require(&self, name: &str) -> Result<&OsString, String> {
        self.flags
            .get(name)
            .ok_or_else(|| format!("missing {name}"))
    }

    fn get_path(&self, name: &str) -> Option<PathBuf> {
        self.flags.get(name).map(PathBuf::from)
    }

    fn one_of(&self, name: &str, values: &[&str]) -> Result<(), String> {
        if let Some(value) = self.flags.get(name) {
            if !values.iter().any(|allowed| value == allowed) {
                return Err(format!("expected {name} {}", values.join("|")));
            }
        }
        Ok(())
    }

    fn number_in(&self, name: &str, min: u32, max: u32) -> Result<(), String> {
        if let Some(value) = self.flags.get(name) {
            let number = value.to_str().and_then(|v| v.parse::<u32>().ok());
            if !matches!(number, Some(n) if (min..=max).contains(&n)) {
                return Err(format!("expected {name} in {min}..={max}"));
            }
        }
        Ok(())
    }
}

fn options(command: &str, args: impl Iterator<Item = OsString>) -> Result<Options, String> {
    let allowed: &[&str] = match command {
        "models" | "compare-flashprove" => &[],
        "inspect" => &["--artifact"],
        "inspect-checkpoint" => &["--shard"],
        "demo" => &[
            "--trace",
            "--out-obm",
            "--out-obp",
            "--out-statement",
            "--init-epoch-store",
            "--audit-log",
            "--allow-local-epoch-wal",
        ],
        "prove" => &[
            "--weights",
            "--out",
            "--out-obm",
            "--out-obp",
            "--out-statement",
        ],
        "verify" => &[
            "--weights",
            "--proof",
            "--statement",
            "--strict-qrom-128",
            "--public-fixture",
        ],
        "commit-model" => &[
            "--checkpoint",
            "--blueprint",
            "--profile",
            "--out-obm",
            "--shard-dir",
            "--blowup",
            "--epochs-p",
        ],
        "bench" => &[
            "--mode",
            "--blueprint",
            "--batch",
            "--seq-len",
            "--suite",
            "--hardware-promote",
            "--out-json",
            "--obm",
            "--statement",
            "--proof",
        ],
        _ => return Err("unknown subcommand".into()),
    };
    let full_prove_options = if command == "prove" {
        PRODUCTION_PROVE_OPTIONS
    } else {
        &[]
    };
    let mut args = args;
    let mut parsed = Options::default();
    let mut positional_only = false;
    while let Some(arg) = args.next() {
        if command == "inspect" {
            if !positional_only && arg == "--" {
                positional_only = true;
                continue;
            }
            if positional_only || !arg.as_encoded_bytes().starts_with(b"-") {
                if arg.is_empty() {
                    return Err("empty artifact path".into());
                }
                parsed.insert("--artifact", arg)?;
                continue;
            }
            if arg == "--json" {
                parsed.insert("--format", "json".into())?;
                continue;
            }
        }

        // Only flag names are ASCII. File paths and URIs retain their original bytes.
        let name = match (command, arg.to_str()) {
            ("inspect", Some("--input")) => "--artifact",
            ("verify", Some("--obm")) => "--weights",
            ("prove", Some("--shard-dir")) => "--shards",
            (_, Some(name)) => name,
            (_, None) => return Err(format!("unexpected argument to {command}")),
        };
        let name = if name == "--format" {
            "--format"
        } else {
            allowed
                .iter()
                .chain(full_prove_options)
                .copied()
                .find(|&n| n == name)
                .ok_or_else(|| format!("unknown option or unexpected argument to {command}"))?
        };
        let value = match name {
            "--strict-qrom-128"
            | "--public-fixture"
            | "--hardware-promote"
            | "--allow-local-epoch-wal" => OsString::new(),
            _ => args
                .next()
                .filter(|value| !value.is_empty() && !value.as_encoded_bytes().starts_with(b"-"))
                .ok_or_else(|| format!("missing value for {name}"))?,
        };
        parsed.insert(name, value)?;
    }
    Ok(parsed)
}

fn fixture(options: &Options, implicit_paths: bool) -> Result<Command, String> {
    let path = |name, alias, default| {
        if options.has(name) && options.has(alias) {
            return Err(format!("conflicting {name} and {alias}"));
        }
        Ok(options
            .get_path(name)
            .or_else(|| options.get_path(alias))
            .or_else(|| implicit_paths.then(|| PathBuf::from(default))))
    };
    let out_obm = path("--out-obm", "--weights", "model.obm")?;
    let out_obp = path("--out-obp", "--out", "proof.obp")?;
    let out_statement = options.get_path("--out-statement");
    let outputs = [&out_obm, &out_obp, &out_statement];
    for (i, path) in outputs.iter().enumerate() {
        if path.is_some() && outputs[..i].contains(path) {
            return Err("output paths must be distinct".into());
        }
    }
    let init_epoch_store = options.get_path("--init-epoch-store");
    let audit_log = options.get_path("--audit-log");
    if audit_log.is_some() && init_epoch_store.is_none() {
        return Err("--audit-log requires --init-epoch-store".into());
    }
    match (
        init_epoch_store.is_some(),
        options.has("--allow-local-epoch-wal"),
    ) {
        (true, false) => return Ok(Command::LocalWalNotAllowed),
        (false, true) => return Err("--allow-local-epoch-wal requires --init-epoch-store".into()),
        _ => {}
    }
    Ok(Command::Demo {
        init_epoch_store,
        audit_log,
        trace: options.get_path("--trace"),
        out_obm,
        out_obp,
        out_statement,
    })
}

fn production_prove(options: &Options) -> Result<Command, String> {
    for name in ["--out-obm", "--out-obp", "--out-statement"] {
        if options.has(name) {
            return Err(format!("fixture option {name} conflicts with full proving"));
        }
    }
    if options.has("--obm") {
        if options.has("--weights") {
            return Err("conflicting --obm and --weights".into());
        }
    } else {
        options.require("--weights")?;
    }
    for name in ["--shards", "--trace", "--statement", "--out"] {
        options.require(name)?;
    }
    if options.has("--allow-local-epoch-wal") && !options.has("--epoch-store") {
        return Err("--allow-local-epoch-wal requires --epoch-store".into());
    }
    options.one_of("--regime", &["m-cached", "m-stream"])?;
    options.one_of("--batch-mode", &["b-sync", "b-async", "sync", "async"])?;
    options.one_of("--moe-mode", &["private-zk", "active-touch"])?;
    options.one_of("--backend", &["cpu", "cuda"])?;
    Ok(Command::Unavailable("prove"))
}

fn commit(options: &Options) -> Result<Command, String> {
    for name in [
        "--checkpoint",
        "--blueprint",
        "--profile",
        "--out-obm",
        "--shard-dir",
    ] {
        options.require(name)?;
    }
    options.one_of("--blueprint", &["8b", "maverick"])?;
    options.one_of("--profile", &["0x01", "0x02", "0x03", "0x04", "0x05"])?;
    options.one_of("--blowup", &["1", "2"])?;
    options.number_in("--epochs-p", 1, u32::MAX)?;
    Ok(Command::Unavailable("commit-model"))
}

fn bench(options: &Options) -> Result<Command, String> {
    let promote = options.has("--hardware-promote");
    let out_json = options.get_path("--out-json");
    if promote != out_json.is_some() {
        return Err("--hardware-promote and --out-json must be supplied together".into());
    }
    let candidate = match (
        options.get_path("--obm"),
        options.get_path("--statement"),
        options.get_path("--proof"),
    ) {
        (None, None, None) => None,
        (Some(obm), Some(statement), Some(proof)) if promote => Some(CandidatePaths {
            obm,
            statement,
            proof,
        }),
        _ => {
            return Err(
                "candidate replay requires promotion and --obm, --statement and --proof".into(),
            )
        }
    };
    if options.has("--suite") {
        if ["--mode", "--blueprint", "--batch", "--seq-len"]
            .iter()
            .any(|n| options.has(n))
        {
            return Err("--suite conflicts with --mode benchmark options".into());
        }
        options.one_of("--suite", &["cpu", "gpu"])?;
        if options.require("--suite")? == "cpu" {
            if promote {
                return Err("hardware promotion requires the GPU suite".into());
            }
            return Ok(Command::Unavailable("CPU profiling suite"));
        }
    } else {
        options.require("--mode")?;
        options.one_of("--mode", &["roofline", "measured-gpu"])?;
    }
    let blueprint = match options.flags.get("--blueprint").map(OsString::as_os_str) {
        None => None,
        Some(s) if s == "8b" => Some(BenchBlueprint::Llama8b),
        Some(s) if s == "maverick" => Some(BenchBlueprint::Maverick),
        _ => return Err("expected --blueprint 8b|maverick".into()),
    };
    options.one_of("--batch", &["1", "24", "64"])?;
    options.number_in("--seq-len", 64, 1_048_576)?;
    let number = |name| {
        options
            .flags
            .get(name)
            .and_then(|v| v.to_str()?.parse().ok())
    };
    let batch = number("--batch");
    let seq_len = number("--seq-len");
    if options
        .flags
        .get("--mode")
        .is_some_and(|mode| mode == "roofline")
    {
        if promote {
            return Err("hardware promotion requires measured-gpu mode".into());
        }
        return Ok(Command::BenchRoofline {
            blueprint: blueprint.ok_or("missing --blueprint")?,
            batch: batch.unwrap_or(1),
            seq_len: seq_len.unwrap_or(64),
        });
    }
    if options.has("--mode") && !promote && blueprint.is_none() {
        return Err("missing --blueprint".into());
    }
    Ok(Command::BenchMeasured {
        blueprint,
        batch,
        seq_len,
        out_json,
        candidate,
    })
}

pub(crate) fn parse(
    program: Program,
    args: impl IntoIterator<Item = OsString>,
) -> Result<Invocation, String> {
    let mut args = args.into_iter().peekable();
    let control = |command| {
        Ok(Invocation {
            command,
            format: OutputFormat::Text,
        })
    };
    let head;
    let name = match program {
        Program::Oboro => {
            let Some(first) = args.next() else {
                return control(Command::Help);
            };
            head = first;
            match head.to_str() {
                Some("help" | "--help" | "-h") if args.peek().is_none() => {
                    return control(Command::Help)
                }
                Some("--version" | "-V") if args.peek().is_none() => {
                    return control(Command::Version)
                }
                Some(
                    name @ ("models" | "compare-flashprove" | "inspect-checkpoint" | "inspect"
                    | "demo" | "prove" | "verify" | "commit-model" | "bench"),
                ) => name,
                _ => return Err("unknown subcommand or unexpected argument".into()),
            }
        }
        Program::Prove => "prove",
        Program::Verify => "verify",
    };
    let requested = match args.peek().and_then(|arg| arg.to_str()) {
        Some("--help" | "-h") => Some(Command::Help),
        Some("--version" | "-V") => Some(Command::Version),
        _ => None,
    };
    if let Some(command) = requested {
        args.next();
        if args.next().is_some() {
            return Err("help or version must be requested alone".into());
        }
        return control(command);
    }
    let opts = options(name, args)?;
    let format = match opts.flags.get("--format").map(OsString::as_os_str) {
        None if name == "bench" && opts.flags.get("--mode").is_some_and(|v| v == "roofline") => {
            OutputFormat::Json
        }
        None => OutputFormat::Text,
        Some(v) if v == OsStr::new("text") => OutputFormat::Text,
        Some(v) if v == OsStr::new("json") => OutputFormat::Json,
        _ => return Err("expected --format text|json".into()),
    };
    let command = match name {
        "models" => Command::Models,
        "compare-flashprove" => Command::CompareFlashprove,
        "inspect-checkpoint" => {
            if opts.checkpoint_shards.is_empty() {
                return Err("inspect-checkpoint requires at least one --shard FILE".into());
            }
            Command::InspectCheckpoint {
                shards: opts.checkpoint_shards,
            }
        }
        "inspect" => Command::Inspect {
            path: opts.require("--artifact")?.into(),
        },
        "demo" => fixture(&opts, false)?,
        "prove" if PRODUCTION_PROVE_OPTIONS.iter().any(|n| opts.has(n)) => production_prove(&opts)?,
        "prove" => fixture(&opts, program == Program::Oboro)?,
        "verify" => {
            let obm = opts.require("--weights")?;
            let proof = opts.require("--proof")?;
            if opts.has("--public-fixture") {
                Command::Verify {
                    obm: obm.into(),
                    proof: proof.into(),
                    statement: opts.require("--statement")?.into(),
                }
            } else {
                Command::ConfidentialVerify
            }
        }
        "commit-model" => commit(&opts)?,
        "bench" => bench(&opts)?,
        _ => unreachable!("checked command"),
    };
    Ok(Invocation { command, format })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_accepts_multiple_explicit_files() {
        let parsed = run(
            Program::Oboro,
            &[
                "inspect-checkpoint",
                "--shard",
                "first",
                "--format",
                "json",
                "--shard",
                "second",
            ],
        )
        .unwrap();
        assert_eq!(
            parsed.command,
            Command::InspectCheckpoint {
                shards: vec!["first".into(), "second".into()]
            }
        );
        assert_eq!(parsed.format, OutputFormat::Json);
        assert!(run(Program::Oboro, &["inspect-checkpoint"]).is_err());
    }

    fn run(program: Program, args: &[&str]) -> Result<Invocation, String> {
        parse(program, args.iter().map(OsString::from))
    }

    #[test]
    fn rejects_unknown_missing_duplicate_and_conflicting_arguments() {
        for args in [
            &["unknown"][..],
            &["models", "--bogus"],
            &["models", "extra"],
            &["models", "--format"],
            &["models", "--format", "yaml"],
            &["models", "--format", "json", "--format", "json"],
            &["demo", "--out-obm", "--out-obp", "proof"],
            &["demo", "--out-obm", "out", "--out-statement", "out"],
            &["inspect", ""],
            &["inspect", "--artifact", ""],
            &["inspect", "--input", "a", "--artifact", "a"],
            &["inspect", "--json", "--format", "text", "artifact"],
            &["inspect", "--json", "--json", "artifact"],
            &["inspect", "first", "--", "second"],
            &["verify", "--obm", "x", "--weights", "x", "--proof", "y"],
            &["verify", "--weights", "x", "--proof"],
            &[
                "verify",
                "--weights",
                "x",
                "--proof",
                "y",
                "--public-fixture",
            ],
            &[
                "verify",
                "--weights",
                "x",
                "--proof",
                "y",
                "--strict-qrom-128",
                "--strict-qrom-128",
            ],
            &["prove", "--out-obm", "x", "--weights", "y"],
            &["prove", "--out", "a", "--out-obp", "b"],
            &["prove", "--out", "model.obm"],
            &["prove", "--out-statement", "--"],
            &["--help", "--bogus"],
            &["models", "--bogus", "--help"],
            &["verify", "--help", "--bogus"],
        ] {
            assert!(run(Program::Oboro, args).is_err(), "{args:?}");
        }
        let error = run(Program::Oboro, &["models", "--sensitive-canary"]).unwrap_err();
        assert!(!error.contains("sensitive-canary"));
        for program in [Program::Prove, Program::Verify] {
            assert!(run(program, &["--bogus"]).is_err());
        }
    }

    #[test]
    fn inspect_accepts_positional_aliases_and_terminator() {
        for args in [&["inspect", "-h"][..], &["--help"]] {
            assert_eq!(run(Program::Oboro, args).unwrap().command, Command::Help);
        }
        for args in [
            &["inspect", "data", "--json"][..],
            &["inspect", "--input", "data", "--format", "json"],
            &["inspect", "--json", "--artifact", "data"],
            &["inspect", "--json", "--", "data"],
        ] {
            assert_eq!(
                run(Program::Oboro, args).unwrap(),
                Invocation {
                    command: Command::Inspect {
                        path: "data".into()
                    },
                    format: OutputFormat::Json,
                }
            );
        }
        assert_eq!(
            run(Program::Oboro, &["inspect", "--", "--json"]).unwrap(),
            Invocation {
                command: Command::Inspect {
                    path: "--json".into()
                },
                format: OutputFormat::Text,
            }
        );
        for program in [Program::Oboro, Program::Prove, Program::Verify] {
            assert_eq!(
                run(program, &["--version"]).unwrap().command,
                Command::Version
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn arbitrary_os_path_bytes_survive_the_parser() {
        use std::os::unix::ffi::OsStringExt;
        let path = OsString::from_vec(vec![0xff, b'm']);
        let invocation = parse(
            Program::Oboro,
            ["inspect".into(), "--input".into(), path.clone()],
        )
        .unwrap();
        assert_eq!(invocation.command, Command::Inspect { path: path.into() });
    }

    #[test]
    fn fixture_preserves_binary_defaults_and_accepts_explicit_outputs() {
        let none = Command::Demo {
            init_epoch_store: None,
            audit_log: None,
            trace: None,
            out_obm: None,
            out_obp: None,
            out_statement: None,
        };
        assert_eq!(run(Program::Prove, &[]).unwrap().command, none);
        assert_eq!(run(Program::Oboro, &["demo"]).unwrap().command, none);
        assert_eq!(
            run(Program::Oboro, &["prove"]).unwrap().command,
            Command::Demo {
                init_epoch_store: None,
                audit_log: None,
                trace: None,
                out_obm: Some("model.obm".into()),
                out_obp: Some("proof.obp".into()),
                out_statement: None,
            }
        );
        let explicit = Command::Demo {
            init_epoch_store: None,
            audit_log: None,
            trace: None,
            out_obm: Some("m".into()),
            out_obp: Some("p".into()),
            out_statement: Some("s".into()),
        };
        let modern = [
            "demo",
            "--out-obm",
            "m",
            "--out-obp",
            "p",
            "--out-statement",
            "s",
        ];
        let legacy = ["--weights", "m", "--out", "p", "--out-statement", "s"];
        assert_eq!(run(Program::Oboro, &modern).unwrap().command, explicit);
        assert_eq!(run(Program::Prove, &legacy).unwrap().command, explicit);
    }

    #[test]
    fn both_verifiers_require_an_external_statement_for_public_verification() {
        for program in [Program::Oboro, Program::Verify] {
            let prefix: &[&str] = if program == Program::Oboro {
                &["verify"]
            } else {
                &[]
            };
            let mut args = prefix.to_vec();
            assert!(run(program, &args).is_err());
            args.push("--help");
            assert_eq!(run(program, &args).unwrap().command, Command::Help);
            args.pop();
            args.extend(["--obm", "m", "--proof", "p", "--strict-qrom-128"]);
            assert_eq!(
                run(program, &args).unwrap().command,
                Command::ConfidentialVerify
            );
            args.push("--public-fixture");
            assert!(run(program, &args).is_err());
            args.extend(["--statement", "s", "--format", "json"]);
            assert_eq!(
                run(program, &args).unwrap(),
                Invocation {
                    command: Command::Verify {
                        obm: "m".into(),
                        proof: "p".into(),
                        statement: "s".into()
                    },
                    format: OutputFormat::Json,
                }
            );
        }
    }

    #[test]
    fn production_proving_never_falls_through_to_the_fixture() {
        let full = [
            "--weights",
            "m",
            "--shards",
            "dir",
            "--trace",
            "trace",
            "--statement",
            "s",
            "--out",
            "p",
        ];
        assert_eq!(
            run(Program::Prove, &full).unwrap().command,
            Command::Unavailable("prove")
        );
        let rfc = [
            "prove",
            "--obm",
            "m",
            "--shard-dir",
            "dir",
            "--trace",
            "trace",
            "--statement",
            "s",
            "--epoch-store",
            "store",
            "--backend",
            "cpu",
            "--batch-mode",
            "sync",
            "--out",
            "p",
        ];
        assert_eq!(
            run(Program::Oboro, &rfc).unwrap().command,
            Command::Unavailable("prove")
        );
        for name in PRODUCTION_PROVE_OPTIONS {
            assert!(run(Program::Prove, &[name, "v"]).is_err(), "{name}");
        }
        for extra in [
            &["--regime", "cached"][..],
            &["--batch-mode", "maybe"],
            &["--moe-mode", "open"],
            &["--backend", "builtin"],
            &["--out-obm", "bad"],
            &["--obm", "m"],
            &["--shard-dir", "dir"],
        ] {
            assert!(run(Program::Prove, &[full.as_slice(), extra].concat()).is_err());
        }
    }

    #[test]
    fn future_commands_validate_both_specified_grammars_before_dispatch() {
        let commit = [
            "commit-model",
            "--checkpoint",
            "c",
            "--blueprint",
            "maverick",
            "--profile",
            "0x05",
            "--out-obm",
            "m",
            "--shard-dir",
            "shards",
        ];
        assert_eq!(
            run(Program::Oboro, &commit).unwrap().command,
            Command::Unavailable("commit-model")
        );
        for extra in [&["--epochs-p", "0"][..], &["--blowup", "3"]] {
            assert!(run(Program::Oboro, &[commit.as_slice(), extra].concat()).is_err());
        }
        let roofline = [
            "bench",
            "--mode",
            "roofline",
            "--blueprint",
            "8b",
            "--batch",
            "64",
            "--seq-len",
            "1048576",
        ];
        assert_eq!(
            run(Program::Oboro, &roofline).unwrap(),
            Invocation {
                command: Command::BenchRoofline {
                    blueprint: BenchBlueprint::Llama8b,
                    batch: 64,
                    seq_len: 1_048_576
                },
                format: OutputFormat::Json
            }
        );
        for selector in [["--suite", "gpu"], ["--mode", "measured-gpu"]] {
            let args = [
                "bench",
                selector[0],
                selector[1],
                "--hardware-promote",
                "--out-json",
                "report.json",
            ];
            assert_eq!(
                run(Program::Oboro, &args).unwrap().command,
                Command::BenchMeasured {
                    blueprint: None,
                    batch: None,
                    seq_len: None,
                    out_json: Some("report.json".into()),
                    candidate: None
                }
            );
        }
        for bad in [
            &["bench", "--mode", "roofline"][..],
            &[
                "bench",
                "--mode",
                "roofline",
                "--blueprint",
                "8b",
                "--seq-len",
                "63",
            ],
            &["bench", "--suite", "gpu", "--mode", "roofline"],
            &["bench", "--suite", "gpu", "--hardware-promote"],
            &["bench", "--suite", "gpu", "--out-json", "report.json"],
            &["bench", "--suite", "tpu"],
            &[
                "bench",
                "--suite",
                "cpu",
                "--hardware-promote",
                "--out-json",
                "report",
            ],
            &[
                "bench",
                "--suite",
                "gpu",
                "--obm",
                "m",
                "--proof",
                "p",
                "--statement",
                "s",
            ],
            &[
                "bench",
                "--mode",
                "measured-gpu",
                "--hardware-promote",
                "--out-json",
                "report",
                "--proof",
                "p",
            ],
            &[
                "bench",
                "--mode",
                "roofline",
                "--blueprint",
                "8b",
                "--hardware-promote",
                "--out-json",
                "report",
            ],
        ] {
            assert!(run(Program::Oboro, bad).is_err(), "{bad:?}");
        }
    }
}
