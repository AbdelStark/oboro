use oboro::prover::certify::maverick::{ExpertMatrix, MaverickBf16Catalog, MaverickRange};
use oboro::public_bf16_maverick::{FfnMatrix, ProjectionRole};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn shard_name(shard: u16) -> String {
    format!("model-{shard:05}-of-00055.safetensors")
}

fn fetch_script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/fetch-maverick-bf16.py")
}

pub(super) struct WeightCache {
    pub(super) dir: PathBuf,
    pub(super) catalog: MaverickBf16Catalog,
    fetch_active: bool,
    require_audit: bool,
    pub(super) checked_banks: BTreeSet<u16>,
}

impl WeightCache {
    pub(super) fn open(dir: PathBuf, fetch_active: bool, require_audit: bool) -> Result<Self> {
        let catalog = MaverickBf16Catalog::open(&dir.join("catalog"))?;
        Ok(Self {
            dir,
            catalog,
            fetch_active,
            require_audit,
            checked_banks: BTreeSet::new(),
        })
    }
    pub(super) fn verify_common(&self) -> Result<()> {
        // The pinned LFS digests identify whole upstream files. Verify the trusted,
        // immutable worker cache again before consuming ordinary matrix ranges.
        if !Command::new("python3")
            .arg(fetch_script())
            .arg("verify-common")
            .arg(&self.dir)
            .status()?
            .success()
        {
            return Err("ordinary Maverick checkpoint authentication failed".into());
        }
        Ok(())
    }
    pub(super) fn projection(
        &mut self,
        role: ProjectionRole,
    ) -> Result<(MaverickRange, Vec<u16>, [u8; 64])> {
        Ok(match role {
            ProjectionRole::Routed(layer, expert, mat) => self.routed(layer, expert, mat)?,
            _ => {
                let name = role
                    .tensor_name()
                    .ok_or("projection role has no physical tensor")?;
                let r = self.catalog.tensor(&name)?;
                let (w, h) = self.ordinary(&r)?;
                (r, w, h)
            }
        })
    }

    pub(super) fn ordinary(&self, range: &MaverickRange) -> Result<(Vec<u16>, [u8; 64])> {
        Ok(range.read_from_shard(&self.dir.join("common").join(shard_name(range.shard)))?)
    }

    fn routed(
        &mut self,
        layer: usize,
        expert: u8,
        matrix: FfnMatrix,
    ) -> Result<(MaverickRange, Vec<u16>, [u8; 64])> {
        let (part, kind) = match matrix {
            FfnMatrix::Gate => (ExpertMatrix::Gate, "gate_up"),
            FfnMatrix::Up => (ExpertMatrix::Up, "gate_up"),
            FfnMatrix::Down => (ExpertMatrix::Down, "down"),
        };
        let range = self.catalog.expert(layer, expert, part)?;
        let path = self
            .dir
            .join("experts")
            .join(format!("layer-{layer:02}-expert-{expert:03}-{kind}.bf16"));
        if !path.try_exists()? && self.fetch_active {
            let mut fetch = Command::new("python3");
            fetch
                .arg(fetch_script())
                .arg("expert")
                .arg(&self.dir)
                .arg(layer.to_string())
                .arg(expert.to_string());
            if self.require_audit {
                fetch.arg("--require-audit");
            }
            if !fetch.status()?.success() {
                return Err("failed to fetch selected Maverick expert".into());
            }
        }
        let (words, digest) = range.read_words(&path)?;
        let tape = self
            .dir
            .join("bank-audit")
            .join(format!("{}.sha512", shard_name(range.shard)));
        if tape.try_exists()? {
            let bytes = read_expert_tape(&tape)?;
            let index = 64 * usize::from(expert);
            if digest != bytes[index..index + 64] {
                return Err("expert SHA-512 disagrees with audited parent shard".into());
            }
            self.checked_banks.insert(range.shard);
        } else if self.require_audit {
            return Err("missing audited expert digest tape".into());
        }
        Ok((range, words, digest))
    }
}

fn read_expert_tape(path: &Path) -> Result<[u8; 8192]> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    if file.metadata()?.len() != 8192 {
        return Err("expected exactly 128 expert digests".into());
    }
    let mut tape = [0; 8192];
    file.read_exact(&mut tape)?;
    if file.read(&mut [0])? != 0 {
        return Err("excess expert digest bytes".into());
    }
    Ok(tape)
}
