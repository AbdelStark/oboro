use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) struct TestDir(pub(crate) PathBuf);

impl TestDir {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        let base = std::env::temp_dir();
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("oboro-cli-test-{}-{id}", std::process::id()));
            match builder.create(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("creating CLI test directory {}: {err}", path.display()),
            }
        }
    }

    pub(crate) fn run(&self, binary: &str, args: &[&str]) -> Output {
        Command::new(binary)
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap_or_else(|err| panic!("starting {binary}: {err}"))
    }

    pub(crate) fn oboro(&self, args: &[&str]) -> Output {
        self.run(env!("CARGO_BIN_EXE_oboro"), args)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            // Preserve a failing test's original panic during unwinding.
            if !std::thread::panicking() {
                panic!("removing CLI test directory {}: {err}", self.0.display());
            }
        }
    }
}
