use super::*;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct TestDir(PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Holder(Child);

impl Drop for Holder {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn contender_acquires_lock_after_holder_is_killed() -> io::Result<()> {
    const WORKER: &str = "OBORO_FILE_LOCK_TEST_HOLDER";
    const TIMEOUT: Duration = Duration::from_secs(10);
    if std::env::var_os(WORKER).is_some() {
        let journal = File::open("journal")?;
        lock_exclusive(&journal)?;
        File::create_new("held")?;
        // The parent either kills us while we hold the lock or closes the pipe.
        io::stdin().read_exact(&mut [0])?;
        return Ok(());
    }

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("oboro-flock-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&path)?;
    let dir = TestDir(path);
    let contender = File::create_new(dir.0.join("journal"))?;
    let mut holder = Holder(
        Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "tests::contender_acquires_lock_after_holder_is_killed",
            ])
            .current_dir(&dir.0)
            .env(WORKER, "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()?,
    );
    let start = Instant::now();
    while !dir.0.join("held").try_exists()? {
        assert!(
            holder.0.try_wait()?.is_none(),
            "holder exited before locking"
        );
        assert!(start.elapsed() < TIMEOUT, "holder failed to acquire lock");
        thread::sleep(Duration::from_millis(10));
    }

    // A nonblocking shared lock must conflict even though this descriptor was
    // opened before the holder started. This probe needs no scheduling delay.
    const LOCK_SH: c_int = 1;
    const LOCK_NB: c_int = 4;
    assert_eq!(
        apply_lock(&contender, LOCK_SH | LOCK_NB)
            .unwrap_err()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    let (done, result) = mpsc::channel();
    let waiter = thread::spawn(move || {
        done.send(lock_exclusive(&contender)).unwrap();
    });
    assert!(matches!(
        result.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    holder.0.kill()?;
    assert!(!holder.0.wait()?.success());
    result
        .recv_timeout(TIMEOUT)
        .expect("waiting contender stayed blocked")?;
    waiter.join().unwrap();
    Ok(())
}
