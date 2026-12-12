//! Only the process holding a run's lock can start or signal its Cargo child.
use std::{
    env,
    fs::{self, File},
    io::{ErrorKind, Write},
    os::unix::{fs::DirBuilderExt, process::ExitStatusExt},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus},
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use rustix::{
    fs::{FlockOperation, flock},
    process::{Pid, Signal, kill_process},
};
use serde_json::{Value, json};

const OWNER: &str = ".bifrost-run";
const STATE: &str = "run-state.json";
const CANCEL: &str = "cleanup.requested";

pub struct Run {
    pub id: String,
    pub dir: PathBuf,
    pub scratch: PathBuf,
    _lock: File,
}

fn lock(dir: &Path, cleanup: bool) -> Result<File> {
    ensure!(!dir.is_symlink(), "refusing symlink at {}", dir.display());
    let lock = File::open(dir).with_context(|| format!("run not launched: {}", dir.display()))?;
    if cleanup {
        // Ask the owner to stop its child and finish writing evidence before removal.
        match File::create_new(dir.join(CANCEL)) {
            Err(e) if e.kind() != ErrorKind::AlreadyExists => return Err(e.into()),
            _ => {}
        }
        flock(&lock, FlockOperation::LockExclusive)?;
    } else {
        flock(&lock, FlockOperation::NonBlockingLockExclusive).context("run already active")?;
        ensure!(!dir.join(CANCEL).exists(), "run has been cleaned up");
    }
    Ok(lock)
}

fn recorded_scratch(dir: &Path) -> Result<Option<PathBuf>> {
    let state: Value = serde_json::from_slice(&fs::read(dir.join(STATE))?)?;
    let scratch = PathBuf::from(
        state["scratch"]
            .as_str()
            .context("missing scratch in run state")?,
    );
    if !scratch.try_exists()? {
        return Ok(None);
    }
    ensure!(
        scratch.canonicalize()? == scratch
            && !dir.starts_with(&scratch)
            && fs::read(scratch.join(OWNER)).ok().as_deref()
                == Some(dir.as_os_str().as_encoded_bytes()),
        "refusing unowned scratch {}",
        scratch.display()
    );
    Ok(Some(scratch))
}

impl Run {
    pub fn create(id: String, dir: PathBuf, root: &Path) -> Result<Self> {
        fs::create_dir_all(dir.parent().unwrap())?;
        fs::create_dir(&dir)
            .with_context(|| format!("cannot create {}, use a fresh run ID", dir.display()))?;
        let lock = lock(&dir, false)?;
        let scratch = env::var_os("BIFROST_VERIFY_SCRATCH")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| env::temp_dir().join(format!("bifrost-verify-{id}")));
        let scratch = std::path::absolute(scratch)?;
        let parent = scratch
            .parent()
            .context("missing scratch parent")?
            .canonicalize()?;
        ensure!(
            !parent.starts_with(root),
            "choose a scratch directory outside the repository"
        );
        let scratch = parent.join(scratch.file_name().context("invalid scratch name")?);
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&scratch)
            .with_context(|| format!("scratch must be a new directory: {}", scratch.display()))?;
        let state = json!({"run_id": id, "repo_root": root, "scratch": scratch});
        if let Err(err) = fs::write(scratch.join(OWNER), dir.as_os_str().as_encoded_bytes())
            .and_then(|_| fs::write(dir.join(STATE), state.to_string()))
        {
            let _ = fs::remove_dir_all(&scratch);
            return Err(err.into());
        }
        Ok(Self {
            id,
            dir,
            scratch,
            _lock: lock,
        })
    }

    pub fn open(id: String, dir: PathBuf) -> Result<Self> {
        let lock = lock(&dir, false)?;
        ensure!(
            dir.join("launch.ok").is_file(),
            "run {id} was not launched successfully"
        );
        let scratch = recorded_scratch(&dir)?.context("scratch missing, launch a new run")?;
        Ok(Self {
            id,
            dir,
            scratch,
            _lock: lock,
        })
    }

    pub fn cleanup(dir: &Path) -> Result<()> {
        if dir.join(STATE).try_exists()? {
            let _lock = lock(dir, true)?;
            if let Some(scratch) = recorded_scratch(dir)? {
                fs::remove_dir_all(&scratch)?;
                println!("ok cleanup removed scratch={}", scratch.display());
            }
        }
        println!("ok cleanup evidence retained under {}", dir.display());
        Ok(())
    }

    pub fn cargo(&self, args: &[&str], output: &Path) -> Result<(i32, String)> {
        let mut log = File::create(output)?;
        let code = match self.run_cargo(args, &log) {
            Ok(code) => code,
            Err(error) => {
                writeln!(log, "error: {error:#}")?;
                1
            }
        };
        Ok((
            code,
            String::from_utf8_lossy(&fs::read(output)?).into_owned(),
        ))
    }

    fn run_cargo(&self, args: &[&str], log: &File) -> Result<i32> {
        ensure!(!self.dir.join(CANCEL).try_exists()?, "cleanup requested");
        let mut child = Command::new("cargo")
            .args(args)
            .env("TMPDIR", &self.scratch)
            .env("CARGO_TERM_COLOR", "never")
            .stdout(log.try_clone()?)
            .stderr(log.try_clone()?)
            .spawn()
            .context("cannot start cargo test")?;
        let pid_file = self.scratch.join("cargo.pid");
        let status = File::create_new(&pid_file)
            .and_then(|mut file| writeln!(file, "{}", child.id()))
            .map_err(anyhow::Error::from)
            .and_then(|_| self.wait(&mut child));
        if status.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_file(pid_file);
        let status = status?;
        Ok(status
            .code()
            .unwrap_or_else(|| 128 + status.signal().unwrap_or(1)))
    }

    fn wait(&self, child: &mut Child) -> Result<ExitStatus> {
        let cancel = self.dir.join(CANCEL);
        let mut sent: Option<Instant> = None;
        loop {
            if let Some(status) = child.try_wait()? {
                return Ok(status);
            }
            if let Some(start) = sent {
                if start.elapsed() >= Duration::from_secs(1) {
                    child.kill()?;
                    return Ok(child.wait()?);
                }
            } else if cancel.try_exists()? {
                // A stale or forged cargo.pid must never authorize a signal.
                kill_process(Pid::from_child(child), Signal::TERM)?;
                sent = Some(Instant::now());
            }
            thread::sleep(Duration::from_millis(25));
        }
    }
}
