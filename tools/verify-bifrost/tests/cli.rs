use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
    time::{Duration, Instant},
};

use serde_json::Value;
use tempfile::TempDir;

const MANIFEST: &str = include_str!("../../../Cargo.toml");
const FIXTURE: &str = include_str!("../../../tests/fixtures/v3.hex");

struct Checkout {
    _temp: TempDir,
    root: PathBuf,
    scratch: PathBuf,
    evidence: PathBuf,
}

fn executable(path: &Path, body: &str) {
    fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

impl Checkout {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path().canonicalize().unwrap();
        let root = base.join("test checkout");
        fs::create_dir_all(root.join("tests/fixtures")).unwrap();
        fs::write(root.join("Cargo.toml"), MANIFEST).unwrap();
        fs::write(root.join("tests/fixtures/v3.hex"), FIXTURE).unwrap();
        fs::write(root.join("tests/interoperability.rs"), "").unwrap();

        // Make Cargo failures deterministic without compiling or mutating the real crate.
        executable(&root.join("rustc"), "echo rustc 1.87.0");
        executable(
            &root.join("cargo"),
            r#"
case "$1" in
    --version) echo cargo 1.87.0; exit 0 ;;
    test) ;;
    *) exit 90 ;;
esac
[ "$4" = "$BIFROST_ROOT/Cargo.toml" ] || exit 91
echo "scratch=$TMPDIR"
echo stderr >&2
case "$MODE" in
    fail) exit 42 ;;
    wait) exec /bin/sleep 30 ;;
    empty) echo "running 0 tests" ;;
    *) echo 'Finished `test` profile' ;;
esac
"#,
        );
        Self {
            _temp: temp,
            scratch: base.join("run scratch"),
            evidence: root.join(".cursor/skills/verify-bifrost/artifacts/check"),
            root,
        }
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_verify-bifrost"));
        cmd.args(args)
            .env("PATH", &self.root)
            .env("BIFROST_ROOT", &self.root)
            .env("BIFROST_VERIFY_SCRATCH", &self.scratch)
            .env("BIFROST_VERIFY_RUN_ID", "check")
            .env_remove("MODE");
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        let out = self.command(args).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        out
    }

    fn fails(&self, args: &[&str], expected: &str) {
        let out = self.command(args).output().unwrap();
        assert!(!out.status.success(), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(expected),
            "{out:?}"
        );
    }

    fn read(&self, path: &str) -> String {
        fs::read_to_string(self.evidence.join(path)).unwrap()
    }
}

#[test]
fn doctor_rejects_bad_hex_length_and_digest() {
    let c = Checkout::new();
    c.run(&["doctor"]);
    for (input, error) in [
        ("zz", "not valid hex"),
        ("00", "1 bytes, expected 220"),
        (&"00".repeat(220), "SHA-256"),
    ] {
        fs::write(c.root.join("tests/fixtures/v3.hex"), input).unwrap();
        c.fails(&["doctor"], error);
    }
    c.fails(&["launch"], "doctor failed");
    c.fails(&["drive", "persist-v3"], "not launched successfully");
    c.run(&["cleanup"]);
    assert!(!c.scratch.exists());
    assert!(c.read("doctor.txt").contains("SHA-256"));
}

#[test]
fn doctor_checks_the_manifest_toolchain_and_interoperability_test() {
    let c = Checkout::new();
    for (from, to, error) in [
        ("bifrost-index", "other", "[package] name"),
        ("0.2.2", "0.2.1", "[package] version"),
        ("1.87", "1.80", "rust-version"),
        ("[lib]", "publish = false\n[lib]", "publishable"),
        ("name = \"bifrost\"", "name = \"other\"", "[lib] name"),
    ] {
        fs::write(c.root.join("Cargo.toml"), MANIFEST.replace(from, to)).unwrap();
        c.fails(&["doctor"], error);
    }
    fs::write(c.root.join("Cargo.toml"), MANIFEST).unwrap();
    fs::remove_file(c.root.join("tests/interoperability.rs")).unwrap();
    c.fails(&["doctor"], "interoperability.rs");
    executable(&c.root.join("rustc"), "echo rustc 1.86.0");
    c.fails(&["doctor"], "rustc 1.86.0 is older");
}

#[test]
fn failed_compile_never_marks_a_run_ready() {
    let c = Checkout::new();
    let out = c.command(&["launch"]).env("MODE", "fail").output().unwrap();
    assert_eq!(out.status.code(), Some(42));
    c.fails(&["drive", "batch-build"], "not launched successfully");
    c.run(&["cleanup"]);
    assert!(!c.scratch.exists());
    assert!(c.read("launch.txt").contains("exit=42"));
}

#[test]
fn launch_requires_the_test_profile_readiness_signal() {
    let c = Checkout::new();
    let out = c
        .command(&["launch"])
        .env("MODE", "empty")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing Finished `test` profile"));
    c.fails(&["drive", "batch-build"], "not launched successfully");
    c.run(&["cleanup"]);
    assert!(!c.scratch.exists());
}

#[test]
fn failed_drive_retains_status_metadata_and_both_streams() {
    let c = Checkout::new();
    c.run(&["launch", "--run-id=check"]);
    c.fails(&["drive", "bogus"], "unknown feature");
    let out = c
        .command(&["drive", "persist-v3"])
        .env("MODE", "fail")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(42));
    assert!(!String::from_utf8_lossy(&out.stdout).contains("ok drive"));
    c.run(&["cleanup"]);
    c.run(&["cleanup"]);
    assert!(!c.scratch.exists());
    let log = c.read("persist-v3/cargo-test.txt");
    assert!(log.contains("exit=42") && log.contains("stderr"));
    assert!(log.contains(&format!("scratch={}", c.scratch.display())));
    let meta: Value = serde_json::from_str(&c.read("persist-v3/meta.json")).unwrap();
    assert_eq!(meta["exit_code"], 42);
    assert_eq!(meta["feature_id"], "persist-v3");
    assert_eq!(meta["run_id"], "check");
    assert_eq!(meta["scratch"], c.scratch.to_str().unwrap());
    assert_eq!(meta["repo_root"], c.root.to_str().unwrap());
    assert_eq!(meta["rustc"], "rustc 1.87.0");
    assert_eq!(meta["cargo"], "cargo 1.87.0");
    assert_eq!(
        meta["cargo_args"][0][3],
        c.root.join("Cargo.toml").to_str().unwrap()
    );
    chrono::DateTime::parse_from_rfc3339(meta["captured_at_utc"].as_str().unwrap()).unwrap();
}

#[test]
fn successful_exit_without_the_required_proof_is_a_failure() {
    let c = Checkout::new();
    c.run(&["launch"]);
    let out = c
        .command(&["drive", "persist-v3"])
        .env("MODE", "empty")
        .output()
        .unwrap();
    assert!(!out.status.success());
    c.run(&["cleanup"]);
    let log = c.read("persist-v3/cargo-test.txt");
    for test in ["loads_v3_fixture", "writer_matches_v3_fixture"] {
        assert!(log.contains(&format!("missing test {test} ... ok")));
    }
}

#[test]
fn cleanup_never_adopts_existing_or_replaced_directories() {
    let c = Checkout::new();
    c.fails(&["cleanup", "--run-id", ".."], "invalid run ID");
    fs::create_dir(&c.scratch).unwrap();
    fs::write(c.scratch.join("keep"), "").unwrap();
    c.fails(&["launch", "--run-id", "other"], "new directory");
    c.run(&["cleanup", "--run-id", "other"]);
    assert!(c.scratch.join("keep").exists());
    fs::rename(&c.scratch, c.scratch.with_extension("saved")).unwrap();
    c.run(&["launch"]);
    fs::rename(&c.scratch, c.scratch.with_extension("original")).unwrap();
    fs::rename(c.scratch.with_extension("saved"), &c.scratch).unwrap();
    c.fails(&["cleanup"], "unowned scratch");
    assert!(c.scratch.join("keep").exists());
}

#[test]
fn cleanup_uses_the_recorded_directory_and_preserves_other_runs() {
    let c = Checkout::new();
    let sibling = c.scratch.with_extension("sibling");
    c.run(&["launch"]);
    let second = c
        .command(&["launch", "--run-id", "sibling"])
        .env("BIFROST_VERIFY_SCRATCH", &sibling)
        .output()
        .unwrap();
    assert!(second.status.success(), "{second:?}");
    fs::write(sibling.join("keep.hnsw"), "").unwrap();
    let cleanup = c
        .command(&["cleanup"])
        .env("BIFROST_VERIFY_SCRATCH", &sibling)
        .output()
        .unwrap();
    assert!(cleanup.status.success(), "{cleanup:?}");
    assert!(!c.scratch.exists());
    assert!(sibling.join("keep.hnsw").is_file());
    c.run(&["cleanup", "--run-id", "sibling"]);
    assert!(!sibling.exists());
}

#[test]
fn cleanup_cancels_the_active_child_even_with_an_unrelated_pid_on_disk() {
    let c = Checkout::new();
    c.run(&["launch"]);
    let mut drive = c
        .command(&["drive", "batch-build"])
        .env("MODE", "wait")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let pid = c.scratch.join("cargo.pid");
    let start = Instant::now();
    while !pid.exists() {
        assert!(start.elapsed() < Duration::from_secs(5));
        thread::sleep(Duration::from_millis(10));
    }
    let mut unrelated = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    fs::write(pid, unrelated.id().to_string()).unwrap();
    c.run(&["cleanup"]);
    let status = drive.wait().unwrap();
    let alive = unrelated.try_wait().unwrap().is_none();
    let _ = unrelated.kill();
    unrelated.wait().unwrap();
    assert!(alive);
    assert_eq!(status.code(), Some(143));
    assert!(!c.scratch.exists());
    assert!(c.read("batch-build/cargo-test.txt").contains("exit=143"));
}
