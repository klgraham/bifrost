mod doctor;
mod run;

use std::{
    env,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::{self, ExitCode},
};

use anyhow::{Context, Result, bail, ensure};
use chrono::{SecondsFormat, Utc};
use clap::{Args, CommandFactory, Parser};
use serde_json::json;

use doctor::{CRATE, doctor};
use run::Run;

#[derive(Parser)]
#[command(bin_name = "verify-bifrost.sh")]
enum Command {
    /// Check the crate, toolchain, and decoded v3 fixture.
    Doctor,
    /// Compile the tests and reserve a fresh scratch directory.
    Launch(RunId),
    /// Run insert-and-search, persist-v3, api-errors, or batch-build.
    Drive {
        feature: String,
        #[command(flatten)]
        run: RunId,
    },
    /// Stop the run's active Cargo child, remove scratch, and keep evidence.
    Cleanup(RunId),
}

#[derive(Args)]
struct RunId {
    #[arg(long, env = "BIFROST_VERIFY_RUN_ID")]
    run_id: Option<String>,
}

impl RunId {
    fn resolve(self, root: &Path) -> Result<(String, PathBuf)> {
        let id = self.run_id.unwrap_or_else(|| {
            format!("{}-{}", Utc::now().format("%Y%m%dT%H%M%SZ"), process::id())
        });
        ensure!(
            !matches!(id.as_str(), "" | "." | "..")
                && id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
            "invalid run ID, use letters, digits, dots, underscores or hyphens"
        );
        let dir = root
            .join(".cursor/skills/verify-bifrost/artifacts")
            .join(&id);
        Ok((id, dir))
    }
}

struct Step {
    target: &'static [&'static str],
    tests: &'static [&'static str],
}

fn lib(tests: &'static [&'static str]) -> Step {
    Step {
        target: &["--lib"],
        tests,
    }
}

fn steps(feature: &str) -> Result<Vec<Step>> {
    Ok(match feature {
        "insert-and-search" => vec![lib(&[
            "index::tests::insert_and_search",
            "index::tests::cosine_distance_ranking_is_correct",
            "index::tests::empty_and_single_vector_indexes",
        ])],
        "persist-v3" => vec![
            Step {
                target: &["--test", "interoperability"],
                tests: &["writer_matches_v3_fixture", "loads_v3_fixture"],
            },
            lib(&["serialize::tests::save_and_load_round_trip"]),
        ],
        "api-errors" => vec![lib(&[
            "index::tests::dimension_mismatches_return_errors",
            "index::tests::sparse_and_duplicate_external_ids",
            "config::tests::invalid_configs_are_rejected",
        ])],
        "batch-build" => vec![lib(&["index::tests::build_batch_and_search"])],
        _ => bail!("unknown feature {feature:?}, see verify-bifrost.sh drive --help"),
    })
}

fn test_args(manifest: &str) -> Vec<&str> {
    vec![
        "test",
        "--locked",
        "--manifest-path",
        manifest,
        "--all-features",
    ]
}

fn launch(root: &Path, run: Run, manifest: &str) -> Result<i32> {
    let report = run.dir.join("doctor.txt");
    match doctor(root) {
        Ok(info) => fs::write(report, info.report)?,
        Err(e) => {
            fs::write(report, format!("error: {e:#}\n"))?;
            return Err(e.context("doctor failed, skipping compilation"));
        }
    }
    let mut args = test_args(manifest);
    args.push("--no-run");
    let raw = run.dir.join("launch.cargo.txt");
    let mut log = File::create(run.dir.join("launch.txt"))?;
    writeln!(
        log,
        "run_id={}\nscratch={}\ncommand=cargo {}",
        run.id,
        run.scratch.display(),
        args.join(" ")
    )?;
    let (code, output) = run.cargo(&args, &raw)?;
    writeln!(log, "{output}\nexit={code}")?;
    if code != 0 {
        eprintln!("{output}error: cargo test --no-run failed (exit {code})");
        return Ok(code);
    }
    let ready = output
        .lines()
        .find(|line| line.contains("Finished `test` profile"))
        .context("launch output missing Finished `test` profile")?;
    File::create(run.dir.join("launch.ok"))?;
    println!("{ready}");
    println!(
        "ok launch crate={CRATE} run_id={} scratch={}",
        run.id,
        run.scratch.display()
    );
    println!(
        "ok launch evidence={}",
        run.dir.join("launch.txt").display()
    );
    Ok(0)
}

fn drive(root: &Path, run: Run, manifest: &str, feature: &str) -> Result<i32> {
    let steps = steps(feature)?;
    let info = doctor(root)?;
    let dir = run.dir.join(feature);
    fs::create_dir(&dir)
        .with_context(|| format!("cannot create {}, use a fresh run ID", dir.display()))?;
    let transcript = dir.join("cargo-test.txt");
    let mut log = File::create(&transcript)?;
    let mut commands = Vec::new();
    let mut code = 0;
    for (index, step) in steps.iter().enumerate() {
        let n = index + 1;
        let mut args = test_args(manifest);
        args.extend_from_slice(step.target);
        args.extend(["--", "--nocapture"]);
        if step.target == ["--lib"] {
            args.extend(step.tests.iter().map(|t| t.rsplit("::").next().unwrap()));
        }
        writeln!(
            log,
            "===== step {n} =====\ncommand=cargo {}\nTMPDIR={}",
            args.join(" "),
            run.scratch.display()
        )?;
        let raw = dir.join(format!("step-{n}.txt"));
        let (status, output) = run.cargo(&args, &raw)?;
        commands.push(args);
        code = status;
        writeln!(log, "{output}\n===== step {n} exit={code} =====")?;
        if code != 0 {
            eprintln!("{output}");
            break;
        }
        // libtest succeeds even if a filter no longer selects any tests.
        for test in step.tests {
            let proof = format!("test {test} ... ok");
            if !output.lines().any(|line| line == proof) {
                writeln!(log, "error: missing {proof}")?;
                eprintln!("error: missing {proof}");
                code = 1;
            }
        }
        if code != 0 {
            break;
        }
    }
    let meta = json!({
        "feature_id": feature,
        "run_id": run.id,
        "exit_code": code,
        "scratch": run.scratch,
        "repo_root": root,
        "rustc": info.rustc,
        "cargo": info.cargo,
        "cargo_args": commands,
        "captured_at_utc": Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
        "harness": "verify-bifrost.sh",
    });
    fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    let result = if code == 0 { "ok" } else { "failed" };
    println!(
        "{result} drive feature={feature} run_id={} exit={code} evidence={}",
        run.id,
        transcript.display()
    );
    Ok(code)
}

fn execute() -> Result<i32> {
    if env::args_os().len() == 1 {
        Command::command().print_help()?;
        return Ok(0);
    }
    let command = Command::parse();
    let root = env::var_os("BIFROST_ROOT")
        .map_or(env::current_dir()?, PathBuf::from)
        .canonicalize()?;
    let path = root.join("Cargo.toml");
    let manifest = path.to_str().context("non-UTF-8 manifest path")?;
    match command {
        Command::Doctor => print!("{}", doctor(&root)?.report),
        Command::Launch(run) => {
            let (id, dir) = run.resolve(&root)?;
            return launch(&root, Run::create(id, dir, &root)?, manifest);
        }
        Command::Drive { feature, run } => {
            let (id, dir) = run.resolve(&root)?;
            return drive(&root, Run::open(id, dir)?, manifest, &feature);
        }
        Command::Cleanup(run) => Run::cleanup(&run.resolve(&root)?.1)?,
    }
    Ok(0)
}

fn main() -> ExitCode {
    match execute() {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
