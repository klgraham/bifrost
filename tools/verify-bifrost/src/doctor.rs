use std::{fs, path::Path, process::Command};

use anyhow::{Context, Result, ensure};
use semver::Version;
use sha2::{Digest, Sha256};

pub const CRATE: &str = "bifrost-index@0.3.0";
const MSRV: &str = "1.87";
const SHA256: &str = "70feb12b392eb223c79db095aabb0500b64ba7f1ddf1a2f6030d29aa499466ca";

pub struct Doctor {
    pub cargo: String,
    pub rustc: String,
    pub report: String,
}

fn version(tool: &str) -> Result<(String, Version)> {
    let output = Command::new(tool)
        .arg("--version")
        .output()
        .with_context(|| format!("cannot run {tool} --version, check PATH"))?;
    ensure!(
        output.status.success(),
        "{tool} --version failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let line = String::from_utf8(output.stdout)?.trim().to_owned();
    let mut parts = line.split_whitespace();
    let version = parts
        .next()
        .filter(|name| *name == tool)
        .and_then(|_| parts.next())
        .and_then(|v| Version::parse(v).ok())
        .with_context(|| format!("cannot parse {tool} version from {line:?}"))?;
    ensure!(
        version >= Version::parse(&format!("{MSRV}.0"))?,
        "{tool} {version} is older than rust-version {MSRV}"
    );
    Ok((line, version))
}

fn check_manifest(path: &Path) -> Result<()> {
    let manifest: toml::Table = fs::read_to_string(path)?.parse()?;
    let (name, version) = CRATE.split_once('@').unwrap();
    for (section, key, expected) in [
        ("package", "name", name),
        ("package", "version", version),
        ("package", "rust-version", MSRV),
        ("lib", "name", "bifrost"),
    ] {
        let actual = manifest.get(section).and_then(|s| s.get(key));
        ensure!(
            actual.and_then(toml::Value::as_str) == Some(expected),
            "expected [{section}] {key} = {expected:?}, found {actual:?}"
        );
    }
    if let Some(publish) = manifest["package"].get("publish") {
        ensure!(
            publish.as_bool() == Some(true) || publish.as_array().is_some_and(|a| !a.is_empty()),
            "expected a publishable crate, found publish = {publish:?}"
        );
    }
    Ok(())
}

fn check_fixture(path: &Path) -> Result<()> {
    let mut encoded = fs::read_to_string(path)?;
    encoded.retain(|c| !c.is_whitespace());
    let bytes = hex::decode(encoded).context("v3.hex is not valid hex")?;
    ensure!(
        bytes.len() == 220,
        "decoded fixture is {} bytes, expected 220",
        bytes.len()
    );
    let digest = format!("{:x}", Sha256::digest(bytes));
    ensure!(digest == SHA256, "fixture SHA-256 {digest} != {SHA256}");
    Ok(())
}

pub fn doctor(root: &Path) -> Result<Doctor> {
    let manifest = root.join("Cargo.toml");
    check_manifest(&manifest).with_context(|| manifest.display().to_string())?;
    let (cargo, _) = version("cargo")?;
    let (rustc, compiler) = version("rustc")?;
    let interop = root.join("tests/interoperability.rs");
    ensure!(interop.is_file(), "missing {}", interop.display());
    let fixture = root.join("tests/fixtures/v3.hex");
    check_fixture(&fixture).with_context(|| fixture.display().to_string())?;
    let report = format!(
        "ok cargo={cargo}\nok rustc={rustc}\nok manifest={}\nok fixture={}\n\
         ok doctor crate={CRATE} rust-version={MSRV} rustc={compiler} fixture_bytes=220 fixture_sha256={SHA256}\n",
        manifest.display(),
        fixture.display()
    );
    Ok(Doctor {
        cargo,
        rustc,
        report,
    })
}
