---
name: verify-bifrost
description: >-
  Verify Bifrost, a compact Rust HNSW library, through its public cargo/Rust
  API (HnswIndex insert, cosine-distance search, .hnsw v3 save/load). Use when
  proving library behavior after index, search, or persistence changes, or
  before treating `cargo test --all-features` as green.
---

# Verify Bifrost

This skill drives **Bifrost 0.2.2**, a library crate (`bifrost`) with no web UI,
CLI, or listening port. The user-facing surface is the public Rust API:
`Config`, `HnswIndex::{new, insert, search, build, save, len}`, `SearchHit`,
`load_file` / `LoadedHnsw`, and `bifrost::vector::{dot, cosine_distance,
cosine_similarity}`. Documented verification in `README.md` is
`cargo test --all-features`. The four drives below cover the builder and
mapped files. For snapshot removal, replacement and filtering, run
`cargo test --locked --test filtered` separately.
Competitor benches under `benchmarks/competitors` and the OpenAI FiQA fixture
are out of scope (network, paid, extra native deps).

Run from the checkout root on macOS or Linux. The launcher runs the separate
Rust crate in `tools/verify-bifrost` through `scripts/cargo.sh`. Its first build
may fetch locked dependencies. After [setup](../../../docs/development-environment.md),
set `CARGO_NET_OFFLINE=true` to work offline. Read `features/README.md` first.

Maintenance: keep this map honest with `/maintain-verification-skill`.

## Launch

There is no long-lived server. Launch means compile the test binaries once
into the crate's `target/` and prepare an isolated scratch directory for any
`.hnsw` files (`std::env::temp_dir()` honors `TMPDIR`).

```bash
export BIFROST_VERIFY_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
.cursor/skills/verify-bifrost/scripts/verify-bifrost.sh launch --run-id "$BIFROST_VERIFY_RUN_ID"
```

Ready when the helper exits 0 and stdout contains both:

- `ok launch crate=bifrost-index@0.2.2`
- `Finished \`test\` profile`

Use a fresh run ID each time. Launch refuses to overwrite evidence or adopt
an existing scratch directory. To choose a new directory outside the checkout,
set `BIFROST_VERIFY_SCRATCH` before launch. Later commands read the saved path.

Never drive `target/` leftovers from a different crate. Doctor first when
anything looks off.

## Doctor

Doctor checks the checkout without running tests or creating run artifacts.

```bash
.cursor/skills/verify-bifrost/scripts/verify-bifrost.sh doctor
```

Require all of:

- `cargo` and `rustc` on `PATH`; `rustc` reports a version `>= 1.87.0`
  (`Cargo.toml` `rust-version = "1.87"`, edition 2024).
- Manifest package `name = "bifrost-index"`, `version = "0.2.2"`,
  `[lib] name = "bifrost"` so rustc still resolves `use bifrost::...`.
- `tests/interoperability.rs` and `tests/fixtures/v3.hex` exist.
- Decoded `v3.hex` is exactly 220 bytes with SHA-256
  `70feb12b392eb223c79db095aabb0500b64ba7f1ddf1a2f6030d29aa499466ca`
  (documented in `tests/fixtures/README.md`).
- No listening port is expected; a bound TCP port is **not** a health signal.

Stdout ends with a single `ok doctor ...` line. Non-zero exit means do not drive.

## Drive

After a successful launch, drive each feature once per run ID. Each drive
rechecks the manifest, toolchain, and fixture. A missing test result fails the
drive even if Cargo returns zero.

```bash
.cursor/skills/verify-bifrost/scripts/verify-bifrost.sh drive <feature-id> --run-id "$BIFROST_VERIFY_RUN_ID"
```

The helper also passes `--manifest-path` for the selected checkout.

| Feature file | feature-id | cargo invocation |
| --- | --- | --- |
| `features/insert-and-search.md` | `insert-and-search` | `cargo test --locked --all-features --lib -- --nocapture insert_and_search cosine_distance_ranking_is_correct empty_and_single_vector_indexes` |
| `features/persist-v3.md` | `persist-v3` | `cargo test --locked --all-features --test interoperability -- --nocapture` then `cargo test --locked --all-features --lib -- --nocapture save_and_load_round_trip` |
| `features/api-errors.md` | `api-errors` | `cargo test --locked --all-features --lib -- --nocapture dimension_mismatches_return_errors sparse_and_duplicate_external_ids invalid_configs_are_rejected` |
| `features/batch-build.md` | `batch-build` | `cargo test --locked --all-features --lib -- --nocapture build_batch_and_search` |

Public-API shape these tests exercise (do not replace with private graph setters):

```rust
use bifrost::{load_file, Config, HnswIndex};

let mut index = HnswIndex::new(Config {
    dim: 4,
    rng_seed: Some(42),
    ..Config::default()
})?;
index.insert(100, &[1.0, 0.0, 0.0, 0.0])?;
let hits = index.search(&[0.9998, 0.02, 0.0, 0.0], 10)?;
index.save(&path)?;
let loaded = load_file(&path)?;
```

Treat every test name and flag as literal. Do not add `--ignored`, do not
enable `fiqa-prep`, do not run `cargo bench` or `benchmarks/competitors`.

## Evidence

Proof artifacts live under the skill directory so cleanup cannot eat them:

`.cursor/skills/verify-bifrost/artifacts/<run-id>/` relative to the checkout.

Per drive, expect at least:

- `doctor.txt` — doctor transcript (copied at launch)
- `launch.txt` — compile transcript
- `<feature-id>/cargo-test.txt` — full cargo stdout+stderr
- `<feature-id>/meta.json` — `feature_id`, cargo filters, exit code, rustc/cargo
  versions, scratch path, UTC timestamp
- `run-state.json` — run ID, repository root and scratch path

Proof standards:

- Exercise the public API (the cargo tests above), not `Graph::insert_node` or
  other crate-private construction.
- Capture the command, the `test … ok` / failure lines, and the process exit
  code — not only a final "all passed" summary.
- For persistence, the interoperability writer test must reproduce all 220
  fixture bytes; record that `writer_matches_v3_fixture ... ok` and
  `loads_v3_fixture ... ok` both appear.
- Side effects: any `.hnsw` files must appear only under the run scratch
  `TMPDIR`, never under the repo or `$HOME`.
- Mocks are not used. Skip competitor/FiQA rather than stubbing OpenAI.

## Cleanup

```bash
.cursor/skills/verify-bifrost/scripts/verify-bifrost.sh cleanup --run-id "$BIFROST_VERIFY_RUN_ID"
```

Cleanup checks the run's ownership marker before removing its scratch directory.
If Cargo is active, cleanup asks the running verifier to stop its own child
with `TERM`, then `KILL` if needed, and waits for it to save the transcript.
The scratch file `cargo.pid` is for diagnostics only. Never signal a PID from
that file or kill processes by name.

Cleanup **must not** delete `artifacts/`. After cleanup, confirm
`artifacts/<run-id>/<feature-id>/cargo-test.txt` still exists.

Run cleanup after failed iterations too so crashed writers do not leave
`.hnsw` files in a shared `/tmp`.

## Helpers

Use `BIFROST_ROOT` to check another checkout and save evidence there. For
example, run a single drive with cleanup on exit from the current checkout.

```bash
(
  set -e
  helper=.cursor/skills/verify-bifrost/scripts/verify-bifrost.sh
  export BIFROST_VERIFY_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
  "$helper" doctor
  trap '"$helper" cleanup' EXIT
  "$helper" launch
  "$helper" drive insert-and-search
)
```

`--run-id` may be omitted when `BIFROST_VERIFY_RUN_ID` is already exported.
The helper sets `TMPDIR` to the run's scratch directory for every Cargo test.
