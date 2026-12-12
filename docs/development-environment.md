# Bifrost development environment

The environment uses Rust 1.87.0 from `rust-toolchain.toml`. The library, verifier
and competitor benchmark each have a checked-in Cargo lockfile. The library's
minimum supported Rust version remains 1.87.
The competitor crate includes USearch's native C/C++ backend. On Linux,
`scripts/cargo.sh` selects GCC for compilation and linking, matching CI.
On ARM64 Linux with GCC 12, the wrapper disables NumKong's optional NEON
dot-product kernel because GCC cannot compile its dispatch code. On macOS
the wrapper uses the active Xcode SDK unless you set `SDKROOT`.

## Local setup

On macOS, install Xcode Command Line Tools first. On Ubuntu or
Debian, setup installs missing compiler tools with `apt-get`, using `sudo` when
needed. Setup installs Rust through rustup when missing. Downloads require
internet access and write to the user's Cargo and rustup caches.

Run from the repository root:

```bash
bash scripts/setup.sh
bash scripts/verify-environment.sh
```

Setup fetches all three locked dependency graphs and builds the library tests,
the verifier, both benchmarks, and the optional FiQA preparation binary.
Rerunning setup refreshes dependencies for the current checkout. Offline
verification runs formatting, Clippy, tests, the four public API checks and
both synthetic benchmarks. No API key, dataset download, or embedding call is
needed.

The [verification skill](../.cursor/skills/verify-bifrost/SKILL.md) launches
the Rust tool in `tools/verify-bifrost`. The tool records the command, exit
status and test output for each drive. After cleanup, inspect
`.cursor/skills/verify-bifrost/artifacts/<run-id>/persist-v3/cargo-test.txt`
for both `writer_matches_v3_fixture ... ok` and `loads_v3_fixture ... ok`.
Each drive keeps its own `meta.json` alongside that transcript.

In Codex desktop's local environment settings for Bifrost, set the setup script
to `bash scripts/setup.sh`. Add actions with these commands:

| Action | Command |
| --- | --- |
| Verify environment | `bash scripts/verify-environment.sh` |
| Distance benchmark | `bash scripts/cargo.sh bench --locked --bench distance` |
| Competitor benchmark | `bash scripts/cargo.sh run --locked --release --manifest-path benchmarks/competitors/Cargo.toml` |

Codex can save local environment settings under `.codex` for sharing through Git.
See [OpenAI's local environment documentation](https://developers.openai.com/codex/app/local-environments).

Use `scripts/cargo.sh` for manual Cargo commands to preserve the Linux compiler
settings and find rustup's Cargo in a fresh shell. Setup's shell exports do not
need to persist between sessions.

## Codex cloud

The cloud environment is an account setting. Repository scripts do not register
it automatically. Make these files available on the GitHub branch before using
the commands below. Cloud cache preparation may use the default branch, so put
the setup files there before enabling this shared environment.

In [Codex environment settings](https://chatgpt.com/codex/settings/environments),
create or edit the environment for `klgraham/bifrost`:

| Field | Value |
| --- | --- |
| Name | `Bifrost` |
| Container image | `universal` |
| Setup mode | Manual |
| Setup script | `bash scripts/setup.sh` |
| Maintenance script | `bash scripts/setup.sh` |
| Agent internet access | Off for the synthetic benchmarks and tests |
| Environment variables | None required |
| Secrets | None required |

Run the environment's setup test. Then start a cloud task on a branch containing
these files and ask it to run `bash scripts/verify-environment.sh`. Check for
passing tests and output tables for Bifrost, hnsw_rs, and USearch. A local run
does not verify the cloud container.

Setup runs with network access and fills the caches needed by offline commands.
Maintenance repeats setup after the requested branch is checked out, covering
changes to any lockfile. Reset the environment cache if its installed state
becomes incompatible. These settings follow
[OpenAI's cloud environment documentation](https://learn.chatgpt.com/docs/environments/cloud-environment).

## Benchmark runs

The verification script uses 500 synthetic vectors, 64 dimensions, 10 queries,
and one timed repetition. Its output proves execution, not a stable performance
baseline. Run larger comparisons on a quiet machine and record the hardware,
compiler, parameters, and output. Cloud CPU allocation and contention can vary.

The distance benchmark defaults to one million iterations. Override with
`BIFROST_BENCH_ITERATIONS`. The competitor benchmark defaults to 10,000 vectors,
384 dimensions, 100 queries, and five repetitions. For example:

```bash
HNSW_BENCH_VECTORS=1000 HNSW_BENCH_QUERIES=20 \
  bash scripts/cargo.sh run --offline --locked --release \
  --manifest-path benchmarks/competitors/Cargo.toml
```

Other controls include `HNSW_BENCH_DIMENSIONS`, `HNSW_BENCH_REPETITIONS`,
`HNSW_BENCH_K`, `HNSW_BENCH_M`, `HNSW_BENCH_EF_CONSTRUCTION`,
`HNSW_BENCH_EF_SEARCH`, `HNSW_BENCH_EF_SEARCHES` as a comma-separated list,
and `HNSW_BENCH_SEED`.

For existing embeddings, set `HNSW_BENCH_FIXTURE` to a fixture directory. The
benchmark writes a Bifrost snapshot under that directory's `indexes/` folder.
Keep generated datasets outside the repository.

The optional preparation binary downloads BEIR FiQA and normally calls OpenAI
to generate paid embeddings. Setup only compiles it. Inspect its options with:

```bash
bash scripts/cargo.sh run --offline --locked --release \
  --manifest-path benchmarks/competitors/Cargo.toml --features fiqa-prep \
  --bin prepare-fiqa -- --help
```

Run preparation separately when needed. `--download-only` downloads the corpus
without embeddings. Embedding generation needs `OPENAI_API_KEY` and network
access. Cloud secrets are available only during setup, so they are not available
to an ordinary agent-phase preparation command. Reusing an existing fixture
allows offline benchmark execution.

## Reproducing setup without Python

These checks use a copy of the tracked files, empty tool caches and a PATH
without either interpreter. They leave the host installation alone. Start in
the repository root in Bash with the verifier files tracked.

```bash
set -euo pipefail
work="$(mktemp -d)"
git ls-files -z | COPYFILE_DISABLE=1 tar -cf "$work/src.tar" --null -T -
cat > "$work/check.sh" <<'CHECK'
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
check_path() {
  if command -v python || command -v python3; then
    echo "Unexpected interpreter on PATH" >&2
    exit 1
  fi
}
check_path
for pass in fresh repeat; do
  bash scripts/setup.sh
  check_path
done
CHECK
```

On macOS (tested on Apple silicon with macOS 27.2.1), give the subprocess a
temporary home and a directory of system tools. Rustup may warn that the
temporary home differs from the account's home.

```bash
mkdir "$work"/{source,bin,mac-home,tmp}
tar -xf "$work/src.tar" -C "$work/source"
for tool in /bin/* /usr/bin/* /usr/sbin/* /sbin/*; do
  name=${tool##*/}
  case "$name" in python*|pip*|pydoc*|idle*|2to3*) continue ;; esac
  if [[ -f "$tool" && -x "$tool" && ! -e "$work/bin/$name" ]]; then
    ln -s "$tool" "$work/bin/$name"
  fi
done
(
  cd "$work/source"
  env -i HOME="$work/mac-home" PATH="$work/bin" TMPDIR="$work/tmp" \
    bash -ec 'source "$1"; bash scripts/verify-environment.sh; check_path' _ "$work/check.sh"
)
```

For a local equivalent of cloud setup and maintenance, use an empty Linux
container. Disconnect it before verification. These commands copy the
evidence out before the container exits. Run with `linux/arm64` and
`debian:bookworm-slim` for the ARM64 Debian check.

```bash
container=$(docker run --rm -d --platform linux/amd64 -w /bifrost ubuntu:24.04 sleep 7200)
docker cp - "$container:/bifrost" < "$work/src.tar"
docker cp "$work/check.sh" "$container:/tmp/check.sh"
docker exec "$container" bash /tmp/check.sh
docker network disconnect bridge "$container"
docker exec "$container" bash -ec '
  export PATH="$HOME/.cargo/bin:$PATH"
  if command -v python || command -v python3; then exit 1; fi
  bash scripts/verify-environment.sh
'
docker cp "$container:/bifrost/.cursor/skills/verify-bifrost/artifacts" "$work/evidence"
docker stop "$container"
```
