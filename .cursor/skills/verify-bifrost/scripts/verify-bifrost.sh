#!/usr/bin/env bash
# Keep the skill entry point and use the same toolchain as scripts/setup.sh.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BIFROST_ROOT="$(cd "${BIFROST_ROOT:-$root}" && pwd)"
export BIFROST_ROOT
exec bash "$root/scripts/cargo.sh" run --quiet --locked \
  --manifest-path tools/verify-bifrost/Cargo.toml -- "$@"
