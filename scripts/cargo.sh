#!/usr/bin/env bash
# Keep the native benchmark compiler choice consistent in every shell.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
if [[ "$(uname -s)" == Linux ]]; then
  export CC=gcc CXX=g++
  export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C linker=gcc"
  # GCC 12 accepts NumKong's probe but cannot inline vdotq_s32 in its ARM dispatch build.
  if [[ "$(uname -m)" == aarch64 && "$(gcc -dumpversion)" == 12 ]]; then
    export NK_TARGET_NEONSDOT="${NK_TARGET_NEONSDOT:-0}"
  fi
elif [[ "$(uname -s)" == Darwin && -z "${SDKROOT:-}" ]]; then
  # Keep the SDK paired with the active linker when Xcode and CLT differ.
  SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
  export SDKROOT
fi
exec cargo "$@"
