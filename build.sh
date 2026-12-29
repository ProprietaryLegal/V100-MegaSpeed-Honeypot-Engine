#!/usr/bin/env bash
# Builds and checks the Rust half: build.sh OUT [cargo command, default "build --release"].
set -euo pipefail
out=$(realpath -m "$1"); shift
here=$(dirname "$(realpath "$0")")
if [[ -f "$here/house.sh" ]]; then source "$here/house.sh"; fi
if [[ -n ${RUST:-} ]]; then
  [[ -x "$RUST/bin/cargo" ]] || { echo "No cargo in $RUST/bin" >&2; exit 1; }
  export PATH="$RUST/bin:$PATH"
fi
[ $# -gt 0 ] || set -- build --release
cd "$here"
CARGO_TARGET_DIR="$out" nice -n 10 cargo "$1" --offline -j "${JOBS:-4}" "${@:2}"
