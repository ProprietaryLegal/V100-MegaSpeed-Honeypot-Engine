#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pass the CPU process test executable. The first failure has the same
# exit code but a different cause. Only the three that follow should count.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
scratch=$(mktemp -d "${TMPDIR:-/tmp}/watch-test.XXXXXXXX")
exec_case='
    if [[ -e "$1/first" ]]; then
        export WATCH_TEST_CASE=stall
    else
        touch "$1/first"
        export WATCH_TEST_CASE=other
    fi
    exec "$2"
'
start=$SECONDS
status=0
timeout 35 "$here/../serve/supervise" "$scratch" bash -ec "$exec_case" bash "$scratch" "$1" 2>"$scratch/why" || status=$?
cat "$scratch/why"
[[ $status == 70 && $((SECONDS - start)) -ge 15 ]]
[[ $(grep -c '^HONEYPOT-FAULT ' "$scratch"/engine.* | awk -F: '{s+=$NF} END{print s}') == 4 ]]
grep -q 'three times' "$scratch/why"
grep -q 'card 1 head' "$scratch/why"
echo "Supervisor stopped after exactly three matching faults. Logs in $scratch"
