#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# For make_broken.py. one.sh build KIND FILE OUT: the library of KIND with FILE in the place of its namesake, there or in common/, all its
# files at the same time (kernels/test/one_kind.sh takes them one after the other). one.sh code OUT: its kernels as text.
set -euo pipefail
kernels=$(cd "$(dirname "$0")/../.." && pwd)
[[ $1 == code ]] && exec bash "$kernels/test/one_kind.sh" "$@"
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
cp -r "$kernels" "$work/kernels"
cp "$3" "$(find "$work/kernels/$2" "$work/kernels/common" -maxdepth 1 -name "${3##*/}")"
"$work/kernels/build.sh" "$work/made" compute_70 "$2" > /dev/null
mv "$work/made/libhoneypot_$2.so" "$4"
