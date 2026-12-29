#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# broken.sh DIR FILE OUT: as kernels/test/one_kind.sh, with the headers of the other kinds in the same tree. A changed file that is not of this kind is one of draft.
set -euo pipefail
house=$(cd "$(dirname "$0")/../../.." && pwd)/house.sh
if [[ -f $house ]]; then source "$house"; fi
CUDA=${CUDA:-/usr/local/cuda-12.8}
kind=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cp -R "$kind"/../*/ "$work/"
name=${2##*/} into=links
[ -e "$kind/$name" ] || into=draft
cp "$2" "$work/$into/$name"
"$CUDA/bin/nvcc" -std=c++20 -O3 -gencode arch=compute_70,code=compute_70 -Wno-deprecated-gpu-targets \
    -Xcompiler=-fPIC,-fno-gnu-unique -shared -o "$3" "$work"/links/*.cu
