#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# For make_broken.py. one_kind.sh build DIR FILE OUT [KIND [PROGRAM ...]]: the library of the kind in DIR, or of KIND, with FILE in the
# place of its namesake, in DIR or in common/; with these programs alone, if some are named. one_kind.sh code OUT: its kernels as text,
# without what only names the file.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
if [[ -f $root/house.sh ]]; then source "$root/house.sh"; fi
export PATH=${CUDA:-/usr/local/cuda-12.8}/bin:$PATH
if [[ $1 == code ]]; then
  cuobjdump -ptx "$2" | sed -E 's/_GLOBAL__N__[0-9a-f]+_[0-9]+_[a-z]+_cu_[0-9a-z]{8}//g; /^\/\/|identifier|^host/d'
  exit
fi
kind=$(cd "$2" && pwd)
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
cp -r "$kind/.."/*/ "$work"  # a kind may take headers from another
cp "$3" "$(find "$work/${kind##*/}" "$work/common" -maxdepth 1 -name "${3##*/}")"
of=$work/${5:-${kind##*/}} programs=()
if (($# > 5)); then for program in library.cu "${@:6}"; do programs+=("$of/$program"); done; else programs=("$of"/*.cu); fi
libraries=()
if [[ ${of##*/} == multiply ]]; then libraries=(-L"${CUDA:-/usr/local/cuda-12.8}/lib64" -lcublasLt -Xlinker=-rpath,"${CUDA:-/usr/local/cuda-12.8}/lib64"); fi
nvcc -std=c++20 -O3 -I"$work/libc" -gencode arch=compute_70,code=compute_70 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC,-fno-gnu-unique \
  -shared -o "$4" "${programs[@]}" "${libraries[@]}"
