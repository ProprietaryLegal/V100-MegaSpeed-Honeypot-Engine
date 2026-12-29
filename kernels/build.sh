#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# kernels/build.sh OUT [CARD [KIND]]: OUT/libhoneypot_<kind>.so for every kind, or for the one that is named. CARD is sm_70, the
# V100, unless another is named: compute_70 leaves the last step to the driver, so that the same programs run on a later card
# too: for tests of what they compute, never of how fast they are.
# MORE: more words for the compiler, as -DSTAMPS (links/stamps.cuh).
# Tested with CUDA 12.8 and g++ 13. Set CUDA to the toolkit directory.
set -euo pipefail
kernels=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:?build.sh OUT [CARD [KIND]]}"
out=$(cd "$1" && pwd) card=${2:-sm_70} only=${3:-}
if [[ -n $only && ( ! $only =~ ^[a-z][a-z0-9_]*$ || ! -f "$kernels/$only/doors.def" ) ]]; then
  echo "unknown kind: $only" >&2
  exit 1
fi
if [[ -f "$kernels/../house.sh" ]]; then source "$kernels/../house.sh"; fi
if [[ -z ${CUDA:-} && -x /usr/local/cuda-12.8/bin/nvcc ]]; then CUDA=/usr/local/cuda-12.8; fi
if [[ -n ${CUDA:-} ]]; then
  [[ -x "$CUDA/bin/nvcc" ]] || { echo "No nvcc in $CUDA/bin. Set CUDA to a CUDA 12.x toolkit." >&2; exit 1; }
  export PATH="$CUDA/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo "CUDA 12.x required. Set CUDA or put nvcc on PATH." >&2; exit 1; }
: "${CUDA:=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")}"
version=$(nvcc --version)
if [[ ! $version =~ release[[:space:]]12\.[0-9]+ ]]; then
  echo "Building for Volta requires CUDA 12.x. Found: $version" >&2
  exit 1
fi
if [[ -z $only || $only == multiply ]]; then
  if [[ -z ${CUDA:-} || ! $version =~ release[[:space:]]12\.8, || ! -r $CUDA/lib64/libcublasLt.so ]]; then
    echo 'The multiply kernels need NVIDIA cuBLASLt in CUDA 12.8 ($CUDA/lib64).' >&2
    exit 1
  fi
fi
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT

# Every warning ends the build.
flags=(-std=c++20 -O3 -Ilibc -gencode "arch=compute_70,code=$card" -Wno-deprecated-gpu-targets -Werror all-warnings
  -Xcompiler=-fPIC,-fno-gnu-unique,-Wall,-Wextra,-Werror ${MORE:-})
# So does, on the V100, a kernel that keeps something in the card's memory for each of its threads: it could run in one
# queue only, and none of ours needs it.
[[ $card == sm_70 ]] && flags+=(-Xptxas=-warn-lmem-usage,-Werror)

cd "$kernels"
jobs=()
for file in */*.cu; do
  [[ $file == test/* ]] && continue
  if [[ -n $only && ${file%/*} != "$only" ]]; then continue; fi
  nvcc "${flags[@]}" -c "$file" -o "$work/${file//\//-}.o" &
  jobs+=($!)
done
for job in "${jobs[@]}"; do wait "$job"; done

for def in */doors.def; do
  kind=${def%/*}
  if [[ -n $only && $kind != "$only" ]]; then continue; fi
  echo "{ global: ${kind}_*; local: *; };" > "$work/$kind.map"
  # A library without one of the entries that its doors.def promises is no library.
  entries=$(sed -nE 's/^door +([a-z0-9_]+).*/\1/p' "$def")
  needs=$(printf ",--require-defined=${kind}_%s" doors open why $entries)
  extra=()
  if [[ $kind == multiply ]]; then extra=(-L"$CUDA/lib64" -lcublasLt -Xlinker=-rpath,"$CUDA/lib64"); fi
  # The runtime is linked in; the driver comes with the machine.
  nvcc -shared -cudart=static -Wno-deprecated-gpu-targets -Xlinker=--version-script="$work/$kind.map",--no-undefined"$needs" \
    -Xlinker=-soname="libhoneypot_$kind.so" "$work/$kind"-*.o "${extra[@]}" -o "$work/libhoneypot_$kind.so" -lpthread -ldl -lrt
  mv "$work/libhoneypot_$kind.so" "$out/"
  ls -l "$out/libhoneypot_$kind.so"
done
