#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/qwen4.sh [CARD CARD CARD CARD] starts Qwen4 on four 16 or 32 GB V100s with NVLink.
# Card numbers are those of nvidia-smi. The default is 0 1 2 3.
# scripts/qwen4.sh --prepare builds, downloads and packs without opening a card.
# HONEYPOT_HOME holds the build, about 49 GB of weights and their 60 GB pack.
# PICTURES=1 adds the weights for pictures (1 GB more).
# WEIGHTS picks radixark (RadixArk's NVFP4, the default) or pli (PLI Labs' NVFP4). Each has its own files and pack.
# CUDA names the CUDA 12.8 toolkit. PORT defaults to 8000. OPTIONS adds server flags.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
home=$(realpath -m "${HONEYPOT_HOME:-out}")
engine=$home/build/release
weights=$home/weights
case ${WEIGHTS-radixark} in
  radixark) variant=qwen4; source=RadixArk/Qwen4-35B-A3B-NVFP4; revision=b5e5f103d0413640b83981af5b9cb932fd0e6d53 ;;
  pli) variant=qwen4-pli; source=ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4; revision=a0ff974665093491c5a6d92e81f6688b54fea4c7 ;;
  *) echo 'WEIGHTS must be radixark or pli.' >&2; exit 1 ;;
esac
pack=$home/packs/$variant
pass=3840
case ${PICTURES:-0} in
  0) pictures=0 ;;
  1) pictures=1; pass=2048 ;;
  *) echo 'Set PICTURES to 0 or 1.' >&2; exit 1 ;;
esac
if [[ $pictures = 0 && ( -e $pack/pictures.hpk || -L $pack/pictures.hpk ) ]]; then
  echo "Found $pack/pictures.hpk. The server would load pictures on a text start. Use a text pack in $pack." >&2
  exit 1
fi
cards=()
if [[ $# != 1 || $1 != --prepare ]]; then
  [[ $# -gt 0 ]] || set -- 0 1 2 3
  [[ $# = 4 ]] || { echo 'Name four V100s with NVLink or use --prepare.' >&2; exit 1; }
  indices=()
  for card in "$@"; do
    IFS=, read -r index bus name memory used < <(nvidia-smi -i "$card" --query-gpu=index,pci.bus_id,name,memory.total,memory.used --format=csv,noheader,nounits)
    [[ $name == *V100* && $memory -ge 16000 ]] || { echo "Card $card needs a V100 with at least 16 GB." >&2; exit 1; }
    ((used < 1000)) || { echo "Card $card is in use ($used MiB)." >&2; exit 1; }
    indices+=("GPU$index")
    cards+=(--card "${bus// /}")
  done
  nvidia-smi topo -m | awk -v chosen="${indices[*]}" '
    BEGIN { split(chosen, ids); for (i in ids) use[ids[i]] = 1 }
    { gsub(/\033\[[0-9;]*m/, "") } # Some drivers underline the header.
    $1 == "GPU0" && $2 == "GPU1" { for (i=1;i<=NF;i++) if ($i in use) cols[i+1] = 1; next }
    $1 in use { for (i in cols) if ($i ~ /^NV[1-9]/) links++ }
    END { if (links != 12) exit 1 }
  ' || { echo 'Choose four distinct cards with an NVLink between each pair.' >&2; exit 1; }
fi

needed=0
if [[ ! -e $pack ]]; then needed=60; fi
if [[ $pictures = 1 && ! -e $pack-pictures ]]; then needed=$((needed+1)); fi
if ((needed)); then
  room "$weights" "$(missing 49 "$weights/$variant" "$weights/qwen4-drafter")" "$home/packs" "$needed"
  mkdir -p "$weights/$variant/tokenizer-compat"
  fetch "$source" "$revision" "$weights/$variant" "config/$variant.sha256"
  fetch incoai/Qwen4-35B-A3B-DFlash2 c57d1bbcaafd9d1f76926faeec721d46328d4272 "$weights/qwen4-drafter" config/qwen4-drafter.sha256
fi
built "$home"
if [[ ! -e $pack ]]; then
  mkdir -p "$home/packs"
  tmp=$(mktemp -d "$pack.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  threads=$(nproc)
  "$engine/pack" build "$weights/$variant" "$tmp/pack" 4 $((threads < 8 ? threads : 8)) "$weights/qwen4-drafter"
  mv -T "$tmp/pack" "$pack"
  rmdir "$tmp"
  trap - EXIT
fi
files=(rank{0..3}.hpk ple.fp8 tokenizer.json chat_template.jinja generation_config.json tokenizer_config.json)
if [[ $pictures = 1 ]]; then
  if [[ ! -e $pack-pictures ]]; then
    tmp=$(mktemp -d "$pack-pictures.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    # Keep both ways of starting the server without duplicating 60 GB.
    for file in "${files[@]}"; do ln -s "../${pack##*/}/$file" "$tmp/$file"; done
    "$engine/pack" pictures "$weights/$variant" "$tmp" 4
    mv -T "$tmp" "$pack-pictures"
    trap - EXIT
  fi
  pack=$pack-pictures
  files+=(pictures.hpk)
fi
for file in "${files[@]}"; do
  [[ -s $pack/$file ]] || { echo "Incomplete Qwen4 pack. Check $pack/$file." >&2; exit 1; }
done
if [[ ${1:-} = --prepare ]]; then
  "$engine/honeypot" check "$pack" --chats 4 --longest 262144 --pass "$pass" --room $((15833 << 20))
  exit
fi
read -ra extra <<< "${OPTIONS:-}"
exec "$engine/honeypot" serve "$pack" "${cards[@]}" --name qwen4-35b-a3b --port "${PORT:-8000}" --chats 4 --longest 262144 --pass "$pass" "${extra[@]}"
