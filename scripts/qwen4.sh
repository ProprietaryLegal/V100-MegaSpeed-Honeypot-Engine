#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/qwen4.sh CARD                  starts Qwen4 on one 32 GB V100 (no NVLink needed).
# scripts/qwen4.sh [CARD CARD CARD CARD] starts Qwen4 on four 16 or 32 GB V100s with NVLink (default: 0 1 2 3).
# Card numbers are those of nvidia-smi. Two and three cards are refused.
# scripts/qwen4.sh --prepare [1|4] builds, downloads and packs without opening a card (--prepare alone means four).
# HONEYPOT_HOME holds the build (about 1 GB), 49 GB of shared weights and the pack (46 GB for one card, 60 GB for four).
# PICTURES=1 adds the picture weights on four cards (1 GB more; not supported on one card).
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
prepare=0
if [[ ${1:-} == --prepare ]]; then
  prepare=1
  if [[ $# == 1 ]]; then
    n=4
  elif [[ $# == 2 && ( $2 == 1 || $2 == 4 ) ]]; then
    n=$2
  else
    echo 'Name one 32 GB V100 or four V100s with NVLink, or use --prepare [1|4].' >&2; exit 1
  fi
else
  [[ $# -gt 0 ]] || set -- 0 1 2 3
  if [[ ( $# != 1 && $# != 4 ) || $1 == -* ]]; then
    echo 'Name one 32 GB V100 or four V100s with NVLink, or use --prepare [1|4].' >&2; exit 1
  fi
  n=$#
fi
if [[ $n == 1 ]]; then
  pack=$home/packs/$variant-one
else
  pack=$home/packs/$variant
fi
# Checked with `honeypot check` on the 1-card IncoAI pack at default V100 room (32,210.5 MiB, 12-bit dense weights):
#   pass=3840: 1/2/4/8 chats -> 308,672 / 294,160 / 274,096 / 233,952 tokens (4 chats fits 262,144; 8 does not).
#   A V100 itself gives the server 130 MiB less: 268,640 tokens with 4 chats (its start line, MEASURED 2027-01-01).
#   pass=4096: 1/2/4/8 chats -> 303,456 / 288,896 / 269,024 / 229,280 tokens (4 chats fits 262,144; 8 does not).
#   pass=2048: 1/2/4/8 chats -> 348,416 / 334,352 / 312,736 / 269,488 tokens.
# Keep --chats 4 --longest 262144 --pass 3840 on one card: holds 256K context with ~430 MiB spare and full pass speed.
# Qwen4 pictures (crates/qwen4/src/family.rs, tower.rs) require four cards and are refused on one card.
pass=3840
case ${PICTURES:-0} in
  0) pictures=0 ;;
  1)
    if [[ $n == 1 ]]; then
      echo 'PICTURES=1 requires four cards; Qwen4 pictures do not run on one card.' >&2; exit 1
    fi
    pictures=1; pass=2048 ;;
  *) echo 'Set PICTURES to 0 or 1.' >&2; exit 1 ;;
esac
if [[ $pictures = 0 && ( -e $pack/pictures.hpk || -L $pack/pictures.hpk ) ]]; then
  echo "Found $pack/pictures.hpk. The server would load pictures on a text start. Use a text pack in $pack." >&2
  exit 1
fi
cards=()
if [[ $prepare == 0 ]]; then
  min_mem=$((n == 1 ? 32000 : 16000))
  indices=()
  for card in "$@"; do
    if ! line=$(nvidia-smi -i "$card" --query-gpu=index,pci.bus_id,name,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null); then
      echo "Card $card was not found by nvidia-smi." >&2; exit 1
    fi
    IFS=, read -r index bus name memory used <<< "$line"
    index=${index// /}; bus=${bus// /}; memory=${memory// /}; used=${used// /}
    [[ -n $index && -n $bus && $memory =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]] || {
      echo "Card $card was not found by nvidia-smi." >&2; exit 1
    }
    [[ $name == *V100* && $memory -ge $min_mem ]] || { echo "Card $card needs a V100 with at least $((min_mem / 1000)) GB." >&2; exit 1; }
    ((used < 1000)) || { echo "Card $card is in use ($used MiB)." >&2; exit 1; }
    indices+=("GPU$index")
    cards+=(--card "$bus")
  done
  if [[ $n == 4 ]]; then
    nvidia-smi topo -m | awk -v chosen="${indices[*]}" '
      BEGIN { split(chosen, ids); for (i in ids) use[ids[i]] = 1 }
      { gsub(/\033\[[0-9;]*m/, "") } # Some drivers underline the header.
      $1 == "GPU0" && $2 == "GPU1" { for (i=1;i<=NF;i++) if ($i in use) cols[i+1] = 1; next }
      $1 in use { for (i in cols) if ($i ~ /^NV[1-9]/) links++ }
      END { if (links != 12) exit 1 }
    ' || { echo 'Choose four distinct cards with an NVLink between each pair.' >&2; exit 1; }
  fi
fi

# Measured pack sizes (ple.fp8 20.48 GB + rank files + tokenizer): 45.07 GB (1 card) -> 46 GB; 59.22 GB (4 cards) -> 60 GB.
# Weights + IncoAI drafter: 49 GB (shared across 1- and 4-card packs). Rust build + kernels: < 1 GB -> 1 GB.
needed=0
if [[ ! -e $pack ]]; then needed=$((n == 1 ? 46 : 60)); fi
if [[ $pictures = 1 && ! -e $pack-pictures ]]; then needed=$((needed+1)); fi
if ((needed)); then
  room "$weights" "$(missing 49 "$weights/$variant" "$weights/qwen4-drafter")" "$home/packs" "$needed" "$home/build" "$(missing 1 "$home/build")"
  mkdir -p "$weights/$variant/tokenizer-compat"
  fetch "$source" "$revision" "$weights/$variant" "config/$variant.sha256"
  fetch incoai/Qwen4-35B-A3B-DFlash2 c57d1bbcaafd9d1f76926faeec721d46328d4272 "$weights/qwen4-drafter" config/qwen4-drafter.sha256
fi
built "$home"
if [[ ! -e $pack ]]; then
  mkdir -p "$home/packs"
  tmp=$(mktemp -d "$pack.XXXXXXXX")
  cleanup() { rm -rf -- "${tmp:-}"; }
  trap cleanup EXIT
  trap 'cleanup; exit 130' INT
  trap 'cleanup; exit 143' TERM
  threads=$(nproc)
  "$engine/pack" build "$weights/$variant" "$tmp/pack" "$n" $((threads < 8 ? threads : 8)) "$weights/qwen4-drafter"
  mv -T "$tmp/pack" "$pack"
  rmdir "$tmp"
  trap - EXIT INT TERM
fi
if [[ $n == 1 ]]; then
  files=(rank0.hpk)
else
  files=(rank{0..3}.hpk)
fi
files+=(ple.fp8 tokenizer.json chat_template.jinja generation_config.json tokenizer_config.json)
if [[ $pictures = 1 ]]; then
  if [[ ! -e $pack-pictures ]]; then
    tmp=$(mktemp -d "$pack-pictures.XXXXXXXX")
    cleanup() { rm -rf -- "${tmp:-}"; }
    trap cleanup EXIT
    trap 'cleanup; exit 130' INT
    trap 'cleanup; exit 143' TERM
    # Keep both ways of starting the server without duplicating 60 GB.
    for file in "${files[@]}"; do ln -s "../${pack##*/}/$file" "$tmp/$file"; done
    "$engine/pack" pictures "$weights/$variant" "$tmp" 4
    mv -T "$tmp" "$pack-pictures"
    trap - EXIT INT TERM
  fi
  pack=$pack-pictures
  files+=(pictures.hpk)
fi
for file in "${files[@]}"; do
  [[ -s $pack/$file ]] || { echo "Incomplete Qwen4 pack. Check $pack/$file." >&2; exit 1; }
done
if [[ $prepare == 1 ]]; then
  if [[ $n == 1 ]]; then
    "$engine/honeypot" check "$pack" --chats 4 --longest 262144 --pass "$pass"
  else
    "$engine/honeypot" check "$pack" --chats 4 --longest 262144 --pass "$pass" --room $((15833 << 20))
  fi
  exit
fi
read -ra extra <<< "${OPTIONS:-}"
exec "$engine/honeypot" serve "$pack" "${cards[@]}" --name qwen4-35b-a3b --port "${PORT:-8000}" --chats 4 --longest 262144 --pass "$pass" "${extra[@]}"
