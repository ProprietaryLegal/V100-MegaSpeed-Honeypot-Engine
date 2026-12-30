#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/muse.sh [CARD ...]: Meta's Muse Glimmer 1.5 30B on one, two or four V100s with 32 GB, from nothing to a server that answers.
# CARD is a number as nvidia-smi counts; card 0 alone if none is named. Cards that share one model need NVLink between them.
# It builds the engine, fetches the chosen weights and Meta's drafter at fixed revisions, checks every file, packs both for so many cards and
# starts the server on 127.0.0.1. What is already there is neither made nor fetched again, unless its source has changed. Nothing is installed outside HONEYPOT_HOME.
#   HONEYPOT_HOME  where all of it goes (out/ in this folder): 20 GB for weights, plus 20 to 34 GB per pack; for WEIGHTS=exact 42 GB, plus 38 to 60 GB
#   CUDA           the CUDA 12.8 toolkit (/usr/local/cuda-12.8)
#   PORT           8000
#   WEIGHTS        pli (PLI Labs NVFP4, the default), maker (Meta NVFP4) or exact (Meta's 16 bits but for the MLP layers, which have 8: two cards with 32 GB or four with 16)
#   CARDS_EACH     so many cards share one copy of the model (all that are named). 1 puts a whole copy on each: for cards without NVLink
#   PICTURES       any nonempty value includes the picture encoder. Leave unset for text only.
#   OPTIONS        more words for `honeypot serve`, as "--api-key KEY" or "--chats 8"
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
[[ $# -gt 0 ]] || set -- 0
each=${CARDS_EACH:-$#}
case $each in 1 | 2 | 4) ;; *) echo "one, two or four cards share a copy, not $each" >&2; exit 1 ;; esac
(($# % each == 0)) || { echo "$# cards cannot be shared out by $each" >&2; exit 1; }
home=$(realpath -m "${HONEYPOT_HOME:-out}")
weights_gb=20 own=()
# Keep Meta's existing packs usable. A warm start must select the weights before it looks for a pack.
case ${WEIGHTS-pli} in
  pli)
    variant=muse-pli
    repo=ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-NVFP4
    revision=892fb43674f252b77ad1dc0255b0cba11e50d079
    ;;
  maker)
    variant=muse
    repo=meta-models/Muse-Glimmer-1.5-30B-NVFP4
    revision=10be8b0abc62ea899ac715f7d9ad29517b203604
    ;;
  exact)
    [[ $each != 1 ]] || { echo "WEIGHTS=exact wants two or four cards that share it" >&2; exit 1; }
    variant=muse-exact
    repo=ProprietaryLegal/Muse-Glimmer-1.5-30B-Megaspeed-Honeypot-BF16-INT8
    revision=0000000000000000000000000000000000000000
    weights_gb=42
    # Chats in 8 bits too, unless OPTIONS says otherwise.
    [[ ${OPTIONS:-} == *--cache* ]] || own=(--cache 8)
    ;;
  *) echo "WEIGHTS must be pli, maker or exact" >&2; exit 1 ;;
esac
wanted=32000
[[ $variant-$each != muse-exact-4 ]] || wanted=16000
engine=$home/build/release weights=$home/weights pack=$home/packs/$variant-$each${PICTURES:+-pictures}
echo "Muse weights: $repo at $revision" >&2

cards=()
for card in "$@"; do
  IFS=, read -r bus name memory used < <(nvidia-smi -i "$card" --query-gpu=pci.bus_id,name,memory.total,memory.used --format=csv,noheader,nounits)
  [[ $name == *V100* ]] || { echo "card $card is no V100 but$name" >&2; exit 1; }
  ((memory > wanted)) || { echo "card $card has $memory MiB; this model wants $((wanted / 1000)) GB a card" >&2; exit 1; }
  ((used < 1000)) || { echo "card $card is in use ($used MiB)" >&2; exit 1; }
  cards+=(--card "$bus")
done

built "$home"

if [[ ! -e $pack/rank0.hpk ]]; then
  new=$pack.part
  mkdir -p "$home/packs"
  rm -rf -- "${new:?}"  # what an earlier run left unfinished
  # GB for the whole pack, including headers and one picture encoder per rank when requested.
  case "${variant#muse}-$each${PICTURES:+-pictures}" in
    -exact-2) pack_gb=38 ;;
    -exact-4) pack_gb=44 ;;
    -exact-2-pictures) pack_gb=46 ;;
    -exact-4-pictures) pack_gb=60 ;;
    *-1 | *-2) pack_gb=20 ;;
    *-4) pack_gb=23 ;;
    *-1-pictures) pack_gb=22 ;;
    *-2-pictures) pack_gb=26 ;;
    *-4-pictures) pack_gb=34 ;;
  esac
  room "$weights" "$(missing "$weights_gb" "$weights/$variant" "$weights/muse-drafter")" "$home/packs" "$pack_gb"
  fetch "$repo" "$revision" "$weights/$variant" "config/$variant.sha256"
  fetch meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant 29586efd3008f8df8f0c6fd573ec283e3cd85e43 "$weights/muse-drafter" config/muse-drafter.sha256
  threads=$(nproc)
  "$engine/pack" build "$weights/$variant" "$new" "$each" $((threads < 8 ? threads : 8)) "$weights/muse-drafter" ${PICTURES:+--pictures}
  mv -T "$new" "$pack"
fi
exec "$engine/honeypot" serve "$pack" "${cards[@]}" "${own[@]}" --name muse --port "${PORT:-8000}" ${OPTIONS:-}
