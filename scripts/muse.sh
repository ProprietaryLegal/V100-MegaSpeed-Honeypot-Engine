#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/muse.sh [CARD ...]: Meta's Muse Glimmer 1.5 30B on one, two or four V100s with 32 GB, from nothing to a server that answers.
# CARD is a number as nvidia-smi counts; card 0 alone if none is named. Cards that share one model need NVLink between them.
# It builds the engine, fetches Meta's weights and drafter at fixed revisions, checks every file, packs both for so many cards and
# starts the server on 127.0.0.1. What is already there is neither made nor fetched again. Nothing is installed outside HONEYPOT_HOME.
#   HONEYPOT_HOME  where all of it goes (out/ in this folder): 20 GB for the weights, 20 more for each number of cards
#   CUDA           the CUDA 12.8 toolkit (/usr/local/cuda-12.8)
#   PORT           8000
#   CARDS_EACH     so many cards share one copy of the model (all that are named). 1 puts a whole copy on each: for cards without NVLink
#   PICTURES       1 packs the part that reads pictures too
#   OPTIONS        more words for `honeypot serve`, as "--api-key KEY" or "--chats 8"
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -gt 0 ]] || set -- 0
each=${CARDS_EACH:-$#}
case $each in 1 | 2 | 4) ;; *) echo "one, two or four cards share a copy, not $each" >&2; exit 1 ;; esac
(($# % each == 0)) || { echo "$# cards cannot be shared out by $each" >&2; exit 1; }
home=$(realpath -m "${HONEYPOT_HOME:-out}")
engine=$home/build/release weights=$home/weights pack=$home/packs/muse-$each${PICTURES:+-pictures}

cards=()
for card in "$@"; do
  IFS=, read -r bus name memory used < <(nvidia-smi -i "$card" --query-gpu=pci.bus_id,name,memory.total,memory.used --format=csv,noheader,nounits)
  [[ $name == *V100* ]] || { echo "card $card is no V100 but$name" >&2; exit 1; }
  ((memory > 32000)) || { echo "card $card has $memory MiB; this model wants 32 GB a card" >&2; exit 1; }
  ((used < 1000)) || { echo "card $card is in use ($used MiB)" >&2; exit 1; }
  cards+=(--card "$bus")
done

[[ -x $engine/honeypot && -x $engine/pack ]] || ./build.sh "$home/build"
[[ -e $engine/kernels/libhoneypot_round.so ]] || kernels/build.sh "$engine/kernels"

fetch() { # fetch REPOSITORY REVISION FOLDER SUMS
  mkdir -p "$3"
  while read -r _ file; do
    [[ -e $3/$file ]] && continue
    echo "$1: $file"
    curl -fL --retry 5 -C - -o "$3/$file.part" "https://huggingface.co/$1/resolve/$2/$file"
    mv "$3/$file.part" "$3/$file"
  done < "$4"
  (cd "$3" && sha256sum --quiet -c -) < "$4"
}
if [[ ! -e $pack/rank0.hpk ]]; then
  fetch meta-models/Muse-Glimmer-1.5-30B-NVFP4 10be8b0abc62ea899ac715f7d9ad29517b203604 "$weights/muse" config/muse.sha256
  fetch meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant 29586efd3008f8df8f0c6fd573ec283e3cd85e43 "$weights/muse-drafter" config/muse-drafter.sha256
  new=$pack.part
  mkdir -p "$home/packs"
  rm -rf -- "${new:?}"  # what an earlier run left unfinished
  threads=$(nproc)
  "$engine/pack" build "$weights/muse" "$new" "$each" $((threads < 8 ? threads : 8)) "$weights/muse-drafter" ${PICTURES:+--pictures}
  mv -T "$new" "$pack"
fi
exec "$engine/honeypot" serve "$pack" "${cards[@]}" --name muse --port "${PORT:-8000}" ${OPTIONS:-}
