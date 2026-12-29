#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/deepseek.sh CARD CARD ... (twelve): DeepSeek V4.1 Flash 1214 on twelve V100s with 32 GB, from its makers' files to a server that answers.
# CARD is a number as nvidia-smi counts. Name them board by board: each four in a row need NVLink among them, and the first two boards talk most with each other,
# so give them one PCIe switch if there is one.
# It builds the engine, fetches DeepSeek's weights at a fixed revision, checks every file, makes one file for each card and starts the server on 127.0.0.1.
# What is already there is neither made nor fetched again. Nothing is installed outside HONEYPOT_HOME.
#   HONEYPOT_HOME  where all of it goes (out/ in this folder): 510 GB for the weights and 540 GB for the pack. When the pack is made the weights may go
#   CUDA           the CUDA 12.8 toolkit (/usr/local/cuda-12.8)
#   PORT           8000
#   CHATS          chats at the same time (8)
#   LONGEST        words one chat may have (270336)
#   OPTIONS        more words for `honeypot serve`, as "--api-key KEY"
# The tables of word groups (203 GB) stay in the computer's memory, locked: it wants 256 GB and leave to lock them (ulimit -l unlimited).
set -euo pipefail
cd "$(dirname "$0")/.."
(($# == 12)) || { echo "twelve cards, board by board, not $#" >&2; exit 1; }
home=$(realpath -m "${HONEYPOT_HOME:-out}")
engine=$home/build/release weights=$home/weights/deepseek source=$home/weights/deepseek-ready pack=$home/packs/deepseek-12

cards=()
for card in "$@"; do
  IFS=, read -r bus name memory used < <(nvidia-smi -i "$card" --query-gpu=pci.bus_id,name,memory.total,memory.used --format=csv,noheader,nounits)
  [[ $name == *V100* ]] || { echo "card $card is no V100 but$name" >&2; exit 1; }
  ((memory > 32000)) || { echo "card $card has $memory MiB; this model wants 32 GB a card" >&2; exit 1; }
  ((used < 1000)) || { echo "card $card is in use ($used MiB)" >&2; exit 1; }
  cards+=(--card "$bus")
done
(($(printf '%s\n' "${cards[@]}" | sort -u | wc -l) == 13)) || { echo "a card is named twice" >&2; exit 1; }
memory=$(awk '$1 == "MemTotal:" {print int($2 / 1000000)}' /proc/meminfo)
((memory > 250)) || { echo "this computer has $memory GB of memory; the tables alone are 203 GB" >&2; exit 1; }
ulimit -l unlimited 2> /dev/null || { echo "no leave to lock memory: put '* - memlock unlimited' into /etc/security/limits.d/honeypot.conf and log in again" >&2; exit 1; }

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
  echo "$1: checking every file"
  (cd "$3" && xargs -P 4 -I LINE sh -c 'echo "LINE" | sha256sum --quiet -c -') < "$4"
}
if [[ ! -e $pack/rank0.hpk ]]; then
  fetch deepseek-ai/DeepSeek-V4.1-Flash-1214 1589ebaad349c28fa53ee02584ff0b48c1728522 "$weights" config/deepseek.sha256
  new=$pack.part
  mkdir -p "$home/packs"
  rm -rf -- "${source:?}" "${new:?}"  # what an earlier run left unfinished: links, and a pack that is not whole
  python3 crates/deepseek/prepare.py "$weights" "$source"
  "$engine/pack" build "$source" "$new" 12 4
  mv -T "$new" "$pack"
fi
exec "$engine/honeypot" serve "$pack" "${cards[@]}" --name deepseek --chats "${CHATS:-8}" --longest "${LONGEST:-270336}" --port "${PORT:-8000}" ${OPTIONS:-}
