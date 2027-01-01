#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scripts/deepseek.sh CARD ...   Four, eight or twelve 32 GB V100s, board by board.
# --prepare N builds and packs for N cards. --settings N checks an existing installation.
# ENGRAM=memory|drive|auto overrides the saved choice. ENGRAM_DIR holds both table shards.
# HONEYPOT_HOME defaults to out/. CUDA names the toolkit. PORT defaults to 8000.
set -euo pipefail
caller_pwd=$PWD
cd "$(dirname "$0")/.."
source scripts/common.sh
action=serve
n=$#
case ${1:-} in
  --prepare|--settings)
    [[ $# == 2 ]] || { echo "Give the number of cards after $1." >&2; exit 1; }
    action=$1 n=$2 ;;
esac
case $n in
  4) chats=1 ;;
  8) chats=3 ;; # each costs about 1 % of the places for experts
  12) chats=8 ;;
  *) echo "Give four, eight or twelve cards in board order." >&2; exit 1 ;;
esac
home=$(realpath -m "${HONEYPOT_HOME:-out}")
engine=$home/build/release
base=$home/packs/deepseek-12
pack=$home/packs/deepseek-$n
[[ ${PICTURES:-0} == [01] ]] || { echo "PICTURES is 1 or 0, not $PICTURES" >&2; exit 1; }
if [[ ${PICTURES:-0} == 1 && $n != 12 ]]; then
  echo "Pictures need twelve cards." >&2
  exit 1
fi
settings=$pack.engram
if [[ ${PICTURES:-0} == 1 ]]; then settings=$pack-pictures.engram; fi
args=(--chats "${CHATS:-$chats}" --longest "${LONGEST:-524288}")
if [[ -v ENGRAM_DIR ]]; then
  if [[ -n $ENGRAM_DIR && $ENGRAM_DIR != /* ]]; then
    ENGRAM_DIR=$(realpath -m -- "$caller_pwd/$ENGRAM_DIR")
  fi
  args+=(--engram-dir "$ENGRAM_DIR")
fi

# Reject an invalid choice before checking cards, building or fetching the model.
mode=
if [[ -v ENGRAM || -e $settings || -L $settings ]]; then
  if [[ -v ENGRAM ]]; then mode=$ENGRAM; else mode=$(cat "$settings"); fi
  case $mode in
    memory|drive|auto) ;;
    *) echo "ENGRAM must be memory, drive or auto. Got '$mode'." >&2; exit 1 ;;
  esac
fi

cards=()
if [[ $action == serve ]]; then
  declare -A seen
  for card in "$@"; do
    IFS=, read -r bus name memory used < <(nvidia-smi -i "$card" --query-gpu=pci.bus_id,name,memory.total,memory.used --format=csv,noheader,nounits)
    [[ $name == *V100* && $memory -gt 32000 ]] || { echo "Card $card needs to be a 32 GB V100." >&2; exit 1; }
    ((used < 1000)) || { echo "Card $card is in use ($used MiB)." >&2; exit 1; }
    [[ ! -v seen[$bus] ]] || { echo "Card $bus was named twice." >&2; exit 1; }
    seen[$bus]=1
    cards+=(--card "$bus")
  done
fi
if [[ $action != --settings ]]; then
  built "$home"
  if [[ ! -e $base/rank0.hpk && ! -e $pack/rank0.hpk ]]; then
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || { echo "Packing needs Python 3.9 or later." >&2; exit 1; }
    weights=$home/weights/deepseek
    room "$weights" "$(missing 511 "$weights")" "$home/packs" 540
    fetch deepseek-ai/DeepSeek-V4.1-Flash-1214 1589ebaad349c28fa53ee02584ff0b48c1728522 "$weights" config/deepseek.sha256
    work=$(mktemp -d "$home/packs/prepare.XXXXXXXX")
    python3 crates/deepseek/prepare.py "$weights" "$work/source"
    "$engine/pack" build "$work/source" "$work/pack" 12 4
    mv -T "$work/pack" "$base"
    rm -r -- "$work/source"
    rmdir "$work"
  fi
  if [[ $n != 12 && ! -e $pack/rank0.hpk ]]; then
    room "$home/packs" 45
    "$engine/deepseek-recut" "$base" "$pack" "$n"
  fi
fi
if [[ -e $pack/pictures.hpk || -L $pack/pictures.hpk ]]; then
  echo "This launcher needs a text pack. Found $pack/pictures.hpk. Move that file away." >&2
  exit 1
fi

if [[ ${PICTURES:-0} == 1 ]]; then
  seeing=$pack-pictures
  if [[ $action != --settings && ! -e $seeing/pictures.hpk ]]; then
    weights=$home/weights/deepseek
    [[ -d $weights ]] || { echo "the part that reads pictures is made from the weights, and $weights has them no more" >&2; exit 1; }
    work=$(mktemp -d "$home/packs/pictures.XXXXXXXX")
    python3 crates/deepseek/prepare.py "$weights" "$work/source"
    staging=$(mktemp -d "$home/packs/seeing.XXXXXXXX")
    ln -s -r "$pack"/* "$staging/"
    "$engine/pack" pictures "$work/source" "$staging" 4
    mv -T "$staging" "$seeing"
    rm -r -- "$work"
  fi
  [[ -f $seeing/pictures.hpk ]] || { echo "Missing $seeing/pictures.hpk" >&2; exit 1; }
  pack=$seeing
fi

# Raise the lock limit as far as permitted: unlimited if privileged, otherwise up to the hard limit.
ulimit -l unlimited 2>/dev/null || ulimit -S -l "$(ulimit -H -l)" 2>/dev/null || true
save_choice=0
if [[ -z $mode && ! -t 0 ]]; then
  echo "No terminal or saved setting. Using ENGRAM=auto." >&2
  mode=auto
elif [[ -z $mode ]]; then
  if ! plan=$("$engine/honeypot" check "$pack" "${args[@]}" --engram auto); then
    printf '%s\n' "$plan" >&2
    exit 1
  fi
  read -r _ _ memory drive available locked allowance < <(grep '^Engram bytes ' <<<"$plan")
  gb() { awk -v b="$1" 'BEGIN {printf "%.2f", b / 1e9}'; }
  echo "With $n cards, the server needs $(gb "$memory") GB with n-grams in memory or $(gb "$drive") GB from the drive. $(gb "$available") GB is available." >&2
  if ((available < drive)); then
    echo "Neither fits: $(gb "$drive") GB needed at minimum, $(gb "$available") GB available." >&2
    exit 1
  elif ((available < memory)); then
    echo "Only drive fits ($(gb "$drive") GB vs $(gb "$memory") GB for memory). Using drive." >&2
    mode=drive
  elif [[ $allowance != unlimited ]] && ((allowance < locked)); then
    echo "RAM fits memory, but the lock limit is $allowance bytes and memory locks $(gb "$locked") GB; using drive. Set 'memlock unlimited' in /etc/security/limits.d (re-login), LimitMEMLOCK=infinity in systemd, or --ulimit memlock=-1 in docker to use memory." >&2
    mode=drive
  else
    read -r -p "Keep the n-gram tables in memory for faster replies? [Y/n] " answer
    case $answer in
      ''|y|Y|yes|Yes|YES) mode=memory ;;
      n|N|no|No|NO) mode=drive ;;
      *) echo "Expected yes or no. Nothing saved." >&2; exit 1 ;;
    esac
  fi
  save_choice=1
fi
args+=(--engram "$mode")
if [[ $action != serve ]]; then
  "$engine/honeypot" check "$pack" "${args[@]}"
  if ((save_choice)); then
    (set -C; printf '%s\n' "$mode" >"$settings")
    echo "Saved $mode in $settings. ENGRAM overrides it." >&2
  fi
  exit 0
fi
if ((save_choice)); then
  if ! plan=$("$engine/honeypot" check "$pack" "${args[@]}"); then
    printf '%s\n' "$plan" >&2
    exit 1
  fi
  (set -C; printf '%s\n' "$mode" >"$settings")
  echo "Saved $mode in $settings. ENGRAM overrides it." >&2
fi
exec "$engine/honeypot" serve "$pack" "${cards[@]}" --name deepseek "${args[@]}" --port "${PORT:-8000}" ${OPTIONS:-}
