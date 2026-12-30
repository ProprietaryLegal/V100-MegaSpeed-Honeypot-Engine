# SPDX-License-Identifier: Apache-2.0
# What muse.sh and deepseek.sh have in common. They read it in from the top folder; it is not run by itself.

digest() { # digest NAME ...: one sum over every file below these names
  find "$@" -type f ! -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
built() { # built HOME: the program and the kernels in HOME/build, made again when their source has changed since, as after a git pull
  local to=$1/build/release program kernels
  program=$(digest build.sh Cargo.toml Cargo.lock rust-toolchain.toml crates)
  kernels=$(digest kernels)
  if [[ ! -x $to/honeypot || ! -x $to/pack || $(cat "$to/program.source" 2> /dev/null) != "$program" ]]; then
    ./build.sh "$1/build"
    echo "$program" > "$to/program.source"
  fi
  if [[ $(cat "$to/kernels/kernels.source" 2> /dev/null) != "$kernels" ]]; then
    kernels/build.sh "$to/kernels"
    echo "$kernels" > "$to/kernels/kernels.source"
  fi
}
missing() { # missing GIGABYTES FOLDER ...: how many of them are not in these folders yet
  mkdir -p "${@:2}"
  du -Dsc --block-size=1 "${@:2}" | awk -v all="$1" 'END {there = int($1 / 1000000000); print there < all ? all - there : 0}'
}
room() { # room FOLDER GIGABYTES ...: is there so much left for each? Folders on one disk share its room
  local -A wants=()
  local disk free
  while (($#)); do
    mkdir -p "$1"
    disk=$(df --output=target "$1" | tail -n 1)
    wants[$disk]=$((${wants[$disk]:-0} + $2))
    shift 2
  done
  for disk in "${!wants[@]}"; do
    free=$(df --output=avail --block-size=1000000000 "$disk" | tail -n 1)
    ((free >= wants[$disk])) || { echo "$disk has $((free)) GB left and this wants ${wants[$disk]} more. HONEYPOT_HOME names a folder on another disk" >&2; exit 1; }
  done
}
fetch() { # fetch REPOSITORY REVISION FOLDER SUMS: every file that SUMS names; goes on where it was
  local file
  mkdir -p "$3"
  while read -r _ file; do
    [[ -e $3/$file ]] && continue
    echo "$1: $file"
    curl -fL --retry 5 -C - -o "$3/$file.part" "https://huggingface.co/$1/resolve/$2/$file"
    mv "$3/$file.part" "$3/$file"
  done < "$4"
  echo "$1: checking every file"
  # A wrong file loses its name, so that the next start fetches it again. One behind a link stays as it is: another server may be running from it.
  (cd "$3" && xargs -P 4 -L 1 sh -c '
    [ "$(sha256sum < "$2" | cut -d" " -f1)" = "$1" ] && exit
    if [ "$(realpath "$2")" = "$PWD/$2" ]; then
      mv "$2" "$2.bad"; echo "$PWD/$2 is not the published file and is called $2.bad now. Delete it and start again: it is fetched anew" >&2
    else echo "$PWD/$2 is not the published file. A link leads to $(realpath "$2"), so it stays as it is. Take the link away and start again" >&2; fi
    exit 1' check) < "$4"
}
