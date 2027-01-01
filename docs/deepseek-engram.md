# DeepSeek n-gram tables

Keep `--engram memory` (the default) when the machine has enough RAM and lockable memory: it gives the fastest replies. If the 203.07 GB of tables will not fit, keep the two unchanged shard files on NVMe and pass `--engram drive`, or pass `--engram auto` to let the engine pick. Every option works on four, eight (host-expert or EXL3) and twelve V100 cards, with `check`, `words` and `serve`.

```sh
out/release/honeypot check PACK --engram auto
out/release/honeypot check PACK --engram drive --engram-dir /nvme/tables
```

The folder holds `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` and defaults to `PACK/engram`. Symlinks work, including placing the two shards on separate drives. Keep `token-map.bin` in `PACK`. Never edit or replace a shard while serving.

## What you need

**Host memory** (**ESTIMATE** from the 1214 pack headers and buffer sizes, in decimal GB for one team at `scripts/deepseek.sh`'s default chat counts). The reserve is `2 GiB + 320 MiB * cards + 1.25 MiB * cards * recorded_rounds_per_card + 1 GiB margin` (12 recorded rounds per chat per card on four and eight host-expert cards; 16 per chat on eight EXL3 cards and 17 per chat on twelve cards with planes, plus 2 multi-chat rounds when two or more chats are requested). `check` and startup print the exact same totals.

| Build | Chats | Experts | Stage buffers | Reserve | Memory total | Drive total |
|---|---:|---:|---:|---:|---:|---:|
| 4 V100s (host experts) | 1 | 288.78 | 1.41 | 4.63 | 497.89 | 301.24 |
| 8 V100s (host experts) | 3 | 288.78 | 3.02 | 6.28 | 501.15 | 304.50 |
| 8 V100s (EXL3) | 3 | 0 | 3.09 | 6.43 | 212.59 | 15.94 |
| 12 V100s | 8 | 0 | 1.77 | 9.42 | 214.26 | 17.61 |

With `--processor off`, host-expert totals drop by 84 MiB per board (4 cards: 497.80 / 301.15 GB; 8 cards: 500.97 / 304.32 GB). On twelve cards, `--chats 1` needs 15.71 GB from a drive (7.52 GB reserve) and `--chats 4` needs 16.54 GB (8.35 GB reserve).

- **For `--engram memory`:** lockable memory (`Max locked memory`) of at least 203.07 GB. When the hard limit is the usual 8 MiB default, set `memlock unlimited` in `/etc/security/limits.d` (and log in again), `LimitMEMLOCK=infinity` in systemd, or `--ulimit memlock=-1` in Docker. If only the soft limit is low, run `ulimit -S -l "$(ulimit -H -l)"`.
- **For `--engram drive`:** Linux x86-64 (5.1+) with `io_uring` allowed and a filesystem that supports `O_DIRECT` (decided by trying one aligned direct read on each shard, never by filesystem name).
  - If `io_uring_setup` is refused: run `sudo sysctl -w kernel.io_uring_disabled=0` when disabled by sysctl, or pass `--security-opt seccomp=unconfined` (or allow `io_uring_setup` and `io_uring_enter`) under Docker's default seccomp profile.
  - If `O_DIRECT` fails with `EINVAL`: move or symlink both shards onto an `O_DIRECT`-capable mount (such as ext4 or xfs on NVMe) and pass `--engram-dir DIR`.

## What you will see

- **Memory and cgroup check:** the engine compares the totals against Linux `MemAvailable` and the tightest cgroup v2 or v1 memory limit (including a container's visible cgroup root when `/proc/self/cgroup` points outside the container, counting inactive file pages as reclaimable). When no cgroup memory limit is visible, it uses `MemAvailable` and says so. `auto` prints one sentence in GB naming what was chosen, why, and the command for the other mode.
- **`check` exit code:** `honeypot check` always prints both host totals and audits the card plan, probes `io_uring` and `O_DIRECT` on both shards when drive mode is selected and fits, and exits **0** if both host mode and card plan fit or **1** if they do not, so scripts can test it directly. Startup refuses a mode that does not fit.
- **Launcher script:** `scripts/deepseek.sh` asks once on a terminal when both modes fit and saves the choice in `deepseek-N.engram` beside the pack (without a terminal it uses `auto`). Override with `ENGRAM=memory|drive|auto` and `ENGRAM_DIR=DIR`. Run `scripts/deepseek.sh --settings 12` (or `4` or `8`) to inspect an installation without opening a card.
- **Startup checks and memory stability:** drive mode verifies `token-map.bin`, shard headers, lengths, tensor shapes and types, the first 64 MiB piece of each shard, and every piece containing scales (6.14 GB), then pre-faults its 435 MB row cache, ring, and prompt buffers so serving neither faults fresh host pages nor fills the Linux file cache. Startup does not CRC code-only pieces outside the first 64 MiB; verify full files offline with `sha256sum`.
- **Serving, slow or failing drives, and shutdown:** answers are word-for-word identical to `--engram memory`. Each prompt word needs up to 48 direct 4 KiB reads (shared across the four cards of board 0), and every completed read resets the watchdog clock, so a slow drive may take as long as a long prompt needs without timing out. **MEASURED** (2026-12-30, one NVMe SSD under concurrent build load, V100-SXM2-32GB, greedy answers identical 20/20): on eight cards (185 W, `--processor off`, 1 chat) writing ran at 134 tokens/s for code and 66 for prose (vs 187 and 131 from memory) with 105.5 s to first word after 128,000 new tokens; on twelve cards (8 chats) writing ran at 127 tokens/s for code and 64 for prose (vs 418 and 199 from memory) with 97.5 s to first word after 128,000 new tokens. A drive that returns no row for 20 s ends the run before the 30 s order watchdog, naming the file, byte offset, block device (`/dev/...`), and duration. An I/O error, short read, or non-finite code ends the run immediately without retry, naming the file and byte offset. `SIGINT` (`Ctrl-C`) or `SIGTERM` during a read drains the in-flight reads and exits 0 cleanly.
