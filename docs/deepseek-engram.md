# DeepSeek n-gram tables

Keep `--engram memory` for the fastest replies. If the tables will not fit, put the two unchanged shards on NVMe and use `--engram drive`. Either choice works with four, eight or twelve cards. The same flags go on `check`, `words` and `serve`.

```sh
out/release/honeypot check PACK --engram auto
out/release/honeypot check PACK --engram drive --engram-dir /nvme/tables
```

The folder holds `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`. It defaults to `PACK/engram`. Keep the token map in the pack. Never replace or edit a file while serving.

## How much memory it needs

**ESTIMATE** from the 1214 pack headers and buffer lengths, in decimal GB for one team. The totals include a 4 GiB reserve. The four- and eight-card packs keep the routed experts in host memory in both modes.

| V100s | Experts | Stage buffers | Memory total | Drive total |
|---:|---:|---:|---:|---:|
| 4 | 288.78 | 0 | 496.15 | 299.50 |
| 8 | 288.78 | 1.66 | 497.80 | 301.15 |
| 12 | 0 | 1.73 | 209.10 | 12.45 |

On eight cards these totals include two 84 MiB buffers for the processor. With `--processor off` the estimates fall to 497.63 GB in memory or 300.98 GB from the drive.

The engine defaults to memory. `auto` chooses memory only if both RAM and the lock allowance suffice. It uses Linux `MemAvailable` and the smaller headroom under each cgroup v2 memory limit, counting inactive file pages as reclaimable. `check` reports both totals even on a smaller host. Startup refuses a selection that does not fit and gives the byte counts. A failed read ends the run.

On first use, `scripts/deepseek.sh` asks once when both choices fit. It saves the choice beside the pack in `deepseek-N.engram`, where N is the card count. Without a terminal or a saved choice it uses auto. Set `ENGRAM=memory`, `ENGRAM=drive` or `ENGRAM=auto` to override the file and `ENGRAM_DIR` to put the tables elsewhere. Use `scripts/deepseek.sh --settings 12` to check an existing installation without opening a card. Replace 12 with 4 or 8 as needed.

## What gets checked

Memory locks 203,073,081,344 bytes of file pages and checks every 64 MiB piece against the pack's CRCs. It needs a sufficient `ulimit -l` or service `LimitMEMLOCK`.

Drive needs Linux x86-64 with `io_uring` and a filesystem that supports direct reads. It checks the token map, shard headers, file lengths, tensor shapes and types, checksum count, the first piece of each shard and every piece containing scales. It keeps 6,144,182,800 bytes of scales, a shared cache of 1,048,576 code rows (272,629,760 bytes with keys), and read buffers. A six-word round issues both tables' misses together. Two prompt queues work ahead. Code reads bypass the Linux file cache.

Drive rejects invalid scales and non-finite codes. A short read or I/O error identifies the file and byte offset. Startup skips code-only pieces outside the first pieces, so a change that leaves a valid code there can go undetected. Use the publisher's checksums for full verification before serving.

## How fast the drive has to be

A prompt needs 48 rows of 256 bytes a word, and each row is a direct read of 4 KiB. Equal rows of a pass are read once for all four cards of a board. The drive then sets how fast a prompt is read, and the answer is word for word the same as from memory.

A slow drive does not end the server. Every limit of time counts from the last row that came, so a prompt may take as long as its rows need. A drive that gives no row at all for the whole limit ends the run, like a card that hangs.

## Measurements

**MEASURED** on 2026-12-30, greedy answers held word for word against the same version with the tables in memory. One NVMe SSD, and another program was compiling on the machine and the same drive.

| New prompt | Eight cards, first word after | Twelve cards, first word after |
|---:|---:|---:|
| 6,695 | 10.6 s | 52.2 s |
| 54,411 | 72.4 s | 81.0 s |
| 128,000 | 105.5 s (1,214 tokens/s) | 97.5 s (1,313 tokens/s) |

Eight V100-SXM2-32GB at 185 W, `--processor off`, one chat: 20 of 20 answers the same. Code came at 134 tokens/s and prose at 66, from memory at 187 and 131. Twelve cards, four of them at 200 W, eight chat slots: 20 of 20 the same, two of them in chats that were still kept. Code came at 127 tokens/s and prose at 64, from memory at 418 and 199. The drive gave 20 to 234 MB/s; at 128,000 tokens 77 KB were read for each.

With the drive slowed to 20 MB/s, eight cards took 253.9 s to the first word after 54,411 new tokens, and the answer was still the same. Version 4.1 stopped itself when a pass waited longer than 30 s for its rows.

**MEASURED** on 2026-12-30, the same SSD, direct reads, 12 GiB cgroup with swap disabled, processor only. In 100 rounds of 288 rows the median was 6.92 ms and the 95th percentile was 11.11 ms. Two passes of 196,416 rows delivered 56,589 and 69,215 rows/s. The bytes matched the original mappings for both tables, including picture rows and partial passes. This test mapped the reference files for comparison.

**MEASURED** on four V100-SXM2-32GB at 200 W, one drive run on the same date. A 340 GiB cgroup with swap disabled peaked at 330.58 GB including file cache. Sampled use beyond the planned buffers and weights reached 3.30 GiB after subtracting inactive file pages. The first word for a new three-token prompt took 335 ms. Reading 976, 8,141 and 32,721 tokens took 10.66, 28.77 and 149.88 s to first word. Writing after those prompts averaged 23.93, 23.29 and 18.78 tokens/s respectively. Another model was loading on the host. The 128K run did not finish in the time allotted.

**ESTIMATE** for two equally fast drives with evenly divided requests and no shared bottleneck, the two full passes would reach at most 113,178 and 138,430 rows/s by doubling the measured rates. That estimates row throughput alone. Splitting the files by layer can give less because some passes request only one table at a time.
