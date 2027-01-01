# DeepSeek V4.1 Flash 1214

The [staged runner](src/round.rs) runs 40 layers on one, two or three boards of four cards. The CPU tests check tensor placement and the order of work. Run `./build.sh OUT test -p deepseek` without a checkpoint or GPU.

## Make a twelve-card pack

Use the [published checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Set `MODEL` to the directory with the publisher’s files and all 48 shards. The preparation step links them into a new directory and writes the token map there. It is plain Python (3.9 or later) and checks its map against the sum of the publisher’s own. Keep `MODEL` in place until the pack is made. The last number is how many processor threads pack. Experts and word tables stay as published; the packer rounds attention, the shared experts and the projection of the word groups to 8 and 5 bits.

```sh
./build.sh OUT build --release -p pack -p honeypot
python3 crates/deepseek/prepare.py "$MODEL" OUT/source
OUT/release/honeypot check OUT/source --plan 12 --chats 3 --longest 1048576 --room 33552334848
OUT/release/pack build OUT/source OUT/tp12 12 4
OUT/release/honeypot check OUT/tp12 --chats 3 --longest 1048576 --room 33552334848
```

**ESTIMATE** Allow 530 GB beyond the inputs for the twelve rank files, two host files, headers and assets. The plan checks sizes before writing. Use `pack check FILE 4` to verify blocks.

**Pictures.** `OUT/release/pack pictures "$MODEL" OUT/tp12 4` puts one more file of 0.97 GB beside the cards' files, and the server reads pictures from its next start on: [how, and what it costs](../../docs/deepseek-pictures.md).

## A twelve-card pack from before version 5.1

Until version 5.0.2 the packer gave the three boards 14, 14 and 12 layers. Since version 5.1 it gives them 14, 15 and 11, which takes work from the last board, the one that also drafts. **An older pack goes on working as it is.** To change a pack that `scripts/deepseek.sh` made, stop the server, start the script's build once (`scripts/deepseek.sh --prepare 12`) and then

```sh
mv out/packs/deepseek-12 out/packs/deepseek-12-old
out/build/release/deepseek-recut out/packs/deepseek-12-old out/packs/deepseek-12 12
```

This writes the files of the second and third board anew, 220 GB, and links the rest. So keep the old folder; of its files only `rank4.hpk` to `rank11.hpk` are no longer needed. A pack for four or eight cards that was made from it finds its experts in the new one.

## How much memory it needs

The default `--engram memory` checks and locks both n-gram files (203.07 GB). Allow the lock with `ulimit -l unlimited` or `LimitMEMLOCK=infinity` in a service. Use `--engram drive` for direct NVMe reads with 6.42 GB of table data and buffers. Run `honeypot check PACK --engram auto` to see both host totals and which fits today. The [measurements and settings](../../docs/deepseek-engram.md) cover all three card counts.

**MEASURED** on twelve V100-SXM2-32GB, 185 to 200 W, over HTTP: [every figure](../../docs/deepseek-bench.md).

## Keep the published four-bit experts on four or eight cards

Start from the twelve-card pack above. No further download is needed. Take the pack of texts: DeepSeek's pictures have not been tried on four or eight cards. Both cuts keep the three DSpark draft layers on the last board.

Choose a fresh destination. The last argument is the number of cards. Use the pair of commands for your board count.

```sh
./build.sh OUT build --release -p deepseek --bin deepseek-recut -p honeypot --bin honeypot

OUT/release/deepseek-recut OUT/tp12 OUT/tp8 8
OUT/release/honeypot check OUT/tp8 --chats 1 --longest 524288 --room 33775157248

OUT/release/deepseek-recut OUT/tp12 OUT/tp4 4
OUT/release/honeypot check OUT/tp4 --chats 1 --longest 524288 --room 33775157248
```

**Keep the entire twelve-card pack in place.** The new directory links to it for the expert weights, Engram tables, tokenizer, chat template, token map and expert recipe. The twelve-card pack is needed every time the server starts. The original checkpoint shards can be put away once the pack is complete.

**ESTIMATE** from the pack headers and one team of 32 GB V100s. GB here means one billion bytes. Host totals include stages and the startup reserve for one chat on four cards and three chats on eight cards (one chat on eight cards is 500.90 / 304.25 GB). Leave additional RAM for other programs.

| Cards | Layers per board | Additional disk | Host with memory | Host with drive |
|---|---|---:|---:|---:|
| 4 | 0–39 | 39 GB | 497.89 GB | 301.24 GB |
| 8 | 0–19, 20–39 | 44.3 GB | 501.15 GB | 304.50 GB |

The host weights include one copy of all 15,360 routed experts (288.78 GB) and the word tables. At startup the engine sizes the expert cache from free card memory after allowing for the requested chats. It fetches missing weights as needed. No offload switch is required. The `check` command above uses a proposed free byte count per card and needs no GPU.

### Four and eight cards read a long prompt in groups

By itself the first board takes up to eight pieces of 4,092 tokens together through a layer: the attention of all of them, then their experts, so that an expert that is not on the cards comes once for all. Those that most rows are expected to ask for come while the attention runs. The last 512 tokens and what is left of a tile alone go through the layers behind the 20th. Several chats go on writing between the steps of such a group. `--pass 4092` reads piece by piece, and smaller groups are multiples of 4,092. A second chat of 524,288 tokens takes 66 of the first board's 5,797 places for experts on eight cards and 108 of 4,850 on four.

### The processor computes experts too

**It helps to read on four and eight cards.** An expert that only a few rows of a prompt ask for is computed where it lies in the host's memory; the others are fetched. This is on by itself, and `--processor off` leaves every expert to the cards. It needs a processor with AVX2, FMA and F16C on Linux; without them the start says so and the cards fetch every missing expert. Up to twelve physical cores work on it. Each card and the receiver of requests keep a hardware thread of their own, with twelve workers 21 in all on eight cards and 17 on four, and on a smaller machine fewer cores work. Their speed is measured at the start and decides which experts they get. The startup line names the cores. Each board adds 84 MiB of locked memory. Twelve cards have every expert and never start this team. Use ordinary scheduling so a waiting rank cannot preempt a worker.

**In writing** it takes part, too: a round does not wait for an expert that the cards do not have. The cards compute the experts that they have while the workers read the missing ones directly from the locked planes. Only rows, route choices, gains and the weighted sum cross for this work. Beside the rounds the host brings those experts to the cards that the chat uses most, and learns that from every row (`src/keeper.rs`). Each board has an account of its own.

The processor's sums differ from a card's in the last digits, and which experts it computes depends on what lies on the cards at that moment. So the same question can be answered in other words another time, also at temperature 0.

The separate `host_post` and `host_sum` calls let a reader place card work between them. Use the first rank's `processor_mail` and one pair at a time per board. Supply 1–4,092 rows with six expert IDs and gains each. Set the first 384 words of a 386-word device buffer to the selection flags. Each selected expert may occur at most 64 times. Keep the flags and IDs intact through collection and omit selected contributions from the card sum. Set `add` to 0 to write the weighted half rows, or 1 to add them to an existing result.

To check the sums against V-4's captured FP64 and card results, point `HONEYPOT_EXPERT_CASES` at the directory containing `index.bin`, `records.bin` and `cases.bin`. Run `./build.sh OUT test --release -p deepseek --test host_experts -- --ignored --nocapture`. Set `HONEYPOT_EXPERT_TIMING=1` to time the captured experts on twelve cores as well.

Build the V100 kernels with `./kernels/build.sh OUT/release/kernels sm_70`. Use the PCI bus IDs from `nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader`. Set `B0` through `B3` to the first board's four IDs and `B4` through `B7` to the second board's. For four cards use `OUT/tp4` and omit the last four card arguments.

```sh
OUT/release/honeypot serve OUT/tp8 --chats 1 --longest 524288 \
  --card "$B0" --card "$B1" --card "$B2" --card "$B3" \
  --card "$B4" --card "$B5" --card "$B6" --card "$B7"
```
