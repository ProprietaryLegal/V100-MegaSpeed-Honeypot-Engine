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

A start maps both host shards, checks them and locks them in memory, 203 GB beside the pack's other needs. The program needs leave for that: `ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in a service. The rows of a round come from anywhere in them, and the second board waits for the first. As ordinary memory they were swapped out and taken from the map again and again, and a round waited 2 ms for its rows (MEASURED).

**MEASURED** on twelve V100-SXM2-32GB, 185 to 200 W, over HTTP: [every figure](../../docs/deepseek-bench.md).

## Keep the published four-bit experts on four or eight cards

Start from the twelve-card pack above. No further download is needed. Use a text pack without `pictures.hpk` for this release. Both cuts keep the three DSpark draft layers on the last board.

Choose a fresh destination. The last argument is the number of cards. Use the pair of commands for your board count.

```sh
./build.sh OUT build --release -p deepseek --bin deepseek-recut -p honeypot --bin honeypot

OUT/release/deepseek-recut OUT/tp12 OUT/tp8 8
OUT/release/honeypot check OUT/tp8 --chats 1 --longest 524288 --room 33775157248

OUT/release/deepseek-recut OUT/tp12 OUT/tp4 4
OUT/release/honeypot check OUT/tp4 --chats 1 --longest 524288 --room 33775157248
```

**Keep the entire twelve-card pack in place.** The new directory links to it for the expert weights, Engram tables, tokenizer, chat template, token map and expert recipe. The twelve-card pack is needed every time the server starts. The original checkpoint shards can be put away once the pack is complete.

**ESTIMATE** from the pack headers and one team of 32 GB V100s. GB here means one billion bytes. Allow extra RAM for the system, driver and server. Give the process permission to lock memory as above.

| Cards | Layers per board | Additional disk | Shared host weights | Pinned stage buffers |
|---|---|---:|---:|---:|
| 4 | 0–39 | 39 GB | 491.54 GB | 0 |
| 8 | 0–19, 20–39 | 44.3 GB | 491.54 GB | 1.49 GB |

The host weights include one copy of all 15,360 routed experts (288.78 GB) and the word tables. At startup the engine sizes the expert cache from free card memory after allowing for the requested chats. It fetches missing weights as needed. No offload switch is required. The `check` command above uses a proposed free byte count per card and needs no GPU.

Build the V100 kernels with `./kernels/build.sh OUT/release/kernels sm_70`. Use the PCI bus IDs from `nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader`. Set `B0` through `B3` to the first board's four IDs and `B4` through `B7` to the second board's. For four cards use `OUT/tp4` and omit the last four card arguments.

```sh
OUT/release/honeypot serve OUT/tp8 --chats 1 --longest 524288 \
  --card "$B0" --card "$B1" --card "$B2" --card "$B3" \
  --card "$B4" --card "$B5" --card "$B6" --card "$B7"
```
