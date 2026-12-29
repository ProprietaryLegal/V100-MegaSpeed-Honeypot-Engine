# DeepSeek V4.1 Flash 1214

The [staged runner](src/round.rs) splits 40 layers across two or three boards of four cards. The CPU tests check both plans, tensor placement and the order of work. Run `./build.sh OUT test -p deepseek` without a checkpoint or GPU.

## Make a twelve-card pack

Use the [published checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). Set `MODEL` to the directory with the publisher’s files and all 48 shards. The preparation step links them into a new directory and writes the token map there. It is plain Python (3.9 or later) and checks its map against the sum of the publisher’s own. Keep `MODEL` in place until the pack is made. The last number is how many processor threads pack. Experts and word tables stay as published; the packer rounds attention, the shared experts and the projection of the word groups to 8 and 5 bits.

```sh
./build.sh OUT build --release -p pack -p honeypot
python3 crates/deepseek/prepare.py "$MODEL" OUT/source
OUT/release/honeypot check OUT/source --plan 12 --chats 3 --longest 1048576 --room 33552334848
OUT/release/pack build OUT/source OUT/tp12 12 4
OUT/release/honeypot check OUT/tp12 --chats 3 --longest 1048576 --room 33552334848
```

**ESTIMATE** Allow 530 GB beyond the inputs for the twelve rank files, two host files, headers and assets. The [eight-card layout](../../docs/deepseek.md) needs a separate expert recipe and donor weights. The plan checks sizes before writing. Use `pack check FILE 4` to verify blocks.

A start maps both host shards, checks them and locks them in memory, 203 GB beside the pack's other needs. The program needs leave for that: `ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in a service. The rows of a round come from anywhere in them, and the second board waits 99 ms at most for the first. As ordinary memory they were swapped out and taken from the map again and again, and a round waited 2 ms for its rows (MEASURED).

**MEASURED** on twelve V100-SXM2-32GB, 185 to 200 W, over HTTP: [every figure](../../docs/deepseek-bench.md).
