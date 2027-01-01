# Qwen4 on one or four V100s

Use one Tesla V100 with 32 GB, or four with 16 or 32 GB each. Of four, every pair must have an NVLink. Check with `nvidia-smi topo -m`. If any pair has no link, use [our package of December 27, 2026](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/blob/main/docs/details.md#without-nvlink-or-with-more-room).

Follow [Run it](../README.md#run-it) for Linux, the driver, CUDA and Rust. Leave 100 GB of disk free for one card, 115 GB for four. From the top of the checkout, give the card numbers from `nvidia-smi`.

```bash
scripts/qwen4.sh 0                     # one card with 32 GB
scripts/qwen4.sh 0 1 2 3               # four cards
WEIGHTS=pli scripts/qwen4.sh 0 1 2 3   # the same with PLI Labs' own rounding
```

The first run fetches [RadixArk’s weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) and [Inco AI’s DFlash 2 drafter](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272), checks each file, builds the engine and packs the weights. The next run uses the same pack. `WEIGHTS=pli` takes [PLI Labs' NVFP4](https://huggingface.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4) instead, 14 % closer to Qwen's 16-bit original, and keeps its files and pack apart. `HONEYPOT_HOME` puts the files somewhere else. It defaults to `out`. To do the work before the cards are free, run `scripts/qwen4.sh --prepare 1` for one card or `scripts/qwen4.sh --prepare 4` for four.

In a second terminal, try a question.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number only."}],"temperature":0,"reasoning_effort":"none"}'
```

The answer is 391. Use `"reasoning_effort":"low"` to see the reasoning. On `/v1/messages`, use `"thinking":{"type":"enabled","budget_tokens":1024}` with `"max_tokens":2048`. Both [APIs](http.md) take tools.

One chat can have up to 262,144 tokens, including its answer. Four chats can run together. They share the room the server prints at startup: 268,640 tokens on one card and 296,816 on four with 16 GB, so long chats may have to wait for one another, and 1,048,576 on four with 32 GB. The word table alone takes 20.5 GB of host memory. The server used up to 27.1 GB of host memory in the two text runs on December 30.

Pictures need four cards: start with `PICTURES=1 scripts/qwen4.sh 0 1 2 3`. The first time, the script adds a file of about 900 MB. It reuses the four text files. Keep both folders together under `packs`.

`PORT` changes the port. `OPTIONS='--drafts 0' scripts/qwen4.sh` turns the drafter off. [How Qwen4 works](qwen4.md).

## Repeat the text measurements

Use the [four-card package’s benchmark](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-Qwen4-35B-A3B-NVFP4-4x16GB/tree/5ea64ddfd8a9ed2f5de13d17aaf4b2c2c2329c9f/tools) with Python 3.10 or later. Start the text server above. On four 32 GB cards, we set `OPTIONS='--room 16602103808'` to leave space for the driver within the 16,144 MiB limit. In the shell that started the server we typed `sudo prlimit --pid $$ --rtprio=1:1` first, as [we advise](details.md#run-it) for a busy machine. In a separate terminal, from the four-card package’s folder, run

```bash
python3 tools/bench.py run --url http://127.0.0.1:8000 --out qwen4-results \
  --reads 8000,32000,120000 --contexts 1000,61000 --turn-context 61000 \
  --quotes 1000,60000,120000,240000 --chats 1,2,4 --passes 2 \
  --smi 'nvidia-smi -i 0,1,2,3' --rounds-metric ''
```

For one card, give `--smi 'nvidia-smi -i 0'`. Use a fresh output folder. The second run asks the questions in reverse. Check `SUMMARY.md` in that folder for the actual prompt lengths and the two values behind each average.
