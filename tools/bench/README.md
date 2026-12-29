<!-- SPDX-License-Identifier: Apache-2.0 -->
# Measure a local server

Run from the repository root on the Linux host serving the model. The tools use Python 3.10 or newer and the standard library. For the full benchmark, `nvidia-smi` must be available and the server must own the local IPv4 listener and have exclusive use of its cards.

```sh
url=http://127.0.0.1:8000
python3 tools/bench/several.py "$url" --chats 1,2,4 --context 1000 --laps 2
python3 tools/bench/bench.py "$url" --server-log serve.log --out run.json
```

`several.py` warms each prompt before measuring concurrent replies. The sum of each chat’s own rate excludes time before its first token. The wall rate includes waiting.

`bench.py` measures reads, writes, reuse and latency under load. The server must support `/tokenize` and streamed chat completions with usage and cached token counts. Supply `--model ID` if more than one model is listed. `serve.log` is what the server wrote at its start (`scripts/muse.sh 0 2> serve.log`): it says how much room its cards have for chats. Use a new output file each time.

For two complete runs with matching settings, Python text and hardware, run `python3 tools/bench/compare.py first.json second.json`. A range larger than 30% of its mean makes the result inconclusive. Run `python3 -B tools/bench/test_bench.py -v` to check the measurement tools without a GPU.
