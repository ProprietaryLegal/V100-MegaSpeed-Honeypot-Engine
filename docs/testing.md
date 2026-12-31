# Testing

## CPU only

From the repository root on Linux, use the Rust version in `rust-toolchain.toml`. No downloads, model or CUDA toolkit are needed once the toolchain is on `PATH`.

```sh
./build.sh OUT test
./build.sh OUT run -p doors --bin doors-make -- "$PWD" --check
./build.sh OUT clippy --workspace --all-targets -- -D warnings
```

`python3 -B scripts/test_scripts.py` tries `muse.sh`, `qwen4.sh` and `deepseek.sh` with stand-ins for the builds, the download and the server.

The [full scheduler walk](../crates/desk/RULES.md) is slow and runs only on request. To exercise all 39 cases, run `./build.sh OUT test -p desk --lib the_whole_walk -- --ignored`.

## With Muse packs

Set `HONEYPOT_MODEL` to [Muse Glimmer 1.5 NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) with its [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) under `drafter/`. Use absolute paths. For existing packs, skip the build and point `HONEYPOT_PACKS` at the parent of `tp1`, `tp2` and `tp4`.

```sh
export HONEYPOT_PACKS="$PWD/OUT/packs"
./build.sh OUT build --release -p pack --bins --examples
mkdir -p "$HONEYPOT_PACKS"
for n in 1 2 4; do
  OUT/release/pack build "$HONEYPOT_MODEL" "$HONEYPOT_PACKS/tp$n" "$n" "$(nproc)" "$HONEYPOT_MODEL/drafter" || exit
done
OUT/release/examples/cut "$HONEYPOT_PACKS/tp1/rank0.hpk" "$HONEYPOT_PACKS/muse-cut12" 12
./build.sh OUT test -p muse -p paper
```

`-p honeypot` tests how the server times its rounds at the start. It also needs `$HONEYPOT_PACKS/qwen4/tp1`, made as [its README](../crates/qwen4/README.md) says.

For the [picture test](../crates/images/tests/README.md), set `HONEYPOT_PICTURE` to the 256-cell directory containing `ids` and `images` and run `./build.sh OUT test -p desk`. Missing settings mark the corresponding tests ignored. A bad path fails.

The optional Python checks run with `python3` on `PATH`. Run the optional Muse comparisons with `./build.sh OUT test -p paper --release --test muse -- --ignored --nocapture --test-threads=1`. To run only the seeded draw check, put `seeded_head` after `--ignored`. It uses NumPy and the 12-layer pack. The [recorded prompts](../tools/witness/reference.md) need `tokenizers` and `HONEYPOT_STDLIB` pointing at the original Python 3.12 sources. Comparing the first eight layers with Meta’s decoder also requires PyTorch, NumPy, safetensors and Transformers with Muse support.

## With DeepSeek's files

Set `MODEL` to the absolute path of the folder of [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) with `encoding`, `inference` and `tokenizer.json`. Its own code, with PyTorch, NumPy, Pillow and `tokenizers`, says which words 150 conversations with pictures become, and both APIs have to make the same of them.

```sh
mkdir -p OUT
python3 crates/web/tests/deepseek_pictures.py "$MODEL" OUT/rows.jsonl
VOCAB="$MODEL/tokenizer.json" ROWS="$PWD/OUT/rows.jsonl" ./build.sh OUT test -p web --test deepseek_pictures -- --ignored
```

The [page about its pictures](deepseek-pictures.md#tests) has the questions for a running server and what the maker's own code says of our answers.

## Before a card

Run these checks on the CPU before using a card. They run the kernels with tables exactly as large as each door promises and check every access.

```sh
CUDA=/usr/local/cuda-12.8 python3 kernels/test/on_processor.py            # the rounds' multiplies with Muse's matrices: about ten minutes on 16 threads
CUDA=/usr/local/cuda-12.8 python3 kernels/test/on_processor.py --only bits   # the products with weights of twelve and eight bits alone: about one
CUDA=/usr/local/cuda-12.8 python3 kernels/test/on_processor.py --faults   # eighteen wrong lines, each of which has to be caught
```

It takes only the headers of CUDA, g++ 13 or later and an x86-64 processor. `kernels/test/processor/card.h` plays the card, its barriers, shuffles and tensor steps included, so the results are checked as well. What it cannot show is how a V100 orders two blocks that meet in the card's memory, or how fast anything is.

## With a card

Use CUDA 12.8 and a compatible C++20 compiler. Set `CUDA` to the toolkit root or let the build look in `/usr/local/cuda-12.8` and then on `PATH` for `nvcc`. CUDA 12.4.131 rejects the draw kernel launch in `kernels/common/door.hpp`.

Select one idle GPU with `CUDA_VISIBLE_DEVICES`. The Python draw test needs NumPy. The [draft](../kernels/draft/test/README.md) and [vision](../kernels/vision/tests/README.md) reference generators also need PyTorch and model-specific packages.

```sh
kernels/build.sh OUT/kernels sm_70
python3 kernels/draw/check.py OUT/kernels --quick
```

`walk_shared.py` and `walk_draft.py` leave one card out on purpose and want its absence told within a second: build their kernels with `MORE=-DPATIENCE=100000000ull`, for `broken.py` too. With the engine's five seconds that case fails.

A test of a kernel counts only if it fails on a wrong one. The lists `kernels/**/*.json` name one wrong line each; `make_broken.py` of [PLI Volta Builder](https://github.com/ProprietaryLegal/pli-volta-builder) builds them, and `kernels/test/broken.py` shows which test catches which. A review ran every entry of Muse's kernels on 29 December 2026, and all were caught.

For an RTX 3090, replace `sm_70` with `compute_70`. The driver compiles PTX for that card. It can check computed values, but V100 instruction selection, memory use, throughput and interconnect behavior require V100 hardware.
