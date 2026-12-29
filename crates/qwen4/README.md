# Qwen4-35B-A3B

Set `MODEL` to [RadixArk’s NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53). The `qwen4_moe` family keeps the word-group table in host memory. The [model guide](../../docs/qwen4.md) gives the per-card memory calculation.

From the repository root, build into fresh directories. The last command needs Python and NumPy.

```sh
./build.sh OUT build --release -p pack
OUT/release/pack build "$MODEL" OUT/tp1 1 4
OUT/release/pack build "$MODEL" OUT/tp4 4 4
OUT/release/pack check OUT/tp1/rank0.hpk 4
QWEN4_TEST_PACK="$PWD/OUT/tp1" ./build.sh OUT test -p qwen4 --features registered --test plan four_rank_budget_and_bad_rank_order
python3 crates/qwen4/tests/weights.py "$MODEL" OUT/tp1 OUT/tp4
```

The Rust test checks the four-rank budget and rejects ranks in the wrong order. The Python test compares the codes, scales, FP16 conversions and host lookups against the original shards. Run `python3 crates/qwen4/tests/weights.py "$MODEL" spoil` to check that a flipped bit causes failure.

**MEASURED** One V100 at 185 W, 28 December 2026. Greedy decoding matched all 32 reference IDs in the text check. This result covers one request.
