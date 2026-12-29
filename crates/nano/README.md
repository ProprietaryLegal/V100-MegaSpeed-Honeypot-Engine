<!-- SPDX-License-Identifier: Apache-2.0 -->
# Mistral 5 Nano

Set `MODEL` to the [NemoChonk Nano 95B A7B preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) with `params.json`, `tekken.json` and all four weight shards. Run from the repository root. The output pack directory must be new.

```sh
./build.sh OUT build --release -p pack
OUT/release/pack build "$MODEL" OUT/tp4 4 4
for r in 0 1 2 3; do OUT/release/pack check "OUT/tp4/rank$r.hpk" 4 || exit; done
NANO_PACK="$PWD/OUT/tp4" ./build.sh OUT test -p nano --features registered
```

The Rust tests use the checkpoint tokenizer and four real rank files to check chat formatting, memory limits and launch order on the CPU. They cannot verify NVLink traffic.

**MEASURED** Four V100-SXM2-32GB cards at 185 W and 1,053 MHz memory, 28 and 29 December 2026. Both full-model runs returned all 32 expected token IDs. See [Nano measurements and storage](../../docs/nano.md) for the timings, context sizes and draft settings.
