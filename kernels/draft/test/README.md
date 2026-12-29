<!-- SPDX-License-Identifier: Apache-2.0 -->
# Check Muse drafts

Prepare [Muse and its DFlash-2 assistant](../../../docs/testing.md). From the repository root, check the same one-card pack with at most seven guesses and with the drafter disabled.

```sh
./build.sh OUT test -p muse --test drafts
./build.sh OUT build --release -p honeypot
OUT/release/honeypot check "$HONEYPOT_PACKS/tp1" --drafts 7
OUT/release/honeypot check "$HONEYPOT_PACKS/tp1" --drafts 0
```

The [CPU reference](reference.py) reads the model from `HONEYPOT_MODEL` with the assistant under `drafter/`. Set `DFLASH` to the published [dflash/model.py at 1a3834c](https://github.com/z-lab/dflash/blob/1a3834c/dflash/model.py). The script verifies the Git blob before executing it. Use Python with PyTorch, NumPy, safetensors, tokenizers and Transformers with Muse support. Run the first pass before using the saved context for verification.

```sh
mkdir OUT/draft
python3 kernels/draft/test/reference.py "$HONEYPOT_MODEL" OUT/draft < "$DFLASH"
python3 kernels/draft/test/reference.py "$HONEYPOT_MODEL" OUT/draft --verify < "$DFLASH"
```

## Proposal cost

**MEASURED** on an RTX 3090, 300 W limit, 28 December 2026. One greedy order per size, 1,000 prior rows per chat on the one-card pack. Each step ran once to warm up and eight times for timing. The sums of mean step times include launch and amortized synchronization and exclude streamed weight transfers.

| Phase, ms | 1 chat × 8 rows | 4 chats × 5 rows |
|---|---:|---:|
| **target** | **60.583** | **188.084** |
| **draft** | **10.911** | **28.048** |

The largest draft costs were the 35 block multiplies and the output head. Measure throughput on a V100 with resident weights. These step times do not predict it.
