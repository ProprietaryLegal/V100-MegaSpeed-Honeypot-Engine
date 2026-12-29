<!-- SPDX-License-Identifier: Apache-2.0 -->
# Compare greedy answers

The [reference notes](reference.md) describe the recorded one-card example used in the Muse tests. The `questions` directory contains public questions. `prompts.py` prepares the corresponding requests with the checkpoint tokenizer.

For two complete runs in the [record format](record.py), use the same question order, token limits and sampling options.

```sh
python3 tools/witness/compare.py first.json second.json
```

The command checks answer order and completeness before comparing text and token IDs. When scores are available it reports the margin at a disagreement. Exit 0 means equal, 1 means different and 2 means inconclusive. A text-only match cannot establish that the IDs agree.
