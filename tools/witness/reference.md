<!-- SPDX-License-Identifier: Apache-2.0 -->
# One-card Muse reference

**UPSTREAM** Muse Glimmer 1.5, revision `89ee7335e1`, 28 December 2026 at 08:50 UTC. One V100 at 200 W, one-card pack, drafting enabled. The recorded example contains the first three prompts’ token counts, leading scores and 64-token continuations. The output IDs were not recorded. This is a test fixture, separate from the full run format used by `compare.py`.

The prompt generator samples sorted Python 3.12 standard-library source files with seed 1. [prompts.py](../../crates/paper/tests/prompts.py) checks the text and token IDs against pinned hashes. A different Python distribution can change those bytes. The script also checks that encoding and decoding the recorded answers reproduces their text.

Use a fixed prompt, greedy selection, seed, chunk size and request order when investigating a mismatch. Record cache hits. Collect scores separately from timing runs.
