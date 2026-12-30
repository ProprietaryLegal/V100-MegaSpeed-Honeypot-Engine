# SPDX-License-Identifier: Apache-2.0
"""look_back.py MAKER: what the maker's engram.py takes from the tables around a picture, for the test in src/host.rs.

MAKER is the folder of the published model. The compressed vocabulary is replaced by one that a test can write down: word i is number i modulo 99,092.
Prints for each word that is not a picture's row the first of the eight keys behind one, two and three words back, in both tables.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

maker = Path(sys.argv[1])
sys.path.insert(0, str(maker / "inference"))
import engram  # noqa: E402

args = SimpleNamespace(**json.loads((maker / "inference/config.json").read_text()), max_batch_size=1, max_seq_len=64)
engram.build_compressed_token_map = lambda _: ([i % 99092 for i in range(129280)], 99092)
state = engram.NgramHashState(args, engram.EngramLayout.from_args(args), None)
# three words, a picture of the fewest rows there can be, five words
words = [2581, 270, 9637] + [129264] * 4 + [201, 5891, 344, 270, 8]
mask = torch.tensor([[w != 129264 for w in words]])
keys = state(torch.tensor([words]), 0, mask)[0]
for at, word in enumerate(words):
    if word != 129264:
        print(word, keys[at, :, ::8].tolist())
# the same text read in two pieces, cut in the picture and behind its first word
for cut in (5, 8):
    state.cache.fill_(7)
    halves = [state(torch.tensor([words[a:b]]), a, mask[:, a:b])[0] for a, b in ((0, cut), (cut, len(words)))]
    assert torch.equal(torch.cat(halves), keys)
