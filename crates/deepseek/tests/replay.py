# SPDX-License-Identifier: Apache-2.0
"""Export the first real DSpark chain and actual lookup bytes, then drive the Rust desk."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch
from tokenizers import Tokenizer
from weights import Source

binary, original, reference = map(Path, sys.argv[1:4])
source = Source(original)
hashes = torch.load(reference / "input.pt", weights_only=True)["ngrams"][0]
hashes.numpy().astype("<u8").tofile(reference / "hashes.bin")


def features(indices, path):
    rows = []
    for index, layer in enumerate((1, 14)):
        prefix = f"layers.{layer}.engram.embed."
        cols = [source.read(prefix+k).view(torch.uint8)[indices[:, index]] for k in ("weight", "scale")]
        rows.append(torch.cat(cols, dim=-1))
    torch.stack(rows).numpy().tofile(path)


def hash_state(original):
    """The publisher's own numbers of word groups."""
    sys.path.insert(0, str(original / "inference"))
    from engram import EngramLayout, NgramHashState

    class Vocabulary:
        backend_tokenizer = Tokenizer.from_file(str(original / "tokenizer.json"))

        def __len__(self):
            return self.backend_tokenizer.get_vocab_size()

    config = json.loads((original / "inference/config.json").read_text())
    args = SimpleNamespace(**config, max_batch_size=1, max_seq_len=256)
    return NgramHashState(args, EngramLayout.from_args(args), Vocabulary())


features(hashes, reference / "features.bin")
words = torch.load(reference / "draft.pt", weights_only=True)["words"]
words.numpy().astype("<i4").tofile(reference / "proposal.bin")
if len(sys.argv) == 4:
    subprocess.run([binary, original, reference], check=True)
else:
    continued = Path(sys.argv[4])
    v = torch.load(continued / "verified.pt", weights_only=True)
    after = torch.load(continued / "draft.pt", weights_only=True)["words"]
    assert torch.equal(words, v["proposal"])
    keep = v["committed"].size(1)-3
    assert 1 <= keep <= 6
    assert torch.equal(after[:, :1], v["target"][:, keep-1:keep])
    assert torch.equal(words[:, 1:keep], v["target"][:, :keep-1])
    assert keep == 6 or words[0, keep] != after[0, 0]
    answer = torch.cat([v["target"][:, :keep], after[:, 1:]], 1)
    answer.numpy().astype("<i4").tofile(continued / "answer.bin")
    full = torch.cat((v["committed"], after), 1)
    features(hash_state(original)(full, 0)[0, -6:], continued / "resumed.bin")
    subprocess.run([binary, original, reference, "verify", continued], check=True)
