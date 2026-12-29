# SPDX-License-Identifier: Apache-2.0
"""Recreate the three recorded Muse prompts from Python standard-library sources."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

if __name__ != "__main__":
    # The decoder comparison also needs the original safetensors.
    model = Path(os.environ["HONEYPOT_MODEL"])
witness = Path(__file__).resolve().parents[3] / "tools/witness/reference.json"
digests = [
    "643b57fb8e12dde77f0909c483a48d481e73980ae3c77e931d34c7c06b1bc03f",
    "ee98631f2478537ce280a6070d9d5c4cfa550772b29fbe4bc9bb1593b190e8de",
    "581bf7722d0b4b375a5c1d7d243cc209114abe4a12b8711323dc4d64f84e4034",
]


def draw(library):
    files = sorted(p for p in library.rglob("*.py")
                   if "site-packages" not in p.parts and "test" not in p.parts)
    # Resolve the distribution's absolute sitecustomize link in its own root.
    def source(p):
        if p.is_symlink() and p.readlink().is_absolute():
            return library.parents[2] / p.readlink().relative_to("/")
        return p
    corpus = "\n".join(source(p).read_text(errors="replace") for p in files)
    dice = random.Random(1)
    tokenizer = Tokenizer.from_file(str(Path(os.environ["HONEYPOT_PACKS"]) / "tp1/tokenizer.json"))
    for row, pinned in zip(json.loads(witness.read_bytes()), digests, strict=True):
        length = int(60 * (10000 / 60) ** dice.random()) * 3
        start = dice.randrange(len(corpus) - length)
        text = corpus[start:start + length]
        ids = tokenizer.encode(text).ids
        digest = hashlib.sha256(json.dumps([text, ids]).encode()).hexdigest()
        print(start, length, len(ids), digest, file=sys.stderr)
        assert len(ids) == row["tokens"] and digest == pinned
        words = tokenizer.encode(row["written"], add_special_tokens=False).ids
        assert len(words) == 64 and tokenizer.decode(words) == row["written"]
        yield ids, words


if __name__ == "__main__":
    for prompt, answer in draw(Path(os.environ["HONEYPOT_STDLIB"])):
        print(*prompt, *answer)
