#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""prepare.py WEIGHTS NEW_FOLDER : DeepSeek's published files as the packer reads them.
WEIGHTS holds the publisher's folder, all 48 shards. NEW_FOLDER gets a link to each file and beside them token-map.bin, the number under which the tables of word
groups know each word of the vocabulary: " The", "the" and "THE" are one word there. Needs no package. The rule is the publisher's (inference/engram.py), and the
sum below is that of the map their own code makes."""
import hashlib
import json
import struct
import sys
import unicodedata
from pathlib import Path

NAMES = ["config.json", "chat_template.jinja", "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json"]
SHARDS = [f"model-{n:05d}-of-00048.safetensors" for n in range(1, 49)]
BYTES = 510296712944
MAP = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
# Unicode's White_Space. Python's own strip takes four control characters more.
BLANK = "\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


def letters() -> dict[str, int]:
    """The byte behind each letter of a byte-level vocabulary: what prints stands for itself, the others follow from 256 on."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + n): b for n, b in enumerate(rest)}


def folded(text: str) -> str:
    """What two spellings of a word have in common."""
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    text = "".join(c.lower() for c in text if unicodedata.category(c)[0] != "M")
    for blank in "\t\r\n":
        text = text.replace(blank, " ")
    while "  " in text:
        text = text.replace("  ", " ")
    return text if text == " " else text.strip(BLANK)


def numbers(tokenizer: dict) -> list[int]:
    words = {number: word for word, number in tokenizer["model"]["vocab"].items()} | {a["id"]: a["content"] for a in tokenizer["added_tokens"]}
    byte, seen, out = letters(), {}, []
    for number in range(len(words)):
        word = words[number]
        raw = bytes(byte[c] for c in word) if all(c in byte for c in word) else word.encode()
        text = raw.decode(errors="replace")
        # A part of a letter has no spelling to fold.
        key = word if "\ufffd" in text else folded(text) or text
        out.append(seen.setdefault(key, len(seen)))
    return out


def main(weights: Path, folder: Path) -> None:
    total = sum((weights / shard).stat().st_size for shard in SHARDS)
    if total != BYTES:
        sys.exit(f"the 48 shards in {weights} have {total} bytes, the published ones {BYTES}")
    table = numbers(json.loads((weights / "tokenizer.json").read_bytes()))
    data = struct.pack(f"<{len(table)}I", *table)
    if hashlib.sha256(data).hexdigest() != MAP:
        sys.exit(f"the map of the vocabulary is not the publisher's (this Python knows Unicode {unicodedata.unidata_version})")
    folder.mkdir()
    for name in NAMES + SHARDS:
        (folder / name).symlink_to((weights / name).resolve(strict=True))
    (folder / "token-map.bin").write_bytes(data)
    print(f"{folder}: 48 shards, {total} bytes, {len(set(table))} spellings of {len(table)} words")


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
