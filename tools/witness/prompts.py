# SPDX-License-Identifier: Apache-2.0
"""Prepare identical input for both engines, even when neither serves /tokenize."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sysconfig
import unicodedata
from dataclasses import dataclass
from functools import cache
from pathlib import Path


@dataclass(frozen=True)
class Question:
    name: str
    text: str
    ids: list[int]
    limit: int

    def digest(self) -> str:
        return hashlib.sha256(json.dumps([self.text, self.ids]).encode()).hexdigest()


def byte_alphabet() -> str:
    # ByteLevel leaves printable Latin-1 bytes alone, moving the rest above 255.
    next_char = 256
    result = ""
    for i in range(256):
        if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255:
            result += chr(i)
        else:
            result += chr(next_char)
            next_char += 1
    return result


def split_pattern(pattern: str, text: str) -> re.Pattern[str]:
    # Expand Muse's Unicode categories only over characters present in the input.
    chars = set(text + "Aa0")
    def category(m: re.Match[str]) -> str:
        return re.escape("".join(sorted(c for c in chars
                                        if unicodedata.category(c).startswith(m[1]))))
    pattern = pattern.replace(r"\p{N}{", r"[\p{N}]{")
    return re.compile(re.sub(r"\\p\{([A-Za-z]+)\}", category, pattern))


class Muse:
    """Only the ByteLevel BPE used by the Muse pack. No automatic BOS."""

    def __init__(self, path: Path):
        spec = json.loads(path.read_bytes())
        model = spec["model"]
        if model["type"] != "BPE" or not model["ignore_merges"] or spec["normalizer"]:
            raise ValueError("expected Muse tokenizer.json")
        self.pattern: str = spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        self.special: dict[str, int] = {x["content"]: x["id"] for x in spec["added_tokens"]}
        self.controls = re.compile("(" + "|".join(map(re.escape, self.special)) + ")")
        self.vocab: dict[str, int] = model["vocab"]
        self.rank = {(a, b): i for i, (a, b) in enumerate(model["merges"])}
        self.alphabet = byte_alphabet()
        self.bytes = {ch: i for i, ch in enumerate(self.alphabet)}
        self.reverse = {i: word for word, i in self.vocab.items()}

    @cache
    def piece(self, word: str) -> list[int]:
        encoded = "".join(self.alphabet[b] for b in word.encode())
        if encoded in self.vocab:
            return [self.vocab[encoded]]
        symbols = list(encoded)
        while True:
            pair = min(((self.rank[p], i) for i, p in enumerate(zip(symbols, symbols[1:]))
                        if p in self.rank), default=None)
            if pair is None:
                return [self.vocab[s] for s in symbols]
            i = pair[1]
            symbols[i:i + 2] = [symbols[i] + symbols[i + 1]]

    def encode(self, text: str) -> list[int]:
        split = split_pattern(self.pattern, text)
        ids: list[int] = []
        for part in self.controls.split(text):
            if part in self.special:
                ids.append(self.special[part])
            else:
                words = split.findall(part)
                if "".join(words) != part:
                    raise ValueError("incomplete Muse split")
                for word in words:
                    ids.extend(self.piece(word))
        return ids

    def source(self, seed: int, size: int) -> tuple[str, list[int]]:
        corpus = library()
        start = random.Random(seed).randrange(len(corpus) - 6 * size - 512)
        # The library contains ASCII lines only, so every token ends on a character.
        src = corpus[start:start + 6 * size + 512]
        ids = self.encode(src)
        if len(ids) < size:
            raise ValueError(f"seed {seed} supplies only {len(ids)} tokens")
        raw = bytes(self.bytes[c] for token in ids[:size] for c in self.reverse[token])
        text = raw.decode("ascii")
        actual = self.encode(text)
        if len(actual) != size:
            raise ValueError(f"seed {seed} cuts inside a token, got {len(actual)} for {size}")
        return text, actual


@cache
def library() -> str:
    root = Path(sysconfig.get_path("stdlib"))
    modules = ("argparse", "ast", "dataclasses", "difflib", "inspect",
               "pickle", "pydoc", "tarfile", "textwrap", "unittest/case")
    return "\n".join(line for name in modules
                     for line in (root / f"{name}.py").read_text(encoding="utf-8").splitlines()
                     if line.isascii())


def conversation(system: str, turns: list[str]) -> str:
    if not turns or len(turns) % 2 != 1:
        raise ValueError("dialogue must end with a user turn")
    text = f"<|begin_of_text|><|start|>system<|message|>{system}<|eot|>"
    for i, line in enumerate(turns):
        role = "user" if i % 2 == 0 else "assistant to=user"
        text += f"<|start|>{role}<|message|>{line}<|eot|>"
    return text + "<|start|>assistant"


def prepare(path: Path, tokenizer: Muse) -> list[Question]:
    result: list[Question] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if "seed" in q:
            text, ids = tokenizer.source(q["seed"], q["tokens"])
        else:
            text = conversation(q["system"], q["turns"]) if "turns" in q else q["prompt"]
            ids = tokenizer.encode(text)
        if not ids or not q["name"] or type(q["limit"]) is not int or q["limit"] <= 0:
            raise ValueError("empty question or invalid limit")
        result.append(Question(q["name"], text, ids, q["limit"]))
    if not result or len({q.name for q in result}) != len(result):
        raise ValueError("empty or duplicate questions")
    return result
