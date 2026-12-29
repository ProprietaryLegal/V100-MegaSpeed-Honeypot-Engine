# SPDX-License-Identifier: Apache-2.0
"""Write independent reference rows. Run from the workspace root."""
import argparse
import base64
import gettext
import json
from pathlib import Path
import random
import sysconfig

import tokenizers
import tiktoken

SAMPLES = [
    "", "Hello, world!", "漢字 first. ABCdef XY!fooBar 'RE I’ll we've DON'T",
    " \t\n\r   /🙋🏿‍♀️/ 1٢३４5Ⅳ #\u0301éシナイ",
    "e\u0301 \U00010348 שלום مرحبا 한\u00a0ԲԸա ไทย!", "<|message|>🔥<|eom|>",
    "\0\u0085\ufeff\ufffd\ufdd0\uffff\U0010ffff", "𑨋\u0345ש̵\u0345", "abcd\x1c\x1e \r \t\n   ",
    "a'S a'ſ a'ß a'ẞ a'ſſ a’M A'Re a'LL", "XⅠⅢⅣ １２３４ 𐐀𐐨 ჻👩‍👧‍👧🇿🇦",
    b"\xed\xa0\x80\xfcF\xfe\x80".decode(errors="replace"),
]


def corpus():
    yield from SAMPLES
    for p in sorted(Path("docs").glob("*.md")) + [Path("AGENTS.md"), Path("README.md")]:
        yield p.read_text()
    std = Path(sysconfig.get_path("stdlib"))
    lines = sorted({s for p in std.glob("*.py") for s in p.read_text().splitlines() if s.strip()})
    rng = random.Random(1228)
    yield from rng.sample(lines, 12500)
    languages = sorted(Path("/usr/share/locale").glob("*/LC_MESSAGES/iso_3166-1.mo"))
    assert len(languages) > 40
    for p in languages:
        with p.open("rb") as f:
            items = gettext.GNUTranslations(f)._catalog
        yield "\n".join(value for key, value in items.items() if key)
    for unit in [" ", "\t", "\n", "0", "𐒡", "a", "中", "!", "\u0301", "\r\n \n "]:
        yield unit * 4097 + " end"
    alphabet = " aA.Zc_!?<>|$'Ss\t\n\r/\u200d\u200b\ufe0f\u2028\u00a0🙂😂🤦🏾🚀❤️" \
               "12𝟛９३Ⅳ⅔İıſßéﬃĐǅəĳʰބ字カあん\u0301\u061c。\\\0"
    for i in range(10000):
        pool = alphabet if i % 3 else "".join(chr(rng.randrange(0x110000)) for _ in range(70))
        yield "".join(c for c in rng.choices(pool, k=rng.randint(8, 120)) if not 0xd800 <= ord(c) <= 0xdfff)


def hf(path):
    tok = tokenizers.Tokenizer.from_file(str(path))
    added = [a.content for a in tok.get_added_tokens_decoder().values()]

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    def split(s):
        return [end for _, (_, end) in tok.pre_tokenizer.pre_tokenize_str(s)]

    def decode(ids, skip):
        return tok.decode(ids, skip_special_tokens=skip)

    return encode, split, decode, added, tok.get_vocab_size()


def nano(path):
    data = json.loads(path.read_bytes())
    pat = data["config"]["pattern"]
    marks = {a["token_str"]: a["rank"] for a in data["special_tokens"]}
    entries = {base64.b64decode(a["token_bytes"]): a["rank"] + len(marks) for a in data["vocab"]}
    enc = tiktoken.Encoding(name="v15", pat_str=pat, mergeable_ranks=entries, special_tokens=marks)
    # Match the Unicode 16 classes in tiktoken. Python regex now uses a later UCD.
    scanner = tokenizers.pre_tokenizers.Split(tokenizers.Regex(pat), behavior="isolated")
    controls = {a["rank"] for a in data["special_tokens"] if a["is_control"]}

    def encode(s):
        return enc.encode(s, allowed_special="all")

    def split(s):
        return [end for _, (_, end) in scanner.pre_tokenize_str(s)]

    def decode(ids, skip):
        return enc.decode([i for i in ids if not skip or i not in controls])

    return encode, split, decode, marks, enc.n_vocab


def compact(model, dest):
    # A prefix of the pack, with the added IDs moved immediately after it.
    data = json.loads(model.read_bytes())
    bpe = data["model"]
    vocab = {k: v for k, v in bpe["vocab"].items() if v < 512}
    bpe["vocab"] = vocab
    bpe["merges"] = [[x, y] for x, y in bpe["merges"] if x in vocab and y in vocab and x + y in vocab]
    data["added_tokens"] = [a for a in data["added_tokens"] if "reserved_special" not in a["content"]]
    for i, a in enumerate(data["added_tokens"], len(vocab)):
        a["id"] = i
    if data["post_processor"]["type"] == "TemplateProcessing":
        data["post_processor"]["special_tokens"]["<|begin_of_text|>"]["ids"] = [len(vocab)]
    dest.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("models", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--small", action="store_true")
    cli.add_argument("--families", nargs="+", default=["muse", "inkling2", "qwen4", "deepseek41", "nano"])
    args = cli.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    for family in args.families:
        model = args.models / family / ("tekken.json" if family == "nano" else "tokenizer.json")
        if args.small:
            assert family in ("muse", "inkling2")
            sample = args.dest / f"{family}.json"
            compact(model, sample)
            model = sample
        encode, split, decode, added, size = (nano if family == "nano" else hf)(model)
        rows = list(SAMPLES if args.small else corpus())
        rows.extend("!" + mark + mark + "a" for mark in added)
        if not args.small:
            assert len(set(rows)) >= 20000
        with (args.dest / f"{family}.words").open("w") as out:
            for text in rows:
                ids = encode(text)
                row = [text, ids, split(text), decode(ids, False), decode(ids, True)]
                print(json.dumps(row, ensure_ascii=False), file=out)
            # Arbitrary model outputs include bytes that never form a UTF-8 code point.
            rng = random.Random(93)
            for _ in range(8 if args.small else 512):
                ids = rng.choices(range(size), k=29) + rng.choices(range(256), k=7)
                print(json.dumps([None, ids, [], decode(ids, False), decode(ids, True)], ensure_ascii=False), file=out)
        print(f"{family}: {len(rows)} texts, {len(added)} added, vocabulary {size}", flush=True)


if __name__ == "__main__":
    main()
