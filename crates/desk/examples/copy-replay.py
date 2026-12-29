# SPDX-License-Identifier: Apache-2.0
"""Feed the paired public-desk replay. Print word IDs only to the consumer.

HONEYPOT_REPLAY names a folder with three files. Ours are not published; make your own:
  tests/data/code.txt, tests/data/legal.txt   two long plain texts, source code and law
  results/tree-ab2/2-tree2.json               a list of recorded answers, each {"kind": "code" or "prose", "text": which one, from 0, "context": tokens before it, "answer": its text}
"""
import json
import os
from pathlib import Path
import sys

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/bench"))
from prompts import ASK, PASSAGE

tok = Tokenizer.from_file(str(Path(os.environ["HONEYPOT_PACKS"]) / "tp1/tokenizer.json"))
replay = Path(os.environ["HONEYPOT_REPLAY"])
code, legal = [(replay / "tests/data" / (name + ".txt")).read_text() for name in ("code", "legal")]

if sys.argv[1:] == ["--time"]:
    print(*tok.encode((code + legal) * 20, add_special_tokens=False).ids[:260000])
    sys.exit()


def send(kind: str, prompt: str, answer: str) -> None:
    a, b = (tok.encode(text, add_special_tokens=False).ids for text in (prompt, answer))
    print(kind, len(a), *a, *b)


for size in (1000, 30000):
    filler = tok.decode(tok.encode(code * 4, add_special_tokens=False).ids[:size])
    task = ("Keep the marked passage for the question at the end.\n\nBEGIN PASSAGE\n" + PASSAGE
            + "\nEND PASSAGE\n\n" + filler + "\n\n---\n\nRepeat the text between BEGIN PASSAGE and END PASSAGE word for word. No marks, no explanation.")
    send("quote", task, PASSAGE)

# The same file with one name changed throughout.
source = "\n".join(code.splitlines()[:150])
send("edit", source + "\n\n---\nGive the whole file above again with 'num_tokens' renamed to 'num_tokens_checked' everywhere and nothing else changed. Only the file.",
     source.replace("num_tokens", "num_tokens_checked"))

# Rebuild the questions and replay the recorded answers.
for record in json.loads((replay / "results/tree-ab2/2-tree2.json").read_text()):
    kind = record["kind"]
    if kind in ("code", "prose"):
        index, size = record["text"], record["context"]
        book = code if kind == "code" else legal + code
        start = index * 7919
        body = (book * (3 + 5 * size // len(book)))[start:start + int(4.1 * size)]
        send(kind, f"Text {index}.{size}.{kind}\n{body}\n\n---\n\n{ASK[kind]}", record["answer"])
