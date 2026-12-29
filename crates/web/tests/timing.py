# SPDX-License-Identifier: Apache-2.0
"""python timing.py OUT/release/examples/timing PACK/tokenizer.json"""
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[2])
sources = sorted(Path(sysconfig.get_path("stdlib")).glob("*.py"))
text = "\n".join(p.read_text() for p in sources)[:1400000]
ids = tok.encode(text, add_special_tokens=False).ids
assert tok.decode([35]) == "7"
records = []
for n in [100, 10_000, 200_000]:
    words = ids[:n]
    prompt = tok.decode(words, skip_special_tokens=False)
    assert len(words) == n and tok.encode(prompt, add_special_tokens=False).ids == words
    for value in [prompt, words]:
        records.append(json.dumps(dict(prompt=value, stream=True, max_tokens=1), ensure_ascii=False))
subprocess.run(sys.argv[1:], input="\n".join(records).encode(), check=True)
