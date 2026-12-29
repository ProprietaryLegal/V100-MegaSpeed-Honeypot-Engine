# SPDX-License-Identifier: Apache-2.0
"""Write exact-length timing inputs and IDs from the existing Muse comparison corpus."""
import json
from pathlib import Path
import sys
import sysconfig
from tokenizers import Tokenizer

tok = Tokenizer.from_file(sys.argv[1])
for filename in [*sys.argv[2:], "stdlib"]:
    if filename == "stdlib":
        sources = sorted(Path(sysconfig.get_path("stdlib")).glob("*.py"))
        text = "\n".join(p.read_text() for p in sources)[:1400000]
    else:
        text = Path(filename).read_text()
    words = tok.encode(text, add_special_tokens=False).ids
    full = words if len(words) >= 200000 else tok.encode(text * (2 + 200000 // len(words)), add_special_tokens=False).ids
    for n in (30000, 200000):
        s = tok.decode(full[:n], skip_special_tokens=False)
        assert tok.encode(s, add_special_tokens=False).ids == full[:n]
        print(json.dumps([Path(filename).stem, s, full[:n]]))
