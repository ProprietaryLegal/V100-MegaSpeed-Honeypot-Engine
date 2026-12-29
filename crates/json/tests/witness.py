# SPDX-License-Identifier: Apache-2.0
"""python tests/witness.py OUT/release/examples/witness tokenizer.json"""
import json
import pathlib
import subprocess
import sys

executable, path = sys.argv[1:]
source = pathlib.Path(path).read_bytes()
assert len(source) >= 28_000_000, "expected the full Muse tokenizer"
document = json.loads(source)
sample = list(document["model"]["vocab"].items())[::10]
assert len(sample) >= 10_000
docs = [
    {name: [index, -index, index / 17, None, True, False, "\x00\n🪐\t\\\""], "nested": {}}
    for name, index in sample if name != "nested"
]
docs.extend(document["added_tokens"])
lines = [json.dumps(d, ensure_ascii=i % 2 == 0) for i, d in enumerate(docs)]
output = subprocess.run([executable], input="\n".join(lines).encode(), stdout=subprocess.PIPE, check=True)
for expected, line in zip(docs, output.stdout.rstrip(b"\n").split(b"\n"), strict=True):
    assert json.loads(line) == expected
print(f"{len(docs)} documents match Python json")
result = subprocess.run([executable, path], capture_output=True, check=True)
assert json.loads(result.stdout, object_pairs_hook=tuple) == json.loads(source, object_pairs_hook=tuple)
elapsed = int(result.stderr)
print(f"{len(source)} bytes, parse only {elapsed / 1e6:.3f} ms, ordered contents match")
assert elapsed < 500_000_000
