# SPDX-License-Identifier: Apache-2.0
"""Write small hpk samples in a fresh directory and inspect them from outside Rust."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from weights import Source, layout
import torch

staged, original, mia, scratch = map(Path, sys.argv[1:5])
with tempfile.TemporaryDirectory(dir=scratch) as folder:
    for cards, donor in [(12, None), (8, mia)]:
        directory = Path(folder) / str(cards)
        digest = hashlib.sha256()
        for root in [original] + ([donor] if donor else []):
            digest.update((root / "model.safetensors.index.json").read_bytes())
        start = time.monotonic()
        subprocess.run([staged, "sample", original, directory, digest.hexdigest()] + ([donor] if donor else []), check=True)
        elapsed = time.monotonic()-start
        main = Source(original)
        alternate = Source(donor) if donor else None
        samples = list(directory.glob("*.hpk"))
        assert len(samples) == cards//4
        total, count = 0, 0
        for path in samples:
            with path.open("rb") as f:
                prefix = f.read(24)
                assert prefix[:8] == b"HONEYPK\0"
                size = int.from_bytes(prefix[12:16], "little")
                head = json.loads(f.read(size))
                assert head["family"] == "deepseek_1214_sample"
                assert head["fingerprint"] == digest.hexdigest()
                where = (size+24+2097151)//2097152 * 2097152
                assert path.stat().st_size == where+head["data_bytes"]
                rank = head["rank"]
                assert rank % 4 == 0
                offset = 0
                for w in head["tensors"]:
                    name = w["name"]
                    assert w["layout"] == "native"
                    src = alternate if donor and name.startswith("layers.") and ".experts." in name else main
                    raw = src.read(name)
                    ranks, cut = layout(name, cards)
                    assert rank in ranks
                    if cut is not None:
                        raw = raw.chunk(4, cut)[0]
                    offset = (offset+255)//256 * 256
                    assert w["offset"] == offset and w["bytes"] == raw.nbytes
                    f.seek(where+offset)
                    buf = bytearray(raw.nbytes)
                    assert f.readinto(buf) == len(buf)
                    assert torch.equal(raw.contiguous().reshape(-1).view(torch.uint8),
                                       torch.frombuffer(buf, dtype=torch.uint8)), name
                    total += raw.nbytes
                    offset += raw.nbytes
                    count += 1
        print(cards, "cards,", count, "tensors,", total, "bytes matched, write + CRC read seconds", elapsed)
