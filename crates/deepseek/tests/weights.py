# SPDX-License-Identifier: Apache-2.0
"""Check produced bytes against safetensors, including split rows and scales."""
import json
from pathlib import Path
import subprocess
import sys
from safetensors import safe_open
import torch


class Source:
    def __init__(self, path):
        self.path = path
        self.names = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {f: safe_open(path / f, framework="pt", device="cpu") for f in set(self.names.values())}

    def read(self, key):
        return self.files[self.names[key]].get_tensor(key)


def layout(name, cards):
    fields = name.split(".")
    if fields[0] == "layers":
        i = int(fields[1])
        stage = (0 if i < 20 else 4) if cards == 8 else (0 if i < 14 else 4 if i < 28 else 8)
        if fields[2] == "engram":
            stage = 0
    else:
        stage = cards-4
    if ".experts." in name and fields[0] == "layers" and cards == 8:
        return [stage+int(fields[4]) % 4], None
    if ".attn.wq_b." in name or ".wo_a." in name or ".attn_sink" in name or ".w1." in name or ".w3." in name:
        return range(stage, stage+4), 0
    if ".wo_b." in name or ".w2." in name:
        return range(stage, stage+4), 1
    return [stage], None


class Stripes:
    def __init__(self, binary, path, donor=None):
        self.orig = Source(path)
        self.donor = Source(donor) if donor else None
        self.cards = 8 if donor else 12
        self.child = subprocess.Popen([binary, path] + ([donor] if donor else []),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.checked = 0
        self.stripes = 0

    def close(self):
        self.child.stdin.close()
        assert self.child.wait() == 0
        print("checked", self.stripes, "stripes", self.checked, "bytes")

    def read(self, key, spoil=False):
        ranks, cut = layout(key, self.cards)
        donor = self.donor and key.startswith("layers.") and ".experts." in key
        raw = (self.donor if donor else self.orig).read(key)
        plain = raw.reshape(-1).view(torch.uint8)
        expected = raw.chunk(4, cut) if cut is not None else [raw]
        parts = []
        for rank, want in zip(ranks, expected, strict=True):
            self.child.stdin.write(f"{rank} {key}\n".encode())
            self.child.stdin.flush()
            n = int.from_bytes(self.child.stdout.read(8), "little")
            assert n == want.nbytes, (rank, key, n, want.nbytes)
            buf = bytearray(n)
            assert self.child.stdout.readinto(buf) == n
            if spoil:
                buf[-1] ^= 1
            chunk = torch.frombuffer(buf, dtype=torch.uint8)
            assert torch.equal(chunk, want.contiguous().reshape(-1).view(torch.uint8)), (key, rank, "stripe differs")
            parts.append(chunk.view(raw.dtype).reshape(want.shape))
            self.checked += n
            self.stripes += 1
        result = torch.cat(parts, cut) if cut is not None else parts[0]
        assert torch.equal(result.reshape(-1).view(torch.uint8), plain), key
        return result


def native(source, folder):
    # The alternate release stores a scale per 16 and a tensor multiplier.
    # Compare every represented value, allowing recodings of zero.
    import re
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    def decode(b, scale, width):
        b = b.view(torch.uint8)
        n = torch.stack((b & 15, b >> 4), dim=-1).flatten(1)
        v = values[(n & 7).long()] * torch.where(n >= 8, -1., 1.)
        return v * scale.repeat_interleave(width, 1)
    for i in (0, 2, 20):
        paths = sorted(folder.glob(f"native-L{i:02d}-E*.safetensors"))
        assert paths
        for f in paths:
            expert = int(re.fullmatch(r"native-L\d+-E(\d+)", f.stem)[1])
            with safe_open(f, framework="pt", device="cpu") as data:
                for w in ("w1", "w2", "w3"):
                    p = f"layers.{i}.ffn.experts.{expert}.{w}."
                    original = decode(source.read(p+"weight"), source.read(p+"scale").float(), 32)
                    scale = data.get_tensor(w+".weight_scale").float() * data.get_tensor(w+".weight_scale_2").float()
                    folded = decode(data.get_tensor(w+".weight"), scale, 16)
                    diff = (original-folded).abs()
                    print(f.stem, w, "different", diff.count_nonzero().item(), "of", diff.numel(), "max", diff.max().item())
                    assert torch.equal(original, folded), (f, w)


if __name__ == "__main__":
    binary, original, mia, samples = map(Path, sys.argv[1:5])
    for donor in (None, mia):
        check = Stripes(binary, original, donor)
        if len(sys.argv) == 6:
            assert sys.argv[5] == "spoil"
            check.read("layers.0.attn.wo_b.scale", spoil=True)
        for i in [0, 1, 2, 3, 14, 20, 24, 28, 39, 40, 42]:
            start = f"layers.{i}." if i < 40 else f"mtp.{i-40}."
            keys = [k for k in check.orig.names if k.startswith(start) and ".experts." not in k
                    and ".engram.embed." not in k and "bias_vl" not in k]
            expert_source = check.donor if donor and i < 40 else check.orig
            keys.extend(k for k in expert_source.names if k.startswith(start+"ffn.experts.0."))
            for name in keys:
                check.read(name)
            print("checked", check.cards, start, len(keys))
        check.close()
    native(check.orig, samples)
