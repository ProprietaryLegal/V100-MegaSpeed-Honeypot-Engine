# SPDX-License-Identifier: Apache-2.0
"""Exercise three forms in one bank. Compare actual stripes against both releases."""
from pathlib import Path
import subprocess
import sys
import tempfile

from safetensors import safe_open
import torch

from weights import Source

binary, original, mia, native, work = map(Path, sys.argv[1:6])
source, donor = Source(original), Source(mia)
native_ids = {0: (59, 383), 2: (38, 309), 20: (184, 191)}
values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])


def decode(codes, scale, group):
    packed = codes.view(torch.uint8)
    n = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
    return values[(n & 7).long()] * torch.where(n >= 8, -1., 1.) * scale.repeat_interleave(group, 1)


def form(i, e):
    if i in native_ids:
        if e == 0:
            return "exl3"
        if e in native_ids[i]:
            return "nvfp4"
    return "mx4"


def read(rank, name, expected):
    child.stdin.write(f"{rank} {name}\n".encode())
    child.stdin.flush()
    n = int.from_bytes(child.stdout.read(8), "little")
    assert n == expected.nbytes, (rank, name, n, expected.nbytes)
    data = bytearray(n)
    assert child.stdout.readinto(data) == n
    result = torch.frombuffer(data, dtype=torch.uint8)
    assert torch.equal(result, expected.contiguous().reshape(-1).view(torch.uint8)), (name, rank)
    return result.view(expected.dtype).reshape(expected.shape)


with tempfile.TemporaryDirectory(dir=work) as folder:
    recipe = Path(folder)/"experts.tsv"
    recipe.write_text("".join(f"{i}\t{e}\t{form(i,e)}\n" for i in range(40) for e in range(384)))
    with subprocess.Popen([binary, original, mia, recipe], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        for i, ids in native_ids.items():
            board = 0 if i < 20 else 4
            prefix = f"layers.{i}.ffn.experts."
            for name in donor.names:
                if name.startswith(prefix+"0."):
                    read(board, name, donor.read(name))
            for e in (1, *ids):
                for w in ("w1", "w3", "w2"):
                    key = f"{prefix}{e}.{w}."
                    codes, scales = source.read(key+"weight"), source.read(key+"scale")
                    cut = 1 if w == "w2" else 0
                    expected = scales
                    if e in ids:
                        expected = (scales.float().repeat_interleave(2, 1) * 256).to(torch.float8_e4m3fn)
                    chunks = [read(board+r, key+"weight", part) for r, part in enumerate(codes.chunk(4, cut))]
                    factors = [read(board+r, key+"scale", part) for r, part in enumerate(expected.chunk(4, cut))]
                    if e in ids:
                        folded = decode(torch.cat(chunks, cut), torch.cat([s.float() for s in factors], cut)/256, 16)
                        assert torch.equal(folded, decode(codes, scales.float(), 32))
                        with safe_open(native/f"native-L{i:02d}-E{e:03d}.safetensors", framework="pt", device="cpu") as file:
                            scale = file.get_tensor(w+".weight_scale").float() * file.get_tensor(w+".weight_scale_2")
                            official = decode(file.get_tensor(w+".weight"), scale, 16)
                        assert torch.equal(folded, official), (key, "different from LibertAI")
            print("three forms, four ranks, exact values at layer", i)
        child.stdin.close()
        assert child.wait() == 0
