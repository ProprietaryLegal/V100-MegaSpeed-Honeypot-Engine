# SPDX-License-Identifier: Apache-2.0
"""Independent byte check for every rank, directly against the safetensors."""
import json
from pathlib import Path
import sys

import numpy as np

PREFIX = "model.language_model."
PLE = PREFIX + "layers.1.ple.ple_embedding."
SCALE = PLE + "ngram_embedding.weight_scale"


def header(file):
    with file.open("rb") as src:
        n = int.from_bytes(src.read(8), "little")
        return 8 + n, json.loads(src.read(n))


class Source:
    def __init__(self, root):
        self.fields = {}
        for file in sorted(root.glob("*.safetensors")):
            base, tensors = header(file)
            raw = np.memmap(file, np.uint8, "r")
            for name, t in tensors.items():
                if name.startswith(PREFIX) or name == "lm_head.weight":
                    assert name not in self.fields
                    start, end = t["data_offsets"]
                    self.fields[name] = (raw[base + start:base + end], t["dtype"], t["shape"])
        assert sum(a.size for a, _, _ in self.fields.values()) == 44_250_802_716

    def get(self, name):
        raw, kind, shape = self.fields[name]
        return raw.view({"F32": "<f4", "I64": "<i8", "BF16": "<u2",
                         "F8_E4M3": "u1", "U8": "u1"}[kind]).reshape(shape)


def image(file):
    with file.open("rb") as f:
        assert f.read(8) == b"HONEYPK\0"
        assert int.from_bytes(f.read(4), "little") == 1
        n = int.from_bytes(f.read(4), "little")
        f.seek(24)
        h = json.loads(f.read(n))
    base = ((24 + n + 2097151) // 2097152) * 2097152
    assert file.stat().st_size == base + h["data_bytes"]
    return h, np.memmap(file, np.uint8, "r", base)


def check(label, got, expected):
    if not np.array_equal(got, expected):
        raise ValueError(f"{label} differs from checkpoint, shapes {got.shape}, {expected.shape}")


def unpack(packed, rows, groups, codes):
    # Recover logical [row,group] with the physical warp broken into
    # [high 4, quad, within 4]. Exchange high 4 and quad.
    stride = 8 if codes else 1
    a = packed.reshape(rows // 32, groups, 2, 4, 4, stride)
    a = a.transpose(0, 3, 2, 4, 1, 5).reshape(rows, groups, stride)
    if not codes:
        return a[..., 0]
    # Within a group of eight, two bytes of evens then two of odds.
    a = a.view("<u4")
    b = (a & 0xffff) | ((a >> 16).astype(np.uint64) << 32)
    b = (b | (b << 8)) & 0x00ff00ff00ff00ff
    b = (b | (b << 4)) & 0x0f0f0f0f0f0f0f0f
    return (b | (b >> 28)).astype("<u4").view("u1").reshape(rows, groups * 8)


def verify_rank(source, file, count, rank):
    h, raw = image(file)
    assert (h["family"], h["cards"], h["rank"]) == ("qwen4_moe", count, rank)
    assert h["data_bytes"] == {1: 23771217920, 4: 9418309632}[count]
    needed = {k for k in source.fields if not k.startswith(PLE)
              and not k.endswith((".weight_scale_2", ".input_scale"))}
    globals_checked = 0
    for t in h["tensors"]:
        name = t["name"]
        key = name if name == "lm_head.weight" else PREFIX + name
        needed.remove(key)
        want = source.get(key)
        data = raw[t["offset"]:t["offset"] + t["bytes"]]
        if ".experts." in key:
            codes = key.endswith(".weight")
            assert t["layout"] == ("qpn2" if codes else "qpn2_scales")
            axis = 1 if ".down_proj." in key else 0
            want = np.split(want, count, axis=axis)[rank]
            rows, width = want.shape
            assert t["shape"] == [rows, width * (2 if codes else 1)]
            check(name, unpack(data, rows, width // 8 if codes else width, codes), want)
            if codes:
                check(name, np.float32(t["global_scale"]), source.get(key + "_scale_2"))
                globals_checked += 1
        else:
            if name == "lm_head.weight":
                want = np.split(want, count)[rank]
            assert t["layout"] == "fp16" and tuple(t["shape"]) == want.shape
            got = data.view("<u2").reshape(want.shape)
            for start in range(0, len(want), 1024):
                bits = want[start:start+1024].astype("<u4") << 16
                check(name, got[start:start+1024], bits.view("<f4").astype("<f2").view("<u2"))
    assert not needed and globals_checked == 30720
    print(f"{file}: {len(h['tensors'])} planes, {globals_checked} globals, exact", flush=True)
    return h


def verify(source, root, count):
    heads = [verify_rank(source, root / f"rank{r}.hpk", count, r) for r in range(count)]
    assert all(h["sizes"] == heads[0]["sizes"] for h in heads)
    sizes = heads[0]["sizes"]
    for name in ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"]:
        check(name, sizes[name], source.get(PLE + name))
    check("ple_scale", np.float32(sizes["ple_scale"]), source.get(SCALE)[0])
    data = np.memmap(root / "ple.fp8", np.uint8, "r").reshape(128, 1250028, 128)
    for i in range(128):
        name = PLE + f"ngram_embedding.shard_{i}.weight"
        check(name, data[i], source.get(name))
    print(f"{root}: all 128 host shards and lookup parameters exact", flush=True)
    return {h["fingerprint"] for h in heads}


def spoil(source):
    name = PREFIX + "layers.0.mlp.experts.0.gate_proj.weight"
    actual = source.get(name)[0, :8].copy()
    damaged = actual.copy()
    damaged[0] ^= 1
    check(name, damaged, actual)


if __name__ == "__main__":
    source = Source(Path(sys.argv[1]))
    if sys.argv[2:] == ["spoil"]:
        spoil(source)
    else:
        first, fourth = map(Path, sys.argv[2:])
        assert len(verify(source, first, 1) | verify(source, fourth, 4)) == 1
