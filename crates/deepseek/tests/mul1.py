# SPDX-License-Identifier: Apache-2.0
"""Decode both eight-card expert widths and check against ExLlamaV3's CPU oracle.

Arguments: stripes binary, original, Mia v3, path to upstream tests/testlib.
Only the external reference reads the donor directly. Lane arithmetic gets
weights from the eight-rank Rust image. The public input is We the People.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from weights import Stripes

binary, root, mia, upstream = map(Path, sys.argv[1:5])
sys.path.insert(0, str(upstream))
import trellis as oracle


def decode(raw):
    # Recover a 16-bit window from neighbouring u32 words, wrapping to
    # the preceding word of the same tile. Even steps at 2.5 bits take two.
    rows, cols, width = raw.shape
    assert width in (40, 48)
    data = raw.numpy().view("<u4").astype(np.uint64)
    s = np.arange(1, 257) * width // 16
    j, b = np.divmod(s-1, 32)
    # Map the desired output coordinate back to its ring position.
    r, c = np.indices((16, 16))
    i = (r % 8//2)*8 + c%8*32 + r%2 + r//8*2 + c//8*4
    j, b = j[i], b[i].astype(np.uint64)
    word = ((data[:, :, j-1] << 32) | data[:, :, j]) >> (31-b)
    z = (word & 65535) * 0x83dcd12d
    total = sum((z >> shift) & 255 for shift in range(0, 32, 8))
    gain, bias = np.array([0x1eee, 0xc931], dtype="<u2").view("<f2").astype(np.float64)
    values = ((1024+total)*gain+bias).astype(np.float16)
    return torch.from_numpy(values.transpose(0, 2, 1, 3).reshape(rows*16, cols*16))


def hadamard(x):
    y = x.clone()
    for size in (1, 2, 4, 8, 16, 32, 64):
        low, high = y.reshape(-1, 2, size).unbind(1)
        y = torch.stack([low+high, low-high], 1).reshape(x.shape)
    return y / 128**.5


pack = Stripes(binary, root, mia)
for layer in [0, 20]:
    x = pack.read("embed.weight")[[2581, 270, 9637]].double()
    outputs = []
    for matrix in ["w1", "w3", "w2"]:
        name = f"layers.{layer}.ffn.experts.0.{matrix}."
        a, b, marker, raw = [pack.read(name+k) for k in ("suh", "svh", "mul1", "trellis")]
        assert marker.numel() == 1
        if sys.argv[5:] == ["spoil"]:
            raw[0, 0, 0] ^= 1
        values = decode(raw)
        args = [pack.donor.read(name+k) for k in ("trellis", "suh", "svh")]
        bits = 2.5 if layer == 20 else 3
        reference = oracle.dequant_rotated(args[0], bits, "mul1")
        assert np.array_equal(values.numpy(), reference), "wrong codebook values"
        if matrix == "w2":
            x = torch.nn.functional.silu(outputs[0].clamp_max(10))*outputs[1].clamp(-10, 10)
        y = hadamard(hadamard(x*a) @ values.double())*b
        expected = oracle.linear(x, *args, bits, "mul1")
        torch.testing.assert_close(y, expected, rtol=1e-10, atol=1e-10)
        print(name, "marker", marker.item(), "exact codes", values.numel(),
              "cos", torch.nn.functional.cosine_similarity(y, expected).tolist(),
              "max", (y-expected).abs().amax(1).tolist())
        outputs.append(y)
pack.close()
