# SPDX-License-Identifier: Apache-2.0
"""flash_tall_data.py ORIGINAL SHIM OUT with the same first two paths as
crates/deepseek/tests/reference.py. Run on the CPU with four threads.

Keep both the raw expert IDs and their inputs. The short Rust cut has space
for six rows. Use its publisher reference with a longer sequence here.
"""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "kernels"), str(root / "crates/deepseek/tests")]
import reference as ref  # noqa: E402
from experts.test.six import panels  # noqa: E402
from weights import Source  # noqa: E402


def engram_rows(engram: torch.nn.Module, h: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    # Read the large file in increasing row order. The publisher's embedding
    # dequantizes each row independently. Restore positions before its linear layer.
    unique, inverse = indices.unique(sorted=True, return_inverse=True)
    assert torch.equal(unique[inverse], indices)
    embed = engram.embed
    sample = embed(indices[:, :2])

    def restore(module: torch.nn.Module, args: tuple[torch.Tensor], result: torch.Tensor) -> torch.Tensor:
        assert torch.equal(args[0], unique)
        values = result[inverse]
        assert torch.equal(values[:, :2], sample)
        return values

    with embed.register_forward_pre_hook(lambda module, args: (unique,)), embed.register_forward_hook(restore):
        print("Engram rows", unique.numel(), "for", indices.numel(), "lookups")
        return engram(h, indices)


@torch.inference_mode()
def capture() -> None:
    ref.args.max_seq_len = 4096
    raw = Path("/usr/share/common-licenses/GPL-3").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"
    vocab = ref.Vocabulary()
    words = vocab.backend_tokenizer.encode(raw.decode(), add_special_tokens=False).ids[:4096]
    assert len(words) == 4096
    ids = torch.tensor([words])
    np.save(ref.out / "tokens.npy", np.int32(words))
    ngrams = ref.NgramHashState(ref.args, ref.layout, vocab)(ids, 0)
    with torch.device("meta"):
        embed = ref.ref.ParallelEmbedding(129280, 5120)
    h = ref.load(embed, "embed.")(ids).unsqueeze(2).repeat(1, 1, 4, 1)
    pre = ref.ref.make_identity_pre_mix(h, 4)
    for i in range(3):
        layer = ref.block(i)

        def record(gate: torch.nn.Module, args: tuple[torch.Tensor, ...],
                   result: tuple[torch.Tensor, torch.Tensor]) -> None:
            x = args[0].half().cpu().numpy()
            picks = result[1].cpu().numpy().astype(np.int32)
            assert x.shape == (4096, 5120) and np.isfinite(x).all()
            assert picks.shape == (4096, 6) and np.all((0 <= picks) & (picks < 384))
            assert np.all(np.diff(np.sort(picks, axis=1), axis=1))
            np.savez(ref.out / f"layer{i}.npz", ids=picks, hidden=x,
                     router=gate.weight.float().cpu().numpy(), bias=gate.bias.float().cpu().numpy())
            for n in (4092, 2168, 1024):
                sizes = np.bincount(picks[:n].flatten(), minlength=384)
                print(i, n, "counts", np.histogram(sizes, [0,1,9,17,33,41,65,81,129,257,4097])[0].tolist(),
                      "max", sizes.max(), "tiles", [int(((sizes+t-1)//t).sum()) for t in (32,40,64,80,96)])

        layer.ffn.gate.register_forward_hook(record)
        if layer.engram is not None:
            h = engram_rows(layer.engram, h, ngrams[:, :, layer.engram.layer_hash_index])
        h, pre = layer(h, 0, pre, None)
        assert torch.isfinite(h).all()
        del layer
    print("cut complete")


def value(code: np.ndarray, scale: np.ndarray) -> np.ndarray:
    signed = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    q = np.stack((code & 15, code >> 4), -1).reshape(*scale.shape, 32)
    return np.ldexp(signed[q], scale.astype(np.int32)[:, :, None] - 127).reshape(len(code), -1)


def prepare(root: Path, out: Path, layer: int) -> None:
    # Decode rank zero from the original matrices, independently of panel packing.
    source = Source(root)
    with np.load(out / f"layer{layer}.npz") as data:
        ids, x = data["ids"], data["hidden"]

    def store(name: str, shape: tuple[int, ...], dtype: type) -> np.memmap:
        return np.lib.format.open_memmap(out / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)

    buffers = {name: (store(name, (384, size//2), np.uint8), store(name+"_scale", (384, size//32), np.uint8))
               for name, size in (("gate", 1152*5120), ("down", 5120*576))}
    expected = store("fp64", (ids.size, 5120), np.float64)
    for e in range(384):

        def read(m: int, part: str) -> np.ndarray:
            key = f"layers.{layer}.ffn.experts.{e}.w{m}.{part}"
            a = source.read(key).view(torch.uint8).numpy()
            n, k = (5120, 2304) if m == 2 else (2304, 5120)
            assert a.shape == (n, k // (2 if part == "weight" else 32))
            return np.split(a, 4, axis=int(m == 2))[0]

        def matrix(name: str, matrices: tuple[int, ...]) -> np.ndarray:
            q, s = (np.concatenate([read(m, kind) for m in matrices]) for kind in ("weight", "scale"))
            assert s.min() >= 99 and s.max() <= 128, (e, s.min(), s.max())
            buffers[name][0][e], buffers[name][1][e] = panels(q, s)
            return value(q, s)

        up = matrix("gate", (1,3))
        down = matrix("down", (2,))
        indices = np.flatnonzero(ids.ravel() == e)
        if len(indices):
            raw = x[indices // 6].astype(np.float64) @ up.T
            gate, other = np.split(raw.astype(np.float16).astype(np.float64), 2, axis=1)
            gate = np.minimum(gate, 10.)
            mid = (gate / (1. + np.exp(-gate))) * np.clip(other, -10., 10.)
            expected[indices] = mid.astype(np.float16).astype(np.float64) @ down.T
        if e % 64 == 63:
            print("experts", e+1)
    assert np.isfinite(expected).all() and np.max(np.abs(expected)) > .01
    print("FP64", expected.shape, np.max(np.abs(expected)))


if __name__ == "__main__":
    capture()
    prepare(ref.original, ref.out, 2)
