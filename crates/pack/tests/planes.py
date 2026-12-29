# SPDX-License-Identifier: Apache-2.0
"""planes.py MADE CAPTURES KIT SOURCE GGUF [ENGRAM]: the arrays of the fast round (src/planes.rs) beside the twelve-card build's own.

MADE/<rank>/<span>: what examples/planes.rs wrote. CAPTURES/dense-<layer>-<n>.pt: the planes card 0 of each board had when that build served.
KIT: its files/ folder, whose own packers make the rest here from SOURCE, the folder the spans were made from. GGUF: the file of rounded matrices
which that build serves. Needs torch and that build's Python, no card. Every byte must be equal, but for the drafter's context and the lengths beside its tables: those are sums whose order is
free, and may differ in the last bit. ENGRAM: also layers 1 and 14 (SOURCE then has shards 47 and 48)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

made, captures, kit, source, rounded = map(Path, sys.argv[1:6])
sys.path.insert(0, str(kit / "model_executor/kernels"))
from v41downq_bind import pack as pack_third  # noqa: E402
from v41keys6_bind import pack_key, pack_pair  # noqa: E402


def packer(name: str, *names: str) -> list:
    spec = importlib.util.spec_from_file_location(name, kit / f"models/deepseek_v41/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return [getattr(module, n) for n in names]


(pack_dense8, lane_columns), (pack_rows, pack_embedding), (merge,) = (
    packer("draft_pack", "pack_dense8", "lane_columns"), packer("draft_tokens", "pack_rows", "pack_embedding"), packer("tail6", "merge"))
where = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]


def read(name: str) -> torch.Tensor:
    with safe_open(source / where[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def fp8(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    return read(name + ".weight"), read(name + ".scale").view(torch.uint8)


def values(name: str) -> torch.Tensor:
    w, s = fp8(name)
    return w.float() * torch.exp2(s.float() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)


class Span:
    """The arrays of one span in order, each at the next multiple of 256."""

    def __init__(self, rank: int, name: str) -> None:
        self.name, self.data, self.at, self.seen = f"{name} of rank {rank}", np.fromfile(made / str(rank) / name, np.uint8), 0, 0

    def take(self, what: str, want: torch.Tensor | np.ndarray, *, near: bool = False, empty: bool = False) -> None:
        want = np.ascontiguousarray(want.contiguous().numpy() if isinstance(want, torch.Tensor) else want)
        self.at = (self.at + 255) // 256 * 256
        got = self.data[self.at : self.at + want.nbytes]
        self.at += want.nbytes
        assert got.nbytes == want.nbytes, f"{self.name} ends inside {what}"
        assert empty or np.ptp(want.reshape(-1).view(np.uint8)) > 0, f"{what}: nothing to compare"
        got = got.view(want.dtype).reshape(want.shape)
        if near:
            steps = np.abs(got.view(f"i{want.itemsize}").astype(np.int64) - want.view(f"i{want.itemsize}"))
            assert steps.max() <= 1 and (steps > 0).mean() < 0.02, f"{self.name}, {what}: {steps.max()} steps apart, {(steps > 0).mean():.2%} differ"
        else:
            bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
            assert not len(bad), f"{self.name}, {what}: {len(bad)} of {want.nbytes} bytes differ, the first at {bad[0]}"
        self.seen += 1

    def end(self) -> None:
        assert (self.at + 255) // 256 * 256 == (len(self.data) + 255) // 256 * 256, f"{self.name} has more than {self.at} bytes"
        print(f"PASS  {self.name}: {self.seen} arrays")


for layer, rank in ((0, 0), (5, 0), (15, 4), (29, 8)):
    said = [torch.load(captures / f"dense-{layer}-{n}.pt", weights_only=True, map_location="cpu") for n in range(5)]
    assert [s["role"] for s in said] == ["qkv", "q_b", "wo_a", "wo_b", "shared"]
    planes = lambda s: [(f"{s['role']}{i} {n}", s[n][i]) for i in range(len(s["codes"])) for n in ("codes", "high", "scale") if len(s[n][i])]  # noqa: E731
    p = f"layers.{layer}.attn."
    span = Span(rank, f"{layer}.six.latent")
    for what, plane in planes(said[0]):
        span.take(what, plane)
    span.take("norm", read(p + "q_norm.weight").float())
    span.take("key norm", read(p + "kv_norm.weight").float())
    for what, plane in planes(said[1]):
        span.take(what, plane)
    span.end()
    span = Span(rank, f"{layer}.six.out")
    span.take("sink", read(p + "attn_sink")[:16].float())
    for what, plane in planes(said[2]) + planes(said[3]):
        span.take(what, plane)
    span.end()
    span = Span(rank, f"{layer}.six.shared")
    for what, plane in planes(said[4]):
        span.take(what, plane)
    from gguf import GGUFReader  # noqa: E402

    raw = next(t for t in GGUFReader(rounded).tensors if t.name == f"blk.{layer}.ffn_down_shexp.weight").data
    for what, plane in pack_third(np.asarray(raw).reshape(5120, 1584), 0)._asdict().items():
        span.take(what, plane)
    span.end()

for layer, rank in ((2, 0), (20, 4)):
    p = f"layers.{layer}.attn."
    span = Span(rank, f"{layer}.six.compress")
    kv = read(p + "compressor.wkv.weight")
    span.take("matrix", kv.half() if layer == 20 else pack_pair(kv.float(), read(p + "compressor.wgate.weight").float()).view(torch.int16))
    span.take("norm", read(p + "compressor.norm.weight").float())
    span.take("wk", pack_key(read(p + "indexer.wk.weight").half()))
    span.take("key norm", read(p + "indexer.k_norm.weight").float())
    span.end()
    span = Span(rank, f"{layer}.six.index")
    span.take("matrix", values(p + "indexer.wq_b")[:1024].half())
    span.take("project", read(p + "indexer.weights_proj.weight")[:8].half())
    span.end()

rank, lane = 8, 0
for i in (40,):
    p = f"mtp.{i - 40}."
    dense = lambda name, rows, cols: pack_dense8(  # noqa: E731
        fp8(p + name)[0][rows, cols].contiguous(), fp8(p + name)[1][slice(rows.start // 32, rows.stop // 32), slice(cols.start // 32, cols.stop // 32)].contiguous())
    span = Span(rank, f"{i}.six.latent")
    for name, rows, cols in (("wq_a", slice(0, 1280), slice(0, 5120)), ("wkv", slice(0, 512), slice(0, 5120)), ("wq_b", slice(0, 8192), slice(0, 1280)),
                             ("wo_a", slice(0, 1024), slice(0, 4096)), ("wo_a", slice(1024, 2048), slice(0, 4096)), ("wo_b", slice(0, 5120), slice(0, 2048))):
        for what, plane in zip(("codes", "scale"), dense("attn." + name, rows, cols), strict=True):
            span.take(f"{name} {what}", plane)
    span.take("norm", read(p + "attn.q_norm.weight").float())
    span.take("key norm", read(p + "attn.kv_norm.weight").float())
    span.take("sink", read(p + "attn.attn_sink")[:16].float())
    span.end()
    span = Span(rank, f"{i}.six.open")
    for name in ("w1", "w3"):
        for what, plane in zip(("codes", "scale"), dense(f"ffn.shared_experts.{name}", slice(0, 576), slice(0, 5120)), strict=True):
            span.take(f"{name} {what}", plane)
    span.take("router", read(p + "ffn.gate.weight").float())
    span.take("bias", read(p + "ffn.gate.bias").float(), empty=True)  # all zero in the drafter's first layer
    for what, plane in zip(("codes", "scale"), dense("ffn.shared_experts.w2", slice(0, 5120), slice(0, 576)), strict=True):
        span.take(f"w2 {what}", plane)
    span.end()

span = Span(rank, "six.context")
parts = [merge(fp8("mtp.0.main_proj"), read("mtp.0.main_norm.weight"), [fp8(f"mtp.{i}.attn.wkv") for i in range(3)], r) for r in range(4)]
span.take("matrix", torch.cat(parts, 2), near=True)
span.take("norm", torch.stack([read(f"mtp.{i}.attn.kv_norm.weight").float() for i in range(3)]))
span.end()

span = Span(rank, "six.head")
span.take("head", read("head.weight")[:32320].half().T.contiguous())
span.end()
span = Span(rank, "six.norm")
span.take("norm", read("norm.weight").float())
span.end()

span = Span(rank, "six.markov")
span.take("norm", read("mtp.2.norm.weight").float())
rows, embed = read("mtp.2.markov_head.head.weight")[:32320], read("mtp.2.markov_head.embed.weight").half()
code, bounds = pack_rows(rows)
table, error = pack_embedding(embed)
span.take("code", code)
span.take("bounds", bounds, near=True)
span.take("table", rows.contiguous().view(torch.int16))
span.take("embedding", embed)
span.take("its table", table, near=True)
span.take("its error", error, near=True)
span.take("confidence", read("mtp.2.confidence_head.proj.weight").float())
span.end()

# An expert's record as the build keeps it, row by row, against its panels, laid as kernels/experts/test/six.py lays them for programs whose
# every output byte was the served one.
column = lane_columns(torch.device("cpu"))
order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15])
for file in sorted((made / "0").glob("experts.*")):
    layer, expert = map(int, file.name.split(".")[1:])
    for tier in ("hot", "cold"):
        name = source / f"experts576/L{layer:02d}-r0-{tier}.bin"
        ids = json.loads(name.with_suffix(".bin.receipt").read_text())["expert_ids"]
        if expert in ids:
            record = torch.from_numpy(np.fromfile(name, np.uint8, 4700160, offset=ids.index(expert) * 4700160))
    gate, gate_scale, up, up_scale, down, down_scale = record.split([576 * 2560, 576 * 160] * 2 + [5120 * 288, 5120 * 18])
    span = Span(0, file.name)
    for codes, scales, n in ((torch.cat([gate, up]), torch.cat([gate_scale, up_scale]), 1152), (down, down_scale, 5120)):
        nibbles = torch.stack([codes & 15, codes >> 4], -1).view(n // 32, 32, -1, 16)[:, column][..., order]
        span.take("codes", (nibbles[..., 0::2] | nibbles[..., 1::2] << 4).transpose(1, 2))
        span.take("scales", scales.view(n // 32, 32, -1)[:, column].transpose(1, 2))
    span.end()

if sys.argv[6:] == ["ENGRAM"]:
    from gguf.quants import dequantize  # the public reader's own arithmetic

    for layer in (1, 14):
        for rank in (0, 3):
            span = Span(rank, f"{layer}.six.engram")
            planes = [span.data[a : a + b] for a, b in ((0, 6400 * 3072), (6400 * 3072, 6400 * 768), (6400 * 3840, 6400 * 768))]
            low, high, pairs = planes[0].view("<u4").reshape(200, 48, 4, 32, 4), planes[1].view("<u4").reshape(200, 48, 32, 4), planes[2].view("<f2").reshape(200, 48, 32, 4, 2)
            raw = next(t for t in GGUFReader(rounded).tensors if t.name == f"blk.{layer}.engram_wkv.weight")
            rows = np.asarray(raw.data).reshape(25600, -1)[6400 * rank : 6400 * (rank + 1)]
            want = dequantize(rows, raw.tensor_type)
            got = np.empty_like(want).reshape(200, 32, 48, 4, 32)
            for j in range(32):
                c, i, p = j // 8, j % 8 // 2, j % 2
                code = (low[..., c] >> (16 * p + 4 * i) & 15).transpose(0, 3, 1, 2) | (high >> (16 * p + 4 * c + i) & 1).transpose(0, 2, 1, 3) << 4
                got[..., j][:, column.numpy()] = code * pairs[..., 0].astype(np.float32).transpose(0, 2, 1, 3) + pairs[..., 1].astype(np.float32).transpose(0, 2, 1, 3)
            off = np.abs(got.reshape(want.shape) - want).max() / np.abs(want).max()
            # The planes have step and offset as FP16, 2^-12 of each at most: the code times its step may be twice the largest weight.
            assert off < 3 * 2.0**-12, f"{span.name}: {off:.1e} from the public reader"
            span.at, span.seen = 6400 * 4608, 3
            p = f"layers.{layer}.engram."
            span.take("product", read(p + "q_weight").float() * read(p + "k_weight").float())
            span.end()
print("ALL HELD")
