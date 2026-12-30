# SPDX-License-Identifier: Apache-2.0
"""pictures_whole.py CHECKPOINT SHIM ROWS PICTURES OUT [--on cuda] [--spoiled] [--at-once ROWS]: the maker's own model over prompts and answers with pictures, all 40 layers, its experts streamed from the files.

CHECKPOINT is DeepSeek-V4.1-Flash-1214 with `inference`, the original or in NVFP4, SHIM a folder whose kernel.py answers for the maker's CUDA kernels (reference.py takes the same one). ROWS has a line
for each text: `ids` (prompt and answer), `prompt` (how many of them are the prompt's) and `pictures`, whose files lie in PICTURES. OUT gets a line for each: the word that the maker's code
finds the likeliest at every place of the answer, by how much, and what it gives the answer's own word. Everything stands in the processors' memory, 35 GB for ten answers with --spoiled, below 5 GB for one group alone; --on cuda lets a
card multiply the experts (28 GB of it, below 1 GB for one group alone). --spoiled reads every text with a picture once more beside it, its pictures' rows with the experts of words, which is wrong. compare: pictures_whole.py --compare OUT..."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Literal, TextIO, TypedDict

PICTURE = 129264
# Rows that go through a layer side by side, those included that fill up shorter texts. All groups go through a layer before the next one is read.
AT_ONCE = int(sys.argv[sys.argv.index("--at-once") + 1]) if "--at-once" in sys.argv else 16_000


class Scored(TypedDict):
    name: str
    kind: Literal["picture", "text"]
    spoiled: bool
    likeliest: list[int]
    said: list[int]
    margin: list[float]


def complete(lines: list[Scored]) -> None:
    """One score per word and one matched wrong-bias control per picture."""
    pictures: dict[str, list[int]] = {}
    texts: dict[str, list[int]] = {}
    controls: dict[str, list[int]] = {}
    for row in lines:
        name, words = row["name"], row["said"]
        if not words or len(row["likeliest"]) != len(words) or len(row["margin"]) != len(words):
            sys.exit(f"INCONCLUSIVE: incomplete scores for {name}")
        if row["kind"] == "picture":
            group = controls if row["spoiled"] else pictures
        elif row["kind"] == "text" and not row["spoiled"]:
            group = texts
        else:
            sys.exit(f"INCONCLUSIVE: unknown comparison group for {name}")
        if name in group:
            sys.exit(f"INCONCLUSIVE: duplicate answer for {name}")
        group[name] = words
    for kind, group in (("picture", pictures), ("text", texts)):
        count = sum(map(len, group.values()))
        if len(group) < 5 or count < 400:
            sys.exit(f"INCONCLUSIVE: {kind} needs at least five answers and 400 words, got {len(group)} and {count}")
    if pictures != controls:
        sys.exit("INCONCLUSIVE: the wrong-bias run must score the same picture answers")


def verdict(lines: list[Scored]) -> bool:
    """In how many of the answers' places the maker's code finds the same word the likeliest, pictures against texts."""
    share: dict[str, tuple[float, float]] = {}
    for kind in ("picture", "text"):
        same: list[int] = []
        for line in lines:
            if line["kind"] == kind:
                here = [a == b for a, b in zip(line["likeliest"], line["said"], strict=True)]
                others = [round(m, 2) for m, a in zip(line["margin"], here, strict=True) if not a]
                print(f"{kind:8} {line['name']:20} {sum(here):4} of {len(here):4} places, where not, by {others}")
                same += here
        mean = statistics.fmean(same)
        share[kind] = mean, (mean * (1 - mean) / len(same)) ** 0.5
        print(f"{kind}: {100 * mean:.2f} of 100 in {len(same)} places, give or take {100 * share[kind][1]:.2f}")
    (a, da), (b, db) = share["picture"], share["text"]
    good = a >= b - 2 * (da**2 + db**2) ** 0.5
    print(f"pictures {100 * a:.2f}, texts {100 * b:.2f}, two standard errors of the difference {200 * (da**2 + db**2) ** 0.5:.2f}")
    return good


def compare(outs: list[str]) -> None:
    lines: list[Scored] = [json.loads(line) for out in outs for line in Path(out).read_text().splitlines()]
    complete(lines)
    if not verdict([line for line in lines if not line["spoiled"]]):
        sys.exit("FAILED: agreement on pictures falls short of agreement on text")
    print("With the text bias on picture rows, agreement must fall below the threshold.")
    if verdict([line for line in lines if line["spoiled"] or line["kind"] == "text"]):
        sys.exit("INCONCLUSIVE: this comparison does not notice the wrong experts")
    print("PASS for word agreement. Check the meaning of each picture answer separately.")
    sys.exit(0)


if sys.argv[1] == "--compare":
    compare(sys.argv[2:])

os.environ["KL_KERNELS"] = "torch"
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

original, shim, rows_file, pictures, out_file = map(Path, sys.argv[1:6])
DEVICE = sys.argv[sys.argv.index("--on") + 1] if "--on" in sys.argv else "cpu"
sys.path[:0] = [str(shim), str(original / "inference")]
from engram import EngramLayout, NgramHashState  # noqa: E402
import image_processor  # noqa: E402
import kernel  # noqa: E402
import model as ref  # noqa: E402

BF16 = torch.bfloat16


class Wide:
    """torch.nn.functional whose sums of BF16 products are FP32, as a card has them. A processor without instructions for BF16 is slow and no better at it."""

    def __getattr__(self, name: str) -> object:
        return getattr(F, name)

    @staticmethod
    def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return F.linear(x.float(), weight.float(), None if bias is None else bias.float()).to(x.dtype)


narrow = torch.einsum


def wide_einsum(what: str, *of: torch.Tensor) -> torch.Tensor:
    return narrow(what, *(t.float() for t in of)).to(of[0].dtype)


PAIRS = torch.tensor([[kernel.FP4_VALUES[b & 15], kernel.FP4_VALUES[b >> 4]] for b in range(256)], dtype=torch.float32)


def fours(raw: torch.Tensor, scale: torch.Tensor, block: int) -> torch.Tensor:
    """Numbers of four bits, two in a byte and the first in its low half, one scale for `block` of them."""
    values = F.embedding(raw.int(), PAIRS.to(raw.device)).flatten(-2).unflatten(-1, (-1, block)) * scale.float().unsqueeze(-1)
    out = values.flatten(-2)
    narrow = out.to(BF16)
    assert torch.equal(narrow.float(), out), "a weight that BF16 does not hold"
    return narrow


ref.F = Wide()
ref.torch.einsum = wide_einsum
kernel.deq_fp4_w = lambda w, s, block=32: fours(w.view(torch.uint8), s, block)
kernel.mm_bf16 = lambda a, w: (a.float() @ w.float().t()).to(BF16)

index = json.loads((original / "model.safetensors.index.json").read_text())["weight_map"]
torch.set_default_dtype(BF16)


class Vocabulary:
    backend_tokenizer = Tokenizer.from_file(str(original / "tokenizer.json"))

    def __len__(self) -> int:
        return self.backend_tokenizer.get_vocab_size()


@lru_cache(None)
def opened(file: str) -> safe_open:
    return safe_open(original / file, framework="pt", device="cpu")


def get(key: str) -> torch.Tensor:
    return opened(index[key]).get_tensor(key)


def load(module: nn.Module, prefix: str, device: str = "cpu") -> nn.Module:
    """The published weights in place of a module's empty ones."""
    for key, old in list(module.named_parameters()):
        name = prefix + key
        value = get(name)
        if key.endswith("wo_a.weight"):
            value = kernel.deq_fp8_w(value, get(name.removesuffix("weight") + "scale"))
        value = value.to(device)
        if old.dtype == torch.float4_e2m1fn_x2:
            value = value.view(old.dtype)
        assert value.shape == old.shape, (name, value.shape, old.shape)
        parent, _, attr = key.rpartition(".")
        setattr(module.get_submodule(parent), attr, nn.Parameter(value.to(old.dtype), requires_grad=False))
    for m in module.modules():
        if isinstance(m, ref.Linear) and getattr(m, "scale", None) is not None:
            m.weight.scale = m.scale
    return module


def load_nvfp4(expert: nn.Module, prefix: str, device: str) -> nn.Module:
    """An expert whose scales were written in NVIDIA's form. The numbers are the original's; the inputs are rounded as the maker's code does it."""
    for name in ("w1", "w2", "w3"):
        raw, scale, factor = (get(f"{prefix}{name}.{what}").to(device) for what in ("weight", "weight_scale", "weight_scale_2"))
        weight = nn.Parameter(raw.view(torch.float4_e2m1fn_x2), requires_grad=False)
        weight.scale, weight._deq = None, fours(raw, scale.float() * factor, 16)
        getattr(expert, name).weight = weight
    return expert


class Streamed(nn.Module):
    """A layer's 384 experts, each read when its turn comes; the next ones are on their way. They stay while more groups are to come."""

    AHEAD = 12

    def __init__(self, experts: nn.ModuleList, prefix: str, readers: ThreadPoolExecutor, stay: bool) -> None:
        super().__init__()
        self.empty, self.prefix, self.readers, self.stay = list(experts), prefix, readers, stay
        self.coming: dict[int, Future[nn.Module]] = {}

    def bring(self, i: int) -> nn.Module:
        prefix = f"{self.prefix}{i}."
        return (load_nvfp4 if prefix + "w1.weight_scale" in index else load)(self.empty[i], prefix, DEVICE)

    def __getitem__(self, i: int):
        for k in range(i, min(i + self.AHEAD, len(self.empty))):
            if k not in self.coming and self.empty[k] is not None:
                self.coming[k] = self.readers.submit(self.bring, k)
        expert = self.coming[i].result()
        for k in [] if self.stay else [k for k in self.coming if k <= i]:
            del self.coming[k]
            self.empty[k] = None
        return lambda x, weights: expert(x.to(DEVICE), weights.to(DEVICE)).cpu()


class Table(nn.Module):
    """The rows of an engram table that are asked for, from the file."""

    def __init__(self, table: nn.Module, prefix: str) -> None:
        super().__init__()
        self.block, self.keys = table.block_size, (prefix + "weight", prefix + "scale")

    def forward(self, places: torch.Tensor) -> torch.Tensor:
        weight, scale = (get(key) for key in self.keys)
        rows, scales = weight.view(torch.uint8)[places], scale.view(torch.uint8)[places].view(scale.dtype)
        if weight.dtype == torch.uint8:
            return fours(rows, scales, self.block)
        return (rows.view(weight.dtype).float().unflatten(-1, (-1, self.block)) * scales.float().unsqueeze(-1)).flatten(-2).to(BF16)


def block(i: int, args: ref.ModelArgs, layout: EngramLayout, readers: ThreadPoolExecutor, stay: bool) -> nn.Module:
    prefix = f"layers.{i}."
    ref.precompute_freqs_cis.cache_clear()
    with torch.device("meta"):
        layer = ref.Block(i, args, layout)
    layer.ffn.experts = Streamed(layer.ffn.experts, prefix + "ffn.experts.", readers, stay)
    if layer.engram is not None:
        layer.engram.embed = Table(layer.engram.embed, prefix + "engram.embed.")
    for key, buffer in list(layer.named_buffers()):
        parent, _, name = key.rpartition(".")
        setattr(layer.get_submodule(parent), name, torch.zeros_like(buffer, device="cpu"))
    ref.precompute_freqs_cis.cache_clear()
    far = (args.original_seq_len, args.compress_rope_theta) if layer.attn.compress_ratio else (0, args.rope_theta)
    layer.attn.freqs_cis = ref.precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, *far, args.rope_factor, args.beta_fast, args.beta_slow)
    return load(layer, prefix)


def with_pictures(h: torch.Tensor, inputs: list[list[image_processor.ImageInput]], args: ref.ModelArgs) -> None:
    """The maker's merge_image_embeddings, its tower with the published weights, in FP32."""
    torch.set_default_dtype(torch.float32)
    with torch.device("meta"):
        tower = nn.Module()
        tower.vision, tower.aligner = ref.ViT(args), ref.Aligner(args)
        tower.image_start, tower.image_end, tower.image_newline = (nn.Parameter(torch.empty(args.dim)) for _ in range(3))
    for key, buffer in list(tower.named_buffers()):
        raise AssertionError(f"a buffer of the tower that no file fills: {key} {buffer.shape}")
    load(tower, "")
    torch.set_default_dtype(BF16)
    encode = lambda patches, *grid: tower.aligner(tower.vision(patches.float(), *grid), *grid)  # noqa: E731
    owner = SimpleNamespace(encode_image=encode, image_start=tower.image_start, image_end=tower.image_end, image_newline=tower.image_newline)
    ref.Transformer.merge_image_embeddings(owner, inputs, h)


START = time.monotonic()


def said(what: str) -> None:
    held = next(int(line.split()[1]) for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("RssAnon"))
    print(f"{time.monotonic() - START:7.1f} s {held / 1e6:5.1f} GB  {what}", flush=True)


class Group:
    """Texts side by side. Shorter ones are filled up behind their end; nothing looks ahead."""

    def __init__(self, lines: list[dict], args: ref.ModelArgs, layout: EngramLayout, embed: nn.Module) -> None:
        self.lines, longest = lines, max(len(line["ids"]) for line in lines)
        ids = torch.tensor([line["ids"] + [0] * (longest - len(line["ids"])) for line in lines])
        types = torch.full_like(ids, image_processor.TEXT)
        inputs: list[list[image_processor.ImageInput]] = []
        for n, line in enumerate(lines):
            inputs.append([])
            at = 0
            for name in line["pictures"]:
                patches, h_vit, w_vit, h_llm, w_llm = image_processor.load_image({"data": (pictures / name).read_bytes()}, args)
                kinds = image_processor.image_token_types(h_llm, w_llm)
                at = line["ids"].index(PICTURE, at)
                assert line["ids"][at : at + len(kinds)] == [PICTURE] * len(kinds), f"{line['name']}: other rows than the maker's for {name}"
                types[n, at : at + len(kinds)] = kinds
                inputs[-1].append(image_processor.ImageInput(at, patches, h_vit, w_vit, kinds))
                at += len(kinds)
            assert line["ids"][at:].count(PICTURE) == 0, f"{line['name']}: more rows than its pictures have"
        self.seen = types >= 0
        # the experts of a row are those of its kind, but for the spoiled lines
        self.kind = self.seen & ~torch.tensor([line["spoiled"] for line in lines]).unsqueeze(1)
        self.ngrams = NgramHashState(args, layout, Vocabulary())(ids, 0, ~self.seen)
        h = embed(ids).clone()
        with_pictures(h, inputs, args)
        self.h = h.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        self.pre = ref.make_identity_pre_mix(self.h, args.hc_mult)
        self.shared: dict[str, object] = {}
        said(f"{len(lines)} texts, the longest of {longest} rows, {int(self.seen.sum())} rows of pictures, which are seen")

    def through(self, layer: nn.Module) -> None:
        # what a layer leaves for the next ones beside the rows; its buffers are the next group's too
        vars(ref.shared_attn).update(self.shared)
        if layer.engram is not None:
            self.h = layer.engram(self.h, self.ngrams[:, :, layer.engram.layer_hash_index], ~self.seen)
        self.h, self.pre = layer(self.h, 0, self.pre, self.kind)
        assert torch.isfinite(self.h).all()
        self.shared = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in vars(ref.shared_attn).items()}

    def tell(self, head: nn.Module, h: torch.Tensor, out: TextIO) -> None:
        for n, line in enumerate(self.lines):
            first, answer = line["prompt"], line["ids"][line["prompt"] :]
            scores = head(h[n : n + 1, first - 1 : len(line["ids"])], full_logits=True)[0]
            chances, likeliest = scores.log_softmax(-1), scores.argmax(-1).tolist()
            # by how much the maker's word is ahead of ours where they differ, and what the maker's code gives ours
            margin = [round(float(scores[k, likeliest[k]] - scores[k, word]), 4) for k, word in enumerate(answer)]
            given = [round(float(chances[k, word]), 4) for k, word in enumerate(answer)]
            about = "picture" if line["pictures"] else "text"
            out.write(json.dumps({"name": line["name"], "kind": about, "spoiled": line["spoiled"], "likeliest": likeliest[: len(answer)], "next": likeliest[-1], "said": answer, "margin": margin, "given": given}) + "\n")
            words = Vocabulary.backend_tokenizer.decode(likeliest[:12])
            said(f"{line['name']}{', SPOILED' if line['spoiled'] else ''}: {sum(a == b for a, b in zip(likeliest, answer))} of {len(answer)} words are the maker's too; its first ones: {words!r}")


@torch.inference_mode()
def whole(groups: list[list[dict]], out: TextIO) -> None:
    longest = max(len(line["ids"]) for group in groups for line in group)
    args = ref.ModelArgs(**json.loads((original / "inference/config.json").read_text()), temperature=0, max_seq_len=-(-longest // 256) * 256, max_batch_size=max(map(len, groups)))
    layout = EngramLayout.from_args(args)
    with torch.device("meta"):
        embed, head, norm = ref.ParallelEmbedding(args.vocab_size, args.dim), ref.ParallelHead(args.vocab_size, args.dim), ref.RMSNorm(args.dim, args.norm_eps)
    load(embed, "embed.")
    load(norm, "norm.")
    side_by_side = [Group(lines, args, layout, embed) for lines in groups]
    with ThreadPoolExecutor(6) as readers:
        for i in range(args.n_layers):
            layer = block(i, args, layout, readers, len(groups) > 1)
            for group in side_by_side:
                group.through(layer)
            said(f"layer {i}")
    load(head, "head.")
    for group in side_by_side:
        group.tell(head, norm(layer.hc_pre(group.h, group.pre)), out)


def main() -> None:
    lines = [json.loads(line) | {"spoiled": False} for line in rows_file.read_text().splitlines()]
    if "--spoiled" in sys.argv:
        lines += [line | {"spoiled": True} for line in lines if line["pictures"]]
    lines.sort(key=lambda line: len(line["ids"]))
    groups: list[list[dict]] = [[]]
    for line in lines:
        if groups[-1] and (len(groups[-1]) + 1) * len(line["ids"]) > AT_ONCE:
            groups.append([])
        groups[-1].append(line)
    with out_file.open("w") as out:
        whole(groups, out)


if __name__ == "__main__":
    main()
