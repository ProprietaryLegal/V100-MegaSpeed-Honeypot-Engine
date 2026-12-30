# SPDX-License-Identifier: Apache-2.0
"""One launch of all products between two mixers of Nano, on one card as one of the four, each stage against FP64. The weights are the pack's, the streams, the experts' sums and what goes into the
layers are recorded from a real prompt; only the mixer's own numbers are made up, of the size they have."""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room

HALF, SINGLE, WIDE = np.float16, np.float32, np.float64
D, EXPERTS, LATENT, ASKED = 3072, 512, 768, 4632


class Pack:
    """One card's half and FP32 planes of a pack with row matrices."""

    def __init__(self, folder: Path, rank: int = 0) -> None:
        self.file = folder / f"rank{rank}.hpk"
        with self.file.open("rb") as file:
            lead = file.read(24)
            length = int.from_bytes(lead[12:16], "little")
            head = json.loads(file.read(length))
        base = (24 + length + (2 << 20) - 1) // (2 << 20) * (2 << 20)
        self.planes = {w["name"]: (base + w["offset"], w["shape"]) for w in head["tensors"] if ".experts." not in w["name"] or ".experts.0." in w["name"]}
        self.bytes = {w["name"]: w["bytes"] for w in head["tensors"] if ".experts.0." in w["name"]}
        pattern = head["sizes"]["hybrid_layer_pattern"] + " "
        self.blocks = [(i, c, pattern[i + 1]) for i, c in enumerate(pattern) if c in "M*"]

    def __call__(self, name: str, kind: type = HALF) -> np.ndarray:
        at, shape = self.planes[name]
        return np.array(np.memmap(self.file, kind, "r", at, tuple(shape)))

    def experts(self, first: str) -> np.ndarray:
        """This plane of all 512 experts of a layer, which lie behind each other."""
        return np.array(np.memmap(self.file, np.uint8, "r", self.planes[first][0], (512, self.bytes[first])))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x.astype(WIDE)))


def ulps(got: np.ndarray, exact: np.ndarray, floor: float = 100) -> float:
    """The largest error in steps of a half; small numbers count as a hundredth of the largest of their row."""
    size = np.maximum(np.abs(exact), np.abs(exact).max(axis=-1, keepdims=True) / floor).astype(HALF)
    return float((np.abs(got.astype(WIDE) - exact) / np.spacing(size).astype(WIDE)).max())


@dataclass
class Read:
    """How the streams are read for what comes next."""

    logits: np.ndarray
    norm: np.ndarray

    def of(self, streams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The read times the norm's weight, before the norm, and the squares of each 128 numbers."""
        z = np.einsum("rsd,s->rd", streams.astype(WIDE), sigmoid(self.logits))
        return z * self.norm.astype(WIDE), (z * z).reshape(len(z), 24, 128).sum(axis=2)


def gain(sizes: np.ndarray) -> np.ndarray:
    return 1 / np.sqrt(sizes[:, :24].astype(WIDE).sum(axis=1, keepdims=True) / D + 1e-5)


class Block:
    """All that is multiplied behind the mixer of block `number` and in front of the next one. -1: the words' numbers begin."""

    def __init__(self, pack: Pack, number: int) -> None:
        self.number, self.words = number, number < 0
        self.feed, self.experts, self.heads = None, False, D
        w: dict[str, np.ndarray] = {}
        if not self.words:
            index, mixer, feed = pack.blocks[number]
            name = f"layers.{index}."
            self.heads = 1536 if mixer == "M" else 4096
            w["out"] = pack(f"rows.{name}attention.wo.weight")
            w["write"], w["keep"] = (pack(f"{name}attention_connection.writer.{x}_logit") for x in ("write", "discount.retention"))
            self.experts = feed == "E"
            if feed in "E-":
                name = name if self.experts else f"layers.{index + 1}."
                part = f"rows.{name}{'shared_experts' if self.experts else 'ffn.ffn'}."
                w["w1"], w["w2"] = pack(part + "w1.weight"), pack(part + "w2.weight")
                w["feed_write"], w["feed_keep"] = (pack(f"{name}ffn_connection.writer.{x}_logit") for x in ("write", "discount.retention"))
                self.feed = Read(pack(name + "ffn_connection.reader.read_logit"), pack(name + "ffn_norm.weight"))
            if self.experts:
                w["shares_norm"], w["up"] = pack(name + "routed_expert_norm.weight"), pack(name + "routed_expert_up_proj.weight")
        self.next = Read(pack("wide_residual_readout.read_logit"), pack("norm.weight"))
        self.short, self.asks = None, False
        if number + 1 < len(pack.blocks):
            index, mixer, feed = pack.blocks[number + 1]
            name = f"layers.{index}."
            self.next = Read(pack(name + "attention_connection.reader.read_logit"), pack(name + "attention_norm.weight"))
            if feed == "E":
                self.short = Read(pack(name + "shortcut_moe_reader.read_logit"), pack(name + "shortcut_moe_pre_norm.weight"))
                w["gate"], w["down"], w["bias"] = pack(name + "gate.weight"), pack(name + "routed_expert_down_proj.weight"), pack(name + "router_biases", SINGLE)
            if mixer == "M":
                self.asks = True
                w["project"] = np.vstack([pack(f"{name}attention.{x}.weight") for x in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")])
        self.w = w


def check(card: Card, lib: Kind, pack: Pack, recorded: Path, number: int, rows: int, rank: int, blocks: int, bench: int) -> None:
    b = Block(pack, number)
    first, own = rank * (rows // 4) + min(rank, rows % 4), rows // 4 + (rank < rows % 4)
    mine, most = slice(first, first + own), (rows + 3) // 4
    rng = np.random.default_rng((number + 1, rows, rank))
    all_streams = np.fromfile(recorded / "n4096-c0-r0/00-streams.bin", HALF).reshape(4096, 3, D)[:rows]
    streams = all_streams[mine]
    if b.words:
        mixed = pack("tok_embeddings.weight")[rng.integers(0, 65536, own)]
    else:
        # Heads after their norm: a weight, times numbers whose mean square is one.
        heads = b.heads // 64 if b.heads == 1536 else 16
        mixed = rng.standard_normal((own, heads, b.heads // heads))
        mixed = (mixed / np.sqrt((mixed ** 2).mean(axis=2, keepdims=True)) * (.3 if b.heads == 1536 else .1)).reshape(own, -1).astype(HALF)
    shares = np.zeros((4, most, LATENT), HALF)
    if b.experts:
        near = min((8, 24, 32), key=lambda k: abs(k - number))
        for k in range(4):
            # Recorded is what all cards have together, so each card's part is another share of it.
            shares[k, :own] = np.fromfile(recorded / f"n4096-c0-r{k}/{near:02}-latent_in.bin", HALF).reshape(4096, LATENT)[mine] * SINGLE((.1, .2, .3, .4)[k])
    raw, parts = b.next.of(all_streams)
    seen, sizes = raw.astype(HALF), np.full((rows, 32), 9e9, SINGLE)
    sizes[:, :24] = parts
    seen[mine], sizes[mine] = np.nan, np.nan
    with ExitStack() as stack:
        def store(a: np.ndarray) -> Room:
            room = Room(card, a)
            stack.callback(room.free)
            return room

        def blank(kind: type, *shape: int) -> Room:
            return store(np.full(shape, np.nan if kind != np.int32 else -1, kind))

        there: dict[str, Room | None] = {name: store(a) for name, a in b.w.items()}
        there |= {"begun" if b.words else "streams": blank(HALF, own, 3, D) if b.words else store(streams)}
        there |= dict(mixed=store(mixed), next_read=store(b.next.logits), next_norm=store(b.next.norm))
        if b.feed:
            there |= dict(feed_read=store(b.feed.logits), feed_norm=store(b.feed.norm), fed=blank(HALF, own, D), fed_sizes=blank(SINGLE, own, 32), hidden=blank(HALF, own, len(b.w["w1"])))
        if b.experts:
            there |= dict(shares=store(shares), summed=blank(HALF, own, LATENT))
        mine_only = dict(seen=store(seen), sizes=store(sizes), desk=blank(np.int32, 256))
        if b.short:
            there |= dict(short_read=store(b.short.logits), short_norm=store(b.short.norm), shortcut=blank(HALF, own, D), short_sizes=blank(SINGLE, own, 32), logits=blank(SINGLE, own, EXPERTS))
            mine_only |= dict(latent=blank(HALF, rows, LATENT), ids=blank(np.int32, rows, 10), gains=blank(SINGLE, rows, 10))
        if b.asks:
            there["projected"] = blank(HALF, rows, ASKED)
        maybe = ("out write keep streams begun feed_read feed_norm w1 w2 feed_write feed_keep shares shares_norm up short_read short_norm gate bias down project projected fed fed_sizes hidden summed shortcut "
                 "short_sizes logits").split()
        given = {name: there.get(name) for name in maybe} | {name: room for name, room in there.items() if name not in maybe}
        given |= {f"{name}{k}": mine_only.get(name) if k == rank else None for name in ("seen", "sizes", "latent", "ids", "gains", "desk") for k in range(4)}
        run = lib.door("nano_between", rank=rank, cards=1, stride=16, box0=None, box1=None, box2=None, box3=None, rows=rows, first=first, own=own, blocks=blocks, heads=b.heads,
                       inner=len(b.w["w1"]) if b.feed else 0, **given)
        run()
        card.wait()
        got = {"streams" if name == "begun" else name: room.get() for name, room in (there | mine_only).items() if room and name not in b.w}
        # FP64 takes its time: some rows, among them every place in a tile and the last ones.
        some = np.array(sorted({*range(0, own, own // 60 | 1), *range(max(0, own - 4), own)}))
        far = np.array(sorted({*range(0, rows, rows // 90 | 1), *(first + some[:4]), rows - 1}))
        for name in ("streams", "fed", "fed_sizes", "hidden", "summed", "shortcut", "short_sizes", "logits"):
            if name in got:
                assert np.isfinite(got[name][..., :24]).all(), f"{name}: a number is missing"
                got[name] = got[name][some]
        said: list[str] = []

        def close(name: str, new: np.ndarray, exact: np.ndarray, limit: float) -> None:
            assert np.isfinite(new).all(), f"{name}: a number is missing"
            worst = ulps(new, exact)
            said.append(f"{name} {worst:.2f}")
            assert worst < limit, f"{name}: {worst} steps of a half"

        def near(name: str, new: np.ndarray, exact: np.ndarray, other: np.ndarray) -> None:
            """`exact` comes from streams that FP64 made. Where a number of them lay between two halves the launch may have gone the other way, and is off by `other`."""
            step = np.spacing(np.maximum(np.abs(exact), np.abs(exact).max(axis=-1, keepdims=True) / 100).astype(HALF)).astype(WIDE)
            error = np.abs(new.astype(WIDE) - exact)
            share = (error > .6 * step).mean()
            beyond = float(((error - 1.01 * other) / step).max())
            said.append(f"{name} beyond 0.6 {share:.1e}, largest {beyond:.2f}")
            assert beyond < .8 and share < 2e-3, f"{name}: {beyond} steps beyond what the streams explain, {share}"

        def reads(name: str, read: Read, of: np.ndarray, new: np.ndarray, new_sizes: np.ndarray, seen_there: bool = True) -> None:
            z, squares = read.of(of)
            if seen_there:
                close(name, new, z, .6)
            else:
                near(name, new, z, np.einsum("rsd,s->rd", np.spacing(np.abs(of)).astype(WIDE), sigmoid(read.logits)) * np.abs(read.norm))
            np.testing.assert_allclose(new_sizes[:, :24], squares, rtol=2e-6 if seen_there else 1e-3)

        if b.words:
            now = np.repeat(mixed[:, None], 3, axis=1)
            assert (got["streams"] == now[some]).all(), "the streams do not begin with the words' numbers"
        else:
            write, keep = 2 * sigmoid(b.w["write"]), 1 - .1 * sigmoid(-b.w["keep"].astype(WIDE))
            y = mixed[some].astype(WIDE) @ b.w["out"].T.astype(WIDE)
            now = y[:, None] * write[None, :, None] + streams[some].astype(WIDE) * keep[None, :, None]
        if b.feed:
            now = now.astype(HALF)
            reads("fed", b.feed, now, got["fed"], got["fed_sizes"], seen_there=False)
            v = got["fed"].astype(WIDE) @ b.w["w1"].T.astype(WIDE) * gain(got["fed_sizes"])
            close("hidden", got["hidden"], np.square(16 * np.tanh(np.maximum(v, 0) / 16)), .8)
            y = got["hidden"].astype(WIDE) @ b.w["w2"].T.astype(WIDE)
            if b.experts:
                total = shares[:, some].astype(WIDE).sum(axis=0)
                close("summed", got["summed"], total / np.sqrt((total ** 2).mean(axis=1, keepdims=True) + 1e-5) * b.w["shares_norm"].astype(WIDE), .6)
                y += got["summed"].astype(WIDE) @ b.w["up"].T.astype(WIDE)
            write, keep = 2 * sigmoid(b.w["feed_write"]), 1 - .1 * sigmoid(-b.w["feed_keep"].astype(WIDE))
            near("streams", got["streams"], y[:, None] * write[None, :, None] + now.astype(WIDE) * keep[None, :, None], np.spacing(np.abs(now)).astype(WIDE))
        elif not b.words:
            close("streams", got["streams"], now, .6)
        assert np.isfinite(got["seen"]).all() and np.isfinite(got["sizes"][:, :24]).all(), "a number of the next read is missing"
        reads("next", b.next, got["streams"], got["seen"][mine][some], got["sizes"][mine][some])
        others = np.ones(rows, bool)
        others[mine] = False
        assert (got["seen"][others] == seen[others]).all() and (got["sizes"][others] == sizes[others]).all(), "a row of another card was written"
        if b.short:
            reads("short", b.short, got["streams"], got["shortcut"], got["short_sizes"])
            x = got["shortcut"].astype(WIDE) * gain(got["short_sizes"])
            exact = x @ b.w["gate"].T.astype(WIDE)
            off = np.abs(got["logits"] - exact).max() / np.abs(exact).max()
            said.append(f"logits {off:.1e}")
            assert off < 1e-5
            close("latent", got["latent"][mine][some], x @ b.w["down"].T.astype(WIDE), .7)
            score = sigmoid(got["logits"]).astype(SINGLE)
            order = np.argsort(-(score + b.w["bias"]), axis=1, kind="stable")[:, :10]
            same = [set(a) == set(c) for a, c in zip(got["ids"][mine][some], order)]
            assert all(same), f"{same.count(False)} rows choose other experts"
            picked = np.take_along_axis(score, got["ids"][mine][some], axis=1)
            np.testing.assert_allclose(got["gains"][mine][some], picked / picked.sum(axis=1, keepdims=True) * 3.16, rtol=1e-5)
            assert (got["ids"][others] == -1).all() and np.isnan(got["latent"][others]).all(), "a row of another card was written"
            assert (got["ids"][mine] >= 0).all() and np.isfinite(got["latent"][mine]).all() and np.isfinite(got["gains"][mine]).all(), "a row was left out"
        if b.asks:
            assert np.isfinite(got["projected"]).all(), "projected: a number is missing"
            close("projected", got["projected"][far], got["seen"][far].astype(WIDE) @ b.w["project"].T.astype(WIDE) * gain(got["sizes"][far]), .7)
        print(f"block {number}, {rows} rows, card {rank}: right; largest errors in steps of a half: " + ", ".join(said), flush=True)
        if bench:
            run()
            card.wait()
            products = own * (b.heads * D * (not b.words) + (2 * D * len(b.w["w1"]) if b.feed else 0) + b.experts * LATENT * D + (b.short is not None) * (EXPERTS + LATENT) * D) + rows * b.asks * ASKED * D
            us = [card.microseconds(run, bench) for _ in range(3)]
            print(f"  {min(us):.0f} us a launch ({', '.join(f'{x:.0f}' for x in us)}), {products / min(us) / 1e6:.1f} T products a second", flush=True)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("--recorded", type=Path, required=True, help="the folder nemochonk-1226 with recorded")
    ask.add_argument("--pack", type=Path, required=True)
    ask.add_argument("--kernels", type=Path, required=True)
    ask.add_argument("--block", type=int, nargs="+", default=[-1, 0, 2, 3, 8, 39])
    ask.add_argument("--rows", type=int, nargs="+", default=[4096, 3718, 1214, 984, 100])
    ask.add_argument("--rank", type=int, nargs="+", default=[0, 3])
    ask.add_argument("--blocks", type=int, default=160)
    ask.add_argument("--bench", type=int, default=0, help="so many launches in a row for the clock")
    a = ask.parse_args()
    card = Card(0)
    lib = Kind(card, a.kernels, "state")
    pack = Pack(a.pack)
    print(card.name, flush=True)
    for rows in a.rows:
        for number in a.block:
            for rank in a.rank:
                check(card, lib, pack, a.recorded / "recorded", number, rows, rank, a.blocks, a.bench)


if __name__ == "__main__":
    main()
