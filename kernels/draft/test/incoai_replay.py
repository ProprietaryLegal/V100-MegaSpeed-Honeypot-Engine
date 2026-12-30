# SPDX-License-Identifier: Apache-2.0
"""Run one published drafter on the same confirmed target stream for each block size."""
from __future__ import annotations

import argparse
import ctypes as C
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from guesses import Dice
from incoai_layers import Card, Kind, Planes, Room
from incoai_taps import Transcript, read

VOCAB = 248320
WORDS = 248077
SLOTS = 2056
H = 2048
WIDTH = 6144
# Of the transcripts, and in each the word that the block begins with: from chats of a few words to some of 1,482.
STATES = ((36, 0), (33, 3), (18, 60), (54, 100), (0, 100), (12, 150), (57, 300), (62, 380))
# The calibrated parameters of the seven-guess chain, held fixed throughout.
ODDS = dict(sharp=.725370, luck=.422882, tail=.249645, miss=.518954, warm=.468835, deeper=.285616)


@dataclass(frozen=True)
class Count:
    name: str
    temperature: float
    guesses: int
    words: int
    rounds: int
    compared: int
    different_words: int
    different_chains: int
    different_keeps: int
    delta: int


def keep(proposed: np.ndarray, target: np.ndarray) -> int:
    refused = np.flatnonzero(proposed[:len(target)] != target)
    return int(refused[0]) if len(refused) else len(target)


def score(chat: Transcript, steps: int, offer: Callable[[int], np.ndarray], verify: bool, audit: bool = False) -> Count:
    """One target word plus the exact matching prefix. No credit beyond the last output."""
    checked: dict[int, np.ndarray] = {}
    words = chains = keeps = delta = 0
    if verify or audit:
        for pos, expected in chat.proposals.items():
            anchor = pos - chat.start
            if anchor < len(chat.words):
                actual = offer(anchor)
                if verify:
                    np.testing.assert_array_equal(actual, expected, err_msg=f"{chat.name} position {pos}")
                target = chat.words[anchor+1:anchor+1+steps]
                diff = keep(actual, target) - keep(expected, target)
                changed = int(np.count_nonzero(actual != expected))
                words += changed
                chains += int(changed != 0)
                keeps += int(diff != 0)
                delta += diff
                checked[anchor] = actual
    at = rounds = 0
    while at < len(chat.words):
        if at + 1 == len(chat.words):
            rounds += 1
            break
        proposed = checked[at] if at in checked else offer(at)
        target = chat.words[at+1:at+1+steps]
        at += 1 + keep(proposed, target)
        rounds += 1
    return Count(chat.name, chat.temperature, steps, len(chat.words), rounds, len(checked), words, chains, keeps, delta)


def check_block(folder: Path, steps: list[int]) -> None:
    config = json.loads((folder / "config.json").read_bytes())
    block = config["block_size"]
    if block not in (8, 16) or max(steps) >= block:
        raise ValueError(f"{steps} guesses do not fit the checkpoint's {block} rows")
    for source, needed in (
        (config, dict(hidden_size=H, vocab_size=VOCAB, intermediate_size=WIDTH, num_hidden_layers=5,
                      num_attention_heads=16, num_key_value_heads=2, head_dim=128, sliding_window=2048,
                      is_causal=True, rope_theta=10000000, rms_norm_eps=1.e-6)),
        (config["dflash_config"], dict(block_size=block, mask_token_id=WORDS, target_layer_ids=[19, 23, 27, 31, 35],
                                      selector_top_k=16, selector_rank=256, conv_group_size=16, conv_kernel_size=2)),
    ):
        for key, value in needed.items():
            if source[key] != value:
                raise ValueError((key, source[key], value))


def weights(pack: Planes, folder: Path) -> Iterator[tuple[str, np.ndarray]]:
    source = folder / "model.safetensors"
    with source.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        tensors = json.loads(f.read(length))
    tensors.pop("__metadata__", None)
    expected = {k[8:]: p for k, p in pack.planes.items() if k.startswith("dflash2.")}
    if tensors.keys() != expected.keys() or len(tensors) != 81:
        raise ValueError("need the 81 Qwen4 drafter planes")
    for name, spec in tensors.items():
        shape = tuple(spec["shape"])
        a, b = spec["data_offsets"]
        if spec["dtype"] != "BF16" or list(shape) != expected[name]["shape"] or b-a != expected[name]["bytes"]:
            raise ValueError((name, spec))
        bf = np.memmap(source, "<u2", "r", 8 + length + a, shape)
        dst = np.empty(shape, np.float16)
        for start in range(0, len(bf), 512):
            chunk = slice(start, start + 512)
            dst[chunk] = (bf[chunk].astype("<u4") << 16).view("<f4")
        yield name, dst


class Replay:
    """Use the engine's real doors on one card. Only the target and desk are off line."""

    def __init__(self, folder: Path, pack: Path, checkpoint: Path) -> None:
        self.card = Card(0)
        self.draft, self.multiply, self.norm = (Kind(self.card, folder, kind) for kind in ("draft", "multiply", "norm"))
        self.banks: list[Room] = []
        self.size = 0
        target = Planes(pack / "rank0.hpk")
        if target.cards != 1:
            raise ValueError("need a whole vocabulary")
        self.embed = self.upload(target.weight("embed_tokens"))
        self.head = self.upload(target.weight("lm_head"))
        self.w = {k: self.upload(t) for k, t in weights(target, checkpoint)}
        self.rings = [(self.empty(SLOTS, 256), self.empty(SLOTS, 256)) for _ in range(5)]
        self.pending = [self.empty(8, 256) for _ in range(2)]
        self.taps = self.empty(2048, 10240)
        self.seen, self.features = self.empty(2048, H), self.empty(2048, H)
        self.hk, self.hv = self.empty(2048, 256), self.empty(2048, 256)
        phase = np.arange(SLOTS+16)[:, None] / (1.e7 ** (np.arange(64) / 64.))
        self.phase = np.hstack((np.cos(phase), np.sin(phase))).astype("<f4")
        self.angles = self.upload(self.phase)
        self.turns = self.empty(23, 128, dtype="<f4")
        self.places = self.upload(np.arange(SLOTS, dtype="<i4"))
        self.position = self.empty(2, dtype="<i4")
        self.mask = self.upload(np.array([WORDS], "<i4"))
        self.anchor = self.empty(1, dtype="<i4")
        self.dice = self.empty(8, dtype="<u4")
        self.request = self.empty(5, dtype="<i4")
        self.hidden, self.temp, self.q = (self.empty(16, H) for _ in range(3))
        self.k, self.v, self.projected = (self.empty(16, 256) for _ in range(3))
        self.delta = self.empty(16, 512)
        self.gate, self.up, self.product = (self.empty(16, WIDTH) for _ in range(3))
        self.scale = self.empty(16, dtype="<f4")
        self.past = self.empty(16, H, dtype="<f4")
        self.sums = self.empty(8, 16, 32, 130, dtype="<f4")
        self.logits = self.empty(15, VOCAB)
        self.partial = self.empty(15, 256, 16, dtype="<u8")
        self.ids = self.empty(15, 16, dtype="<i4")
        self.scores = self.empty(15, 16, dtype="<f4")
        self.edges = self.empty(15, 16, 16, dtype="<f4")
        self.answer = self.empty(47, dtype="<i4")
        print(self.card.name, self.size, "allocated bytes plus driver and guards", file=sys.stderr, flush=True)

    def upload(self, data: np.ndarray) -> Room:
        self.size += data.nbytes
        if self.size > 4 * 1024**3:
            raise ValueError("more than four GiB of test data")
        room = Room(self.card, data)
        self.banks.append(room)
        return room

    def empty(self, *shape: int, dtype: str = "<f2") -> Room:
        return self.upload(np.empty(shape, dtype))

    def close(self) -> None:
        self.card.wait()
        for bank in self.banks:
            bank.get()
            bank.free()

    def history(self, chat: Transcript) -> None:
        n = len(chat.taps)
        if not 1 <= n <= 2048 or chat.start + len(chat.words) + 16 > SLOTS:
            raise ValueError("transcript must fit in one contiguous ring")
        self.card("cuMemcpyHtoD", C.c_uint64(self.taps.at), C.c_void_p(chat.taps.ctypes.data), C.c_size_t(chat.taps.nbytes))
        self.draft.door("half_features", rows=n, hidden=H, taps=self.taps, weight=self.w["fc.weight"], output=self.features)()
        self.norm.door("rms", rows=n, width=H, eps=1.e-6, gemma=False, input=self.features,
                       weight=self.w["hidden_norm.weight"], output=self.seen)()
        for i, (keys, values) in enumerate(self.rings):
            attn = f"layers.{i}.self_attn."
            for part, out in (("k", self.hk), ("v", self.hv)):
                self.multiply.door("half_rows", rows=n, width=H, columns=256, matrix=self.w[attn+part+"_proj.weight"],
                                   input=self.seen, output=out)()
            self.draft.door("dense_keep", rows=n, first=self.places, path=None, angles=self.angles,
                            weight=self.w[attn+"k_norm.weight"], k=self.hk, v=self.hv, keys=keys, values=values)()
        self.card.wait()

    def copy(self, dst: int, src: int) -> None:
        self.card("cuMemcpyDtoDAsync_v2", C.c_uint64(dst), C.c_uint64(src), C.c_size_t(8*512), self.card.queue)

    def second(self, i: int, step: Callable[[], None], pos: int) -> None:
        # The second part of a 12- or 16-row block can see the first eight
        # temporary K,V rows. Put back the target prefix before another offer.
        ring = self.rings[i]
        for buf, tmp, block in zip(ring, self.pending, (self.k, self.v), strict=True):
            self.copy(tmp.at, buf.at + pos*512)
            self.copy(buf.at + pos*512, block.at)
        step()
        for buf, tmp in zip(ring, self.pending, strict=True):
            self.copy(buf.at + pos*512, tmp.at)

    def block(self, chat: Transcript, steps: int, prefixes: dict[int, np.ndarray],
              before_join: Callable[[int, bool], None] | None = None) -> Callable[[int], np.ndarray]:
        n = steps + 1
        if n not in (8, 12, 16):
            raise ValueError("expected 7, 11 or 15 proposals")
        plan: list[Callable[[], None]] = []
        d = self.draft.door
        chunks = [(first, min(n-first, 8)) for first in range(0, n, 8)]

        def project(source: Room | int, matrix: Room, output: Room, rows: int = n) -> None:
            columns, width = matrix.shape
            if matrix is self.head and rows > 8:
                plan.append(d("qwen_head", rows=rows, columns=columns, matrix=matrix, input=source, output=output))
                return
            # Use the same eight-row strips as the short block, also for
            # the first eight rows of a longer block.
            for first in range(0, rows, 8):
                base = source.at if isinstance(source, Room) else source
                plan.append(self.multiply.door("half_rows", rows=min(rows-first, 8), width=width, columns=columns,
                                               matrix=matrix, input=base+first*width*2, output=output.at+first*columns*2))

        for first, rows in chunks:
            plan.append(d("dense_seed", rows=rows, anchor=self.mask if first else self.anchor, table=self.embed,
                          weight=self.w["layers.0.input_layernorm.weight"], past=self.past.at+8192*first,
                          output=self.hidden.at+4096*first))
        for i, (keys, values) in enumerate(self.rings):
            layer = f"layers.{i}."
            for part in ("attention", "mlp"):
                attn = part == "attention"
                conv = layer + part + "_conv."
                project(self.hidden, self.w[conv+"kernel_projection.weight"], self.delta)
                args = dict(chats=1, block=n, hidden=H, input=self.hidden, delta=self.delta,
                            base=self.w[conv+"base_kernel"], output=self.temp)
                plan.append(d("sized_filter", **args, side=0, scale=1. if attn else 1./32., restore=None))
                if attn:
                    a = layer + "self_attn."
                    for which, output in (("q", self.q), ("k", self.k), ("v", self.v)):
                        project(self.temp, self.w[a+which+"_proj.weight"], output)
                    plan.append(d("sized_turn", block=n, queries=16, keys=2, epsilon=1.e-6, chats=1, extra=None,
                                  angles=self.turns, q_norm=self.w[a+"q_norm.weight"], k_norm=self.w[a+"k_norm.weight"],
                                  q=self.q, k=self.k))
                    for first, rows in chunks:
                        launch = d("causal", rows=rows, first=self.position.at+(4 if first else 0), extra=None,
                                   keys=keys, values=values, q=self.q.at+first*4096, k=self.k.at+first*512,
                                   v=self.v.at+first*512, sums=self.sums, output=self.temp.at+first*4096)
                        if first:
                            plan.append(lambda i=i, launch=launch: self.second(i, launch, pos))
                        else:
                            plan.append(launch)
                    project(self.temp, self.w[a+"o_proj.weight"], self.hidden)
                    norm = layer + "post_attention_layernorm.weight"
                else:
                    m = layer + "mlp."
                    project(self.temp, self.w[m+"gate_proj.weight"], self.gate)
                    project(self.temp, self.w[m+"up_proj.weight"], self.up)
                    plan.append(d("product", rows=n, columns=WIDTH, gate=self.gate, up=self.up, restore=self.scale,
                                  output=self.product))
                    project(self.product, self.w[m+"down_proj.weight"], self.hidden)
                    norm = "norm.weight" if i == 4 else f"layers.{i+1}.input_layernorm.weight"
                if before_join is not None:
                    plan.append(lambda i=i, attn=attn: before_join(i, attn))
                plan.append(d("sized_filter", **args, side=1, scale=1., restore=None if attn else self.scale))
                for first, rows in chunks:
                    plan.append(d("dense_join", rows=rows, scale=1. if attn else 256., input=self.temp.at+4096*first,
                                  weight=self.w[norm], past=self.past.at+8192*first, output=self.hidden.at+4096*first))

        select = "candidate_selector."
        project(self.hidden.at+4096, self.w[select+"hidden_projection.weight"], self.projected, steps)
        project(self.hidden.at+4096, self.head, self.logits, steps)
        size = dict(vocab=VOCAB, words=WORDS, steps=steps)
        plan.append(d("sized_lists", **size, logits=self.logits, partial=self.partial))
        plan.append(d("sized_rank", **size, logits=self.logits, partial=self.partial, ids=self.ids, scores=self.scores))
        plan.append(d("sized_edges", **size, chats=1, anchor=self.anchor, ids=self.ids, scores=self.scores,
                      projected=self.projected, before=self.w[select+"predecessor_codebook"],
                      after=self.w[select+"successor_codebook"], edges=self.edges))
        plan.append(d("propose", chats=1, steps=steps, tree=False, **ODDS, picks=1, requests=self.request,
                      extra=None, dice=self.dice, anchor=self.anchor, ids=self.ids, edges=self.edges, answer=self.answer))
        pos = 0

        def offer(index: int) -> np.ndarray:
            nonlocal pos
            pos = chat.start + index
            if pos > len(chat.taps):
                raise ValueError(("missing target history", pos))
            self.position.put(np.array([pos, pos+8], "<i4"))
            self.anchor.put(chat.words[index:index+1])
            self.dice.put(Dice(chat.temperature, chat.seed, pos).letter())
            self.request.put(np.array([0, 1, 0, pos, 0], "<i4"))
            self.turns.put(self.phase[pos:pos+23])
            for launch in plan:
                launch()
            self.card.wait()
            answer = self.answer.get()
            if tuple(answer[:2]) != (steps, chat.words[index]) or tuple(answer[2+steps:2+steps*2]) != tuple(range(steps)):
                raise ValueError(("invalid chain", chat.name, pos, answer))
            ids = answer[2:2+steps]
            # A longer causal chain cannot change an earlier proposal.
            if pos in prefixes:
                shared = min(steps, len(prefixes[pos]))
                np.testing.assert_array_equal(ids[:shared], prefixes[pos][:shared],
                                              err_msg=f"{chat.name} prefix at {pos}")
            if pos not in prefixes or steps > len(prefixes[pos]):
                prefixes[pos] = ids
            return ids

        return offer


def states(model: Replay, transcripts: list[Transcript], out: Path) -> None:
    """What eight rows of the block begin with, and what the single launches make of them: for qwen_block.py."""
    ends, words, keys, values, hidden = [], [], [], [], []
    for index, at in STATES:
        chat = transcripts[index]
        model.history(chat)
        model.block(chat, 7, {})(at)
        ends.append(chat.start + at)
        words.append(chat.words[at])
        rings = [[room.get() for room in ring] for ring in model.rings]
        keys.append(np.stack([k for k, _ in rings]))
        values.append(np.stack([v for _, v in rings]))
        hidden.append(model.hidden.get()[:8])
    table = model.embed.get()
    np.savez(out, ends=np.array(ends), words=np.array(words), rows=table[words], mask=table[WORDS], keys=np.stack(keys), values=np.stack(values), hidden=np.stack(hidden))


def run(args: argparse.Namespace) -> None:
    check_block(args.checkpoint, args.steps)
    if (args.verify or args.audit) and args.steps != [7]:
        raise ValueError("the tap recording is for seven guesses only")
    transcripts = read(args.questions, args.answers, args.taps)
    if len(transcripts) != 64:
        raise ValueError("need 28 witness pairs and four page pairs")
    model = Replay(args.kernels, args.pack, args.checkpoint)
    if args.states:
        states(model, transcripts, args.states)
        model.close()
        return
    for i, chat in enumerate(transcripts):
        model.history(chat)
        prefixes: dict[int, np.ndarray] = {}
        for steps in args.steps:
            count = score(chat, steps, model.block(chat, steps, prefixes), args.verify, args.audit)
            print(json.dumps(dict(index=i, **asdict(count))), flush=True)
    model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kernels", "pack", "checkpoint", "questions", "answers", "taps"):
        parser.add_argument(key, type=Path)
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--verify", action="store_true", help="require identical proposals at recorded target boundaries")
    check.add_argument("--audit", action="store_true", help="measure changes in proposals and accepted prefix lengths")
    parser.add_argument("--steps", type=int, choices=[7, 11, 15], nargs="+", required=True)
    parser.add_argument("--states", type=Path, help="write what eight rows begin with at some places into this file, and end")
    run(parser.parse_args())
