# SPDX-License-Identifier: Apache-2.0
"""python3 kernels/links/qwen_joined.py LIB QWEN_TEST_ROOT TP_PACK 2|4 [1000|2108]

Replay the doors and the joined program from the same captured inputs.
Both families of heads, the branches of the expert and the vocabulary
exchange run in their actual order. The full 40 layers run in trial.py.
"""
from __future__ import annotations

import ctypes as c
import json
from pathlib import Path
import sys
import time

import numpy as np

from qwen_check import columns, matrix, read_weights
from qwen_peers import Peer
from doors import Kind, Room

KINDS = {
    "head_scan": 28, "links_qwen_pick": 29,
    "state_m8": 26, "state_qwen_m8": 27,
    "links_qwen_delta": 23, "links_qwen_indexed": 24, "links_qwen_packed_out": 25,
    "state_expand": 11, "state_mix": 2, "state_delta_project": 13, "state_delta_part": 14,
    "attention_indexed_project": 15, "attention_indexed_part": 16, "links_qwen_out": 17,
    "state_qwen_mix": 18, "experts_qwen_route": 19, "experts_skinny": 6, "experts_qwen_send": 20,
    "state_qwen_lexical": 21, "head_greedy_half": 10, "links_qwen_best": 22,
}


class One(c.Structure):
    _fields_ = [("kind", c.c_int), ("door", c.c_void_p)]


class Taken(c.Structure):
    _fields_ = [(name, c.c_int) for name in ("launches", "steps", "heads", "cards", "several", "rows")]


class Reader(Peer):
    def load(self, lib: Path, root: Path, pack: Path, behind: int) -> None:
        self.select()
        self.round = Kind(self.card, lib, "round")
        self.apis = {"state": self.state, "links": self.links}
        for kind in ("attention", "experts", "head"):
            self.apis[kind] = Kind(self.card, lib, kind)
        capture = root / "capture"
        image = root / "cut/rank0.hpk"
        self.reset: list[tuple[Room, np.ndarray]] = []
        self.outputs: dict[str, Room] = {}

        def read(name: str) -> dict:
            meta = json.loads((capture / (name + ".json")).read_bytes())
            fields = read_weights(image, meta)
            for key, (mode, size) in meta["buffers"].items():
                fields[key] = (np.fromfile(capture / f"{name}.{key}.in", np.uint8)
                               if mode in ("in", "inout") else np.zeros(size, np.uint8))
            return fields

        def put(fields: dict) -> dict:
            return {key: Room(self.card, np.ascontiguousarray(v)) for key, v in fields.items()}

        # Gather just the embedding rows in the capture.
        table = json.loads((capture / "state_expand.json").read_bytes())["weights"]["table"]
        data = np.memmap(image, np.float16, "r", table[0], (table[1] // 4096, 2048))
        words = np.fromfile(capture / "state_expand.words.in", np.int32)
        self.expand = put(dict(words=np.arange(8, dtype=np.int32), table=data[words]))
        self.mix = put({key: v for key, v in read("state_mix").items() if key in ("wide", "hidden", "gains", "scratch")})
        self.delta = read("state_delta")
        self.indexed = read("attention_indexed")
        self.index_args = json.loads((capture / "attention_indexed.json").read_bytes())["args"]
        self.behind = behind
        if behind:
            # Replay captured keys on reversed pages, like the independent
            # sparse check in doors.py. 2108 crosses the top-512 cutoff.
            assert behind in (1000, 2108)
            slots = 65536
            pages = slots // 16
            table = np.arange(pages, dtype=np.int32)[::-1].copy()
            page = self.indexed["table"].view(np.int32)[0]
            for key, width, per_page in [("keys", 512, 16), ("values", 512, 16), ("index", 128, 4)]:
                saved = np.fromfile(capture / f"attention_indexed.{key}.out", np.float16)
                data = saved.reshape(-1, per_page, width)[page, :per_page // 2]
                self.indexed[key] = np.tile(data, (pages * 2, 1))
            self.index_args.update(slots=slots, pages=pages)
            self.indexed.update(table=table, first=np.array([behind], np.int32),
                                places=np.full(8, -1, np.int32), scores=np.empty((8, slots // 4), np.float32))
        for indexed, values in enumerate([self.delta, self.indexed]):
            ids = columns(bool(indexed), self.rank, self.count)
            values["projected"] = np.empty((8, len(ids)), np.float16)
            values["output"] = np.empty((8, 4096 // self.count), np.float16)
        for key in ("past", "history"):
            self.delta[key] = self.delta[key].view(np.float16).reshape(-1, 8192)[:, columns(False, self.rank, self.count)[:8192 // self.count]]
        for key, width in (("before", 524288), ("matrices", 524288), ("decay", 32), ("bias", 32)):
            data = self.delta[key].view(np.float16 if width == 32 else np.float32).reshape(-1, width)
            self.delta[key] = np.split(data, self.count, axis=1)[self.rank]
        for key in ("keys", "values"):
            data = self.indexed[key].view(np.float16).reshape(-1, 512)
            self.indexed[key] = np.split(data, 2, axis=1)[self.rank * 2 // self.count]
        self.delta = put(self.delta)
        for key in ("keys", "values", "index"):
            data = np.ascontiguousarray(self.indexed.pop(key))
            place = Room(self.card, data)
            self.reset.append((place, data))
        self.indexed = put(self.indexed)
        self.indexed.update(zip(("keys", "values", "index"), (p for p, _ in self.reset), strict=True))
        local = pack / f"rank{self.rank}.hpk"
        with local.open("rb") as file:
            file.seek(12)
            size = int.from_bytes(file.read(4), "little")
            file.seek(24)
            layout = json.loads(file.read(size))
            assert (layout["rank"], layout["cards"]) == (self.rank, self.count)
            tensors = {t["name"]: t for t in layout["tensors"]}
        start = (24 + size + 2097151) // 2097152 * 2097152

        def weight(name: str, extra: int = 0) -> Room:
            entry = tensors[name]
            return Room(self.card, np.memmap(local, np.uint8, "r", start + entry["offset"], (entry["bytes"] + extra,)))

        self.packed = "qwen_panels" in layout["sizes"]
        if self.packed:
            mix = "layers.0.attn_hyper_connection."
            self.mix.update(norm=weight(mix + "hc_norm.weight"), down=weight(mix + "down.m8"),
                            up=weight(mix + "up.m8"), inject=1)
            delta = "layers.1.linear_attn."
            self.pin = weight(delta + "in_proj.qpn8")
            b, a = (tensors[delta + "in_proj_" + k + ".weight"] for k in ("b", "a"))
            assert a["offset"] == b["offset"] + b["bytes"]
            self.ba = weight(delta + "in_proj_b.weight", a["bytes"])
            self.matrix = weight(delta + "out_proj.qpn8")
            self.qin = weight("layers.3.self_attn.in_proj.qpn8")
            self.qout = weight("layers.3.self_attn.o_proj.qpn8")
        else:
            self.mix.update(self.weights)
            self.pin = Room(self.card, matrix(image, "layers.1.linear_attn.in_proj_qkv.weight", (12352, 2048)))
            self.qin = Room(self.card, matrix(image, "layers.3.self_attn.q_proj.weight", (9856, 2048)))
            self.qout = Room(self.card, matrix(image, "layers.3.self_attn.o_proj.weight", (2048, 4096)))
        self.route = put(read("experts_route"))
        self.route["hidden"] = self.mix["hidden"]
        shared = read("experts_shared")
        self.route.update(put({key: np.split(shared[key], self.count)[self.rank] for key in ("gate", "up")}))
        self.route.update(put(dict(bypass=shared["bypass"], middle=np.empty((8, 512 // self.count), np.float16),
                                   gain=np.empty(8, np.float32), scores=np.empty((8, 256), np.float32))))
        self.lex = put({k: v for k, v in read("state_lexical").items() if k != "wide"})
        self.lex["wide"] = self.mix["wide"]
        self.scale = json.loads((capture / "state_lexical.json").read_bytes())["args"]["scale"]
        self.skinny = {key: self.route[key] for key in ("hidden", "weights", "ids", "offsets", "perm")}
        for label, names in (("13", ("gate", "up")), ("2", ("down",))):
            items = [f"layers.1.mlp.experts.{e}.{key}_proj.weight" for e in range(256) for key in names]
            for prefix, suffix in (("w", ""), ("s", "_scale")):
                parts = [tensors[k + suffix] for k in items]
                total = sum(item["bytes"] for item in parts)
                pos = parts[0]["offset"]
                assert pos + total == parts[-1]["offset"] + parts[-1]["bytes"]
                self.skinny[prefix + label] = Room(self.card, np.memmap(local, np.uint8, "r", start + pos, (total,)))
            scales = [tensors[k]["global_scale"] for k in items[::len(names)]]
            self.skinny["g" + label] = Room(self.card, np.array(scales, np.float32))
        self.skinny.update(put(dict(middle=np.empty((64, 512 // self.count), np.float16),
                                    partial=np.empty((64, 2048), np.float32), routed=np.empty((8, 2048), np.float32))))
        self.send = dict(middle=self.route["middle"], gain=self.route["gain"], routed=self.skinny["routed"],
                         down=Room(self.card, shared["down"]))
        self.first = self.rank * (248320 // self.count)
        self.width = min(248320 // self.count, 248077 - self.first)
        self.columns = 248320 // self.count
        scores = (8,) if self.packed else (8, self.width)
        self.head = put(dict(scores=np.empty(scores, np.float32), best=np.empty(8, np.int32)))
        self.head["matrix"] = weight("lm_head.weight")
        if self.packed:
            self.panel = weight("lm_head.qpn4")
            self.partial = Room(self.card, np.empty((8, 320, 8), np.uint32))
        self.best = Room(self.card, np.empty(8, np.int32))
        self.counts = Room(self.card, np.zeros(256, np.uint32))
        self.records = Room(self.card, np.zeros((128, 192), np.uint8))

    def plan(self, n: int) -> None:
        self.select()
        self.calls = []
        forms = []
        specs = []
        local = dict(rank=self.rank, cards=self.count)

        def add(name: str, **args: object) -> None:
            kind, op = name.split("_", 1)
            api = self.apis[kind]
            args["rows"] = n
            form = api.forms[name](**{k: v.at if isinstance(v, Room) else v for k, v in args.items()})
            self.calls.append(api.door(op, **args))
            forms.append(form)
            specs.append(One(KINDS[name], c.addressof(form)))

        mix = "state_m8" if self.packed else "state_mix"
        receive = "state_qwen_m8" if self.packed else "state_qwen_mix"
        out = "links_qwen_packed_out" if self.packed else "links_qwen_out"
        index = "links_qwen_indexed" if self.packed else "attention_indexed_project"
        add("state_expand", wide=self.mix["wide"], **self.expand)
        add(mix, **self.mix)
        target = dict(**local, hidden=self.mix["hidden"], matrix=self.pin, projected=self.delta["projected"])
        if self.packed:
            add("links_qwen_delta", ba=self.ba, **target)
        else:
            add("state_delta_project", **target)
        add("state_delta_part", **local, keep=n, **self.delta)
        add(out, **self.fields, input=self.delta["output"], matrix=self.matrix)
        add(receive, **self.fields, **self.mix)
        add("experts_qwen_route", **local, **self.route)
        add("experts_skinny", width=512 // self.count, **self.skinny)
        add("experts_qwen_send", **self.fields, **self.send)
        add("state_qwen_lexical", **self.fields, start=0, keep=n, gains=self.mix["gains"], scale=self.scale, **self.lex)
        add(mix, **self.mix)
        add(index, **local, hidden=self.mix["hidden"], matrix=self.qin, projected=self.indexed["projected"])
        add("attention_indexed_part", cards=self.count, keep=n, **self.index_args, **self.indexed)
        add(out, **self.fields, input=self.indexed["output"], matrix=self.qout)
        add(receive, **self.fields, **self.mix)
        pick = dict(**self.fields, scores=self.head["scores"], local=self.head["best"], best=self.best)
        if self.packed:
            add("head_scan", first=self.first, columns=self.columns, live=self.width, take=1, input=self.mix["hidden"],
                matrix=self.head["matrix"], panel=self.panel, partial=self.partial, scores=self.head["scores"], ids=self.head["best"])
            add("links_qwen_pick", **pick)
        else:
            add("head_greedy_half", first=self.first, columns=self.width, input=self.mix["hidden"], **self.head)
            add("links_qwen_best", first=self.first, width=self.width, **pick)
        build = self.round.lib.round_qwen_list
        build.restype = Taken
        data = np.zeros(self.records.shape, np.uint8)
        array = (One * len(specs))(*specs)

        def make(count: int, room: int) -> Taken:
            return build(array, count, c.c_void_p(data.ctypes.data), room)

        last = array[-1].kind
        array[-1].kind = -1
        refused = make(len(forms), len(data))
        assert refused.launches < 0 and refused.steps == 0
        array[-1].kind = last
        assert make(8, 32).launches == 6  # no partial expert
        # The walk uses pairs of floats for the partials and final sum.
        # The individual expert door also takes four-byte aligned scratch.
        for field in ("partial", "routed"):
            ptr = getattr(forms[7], field)
            setattr(forms[7], field, ptr + 4)
            if field == "routed":
                forms[8].routed = ptr + 4
            assert make(len(forms), len(data)).launches == 6, field
            setattr(forms[7], field, ptr)
            if field == "routed":
                forms[8].routed = ptr
        assert make(16, 64).launches == 15  # no partial head
        widths = [(forms[-2], "live")] if self.packed else [(forms[-2], "columns"), (forms[-1], "width")]
        for form, field in widths:
            setattr(form, field, self.width + (243 if self.rank + 1 == self.count else 1))
        assert make(len(forms), len(data)).launches == 15  # padding is not part of the vocabulary
        for form, field in widths:
            setattr(form, field, self.width)
        # Only the old single-card prefix survives a malformed pair.
        prefix = 1 if self.packed else 2
        forms[3].rows = n + 1
        assert make(len(forms), len(data)).launches == prefix
        forms[3].rows = n
        data.fill(0xa5)
        assert make(len(forms), 5).launches == prefix and (data[prefix:] == 0xa5).all()
        made = make(len(forms), len(data))
        assert (made.launches, made.cards) == (len(forms), self.count)
        if self.behind:
            # Every local head gets one block per share of the history.
            steps = data[:made.steps].view(np.int32)
            attend, = steps[steps[:, 0] == 64 + 18]
            assert attend[2] == 16 * n, (n, self.count, attend[2])
        self.records.put(data)
        self.walk = self.round.door("qwen_cards", steps=made.steps, cards=self.count, counts=self.counts, list=self.records)
        self.outputs = {"word": self.best, "logits": self.head["scores"], "wide": self.mix["wide"],
                        "hidden": self.mix["hidden"], "lexical": self.lex["history"], "routes": self.route["ids"],
                        "routed": self.skinny["routed"], "delta": self.delta["output"], "matrix": self.delta["matrices"],
                        "indexed": self.indexed["output"], "keys": self.indexed["keys"], "values": self.indexed["values"]}

    def start(self, walk: bool) -> None:
        self.select()
        for key, place in self.outputs.items():
            if key not in ("keys", "values"):
                place.put(np.full(place.bytes, 0xa5 if walk else 0x5a, np.uint8))
        for place, data in self.reset:
            place.put(data)

    def run(self, walk: bool) -> None:
        self.select()
        if walk:
            self.walk()
        else:
            for call in self.calls:
                call()

    def get(self, n: int, fault: int = 0) -> dict[str, np.ndarray]:
        self.select()
        self.card.wait()
        assert self.box.get().view(np.uint32)[0] == fault, self.rank
        assert not self.counts.get().any()
        return {k: place.get().view(np.uint8).reshape(8, -1)[:n if k not in ("keys", "values") else 8]
                for k, place in self.outputs.items()}


def check(lib: Path, root: Path, pack: Path, count: int, behind: int) -> None:
    assert count in (2, 4)
    readers = [Reader(i, count, lib, root / "cut/rank0.hpk", root / "capture") for i in range(count)]
    for p in readers:
        p.connect(readers)
        p.load(lib, root, pack, behind)
    prefix = []
    for n in range(1, 9):
        for p in readers:
            p.plan(n)
            p.start(False)
        for p in readers:
            p.run(False)
        expected = [p.get(n) for p in readers]
        # Each earlier row must survive a new neighbour, including
        # every FP32 score on the rank that owns that vocabulary.
        for rank, earlier in enumerate(prefix):
            for name, before in earlier.items():
                if name not in ("keys", "values"):
                    np.testing.assert_array_equal(expected[rank][name][:-1], before, err_msg=f"prefix {rank} {name}")
        prefix = expected
        for late in (False, True):
            for p in readers:
                p.start(True)
            for p in readers:
                if late and p is readers[-1]:
                    time.sleep(.01)
                p.run(True)
            for p in readers:
                actual = p.get(n)
                for key, got in actual.items():
                    np.testing.assert_array_equal(got, expected[p.rank][key], err_msg=f"{p.rank} {key}")
                for key in ("word", "hidden", "wide", "routes"):
                    np.testing.assert_array_equal(actual[key], expected[0][key], err_msg=f"peer {p.rank} {key}")
                assert np.isfinite(actual["logits"].view(np.float32)).all()
                assert (actual["word"].view(np.int32) >= 0).all()
        print(count, "cards,", n, "rows, state, scores and words exact, including a late rank", flush=True)
    for p in readers[:-1]:
        p.start(True)
    start = time.monotonic()
    for p in readers[:-1]:
        p.run(True)
    for p in readers[:-1]:
        p.get(8, 4 + count - 1)
    elapsed = time.monotonic() - start
    assert .09 <= elapsed < .5, elapsed
    print("missing rank faulted in", round(elapsed, 4), "s")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:4]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) == 6 else 0)
