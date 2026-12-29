# SPDX-License-Identifier: Apache-2.0
"""Replay the captured Qwen layer in its actual order. Use the original libraries as the witness.

python3 kernels/round/qwen_check.py OLD QWEN4_TEST_ROOT --trace
python3 kernels/round/qwen_check.py OLD QWEN4_TEST_ROOT --walk NEW [--whole] [--prefixes] [--with-head [--live]] [--time [--versus OTHER_WALK [--split-head]]]
python3 kernels/round/qwen_check.py OLD QWEN4_TEST_ROOT --head NEW [--live] [--time]
"""
import argparse
import ctypes as c
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from card import Card, Kind, Room
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crates/qwen4/tests"))
from doors import sparse

# round_qwen_list. The order here is independent of the order in a layer.
KINDS = ("multiply_half_rows", "state_mix", "state_add_mix", "state_delta", "experts_direct",
         "experts_skinny", "experts_shared", "state_inject", "attention_indexed", "head_greedy_half",
         "state_expand", "state_lexical")


class Launch(c.Structure):
    _fields_ = [("kind", c.c_int), ("door", c.c_void_p)]


class Taken(c.Structure):
    _fields_ = [(name, c.c_int) for name in ("launches", "steps", "heads", "cards", "several", "rows")]


def spoiled(lib: c.CDLL, launches: c.Array, data: np.ndarray) -> None:
    """An unknown door even after a valid prefix must stop the whole order on the host."""
    build = lib.round_qwen_list
    build.restype = Taken
    lib.round_why.restype = c.c_char_p
    original = launches[-1].kind
    for bad in (0, 0x7fffffff):
        launches[-1].kind = bad
        data.fill(0xa5)
        result = build(launches, len(launches), c.c_void_p(data.ctypes.data), len(data))
        assert result.launches < 0 and result.steps == 0, (bad, result.launches, result.steps)
        assert lib.round_why() == b"round_qwen_list: unknown Qwen door"
        assert (data == 0xa5).all()
    launches[-1].kind = original


class Replay:
    def __init__(self, card: Card, calls: list[Callable[[], None]], trace: bool = False):
        self.card = card
        self.graph, self.program = c.c_void_p(), c.c_void_p()
        self.events: list[c.c_void_p] = []
        card("cuStreamBeginCapture_v2", card.queue, 0)
        for call in calls:
            call()
        card("cuStreamEndCapture", card.queue, c.byref(self.graph))
        if trace:
            # Follow the graph's dependencies, never the order of cuGraphGetNodes.
            count = c.c_size_t()
            card("cuGraphGetRootNodes", self.graph, None, c.byref(count))
            assert count.value == 1
            node = c.c_void_p()
            card("cuGraphGetRootNodes", self.graph, c.byref(node), c.byref(count))
            before = None
            while node.value:
                successor = c.c_void_p()
                card("cuGraphNodeGetDependentNodes", node, None, c.byref(count))
                assert count.value <= 1
                if count.value:
                    card("cuGraphNodeGetDependentNodes", node, c.byref(successor), c.byref(count))
                self.mark(before, node)
                before, node = node, successor
            self.mark(before, None)
        card("cuGraphInstantiateWithFlags", c.byref(self.program), self.graph, c.c_uint64(0))

    def mark(self, before: c.c_void_p | None, after: c.c_void_p | None) -> None:
        event, mark = c.c_void_p(), c.c_void_p()
        self.card("cuEventCreate", c.byref(event), 0)
        self.events.append(event)
        self.card("cuGraphAddEventRecordNode", c.byref(mark), self.graph, c.byref(before) if before else None,
                  c.c_size_t(int(bool(before))), event)
        if after:
            self.card("cuGraphAddDependencies", self.graph, c.byref(mark), c.byref(after), c.c_size_t(1))

    def __call__(self) -> None:
        self.card("cuGraphLaunch", self.program, self.card.queue)

    def trace(self, labels: list[str]) -> None:
        assert len(self.events) == len(labels) + 1, (len(self.events), labels)
        self.card.microseconds(self, 256)
        times = []
        for _ in range(64):
            self()
            self.card.wait()
            ms = c.c_float()
            lap = []
            for event in self.events[1:]:
                self.card("cuEventElapsedTime", c.byref(ms), self.events[0], event)
                lap.append(1000 * ms.value)
            times.append(lap)
        start = 0.
        for label, end in zip(labels, np.mean(times, axis=0), strict=True):
            print(f"{label:16} {start:8.3f} .. {end:8.3f} us  {end-start:8.3f}")
            start = end

    def close(self) -> None:
        self.card("cuGraphExecDestroy", self.program)
        self.card("cuGraphDestroy", self.graph)
        for event in self.events:
            self.card("cuEventDestroy_v2", event)


class Layer:
    def __init__(self, card: Card, root: Path, old: Path, head: bool, whole: bool):
        self.card, self.old, self.head = card, old, head
        self.libraries: dict[str, Kind] = {}
        self.rooms: list[Room] = []
        self.initial: list[tuple[Room, np.ndarray]] = []
        self.outputs: dict[str, Room] = {}
        self.sequence: list[tuple[str, dict]] = []
        self.labels: list[str] = []
        self.solo: dict[str, np.ndarray] = {}
        self.capture = root / "capture"
        self.pack = root / "cut/rank0.hpk"
        with self.pack.open("rb") as file:
            file.seek(12)
            size = int.from_bytes(file.read(4), "little")
            file.seek(24)
            base = (size + 24 + 2097151) // 2097152 * 2097152
            self.weights = {t["name"]: base + t["offset"] for t in json.loads(file.read(size))["tensors"]}
        if head:
            self.add("head_greedy_half", self.read("head_greedy_half"), "scores winner")
            return
        mix = self.read("state_mix")
        if whole:
            expand = self.read("state_expand")
            mix["wide"] = expand["wide"]
            self.add("state_expand", expand, "expand")
        self.outputs["state_inject.wide"] = mix["wide"]
        self.wide = self.put(mix["wide"].get())
        self.add("state_mix", mix, "mix")
        product = self.read("multiply_half_rows")
        product["input"] = mix["hidden"]
        self.add("multiply_half_rows", product, "project")
        delta = self.read("state_delta")
        delta["projected"] = product["output"]
        self.add("state_delta", delta, "prepare verify norm")
        shared = self.read("experts_shared")
        self.add("multiply_half_rows", dict(width=4096, columns=2048, input=delta["output"],
                 matrix=self.weight("linear_attn.out_proj", 4096 * 2048), output=shared["result"]), "out")
        feed = dict(mix, result=shared["result"])
        for key, name, n in (("norm", "hc_norm", 8192), ("down", "input_mix_weight_down", 8192*256),
                             ("up", "input_mix_weight_up", 8192*256), ("block", "block_inject_weight", 8192*4)):
            feed[key] = self.weight("mlp_hyper_connection." + name, n)
        self.add("state_add_mix", feed, "add_mix")
        route = self.read("experts_route")
        route["hidden"] = mix["hidden"]
        self.add("experts_direct", route, "direct")
        skinny = self.read("experts_skinny")
        for key in ("hidden", "perm", "ids", "offsets", "weights"):
            skinny[key] = route[key]
        self.add("experts_skinny", skinny, "collect gate_up down combine")
        shared.update(hidden=mix["hidden"], middle=skinny["middle"], routed=skinny["routed"])
        self.add("experts_shared", shared, "shared_gate shared_add")
        self.add("state_inject", {key: feed[key] for key in ("gains", "result", "wide")}, "inject")
        if whole:
            lexical = self.read("state_lexical")
            lexical["wide"] = mix["wide"]
            self.outputs["state_lexical.wide"] = lexical["wide"]
            self.add("state_lexical", lexical, "unpack project gate convolve")
        self.add("attention_indexed", self.read("attention_indexed"), "cache score select attend")

    def put(self, data: np.ndarray) -> Room:
        room = Room(self.card, data)
        self.rooms.append(room)
        return room

    def weight(self, name: str, n: int) -> Room:
        at = self.weights["layers.1." + name + ".weight"]
        return self.put(np.memmap(self.pack, np.float16, "r", at, (n,)))

    def read(self, name: str) -> dict:
        meta = json.loads((self.capture / (name + ".json")).read_bytes())
        args = meta["args"]
        del args["rows"]
        for key, (at, n) in meta["weights"].items():
            args[key] = self.put(np.memmap(self.pack, np.uint8, "r", at, (n,)))
        for key, (mode, n) in meta["buffers"].items():
            data = (np.fromfile(self.capture / (name + "." + key + ".in"), np.uint8)
                    if mode in ("in", "inout") else np.full(n, 0xff, np.uint8))
            assert len(data) == n
            args[key] = self.put(data)
            if mode != "in":
                self.initial.append((args[key], data))
            if key in meta["results"]:
                self.outputs[name + "." + key] = args[key]
        return args

    def add(self, name: str, fields: dict, labels: str) -> None:
        kind = name.split("_")[0]
        if kind not in self.libraries:
            self.libraries[kind] = Kind(self.card, self.old, kind)
        self.sequence.append((name, fields))
        self.labels.extend(labels.split())

    def restore_wide(self) -> None:
        dest = self.outputs["state_inject.wide"]
        self.card("cuMemcpyDtoDAsync_v2", c.c_uint64(dest.at), c.c_uint64(self.wide.at), c.c_size_t(dest.bytes), self.card.queue)

    def reset(self) -> None:
        for room, data in self.initial:
            room.put(data)
        if not self.head:
            self.restore_wide()

    def calls(self, n: int, head: Kind | None = None) -> tuple[list[Callable[[], None]], list[c.Structure]]:
        calls, forms = [], []
        for name, fields in self.sequence:
            kind, op = name.split("_", 1)
            lib = head or self.libraries[kind]
            args = dict(fields, rows=n)
            if name in ("state_delta", "attention_indexed", "state_lexical"):
                args["keep"] = n
            calls.append(lib.door(op, **args))
            forms.append(lib.forms[name](**{k: v.at if isinstance(v, Room) else v for k, v in args.items()}))
        return calls, forms

    def walk(self, other: Kind, forms: list[c.Structure], stop: int | None = None) -> tuple[Callable[[], None], Room]:
        build = other.lib.round_qwen_list
        build.restype = Taken
        launches = (Launch * len(forms))(*(Launch(KINDS.index(name) + 1, c.addressof(form))
                     for (name, _), form in zip(self.sequence[:len(forms)], forms, strict=True)))
        data = np.zeros((4 * len(forms), 192), np.uint8)
        address = c.c_void_p(data.ctypes.data)
        spoiled(other.lib, launches, data)
        # A split before the shared expert must keep the whole expert
        # triple out. A short list must not contain half a Delta step.
        front = int(self.sequence[0][0] == "state_expand")
        assert build(launches, 7 + front, address, len(data)).launches == 5 + front
        data.fill(0xa5)
        short = build(launches, len(forms), address, 4)
        assert (short.launches, short.steps) == (2 + front, 2 + front) and (data[2 + front:] == 0xa5).all()
        assert build(launches, len(forms), address, 0).launches == 0
        count = len(forms) if stop is None else stop
        made = build(launches, count, address, len(data))
        assert made.launches == count and 0 < made.steps <= len(data), (made.launches, count)
        steps = self.put(data[:made.steps])
        counts = self.put(np.zeros(256, np.uint32))
        return other.door("qwen", steps=made.steps, list=steps, counts=counts), counts

    def prefixes(self, other: Kind, n: int) -> None:
        # Stop before the next consumer can overwrite an output. In
        # particular the second projection reuses the expert result and
        # the two mixers share the same hidden vector and gains.
        calls, forms = self.calls(n)
        results = {
            "state_expand": ("wide",),
            "state_mix": ("hidden", "gains"),
            "multiply_half_rows": ("output",),
            "state_delta": ("output", "history", "matrices"),
            "state_add_mix": ("wide", "hidden", "gains"),
            "experts_direct": ("ids", "weights", "perm", "offsets"),
            "experts_skinny": ("routed",),
            "experts_shared": ("result",),
            "state_inject": ("wide",),
            "state_lexical": ("wide", "history"),
            "attention_indexed": ("history", "keys", "values", "index", "output"),
            "head_greedy_half": ("scores", "best"),
        }
        pending: dict[str, Room] = {}
        for end, (name, fields) in enumerate(self.sequence, 1):
            for key in results[name]:
                pending[f"{end} {name}.{key}"] = fields[key]
            if name in ("experts_direct", "experts_skinny"):
                continue  # the builder accepts only the entire expert triple
            run, counts = self.walk(other, forms, end)
            self.reset()
            for launch in calls[:end]:
                launch()
            self.card.wait()
            expected = {key: room.get() for key, room in pending.items()}
            self.reset()
            run()
            self.card.wait()
            assert not np.count_nonzero(counts.get())
            for key, room in pending.items():
                np.testing.assert_array_equal(room.get(), expected[key], err_msg=key)
            pending.clear()
        assert not pending
        print(n, "rows, every supported prefix exact", flush=True)

    def compare(self, other: Kind, n: int, timing: bool, versus: Kind | None, split: Kind | None) -> None:
        calls, forms = self.calls(n)
        if self.head:
            replacement, _ = self.calls(n, other)
        else:
            run, counts = self.walk(other, forms)
            replacement = [run]
        if timing and not self.head:
            # A real round begins with fresh residuals, even in a tight loop.
            calls.insert(0, self.restore_wide)
            replacement.insert(0, self.restore_wide)
        old, new = Replay(self.card, calls), Replay(self.card, replacement)
        self.reset()
        old()
        self.card.wait()
        expected = {key: room.get() for key, room in self.outputs.items()}
        for _ in range(2):
            self.reset()
            new()
            self.card.wait()
            for key, want in expected.items():
                np.testing.assert_array_equal(self.outputs[key].get(), want, err_msg=key)
            if not self.head:
                assert np.count_nonzero(counts.get()) == 0
        for key, value in expected.items():
            if key.endswith((".index", ".keys", ".values", ".offsets")):
                continue
            row_bytes = value.size // 8
            if key == "head_greedy_half.scores":
                # The tokenizer width is also the row stride. Padding
                # follows all live rows, never each individual row.
                row_bytes = self.sequence[-1][1]["columns"] * 4
                assert (value[n * row_bytes:] == 0xff).all()
            if n == 1:
                self.solo[key] = value[:row_bytes]
            else:
                np.testing.assert_array_equal(value[:row_bytes], self.solo[key], err_msg=key + " beside another row")
        print(n, "rows, exact bytes", sum(x.nbytes for x in expected.values()), flush=True)
        if timing and n in (1, 2, 4, 8):
            times: list[list[float]] = [[], []]
            reference = old
            if versus is not None:
                if split is None:
                    run, counters = self.walk(versus, forms)
                    reference = Replay(self.card, [self.restore_wide, run])
                else:
                    run, counters = self.walk(versus, forms[:-1])
                    last = split.door("greedy_half", rows=n, **self.sequence[-1][1])
                    reference = Replay(self.card, [self.restore_wide, run, last])
                self.reset()
                reference()
                self.card.wait()
                for key, want in expected.items():
                    np.testing.assert_array_equal(self.outputs[key].get(), want, err_msg=key)
                assert np.count_nonzero(counters.get()) == 0
            for graph in (reference, new):
                self.card.microseconds(graph, 64)
            for lap in range(3):
                for i in ((0, 1) if lap % 2 == 0 else (1, 0)):
                    self.reset()
                    times[i].append(self.card.microseconds((reference, new)[i], 256 if 'head_greedy_half.scores' in expected else 1024))
            if versus is not None:
                reference.close()
            print(n, "rows, old/new us", np.round(times, 3).tolist(), flush=True)
        if not self.head and n == 8:
            # Test the same long, reversed and tied pages as the individual
            # door, through the recorded walk including its counter resets.
            indexed = next(fields for name, fields in self.sequence if name == "attention_indexed")
            inputs = {key: indexed[key].get() for key in ("angles", "projected", "table")}
            cache = {key: expected["attention_indexed." + key] for key in ("keys", "values", "index")}

            def joined() -> dict[str, np.ndarray]:
                self.restore_wide()
                new()
                self.card.wait()
                assert np.count_nonzero(counts.get()) == 0
                return {"output": indexed["output"].get()}

            sparse(joined, indexed, inputs, cache)
        if n == 8 and "head_greedy_half.best" in expected:
            head = self.sequence[-1][1]
            matrix = head["matrix"]
            columns = head["columns"]
            last = matrix.at + (columns - 1) * 4096
            top = int(expected["head_greedy_half.best"].view(np.int32)[0])
            assert 0 <= top < columns and head["first"] == 0
            # Give the first and last columns the actual winning vector.
            # The two ends must tie, and the smaller word number must win.
            for dest in (matrix.at, last):
                if dest != matrix.at + top * 4096:
                    self.card("cuMemcpyDtoDAsync_v2", c.c_uint64(dest), c.c_uint64(matrix.at + top * 4096),
                              c.c_size_t(4096), self.card.queue)
            self.reset()
            new()
            self.card.wait()
            scores = head["scores"].get().view(np.float32)
            assert scores[0] == scores[columns - 1] == scores[:columns].max()
            assert head["best"].get().view(np.int32)[0] == 0
            # Spoil just the last column. No other partition can hide it.
            self.card("cuMemsetD16Async", c.c_uint64(last), c.c_uint16(0x7e00), c.c_size_t(1), self.card.queue)
            self.reset()
            new()
            self.card.wait()
            assert np.isnan(head["scores"].get().view(np.float32)[columns - 1])
            np.testing.assert_array_equal(head["best"].get().view(np.int32), -1)
            if not self.head:
                assert np.count_nonzero(counts.get()) == 0
            print("head tie across vocabulary and nonfinite last column pass")
        old.close()
        new.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("root", type=Path)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--trace", action="store_true")
    what.add_argument("--walk", type=Path)
    what.add_argument("--head", type=Path)
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--with-head", action="store_true")
    parser.add_argument("--versus", type=Path)
    parser.add_argument("--live", action="store_true", help="use the tokenizer width, excluding padding")
    parser.add_argument("--split-head", action="store_true", help="time the other walk followed by its separate head")
    parser.add_argument("--whole", action="store_true", help="include expansion and the lexical update")
    parser.add_argument("--prefixes", action="store_true", help="compare each output before the next step can reuse it")
    options = parser.parse_args()
    if options.prefixes and not options.walk:
        parser.error("--prefixes needs --walk")
    if options.whole and not options.walk:
        parser.error("--whole needs --walk")
    if options.live and not (options.with_head or options.head):
        parser.error("--live needs a head")
    if options.split_head and not (options.with_head and options.versus):
        parser.error("--split-head needs --with-head and --versus")
    if options.versus and not (options.time and options.walk):
        parser.error("--versus needs --walk and --time")
    card = Card(0)
    print(card.name, flush=True)
    layer = Layer(card, options.root, options.old, bool(options.head), options.whole)
    if options.with_head:
        assert options.walk
        last = layer.read("head_greedy_half")
        last["input"] = dict(layer.sequence)["state_mix"]["hidden"]
        layer.add("head_greedy_half", last, "scores winner")
    if options.live:
        # crates/qwen4/src/lib.rs WORDS. The recorded matrix includes
        # padding. Leave those bytes poisoned in every row count check.
        layer.sequence[-1][1]["columns"] = 248077
    if options.trace:
        graph = Replay(card, [layer.restore_wide, *layer.calls(8)[0]], True)
        graph.trace(["reset", *layer.labels])
        graph.close()
    else:
        lib = Kind(card, options.head or options.walk, "head" if options.head else "round")
        versus = Kind(card, options.versus, "round") if options.versus else None
        split = Kind(card, options.versus, "head") if options.split_head else None
        for n in range(1, 9):
            if options.prefixes:
                layer.prefixes(lib, n)
            layer.compare(lib, n, options.time, versus, split)
    for room in layer.rooms:
        room.free()
