# SPDX-License-Identifier: Apache-2.0
"""Run the real door ABIs, check the guards, the CPU result, and a changed neighbour."""
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"kernels"/"test"))
from card import Card, Gate, Kind, Room

TYPES = {"half": np.float16, "i32": np.int32, "f32": np.float32}
CHANGE = dict(state_expand="words", state_lexical="features", state_mix="wide",
              state_inject="result", state_delta="projected", attention_indexed="projected",
              experts_route="hidden", experts_skinny="hidden", experts_shared="hidden",
              multiply_half_rows="input", head_greedy_half="input")


def compare(op, results, expected, rows):
    for key, want in expected.items():
        got = results[key].view(want.dtype)
        if want.dtype == np.int32 or op == "state_expand":
            np.testing.assert_array_equal(got, want, err_msg=op+"."+key)
            continue
        # Half rounding and warp reductions are different from the CPU BLAS.
        # Check every row, including zeros and each snapshot of the tape.
        parts = 1 if key in ("keys", "index", "values") or (rows > 8 and key in ("matrices", "history")) else rows
        a, b = (x.astype(np.float64).reshape(parts, -1) for x in (got, want))
        err = np.abs(a-b)
        rel = np.linalg.norm(err, axis=1) / np.maximum(1e-8, np.linalg.norm(b, axis=1))
        print(f"{op}.{key} max {err.max():.7g} relative L2 {rel.max():.7g}")
        if not (np.isfinite(err).all() and rel.max() < .003 and
                np.all(err.max(1) <= .004 * np.abs(b).max(1) + 1e-5)):
            raise AssertionError(op+"."+key)


def prefix(got, op, rows, n=1):
    if op == "experts_route":
        ids, perm, offsets = (got[k].view(np.int32) for k in ("ids", "perm", "offsets"))
        experts = np.empty(rows*8, dtype=np.int32)
        experts[perm[:rows*8]] = np.repeat(ids[:rows*8], np.diff(offsets[:rows*8+1]))
        return {"choices": experts[:8*n], "weights": got["weights"][:32*n]}
    # A long read stores only its last state. It has no first state to compare.
    omit = {"keys", "index", "values"}
    if rows > 8:
        omit.update(("history", "matrices"))
    return {k: v[:len(v)//rows*n] for k, v in got.items() if k not in omit}


def sparse(run, buffers, inputs, baseline):
    """Read 527 complete groups on reversed pages, including many exact cutoff ties."""
    pages = inputs["table"].view(np.int32).size
    table = np.arange(pages, dtype=np.int32)[::-1].copy()
    buffers["table"].put(table)
    start = 2108
    buffers["first"].put(np.array([start], np.int32))
    buffers["places"].put(np.full(8, -1, np.int32))
    # Cycle real projected groups, changing their physical locations. All
    # keys are present already so this is the read-only replay path.
    def fill(name, width, per_page):
        data = baseline[name].view(np.float16).reshape(pages, per_page, width)
        first = inputs["table"].view(np.int32)[0]
        saved = data[first, :per_page//2].copy()
        logical = np.tile(saved, (pages*2, 1)).reshape(data.shape)
        buffers[name].put(logical[table])
        return logical.reshape(-1, width).astype(np.float32)
    keys = fill("keys", 512, 16)
    values = fill("values", 512, 16)
    index = fill("index", 128, 4)
    projected = inputs["projected"].view(np.float16).reshape(8, -1).astype(np.float32)
    angles = inputs["angles"].view(np.float32).reshape(8, 2, 64)
    def query(i, x, name):
        norm = buffers[name].get().view(np.float16).astype(np.float32)
        x = x.reshape(-1, len(norm))
        x = x / np.sqrt((x*x).mean(-1, keepdims=True) + 1.e-6) * (1 + norm)
        c, s = np.split(angles[i, 0], 2)
        x[:, :64] = np.hstack((c*x[:, :32] - s*x[:, 32:64], c*x[:, 32:64] + s*x[:, :32]))
        return x
    result = run()
    chosen = buffers["chosen"].get().view(np.int32).reshape(8, -1)
    out = result["output"].view(np.float16).reshape(8, 16, -1)
    for i in range(8):
        end = start + i + 1
        iq = query(i, projected[i, 9216:9728], "iqnorm")
        # Compute each distinct score once to keep equal keys exactly tied.
        scores = np.maximum(iq @ index[:2].T, 0).sum(0)[np.arange(end//4) % 2]
        groups = np.sort(np.argsort(-scores, kind="stable")[:512])
        np.testing.assert_array_equal(chosen[i], groups)
        rows = np.concatenate(((groups[:, None]*4 + np.arange(4)).ravel(), np.arange(end//4*4, end)))
        q, gate = np.split(projected[i, :8192].reshape(16, 512), 2, axis=1)
        q = query(i, q, "qnorm")
        for j in range(16):
            part = slice(j//8 * 256, j//8 * 256 + 256)
            logits = keys[rows, part] @ q[j] / 16
            p = np.exp(logits-logits.max())
            expected = ((p/p.sum()) @ values[rows, part]) / (1+np.exp(-gate[j]))
            np.testing.assert_allclose(out[i, j], expected, atol=2.e-4, rtol=.002)
    print("indexed attention, reversed read-only pages, exact ties and all four tails pass")


def check(card, lib, path, image, damaged, joined=False):
    op = path.stem
    meta = json.loads(path.read_text())
    args = meta["args"]
    rows = args["rows"]
    assert 8 <= rows <= 4096
    kind, door = op.split("_", 1)
    abi = Kind(card, lib, kind)
    buffers, inputs, expected = {}, {}, {}
    def read(k, suffix, ty=np.uint8):
        return np.fromfile(path.with_name(op+"."+k+"."+suffix), ty)
    try:
        for key, (offset, size) in meta["weights"].items():
            buffers[key] = Room(card, np.memmap(image, np.uint8, "r", offset, (size,)))
        for key, (mode, size) in meta["buffers"].items():
            if mode in ("in", "inout"):
                inputs[key] = read(key, "in")
                data = inputs[key]
            else:
                data = np.full(size, 0xff, np.uint8)
            assert data.size == size
            buffers[key] = Room(card, data)
        for key, ty in meta["results"].items():
            expected[key] = read(key, "out", TYPES[ty])
        def run(**changes):
            runtime = args | changes
            if op in ("state_lexical", "state_delta", "attention_indexed"):
                runtime["keep"] = runtime["rows"] if runtime["rows"] <= 8 else 1
            launch = abi.door(door, **runtime, **buffers)
            assert Gate(card).lets(launch), op+" waited on its queue"
            return {k: buffers[k].get() for k in expected}
        baseline = run()
        for key, (mode, _) in meta["buffers"].items():
            if mode == "in":
                np.testing.assert_array_equal(buffers[key].get(), inputs[key])
            elif mode == "work":
                buffers[key].get()
        try:
            compare(op, baseline, expected, rows)
        except AssertionError:
            if not damaged:
                raise
            print("caught", op, flush=True)
            return
        if damaged:
            raise ValueError("accepted spoiled "+op)
        if op == "experts_route" and rows == 8:
            abi.door("direct", **args, **buffers)()
            card.wait()
            picked = prefix(baseline, op, rows, rows)
            np.testing.assert_array_equal(buffers["ids"].get().view(np.int32), picked["choices"])
            np.testing.assert_array_equal(buffers["weights"].get(), baseline["weights"])
            for name in ("offsets", "perm"):
                v = buffers[name].get().view(np.int32)
                if joined and name == "perm":
                    if np.array_equal(v, np.arange(v.size)):
                        raise ValueError("accepted spoiled direct dispatch")
                    print("caught experts_direct")
                    return
                np.testing.assert_array_equal(v, np.arange(v.size))
        if op == "state_mix":
            # Use the captured result and gains. Run both ways and demand every bit,
            # including the residual in memory, before changing a neighbour.
            gain = np.fromfile(path.with_name("state_inject.gains.in"), np.uint8)
            result = Room(card, np.fromfile(path.with_name("state_inject.result.in"), np.uint8))
            try:
                buffers["gains"].put(gain)
                abi.door("inject", rows=rows, wide=buffers["wide"], gains=buffers["gains"], result=result)()
                separate = run()
                updated = buffers["wide"].get()
                buffers["gains"].put(gain)
                buffers["wide"].put(inputs["wide"])
                abi.door("add_mix", **args, result=result, **buffers)()
                card.wait()
                if joined:
                    if np.array_equal(buffers["wide"].get(), updated):
                        raise ValueError("accepted spoiled injection during RMS")
                    print("caught state_add_mix")
                    return
                np.testing.assert_array_equal(buffers["wide"].get(), updated)
                for name, want in separate.items():
                    np.testing.assert_array_equal(buffers[name].get(), want)
            finally:
                result.free()
        key = CHANGE[op]
        changed = inputs[key].copy().reshape(rows, -1)
        changed[-1] = changed[0]
        assert not np.array_equal(changed.ravel(), inputs[key])
        for name, data in inputs.items():
            buffers[name].put(data)
        buffers[key].put(changed)
        neighbour = run()
        def same(other, n=1):
            for name, data in prefix(baseline, op, rows, n).items():
                np.testing.assert_array_equal(other[name], data, err_msg=op+"."+name+" depends on its neighbours")
        same(prefix(neighbour, op, rows, rows-1), rows-1)
        for name, data in inputs.items():
            buffers[name].put(data)
        if op in ("multiply_half_rows", "head_greedy_half", "state_mix", "experts_shared") or (
                rows == 8 and op in ("state_delta", "state_lexical", "attention_indexed")):
            # Keep a partial tile. A long pass has room for just one state.
            same(prefix(run(rows=5), op, rows, 5), 5)
            for name, data in inputs.items():
                buffers[name].put(data)
        if op == "experts_skinny":
            # Reconstruct the exact eight choices for the first token.
            selected = prefix(inputs, "experts_route", rows)["choices"]
            for name, values in (("ids", np.sort(selected)), ("offsets", np.arange(9)), ("perm", np.argsort(selected))):
                original = inputs[name].copy().view(np.int32)
                original[:len(values)] = values
                buffers[name].put(original)
        solo = run(rows=1)
        same(prefix({k: v[:32] if k in ("perm", "ids") else v[:36] if k == "offsets" else v[:len(v)//rows]
                    for k, v in solo.items()}, op, 1))
        if op == "attention_indexed" and rows == 8:
            sparse(run, buffers, inputs, baseline)
        if op == "experts_route":
            # A NaN in even one logit poisons the softmax. No dispatch
            # address may ever be derived from an invalid score.
            router = buffers["router"].get()
            router.view(np.float16)[0] = np.nan
            buffers["router"].put(router)
            bad = run(rows=1)
            assert np.isnan(bad["weights"].view(np.float32)[:8]).all()
            np.testing.assert_array_equal(bad["ids"].view(np.int32)[:8], np.arange(8))
        if op == "head_greedy_half":
            zero = np.zeros_like(inputs["input"])
            buffers["input"].put(zero)
            assert run(rows=1)["best"].view(np.int32)[0] == 0
            zero.view(np.float16)[0] = np.nan
            buffers["input"].put(zero)
            assert run(rows=1)["best"].view(np.int32)[0] == -1
        print(op, rows, "CPU, guards, neighbour and solo pass", flush=True)
    finally:
        for room in buffers.values():
            room.free()


if __name__ == "__main__":
    lib, capture, pack = map(Path, sys.argv[1:4])
    device = Card(0)
    print(device.name)
    joined = sys.argv[4:] == ["--joined"]
    for op in (("state_mix", "experts_route") if joined else CHANGE):
        if joined and json.loads((capture/(op+".json")).read_text())["args"]["rows"] != 8:
            raise ValueError("joined negative controls need the eight-row capture")
        check(device, lib, capture/(op+".json"), pack/"rank0.hpk", sys.argv[4:] == ["--spoiled"], joined)
