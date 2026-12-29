# SPDX-License-Identifier: Apache-2.0
"""flash_read_test.py LIBS CUT_SO MADE [--pack PACK12 [--answers JSONL]] [--times] [--spoil] [--scatter].

Real layer 14 plane or both planes from the serving pack, independent E4M3 expansion and double precision gate.
With --answers, use token histories from a served run and half5.npz
beside the captured weights. Selection restarts at each answer. The
projection oracle is the installed product on those same rows.
One rank's dense product against the installed v41cut and four distinct
parts in the actual exchange layout. Only time the local work on one GPU.
"""
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from engram import e4m3  # noqa: E402
from six import Card, Kind, Room, good, same  # noqa: E402
from product_pairs import pairs  # noqa: E402


class Call(C.Structure):
    _fields_ = [(s, C.c_void_p) for s in ("x", "w", "out")] + [
        (s, C.c_int64) for s in ("ldx", "ldw", "ldo", "m", "n", "k", "groups")]


def planes(folder: Path, captured: np.ndarray) -> dict[int, np.ndarray]:
    path = folder / "rank0.hpk"
    with path.open("rb") as f:
        head = f.read(24)
        assert len(head) == 24 and head[:8] == b"HONEYPK\0"
        size = int.from_bytes(head[12:16], "little")
        data = json.loads(f.read(size))
    assert (data["cards"], data["rank"]) == (12, 0)
    base = (24 + size + 2097151) // 2097152 * 2097152
    assert path.stat().st_size == base + data["data_bytes"]
    result = {}
    for layer in (1, 14):
        item, = [t for t in data["tensors"] if t["name"] == f"{layer}.six.engram"]
        result[layer] = np.fromfile(path, np.uint8, item["bytes"], offset=base + item["offset"])
        assert result[layer].size == item["bytes"]
    same("packed layer 14", result[14], captured)
    return result


def served_features(pack: Path, layer: int, answers: Path, count: int) -> np.ndarray:
    """Take count tokens, padding the start of each answer as a new history."""
    # The two public table layouts and history multipliers in deepseek/src/host.rs.
    sizes = [
        [
            16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189, 16000207, 16000211, 16000253, 16000277,
            16000289, 16000307, 16000321, 16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        ],
        [
            16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667, 16000669, 16000693, 16000697, 16000711,
            16000729, 16000759, 16000769, 16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
        ],
    ]
    factors = [
        [76632096046245, 4839876093313, 35959672319349, 73987337458391],
        [67716810739261, 51510806800915, 30921347202721, 82619226485591],
    ]
    index = (1, 14).index(layer)
    vocab = np.fromfile(pack / "token-map.bin", "<u4")
    windows = []
    with answers.open() as lines:
        for line in lines:
            text = json.loads(line)["words"]
            if not text:
                continue
            windows.append(np.lib.stride_tricks.sliding_window_view([2, 2, 2, *text], 4))
    keys = np.concatenate(windows)[:count]
    assert keys.shape == (count, 4) and keys.min() >= 0 and keys.max() < vocab.size
    assert 129264 not in keys
    hashed = np.bitwise_xor.accumulate(vocab[keys[:, ::-1]].astype(np.uint64) *
                                      np.array(factors[index], np.uint64), axis=1)
    widths = np.array(sizes[index], np.uint64)
    slots = np.repeat(hashed[:, 1:], 8, axis=1) % widths + widths.cumsum() - widths
    prefix = f"layers.{layer}.engram.embed."
    columns = {}
    for shard in (47, 48):
        path = pack / "engram" / f"model-{shard:05}-of-00048.safetensors"
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            directory = json.loads(f.read(length))
        for key, width in (("weight", 256), ("scale", 8)):
            if prefix+key not in directory:
                continue
            entry = directory[prefix+key]
            assert key not in columns and entry["shape"] == [sum(sizes[index]), width]
            start, end = entry["data_offsets"]
            assert end - start == sum(sizes[index]) * width
            table = np.memmap(path, np.uint8, mode="r", offset=8+length+start, shape=tuple(entry["shape"]))
            columns[key] = table[slots]
    return np.concatenate([columns["weight"], columns["scale"]], axis=2)


def check(card, state, attn, cut, raw: np.ndarray, n: int, source: tuple[np.ndarray, np.ndarray] | None = None):
    keep = []

    def room(v):
        block = Room(card, np.ascontiguousarray(v))
        keep.append(block)
        return block

    def blank(*dims):
        return room(np.zeros(dims, np.float16))

    width, cols = 6144, 6400
    end = np.cumsum([0, cols * 3072, cols * 768, cols * 768, 4 * 4 * 5120])
    assert raw.size == end[-1]
    lo, high, scale, weight = (room(raw[a:b]) for a, b in zip(end, end[1:]))
    w = raw[end[3]:].view(np.float32).reshape(4, 5120)
    if source is None:
        rng = np.random.default_rng(14)
        codes = rng.integers(0, 256, (n, 24, 256), np.uint8)
        codes[(codes & 127) == 127] = 1
        scales = rng.integers(108, 124, (n, 24, 8), np.uint8)
        h = rng.standard_normal((n, 4, 5120), dtype=np.float32)
    else:
        features_in, residual = source
        codes, scales = features_in[:n, :, :256], features_in[:n, :, 256:]
        h = np.resize(residual, (n, 4, 5120))
    features, table = room(np.concatenate([codes, scales], 2)), blank(n, width)
    rows = state.door("flash_read_rows", rows=n, features=features, output=table)
    matrix, want, got = blank(width, cols), blank(n, cols), blank(n, cols)
    rows()
    attn.door("latent_prompt5", width=width, columns=cols, parts=1,
              codes0=lo, high0=high, scale0=scale, codes1=None, high1=None, scale1=None, output=matrix)()
    arg = Call(table.at, matrix.at, want.at, width, cols, cols, n, cols, width, 1)
    def stock():
        good(cut(C.byref(arg), 3, card.queue))

    product = attn.door("latent_prompt_product", rows=n, inner=width, columns=cols, groups=1,
                        input=table, matrix=matrix, output=got)
    stock()
    product()
    card.wait()
    def exact(a, b):
        return (e4m3(codes[a:b].astype(int)) *
                np.repeat(2.0 ** (scales[a:b].astype(float) - 127), 32, 2)).reshape(b-a, width)
    taken = table.get()
    for a in range(0, n, 64):
        b = min(n, a+64)
        same("expanded", taken[a:b], exact(a, b).astype(np.float16))
    first = want.get()
    assert np.isfinite(first).all() and np.ptp(first) > 0
    same("projection", got.get(), first)
    # The quarter boundaries cut across the second, third and fourth keys.
    parts = np.stack([np.roll(first, 33*i, axis=1) for i in range(4)])
    batches = room(parts)
    wide = room(h)
    gate = state.door("flash_read_gate", rows=n, vectors=batches, weight=weight, wide=wide)
    gate()
    card.wait()
    actual = wide.get()
    if "--scatter" in sys.argv and n >= 8:
        # Use four disjoint row ranges, each containing all four column
        # stripes. The whole-chunk gate above is an independent reference.
        count = (n + 3) // 4
        lengths = [len(first[r*count:(r+1)*count]) for r in range(4)]
        boxes = [room(np.full((4, count, cols), np.nan, np.float16)) for _ in range(4)]
        for sender in range(4):
            post = {f"dst{i}": box.at + sender*lengths[i]*cols*2 for i, box in enumerate(boxes)}
            attn.door("latent_prompt_scatter", rows=n, input=batches.at + sender*n*cols*2, **post)()
        card.wait()
        wide.put(h)
        for rank, box in enumerate(boxes):
            front = rank * count
            size = lengths[rank]
            storage = box.get().reshape(-1, cols)
            assert np.isnan(storage[4*size:]).all()
            if not size:
                continue
            landed = storage[:4*size].reshape(4, size, cols)
            if "--spoil-scatter" in sys.argv and rank == 3:
                landed.view(np.uint16)[-1, -1, -1] ^= 1
            same("posted owner rows", landed, parts[:, front:front+count])
            state.door("flash_read_gate", rows=size, vectors=box, weight=weight,
                       wide=wide.at + front * 4 * 5120 * 4)()
        card.wait()
        same("owner gate", wide.get(), actual)
        print(n, "four owner slices and gates equal")
    if "--spoil" in sys.argv:
        actual[-1, 3, 5119] += 1.
    for a in range(0, n, 64):
        b = min(n, a+64)
        vec = parts[:, a:b].transpose(1, 0, 2).reshape(-1, 5, 5120).astype(float)
        x, k = h[a:b].astype(float), vec[:, :4]
        def rms(v):
            return np.sqrt((v*v).mean(-1, keepdims=True) + 1e-20)
        score = (x*w*k).sum(-1, keepdims=True) / rms(x) / rms(k) / np.sqrt(5120)
        ref = x + vec[:, 4:] / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(abs(score), 1e-6)), score)))
        error = np.max(np.abs(actual[a:b]-ref)) / np.max(np.abs(ref))
        assert error < 2e-6, error
    print(n, "table and projection equal, gate within 2e-6")
    if "--times" in sys.argv:
        assert "V100" in card.name
        pairs(card, f"Engram {n}", stock, product, 2)
        print("us for table and gate", card.microseconds(rows, 6), card.microseconds(gate, 6))
    for block in keep:
        block.free()


if __name__ == "__main__":
    if "--answers" in sys.argv and "--pack" not in sys.argv:
        raise SystemExit("--answers needs the token map and both tables in --pack")
    card = Card(0)
    state, attn = (Kind(card, Path(sys.argv[1]), k) for k in ("state", "attention"))
    cut = C.CDLL(sys.argv[2]).cut_launch
    raw = np.fromfile(Path(sys.argv[3]) / "14.six.engram", np.uint8)
    layers = planes(Path(sys.argv[sys.argv.index("--pack")+1]), raw) if "--pack" in sys.argv else {14: raw}
    for layer, values in layers.items():
        print("Engram layer", layer)
        source = None
        if "--answers" in sys.argv:
            histories = Path(sys.argv[sys.argv.index("--answers")+1])
            pack = Path(sys.argv[sys.argv.index("--pack")+1])
            with np.load(Path(sys.argv[3]) / "half5.npz") as samples:
                residual = samples["residual"]
            assert residual.shape[1:] == (4, 5120) and residual.dtype == np.float32
            source = served_features(pack, layer, histories, 4092), residual
            print("4092 positions from served answers")
        for count in ((7, 8, 9, 10, 28, 43, 128, 3623, 4092) if "--scatter" in sys.argv else (7, 4092)):
            check(card, state, attn, cut, values, count, source)
