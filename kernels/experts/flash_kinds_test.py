# SPDX-License-Identifier: Apache-2.0
"""flash_kinds_test.py LIBS DATA MAKER [--spoil words|kinds|bias] [--against LIBS --times]: a picture's rows choose their experts with a bias of their own.

DATA holds layer<N>.npz, a served round's rows and its router (test/six_inputs.py); MAKER is the folder of the published model, whose `bias_vl` of the same layer is the pictures' bias. What
is right comes from the scores in double precision: the six highest of score + bias, each row with the bias of its kind, and their weights from the scores alone. Both doors that read a prompt
are asked, with the kinds of rows in five patterns and without any. --spoil gives the doors something wrong, and the test has to fail. --against LIBS --times: a prompt of words beside another
build's library, by turns, only on a V100."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "test"))
from six import Card, Kind, Room, same  # noqa: E402
from product_pairs import pairs  # noqa: E402

EXPERTS, PICKS, HIDDEN = 384, 6, 5120
NEAR = 5e-5  # what sums of 5,120 products in single precision may move a weight; a weight that took the bias along is off by a hundred times as much, which is looked at below
SPOIL = sys.argv[sys.argv.index("--spoil") + 1] if "--spoil" in sys.argv else None


def weight(maker: Path, name: str) -> np.ndarray:
    """A weight in single precision as the maker's file has it."""
    with open(maker / json.loads((maker / "model.safetensors.index.json").read_text())["weight_map"][name], "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        entry = json.loads(file.read(length))[name]
        assert entry["dtype"] == "F32", entry
        begin, end = entry["data_offsets"]
        file.seek(8 + length + begin)
        return np.frombuffer(file.read(end - begin), np.float32).reshape(entry["shape"])


def patterns(rows: int) -> dict[str, np.ndarray]:
    some = np.random.default_rng(rows).integers(0, 2, rows, np.uint8)
    run = np.zeros(rows, np.uint8)
    run[rows // 3 : rows // 3 + max(rows // 4, 2)] = 1
    return {"words": np.zeros(rows, np.uint8), "a picture": np.ones(rows, np.uint8), "a picture among words": run, "by turns": np.arange(rows, dtype=np.uint8) % 2, "anyhow": some}


def check(card: Card, doors: Kind, data: dict[str, np.ndarray], pictures: np.ndarray, rows: int, before: Kind | None) -> int:
    rooms = []

    def make(values: np.ndarray) -> Room:
        rooms.append(Room(card, np.ascontiguousarray(values)))
        return rooms[-1]

    router = (data["gate"].view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    score = np.sqrt(np.logaddexp(0.0, data["hidden"].astype(np.float64) @ router.T))[np.arange(rows) % len(data["hidden"])]
    # Rows of the same hidden state are told apart by their kind alone.
    hidden, gate = make(np.resize(data["hidden"], (rows, HIDDEN))), make(data["gate"])
    words, own = make(data["bias"]), make(pictures if SPOIL != "bias" else np.roll(pictures, 1))
    part = (rows + 3) // 4
    logits = make(np.zeros((part, EXPERTS), np.float32))
    outputs = [make(np.full(rows * 12, -77, np.float32)) for _ in range(4)]
    gains, perm, ids, offsets = (make(np.full(n, -77, kind)) for n, kind in ((rows * PICKS, np.float32), (rows * PICKS, np.int32), (rows * PICKS, np.int32), (rows * PICKS + 1, np.int32)))

    def choose(library: Kind, **more: Room | None) -> None:
        for rank in range(4):
            library.door("flash_logits", rows=rows, rank=rank, hidden=hidden, router=gate, logits=logits)()
            library.door("flash_choose", rows=rows, rank=rank, bias=words, logits=logits, **{f"dst{i}": out for i, out in enumerate(outputs)}, **more)()

    differ = 0
    for name, kinds in [("no kinds", None), *patterns(rows).items()]:
        bias = np.where((kinds if kinds is not None else np.zeros(rows))[:, None] != 0, pictures.astype(np.float64), data["bias"].astype(np.float64))
        want = np.argsort(-(score + bias), axis=1, kind="stable")[:, :PICKS]
        plain = np.argsort(-(score + data["bias"]), axis=1, kind="stable")[:, :PICKS]
        differ += int((want != plain).any(1).sum())
        weights, biased = (1.5 * chosen / (chosen.sum(1, keepdims=True) + 1e-20) for chosen in (np.take_along_axis(values, want, 1) for values in (score, score + bias)))
        assert np.abs(biased - weights).max() > 100 * NEAR, "INCONCLUSIVE: a weight that took the bias along would not be seen"
        more = dict(kinds=None, picture_bias=None)
        if kinds is not None:
            told = kinds if SPOIL is None or SPOIL == "bias" else np.zeros_like(kinds) if SPOIL == "words" else np.roll(kinds, 1)
            more = dict(kinds=make(told), picture_bias=own)
        choose(doors, **more)
        doors.door("rank_slots", rows=rows, count=EXPERTS, picks=PICKS, hidden=hidden, router=gate, bias=words, gains=gains, perm=perm, ids=ids, offsets=offsets, **more)()
        card.wait()
        for out in outputs:
            got = out.get().reshape(2, rows, PICKS)
            same(f"{name}, {rows} rows: picks", got[1].view(np.int32), want.astype(np.int32))
            assert np.abs(got[0] - weights).max() < NEAR, (name, np.abs(got[0] - weights).max())
        # The other door lists the slots expert by expert: slot 6 r + k is row r's k-th pick.
        found, at, active = np.zeros(rows * PICKS, np.int32), offsets.get(), ids.get()
        count = int((active >= 0).sum())
        assert at[count] == rows * PICKS and (np.diff(active[:count]) > 0).all()
        found[perm.get()] = np.repeat(active[:count], np.diff(at[: count + 1]))
        same(f"{name}, {rows} rows: picks of rank_slots", found.reshape(rows, PICKS), want.astype(np.int32))
        assert np.abs(gains.get().reshape(rows, PICKS) - weights).max() < NEAR, (name, np.abs(gains.get().reshape(rows, PICKS) - weights).max())
    if before is not None:
        assert "V100" in card.name, "times only on a V100"
        launch = dict(rows=rows, rank=0, bias=words, logits=logits, **{f"dst{i}": out for i, out in enumerate(outputs)})
        none = dict(kinds=None, picture_bias=None)
        choose(doors, **none)
        pairs(card, f"choice for {rows} rows of words, before and now", before.door("flash_choose", **launch, **none), doors.door("flash_choose", **launch, **none), 40)
        told = dict(kinds=make(patterns(rows)["a picture among words"]), picture_bias=own)
        pairs(card, f"choice for {rows} rows, words and with a picture", doors.door("flash_choose", **launch, **none), doors.door("flash_choose", **launch, **told), 40)
    for room in rooms:
        room.free()
    return differ


def main() -> None:
    libraries, data, maker = map(Path, sys.argv[1:4])
    card = Card(0)
    print(card.name)
    doors = Kind(card, libraries, "experts")
    before = Kind(card, Path(sys.argv[sys.argv.index("--against") + 1]), "experts") if "--times" in sys.argv else None
    files = sorted(data.glob("layer*.npz"), key=lambda f: int(f.stem[5:]))
    assert files, "no data, no test"
    for file in files:
        pictures = weight(maker, f"layers.{file.stem[5:]}.ffn.gate.bias_vl")
        with np.load(file) as held:
            kept = {key: held[key] for key in ("hidden", "gate", "bias")}
        for rows in (7, 9, 130, 1023, 4092):
            differ = check(card, doors, kept, pictures, rows, before if rows == 4092 else None)
            assert differ, "INCONCLUSIVE: both biases choose the same experts for every row"
            print(f"{file.stem}, {rows} rows: right in every pattern; {differ} rows chose others than as words")
    if SPOIL:
        raise SystemExit(f"INCONCLUSIVE: nothing noticed that {SPOIL} were spoiled")


if __name__ == "__main__":
    main()
