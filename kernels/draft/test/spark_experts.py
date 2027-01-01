# SPDX-License-Identifier: Apache-2.0
"""spark_experts.py OURS OLD DATA [--times]: the expert half of a layer of DeepSeek's drafter and what stands between two halves, beside the twelve-card
build's own programs. Every byte must be equal, what goes into the mails too. The coefficients that a settle leaves are made by the router's launch or by
the attention's: both must make the reference's.

OURS holds libhoneypot_draft.so, OLD v41guess.so. DATA: 40.six.open and fifteen experts.40.<e> (crates/pack/examples/planes.rs),
layer29.npz and half5.npz (kernels/experts/test/six_inputs.py, streams_inputs.py). --times: old and new by turns, only on a V100."""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parents[2] / "test"), str(Path(__file__).parents[2] / "experts" / "test")]
from card import Card, Kind, Room  # noqa: E402
from six import HALF, WORD, good, laps, pointers, same  # noqa: E402
from streams import span  # noqa: E402

HIDDEN, INNER, ROWS, ROUTES, EXPERTS = 5120, 576, 5, 15, 128
FLOAT, BYTE = np.float32, np.uint8
EMPTY, EPOCHS, SLOT = 0x7F7F7F7F, 80, ROWS * HIDDEN  # words: a card's part of a mail; the reference's begins with a count for each block


def main() -> None:
    ours, stock, data = map(Path, sys.argv[1:4])
    card = Card(0)
    print(card.name)
    draft, old = Kind(card, ours, "draft"), C.CDLL(str(stock / "v41guess.so"))
    room = lambda a: Room(card, np.ascontiguousarray(a))  # noqa: E731
    blank = lambda *shape, kind=HALF: room(np.full(shape, 77, kind))  # noqa: E731

    # The router and the shared expert's first matrices have a test of their own (spark.py); here they say who goes where.
    raw, at, arrays = np.fromfile(data / "40.six.open", BYTE), 0, []
    for size in (INNER * HIDDEN, INNER * HIDDEN // 1024, INNER * HIDDEN, INNER * HIDDEN // 1024, EXPERTS * HIDDEN * 4, EXPERTS * 4, HIDDEN * INNER, HIDDEN * INNER // 1024):
        at = (at + 255) // 256 * 256
        arrays.append(room(raw[at : at + size]))
        at += size
    assert at == raw.size
    gate, gate_scale, up, up_scale, router, bias, third, third_scale = arrays
    x = room(np.load(data / "layer29.npz")["hidden"][:ROWS])
    both, right_both = blank(20, 2 * INNER), blank(20, 2 * INNER)
    probs, perm, ids, off = blank(ROWS, 3, kind=FLOAT), blank(ROUTES, kind=WORD), blank(ROUTES, kind=WORD), blank(16, kind=WORD)
    alone = {"late": 0, "sums": None, "half": None, "pre": None, "mix": None}
    opening = dict(gate=gate, gate_scale=gate_scale, up=up, up_scale=up_scale, input=x, router=router, bias=bias, both=both.at + ROUTES * 2 * INNER * 2, logits=blank(ROWS, EXPERTS, kind=FLOAT),
                   probs=probs, perm=perm, ids=ids, off=off, count=room(np.zeros(1, WORD)))
    draft.door("spark_open", **opening, **alone)()
    card.wait()
    chosen = int((np.diff(off.get()) > 0).sum())
    assert 5 <= chosen <= 15 and (np.diff(off.get()) > 1).any(), "no expert has two rows"

    # Fifteen experts of the layer stand for the ones that were chosen.
    cut = np.cumsum([0, 2 * INNER * HIDDEN // 2, 2 * INNER * HIDDEN // 32, HIDDEN * INNER // 2, HIDDEN * INNER // 32])
    bank = [np.fromfile(f, BYTE) for f in sorted(data.glob("experts.40.*"))[:ROUTES]]
    assert len(bank) == ROUTES and all(b.size == cut[-1] for b in bank), "fifteen experts are needed"
    up_codes, up_scales, down_codes, down_scales = (np.stack([b[cut[i] : cut[i + 1]] for b in bank]) for i in range(4))
    ids.put(np.arange(ROUTES, dtype=WORD))

    def moved(scales: np.ndarray) -> tuple[Room, Room]:
        """The reference shifts an expert's scales into FP16's range and keeps the shift as a factor."""
        shift = np.maximum(113 - scales.min(1).astype(int), -1)
        assert (scales.max(1) + shift <= 142).all() and scales.min() >= 99 and scales.max() <= 128
        return room((scales + shift[:, None]).astype(BYTE)), room(2.0 ** -shift.astype(FLOAT))

    a, b, c, d = map(room, (up_codes, up_scales, down_codes, down_scales))
    right_both.put(both.get())
    old_up = pointers(a, *moved(up_scales), x, right_both, perm, ids, off)
    ours_up = draft.door("spark_up", experts=ROUTES, input=x, codes=a, scales=b, perm=perm, ids=ids, off=off, output=both)
    good(old.old_guess_up(old_up, card.queue)), ours_up()
    card.wait()
    assert np.isfinite(both.get()).all() and np.ptp(both.get()[:ROUTES]) > 0.01, "the old program says nothing"
    same("gate and up of fifteen routes", both.get(), right_both.get())
    out, right = blank(20, HIDDEN), blank(20, HIDDEN)

    class Down(C.Structure):
        _fields_ = [(n, C.c_void_p) for n in ("both", "weight", "perm", "ids", "off", "code", "scale", "factor", "shared", "shared_scale", "out")]

    old_down = Down(*(r.at for r in (both, probs, perm, ids, off, c, *moved(down_scales), third, third_scale, right)))
    ours_down = draft.door("spark_down", experts=ROUTES, both=both, probs=probs, perm=perm, ids=ids, off=off, codes=c, scales=d, shared=third, shared_scale=third_scale, output=out)
    usual = both.get()
    for times in (300 / np.abs(usual).max(), 1):  # large ones first: both activations have an end
        both.put((usual * times).astype(HALF))
        good(old.old_guess_down(C.byref(old_down), card.queue)), ours_down()
        card.wait()
        assert np.isfinite(right.get()).all() and np.ptp(right.get()[:ROUTES]) > 0.01 and np.ptp(right.get()[ROUTES:]) > 0.01, "the old program says nothing"
        same("down of twenty rows", out.get(), right.get())
    print(f"PASS  {chosen} experts for fifteen routes, and the shared one")

    class Settle(C.Structure):
        _fields_ = [("box", C.c_void_p * 4)] + [(n, C.c_void_p) for n in ("x", "shared", "before", "residual", "post", "comb", "pre", "fn", "scale", "base", "norm", "hidden", "out",
                                                                          "pre_next", "post_next", "comb_next", "sums", "arrived")] + [("rank", C.c_int)]

    h = dict(np.load(data / "half5.npz"))
    half, fn, scale, base, norm = map(room, (span(h), h["fn"], h["scale"], h["base"], h["norm"].astype(FLOAT)))
    rng = np.random.default_rng(5)
    # Parts whose order shows: two cards that cancel and two of a 65,000th of them, and the same among a guess's three routes and the shared expert.
    parts = np.stack([rng.normal(0, 1, (20, HIDDEN)) * k for k in (100, 100 / 65536, 1, 100 / 65536)])
    parts[:, 1:ROUTES:3] /= 65536
    parts[:, 2:ROUTES:3] = -parts[:, 0:ROUTES:3]
    parts[:, ROUTES:] /= 65536
    parts[2] = -parts[0]
    parts = parts.astype(HALF)
    joined = np.concatenate([h["post"][:ROWS], h["comb"][:ROWS].reshape(ROWS, 16)], 1)

    def content(which: str, rank: int, epoch: int, experts: bool, own: bool) -> np.ndarray:
        """Card `rank`'s mail when the others have written; an empty one of another card."""
        counts = EPOCHS if which == "old" else 0
        words = np.full(counts + 8 * SLOT, EMPTY, np.uint32)
        words[:counts] = epoch
        if own:
            slots = words[counts:].reshape(2, 4, -1)[epoch]
            for r in range(4):
                if r != rank:
                    write(which, slots[r], parts[r], experts)
        return words

    def write(which: str, slot: np.ndarray, part: np.ndarray, experts: bool) -> None:
        if experts:  # FP32: a guess's three routes in their order, then the shared expert
            one = part.astype(FLOAT)
            slot[:] = np.stack([((one[3 * g] + one[3 * g + 1]) + one[3 * g + 2]) + one[ROUTES + g] for g in range(ROWS)]).view(np.uint32).reshape(-1)
        elif which == "old":  # halves: a block's 128 columns take the first half of its place
            slot.reshape(ROWS, 40, 128)[:, :, :64] = part[:ROWS].reshape(ROWS, 40, 128).view(np.uint32)
        else:
            slot[: SLOT // 2] = part[:ROWS].reshape(-1).view(np.uint32)

    # An attention on matrices of zeros: here only its block more counts.
    zeros = lambda *shape, kind=BYTE: room(np.zeros(shape, kind))  # noqa: E731
    matrices = {"qa": (40, 320), "kv": (16, 320), "qb": (256, 80), "oa0": (32, 256), "oa1": (32, 256), "ob": (160, 128)}
    attending = {name: zeros(*shape, 32, 16) for name, shape in matrices.items()} | {f"{name}_scale": room(np.full((n, k // 2), 127, BYTE)) for name, (n, k) in matrices.items()}
    attending |= dict(block=256, pages=1, input=x, qnorm=zeros(1280, kind=FLOAT), knorm=zeros(512, kind=FLOAT), positions=room(np.arange(300, 305, dtype=np.uint64)), slots=room(np.arange(5, dtype=np.uint64)),
                      angles=zeros(5, 64, kind=FLOAT), cache=zeros(1, 256, 512, kind=HALF), table=zeros(4096, kind=WORD), sink=zeros(16, kind=FLOAT), low=zeros(5, 1280, kind=HALF), raw=zeros(5, 512, kind=HALF),
                      keys=zeros(5, 512, kind=HALF), query=zeros(5, 8192, kind=HALF), seen=zeros(5, 8192, kind=HALF), mid=zeros(5, 2048, kind=HALF), turn=zeros(5, 64, kind=FLOAT),
                      scores=zeros(5, 16, 4, 160, kind=FLOAT), arrived=zeros(1, kind=np.uint32), output=zeros(5, HIDDEN, kind=HALF))

    def run(which: str, rank: int, epoch: int, experts: bool, last: bool) -> dict[str, np.ndarray]:
        boxes = [room(content(which, rank, epoch, experts, r == rank)) for r in range(4)]
        own = room(parts[rank] if experts else parts[rank][:ROWS])
        wide, hidden, flat = room(h["residual"][:ROWS]), blank(ROWS, HIDDEN), blank(ROWS, HIDDEN, kind=FLOAT)
        pre, rooms = room(h["collapse"][:ROWS]), [own, wide, hidden, flat, *boxes]
        say = {}
        if which == "old":
            post, comb, sums, arrived = room(h["post"][:ROWS]), room(h["comb"][:ROWS]), room(np.zeros((80, 136), FLOAT)), room(np.zeros(1, np.uint32))
            rest = [wide, wide, post, comb, pre, *([None] * 3 if last else [fn, scale, base]), norm, flat, hidden, pre, post, comb, sums, arrived]
            args = [own.at, own.at + ROUTES * HIDDEN * 2 if experts else None, *(r.at if r else None for r in rest)]
            good(old.old_guess_settle(C.byref(Settle((C.c_void_p * 4)(*(b.at for b in boxes)), *args, rank)), card.queue))
            card.wait()
            strips = sums.get()  # of 64 columns: the products row by row, the streams' squares, the next input's squares
            say["products"], say["squares"] = strips[:, :120].reshape(80, ROWS, 24).transpose(1, 0, 2), np.stack([strips[:, 120:125], strips[:, 128:133]], -1).transpose(1, 0, 2)
            say["mix"] = np.concatenate([post.get(), comb.get().reshape(ROWS, 16)], 1)
            rooms += [post, comb, sums, arrived]
        else:
            mix, sums = room(joined), room(np.zeros((ROWS, 80, 32), FLOAT))
            told, status = room(np.full((50, 64), epoch << 31, np.uint32)), room(np.zeros(256, BYTE))
            draft.door("spark_settle", rank=rank, status=status, **{f"box{i}": b for i, b in enumerate(boxes)}, part=None if experts else own, routes=own if experts else None,
                       next=None if last else half, wide=wide, mix=mix, pre=pre, hidden=None if last else hidden, flat=flat if last else None, sums=None if last else sums, told=told)()
            if not last:
                other = room(h["collapse"][:ROWS]), room(joined)
                left = {"late": ROWS, "sums": sums, "half": half}
                draft.door("spark_open", **opening, **left, pre=pre, mix=mix)()
                draft.door("spark_attend", **attending, **left, pre=other[0], mix=other[1])()
                card.wait()
                for name, a, b in zip(("pre", "mix"), (pre, mix), other):
                    same(f"card {rank}, {name} from the router's launch and from the attention's", a.get(), b.get())
                rooms += other
            card.wait()
            words, between = np.split(told.get(), [8], 1)
            assert (words >> 31 == epoch ^ 1).all() and (between == epoch << 31).all(), "the squares' signs are not those of this launch"
            assert not status.get().any(), "it reports a fault"
            say["products"], say["squares"] = sums.get()[..., :24], np.stack([sums.get()[..., 24], (words & 0x7FFFFFFF).reshape(ROWS, 80).view(FLOAT)], -1)
            say["mix"] = mix.get()
            rooms += [mix, sums, told, status]
        card.wait()
        say |= {n: r.get() for n, r in (("wide", wide), ("hidden", hidden), ("flat", flat), ("pre", pre))}
        say["boxes"] = np.stack([b.get() for b in boxes])
        for r in (*rooms, pre):
            r.free()
        return say

    cases = 0
    for rank in range(4):
        for epoch, experts, last in ((0, False, False), (1, False, False), (0, True, False), (1, True, True)):
            want, got = run("old", rank, epoch, experts, last), run("new", rank, epoch, experts, last)
            said = want["flat" if last else "hidden"]
            assert np.isfinite(said).all() and np.ptp(said) > 0.01, "the old program says nothing"
            for name in want:
                if name == "boxes" or (last and name in ("products", "squares")):
                    continue
                same(f"card {rank}, {'experts' if experts else 'attention'}{', the last' if last else ''}, {name}", got[name], np.ascontiguousarray(want[name]))
            mails = np.full((4, 2, 4, SLOT), EMPTY, np.uint32)  # this card's part stands in the other three; its own mail is empty again
            for r in range(4):
                if r != rank:
                    write("new", mails[r, epoch, rank], parts[rank], experts)
            same(f"card {rank}, the mails", got["boxes"], mails)
            old_mails = mails * 0 + EMPTY
            for r in range(4):
                if r != rank:
                    write("old", old_mails[r, epoch, rank], parts[rank], experts)
            same(f"card {rank}, the reference's mails", want["boxes"][:, EPOCHS:].reshape(old_mails.shape).copy(), old_mails)
            cases += 1
    print(f"PASS  {cases} exchanges on four cards")
    if "--times" in sys.argv:
        laps(card, "up", lambda: good(old.old_guess_up(old_up, card.queue)), ours_up)
        laps(card, "down", lambda: good(old.old_guess_down(C.byref(old_down), card.queue)), ours_down)
        own, wide, hidden = room(parts[0]), room(h["residual"][:ROWS]), blank(ROWS, HIDDEN)
        mix, post, comb, pre = room(joined), room(h["post"][:ROWS]), room(h["comb"][:ROWS]), room(h["collapse"][:ROWS])
        sums, arrived, told, status = room(np.zeros((80, 136), FLOAT)), room(np.zeros(1, np.uint32)), room(np.zeros((50, 64), np.uint32)), room(np.zeros(256, BYTE))
        for experts in (True, False):
            sides = {}
            for which in ("old", "new"):
                boxes, ready, counts = [room(content(which, 0, 0, experts, False)) for _ in range(4)], content(which, 0, 0, experts, True), EPOCHS if which == "old" else 0
                full = ready[counts:].reshape(2, -1)
                full[1] = full[0]
                sides[which] = boxes, room(ready), counts * 4

            def refill(which: str) -> None:  # the words only: what says which bank comes turns with the launches
                boxes, ready, at = sides[which]
                card("cuMemcpyDtoDAsync_v2", C.c_uint64(boxes[0].at + at), C.c_uint64(ready.at + at), C.c_size_t(ready.bytes - at), card.queue)

            args = [own.at, own.at + ROUTES * HIDDEN * 2 if experts else None, *(r.at for r in (wide, wide, post, comb, pre, fn, scale, base, norm)), None, *(r.at for r in (hidden, pre, post, comb, sums, arrived))]
            was = Settle((C.c_void_p * 4)(*(b.at for b in sides["old"][0])), *args, 0)
            now = draft.door("spark_settle", rank=0, status=status, **{f"box{i}": b for i, b in enumerate(sides["new"][0])}, part=None if experts else own, routes=own if experts else None, next=half, wide=wide,
                             mix=mix, pre=pre, hidden=hidden, flat=None, sums=room(np.zeros((ROWS, 80, 32), FLOAT)), told=told)
            alone_ = [min(card.microseconds(lambda: refill(which), 40) for _ in range(5)) for which in sides]
            laps(card, f"settle after the {'experts' if experts else 'attention'}, with {alone_[0]:.2f} and {alone_[1]:.2f} us that fill the mail",
                 lambda: (refill("old"), good(old.old_guess_settle(C.byref(was), card.queue))), lambda: (refill("new"), now()))
        assert not status.get().any(), "it reports a fault"
    print("ALL HELD")


if __name__ == "__main__":
    main()
