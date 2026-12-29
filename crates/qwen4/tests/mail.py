# SPDX-License-Identifier: Apache-2.0
"""Check every rank against arithmetic, including a tie only in half."""
import ctypes as C
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"kernels"/"test"))
from card import Card, Kind, Room

spoiled = sys.argv[2:] == ["--spoiled"]
caught = set()
cards = [Card(0), Card(1)]
contexts = [C.c_void_p(), C.c_void_p()]
for i, c in enumerate(cards):
    c("cuDevicePrimaryCtxRetain", C.byref(contexts[i]), i)


def select(i):
    cards[i]("cuCtxSetCurrent", contexts[i])
    return cards[i]


most = 1940
width = 124160
states, mails, links = [], [], []
for i in range(2):
    c = select(i)
    c("cuCtxEnablePeerAccess", contexts[1-i], 0)
    links.append(Kind(c, Path(sys.argv[1]), "links"))
    states.append(Room(c, np.zeros(256, np.uint8)))
    mails.append(Room(c, np.zeros(most*(768+4096*2), np.uint8)))


def check(op, rows, field, wanted, inputs):
    calls, buffers = [], []
    for i in range(2):
        c = select(i)
        args = {k: Room(c, v) if isinstance(v, np.ndarray) else v for k, v in inputs(i).items()}
        buffers.append(args)
        calls.append(links[i].door("qwen_"+op, rank=i, cards=2, rows=rows, most=most, columns=1024,
                                   state=states[i], mail0=mails[0], mail1=mails[1], mail2=None, mail3=None, **args))
    for i in range(2):
        select(i)
        calls[i]()
    for i in range(2):
        select(i).wait()
        np.testing.assert_array_equal(states[i].get()[:16], 0)
        got = buffers[i][field].get().view(np.uint8)
        if spoiled:
            if not np.array_equal(got, wanted.view(np.uint8)):
                caught.add((op, i))
        else:
            np.testing.assert_array_equal(got, wanted.view(np.uint8))
        for v in buffers[i].values():
            if isinstance(v, Room):
                v.free()


for rows in (8, 1, 4, 8):
    # Cancellation leaves an exact nonzero residual that half summation loses.
    x = np.arange(rows*2048, dtype=np.float32)/np.float32(2**24) + 1
    def stripe(i):
        return dict(routed=x if i else np.full_like(x, -1),
                    gate=np.zeros((512, 2048), np.float16), up=np.zeros((512, 2048), np.float16))

    check("sum", rows, "routed", x-1, stripe)
    scores = np.arange(rows*width*2, dtype=np.uint32).astype(np.uint16)
    check("scores", rows, "output", scores,
          lambda i: dict(input=np.split(scores, 2)[i], width=width, output=np.zeros_like(scores)))
    winner = np.arange(rows, dtype=np.int32) % 2

    def choices(i):
        values = np.zeros((rows, width), np.float32)
        values[:, 0] = 1 + i*winner/2**23
        return dict(width=width, first=i*width, scores=values, local=np.full(rows, i*width, np.int32),
                    best=np.full(rows, -1, np.int32))

    check("best", rows, "best", winner*width, choices)
for i in range(2):
    select(i)
    mails[i].get()
if spoiled:
    np.testing.assert_equal(sorted(caught), sorted((op, i) for op in ("sum", "scores", "best") for i in range(2)))
    print("caught a half sum, flipped score bit and half winner on both ranks")
else:
    print("Both ranks exact for FP32 cancellation, half ties, true ties and every half bit pattern.", flush=True)
