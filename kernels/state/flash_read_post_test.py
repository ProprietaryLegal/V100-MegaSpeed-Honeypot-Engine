# SPDX-License-Identifier: Apache-2.0
"""flash_read_post_test.py LIBS DATA [--spoil] [--times].

The four destinations are local. Compare both ways of posting to the
recorded rows. Only a four-card run can measure the cost of peer traffic.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experts/test"))
from product_pairs import pairs  # noqa: E402
from six import Card, Kind, Room, same  # noqa: E402
from streams import span  # noqa: E402


def check(card: Card, state: Kind, attn: Kind, data: dict[str, np.ndarray], n: int) -> None:
    keep = []

    def room(values: np.ndarray) -> Room:
        slot = Room(card, np.ascontiguousarray(values))
        keep.append(slot)
        return slot

    def rows(values: np.ndarray) -> np.ndarray:
        return np.resize(values, (n, *values.shape[1:]))

    def blank() -> Room:
        return room(np.full((n, 5120), np.nan, np.float16))

    args = dict(rows=n, matrix=room(span(data)), wide=room(rows(data["mixed"])),
                dots=room(np.zeros((n, 20, 24), np.float32)), squares=room(np.zeros((n, 20), np.float32)))
    state.door("flash_read_fold", **args)()
    pre = [room(rows(data["collapse"])) for _ in range(2)]
    mix = [room(np.full((n, 20), np.nan, np.float32)) for _ in range(2)]
    outputs = [{f"dst{i}": blank() for i in range(4)} for _ in range(2)]
    hidden = blank()
    collapse = state.door("flash_read_mix", **args, pre=pre[0], mix=mix[0], hidden=hidden)
    spread = attn.door("latent_prompt_spread", length=hidden.bytes, input=hidden, **outputs[0])

    def separate() -> None:
        collapse()
        spread()

    separate()
    card.wait()
    answer = rows(data["x"])
    for dest in outputs[0].values():
        same("broadcast", dest.get(), answer)
    post = state.door("flash_read_post", **args, pre=pre[1], mix=mix[1], **outputs[1])
    post()
    card.wait()
    transport = np.concatenate((data["after_post"], data["after_comb"].reshape(6, 16)), 1)
    for i in range(2):
        same("pre", pre[i].get(), rows(data["pre"]))
        same("transport", mix[i].get(), rows(transport))
    for name, dest in outputs[1].items():
        actual = dest.get()
        if "--spoil" in sys.argv and name == "dst3":
            actual.view(np.uint16)[-1, -1] ^= 1
        same(f"posted {name}", actual, answer)
    print(n, "all four copies, pre and transport match the capture")
    if "--times" in sys.argv and n == 1023:
        pairs(card, "mix and four local copies", separate, post, 4)
    for slot in keep:
        slot.free()


if __name__ == "__main__":
    card = Card(0)
    state, attn = (Kind(card, Path(sys.argv[1]), kind) for kind in ("state", "attention"))
    files = sorted(Path(sys.argv[2]).glob("half*.npz"))
    assert files, "no half-layer captures"
    for path in files:
        print(path.stem)
        with np.load(path) as capture:
            for n in (2, 7, 256, 1023):
                check(card, state, attn, dict(capture), n)
