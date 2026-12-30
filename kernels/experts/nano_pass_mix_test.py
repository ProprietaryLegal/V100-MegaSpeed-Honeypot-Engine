# SPDX-License-Identifier: Apache-2.0
"""A long pass's recurrence and experts, whose numbers go straight to the rows' cards, against the doors that leave them where they are made: the same bits, for the rows of the card that one tests.
The rows, the experts chosen and their weights are recorded from a real prompt, the matrices are the pack's."""
from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "state"))
from card import Card, Kind, Room
from nano_between_test import HALF, SINGLE, Pack


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("--recorded", type=Path, required=True)
    ask.add_argument("--pack", type=Path, required=True)
    ask.add_argument("--kernels", type=Path, required=True)
    ask.add_argument("--block", type=int, default=8, help="8, 24 or 32")
    ask.add_argument("--rows", type=int, nargs="+", default=[4096, 3718, 984, 100])
    ask.add_argument("--rank", type=int, nargs="+", default=[0, 3])
    ask.add_argument("--bench", type=int, default=0)
    a = ask.parse_args()
    card = Card(0)
    experts, state = Kind(card, a.kernels, "experts"), Kind(card, a.kernels, "state")
    pack = Pack(a.pack)
    index, mixer, feed = pack.blocks[a.block]
    assert (mixer, feed) == ("M", "E")
    name, folder = f"layers.{index}.", a.recorded / "recorded/n4096-c0-r0"

    def recorded(what: str, kind: type, width: int) -> np.ndarray:
        return np.fromfile(folder / f"{a.block:02}-{what}.bin", kind).reshape(4096, width)

    with ExitStack() as stack:
        def store(array: np.ndarray) -> Room:
            room = Room(card, array)
            stack.callback(room.free)
            return room

        of = f"{name}attention."
        matrix = store(np.vstack([pack(f"{of}{x}.weight") for x in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")]))
        w = dict(taps=store(np.vstack([pack(f"{of}{x}_conv1d.weight") for x in "qkv"])), decay=store(pack(of + "decay.A_log")), bias=store(pack(of + "decay.dt_bias")), norm=store(pack(of + "o_norm.weight")))
        planes = {key: store(pack.experts(name + "experts.0." + long)) for key, long in (("w1", "w1.weight"), ("s1", "w1.weight_scale"), ("w2", "w2.weight"), ("s2", "w2.weight_scale"))}
        down = store(pack(name + "routed_expert_down_proj.weight"))
        x, routed = recorded("mix_in", HALF, 3072), recorded("moe_in", HALF, 3072)
        ids, gains = recorded("top_ids", np.int32, 10), recorded("top_weights", SINGLE, 10)
        rng = np.random.default_rng(5)
        tail, states = rng.standard_normal((1, 10, 3, 4224), SINGLE).astype(HALF), .1 * rng.standard_normal((1, 10, 6, 128, 64), SINGLE)
        for rows in a.rows:
            most = (rows + 3) // 4
            projected, latent = store(np.zeros((rows, 4632), HALF)), store(np.zeros((rows, 768), HALF))
            experts.door("nano_read_linear", rows=rows, columns=4632, input=store(x[:rows]), matrix=matrix, output=projected)()
            experts.door("nano_read_linear", rows=rows, columns=768, input=store(routed[:rows]), matrix=down, output=latent)()
            card.wait()
            banked = store(np.array([[0, rows, 0, 16 * 0]], np.int32))
            work = dict(conv=store(np.zeros((rows, 4224), HALF)), gated=store(np.zeros((rows, 6, 64), SINGLE)), wy=store(np.zeros(((rows + 15) // 16, 6, 18178), HALF)))
            mid, chosen = store(np.zeros((rows, 10, 1024), HALF)), dict(ids=store(ids[:rows]), gains=store(gains[:rows]))
            old_tail, old_states, old_mixed, old_sums = store(tail), store(states), store(np.zeros((rows, 6, 64), HALF)), store(np.zeros((rows, 768), HALF))
            state.door("nano_read", rows=rows, slots=1, banked=banked, projected=projected, tail=old_tail, state=old_states, output=old_mixed, **w, **work)()
            experts.door("nano_read", rows=rows, x=latent, mid=mid, output=old_sums, **chosen, **planes)()
            card.wait()
            for rank in a.rank:
                first, own = rank * (rows // 4) + min(rank, rows % 4), rows // 4 + (rank < rows % 4)
                for parts in ("both", "recurrence", "experts"):
                    new_tail, new_states = store(tail), store(states)
                    mixed, shares = store(np.full((most, 4, 384), np.nan, HALF)), store(np.full((4, most, 768), np.nan, HALF))
                    recurs, routes = parts != "experts", parts != "recurrence"
                    given = dict(banked=banked, projected=projected, tail=new_tail, state=new_states, **w, **work) if recurs else dict.fromkeys(("banked", "projected", "tail", "state", *w, *work))
                    given |= dict(x=latent, mid=mid, **chosen, **planes) if routes else dict.fromkeys(("x", "mid", *chosen, *planes))
                    given |= {f"mixed{k}": mixed if recurs and k == rank else None for k in range(4)} | {f"shares{k}": shares if routes and k == rank else None for k in range(4)}
                    run = experts.door("nano_pass_mix", rank=rank, cards=1, stride=16, box0=None, box1=None, box2=None, box3=None, rows=rows, slots=1, **given)
                    run()
                    card.wait()
                    mine = slice(first, first + own)
                    if recurs:
                        got = mixed.get()
                        assert (got[:own, rank].reshape(own, 6, 64) == old_mixed.get()[mine]).all(), "other heads"
                        assert np.isnan(np.delete(got, rank, axis=1)).all() and np.isnan(got[own:]).all(), "a place of another card was written"
                        assert (new_states.get() == old_states.get()).all() and (new_tail.get() == old_tail.get()).all(), "another state"
                    if routes:
                        got = shares.get()
                        assert (got[rank, :own] == old_sums.get()[mine]).all(), "other sums"
                        assert np.isnan(np.delete(got, rank, axis=0)).all() and np.isnan(got[rank, own:]).all(), "a place of another card was written"
                    said = f"{rows} rows, card {rank}, {parts}: the same bits"
                    if a.bench:
                        said += f", {min(card.microseconds(run, a.bench) for _ in range(3)):.0f} us"
                    print(said, flush=True)


if __name__ == "__main__":
    main()
