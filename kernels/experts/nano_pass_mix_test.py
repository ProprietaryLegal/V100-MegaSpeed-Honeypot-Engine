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
from nano_between_test import HALF, SINGLE, WIDE, Pack


def same_bits(actual: np.ndarray, expected: np.ndarray) -> bool:
    return (actual.shape == expected.shape and actual.dtype == expected.dtype
            and expected.size > 0 and np.isfinite(expected).all()
            and np.array_equal(actual.view(np.uint8), expected.view(np.uint8)))


def product_samples(planes: dict[str, np.ndarray], ids: np.ndarray, x: np.ndarray, parts: np.ndarray) -> None:
    """Decode E2M1 and UE8M0 directly. Sample one real choice for each occupied tile height."""
    values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], WIDE)

    def matrix(expert: int, stage: str, width: int) -> np.ndarray:
        packed = planes["w" + stage][expert]
        codes = np.stack((packed & 15, packed >> 4), axis=1).reshape(-1, 32)
        factors = planes["s" + stage][expert].astype(np.int32)
        assert (factors < 255).all(), "invalid UE8M0 scale"
        signed = np.where(codes < 8, 1, -1) * values[codes & 7]
        return np.ldexp(signed, factors[:, None] - 127).reshape(-1, width)

    selected: dict[int, int] = {}
    counts = np.bincount(ids.ravel(), minlength=512)
    for expert in np.flatnonzero(counts):
        height = (min(int(counts[expert]), 48) + 7) // 8
        selected.setdefault(height, int(expert))
    assert selected
    errors = []
    for expert in selected.values():
        row, choice = np.argwhere(ids == expert)[0]
        first = matrix(expert, "1", 768) @ x[row].astype(WIDE)
        activated = 16 * np.tanh(np.maximum(first, 0) / 16)
        truth = matrix(expert, "2", 1024) @ (activated ** 2)
        delta = np.abs(parts[row, choice].astype(WIDE) - truth)
        scale = np.linalg.norm(truth)
        assert scale > 0
        errors.append(np.linalg.norm(delta) / scale)
        assert errors[-1] < .005 and delta.max() < .01 * np.abs(truth).max(), (expert, row, errors[-1], delta.max())
    print(f"{len(ids)} rows, {len(errors)} expert products against FP64, largest relative error {max(errors):.3g}", flush=True)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("--recorded", type=Path, required=True)
    ask.add_argument("--pack", type=Path, required=True)
    ask.add_argument("--kernels", type=Path, required=True)
    ask.add_argument("--block", type=int, default=8, help="8, 24 or 32")
    ask.add_argument("--rows", type=int, nargs="+", default=[4096, 3718, 1229, 1228, 1024, 984, 100, 65])
    ask.add_argument("--source", type=int, default=0, choices=range(4), help="rank supplying weights and recorded rows")
    ask.add_argument("--rank", type=int, nargs="+", choices=range(4), default=[0, 1, 2, 3])
    ask.add_argument("--bench", type=int, default=0)
    ask.add_argument("--checkpoint", action="store_true", help="compare to a saved prompt followed by the ordinary last page")
    ask.add_argument("--before", type=Path, help="take the doors to compare with from these libraries")
    a = ask.parse_args()
    card = Card(0)
    experts = Kind(card, a.kernels, "experts")
    before, state = Kind(card, a.before or a.kernels, "experts"), Kind(card, a.before or a.kernels, "state")
    pack = Pack(a.pack, a.source)
    index, mixer, feed = pack.blocks[a.block]
    assert (mixer, feed) == ("M", "E")
    name, folder = f"layers.{index}.", a.recorded / f"recorded/n4096-c0-r{a.source}"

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
        weights = {key: pack.experts(name + "experts.0." + long) for key, long in (("w1", "w1.weight"), ("s1", "w1.weight_scale"), ("w2", "w2.weight"), ("s2", "w2.weight_scale"))}
        planes = {key: store(w) for key, w in weights.items()}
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
            prefix = (rows - 1) // 16 * 16 if a.checkpoint else rows
            assert prefix > 64
            start = 8 if a.checkpoint else 0
            banked = store(np.array([[0, prefix, 0, 16 * start + int(a.checkpoint)]], np.int32))
            work = dict(conv=store(np.zeros((rows, 4224), HALF)), gated=store(np.zeros((rows, 6, 64), SINGLE)), wy=store(np.zeros(((rows + 15) // 16, 6, 18178), HALF)))
            empty = np.full((rows, 10, 1024), np.nan, HALF)
            mid, chosen = store(empty), dict(ids=store(ids[:rows]), gains=store(gains[:rows]))
            def results() -> np.ndarray:
                return mid.get().ravel()[:rows * 10 * 768].reshape(rows, 10, 768)
            old_tail, old_states, old_mixed, old_sums = store(tail), store(states), store(np.zeros((rows, 6, 64), HALF)), store(np.zeros((rows, 768), HALF))
            state.door("nano_read", rows=prefix, slots=1, banked=banked, projected=projected, tail=old_tail, state=old_states, output=old_mixed, **w, **work)()
            if a.checkpoint:
                # A separate short pass begins in the next bank, including wrap to zero.
                last = store(np.array([[0, rows - prefix, 0, 16 * ((start + 1) % 9)]], np.int32))
                state.door("gdp", rows=rows - prefix, heads=6, groups=1, slots=1, banked=last,
                           projected=projected.at + 2 * prefix * 4632, output=old_mixed.at + 2 * prefix * 384,
                           tail=old_tail, state=old_states, conv=work["conv"], gated=work["gated"], **w)()
            before.door("nano_read", rows=rows, x=latent, mid=mid, output=old_sums, **chosen, **planes)()
            card.wait()
            expected = results()
            assert np.isfinite(expected).all(), "missing reference product"
            product_samples(weights, ids[:rows], latent.get(), expected)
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
                    if routes:
                        mid.put(empty)
                    run()
                    card.wait()
                    mine = slice(first, first + own)
                    if recurs:
                        got = mixed.get()
                        assert same_bits(got[:own, rank].reshape(own, 6, 64), old_mixed.get()[mine]), "other heads"
                        assert np.isnan(np.delete(got, rank, axis=1)).all() and np.isnan(got[own:]).all(), "a place of another card was written"
                        assert same_bits(new_states.get(), old_states.get()) and same_bits(new_tail.get(), old_tail.get()), "another state"
                    if routes:
                        assert same_bits(results(), expected), "other expert products"
                        got = shares.get()
                        assert same_bits(got[rank, :own], old_sums.get()[mine]), "other sums"
                        assert np.isnan(np.delete(got, rank, axis=0)).all() and np.isnan(got[rank, own:]).all(), "a place of another card was written"
                    said = f"{rows} rows, source {a.source}, card {rank}, {parts}: the same bits"
                    if a.bench:
                        said += ", " + " ".join(f"{card.microseconds(run, a.bench):.0f}" for _ in range(3)) + f" us, {a.bench} launches in a row"
                    print(said, flush=True)


if __name__ == "__main__":
    main()
