# SPDX-License-Identifier: Apache-2.0
"""seed_stamp_bench.py LIB_DIR [--times]

Checks and V100 alternating-lap CUDA-graph timer for `state_seed_stamp` vs `base` (`state_seed` + `draft_spark_stamp`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kernels" / "test"))
from card import Card, Kind, Room  # noqa: E402
from compare import assert_same_bytes, open_base, time_pair  # noqa: E402

H = 5120
V = 129280


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: seed_stamp_bench.py LIB_DIR [--times]")
    lib_dir = Path(sys.argv[1]).resolve()
    do_times = "--times" in sys.argv[2:]
    base_dir = (lib_dir.parents[1] / "base" / lib_dir.name).resolve()
    assert base_dir.is_dir() and base_dir != lib_dir

    card = Card(0)
    print(f"GPU: {card.name} | lib={lib_dir} | base={base_dir}", flush=True)
    ours = Kind(card, lib_dir, "state")
    base_state = open_base(card, base_dir, "state", ours.forms)
    base_draft = open_base(card, base_dir, "draft", Kind(card, lib_dir, "draft").forms)
    rng = np.random.default_rng(2032)

    rooms: list[Room] = []
    mk = lambda arr: (rooms.append(Room(card, arr)), rooms[-1])[1]  # noqa: E731
    try:
        # Allocate full [129280, 5120] u16 embedding table (~1.32 GB) — fill active rows.
        table_np = np.zeros((V, H), np.uint16)
        sample_ids = [0, 7, 4242, 99999, 128799, 129279]
        for idx in sample_ids:
            vals = (rng.standard_normal(H) * 0.5).astype(np.float32)
            table_np[idx] = (vals.view(np.uint32) >> 16).astype(np.uint16)
        table_r = mk(table_np)

        for rows, first in ((5, 12345), (5, 0), (5, 105615), (6, 1048569), (1, 99999)):
            ids_r = mk(np.array(sample_ids[:rows], np.int32))
            meta_r = mk(np.array([1, first, 0, 0, 0, 0, 0, rows], np.int32))
            wide_o, wide_b = mk(np.zeros((rows, 4, H), np.float32)), mk(np.zeros((rows, 4, H), np.float32))
            pre_o, pre_b = mk(np.zeros((rows, 4), np.float32)), mk(np.zeros((rows, 4), np.float32))
            mix_o, mix_b = mk(np.zeros((rows, 20), np.float32)), mk(np.zeros((rows, 20), np.float32))
            kept_o, kept_b = mk(np.full(1, -1, np.int32)), mk(np.full(1, -1, np.int32))
            pos_o, pos_b = mk(np.full(rows, 99, np.uint64)), mk(np.full(rows, 99, np.uint64))
            ang_o, ang_b = mk(np.full((rows, 64), 3.0, np.float32)), mk(np.full((rows, 64), 3.0, np.float32))
            clr_o, clr_b = mk(np.full(4162, 7, np.int32)), mk(np.full(4162, 7, np.int32))

            base_state.door("seed", rows=rows, ids=ids_r, table=table_r, wide=wide_b, pre=pre_b, mix=mix_b)()
            base_draft.door("spark_stamp", rows=rows, meta=meta_r, following=None,
                            kept=kept_b, positions=pos_b, angles=ang_b, clear=clr_b)()
            ours.door("seed_stamp", rows=rows, ids=ids_r, table=table_r, meta=meta_r,
                      wide=wide_o, pre=pre_o, mix=mix_o, kept=kept_o, positions=pos_o, angles=ang_o, clear=clr_o)()
            card.wait()
            tag = f"seed_stamp rows={rows} first={first}"
            for name, go, gb in (
                ("wide", wide_o, wide_b), ("pre", pre_o, pre_b), ("mix", mix_o, mix_b),
                ("kept", kept_o, kept_b), ("positions", pos_o, pos_b), ("angles", ang_o, ang_b), ("clear", clr_o, clr_b),
            ):
                assert_same_bytes(f"{tag} {name}", go.get(), gb.get())

        print("PASS  state_seed_stamp: bit-for-bit == base state_seed+draft_spark_stamp (rows=1..6)", flush=True)

        if do_times:
            n_layers = 12
            rows = 5
            ids_r = mk(np.array([4242, 128799, 128799, 128799, 128799], np.int32))
            meta_r = mk(np.array([1, 50000, 0, 0, 0, 0, 0, rows], np.int32))
            wides = [mk(np.zeros((rows, 4, H), np.float32)) for _ in range(n_layers)]
            pre_r = mk(np.zeros((rows, 4), np.float32))
            mix_r = mk(np.zeros((rows, 20), np.float32))
            kept_r = mk(np.zeros(1, np.int32))
            pos_r = mk(np.zeros(rows, np.uint64))
            ang_r = mk(np.zeros((rows, 64), np.float32))
            clr_r = mk(np.zeros(4162, np.int32))
            old_c, new_c = [], []
            for i in range(n_layers):
                old_c.append(base_state.door("seed", rows=rows, ids=ids_r, table=table_r, wide=wides[i], pre=pre_r, mix=mix_r))
                old_c.append(base_draft.door("spark_stamp", rows=rows, meta=meta_r, following=None,
                                             kept=kept_r, positions=pos_r, angles=ang_r, clear=clr_r))
                new_c.append(ours.door("seed_stamp", rows=rows, ids=ids_r, table=table_r, meta=meta_r,
                                       wide=wides[i], pre=pre_r, mix=mix_r, kept=kept_r, positions=pos_r, angles=ang_r, clear=clr_r))
            time_pair(card, "state_seed+spark_stamp -> state_seed_stamp (12L)", old_c, new_c, n_layers, reps=40, laps=12)
    finally:
        for r in rooms:
            r.free()
    print("ALL HELD", flush=True)


if __name__ == "__main__":
    main()
