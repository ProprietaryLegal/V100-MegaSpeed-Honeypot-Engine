# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for comparing a candidate kernel library against build/base."""
from __future__ import annotations

import ctypes as C
import statistics
from collections.abc import Callable
from pathlib import Path

import numpy as np
from card import Card, Kind


def open_base(card: Card, folder: Path, name: str, forms: dict[str, type[C.Structure]]) -> Kind:
    """Open an unmodified baseline library reusing unchanged door structs from `forms`."""
    obj = Kind.__new__(Kind)
    obj.card, obj.name, obj.forms = card, name, forms
    obj.lib = C.CDLL(str(folder / f"libhoneypot_{name}.so"))
    obj.why = getattr(obj.lib, f"{name}_why")
    obj.why.restype = C.c_char_p
    obj.said(getattr(obj.lib, f"{name}_open")(card.queue))
    return obj


def assert_same_bytes(what: str, got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape and got.dtype == want.dtype, what
    bad = np.flatnonzero(got.reshape(-1).view(np.uint8) != want.reshape(-1).view(np.uint8))
    if len(bad):
        raise AssertionError(f"{what}: {len(bad)} of {got.nbytes} bytes differ, first at {bad[0]}")


def build_graph(card: Card, calls: list[Callable[[], None]]) -> tuple[C.c_void_p, C.c_void_p]:
    g, exec_g = C.c_void_p(), C.c_void_p()
    card("cuStreamBeginCapture_v2", card.queue, 0)
    for fn in calls:
        fn()
    card("cuStreamEndCapture", card.queue, C.byref(g))
    card("cuGraphInstantiateWithFlags", C.byref(exec_g), g, C.c_uint64(0))
    return g, exec_g


def time_pair(
    card: Card,
    label: str,
    old_calls: list[Callable[[], None]],
    new_calls: list[Callable[[], None]],
    n_layers: int,
    reps: int = 20,
    laps: int = 12,
    subtract_us: float = 0.0,
) -> tuple[float, float, float]:
    """Run two call lists as CUDA graphs in alternating laps and report median/spread/wins."""
    g0, e0 = build_graph(card, old_calls)
    g1, e1 = build_graph(card, new_calls)
    run0 = lambda: card("cuGraphLaunch", e0, card.queue)  # noqa: E731
    run1 = lambda: card("cuGraphLaunch", e1, card.queue)  # noqa: E731
    try:
        for _ in range(30):
            run0()
            run1()
        card.wait()
        t0, t1 = [], []
        for lap in range(laps):
            if lap % 2 == 0:
                a = card.microseconds(run0, reps) / n_layers - subtract_us
                b = card.microseconds(run1, reps) / n_layers - subtract_us
            else:
                b = card.microseconds(run1, reps) / n_layers - subtract_us
                a = card.microseconds(run0, reps) / n_layers - subtract_us
            t0.append(a)
            t1.append(b)
        gains = [a - b for a, b in zip(t0, t1)]
        med0, med1, spread0 = statistics.median(t0), statistics.median(t1), max(t0) - min(t0)
        print(
            f"TIME  {label}: {med0:.3f} -> {med1:.3f} us/layer, gain={statistics.median(gains):+.3f} us "
            f"(base_spread={spread0:.3f}, lap_gains={[round(g, 3) for g in gains]}, "
            f"all_win={all(g > 0 for g in gains)}, beats_spread={all(g > spread0 for g in gains)})",
            flush=True,
        )
        return med0, med1, spread0
    finally:
        card("cuGraphExecDestroy", e0)
        card("cuGraphDestroy", g0)
        card("cuGraphExecDestroy", e1)
        card("cuGraphDestroy", g1)
