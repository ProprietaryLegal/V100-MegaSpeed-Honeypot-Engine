# SPDX-License-Identifier: Apache-2.0
"""Event timing of each invocation in a complete replay, including state transitions."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
import os
from statistics import median

from card import Card, Kind as Library

mode = os.environ.get("HONEYPOT_REPLAY", "single")
if mode not in ("single", "check", "v100"):
    raise ValueError("HONEYPOT_REPLAY must be single, check or v100")
timing = mode == "v100"
sequence: list[str] = []
samples: dict[tuple[str, int], list[float]] = defaultdict(list)
calls: dict[str, int] = defaultdict(int)
iteration = 0


def once(card: Card, label: str, launch: Callable[[],None]) -> None:
    if timing and "V100" not in card.name:
        raise RuntimeError("INCONCLUSIVE: event timing requires a V100")
    # A deliberate rejection launches nothing. Register only after success.
    if timing and iteration:
        elapsed = card.microseconds(launch,1)
        calls[label] += 1
        samples[label,calls[label]].append(elapsed)
    else:
        launch()
    sequence.append(label)


class Kind(Library):
    def door(self, name: str, **fields: object) -> Callable[[],None]:
        launch = super().door(name, **fields)
        dimensions = " ".join(f"{k}={fields[k]}" for k in ("rows","groups","columns","inner","tile","ratio","rank") if k in fields)
        return lambda: once(self.card,name+" "+dimensions,launch)


def replay(name: str, test: Callable[[],None]) -> None:
    global iteration
    samples.clear()
    warmup: list[str] = []
    for iteration in range(1 if mode == "single" else 4):
        calls.clear()
        sequence.clear()
        test()
        if not iteration:
            warmup = sequence.copy()
        elif sequence != warmup:
            raise RuntimeError(f"INCONCLUSIVE: changed launch order in {name}")
    if not warmup:
        raise RuntimeError(f"INCONCLUSIVE: no launches in {name}")
    if mode == "check":
        print(f"Rehearsed {name} four times, {len(warmup)} launches each, no timing")
    if timing and len(samples) != len(warmup):
        raise RuntimeError(f"INCONCLUSIVE: missing events in {name}")
    for (label,index),values in samples.items():
        if len(values) != 3:
            raise RuntimeError(f"INCONCLUSIVE: inconsistent launches for {label}")
        print(f"MEASURED {name} {label} occurrence={index} {median(values):.2f} us n=3")
    iteration = 0
