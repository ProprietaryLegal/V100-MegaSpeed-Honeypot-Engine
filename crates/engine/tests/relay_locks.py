#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two real Linux locks. Contention on one must leave the other available."""
import fcntl
import tempfile
from pathlib import Path
from relay_boards import try_both
from relay import require


def check(root: Path) -> None:
    one, two = root / "one.lock", root / "two.lock"
    now = fcntl.LOCK_EX | fcntl.LOCK_NB
    with one.open("a") as first, two.open("a") as second:
        for busy, waiting, free in [(one, first, two), (two, second, one)]:
            with busy.open("a") as owner, free.open("a") as other:
                fcntl.flock(owner, now)
                require(try_both(first, second) is waiting, f"wrong wait for {busy.name}")
                fcntl.flock(other, now)
        require(try_both(first, second) is None, "could not acquire the free pair")
        for held in [one, two]:
            with held.open("a") as probe:
                try:
                    fcntl.flock(probe, now)
                except BlockingIOError:
                    continue
                raise AssertionError(f"missing {held.name}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as where:
        check(Path(where))
    print("both contention orders leave the free board available")
