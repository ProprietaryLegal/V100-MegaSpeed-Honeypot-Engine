# SPDX-License-Identifier: Apache-2.0
"""Supply separately altered libraries and DIR/damage/broken.json for damage.json.
The generator is not included. Each fault must cause an actual wrong answer."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

# Which test must see a fault, with what arguments behind the libraries and the pack, and what it must say.
SEEN: dict[str, tuple[str, list[str], str]] = {
    "deal": ("rows.py", ["129"], "shard 0 self_attn.o 129: "),
    "push": ("rounds.py", [], " times the error allowed"),
    "mail": ("rounds.py", [], " bad bytes"),
    "bit": ("rounds.py", [], " bad bytes"),
    "sandwich": ("rounds.py", [], " times as far off as it may be"),
    "before": ("blocks.py", [], " times as far off as it may be"),
    "again": ("blocks.py", [], "outlet"),
    "best": ("features.py", [], "best: "),
    "tiles": ("features.py", ["--tiles-first"], "tiles: "),
    "scores": ("features.py", [], "scores: "),
    "table": ("features.py", [], "table: "),
    "place": ("drafts.py", [], " bad bytes"),
    "warm": ("drafts.py", [], " bad bytes"),
    "sure": ("drafts.py", [], " bad bytes"),
}


def main(folder: Path, pack: Path) -> None:
    tests = Path(__file__).resolve().parent
    faults = json.loads((folder / "damage/broken.json").read_text())
    if set(faults) != {"sum", *SEEN}:
        raise ValueError("need every changed library")
    for name, fault in faults.items():
        path = Path(fault["library"])
        if name == "sum":
            command, expected = [str(folder / "sums"), str(path), "quick"], "FAIL different bits"
        else:
            for kind in ("links", "multiply", "norm", "draft"):
                library = f"libhoneypot_{kind}.so"
                link = path.parent / library
                source = path if kind == "links" else folder / library
                if not link.exists():
                    link.symlink_to(source)
                if not link.samefile(source):
                    raise ValueError(f"unexpected library {link}")
            script, more, expected = SEEN[name]
            command = [sys.executable, "-B", str(tests / script), str(path.parent), str(pack), *more]
        run = subprocess.run(command, text=True, capture_output=True)
        if run.returncode != 1 or expected not in run.stderr:
            raise RuntimeError(f"{name} did not give the expected error ({run.returncode}): {run.stderr[-600:]}")
        print(f"caught {name}: {run.stderr.strip().splitlines()[-1]}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
