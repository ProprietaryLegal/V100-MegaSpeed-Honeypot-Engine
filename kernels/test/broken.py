# SPDX-License-Identifier: Apache-2.0
"""Does the test see a broken kernel? Every fault in faults/<part>.json is built and tried by its test: each must fail there.

  broken.py MAKE_BROKEN PRESENT WORK [--card N] [PART ...]

MAKE_BROKEN is scripts/make_broken.py of the skill pli-volta-builder; WORK gets the broken libraries. A part is one of beside.py's, or edges
or order: those faults are for edges.py. Or it is round, shared, drafter or nano, for walk.py, walk_shared.py, walk_draft.py and walk_nano.py: then PRESENT is a folder with all of our own libraries.
Or words, Nano's head by codes: for head_sift.py.
Ends with 0 if every fault was caught, 1 if one was missed or could not be tried."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Where a part of the test has another name than its library.
LIBRARY = {"few": "multiply", "tall": "multiply", "order": "multiply", "rounds": "attention", "prompt": "attention", "edges": "attention", "shared": "round", "drafter": "round", "nano": "round", "words": "head"}
EDGES = {"edges": ("attention,far", "large"), "order": ("multiply", "small")}  # what edges.py is to look at
WALKS = {"round": ("walk.py", "--rows", "1,7"), "shared": ("walk_shared.py", "--rows", "1,7"),
         "drafter": ("walk_draft.py", "--chats", "1x8,2x4,3x5"), "nano": ("walk_nano.py", "--quick")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("make_broken")
    parser.add_argument("present")
    parser.add_argument("work", type=Path)
    parser.add_argument("parts", nargs="*")
    parser.add_argument("--card", default="0")
    said = parser.parse_args()
    here, bad = Path(__file__).parent, 0
    for part in said.parts or sorted(file.stem for file in (here / "faults").glob("*.json")):
        out = said.work.resolve() / part
        subprocess.run([sys.executable, "-B", said.make_broken, str(here / "faults" / f"{part}.json"), str(out)], check=True, stdout=subprocess.DEVNULL)
        for name, fault in json.loads((out / "broken.json").read_text()).items():
            library = out / name / f"libhoneypot_{LIBRARY.get(part, part)}.so"
            library.unlink(missing_ok=True)
            library.symlink_to(fault["library"])
            if part in EDGES:
                how = ["edges.py", str(library.parent), "--only", EDGES[part][0], "--size", EDGES[part][1]]
            elif part == "words":
                how = ["head_sift.py", str(library.parent)]
            elif part in WALKS:
                how = [WALKS[part][0], said.present, "--round", str(library.parent), *WALKS[part][1:]]
            else:
                how = ["beside.py", str(library.parent), said.present, "--only", part, "--quick"]
            test = subprocess.run([sys.executable, "-B", str(here / how[0]), *how[1:], "--card", said.card], capture_output=True, text=True)
            cases = [line[6:] for line in test.stdout.splitlines() if line.startswith("FAIL")]
            untried = test.returncode not in (0, 1) or "Traceback" in test.stderr
            if part in EDGES and "\nAssertionError: " in test.stderr:  # it ends at the first case that does not hold
                cases, untried = [" ".join(test.stderr.split("\nAssertionError: ")[1].split())], False
            if untried:
                verdict, more = "NOT TRIED", (test.stderr.strip().splitlines() or [f"it ended with {test.returncode}"])[-1]
            elif cases:
                verdict, more = "caught", f"{len(cases)} cases, first {cases[0][:120]}"
            else:
                verdict, more = "MISSED", ""
            bad += verdict != "caught"
            print(f"{verdict} {part} {name} ({fault['what']}): {more}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
