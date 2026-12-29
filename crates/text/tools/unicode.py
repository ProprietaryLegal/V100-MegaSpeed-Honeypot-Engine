# SPDX-License-Identifier: Apache-2.0
"""Generate class changes from UnicodeData, via the UCD used by the reference."""
from pathlib import Path
import unicodedata2 as ucd

assert ucd.unidata_version == "16.0.0"


def classify(code):
    kind = ucd.category(chr(code))
    if kind in ("Lu", "Lt"):
        return 1
    if kind == "Ll":
        return 2
    if kind in ("Lo", "Lm"):
        return 3
    if kind[0] == "M":
        return 4
    if kind[0] == "N":
        return 5
    if kind[0] in "PS":
        return 6
    return 0


def table(name, kind, rows):
    yield "#[rustfmt::skip]"
    yield f"pub(super) static {name}: [{kind}; {len(rows)}] = ["
    for i in range(0, len(rows), 12):
        yield "    " + ", ".join(map(str, rows[i:i + 12])) + ","
    yield "];"


def generate():
    yield "// SPDX-License-Identifier: Apache-2.0"
    yield "// From Unicode 16.0.0. Run crates/text/tools/unicode.py to rebuild."
    yield from table("ASCII", "u8", list(map(classify, range(128))))
    ranges = []
    last = None
    for code in range(128, 0x110000):
        value = classify(code)
        if last != value:
            ranges.append((code << 3) | value)
            last = value
    yield from table("RANGES", "u32", ranges)


(Path(__file__).resolve().parents[1] / "src/classes.rs").write_text("\n".join(generate()) + "\n")
