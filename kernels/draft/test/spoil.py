# SPDX-License-Identifier: Apache-2.0
"""Make a separate draft source tree for negative tests. Build it for the test GPU only."""
from pathlib import Path
import shutil
import sys

out = Path(sys.argv[1]).resolve()
clean = Path(__file__).resolve().parents[2]
broken = out / "spoiled/kernels"
shutil.copytree(clean, broken, ignore=shutil.ignore_patterns("test", "tests"))

# One defect per door. beside.py calls only the one under test from this build.
changes = {
    "context.cu": [
        ("first + ++taken", "first + taken++"),
        ("+ d.tap) * Row", "+ (4 - d.tap)) * Row"),
        ("= saved[i];", "= saved[i ^ 1];"),
        ("d.scale * Undone", "d.scale * (Undone * .5f)"),
    ],
    "block.cu": [
        ("row + 1 + row /", "row + 0 + row /"),
        ("value * d.scale", "value * d.scale * 2.f"),
        ("256.f, past[c]", "128.f, past[c]"),
        ("tap < 2", "tap < 1"),
    ],
    "features.cu": [("__floats2half2_rn(x, y)", "__floats2half2_rn(y, x)")],
    "project.cu": [("__float2half_rn(sum)", "__float2half_rn(-sum)")],
    "silu.cuh": [("gate * 32.f", "gate * 16.f")],
    "window.cuh": [
        ("index_of(d.path, row)", "row"),
        ("d.q_norm : d.k_norm", "d.k_norm : d.q_norm"),
        ("x * scale : -INFINITY", "x * (scale * .5f) : -INFINITY"),
        ("sum / total", "sum / (2.f * total)"),
    ],
    "select.cu": [
        ("word >= live(d)", "word >= stride(d)"),
        ("[dest] = id;", "[dest] = id ^ 1;"),
        ("const float edge = warp_sum(sum) +", "const float edge = -warp_sum(sum) -"),
    ],
    "search.cuh": [("(first + depth - 1) * Candidates + previous", "(first + depth - 1) * Candidates + (previous ^ 1)")],
}
for file, edits in changes.items():
    path = broken / "draft" / file
    content = path.read_text()
    for real, wrong in edits:
        if content.count(real) != 1:
            raise ValueError(f"{file}: expected one occurrence of {real}")
        content = content.replace(real, wrong)
    path.write_text(content)
    print(file, len(edits), "defects")
