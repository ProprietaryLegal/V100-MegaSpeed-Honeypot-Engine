# SPDX-License-Identifier: Apache-2.0
"""Compile one deliberate mathematical error per Qwen door in a private tree."""
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory

DAMAGE = {
    "state/expand": ("= value;", "= -value;"),
    "state/mix": ("(.25f * value)", "(.5f * value)"),
    "state/inject": ("+= f(a.gains)", "-= f(a.gains)"),
    "state/lexical": ("+ silu(c)", "- silu(c)"),
    "state/delta": ("y[i] * inv", "-y[i] * inv"),
    "attention/indexed": ("v * scale * sigmoid(gate)", "v * scale"),
    "multiply/half_rows": ("__float2half_rn(s)", "__float2half_rn(-s)"),
    "experts/route": ("scale / total", "scale"),
    "experts/skinny": ("silu(x) * up", "x * up"),
    "experts/shared": ("+ gain * y", "- gain * y"),
    "head/greedy_half": ("a.first + words[0]", "a.first + words[0] + 1"),
}


JOINED = {
    "state/mix": [("value += f(a.gains)", "value -= f(a.gains)")],
    "experts/route": [("ints(a.perm)[slot] = slot;", "ints(a.perm)[slot] = slot ^ 1;")],
    "links/qwen": [
        ("__float_as_uint(sum);", "__float_as_uint(float(__float2half_rn(sum)));"),
        ("= unsigned(got[k]);\n      } else", "= unsigned(got[k]) ^ 1u;\n      } else"),
        ("score > high", "float(__float2half_rn(score)) > float(__float2half_rn(high))"),
    ],
}


def run(out, joined):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"kernels"
        copytree(Path(__file__).resolve().parents[3]/"kernels", folder)
        damage = JOINED if joined else {name: [pair] for name, pair in DAMAGE.items()}
        for path, edits in damage.items():
            file = folder/(path+".cu")
            text = file.read_text()
            for old, new in edits:
                assert text.count(old) == 1, path
                text = text.replace(old, new)
            file.write_text(text)
        for kind in sorted({d.split("/")[0] for d in damage}):
            subprocess.run([folder/"build.sh", out, "compute_70", kind], check=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2:] == ["--joined"])
