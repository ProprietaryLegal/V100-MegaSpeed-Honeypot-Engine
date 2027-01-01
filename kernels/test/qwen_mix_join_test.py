# SPDX-License-Identifier: Apache-2.0
"""Verify bitwise-EXACT equivalence and 12-pair ABAB timing of mixer against join_base (1736cb6f on 978ad787)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_mix_test  # noqa: E402

if __name__ == "__main__":
    sys.argv.extend(["--ref", "join_base"])
    qwen_mix_test.main()
