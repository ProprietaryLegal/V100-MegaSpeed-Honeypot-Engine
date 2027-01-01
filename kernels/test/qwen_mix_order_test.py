# SPDX-License-Identifier: Apache-2.0
"""Verify and time mixer with changed reduction order (FP64 error beside baseline, wide exact, prefix-invariant 33..4096)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_mix_test  # noqa: E402

if __name__ == "__main__":
    sys.argv.append("--allow-order")
    qwen_mix_test.main()
