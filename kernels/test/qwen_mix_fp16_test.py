# SPDX-License-Identifier: Apache-2.0
"""Verify and time Step 4B (FP16 normalized rows in Blend + tiles::multiply) with FP64 error beside baseline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_mix_test  # noqa: E402

if __name__ == "__main__":
    sys.argv.append("--allow-fp16")
    qwen_mix_test.main()
