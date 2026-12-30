# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the picture judges. Run with python3 test_picture_checks.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING
import unittest

import ask_pictures as ask

if TYPE_CHECKING:
    from pictures_whole import Scored


class Door(unittest.TestCase):
    def test_usage_does_not_end_a_stream(self) -> None:
        # Tail of the planets request over the two APIs. A connection
        # closed after usage has lost the last event, even with HTTP 200.
        for api, usage, end in (
            ("openai", b'data: {"choices":[],"usage":{"prompt_tokens":483,"completion_tokens":4,"total_tokens":487}}', b"data: [DONE]"),
            ("anthropic", b'data: {"delta":{"stop_reason":"max_tokens","stop_sequence":null},"usage":{"output_tokens":4},"type":"message_delta"}',
             b'data: {"type":"message_stop"}'),
        ):
            with self.subTest(api=api):
                with self.assertRaisesRegex(ask.Refused, "before"):
                    list(ask.events(api, [usage]))
                self.assertEqual(list(ask.events(api, [usage, end])), [json.loads(usage[5:])])

    def test_follow_up_rewinds_one_step_from_the_shared_boundary(self) -> None:
        # Sections: 753 prompt tokens, three generated, then 771 in all.
        # Of the first 755 rows, 752 fill whole groups. Read the last group again.
        self.assertEqual(ask.went_on(ask.Reply(prompt=753, said=3), ask.Reply(prompt=771)), 736)


class Whole(unittest.TestCase):
    # The public capital and dots replies, 30 December 2026. Both matched
    # every choice of the reference. That is only eighteen positions.
    def setUp(self) -> None:
        self.rows: list[Scored] = [
            {"name": "capital", "kind": "text", "spoiled": False, "likeliest": [671, 6102, 294, 8760, 344, 11111, 16],
             "said": [671, 6102, 294, 8760, 344, 11111, 16], "margin": [0.0] * 7},
            {"name": "dots", "kind": "picture", "spoiled": False, "likeliest": [4246, 477, 223, 26, 4332, 39250, 295, 270, 8628, 16, 1],
             "said": [4246, 477, 223, 26, 4332, 39250, 295, 270, 8628, 16, 1], "margin": [0.0] * 11},
        ]

    def inconclusive(self, why: str) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
            result = subprocess.run([sys.executable, Path(__file__).with_name("pictures_whole.py"), "--compare", path],
                                    capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("INCONCLUSIVE", result.stderr)
        self.assertIn(why, result.stderr)
        self.assertNotIn("PASS", result.stdout)

    def test_only_two_replies(self) -> None:
        self.inconclusive("five answers")

    def test_repeated_replies_do_not_make_a_set(self) -> None:
        self.rows *= 60
        self.inconclusive("duplicate")

    def test_unscored_last_word(self) -> None:
        self.rows[1]["likeliest"].pop()
        self.inconclusive("dots")


if __name__ == "__main__":
    unittest.main()
