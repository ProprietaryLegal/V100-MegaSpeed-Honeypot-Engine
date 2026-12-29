# SPDX-License-Identifier: Apache-2.0
"""Public prompts and text sizing from PLI Labs f6cc9fe."""
import sysconfig
import time
from pathlib import Path
from stream import Server
ASK = {"prose": "Write a calm short story of several long paragraphs about a lighthouse keeper who repairs an old radio. Do not use lists.",
       "law": "Explain at length, in full paragraphs, how a contract is formed, what consideration is, and when a promise binds without it.",
       "code": "Write a complete Python module with a class for an interval tree: insert, delete, overlap search, iteration, and unit tests for each.",
       "reasoning": "A tank has two inlets and one outlet. The first inlet fills it in 6 hours, the second in 4, the outlet empties it in 9. All open at noon with the tank a third full; at 13:00 the second inlet is shut for 40 minutes. When is the tank full? Think step by step and check the result in a second way."}

PASSAGE = """The ferry to Harrow Point left at ten past six, and Ines Calloway was the only passenger who did not look back at the town. She had packed the survey maps in an oilcloth roll, the brass level in a wool sock, and the letter from the harbour board in the inside pocket of a coat that had belonged to someone taller. The mate, whose name was Dunmore, asked her twice whether she knew that the pier at the other end had been condemned in March. She said that she did, and that this was the reason for the trip.

Halfway across, the wind went round to the north-east and the engine dropped to a lower note. Dunmore counted the swells aloud, in sevens, as his grandmother had taught him; Ines wrote the numbers down in the margin of the third map without knowing why. By the time the lamp on the point came up out of the haze, green over white, she had filled the margin on both sides, and there were forty-nine numbers in all."""


class Text:
    """Public text of a wanted length: the sources of Python's own standard library. Every piece begins elsewhere and with a line of its own,
    so that no server has the beginning of it in its cache, not from an earlier call either. How long a piece is says the server itself: source
    code is of very uneven density, and an average would miss by half."""

    def __init__(self, server: Server, start: int | None = None) -> None:
        """`start`: where in the library the first piece begins. Then the texts are the same for every server, and only a fresh one has none of them in its cache."""
        folder = Path(sysconfig.get_path("stdlib"))
        files = sorted(p for p in folder.rglob("*.py") if not {"site-packages", "dist-packages", "test"}.intersection(p.parts))
        self.all = "\n".join(p.read_text(errors="replace") for p in files)
        self.server, self.next, self.fixed = server, start or 0, start is not None
        self.targets: list[int] = []

    def piece(self, tokens: int, beside: str = "", answer: int = 0) -> str:
        """At most so many tokens, and no more than 1 % fewer. Shorter where `beside`, the rest of the request, and the answer would not fit into
        the server's longest chat. The text is counted alone: in the request it has other words around it, so its tokens are not in store there."""
        around, longest = self.server.count(beside)
        tokens = min(tokens, longest - around - answer - 64)   # 64: what the server writes around a chat
        if tokens < 100:
            raise ValueError(f"a chat of this server holds {longest} tokens: no room for a text beside the question and the answer")
        self.targets.append(tokens)
        start = self.next
        head = f"# {start if self.fixed else time.time_ns()}\n"
        fits = lambda characters: self.server.count(head + self.all[start:start + characters])[0] <= tokens
        low, high = 0, 3 * tokens
        while fits(high):
            if start + high >= len(self.all):
                raise ValueError("standard library text exhausted, cannot reuse a passage")
            low, high = high, 2 * high
        while high - low > max(8, high // 100):
            middle = (low + high) // 2
            low, high = (middle, high) if fits(middle) else (low, middle)
        self.next = start + low + 7919
        return head + self.all[start:start + low]
