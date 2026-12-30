# What an engine costs beside its cards

Two servers with the same model on the same cards differ in what their own program costs: how long the cards wait for it, how much processor and memory it takes, how soon it starts and ends, and how long its callers wait. These tools measure that from outside, so every server with the usual chat API is measured alike, on Linux, with Python alone.

| Command | What it tells | Needs |
|---|---|---|
| `python3 tools/engine/measure.py run URL --out FILE` | processor time (idle, 1, 4, 16 and 64 writers, a long read), first words of a short question beside a long read, of new questions and of short and long known conversations, 200 open lines, a slow reader, one who hangs up, five minutes of mixed load, memory | the server on this machine |
| `python3 tools/engine/measure.py start --out FILE --url URL [--cold PATH ...] -- COMMAND` | command to first answered word, signal to free cards | the same; `--cold` makes the system forget the weights first |
| `python3 tools/engine/rounds.py URL --out FILE` | what lies between two rounds of 1, 4 and 16 writers, words a round, the driver's calls, what the next turn of a known conversation costs before the first launch | root, `bpftrace` |
| `python3 tools/engine/rounds.py URL --out FILE --cards LINES` | the same by the cards' own clocks, a long read too | the server started with `cards.so` |
| `python3 tools/engine/measure.py table THEIRS OURS` | two records beside each other, and where the second is behind | |

`cards.so` is built from `cards.c` (its first lines say how) and loaded by CUDA itself: start the server with `CUDA_INJECTION64_PATH=/path/cards.so CARDS_OUT=/path/lines`. It costs a few microseconds a round, so take speeds from a server without it. On some cards the driver has no time for a recorded round as one piece; `rounds.py` then says so, and `CARDS_LAUNCHES=1` beside the other two has every launch of it looked at. A copy of less than 5 us is an order on its way and no work: a card that waits for its orders stands still.

`rounds.py` takes the return of a wait in the driver (`cuStreamSynchronize` and its like) for the moment in which a server knows that a card is through. This engine waits in no driver call: it looks at a number that the card writes into memory. For it say `--seen 'Round4done$'`.

Every server is asked the same questions about the same texts, so start it afresh for each record, or take other texts with `--texts`. Words a second hang on what is written: a text that repeats itself is guessed well. At temperature 0 (`--only 1@0`) every engine writes about the same text.

Measure both servers on the same cards, at the same power, one after the other, with nothing else on the machine, and give the same `--extra` to both. A figure that could not be had is printed as INCONCLUSIVE with its reason. `python3 test_engine.py` measures the measure: against a server that pauses for a known time and a program that says itself when it called.
