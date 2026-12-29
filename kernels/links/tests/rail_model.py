# SPDX-License-Identifier: Apache-2.0
"""All queue interleavings of two writers between two prompt chunks.

A is parked at X. W and V overtake A on bank zero, each at its own place
there. X goes on to B before Y has taken either. While P writes, Y can
read A. The writers' return queues are separate. The final two orders
drain A and B. A departed chat has no later order.
"""
from collections import Counter
from typing import Literal

# Each tuple is a FIFO. A step is complete only after every lane's check.
queues = [
    "X.parkA X.sendW X.snapshotW X.sendV X.snapshotV X.readB X.parkB",
    "Y.takeW Y.sendW Y.snapshotW Y.takeV Y.sendV Y.snapshotV Y.readA Y.parkA Y.readB Y.parkB",
    "P.writeW P.replyWX P.replyWY P.writeV P.replyVX P.replyVY P.readA P.readB",
    "X.returnW X.returnV",
    "Y.returnW Y.returnV",
    "desk.W desk.V desk.A desk.B",
]
needs = {
    "X.returnW": "X.snapshotW P.replyWX",
    "Y.returnW": "Y.snapshotW P.replyWY",
    "X.returnV": "X.snapshotV P.replyVX",
    "Y.returnV": "Y.snapshotV P.replyVY",
    "desk.W": "X.returnW Y.returnW",
    "desk.V": "X.returnV Y.returnV",
    "desk.A": "P.readA",
    "desk.B": "P.readB",
}

# Producer, last reader, edge, bank. A and B are chunks 3 and 4. Bank 4 is the second place in bank zero.
banks = [
    ("X.parkA", "Y.readA", "XY", 1),
    ("X.sendW", "Y.takeW", "XY", 0),
    ("Y.sendW", "P.writeW", "YP", 0),
    ("X.sendV", "Y.takeV", "XY", 4),
    ("Y.sendV", "P.writeV", "YP", 4),
    ("X.parkB", "Y.readB", "XY", 2),
    ("Y.parkA", "P.readA", "YP", 1),
    ("Y.parkB", "P.readB", "YP", 2),
]


def walk(shared: bool, private: bool) -> Counter:
    dependencies = {name: set(req.split()) for name, req in needs.items()}
    for queue in queues:
        steps = queue.split()
        for i, step in enumerate(steps):
            dependencies.setdefault(step, set()).update(steps[max(0, i - 1):i])
    outgoing = {}
    for sender, receiver, edge, bank in banks:
        outgoing[sender] = (receiver, (edge, 0 if shared else bank))
        dependencies[receiver].add(sender)
    counts = Counter()
    todo = [frozenset()]
    seen = set()
    while todo:
        done = todo.pop()
        if done in seen:
            continue
        seen.add(done)
        live = [cell for send, (take, cell) in outgoing.items() if send in done and take not in done]
        assert len(set(live)) == len(live)
        if not private and "X.readB" in done and "X.returnV" not in done:
            counts["letter overwritten"] += 1
            continue
        if {"X.readB", "Y.readA", "P.writeV"} <= done and "P.replyVX" not in done:
            counts["three busy"] += 1
        if "X.readB" in done and "Y.takeW" not in done:
            counts["X ahead"] += 1
        if "desk.B" in done:
            assert not live and set(dependencies) <= done
            counts["drained"] += 1
            continue
        choices = {s for s, req in dependencies.items() if s not in done and req <= done
                   and (s not in outgoing or outgoing[s][1] not in live)}
        # Leave at any point after admission. The slot and the return
        # pocket stay live through the desk tick, even if no word escapes.
        for chat, issued in (("A", "X.parkA"), ("W", "X.sendW"), ("V", "X.sendV")):
            if issued in done and "desk." + chat not in done and "leave." + chat not in done:
                choices.add("leave." + chat)
        if not choices:
            counts["stuck"] += 1
        for action in choices:
            if action.startswith("desk.") and "leave." + action[-1] in done:
                counts["discard " + action[-1]] += 1
            todo.append(done | {action})
    counts["states"] = len(seen)
    return counts


Send = tuple[Literal["pack", "ready"], Literal["pack", "ready"]]
Take = tuple[Literal["read", "empty"], Literal["read", "empty"]]


def reuse(pieces: tuple[int, ...], send: Send, take: Take) -> Counter[str]:
    """Interleave one producer and its FIFO consumer through three live orders.

    A release makes the other side runnable. The value is the piece whose
    bytes are in the frame, independent of the flag and left there on Empty.
    """
    counts = Counter()
    end = 2 * len(pieces)
    todo: list[tuple[int, int, tuple[bool, ...], tuple[int | None, ...]]] = [(0, 0, (False, False), (None, None))]
    while todo:
        put, got, flags, values = todo.pop()
        if put == got == end:
            assert not any(flags)
            counts["drained"] += 1
            continue
        moved = False
        for sender, at, steps in ((True, put, send), (False, got, take)):
            if at == end:
                continue
            piece = pieces[at // 2]
            bank = piece % 2
            # Acquire Empty before the first send step, Ready before the first take step.
            if at % 2 == 0 and flags[bank] == sender:
                continue
            moved = True
            action = steps[at % 2]
            ready, data = list(flags), list(values)
            if action == "pack":
                data[bank] = piece
            elif action == "read":
                if data[bank] != piece:
                    counts["wrong piece"] += 1
                    continue
            else:
                assert action in ("ready", "empty")
                ready[bank] = action == "ready"
            todo.append((put + sender, got + (not sender), tuple(ready), tuple(data)))
        assert moved, (pieces, put, got)
    return counts


if __name__ == "__main__":
    # A part between rounds skips a piece number. Changing the initial
    # parity just renames both frames, so four sequences cover every case.
    send: Send = ("pack", "ready")
    take: Take = ("read", "empty")
    for gap in (1, 2):
        for next_gap in (1, 2):
            pieces = (1, 1 + gap, 1 + gap + next_gap)
            assert reuse(pieces, ("ready", "pack"), take)["wrong piece"]
            assert reuse(pieces, send, ("empty", "read"))["wrong piece"]
            runs = reuse(pieces, send, take)
            assert runs["drained"] and not runs["wrong piece"], (pieces, runs)
    print("three live rounds: all parity sequences drained, early Ready and Empty caught")
    assert walk(True, True)["stuck"], "one bank must block the overtaking writer"
    assert walk(False, False)["letter overwritten"], "must catch reply with a reused letter"
    good = walk(False, True)
    assert good["three busy"] and good["X ahead"] and all(good[f"discard {chat}"] for chat in "AVW")
    assert good["drained"] == 2**3 and not good["stuck"] and not good["letter overwritten"]
    print("shared bank blocked, shared letter overwritten. Separate banks and snapshots", dict(good))
