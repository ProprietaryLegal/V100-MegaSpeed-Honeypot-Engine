# SPDX-License-Identifier: Apache-2.0
"""Fit conditional candidate probabilities on half the Qwen4 prompts and judge the rest."""
import json
from pathlib import Path
import sys

import numpy as np

from guesses import Dice, noise


def questions(source):
    """Four public tasks and twenty public witness questions. Hold out whole prompts."""
    cases = [json.loads(line) for line in source.read_text().splitlines()]
    page = cases[1:9]
    witness = [q for q in cases[9:-2] if 80 <= q["most"] and len(q["prompt"]) < 1000]
    if len(page) != 8 or len(witness) < 20:
        raise ValueError("expected the public trial, page and witness from incoai_words.py")
    prompts = page + witness[:20]
    if len({tuple(q["prompt"]) for q in prompts}) != len(prompts):
        raise ValueError("duplicate public prompt")
    for i, q in enumerate(prompts):
        # Each half has both temperatures for the same four tasks.
        for t in [0, 1]:
            row = dict(q, most=min(q["most"], 200), name=f'{i}-{t}-{q["name"]}')
            row.pop("draw", None)
            if t:
                row["draw"] = dict(temperature=1., seed=7)
            print(json.dumps(row))

# Little endian fields from the private build. Draws stop at the first
# rejected guess. ids and edges are the next round's candidates.
ROUND = np.dtype([("chat", "<u4"), ("first", "<u4"), ("kept", "<u4"),
                  ("draws", "<u4", 8), ("ids", "<i4", (7, 16)), ("edges", "<f4", (7, 16, 16))])


def load(questions, answers, raw):
    cases, written = [[json.loads(line) for line in p.read_text().splitlines()] for p in (questions, answers)]
    rounds = np.fromfile(raw, dtype=ROUND)
    if not len(rounds) or raw.stat().st_size != rounds.nbytes or len(cases) != len(written):
        raise ValueError("incomplete recording")
    samples = []
    group_for_prompt = {}
    for chat, (q, a) in enumerate(zip(cases, written, strict=True), 1):
        if q["name"] != a["name"]:
            raise ValueError((chat, q["name"], a["name"]))
        group = int(q["name"].split("-")[0])
        if group_for_prompt.setdefault(tuple(q["prompt"]), group) != group:
            raise ValueError("a prompt appears in two groups")
        words, start = a["words"], len(q["prompt"])
        temperature = q.get("draw", {}).get("temperature", 0.)
        rows = rounds[rounds["chat"] == chat]
        offset = 0
        for r in rows:
            n = int(r["kept"])
            if not 1 <= n <= 8 or int(r["first"]) != start + offset:
                raise ValueError((chat, offset, r["first"], n))
            end = min(len(words), offset+n)
            if list(r["draws"][:end-offset]) != words[offset:end]:
                raise ValueError(("target answer mismatch", chat, offset))
            offset = end
            ids = r["ids"]
            if np.any(ids < 0) or np.any(ids >= 248077) or not np.isfinite(r["edges"]).all():
                raise ValueError("invalid candidates")
            prev = 0
            dice = Dice(temperature, q.get("draw", {}).get("seed", 0), start + offset - 1)
            for depth, word in enumerate(words[offset:offset+7]):
                scores = r["edges"][depth, prev].astype(float)
                draws = [temperature*noise(dice, depth, int(i)) for i in ids[depth]] if temperature else [0.]*16
                hit = np.flatnonzero(ids[depth] == word)
                prev = int(hit[0]) if len(hit) else 16
                samples.append((group, scores-scores.max(), draws, temperature, depth, prev))
                if prev == 16:
                    break
        if not words or offset != len(words):
            raise ValueError(("missing target draws", chat, offset, len(words)))
    if np.any(rounds["chat"] < 1) or np.any(rounds["chat"] > len(cases)):
        raise ValueError("unknown chat")
    print(f"{len(cases)} answers, {len(rounds)} rounds, {len(samples)} conditional draws")
    return tuple(np.asarray(column) for column in zip(*samples, strict=True))


def probabilities(theta, data):
    sharp, luck, tail, miss, warm, deeper = theta
    x, g, temperature, depth, y = data
    base = sharp*x
    mass = np.exp(base)
    total = mass.sum(axis=1)
    logsum = np.log(total)
    low = x.min(axis=1)
    none = (1-tail)*logsum + tail*sharp*low + miss + warm*temperature + deeper*depth
    z = np.column_stack((base + luck*g, none))
    z -= z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -logp[np.arange(len(y)), y].mean()
    p = np.exp(logp)
    residual = p.copy()
    residual[np.arange(len(y)), y] -= 1
    last = residual[:, 16]
    grad = np.array([((residual[:, :16]*x).sum(axis=1) + last*((1-tail)*(mass*x).sum(axis=1)/total + tail*low)).mean(),
                     (residual[:, :16]*g).sum(axis=1).mean(), (last*(sharp*low-logsum)).mean(), last.mean(),
                     (last*temperature).mean(), (last*depth).mean()])
    return loss, grad, p


def fit(data):
    # BFGS on mean negative log likelihood. Work in logs for positive coefficients.
    def coefficients(a):
        return np.concatenate((np.exp(a[:3]), a[3:]))

    def objective(a):
        t = coefficients(a)
        loss, grad, _ = probabilities(t, data)
        grad[:3] *= t[:3]
        return loss, grad

    a = np.zeros(6)
    loss, grad = objective(a)
    inv = np.eye(6)
    while np.linalg.norm(grad) > 1e-7:
        change = -inv @ grad
        after, slope = objective(a+change)
        while after > loss + .0001*(grad @ change):
            change *= .5
            if np.array_equal(a, a+change):
                raise ArithmeticError("line search did not descend")
            after, slope = objective(a+change)
        u = slope - grad
        scale = float(change@u)
        if scale <= 0:
            raise ArithmeticError("nonpositive curvature")
        left = np.eye(6) - np.outer(change, u)/scale
        inv = left @ inv @ left.T + np.outer(change, change)/scale
        loss, grad, a = after, slope, a+change
    if not np.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    return coefficients(a)


def judge(theta, data):
    x, _, temperature, depth, y = data
    loss, _, p = probabilities(theta, data)
    print("draws", len(y), "negative log likelihood", round(loss, 5))
    first = np.flatnonzero(depth == 0)
    chains = []
    for hit in (x.argmax(axis=1) == y, p[:, :16].argmax(axis=1) == y):
        prefix = np.zeros(len(hit), dtype=bool)
        prob = np.zeros(len(hit))
        for k in range(7):
            rows = np.flatnonzero(depth == k)
            prefix[rows] = hit[rows] & (prefix[rows-1] if k else True)
            prob[rows] = p[rows, :16].max(axis=1)*(prob[rows-1] if k else 1.)
        chains.append(np.add.reduceat(prefix, first))
    for t in [0, 1]:
        print("T", t, "anchors", (temperature[first] == t).sum(), "old and coupled kept",
              *(round(c[temperature[first] == t].mean(), 4) for c in chains))
    for i in range(5):
        rows = (depth == 0) & (np.minimum((prob*5).astype(int), 4) == i)
        if rows.any():
            print("first token", rows.sum(), "predicted", round(prob[rows].mean(), 3), "observed", round(prefix[rows].mean(), 3))


def train(*paths):
    group, *data = load(*paths)
    if not np.array_equal(np.unique(group), np.arange(28)):
        raise ValueError("need all 28 prompts")
    halves = [[col[group % 2 == half] for col in data] for half in [0, 1]]
    coeffs = np.round(fit(halves[0]), 6)
    print("sharp luck tail miss warm deeper", *coeffs)
    for label, values in zip(["training", "held out"], halves, strict=True):
        print(label)
        judge(coeffs, values)


if __name__ == "__main__":
    {"questions": questions, "fit": train}[sys.argv[1]](*map(Path, sys.argv[2:]))
