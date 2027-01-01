# SPDX-License-Identifier: Apache-2.0
"""CPU implementation of the proposed doors. The Rust driver owns all orders,
allocations, snapshots, letter bytes, launch sequencing and accepted words.
No imports from Transformers in the numerical path.
"""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from compare import residuals, tokens
from weights import image


def rms(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + weight)


def rope(x, angles):
    c, s = angles.chunk(2)
    out = x.clone()
    out[..., :32] = c*x[..., :32] - s*x[..., 32:64]
    out[..., 32:64] = c*x[..., 32:64] + s*x[..., :32]
    return out


def select(query, index, count):
    groups = count // 4
    if groups <= 512:
        return torch.arange(count)
    scores = (query @ index[:groups].T).relu().sum(0) / math.sqrt(128)
    best = scores.argsort(descending=True, stable=True)[:512].sort().values
    return torch.cat(((4*best[:, None] + torch.arange(4)).flatten(), torch.arange(4*groups, count)))


def line(stream):
    msg = stream.readline()
    if not msg:
        raise RuntimeError("inconclusive: Rust ended before sending a complete result")
    return json.loads(msg)


def parameters():
    codes = torch.arange(256)
    mag = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    nibbles = torch.stack([codes & 15, codes >> 4], -1)
    return mag[nibbles & 7] * torch.where(nibbles < 8, 1., -1.)


class Card:
    def __init__(self, folder, stream):
        layout = line(stream)
        head, self.weights = image(folder / "rank0.hpk")
        assert self.weights.size == layout["weights"]
        # Private mapping for torch views. Weight data are never written.
        self.weights = np.memmap(folder / "rank0.hpk", np.uint8, "c", self.weights.offset)
        self.layers = head["sizes"].get("test_layers", 40)
        self.local = np.zeros(layout["here"] - self.weights.size, dtype=np.uint8)
        self.answer = self.bytes(*layout["answer"])
        self.put(stream, layout["fixed"])
        self.cache = {}
        self.pairs = parameters()

    def bytes(self, offset, size):
        if offset < self.weights.size:
            result = self.weights[offset:offset+size]
        else:
            at = offset - self.weights.size
            result = self.local[at:at+size]
        assert result.size == size
        return result

    def put(self, stream, puts):
        for offset, length in puts:
            assert offset >= self.weights.size
            data = stream.read(length)
            assert len(data) == length
            self.bytes(offset, length)[:] = np.frombuffer(data, dtype=np.uint8)

    def copy(self, to, src, size):
        assert to >= self.weights.size
        self.bytes(to, size)[:] = self.bytes(src, size)

    def view(self, name, dtype=torch.float16):
        return torch.from_numpy(self.bytes(*self.fields[name])).view(dtype)

    def x(self, name, *shape):
        key = tuple(self.fields[name])
        if key[0] < self.weights.size:
            if key not in self.cache:
                self.cache[key] = self.view(name).float()
            t = self.cache[key]
        else:
            t = self.view(name).float()
        return t.view(*shape) if shape else t

    def i(self, name):
        return self.view(name, torch.int32)

    def f(self, name):
        return self.view(name, torch.float32)

    def write(self, name, tensor, dtype=torch.float16):
        assert self.fields[name][0] >= self.weights.size
        self.view(name, dtype).view(tensor.shape).copy_(tensor)

    def state_expand(self):
        ids = self.i("words").long()
        embed = self.view("table").view(-1, 2048)[ids.clamp_min(0)].float()
        embed[ids < 0] = 0
        self.write("wide", embed.repeat(1, 4), torch.float32)

    def state_mix(self):
        wide = self.f("wide").view(-1, 4, 2048)
        x = rms(wide, self.x("norm", 4, 2048)).flatten(1)
        z = F.silu(F.linear(x, self.x("down", 256, 8192)) / 4)
        m = F.linear(z, self.x("up", 8192, 256)).sigmoid()
        self.write("hidden", (m*x).view(-1, 4, 2048).mean(1))
        if "block" in self.fields:
            self.write("gains", 2 * (F.linear(x, self.x("block", 4, 8192))/4).sigmoid(), torch.float32)
        else:
            self.f("gains").zero_()

    def state_add_mix(self):
        self.state_inject()
        self.state_mix()

    def state_inject(self):
        self.f("wide").view(-1, 4, 2048).add_(self.f("gains").view(-1, 4, 1) * self.x("result", -1, 1, 2048))

    @staticmethod
    def snapshot(tape, i, rows, value):
        if len(tape) == rows:
            tape[i].copy_(value)
        else:
            assert rows > 8 and len(tape) == 1
            if i == rows - 1:
                tape[0].copy_(value)

    def state_lexical(self, scale):
        features = self.view("features", torch.float8_e4m3fn).float().view(-1, 2048) * scale
        wide = self.f("wide").view(-1, 4, 2048)
        k = F.linear(features, self.x("key", 8192, 2048)).view(-1, 4, 2048)
        dot = (rms(k, self.x("nk", 4, 2048)) * rms(wide, self.x("nq", 4, 2048))).sum(-1) / math.sqrt(2048)
        gate = (dot.sign()*dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
        g = gate[..., None] * F.linear(features, self.x("value", 2048, 2048))[:, None, :]
        norm = rms(g, self.x("nc", 4, 2048)).flatten(1).half().float()
        tail = torch.cat((self.x("past", 9, 8192), norm))
        history = self.view("history").view(-1, 9, 8192)
        for i in range(len(wide)):
            taps = tail[i:i+10:3]
            conv = (taps * self.x("conv", 8192, 4).T).sum(0)
            wide[i].add_(g[i] + F.silu(conv).view(4, 2048))
            self.snapshot(history, i, len(wide), tail[i+1:i+10])

    def multiply_half_rows(self, width, columns):
        self.write("output", F.linear(self.x("input", -1, width), self.x("matrix", columns, width)))

    def state_delta(self):
        qkv, z, b, a = self.x("projected", -1, 12352).split([8192, 4096, 32, 32], dim=1)
        tail = torch.cat((self.x("past", 3, 8192), qkv))
        state = self.f("before").view(32, 128, 128).clone()
        decay = (-self.x("decay").exp() * F.softplus(a+self.x("bias"))).exp()
        for i in range(len(qkv)):
            current = F.silu((tail[i:i+4] * self.x("conv", 8192, 4).T).sum(0))
            self.snapshot(self.view("history").view(-1, 3, 8192), i, len(qkv), tail[i+1:i+4])
            qk = current[:4096].view(2, 16, 128)
            qk = qk * torch.rsqrt(qk.square().sum(-1, keepdim=True) + 1e-6)
            q, k = qk.repeat_interleave(2, dim=1)
            v = current[4096:].view(32, 128)
            state.mul_(decay[i, :, None, None])
            delta = (v - (state * k[..., None]).sum(1)) * b[i, :, None].sigmoid()
            state.add_(k[..., None] * delta[:, None, :])
            self.snapshot(self.f("matrices").view(-1, 32, 128, 128), i, len(qkv), state)
            y = (state * q[..., None]).sum(1) / math.sqrt(128)
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
            self.view("output").view(-1, 32, 128)[i].copy_(y * self.x("norm") * z[i].view(32, 128).sigmoid())

    def attention_indexed(self, slots):
        first, = self.i("first").tolist()
        places, table = self.i("places"), self.i("table")
        angles = self.f("angles").view(-1, 2, 64)
        keys = self.view("keys").view(slots, 2, 256)
        values = self.view("values").view_as(keys)
        index = self.view("index").view(slots//4, 128)
        tail = self.x("past", 3, 128)
        for i, row in enumerate(self.x("projected", -1, 9856)):
            pos = first+i
            where = places[i].item()
            if where == -2:
                self.view("output").view(-1, 16, 256)[i].zero_()
                self.snapshot(self.view("history").view(-1, 3, 128), i, len(places), torch.zeros_like(tail))
                continue
            q, gate = row[:8192].view(16, 512).chunk(2, dim=1)
            q = rope(rms(q, self.x("qnorm")), angles[i, 0])
            k = rope(rms(row[8192:8704].view(2, 256), self.x("knorm")), angles[i, 0])
            iq = rope(rms(row[9216:9728].view(4, 128), self.x("iqnorm")), angles[i, 0])
            ik = row[9728:]
            if where >= 0:
                keys[where].copy_(k)
                values[where].copy_(row[8704:9216].view(2, 256))
            if pos % 4 == 3:
                mean = (tail.sum(0) + ik) / 4
                if where >= 0:
                    index[where//4].copy_(rope(rms(mean, self.x("iknorm")), angles[i, 1]))
                tail.zero_()
            else:
                tail[pos % 4].copy_(ik)
            self.snapshot(self.view("history").view(-1, 3, 128), i, len(places), tail)
            # Translate logical groups and selected positions separately.
            g = torch.arange((pos+1)//4)
            physical = table[g//4].long()*4 + g%4
            keep = select(iq, index[physical].float(), pos+1)
            rows = table[keep//16].long()*16 + keep%16
            assert torch.all((rows >= 0) & (rows < slots))
            weights = torch.einsum("hqd,thd->hqt", q.view(2, 8, 256), keys[rows].float()) / 16
            seen = torch.einsum("hqt,thd->hqd", weights.softmax(-1), values[rows].float())
            self.view("output").view(-1, 16, 256)[i].copy_(seen.view(16, 256)*gate.sigmoid())

    def selected(self):
        logits = F.linear(self.x("hidden", -1, 2048), self.x("router", 256, 2048))
        scores, ids = logits.softmax(-1).sort(dim=-1, descending=True, stable=True)
        scores, ids = scores[:, :8], ids[:, :8]
        self.write("weights", scores / scores.sum(-1, keepdim=True), torch.float32)
        return ids.flatten()

    def experts_direct(self):
        ids = self.selected()
        self.i("ids").copy_(ids)
        self.i("perm").copy_(torch.arange(ids.numel()))
        self.i("offsets").copy_(torch.arange(ids.numel()+1))

    def experts_route(self):
        ids = self.selected()
        sorted_ids, perm = ids.sort(stable=True)
        experts, counts = sorted_ids.unique_consecutive(return_counts=True)
        self.i("perm").copy_(perm)
        self.i("ids").fill_(-1)[:len(experts)].copy_(experts)
        offsets = self.i("offsets").fill_(ids.numel())
        offsets[0] = 0
        offsets[1:len(experts)+1].copy_(counts.cumsum(0))

    def panel(self, expert, suffix, n, k):
        codes = self.view("w"+suffix, torch.uint8).view(256, -1)[expert]
        scales = self.view("s"+suffix, torch.float8_e4m3fn).view(256, -1)[expert].float()
        # Logical row bits 4,3,2,1,0 are physical lane bits 3,2,4,1,0.
        # Within each group of eight codes, split parity precedes position.
        t = (n//32, k//16, 2, 4, 4)
        x = self.pairs.index_select(0, codes.int()).view(*t, 2, 2, 4)
        x.mul_(scales.view(*t, 1, 1, 1))
        return x.permute(0, 3, 2, 4, 1, 5, 7, 6).reshape(n, k).mul_(self.f("g"+suffix)[expert])

    def experts_skinny(self, width):
        x = self.x("hidden", -1, 2048)
        weights = self.f("weights")
        perm = self.i("perm").long()
        offsets = self.i("offsets").tolist()
        middle = self.view("middle").view(-1, width)
        partial = self.f("partial").view(-1, 2048)
        for r, expert in enumerate(self.i("ids").tolist()):
            if expert == -1:
                break
            slots = perm[offsets[r]:offsets[r+1]]
            rows = x[slots//8]
            gate, up = F.linear(rows, self.panel(expert, "13", width*2, 2048)).chunk(2, -1)
            middle[slots] = (F.silu(gate)*up).half()
            projected = F.linear(middle[slots].float(), self.panel(expert, "2", 2048, width))
            partial[slots] = projected * weights[slots, None]
        self.write("routed", partial.view(-1, 8, 2048).sum(1), torch.float32)

    def experts_shared(self):
        x = self.x("hidden", -1, 2048)
        middle = F.silu(F.linear(x, self.x("gate", 512, 2048))) * F.linear(x, self.x("up", 512, 2048))
        self.write("middle", middle)
        shared = F.linear(self.x("middle", -1, 512), self.x("down", 2048, 512))
        shared.mul_((x @ self.x("bypass"))[:, None].sigmoid())
        self.write("result", shared + self.f("routed").view(-1, 2048))

    def head_greedy_half(self, rows, columns, first):
        logits = F.linear(self.x("input", rows, 2048), self.x("matrix", columns, 2048))
        self.write("scores", logits, torch.float32)
        self.i("best").copy_(torch.where(logits.isfinite().all(1), first+logits.argmax(1), -1))

    def launch(self, stream, request, captured):
        self.put(stream, request["puts"])
        for transfer in request["copies"]:
            self.copy(*transfer)
        inject = 0
        for step in request["steps"]:
            if "copy" in step:
                self.copy(*step["copy"])
                continue
            self.fields = step["fields"]
            op = step["op"]
            getattr(self, op)(**step["constants"])
            if op in ("state_inject", "state_add_mix"):
                inject += 1
                if "prompt" in request and not request["branch"] and inject <= 12 and inject % 2 == 0:
                    start = request["prompt"]
                    end = start + request["rows"]
                    captured[inject//2-1, start:end] = self.f("wide").view(-1, 8192).numpy()
        asking = any(s.get("op") == "head_greedy_half" for s in request["steps"])
        assert inject == 2 * self.layers - (0 if asking else 2)


@torch.inference_mode()
def run(binary, folder, root, expected, cut=None):
    from reference import prompt
    ids = prompt(root).flatten().numpy().astype("<u4")
    exercise(binary, folder, ids, expected, (root, cut) if cut is not None else None)


@torch.inference_mode()
def exercise(binary, folder, ids, expected, cut=None):
    captured = np.full((6, len(ids), 8192), np.nan, dtype="<f4")
    with subprocess.Popen([binary, folder], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as driver:
        driver.stdin.write(len(ids).to_bytes(4, "little") + ids.tobytes())
        driver.stdin.flush()
        card = Card(folder, driver.stdout)
        print("Qwen4 host table loaded and checked", flush=True)
        rounds = 0
        while True:
            request = line(driver.stdout)
            if "done" in request:
                break
            card.launch(driver.stdout, request, captured)
            rounds += 1
            driver.stdin.write(card.answer.tobytes())
            driver.stdin.flush()
            if rounds % 4 == 0:
                print(f"CPU rounds {rounds}", flush=True)
        assert driver.wait() == 0
    print(f"{rounds} rounds, {request['rejected']} drafts refused, copied prompt and live slot "
          "resumed across accepted chains and cancellation", flush=True)
    # The interpreter and Rust driver never see the reference before finishing.
    if cut is not None:
        from cases import save
        assert card.layers == 4 and len(request["done"]) == 32
        save(*cut, request["done"])
        print("CPU cut", request["done"], flush=True)
        return
    assert card.layers == 40
    data = np.load(expected)
    residuals(captured, data["rows"])
    tokens(request["done"], data["answer"])


if __name__ == "__main__":
    if sys.argv[3:4] == ["--words"]:
        binary, folder, _, words, expected = map(Path, sys.argv[1:])
        # The same Transformers prompt used by honeypot words. No answer file is opened here.
        ids = np.array(json.loads(words.read_bytes())["prompt"], dtype="<u4")
        if ids.ndim != 1 or not len(ids) or (ids >= 248077).any():
            raise ValueError("invalid Qwen4 prompt IDs")
        exercise(binary, folder, ids, expected)
    else:
        run(*map(Path, sys.argv[1:]))
