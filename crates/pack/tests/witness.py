# SPDX-License-Identifier: Apache-2.0
"""Independent checks on real checkpoints and rank files. See docs/formats.md."""
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open

MIB = 1 << 20
WIDTH = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "F8_E4M3": 1}
# Rows read by the 32 lanes, in lane order, from the multiply's convention.
LANE_ROWS = [8 * group + base + col for base in (0, 4) for group in range(4) for col in range(4)]
# What four neighbouring groups' codes count by, two words a group (docs/formats.md, "Bases").
MIX = np.array([0x9e3779b1, 0x85ebca77, 0xc2b2ae3d, 0x27d4eb2f, 0x165667b1, 0xd6e8feb9, 0xa0761d65, 0xe7037ed1], "<u4")


def source(root):
    """HF supplies both the inventory and the storage order. Take byte views even for FP8."""
    files = [root] if root.is_file() else sorted(root.glob("*.safetensors"))
    assert files
    for file in files:
        with file.open("rb") as f:
            offset = 8 + int.from_bytes(f.read(8), "little")
        with safe_open(file, framework="numpy") as tensors:
            for name in tensors.offset_keys():
                t = tensors.get_slice(name)
                dtype, shape = t.get_dtype(), t.get_shape()
                length = math.prod(shape) * WIDTH[dtype]
                yield name, {"dtype": dtype, "shape": shape, "file": file.name,
                             "offset": offset, "bytes": length}
                offset += length
        assert offset == file.stat().st_size


def inventory(binary, root):
    expected = dict(source(root))
    actual = json.loads(subprocess.check_output([binary, "list", root]))
    assert actual == expected
    print(root, len(actual), "HF entries matched")
    file = root if root.is_file() else next(root.glob("*.safetensors"))
    with tempfile.TemporaryDirectory() as tmp:
        broken = Path(tmp) / file.name
        with file.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        entry = next(t for k, t in header.items() if k != "__metadata__")
        entry["data_offsets"][0] += 1
        raw = json.dumps(header).encode()
        with broken.open("wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            f.truncate(file.stat().st_size - n + len(raw))
        try:
            safe_open(broken, framework="numpy")
        except SafetensorError:
            pass
        else:
            raise AssertionError("HF accepted a spoiled extent")
        failure = subprocess.run([binary, "list", broken], capture_output=True)
        assert failure.returncode and b"offset" in failure.stderr, failure.stderr


def index_faults(binary, root):
    index_name = "model.safetensors.index.json"
    idx = json.loads((root / index_name).read_text())
    expected = dict(source(root))
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        index = folder / index_name
        for file in root.glob("*.safetensors"):
            (folder / file.name).symlink_to(file.resolve())
        weights = idx["weight_map"]
        name = next(iter(weights))
        original = weights[name]
        other = next(s for s in weights.values() if s != original)
        for filename, reason in ((other, b"index disagrees"), ("../" + original, b"local file name")):
            weights[name] = filename
            index.write_text(json.dumps(idx))
            result = subprocess.run([binary, "list", index], capture_output=True)
            assert result.returncode == 1 and reason in result.stderr, result
        weights[name] = original
        index.write_text(json.dumps(idx))
        assert json.loads(subprocess.check_output([binary, "list", index])) == expected
        index.unlink()
        assert json.loads(subprocess.check_output([binary, "list", folder])) == expected
        print("Bad index assignment and escaping path rejected, explicit index and unindexed shards matched")


def read_pack(file):
    with file.open("rb") as f:
        magic, version, size, _, reserved = struct.unpack("<8sIIII", f.read(24))
        assert (magic, version, reserved) == (b"HONEYPK\0", 1, 0)
        h = json.loads(f.read(size))
    start = math.ceil((24 + size) / (2 * MIB)) * 2 * MIB
    assert start + h["data_bytes"] == file.stat().st_size
    assert h["data_bytes"] % (2 * MIB) == 0
    assert len(h["crc32c"]) == math.ceil(h["data_bytes"] / (4 * MIB))
    assert h["family"] == "muse_glimmer" and not h["pictures"]
    assert h["sizes"]["padded_vocab_size"] == 202240
    assert h["drafter"]["dflash_config"]["target_layer_ids"] == [1, 13, 25, 37, 49]
    directory = {}
    end = 0
    for tensor in h["tensors"]:
        assert tensor["name"] not in directory and tensor["offset"] % 256 == 0
        assert tensor["offset"] >= end
        end = tensor["offset"] + tensor["bytes"]
        directory[tensor["name"]] = tensor
    assert end <= h["data_bytes"]
    return h, start, directory


def fingerprint(root):
    leaves = [root / name for name in ("tokenizer.json", "chat_template.jinja",
                                       "tokenizer_config.json", "generation_config.json")]
    for part in (root, root / "drafter"):
        leaves += [part / "config.json", part / "model.safetensors.index.json", *part.glob("*.safetensors")]
    h = hashlib.sha256()
    for path in sorted(leaves, key=lambda p: p.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix().encode()
        h.update(struct.pack("<Q", len(name)) + name + struct.pack("<Q", path.stat().st_size))
        with path.open("rb") as f:
            while chunk := f.read(4 * MIB):
                h.update(hashlib.sha256(chunk).digest())
    return h.hexdigest()


def projection(name):
    if ".self_attn." in name and not name.startswith("dflash2."):
        for p in ("q", "gate", "k", "v"):
            if name.endswith("." + p + "_proj"):
                return name.removesuffix(p + "_proj") + "qkvg_proj", p
    for p in ("gate", "up"):
        if name.endswith(".mlp." + p + "_proj"):
            return name.removesuffix(p + "_proj") + "gate_up_proj", p
    return name, ""


def check_groups(entries):
    for d, layers, attn in (("", 52, ["q", "gate", "k", "v"]), ("dflash2.", 5, ["q", "k", "v"])):
        for layer in range(layers):
            for module, keys in (("self_attn", attn), ("mlp", ["gate", "up"])):
                prefix = f"{d}layers.{layer}.{module}."
                group = [entries[prefix + k + "_proj.weight" + suffix] for suffix in ("", "_scale") for k in keys]
                for a, b in zip(group, group[1:]):
                    assert a["offset"] + a["bytes"] == b["offset"], (a, b)


def cut(name, data, cards, rank):
    rows = data.shape[0]
    if name in ("lm_head", "embed_tokens") or name.endswith("_codebook"):
        width = 202240 if name == "embed_tokens" else 202240 // cards
        begin = 0 if name == "embed_tokens" else rank * width
        return data[begin:begin + width], width
    if name.endswith((".down_proj", ".o_proj")):
        return np.split(data, cards, axis=1)[rank], rows
    if name.endswith("_proj"):
        parts = cards
        if name.startswith("layers.") and name.endswith((".k_proj", ".v_proj")):
            parts = min(2, cards)
        return np.split(data, parts)[rank * parts // cards], rows // parts
    return data, rows


def inverse(packed, codes):
    n, width = packed.shape
    if codes:
        # Reassemble four original bytes from the two even and two odd bytes.
        a, b, c, d = packed.reshape(-1, 4).T
        raw = np.empty_like(packed)
        x, y, z, w = raw.reshape(-1, 4).T
        x[:] = (a & 15) | (c << 4)
        y[:] = (a >> 4) | (c & 240)
        z[:] = (b & 15) | (d << 4)
        w[:] = (b >> 4) | (d & 240)
        packed = raw
    row_order = np.empty_like(packed).reshape(n // 32, 32, -1, 8 if codes else 1)
    row_order[:, LANE_ROWS, :, :] = packed.reshape(n // 32, -1, 32, 8 if codes else 1).swapaxes(1, 2)
    return row_order.reshape(n, width)


def told(codes, scales):
    """The byte of each row from which its codes tell its scales, or None where one row has no such byte."""
    if codes.shape[1] % 32:
        return None
    bases = []
    for begin in range(0, len(codes), 1024):
        raw, given = codes[begin:begin + 1024], scales[begin:begin + 1024].astype("<i4")
        columns = np.stack((raw & 15, raw >> 4), axis=2).reshape(len(raw), -1, 8, 8).astype("<u4")
        words = sum(columns[..., column] << 4 * nibble for nibble, column in enumerate((0, 2, 4, 6, 1, 3, 5, 7)))
        mix = (words * MIX).sum(axis=2, dtype="<u4")[..., None]
        base = given - (mix >> np.array([28, 24, 20, 16], "<u4") & 15).reshape(given.shape).astype("<i4")
        free = (columns.reshape(*given.shape, 16) & 7 == 0).all(axis=2)
        low, high = (f(base, axis=1, where=~free, initial=start) for f, start in ((np.min, 1000), (np.max, -1000)))
        empty = free.all(axis=1)
        if not (((low == high) & (low >= 0x08) & (low <= 0x7e - 15)) | empty).all():
            return None
        bases.append(np.where(empty, 0x08, low).astype("u1"))
    return np.concatenate(bases)


def check_bases(file, start, entries, tensors, cards, rank):
    """Of every fused group whose matrices all have bases a pack has them, of the others it has none. Counts the rows."""
    groups, rows, before = [], 0, False
    for name, t in sorted(entries.items(), key=lambda item: item[1]["offset"]):
        if t["layout"] == "qpn2":
            groups.append([*groups.pop(), name] if before else [name])
        before = t["layout"] == "qpn2"
    for group in groups:
        parts = []
        for name in group:
            key, bases = name.split(".weight")[0], told(tensors[name], tensors[name + "_scale"])
            if bases is None or entries[name]["shape"][1] % 64:
                break
            mine, n = cut(key, np.broadcast_to(bases[:, None], (len(bases), cards)), cards, rank)
            parts.append(np.pad(mine[:, 0], (0, n - len(mine)), constant_values=0x08))
        t = entries.get(group[0] + "_bases")
        assert (t is not None) == (len(parts) == len(group)), (file, group, "bases")
        if t:
            expected = np.concatenate(parts).reshape(-1, 32)[:, LANE_ROWS].reshape(-1)
            assert t["layout"] == "qpn2_bases" and t["shape"] == [len(expected)] and t["bytes"] == len(expected)
            assert np.array_equal(np.memmap(file, mode="r", offset=start + t["offset"], dtype="u1", shape=len(expected)), expected), (file, group)
            rows += len(expected)
    return rows


def reference(file):
    with file.open("rb") as f:
        assert f.read(8) == b"1CW00001"
        f.seek(16)
        at, length, start = struct.unpack("<QQQ", f.read(24))
        f.seek(at)
        meta = json.loads(f.read(length))
    return start - meta["file_data_offset_in_arena"], {t["name"]: t for t in meta["tensors"]}


def arrays(root):
    shards = {f.name: np.memmap(f, mode="r", dtype="u1") for f in root.glob("*.safetensors")}
    for name, desc in source(root):
        if name.startswith("model.vision") or name.endswith(".input_scale"):
            continue
        offset = desc["offset"]
        data = shards[desc["file"]][offset:offset + desc["bytes"]]
        dtype = {"BF16": "<u2", "U8": "u1", "F8_E4M3": "u1", "F32": "<f4"}[desc["dtype"]]
        yield name.removeprefix("model.language_model."), data.view(dtype).reshape(tuple(desc["shape"]))


def verify(root, files, old=None, kernel=None):
    tensors = dict(arrays(root))
    tensors.update(("dflash2." + name, data) for name, data in arrays(root / "drafter"))
    tested, compared, previous = set(), 0, 0
    for file in files:
        h, start, entries = read_pack(file)
        cards, rank = h["cards"], h["rank"]
        check_groups(entries)
        for asset in ("tokenizer", "chat_form"):
            name = h[asset]
            assert (file.parent / name).read_bytes() == (root / name).read_bytes()
        based = check_bases(file, start, entries, tensors, cards, rank)
        entries = {name: t for name, t in entries.items() if t["layout"] != "qpn2_bases"}
        assert set(entries) == {k for k in tensors if not k.endswith("_scale_2")}
        if old:
            ref = old / f"pub-tp{cards}" / f"rank{rank}.1cw"
            base, original = reference(ref)
            shared = ref.with_name("rank0.1cw")
            shared_base, _ = reference(shared)
            consumed = {}
        for name, t in entries.items():
            fp16 = t["layout"] == "fp16"
            codes = not fp16 and name.endswith(".weight")
            key = name if fp16 else name.split(".weight")[0]
            raw, n = cut(key, tensors[name], cards, rank)
            shape = [n, *raw.shape[1:]]
            if codes:
                shape[1] *= 2
                assert np.float32(t["global_scale"]) == tensors[name + "_scale_2"].item()
            assert shape == t["shape"], (name, shape, t)
            assert t["bytes"] == math.prod(shape) * (2 if fp16 else 1) // (2 if codes else 1)
            panel = not fp16 and key != "embed_tokens"
            assert t["layout"] == ("fp16" if fp16 else
                                    ("qpn2" if panel else "nvfp4_rows") + ("" if codes else "_scales"))
            if kernel:
                if panel and codes and tuple(shape) not in tested:
                    tested.add(tuple(shape))
                    scales = entries[name + "_scale"]
                    groups, _ = cut(key, tensors[name + "_scale"], cards, rank)
                    with tempfile.TemporaryFile(dir=file.parent) as stream:
                        for begin in range(0, n, 4096):
                            count = min(n - begin, 4096)
                            for plane in (raw, groups):
                                block = plane[begin:begin + count]
                                stream.write(block.tobytes())
                                stream.write(bytes((count - len(block)) * plane.shape[1]))
                        stream.seek(0)
                        subprocess.run([kernel, file, str(start + t["offset"]), str(start + scales["offset"]),
                                        str(n), str(shape[1])], stdin=stream, check=True)
                continue
            if old and key != "embed_tokens":
                group, _ = projection(key)
                dest = name if fp16 else group + (".weight_packed" if codes else ".weight_scale")
                original_t = original[dest]
                if codes:
                    assert np.float32(original_t["global_scale"]) == np.float32(t["global_scale"])
                source, origin = (shared, shared_base) if original_t["replicated"] else (ref, base)
                cursor = consumed.get(dest, 0)
                assert original_t["layout"] == ("row_major" if fp16 else "nvfp4_raw")
            stride = t["bytes"] // n
            for begin in range(0, n, 4096):
                count = min(n - begin, 4096)
                packed = np.memmap(file, mode="r", offset=start + t["offset"] + stride * begin,
                                   dtype="u1", shape=(count, stride))
                actual = inverse(packed, codes) if panel else packed
                source_rows = raw[begin:begin + count]
                if fp16:
                    source_rows = (source_rows.astype("<u4") << 16).view("<f4").astype("<f2")
                expected = source_rows.view("u1").reshape(len(source_rows), stride)
                assert np.array_equal(actual[:len(expected)], expected), (file, name, begin, "checkpoint")
                assert not actual[len(expected):].any(), (name, "padding")
                compared += actual.size
                if old and key != "embed_tokens":
                    witness = np.memmap(source, mode="r", dtype="u1", shape=actual.shape,
                                        offset=origin + original_t["offset"] + cursor)
                    assert np.array_equal(actual, witness), (file, name, begin, "1cw")
                    cursor += actual.size
                    previous += actual.size
            if old and key != "embed_tokens":
                consumed[dest] = cursor
        if old:
            assert consumed == {k: v["nbytes"] for k, v in original.items()
                                if k not in
                                ("embed_tokens.weight", "muse_glimmer.meta_json", "dflash2.meta", "dflash2.config_meta")}
        print(file, "checked", len(entries), "and the bases of", based, "rows", flush=True)
    if kernel:
        assert tested
        print(len(tested), "distinct CUDA shapes")
    else:
        assert compared > 0 and (not old or previous > 0)
        print(compared, "bytes against checkpoint,", previous, "against present packs")


def spoil(binary, file):
    h, start, _ = read_pack(file)
    # Copy the entire rank. A damaged last block also checks CRC coverage of padding.
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        broken = Path(tmp) / file.name
        shutil.copyfile(file, broken)
        def flip(pos):
            with broken.open("r+b") as out:
                out.seek(pos)
                value = out.read(1)[0]
                out.seek(pos)
                out.write(bytes([value ^ 1]))
        for at in (start + 4 * MIB + 3, file.stat().st_size - 1):
            flip(at)
            failed = subprocess.run([binary, "check", broken, "4"], capture_output=True)
            block = (at - start) // (4 * MIB)
            expected = f'card {h["rank"]} block {block} CRC-32C'.encode()
            assert failed.returncode == 1 and expected in failed.stderr, failed
            print(failed.stderr.decode().strip())
            flip(at)
        flip(32)
        failed = subprocess.run([binary, "head", broken], capture_output=True)
        assert failed.returncode == 1 and b"damaged pack head" in failed.stderr, failed
        print(failed.stderr.decode().strip())


def crc32c(data):
    """RFC 3720, a byte at a time."""
    table = []
    for n in range(256):
        for _ in range(8):
            n = n >> 1 ^ (0x82F63B78 if n & 1 else 0)
        table.append(n)
    c = 0xFFFFFFFF
    for byte in data:
        c = table[(c ^ byte) & 255] ^ c >> 8
    return c ^ 0xFFFFFFFF


# What no scale of a pack may be, and what the packer says of it; the last over codes that are not 0.
UNLAWFUL = ((0xB0, b"negative"), (0x07, b"below the smallest normal number"), (0x7F, b"no number"), (0x00, b"over codes that are not 0"))


def scales(binary, root, file):
    """One group's scale spoiled: in a pack whose checksums are right again, and in a checkpoint that is to become one."""
    h, start, entries = read_pack(file)
    held = subprocess.run([binary, "check", file, "8"], capture_output=True)
    assert held.returncode == 0, held.stderr
    print(held.stdout.decode().strip())
    name = "layers.0.self_attn.o_proj.weight_scale"
    group = 12345
    at = entries[name]["offset"] + group
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        broken = Path(tmp) / file.name
        shutil.copyfile(file, broken)
        with broken.open("r+b") as out:
            size = struct.unpack("<8sIIII", out.read(24))[2]
            front, sums = out.read(size).split(b'"crc32c":[')
            sums, behind = sums.split(b"]")
            sums = sums.split(b",")
            out.seek(start + entries[name.removesuffix("_scale")]["offset"] + 8 * group)
            assert any(byte & 0x77 for byte in out.read(8)), "a group with codes is needed"
            block = at // (4 * MIB)
            out.seek(start + block * 4 * MIB)
            data = bytearray(out.read(4 * MIB))
            for scale, why in UNLAWFUL:
                data[at - block * 4 * MIB] = scale
                sums[block] = str(crc32c(data)).encode()
                text = (front + b'"crc32c":[' + b",".join(sums) + b"]" + behind.rstrip()).ljust(size)
                assert len(text) == size
                out.seek(0)
                out.write(struct.pack("<8sIIII", b"HONEYPK\0", 1, size, crc32c(text), 0) + text)
                out.seek(start + at)
                out.write(bytes([scale]))
                out.flush()
                failed = subprocess.run([binary, "check", broken, "8"], capture_output=True)
                expected = f"{name}: group scale {group} is {scale:#04x}, ".encode() + why
                assert failed.returncode == 1 and expected in failed.stderr, failed
                print(failed.stderr.decode().strip())

    key = "model.language_model." + name
    where = dict(source(root))[key]
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        folder = Path(tmp) / "source"
        folder.mkdir()
        for path in root.iterdir():
            if path.is_file() and path.name != where["file"]:
                (folder / path.name).symlink_to(path.resolve())
        shutil.copyfile(root / where["file"], folder / where["file"])
        for scale, why in UNLAWFUL:
            with (folder / where["file"]).open("r+b") as out:
                out.seek(where["offset"] + group)
                out.write(bytes([scale]))
            result = Path(tmp) / f"pack{scale}"
            failed = subprocess.run([binary, "build", folder, result, "1", "8"], capture_output=True)
            assert failed.returncode == 1 and b"o_proj.weight_scale: group scale " in failed.stderr and why in failed.stderr, failed
            assert not list(result.glob("*.hpk")), "a refused pack was published"
            print(failed.stderr.decode().strip())
            shutil.rmtree(result)


if __name__ == "__main__":
    assert __debug__, "use Python with assertions enabled"
    command, *argv = sys.argv[1:]
    first, second, *rest = map(Path, argv)
    if command == "list":
        inventory(first, second)
    elif command == "index":
        index_faults(first, second)
    elif command == "scales":
        scales(first, second, *rest)
    elif command == "spoil":
        spoil(first, second)
    elif command == "values":
        assert fingerprint(first) == read_pack(second)[0]["fingerprint"]
        verify(first, [second, *rest])
    elif command == "split":
        verify(first, rest, old=second)
    elif command == "cuda":
        verify(first, rest, kernel=second)
    else:
        raise ValueError(command)
