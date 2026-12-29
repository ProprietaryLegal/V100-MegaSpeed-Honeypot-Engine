# SPDX-License-Identifier: Apache-2.0
import base64
import json
import zlib
from urllib.error import HTTPError


def refusals(ref, request, block, count):
    # Preserve the PNG header CRC so the dimensions themselves must fail.
    header = bytearray((ref / "mixed/0.png").read_bytes()[:33])
    header[16:20] = (16385).to_bytes(4, "big")
    header[29:33] = zlib.crc32(header[12:29]).to_bytes(4, "big")
    huge = "data:image/png;base64," + base64.b64encode(header).decode()
    for url, phrase in [("https://example.org/photo", "does not fetch"), (huge, "dimension"),
                        ("data:image/png;base64,iVBORw0KGgo=", "PNG"), ("data:image/png;base64,AB==", "base64")]:
        try:
            count([dict(type="image_url", image_url=dict(url=url))])
        except HTTPError as e:
            why = json.load(e)["error"]["message"]
            assert e.code == 400 and phrase in why, why
            print(why)
        else:
            raise ValueError("bad image accepted")
    remote = dict(type="image", source=dict(type="url", url="https://example.org/photo"))
    try:
        request("/v1/messages", dict(messages=[dict(role="user", content=[remote])], max_tokens=1))
    except HTTPError as e:
        body = json.load(e)
        assert e.code == 400 and "does not fetch" in body["error"]["message"], (e.code, body)
    else:
        raise ValueError("remote source accepted")
    try:
        count([block(0, False, folder="4096")] * 2)
    except HTTPError as e:
        assert e.code == 400 and "too many" in json.load(e)["error"]["message"]
    else:
        raise ValueError("two full pictures fit in the 8192-token test context")
