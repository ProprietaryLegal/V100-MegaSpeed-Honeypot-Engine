# SPDX-License-Identifier: Apache-2.0
"""pictures_fetch.py CHECKPOINT PUBLIC: the photos, scans and screens that pictures.py asks about.

CHECKPOINT is the folder of DeepSeek-V4.1-Flash-1214 with `inference`, whose two example photos are used. The rest comes from Wikimedia Commons, one file every ten seconds, from irs.gov and
from Python's own repository; what is there already stays. The two screens are pages of this folder. Needs pdftoppm and google-chrome."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

HERE = Path(__file__).parent
COMMONS = "https://commons.wikimedia.org/w/api.php?"
# name here: name there, whose it is, licence, page of a book, width
PICTURES = {
    "liberty.jpg": ("Statue of Liberty 7.jpg", "Elcobbola", "public domain", 0, 1600),
    "eiffel.jpg": ("Tour Eiffel Wikimedia Commons.jpg", "Benh Lieu Song", "public domain", 0, 1600),
    "moon.jpg": ("FullMoon2010.jpg", "Gregory H. Revera", "CC BY-SA 3.0", 0, 1600),
    "golden-gate.jpg": ("GoldenGateBridge-001.jpg", "Rich Niewiroski Jr.", "CC BY 2.5", 0, 1600),
    "zebra.jpg": ("Zebra at Etosha National Park.jpg", "Isabela Amaral", "CC BY 4.0", 0, 1600),
    "rushmore.jpg": ("Mount Rushmore National Memorial, South Dakota (090d7d7c-ddbe-4ec1-b8c2-6704a49fcb4a).jpg", "National Park Service", "public domain", 0, 1600),
    "scan-bulb-text.jpg": ("Edison-patent-light-bulb-l.jpg", "The National Archives", "public domain", 0, 1600),
    "scan-titanic.jpg": ("Titanic-NYT.jpg", "The New York Times, 1912", "public domain", 0, 1600),
    "scan-telephone.png": ("Bell telephone ad with monument 1922.png", "Bell Telephone Company of Canada, 1922", "public domain", 0, 1600),
    "scan-declaration.jpg": ("United States Declaration of Independence.jpg", "William Stone's print of 1823", "public domain", 0, 1600),
    "scan-wright.jpg": ("Wright-Patent-US-821393.pdf", "Orville and Wilbur Wright, 1906", "public domain", 0, 1600),
    "scan-navy.jpg": ("United States Navy Medical News Letter Vol. 41 No. 1, 4 January 1963 (IA NavyMedicalNewsletter19630104).pdf", "United States Navy", "public domain", 1, 1152),
}
W9 = "https://www.irs.gov/pub/irs-pdf/fw9.pdf"
HEAPQ, HEAPQ_LINES = "https://raw.githubusercontent.com/python/cpython/v3.14.2/Lib/heapq.py", (131, 156)
SCREENS = {"web-page": (1280, 860), "settings": (1000, 700)}


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "picture-tests/1.0"}), timeout=60) as answer:
        return answer.read()


def commons(title: str, page: int, width: int) -> bytes:
    """A file of Wikimedia Commons at this width, or as it is if it is narrower."""
    ask = {"action": "query", "format": "json", "titles": "File:" + title, "prop": "imageinfo", "iiprop": "url", "iiurlwidth": width}
    if page:
        ask["iiurlparam"] = f"page{page}-{width}px"
    found = next(iter(json.loads(get(COMMONS + urllib.parse.urlencode(ask)))["query"]["pages"].values()))
    time.sleep(5)
    info = found["imageinfo"][0]
    return get(info.get("thumburl") or info["url"])


def main() -> None:
    checkpoint, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    for name in ("carrots.jpeg", "corn.jpeg"):
        shutil.copy(checkpoint / "inference/examples/images" / name, out / name)
    for name, (title, _whose, _licence, page, width) in PICTURES.items():
        if not (out / name).exists():
            (out / name).write_bytes(commons(title, page, width))
            time.sleep(5)
    lines = get(HEAPQ).decode().splitlines(keepends=True)
    (out / "heapq-excerpt.txt").write_text("".join(lines[HEAPQ_LINES[0] - 1 : HEAPQ_LINES[1]]))
    with tempfile.TemporaryDirectory() as there:
        if not (out / "irs-w9.png").exists():
            form = Path(there) / "w9.pdf"
            form.write_bytes(get(W9))
            subprocess.run(["pdftoppm", "-r", "130", "-f", "1", "-l", "1", "-singlefile", "-png", form, out / "irs-w9"], check=True)
        for name, (width, height) in SCREENS.items():
            if not (out / f"{name}.png").exists():
                subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={there}/chrome", "--hide-scrollbars",
                                f"--window-size={width},{height}", f"--screenshot={out / name}.png", (HERE / "pages" / f"{name}.html").resolve().as_uri()], check=True, capture_output=True)
    print(len(list(out.iterdir())), "files in", out)


if __name__ == "__main__":
    main()
