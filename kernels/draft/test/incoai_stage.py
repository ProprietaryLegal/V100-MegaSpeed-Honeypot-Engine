# SPDX-License-Identifier: Apache-2.0
"""Copy the tree and spoil the copy's drafter kernels, for tests that must catch it. Never edit a checkout."""
import argparse
from pathlib import Path
import shutil
import subprocess


def replace(path, old, new):
    content = path.read_text()
    if content.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r} in {path}")
    path.write_text(content.replace(old, new))


def stage(root, out, counts):
    out.mkdir()
    for name in ("Cargo.lock", "Cargo.toml", "build.sh"):
        shutil.copy2(root / name, out / name)
    for name in ("kernels", "crates"):
        shutil.copytree(root / name, out / name)
    if counts:
        line = "            words.truncate(accepted + 1);"
        replace(out / "crates/qwen4/src/share.rs", line, '            eprintln!("verify {} {} {}", rows.chat.0, rows.words.len(), accepted);\n' + line)


def matched(out: Path) -> None:
    """Keep the desk's choice of verification widths comparable between binaries."""
    draft = out / "crates/qwen4/src/draft.rs"
    replace(draft, "    Ok(drafts)", '    eprintln!("proposal {} {:?} {:?}", root.0, drafts.words, drafts.chances);\n    Ok(drafts)')
    clock = out / "crates/engine/src/times.rs"
    start = "    pub fn prices(&self, times: &[Time]) -> Result<Prices, String> {"
    replace(clock, start, start + """
        let sample = std::env::var("QWEN4_MATCH").expect("QWEN4_MATCH=record or measured microseconds");
        let recorded;
        let times = if sample == "record" {
            eprintln!("measured {}", times.iter().map(|t| t.0.to_string()).collect::<Vec<_>>().join(","));
            times
        } else {
            recorded = sample.split(',').map(|n| Time(n.parse().expect("measured microseconds"))).collect::<Vec<_>>();
            recorded.as_slice()
        };""")


def spoil(out):
    subprocess.run(["python3", out / "kernels/draft/test/spoil.py", out], check=True)
    file = out / "spoiled/kernels/draft/incoai.cu"
    replace(file, "MaskId ? number", "MaskId ? -number")
    replace(file, "v = bf(fmaf", "v = -bf(fmaf")
    # Corrupt only numerical results, keeping addresses, masks and counts intact.
    replace(file, "Head, 1.e-6f);", "Head, 1.e6f);")
    replace(file, "score = warp_sum(dot)", "score = -warp_sum(dot)")
    replace(file, "answer[2 + r] = index_of", "answer[2 + r] = 1 ^ index_of")
    replace(file.with_name("qwen_history.cu"), "__floats2half2_rn(x, y)", "__floats2half2_rn(-x, y)")
    replace(file.with_name("qwen_head.cu"), "__floats2half2_rn(x, y)", "__floats2half2_rn(x, -y)")
    replace(file.with_name("qwen_screen.cu"), "__float2half_rn(both.x)", "__float2half_rn(both.x + 1.f)")
    replace(file.with_name("qwen_join.cu"), "const float v = bf(fmaf", "const float v = -bf(fmaf")
    links = out / "spoiled/kernels/links"
    replace(links / "qwen_rank.cu", "? draw::word(best >> 16) : -1", "? (draw::word(best >> 16) ^ 1) : -1")
    replace(links / "qwen_project.cu", "next))[pos] = value;", "next))[pos] = __floats2half2_rn(-x, y);")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--counts", action="store_true")
    parser.add_argument("--matched", action="store_true", help="trace proposals and record or replay startup times in QWEN4_MATCH")
    args = parser.parse_args()
    stage(Path(__file__).resolve().parents[3], args.out.resolve(), args.counts or args.matched)
    if args.matched:
        matched(args.out.resolve())
    spoil(args.out.resolve())
