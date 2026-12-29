# SPDX-License-Identifier: Apache-2.0
"""Compile the existing three-layer test worker with an HTTP test driver."""
import json
import os
from pathlib import Path
import subprocess
import sys

target = Path(sys.argv[1])
build = subprocess.check_output(["./build.sh", target, "build", "--release", "-p", "honeypot", "--message-format=json"])
args = [Path(os.environ["RUST"]) / "bin/rustc", "--edition=2024", "-O", "-Cpanic=abort", "-Coverflow-checks=yes", "-o", target / "cut-http", "-"]
for doc in map(json.loads, build.splitlines()):
    for name in doc.get("filenames", []):
        if name.endswith(".rlib"):
            args.extend(["-L", f"dependency={Path(name).parent}", "--extern", doc["target"]["name"] + "=" + name])
source = Path("crates/deepseek/examples/deepseek-cut.rs").read_text()
workers = source[:source.index("struct Work {")]
workers = (workers[:workers.index("use desk::{")] + "use desk::{Draw, Pos, Question, Rows, Word};\n"
           + workers[workers.index("use doors::{"):])
setup = source[source.index("    let queue = card.queue"):source.index("    let (rank, name) = if stage")]
driver = Path(__file__).with_name("serve.rs").read_text().replace("    // Allocate stage zero.", setup)
subprocess.run(args, input=(workers + driver).encode(), check=True)
