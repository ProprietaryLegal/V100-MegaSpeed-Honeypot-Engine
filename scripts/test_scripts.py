#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""scripts/test_scripts.py: what muse.sh, qwen4.sh and deepseek.sh do before the server starts. It needs no card, compiler, network or package.
Each test runs a script in an empty folder, where the builds, the download, the packer and the server are stand-ins that note their call."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTE = '#!/usr/bin/env bash\nset -e\nnote() { echo "$*" >> "$CALLS"; }\n'
STAND_INS = {
    "build.sh": 'note build; mkdir -p "$1/release"; cp bin/pack bin/honeypot "$1/release/"',
    # The round is not the last to be linked: a build that breaks off leaves this library behind.
    "kernels/build.sh": 'note kernels; mkdir -p "$1"; touch "$1/libhoneypot_round.so"; [[ ! -e kernels/broken ]]',
    "bin/nvidia-smi": 'echo "00000000:1$2:00.0, Tesla V100-SXM2-32GB, 32768, 4"',
    "bin/curl": 'while (($#)); do [[ $1 == -o ]] && out=$2; url=$1; shift; done; echo "$url" >> urls; note "curl ${url##*/}"; cp "hub/${url##*/}" "$out"',
    "bin/pack": 'if [[ $1 == pictures ]]; then note pictures; touch "$3/pictures.hpk"; else note pack; echo "$2" >> packed; mkdir "$3"; touch "$3/rank0.hpk"; fi',
    "bin/honeypot": 'note "$1"; echo "$2" >> served',
    "bin/df": 'case $1 in --output=target) printf "Head\\n/\\n" ;; *) printf "Head\\n200\\n" ;; esac',
    # DeepSeek wants a computer with 256 GB of memory; the leave to lock it is taken as given in start().
    "bin/awk": 'if [[ $* == *meminfo ]]; then echo 256; else exec "$(type -ap awk | tail -n 1)" "$@"; fi',
}


class Scripts(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.top = Path(folder.name)
        for name in ("scripts", "config", "crates/deepseek", "kernels", "hub", "bin"):
            (self.top / name).mkdir(parents=True)
        for script in HERE.glob("*.sh"):
            shutil.copy(script, self.top / "scripts")
        for name, text in STAND_INS.items():
            self.write(name, NOTE + text + "\n").chmod(0o755)
        for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "crates/lib.rs", "kernels/round.cu"):
            self.write(name, "1")
        self.write("crates/deepseek/prepare.py", "import pathlib, sys\nready = pathlib.Path(sys.argv[2])\nready.mkdir()\n(ready / 'model.safetensors.index.json').touch()\n")
        for sums, files in {"muse": ["config.json", "weights"], "muse-drafter": ["drafter"], "deepseek": ["shard"]}.items():
            self.write(f"config/{sums}.sha256", "".join(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n" for name in files))
            for name in files:
                self.write(f"hub/{name}", name)
        for name in ("muse-pli", "muse-exact"):
            shutil.copy(self.top / "config/muse.sha256", self.top / f"config/{name}.sha256")

    def write(self, name: str, text: str) -> Path:
        (self.top / name).write_text(text)
        return self.top / name

    def start(self, script: str = "muse.sh", *cards: str, **more: str) -> tuple[int, list[str], str]:
        """The script's exit code, the calls it made and what it said."""
        calls = self.write("calls", "")
        env = {k: v for k, v in os.environ.items() if k not in ("HONEYPOT_HOME", "CARDS_EACH", "PICTURES", "OPTIONS", "WEIGHTS")}
        env |= {"ENGRAM": "memory", "CALLS": str(calls), "PATH": f"{self.top / 'bin'}:{env['PATH']}", "BASH_FUNC_ulimit%%": "() { :; }"} | more
        run = subprocess.run([self.top / "scripts" / script, *cards], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return run.returncode, calls.read_text().splitlines(), run.stdout

    def test_what_is_there_is_not_made_again(self) -> None:
        self.assertEqual(self.start()[:2], (0, ["build", "kernels", "curl config.json", "curl weights", "curl drafter", "pack", "serve"]))
        self.assertEqual(self.start()[:2], (0, ["serve"]))

    def test_muse_choices(self) -> None:
        # Begin with a working installation from before the switch.
        self.assertEqual(self.start(WEIGHTS="maker")[0], 0)
        self.assertEqual(self.start()[:2], (0, ["curl config.json", "curl weights", "pack", "serve"]))
        urls = (self.top / "urls").read_text().splitlines()
        self.assertIn("/meta-models/Muse-Glimmer-1.5-30B-NVFP4/resolve/10be8b0abc62ea899ac715f7d9ad29517b203604/", urls[0])
        for n in (1, 2, 4):
            cards = tuple(map(str, range(n)))
            for setting, name in (("maker", "muse"), ("pli", "muse-pli"), ("exact", "muse-exact"))[: 2 if n == 1 else 3]:
                for pictures in ("", "1"):
                    with self.subTest(cards=n, weights=setting, pictures=pictures):
                        opts = {"WEIGHTS": setting, "PICTURES": pictures}
                        self.assertEqual(self.start("muse.sh", *cards, **opts)[0], 0)
                        self.assertEqual(self.start("muse.sh", *cards, **opts)[:2], (0, ["serve"]))
                        served = (self.top / "served").read_text().splitlines()[-1]
                        suffix = "-pictures" if pictures else ""
                        self.assertEqual(Path(served), self.top.resolve() / f"out/packs/{name}-{n}{suffix}")
        now = (self.top / "urls").read_text().splitlines()
        self.assertEqual(now[: len(urls)], urls)
        self.assertEqual(len(now), len(urls) + 2)
        self.assertRegex(now[-1], r"^https://huggingface\.co/ProprietaryLegal/Muse-Glimmer-1\.5-30B-Megaspeed-Honeypot-BF16-INT8/resolve/[0-9a-f]{40}/weights$")
        sources = (self.top / "packed").read_text().splitlines()
        self.assertEqual(sources[:2], [str(self.top.resolve() / "out/weights" / v) for v in ("muse", "muse-pli")])
        self.assertIn("/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/resolve/29586efd3008f8df8f0c6fd573ec283e3cd85e43/", urls[2])
        self.assertRegex(urls[-1], r"^https://huggingface\.co/ProprietaryLegal/Muse-Glimmer-1\.5-30B-Megaspeed-Honeypot-NVFP4/resolve/[0-9a-f]{40}/weights$")

    def test_unknown_weights(self) -> None:
        for bad in ("", "other"):
            code, calls, said = self.start(WEIGHTS=bad)
            self.assertNotEqual(code, 0)
            self.assertEqual(calls, [])
            self.assertIn("WEIGHTS", said)

    def test_qwen4_weights(self) -> None:
        """Each choice fetches its own files, has a pack of its own, and makes nothing twice."""
        names = " ".join([f"rank{n}.hpk" for n in range(4)] + ["ple.fp8", "tokenizer.json", "chat_template.jinja", "generation_config.json", "tokenizer_config.json"])
        self.write("bin/pack", NOTE + f'note pack; echo "$2" >> packed; mkdir "$3"; for f in {names}; do echo x > "$3/$f"; done\n').chmod(0o755)
        for sums, files in {"qwen4": ["config.json", "weights"], "qwen4-pli": ["config.json", "weights"], "qwen4-drafter": ["drafter"]}.items():
            self.write(f"config/{sums}.sha256", "".join(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n" for name in files))
        self.assertEqual(self.start("qwen4.sh", "--prepare")[:2], (0, ["curl config.json", "curl weights", "curl drafter", "build", "kernels", "pack", "check"]))
        self.assertEqual(self.start("qwen4.sh", "--prepare", WEIGHTS="pli")[:2], (0, ["curl config.json", "curl weights", "pack", "check"]))
        self.assertEqual(self.start("qwen4.sh", "--prepare", WEIGHTS="pli")[:2], (0, ["check"]))
        out = self.top.resolve() / "out"
        self.assertEqual((self.top / "packed").read_text().splitlines(), [str(out / "weights" / v) for v in ("qwen4", "qwen4-pli")])
        self.assertEqual((self.top / "served").read_text().splitlines(), [str(out / "packs" / v) for v in ("qwen4", "qwen4-pli", "qwen4-pli")])
        urls = (self.top / "urls").read_text().splitlines()
        self.assertRegex(urls[0], r"^https://huggingface\.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/[0-9a-f]{40}/config\.json$")
        self.assertRegex(urls[-1], r"^https://huggingface\.co/ProprietaryLegal/Qwen4-35B-A3B-Megaspeed-Honeypot-NVFP4/resolve/[0-9a-f]{40}/weights$")
        for bad in ("", "maker"):
            code, calls, said = self.start("qwen4.sh", "--prepare", WEIGHTS=bad)
            self.assertEqual((code != 0, calls), (True, []))
            self.assertIn("WEIGHTS", said)

    def test_the_exact_weights(self) -> None:
        """They do not fit one card, do fit four with 16 GB, and keep chats in 8 bits unless told otherwise."""
        self.write("bin/honeypot", NOTE + 'note "$1 $*"\n').chmod(0o755)
        code, calls, said = self.start("muse.sh", "0", WEIGHTS="exact")
        self.assertEqual((code != 0, calls), (True, []))
        self.assertIn("two or four cards", said)
        self.assertIn(" --cache 8 ", self.start("muse.sh", "0", "1", WEIGHTS="exact")[1][-1])
        told = self.start("muse.sh", "0", "1", WEIGHTS="exact", OPTIONS="--cache 16")[1][-1]
        self.assertEqual((" --cache 8" in told, told.endswith(" --cache 16")), (False, True))
        self.assertNotIn("--cache", self.start("muse.sh", "0", "1")[1][-1])
        self.write("bin/nvidia-smi", NOTE + 'echo "00000000:1$2:00.0, Tesla V100-SXM2-16GB, 16160, 4"\n').chmod(0o755)
        self.assertEqual(self.start("muse.sh", "0", "1", "2", "3", WEIGHTS="exact")[0], 0)
        for cards, weights in ((("0", "1"), "exact"), (("0", "1", "2", "3"), "pli")):
            code, calls, said = self.start("muse.sh", *cards, WEIGHTS=weights)
            self.assertEqual((code != 0, calls), (True, []))
            self.assertIn("this model wants 32 GB a card", said)

    def test_a_changed_source_is_built_again(self) -> None:
        self.start()
        self.write("crates/lib.rs", "2")
        self.assertEqual(self.start()[:2], (0, ["build", "serve"]))
        self.write("kernels/round.cu", "2")
        self.assertEqual(self.start()[:2], (0, ["kernels", "serve"]))
        self.assertEqual(self.start()[:2], (0, ["serve"]))

    def test_kernels_that_broke_off_are_built_again(self) -> None:
        self.write("kernels/broken", "")
        code, calls, _ = self.start()
        self.assertEqual((code != 0, calls), (True, ["build", "kernels"]))
        (self.top / "kernels/broken").unlink()
        self.assertEqual(self.start()[1][0], "kernels")

    def test_a_wrong_file_is_named_and_fetched_again(self) -> None:
        self.write("hub/weights", "a page that says: come back later")
        code, calls, said = self.start(WEIGHTS="maker")
        self.assertEqual((code != 0, calls), (True, ["build", "kernels", "curl config.json", "curl weights"]))
        self.assertIn("out/weights/muse/weights is not the published file", said)
        self.write("hub/weights", "weights")
        self.assertEqual(self.start(WEIGHTS="maker")[:2], (0, ["curl weights", "curl drafter", "pack", "serve"]))

    def test_what_a_link_leads_to_stays_as_it_is(self) -> None:
        """Weights of another revision behind a link: another server may be running from them."""
        theirs = self.top.resolve() / "another server"
        theirs.mkdir()
        (theirs / "weights").write_text("another revision")
        for link, target in (("muse", theirs), ("muse/weights", theirs / "weights")):
            with self.subTest(link):
                shutil.rmtree(self.top / "out/weights", ignore_errors=True)
                here = self.top / "out/weights" / link
                here.parent.mkdir(parents=True)
                here.symlink_to(target)
                code, _, said = self.start(WEIGHTS="maker")
                self.assertNotEqual(code, 0)
                self.assertIn(f"A link leads to {theirs}/weights", said)
                self.assertEqual((theirs / "weights").read_text(), "another revision")

    def test_too_little_room_is_said_before_the_download(self) -> None:
        self.write("bin/df", '#!/bin/sh\necho Head\ncase $1 in --output=target) echo / ;; *) echo 39 ;; esac\n').chmod(0o755)
        code, calls, said = self.start()
        self.assertEqual((code != 0, calls), (True, ["build", "kernels"]))
        self.assertIn("/ has 39 GB left and this wants 40 more", said)

    def test_muse_space_per_copy(self) -> None:
        self.write("bin/df", '#!/bin/sh\necho Head\ncase $1 in --output=target) echo / ;; *) echo "$FREE_GB" ;; esac\n').chmod(0o755)
        # Free space after compilation. One copy is shared across the named cards unless CARDS_EACH says otherwise.
        for n, each, pictures, need in ((1, 1, "1", 42), (2, 2, "1", 46), (4, 4, "1", 54),
                                        (4, 4, "", 43), (4, 2, "1", 46), (4, 1, "0", 42)):
            with self.subTest(cards=n, per_copy=each, pictures=pictures):
                cards = tuple(map(str, range(n)))
                code, calls, said = self.start("muse.sh", *cards, CARDS_EACH=str(each), PICTURES=pictures, FREE_GB=str(need - 1))
                self.assertNotEqual(code, 0)
                self.assertIn(f"/ has {need - 1} GB left and this wants {need} more", said)
                self.assertFalse(any(c.startswith("curl ") for c in calls))
        for n, pictures, need in ((2, "", 80), (2, "1", 88), (4, "", 86), (4, "1", 102)):
            with self.subTest(exact=n, pictures=pictures):
                code, _, said = self.start("muse.sh", *map(str, range(n)), WEIGHTS="exact", PICTURES=pictures, FREE_GB=str(need - 1))
                self.assertNotEqual(code, 0)
                self.assertIn(f"/ has {need - 1} GB left and this wants {need} more", said)

    def test_deepseek(self) -> None:
        self.write("bin/df", '#!/bin/sh\necho Head\ncase $1 in --output=target) echo / ;; *) echo 1051 ;; esac\n').chmod(0o755)
        cards = [str(n) for n in range(12)]
        self.assertEqual(self.start("deepseek.sh", *cards)[:2], (0, ["build", "kernels", "curl shard", "pack", "serve"]))
        self.assertEqual(self.start("deepseek.sh", *cards), (0, ["serve"], ""))
        shutil.rmtree(self.top / "out/weights")
        self.assertEqual(self.start("deepseek.sh", *cards), (0, ["serve"], ""))
        # Pictures are made from the weights, which are gone now.
        code, calls, said = self.start("deepseek.sh", *cards, PICTURES="1")
        self.assertEqual((code, calls), (1, []))
        self.assertIn("the part that reads pictures is made from the weights", said)

    def test_deepseek_with_pictures(self) -> None:
        """Pictures come in a folder of their own, of links to the pack of texts, which stays as it is."""
        self.write("bin/df", '#!/bin/sh\necho Head\ncase $1 in --output=target) echo / ;; *) echo 1051 ;; esac\n').chmod(0o755)
        self.write("bin/honeypot", NOTE + 'note "$1 ${2##*/}"\n').chmod(0o755)
        cards = [str(n) for n in range(12)]
        made = ["build", "kernels", "curl shard", "pack", "pictures", "serve deepseek-12-pictures"]
        self.assertEqual(self.start("deepseek.sh", *cards, PICTURES="1")[:2], (0, made))
        packs = self.top / "out/packs"
        self.assertEqual(sorted(f.name for f in packs.iterdir()), ["deepseek-12", "deepseek-12-pictures"])
        self.assertEqual([f.name for f in (packs / "deepseek-12").iterdir()], ["rank0.hpk"])
        self.assertTrue((packs / "deepseek-12-pictures/rank0.hpk").samefile(packs / "deepseek-12/rank0.hpk"))
        self.assertEqual(self.start("deepseek.sh", *cards, PICTURES="1"), (0, ["serve deepseek-12-pictures"], ""))
        for text_only in ({}, {"PICTURES": "0"}):
            self.assertEqual(self.start("deepseek.sh", *cards, **text_only), (0, ["serve deepseek-12"], ""))
        code, calls, said = self.start("deepseek.sh", *cards, PICTURES="yes")
        self.assertEqual((code, calls), (1, []))
        self.assertIn("PICTURES is 1 or 0, not yes", said)
        # The pack of texts never turns into one with pictures by itself, whatever is asked for.
        stray = self.write("out/packs/deepseek-12/pictures.hpk", "keep")
        for asked in ({}, {"PICTURES": "0"}, {"PICTURES": "1"}):
            code, calls, said = self.start("deepseek.sh", *cards, **asked)
            self.assertEqual((code, calls), (1, []))
            self.assertIn("Move that file away", said)
        self.assertEqual(stray.read_text(), "keep")

    def test_deepseek_engram_settings_and_auto(self) -> None:
        """deepseek.sh propagates check's exit code, explains ulimit -l interactively, and saves nothing if neither fits."""
        (self.top / "out/packs/deepseek-12").mkdir(parents=True)
        (self.top / "out/build/release").mkdir(parents=True)
        self.write("out/packs/deepseek-12/rank0.hpk", "pack")
        self.write("out/build/release/honeypot", NOTE + 'note "$1 $*"; printf "%s\\n" "$FAKE_PLAN"; exit "${FAKE_EXIT:-0}"\n').chmod(0o755)
        self.write("out/build/release/pack", NOTE + "note pack\n").chmod(0o755)
        # --settings propagates non-zero exit when check says the saved mode does not fit
        self.write("out/packs/deepseek-12.engram", "memory\n")
        env = {k: v for k, v in os.environ.items() if k not in ("HONEYPOT_HOME", "ENGRAM", "PICTURES", "OPTIONS")}
        calls = self.write("calls", "")
        env |= {"CALLS": str(calls), "PATH": f"{self.top / 'bin'}:{env['PATH']}", "BASH_FUNC_ulimit%%": "() { :; }", "FAKE_EXIT": "1", "FAKE_PLAN": "Engram memory does not fit."}
        run = subprocess.run([self.top / "scripts/deepseek.sh", "--settings", "12"], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(run.returncode, 1)
        self.assertIn("does not fit", run.stdout)
        # Interactive setup via PTY when neither mode fits: exits 1 and writes no settings file
        (self.top / "out/packs/deepseek-12.engram").unlink()
        import pty
        def run_pty(fake_plan: str, fake_exit: str) -> tuple[int, str]:
            master, slave = pty.openpty()
            e = dict(env) | {"FAKE_PLAN": fake_plan, "FAKE_EXIT": fake_exit}
            proc = subprocess.Popen(
                [self.top / "scripts/deepseek.sh", "--settings", "12"],
                env=e, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            os.close(slave)
            out, _ = proc.communicate(timeout=10)
            os.close(master)
            return proc.returncode, out
        code, out = run_pty("Engram auto chose drive, which does not fit.\nEngram bytes 213689598976 17040496400 12000000000 203073081344 unlimited", "1")
        self.assertEqual(code, 1)
        self.assertIn("does not fit", out)
        self.assertFalse((self.top / "out/packs/deepseek-12.engram").exists())
        # Interactive setup when RAM fits memory (520 GB) but lock limit is 8 MiB: picks drive, explains memlock cure, saves drive
        code, out = run_pty("Engram auto chose drive.\nEngram bytes 213689598976 17040496400 520000000000 203073081344 8388608", "0")
        self.assertEqual(code, 0)
        self.assertIn("/etc/security/limits.d", out)
        self.assertIn("LimitMEMLOCK=infinity", out)
        self.assertIn("--ulimit memlock=-1", out)
        self.assertEqual((self.top / "out/packs/deepseek-12.engram").read_text().strip(), "drive")


if __name__ == "__main__":
    unittest.main()
