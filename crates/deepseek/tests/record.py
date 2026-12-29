# SPDX-License-Identifier: Apache-2.0
"""Tokenize 500,000 public words. This checks capacity, not retrieval quality."""
from array import array
from pathlib import Path
import subprocess
import sys
from tokenizers import Tokenizer

binary, original, reference = map(Path, sys.argv[1:4])
assert sys.byteorder == "little"
preamble = ("We the People of the United States, in Order to form a more perfect Union, "
            "establish Justice, insure domestic Tranquility, provide for the common defence, "
            "promote the general Welfare, and secure the Blessings of Liberty to ourselves and "
            "our Posterity, do ordain and establish this Constitution for the United States of America.")
words = preamble.split()
public = " ".join((words * (500000//len(words)+1))[:500000])
assert len(public.split()) == 500000
vocab = Tokenizer.from_file(str(original / "tokenizer.json"))
ids = vocab.encode(public, add_special_tokens=False).ids
assert vocab.decode(ids) == public
print("500000 words,", len(ids), "tokens,", 1048576-len(ids), "remaining before chat formatting")
path = reference / "preamble.bin"
with path.open("wb") as file:
    array("I", ids).tofile(file)
subprocess.run([binary, original, reference, "record"], check=True)
