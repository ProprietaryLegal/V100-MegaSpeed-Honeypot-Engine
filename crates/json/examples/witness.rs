// SPDX-License-Identifier: Apache-2.0
//! One compact document per line, or one timed file. Compare with tests/witness.py.
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn main() -> io::Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    if let Some(path) = std::env::args_os().nth(1) {
        let bytes = std::fs::read(path)?;
        let start = Instant::now();
        let doc = json::parse(&bytes).unwrap();
        eprintln!("{}", start.elapsed().as_nanos());
        writeln!(out, "{doc}")?;
    } else {
        for line in io::stdin().lock().split(b'\n') {
            writeln!(out, "{}", json::parse(&line?).unwrap())?;
        }
    }
    out.flush()
}
