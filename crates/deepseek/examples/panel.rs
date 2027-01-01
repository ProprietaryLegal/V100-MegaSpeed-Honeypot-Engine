// SPDX-License-Identifier: Apache-2.0
//! Take one checked TP4 panel through the same loader as the serving rank.
//! Used by tests/mapped.py with a captured twelve-card round.
use pack::{
    Pack,
    deepseek::{recut::Panels, words::LAYER},
};
use std::{
    env,
    fs::File,
    io::{self, Write},
    path::Path,
};

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [folder, rank, layer, output] = args.as_slice() else {
        return Err(io::Error::other("usage: panel PACK RANK LAYER NEW_FILE"));
    };
    let rank: usize = rank.parse().map_err(io::Error::other)?;
    let layer = layer.parse().map_err(io::Error::other)?;
    let root = Path::new(folder);
    let image = Pack::open(root.join(format!("rank{rank}.hpk")))?;
    if image.head().rank.index() != rank {
        return Err(io::Error::other("wrong resident rank"));
    }
    let mut reader = Panels::open(root, image.head())?;
    let mut data = vec![0; LAYER];
    reader.layer(layer, &mut data)?;
    File::create_new(output)?.write_all(&data)
}
