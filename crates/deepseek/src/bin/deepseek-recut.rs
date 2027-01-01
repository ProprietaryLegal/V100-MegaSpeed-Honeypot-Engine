// SPDX-License-Identifier: Apache-2.0
use std::{env, io, path::Path};

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (source, output, cards) = match args.as_slice() {
        [source, output] => (source, output, 8),
        [source, output, count] if count == "4" => (source, output, 4),
        [source, output, count] if count == "8" => (source, output, 8),
        [source, output, count] if count == "12" => (source, output, 12),
        _ => {
            return Err(io::Error::other(
                "usage: deepseek-recut PACK12 NEW_PACK [4|8|12]",
            ));
        }
    };
    pack::deepseek::recut::from_twelve(Path::new(source), Path::new(output), cards)
}
