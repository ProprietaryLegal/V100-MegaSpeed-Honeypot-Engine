// SPDX-License-Identifier: Apache-2.0
//! Binary bridge for the independent Pillow / Transformers comparisons.
use images::{Filter, Limits, decode, muse, scale};
use std::{
    io::{self, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let file = std::fs::read(args.first().ok_or("missing image path")?)?;
    let mut pic = decode(&file, Limits::default())?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    match args.get(1).map(String::as_str) {
        Some("bench") => {
            let mut times = vec![];
            for _ in 0..15 {
                let start = Instant::now();
                let image = std::hint::black_box(decode(&file, Limits::default())?);
                times.push(start.elapsed().as_micros());
                drop(image);
            }
            times.sort();
            println!(
                "{} {}x{} median {} us, runs {:?}",
                args[0],
                pic.width(),
                pic.height(),
                times[7],
                times
            );
            return Ok(());
        }
        Some("muse") => {
            let input = muse::prepare(&pic)?;
            let size = [input.columns * 28, input.rows * 28];
            for v in size
                .iter()
                .chain(&input.windows)
                .chain(&input.inverse)
                .chain(input.positions.iter().flatten())
                .chain(&input.words)
            {
                out.write_all(&v.to_le_bytes())?;
            }
            for patch in input.patches {
                for c in patch {
                    out.write_all(&c.to_le_bytes())?;
                }
            }
            return Ok(());
        }
        Some(method) => {
            let filter = match method {
                "BICUBIC" => Filter::Bicubic,
                "BILINEAR" => Filter::Bilinear,
                "LANCZOS" => Filter::Lanczos,
                _ => return Err("unknown resize filter".into()),
            };
            pic = scale(&pic, args[2].parse()?, args[3].parse()?, filter)?;
        }
        None => {}
    }
    out.write_all(&(pic.width() as u32).to_le_bytes())?;
    out.write_all(&(pic.height() as u32).to_le_bytes())?;
    out.write_all(pic.rgb())?;
    out.flush()?;
    Ok(())
}
