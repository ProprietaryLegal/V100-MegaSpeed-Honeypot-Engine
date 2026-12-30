// SPDX-License-Identifier: Apache-2.0
//! Binary bridge for the independent Pillow / Transformers comparisons.
use images::{Filter, Limits, decode, deepseek, muse, scale};
use std::{
    io::{self, Read, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.get(1).is_some_and(|what| what == "deepseek-grids") {
        // sizes in, lines and columns of patches out
        let mut sizes = vec![];
        io::stdin().read_to_end(&mut sizes)?;
        let mut out = io::BufWriter::new(io::stdout().lock());
        for pair in sizes.as_chunks::<8>().0 {
            let [width, height] = [0, 4].map(|at| u32::from_le_bytes(pair[at..at + 4].try_into().unwrap()) as usize);
            let grid = deepseek::grid(width, height);
            for n in [grid.lines, grid.columns] {
                out.write_all(&(n as u32).to_le_bytes())?;
            }
        }
        return Ok(());
    }
    let file = std::fs::read(args.first().ok_or("missing image path")?)?;
    let limits = match args.get(1).map(String::as_str) {
        Some("deepseek" | "qwen4") => Limits { max_bytes: 1 << 30, max_pixels: 1 << 26, max_side: 1 << 20 },
        _ => Limits::default(),
    };
    let mut pic = decode(&file, limits)?;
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
        Some("qwen4") => {
            let input = images::qwen4::prepare(&pic)?;
            for n in [input.rows, input.columns] {
                out.write_all(&(n as u32).to_le_bytes())?;
            }
            out.write_all(input.patches.as_flattened())?;
            return Ok(());
        }
        Some("deepseek") => {
            let (grid, patches) = deepseek::prepare(&pic)?;
            for n in [grid.lines, grid.columns] {
                out.write_all(&(n as u32).to_le_bytes())?;
            }
            out.write_all(patches.as_flattened())?;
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
