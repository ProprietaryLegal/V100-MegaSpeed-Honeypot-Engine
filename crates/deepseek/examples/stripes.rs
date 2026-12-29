// SPDX-License-Identifier: Apache-2.0
//! Read actual rank stripes on demand. First check every header, including
//! the cold experts. No rank file is written by this check.
use pack::Rank;
use pack::deepseek::{Image, Sizes};
use pack::safetensors::Checkpoint;
use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let root = PathBuf::from(args.next().ok_or("expected source")?);
    let path = args.next().map(PathBuf::from);
    let donor = path.as_ref().map(Checkpoint::open).transpose()?;
    let cards = if donor.is_some() { 8 } else { 12 };
    let config = json::parse(&fs::read(root.join("config.json"))?)?;
    let mut obj = config.at("config").object()?.clone();
    let sizes = Sizes::read(&obj)?;
    if let Some(path) = path {
        sizes.check_mia(&json::parse(&fs::read(path.join("config.json"))?)?)?;
        let mut marker = [0; 4];
        let tensor = donor.as_ref().expect("Mia opened").get("layers.20.ffn.experts.0.w1.mul1")?;
        tensor.read_at(0, &mut marker)?;
        pack::deepseek::check_marker(marker)?;
        marker[0] ^= 1;
        assert!(pack::deepseek::check_marker(marker).is_err(), "spoiled EXL3 multiplier passed");
    }
    obj.set("pad_token_id", 1);
    assert!(Sizes::read(&obj).is_err(), "spoiled padding id passed");
    let checkpoint = Checkpoint::open(&root)?;
    let choices = if let Some(path) = args.next() {
        pack::deepseek::Choices::read(std::path::Path::new(&path))?
    } else if donor.is_some() {
        pack::deepseek::Choices::mia()
    } else {
        pack::deepseek::Choices::published()
    };
    let images = (0..cards)
        .map(|r| Image::with_choices(&sizes, Rank::new(r, cards)?, &choices))
        .collect::<io::Result<Vec<_>>>()?;
    for image in &images {
        image.check(&checkpoint, donor.as_ref())?;
        eprintln!(
            "rank {} {} stripes {} bytes",
            image.rank.index(),
            image.stripes.len(),
            image.bytes()
        );
    }
    let mut dst = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let (rank, key) = line.split_once(' ').ok_or("expected rank and key")?;
        let image = &images[rank.parse::<usize>()?];
        let s = image.get(key)?;
        let t = s.tensor(&checkpoint, donor.as_ref())?;
        dst.write_all(&(s.bytes() as u64).to_le_bytes())?;
        let mut buf = vec![0; 1_048_573]; // crosses partial rows and 32x32 scale boundaries
        for at in (0..s.bytes()).step_by(buf.len()) {
            let n = buf.len().min(s.bytes() - at);
            s.read(t, at, &mut buf[..n])?;
            dst.write_all(&buf[..n])?;
        }
        dst.flush()?;
    }
    Ok(())
}
