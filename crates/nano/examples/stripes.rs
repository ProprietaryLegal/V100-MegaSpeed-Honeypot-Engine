// SPDX-License-Identifier: Apache-2.0
//! Read every extent, then emit selected rank slices for an independent reader.
use pack::{
    Rank,
    nano::{Image, Sizes, Storage},
    safetensors::Checkpoint,
};
use std::{fs, io::Write, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let root = args.next().ok_or("source folder required")?;
    let out = args.next().ok_or("new output folder required")?;
    let mut chosen = std::collections::BTreeSet::from([0, 9, 511]);
    if let Some(path) = args.next() {
        for id in fs::read_to_string(path)?.split_whitespace() {
            let e = id.parse::<usize>()?;
            assert!(e < 512);
            chosen.insert(e);
        }
    }
    let raw = json::parse(&fs::read(root.join("params.json"))?)?;
    let config = raw.at("params").object()?;
    let sizes = Sizes::read(config)?;
    let mut broken = config.clone();
    broken.set("n_layers", 40);
    assert!(Sizes::read(&broken).is_err());
    let cp = Checkpoint::open(root)?;
    fs::create_dir(&out)?;
    for cards in [2, 4] {
        for r in 0..cards {
            let image = Image::new(&sizes, Rank::new(r, cards)?)?;
            image.check(&cp)?;
            let sum = |k| image.planes.iter().filter(|p| p.storage == k).map(|p| p.bytes).sum::<usize>();
            assert_eq!(sum(Storage::Codes) * cards, 29 * 512 * 768 * 4096);
            assert_eq!(sum(Storage::Scales) * cards, 29 * 512 * 768 * 4096 / 16);
            println!(
                "TP{cards} rank{r} planes {} half {} float {} MX {} scales {} image {}",
                image.planes.len(),
                sum(Storage::Half),
                sum(Storage::Float),
                sum(Storage::Codes),
                sum(Storage::Scales),
                image.bytes
            );
            if cards == 2 {
                continue;
            }
            let mut file = fs::File::create_new(out.join(format!("rank{r}.bin")))?;
            let (mut start, mut index, mut work) = (0usize, Vec::new(), Vec::new());
            for p in image.planes {
                let key = &p.name;
                let include = key.starts_with("layers.0.")
                    || key.starts_with("layers.2.")
                    || key.starts_with("layers.1.")
                    || key.starts_with("layers.3.")
                    || key.starts_with("layers.4.")
                    || key.starts_with("layers.5.")
                    || key.starts_with("layers.7.")
                    || key.starts_with("mtp");
                if !include {
                    continue;
                }
                if let Some((layer, rest)) = key.split_once(".experts.") {
                    let e = rest.split_once('.').unwrap().0.parse::<usize>()?;
                    if !(matches!(e, 0 | 9 | 511) || (layer == "layers.5" && chosen.contains(&e))) {
                        continue;
                    }
                }
                let src = p.tensor(&cp)?;
                let mut buf = vec![0u8; p.bytes.min(4 * 1024 * 1024 - 256)];
                let mut at = 0;
                while at < p.bytes {
                    let len = buf.len().min(p.bytes - at);
                    p.fill(src, at, &mut buf[..len], &mut work)?;
                    file.write_all(&buf[..len])?;
                    at += len;
                }
                index.push(json::object! {"name"=>p.name,"start"=>start,"bytes"=>p.bytes});
                start += p.bytes;
            }
            fs::write(out.join(format!("rank{r}.json")), json::Value::List(index).to_string())?;
        }
    }
    Ok(())
}
