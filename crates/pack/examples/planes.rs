// SPDX-License-Identifier: Apache-2.0
//! planes SOURCE RANK OUT [NAME ...]: the made spans of one of twelve ranks, each to a file of its name in OUT (all without a NAME).
//! `experts:LAYER:E`: an expert's panels, up then down, as the writer lays them. tests/planes.py compares them.
use pack::planes::{Published, Quarters};
use pack::{Rank, deepseek, safetensors::Checkpoint};
use std::{env, error::Error, fs, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [source, rank, out, names @ ..] = &args[..] else { return Err("planes SOURCE RANK OUT [NAME ...]".into()) };
    let (source, out) = (Path::new(source), Path::new(out));
    let config = json::parse(&fs::read(source.join("config.json"))?)?;
    let sizes = deepseek::Sizes::read(config.at("config").object()?)?;
    let image = deepseek::Image::with_planes(&sizes, Rank::new(rank.parse()?, 12)?)?;
    let (published, beside) = (Checkpoint::open(source)?, Quarters::open(source)?);
    let lane = image.rank.index() % 4;
    fs::create_dir_all(out)?;
    for stripe in &image.stripes {
        if let deepseek::Source::Made(bundle) = stripe.source
            && (names.is_empty() || names.contains(&stripe.name))
        {
            let start = std::time::Instant::now();
            let made = bundle.make(lane, Published(&published))?;
            println!("{} {} bytes in {:.2} s", stripe.name, made.len(), start.elapsed().as_secs_f64());
            fs::write(out.join(&stripe.name), made)?;
        }
    }
    for (i, e) in names.iter().filter_map(|n| n.strip_prefix("experts:")?.split_once(':')) {
        let layer: usize = i.parse()?;
        let of = if layer < 40 { format!("layers.{layer}") } else { format!("mtp.{}", layer - 40) };
        let mut data = Vec::new();
        for part in ["w1.weight", "w3.weight", "w1.scale", "w3.scale", "w2.weight", "w2.scale"] {
            let stripe = image.get(&format!("{of}.ffn.experts.{e}.{part}"))?;
            let at = data.len();
            data.resize(at + stripe.bytes(), 0);
            image.read_expert(stripe, &published, beside.as_ref(), &mut data[at..])?;
        }
        println!("expert {e} of layer {i}: {} bytes", data.len());
        fs::write(out.join(format!("experts.{i}.{e}")), data)?;
    }
    Ok(())
}
