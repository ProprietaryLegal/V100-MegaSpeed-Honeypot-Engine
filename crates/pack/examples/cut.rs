// SPDX-License-Identifier: Apache-2.0
//! cut PACK_FILE OUT_FOLDER LAYERS: a pack with only the first so many layers of a model, for tests on a card that cannot hold all of it. What it says is no language,
//! but every step on the way to it is the real one. The drafter stays behind.
use json::Value;
use pack::{ALIGN, BLOCK, Crc32c, Head, Pack, STEP};
use std::fs::File;
use std::io::{Error, Result, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [from, out, layers] = &arguments[..] else { return Err(Error::other("cut PACK_FILE OUT_FOLDER LAYERS")) };
    let layers: usize = layers.parse().map_err(Error::other)?;
    let pack = Pack::open(from)?;
    let old = pack.head();
    let stays = |name: &str| match name.strip_prefix("layers.").and_then(|rest| rest.split('.').next()) {
        Some(layer) => layer.parse::<usize>().is_ok_and(|layer| layer < layers),
        None => !name.starts_with("dflash2."),
    };
    let source = File::open(from)?;
    let (mut data, mut tensors) = (vec![], vec![]);
    for tensor in old.tensors.iter().filter(|tensor| stays(&tensor.name)) {
        data.resize(data.len().next_multiple_of(ALIGN), 0u8);
        let offset = data.len();
        data.resize(offset + tensor.bytes, 0);
        source.read_exact_at(&mut data[offset..], (pack.data_offset() + tensor.offset) as u64)?;
        tensors.push(pack::Weight { offset, ..tensor.clone() });
    }
    data.resize(data.len().next_multiple_of(STEP), 0);

    let mut sizes = old.sizes.clone();
    sizes.set("num_hidden_layers", layers);
    for name in ["layer_types", "layer_rope_theta"] {
        let Some(Value::List(all)) = old.sizes.get(name) else { return Err(Error::other(format!("no list {name}"))) };
        sizes.set(name, all[..layers].to_vec());
    }
    let crc = Crc32c::new()?;
    let head = Head {
        sizes,
        drafter: None,
        data_bytes: data.len(),
        crc32c: data.chunks(BLOCK).map(|block| crc.checksum(block)).collect(),
        tensors,
        ..old.clone()
    };
    let json = head.json().to_string().into_bytes();
    let mut first = b"HONEYPK\0".to_vec();
    for word in [1, json.len() as u32, crc.checksum(&json), 0] {
        first.extend(word.to_le_bytes());
    }
    first.extend(json);
    first.resize(first.len().next_multiple_of(STEP), 0);
    let out = Path::new(out);
    std::fs::create_dir_all(out)?;
    let file = out.join("rank0.hpk");
    let mut to = File::create_new(&file)?;
    to.write_all(&first)?;
    to.write_all(&data)?;
    to.sync_all()?;
    for name in [&old.tokenizer, &old.chat_form] {
        std::fs::copy(Path::new(from).with_file_name(name), out.join(name))?;
    }
    println!("{}: {} layers, {} bytes", file.display(), layers, Pack::open(&file)?.head().data_bytes);
    Ok(())
}
