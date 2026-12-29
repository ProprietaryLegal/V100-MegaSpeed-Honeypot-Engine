// SPDX-License-Identifier: Apache-2.0
//! Four real layers with the original output mixer and vocabulary head.
//! The fingerprint describes the source. test_layers distinguishes this image.
use pack::{ALIGN, BLOCK, Crc32c, Pack, STEP};
use std::{
    fs::File,
    io::{self, Write},
    os::unix::fs::FileExt,
    path::PathBuf,
};

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let source = args.next().expect("source rank0.hpk");
    let dest = args.next().expect("test rank0.hpk");
    let pack = Pack::open(&source)?;
    let file = File::open(&source)?;
    let mut head = pack.head().clone();
    assert_eq!(head.family, qwen4::FAMILY);
    assert!(matches!(head.rank.count(), 1 | 2 | 4));
    assert!(head.sizes.get("test_layers").is_none());
    head.sizes.set("test_layers", 4);
    head.sizes.set("host_tables", pack::qwen4::host_tables());
    let crc = Crc32c::new()?;
    let mut data = Vec::new();
    let mut block = vec![0; BLOCK];
    let mut loaded = None;
    head.tensors.retain(|t| match t.name.strip_prefix("layers.") {
        Some(s) => s.split('.').next().unwrap().parse::<usize>().unwrap() < 4,
        None => true,
    });
    for t in &mut head.tensors {
        data.resize(data.len().next_multiple_of(ALIGN), 0u8);
        let mut pos = t.offset;
        t.offset = data.len();
        let end = pos + t.bytes;
        while pos < end {
            let i = pos / BLOCK;
            let n = BLOCK.min(head.data_bytes - i * BLOCK);
            if loaded != Some(i) {
                file.read_exact_at(&mut block[..n], (pack.data_offset() + i * BLOCK) as u64)?;
                assert_eq!(crc.checksum(&block[..n]), head.crc32c[i], "bad source block {i}");
                loaded = Some(i);
            }
            let len = (end - pos).min(n - pos % BLOCK);
            data.extend_from_slice(&block[pos % BLOCK..pos % BLOCK + len]);
            pos += len;
        }
    }
    data.resize(data.len().next_multiple_of(STEP), 0);
    head.data_bytes = data.len();
    head.crc32c = data.chunks(BLOCK).map(|block| crc.checksum(block)).collect();
    let json = head.json().to_string();
    let mut buf = vec![0; (json.len() + 24).next_multiple_of(STEP)];
    buf[..8].copy_from_slice(b"HONEYPK\0");
    buf[8..12].copy_from_slice(&1u32.to_le_bytes());
    buf[12..16].copy_from_slice(&(json.len() as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&crc.checksum(json.as_bytes()).to_le_bytes());
    buf[24..24 + json.len()].copy_from_slice(json.as_bytes());
    let mut out = File::create_new(&dest)?;
    out.write_all(&buf)?;
    out.write_all(&data)?;
    out.sync_all()?;
    println!("four layers, {} bytes", Pack::open(dest)?.head().data_bytes);
    Ok(())
}
