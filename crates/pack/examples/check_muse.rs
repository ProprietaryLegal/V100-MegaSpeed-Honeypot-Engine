// SPDX-License-Identifier: Apache-2.0
//! check_muse ORIGINAL MIX PACK [--spoil]. Reopen every exact layer projection on every rank.
use pack::safetensors::{Checkpoint, Dtype};
use pack::{Layout, Pack};
use std::io::{Error, Result};
use std::path::Path;

/// The inverse of the three words in docs/formats.md, in original input order.
fn open([x, y, z]: [u32; 3]) -> [u16; 8] {
    let pairs = [
        x & 0xa7e0a7e0 | z & 0x18181818,
        x.rotate_right(8) & 0x1f581f58 | z & 0xa0a0a0a0,
        y & 0xa7e0a7e0 | z.rotate_left(2) & 0x18181818,
        y.rotate_right(8) & 0x1f581f58 | z.rotate_right(1) & 0xa0a0a0a0,
    ];
    std::array::from_fn(|i| (pairs[i / 2] >> (16 * (i % 2))) as u16)
}

fn value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn check(
    name: &str,
    source: &[u8],
    shape: &[usize],
    pack: &Pack,
    spoil: bool,
) -> Result<(usize, usize)> {
    let t = pack.head().weight(name)?;
    let Layout::Fp12 { by, parts } = t.layout else {
        return Err(Error::other(format!("{name} expected fp12")));
    };
    let mut bytes = pack.weight(name)?;
    if spoil {
        bytes[0] ^= 0x80;
    }
    let rank = pack.head().rank;
    let (cards, r) = (rank.count(), rank.index());
    let (height, stride) = (shape[0], shape[1]);
    let (rows, width, first, column) =
        if name.ends_with(".down_proj.weight") || name.ends_with(".o_proj.weight") {
            (height, stride / cards, 0, r * (stride / cards))
        } else if name.ends_with(".k_proj.weight") || name.ends_with(".v_proj.weight") {
            let heads = cards.min(2);
            (
                height / heads,
                stride,
                r * heads / cards * (height / heads),
                0,
            )
        } else if name == "lm_head.weight" {
            let padded = height.next_multiple_of(256) / cards;
            (padded, stride, r * padded, 0)
        } else {
            (height / cards, stride, r * (height / cards), 0)
        };
    assert_eq!(t.shape, [rows, width]);
    assert_eq!(bytes.len(), rows * width * 3 / 2);
    let (span, step) = (width / parts, 2.0_f32.powi(i32::from(by) - 24));
    let mut rounded = 0;
    // Evaluate each possible half pattern in units of the smallest representable weight.
    let units: Vec<f32> = (0..=u16::MAX)
        .map(|bits| {
            let e = i32::from(bits >> 10 & 31);
            let fraction = f32::from(bits & 1023) / 1024.;
            let mantissa = if e == 0 { fraction } else { 1. + fraction };
            let magnitude = mantissa * 2.0_f32.powi(e.max(1) + 6);
            if bits & 0x8000 == 0 {
                magnitude
            } else {
                -magnitude
            }
        })
        .collect();
    for n in 0..rows {
        let row = (first + n) * stride + column;
        for k in (0..width).step_by(8) {
            let (part, inside) = (k / span, k % span);
            let unit = span / 32 * (parts / 4 * (n / 8) + part / 4) + inside / 32;
            let lane = n % 4 + 4 * (part % 4) + 16 * (n % 8 / 4);
            let words = std::array::from_fn(|j| {
                let w = 3 * (inside % 32 / 8) + j;
                let at = 16 * (32 * (3 * unit + w / 4) + lane) + 4 * (w % 4);
                u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            });
            for (j, half) in open(words).into_iter().enumerate() {
                let pos = 2 * (row + k + j);
                let x = if name == "lm_head.weight" && first + n >= height {
                    0.
                } else {
                    value(u16::from_le_bytes([source[pos], source[pos + 1]]))
                };
                let actual = units[usize::from(half)] * step;
                let want = if x.abs() >= 128. * step {
                    x
                } else {
                    (x / step).round_ties_even() * step
                };
                if actual.to_bits() != want.to_bits() {
                    return Err(Error::other(format!(
                        "{name} rank {r}, row {n} input {}: {x} should give {want}, got {actual}",
                        k + j
                    )));
                }
                rounded += usize::from(actual.to_bits() != x.to_bits());
            }
        }
    }
    Ok((rows * width, rounded))
}

fn check_eight(mixed: &Checkpoint, key: &str, name: &str, packs: &[Pack], spoil: bool) -> Result<usize> {
    let read = |suffix| -> Result<Vec<u8>> {
        let source = mixed.get(&format!("{key}_{suffix}"))?;
        let mut bytes = vec![0; source.extent.bytes];
        source.read_at(0, &mut bytes)?;
        Ok(bytes)
    };
    let codes = read("packed")?;
    let scales = read("scale")?;
    let cards = packs.len();
    for (rank, pack) in packs.iter().enumerate() {
        let t = pack.head().weight(name)?;
        let [n, k] = t.shape[..] else { return Err(Error::other("W8 needs a matrix")) };
        let down = name.ends_with(".down_proj.weight");
        let stride = if down { k * cards } else { k };
        let origin = rank * if down { k } else { n * k };
        let mut data = pack.weight(name)?;
        assert_eq!(data.len(), n * k / 128 * 130);
        if spoil { data[0] ^= 1; }
        let span = if k % 512 == 0 { k / 16 } else { k / 12 };
        for row in 0..n {
            let start = row / 8 * 65 * k / 8;
            for col in (0..k).step_by(128) {
                let at = start + 8 * k + col / 128 * 16 + row % 8 * 2;
                let bits = u16::from_le_bytes(data[at..at + 2].try_into().unwrap());
                let e = (bits >> 10) as i32;
                let scale = f32::from((bits & 1023) + if e == 0 { 0 } else { 1024 }) * 2f32.powi(e.max(1) - 25);
                let want = (origin + row * stride + col) / 64;
                assert_eq!(scale, 128. * value(u16::from_le_bytes(scales[want..want+2].try_into().unwrap())));
            }
            for col in (0..k).step_by(16) {
                let part = col / span;
                let unit = part / 4 * (span / 32) + col % span / 32;
                let lane = row % 4 + part % 4 * 4 + row % 8 / 4 * 16;
                let at = start + unit * 1024 + col / 16 % 2 * 512 + lane * 16;
                let want = origin + row * stride + col;
                assert_eq!(&data[at..at+16], &codes[want..want+16], "{name} rank {rank} row {row} input {col}");
            }
        }
    }
    Ok(codes.len())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let spoil = args.len() == 4 && args[3] == "--spoil";
    let bad_eight = args.len() == 4 && args[3] == "--spoil-eight";
    if args.len() != 3 && !spoil && !bad_eight {
        return Err(Error::other("check_muse ORIGINAL MIX PACK [--spoil | --spoil-eight]"));
    }
    let original = Checkpoint::open(&args[0])?;
    let mixed = Checkpoint::open(&args[1])?;
    let rank = |i| Pack::open(Path::new(&args[2]).join(format!("rank{i}.hpk")));
    let cards = rank(0)?.head().rank.count();
    let packs = (0..cards).map(rank).collect::<Result<Vec<_>>>()?;
    let (mut exact, mut quantized, mut count, mut rounded) = (0, 0, 0, 0);
    let (mut eight, mut codes) = (0, 0);
    for (key, t) in original.iter() {
        let name = if key == "lm_head.weight" {
            key.to_owned()
        } else if key.starts_with("model.language_model.layers.") && key.ends_with("_proj.weight") {
            key.trim_start_matches("model.language_model.").to_owned()
        } else {
            continue;
        };
        if mixed.iter().any(|(n, _)| n.strip_suffix("_packed") == Some(key)) {
            codes += check_eight(&mixed, key, &name, &packs, bad_eight)?;
            eight += 1;
            continue;
        }
        if mixed.get(key)?.extent.dtype == Dtype::U8 {
            for pack in &packs {
                assert!(matches!(
                    pack.head().weight(&name)?.layout,
                    Layout::Qpn2 { .. }
                ));
            }
            quantized += 1;
            continue;
        }
        assert_eq!(mixed.get(key)?.extent.dtype, Dtype::BF16);
        let mut data = vec![0; t.extent.bytes];
        t.read_at(0, &mut data)?;
        let largest = data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b) & 0x7fff)
            .max()
            .unwrap();
        let by = (0..=18)
            .find(|e| value(largest) < 2.0_f32.powi(*e - 2))
            .unwrap();
        for (i, pack) in packs.iter().enumerate() {
            assert_eq!(pack.head().rank.index(), i);
            assert!(
                matches!(pack.head().weight(&name)?.layout, Layout::Fp12 { by: e, .. } if i32::from(e) == by)
            );
            let (size, changed) = check(&name, &data, &t.extent.shape, pack, spoil)?;
            count += size;
            rounded += changed;
        }
        exact += 1;
        if exact % 25 == 0 {
            println!("{exact} matrices checked");
        }
    }
    assert_eq!(exact + quantized + eight, 417);
    assert!(exact > 0);
    if bad_eight && eight == 0 {
        return Err(Error::other("no W8 matrix to damage"));
    }
    println!("{eight} W8 matrices, {codes} codes and {} scales checked.", codes / 128);
    println!(
        "{cards} ranks, {exact} fp12, {quantized} NVFP4. {count} weights checked, {rounded} rounded."
    );
    Ok(())
}
