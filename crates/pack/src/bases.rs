// SPDX-License-Identifier: Apache-2.0
//! Bases (docs/formats.md, "Bases"). A quant may be rounded so that the scales of a matrix can be told from its codes and one byte a row, its base. Where a checkpoint keeps that promise the pack has
//! the bases besides, and a round need not read the scales. Where it does not, the pack is as it always was: nothing is refused, and nothing is changed.
use crate::layout::{Slice, even_odd, lane};
use crate::safetensors::{Checkpoint, Dtype, Tensor};
use crate::write::parallel;
use crate::{Layout, Pack, invalid};
use std::collections::BTreeMap;
use std::io::Result;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Groups that share a mix, the columns that they cover, and the bytes of their codes.
const FOUR: usize = 4;
pub(crate) const WIDE: usize = FOUR * 16;
const CODES: usize = WIDE / 2;
/// What a base can be: it and fifteen more are lawful scales (scales.rs).
const LEAST: u8 = 0x08;
const MOST: u8 = 0x7e - 15;

/// Four numbers from 0 to 15, one for each of four neighbouring groups of a row, that their codes make. `codes`: as a panel has them, two words of each group.
fn numbers(codes: &[u8; CODES]) -> [u8; FOUR] {
    const WORDS: [u32; 8] = [0x9e37_79b1, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f, 0x1656_67b1, 0xd6e8_feb9, 0xa076_1d65, 0xe703_7ed1];
    let mix = codes.as_chunks::<4>().0.iter().zip(WORDS).fold(0u32, |mix, (word, by)| mix.wrapping_add(u32::from_le_bytes(*word).wrapping_mul(by)));
    std::array::from_fn(|group| (mix >> (28 - 4 * group)) as u8 & 15)
}

/// The base that four neighbouring groups have in common. A group of zeros is the same number with any scale, so it asks for none.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Asks {
    None,
    One(u8),
    Two,
}

fn asked(codes: &[u8; CODES], scales: &[u8; FOUR]) -> Asks {
    let numbers = numbers(codes);
    let mut asks = Asks::None;
    for ((codes, scale), number) in codes.as_chunks::<8>().0.iter().zip(scales).zip(numbers) {
        if u64::from_le_bytes(*codes) & 0x7777_7777_7777_7777 == 0 {
            continue;
        }
        asks = asks.and(match scale.checked_sub(number) {
            Some(base @ LEAST..=MOST) => Asks::One(base),
            _ => Asks::Two,
        });
    }
    asks
}

impl Asks {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, one) | (one, Self::None) => one,
            (Self::One(a), Self::One(b)) if a == b => self,
            _ => Self::Two,
        }
    }
}

/// The bases of all matrices of a checkpoint that keep the promise, by the matrix's name and in the order of its rows.
pub(crate) fn all(source: &Checkpoint, workers: usize) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut all = BTreeMap::new();
    for (name, scales) in source.iter().filter(|(_, scales)| scales.extent.dtype == Dtype::E4M3) {
        let Some(matrix) = name.strip_suffix("_scale") else { continue };
        if let Some(bases) = of(source.get(matrix)?, scales, workers)? {
            all.insert(matrix.to_owned(), bases);
        }
    }
    Ok(all)
}

/// Nothing if one row does not keep the promise. The first of them ends the reading.
fn of(codes: Tensor<'_>, scales: Tensor<'_>, workers: usize) -> Result<Option<Vec<u8>>> {
    let (Dtype::U8, &[rows, half]) = (codes.extent.dtype, &codes.extent.shape[..]) else { return Ok(None) };
    if scales.extent.shape != [rows, half / 8] || !half.is_multiple_of(CODES) {
        return Ok(None);
    }
    const TOGETHER: usize = 32;
    let broken = AtomicBool::new(false);
    let parts = parallel(workers, rows.div_ceil(TOGETHER), |job, room: &mut (Vec<u8>, Vec<u8>)| {
        if broken.load(Relaxed) {
            return Ok(Vec::new());
        }
        let first = job * TOGETHER;
        let count = TOGETHER.min(rows - first);
        room.0.resize(count * half, 0);
        room.1.resize(count * half / 8, 0);
        codes.read_at(first * half, &mut room.0)?;
        scales.read_at(first * half / 8, &mut room.1)?;
        for word in room.0.as_chunks_mut::<8>().0 {
            *word = even_odd(u64::from_le_bytes(*word)).to_le_bytes();
        }
        let base = |(codes, scales): (&[u8], &[u8])| {
            let fours = codes.as_chunks::<CODES>().0.iter().zip(scales.as_chunks::<FOUR>().0);
            match fours.fold(Asks::None, |asks, (codes, scales)| if asks == Asks::Two { asks } else { asks.and(asked(codes, scales)) }) {
                Asks::None => Some(LEAST),
                Asks::One(base) => Some(base),
                Asks::Two => None,
            }
        };
        let bases = room.0.chunks(half).zip(room.1.chunks(half / 8)).map(base).collect::<Option<Vec<_>>>();
        broken.fetch_or(bases.is_none(), Relaxed);
        Ok(bases.unwrap_or_default())
    })?;
    Ok((!broken.into_inner()).then(|| parts.concat()))
}

/// Those of a card's rows, a byte a lane, panel after panel. Rows that only fill up a panel have codes of 0, so any base does.
pub(crate) fn of_panels(all: &[u8], slice: &Slice) -> Vec<u8> {
    let mut out = vec![LEAST; slice.rows];
    for (row, base) in slice.valid_rows().enumerate() {
        out[row / 32 * 32 + lane(row % 32)] = all[base];
    }
    out
}

impl Pack {
    /// Holds every scale that a pack says can be told from the codes against what they tell.
    pub fn check_bases(&self, readers: usize) -> Result<()> {
        let head = self.head();
        let mut panels = Vec::new();
        for codes in head.tensors.iter().filter(|t| matches!(t.layout, Layout::Qpn2 { .. })) {
            let Some(bases) = head.bases(&codes.name) else { continue };
            let scales = head.weight(&format!("{}_scale", codes.name))?;
            panels.extend(bases.step_by(32).enumerate().map(|(panel, bases)| (codes, scales, panel, bases)));
        }
        parallel(readers, panels.len(), |job, (codes, scales): &mut (Vec<u8>, Vec<u8>)| {
            let (matrix, its_scales, panel, at) = panels[job];
            let groups = matrix.shape[1] / 16;
            let mut bases = [0; 32];
            codes.resize(groups * 32 * 8, 0);
            scales.resize(groups * 32, 0);
            self.read_at(at, &mut bases)?;
            self.read_at(matrix.offset + panel * codes.len(), codes)?;
            self.read_at(its_scales.offset + panel * scales.len(), scales)?;
            let refuse = |lane, what: &str| Err(invalid(format!("{}: panel {panel}, lane {lane}: {what}; see docs/formats.md", matrix.name)));
            if let Some(lane) = bases.iter().position(|base| !(LEAST..=MOST).contains(base)) {
                return refuse(lane, &format!("no base is {:#04x}", bases[lane]));
            }
            for (four, (codes, scales)) in codes.chunks(FOUR * 32 * 8).zip(scales.chunks(FOUR * 32)).enumerate() {
                for (lane, base) in bases.into_iter().enumerate() {
                    let mut mine = [0; CODES];
                    for (group, to) in mine.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                        to.copy_from_slice(&codes[(group * 32 + lane) * 8..][..8]);
                    }
                    let asks = asked(&mine, &std::array::from_fn(|group| scales[group * 32 + lane]));
                    if asks != Asks::None && asks != Asks::One(base) {
                        return refuse(lane, &format!("the scales of groups {} to {} are not those that their codes tell", FOUR * four, FOUR * four + 3));
                    }
                }
            }
            Ok(())
        })
        .map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Split::{self, *};
    use crate::plan::{Plan, Source};
    use crate::{Crc32c, Rank, muse, write::write_rank};
    use std::os::unix::fs::FileExt;

    /// The number of one code in a group's two words (docs/formats.md, "Panels"), and by what it counts in the mix.
    fn by_hand(codes: &[u8; 64]) -> [u8; 4] {
        const PLACE: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        const K: [u64; 8] = [2654435761, 2246822519, 3266489917, 668265263, 374761393, 3605593785, 2692095333, 3875765969];
        let mut sum = 0u64;
        for (word, by) in K.into_iter().enumerate() {
            let value = (0..8).map(|nibble| u64::from(codes[word * 8 + PLACE[nibble]]) << (4 * nibble)).sum::<u64>();
            sum = (sum + value * by) % (1 << 32);
        }
        std::array::from_fn(|group| (sum >> (28 - 4 * group)) as u8 % 16)
    }

    /// Some codes without a pattern.
    fn some(seed: u64) -> [u8; 64] {
        let mut state = seed;
        std::array::from_fn(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 60) as u8
        })
    }

    fn in_panels(codes: &[u8; 64]) -> [u8; CODES] {
        let mut bytes = [0; CODES];
        for (byte, two) in bytes.iter_mut().zip(codes.chunks(2)) {
            *byte = two[0] | two[1] << 4;
        }
        for word in bytes.as_chunks_mut::<8>().0 {
            *word = even_odd(u64::from_le_bytes(*word)).to_le_bytes();
        }
        bytes
    }

    #[test]
    fn codes_tell_four_numbers() {
        for seed in 1..200 {
            assert_eq!(numbers(&in_panels(&some(seed))), by_hand(&some(seed)));
        }
        assert_eq!(numbers(&[0; CODES]), [0; 4]);
    }

    #[test]
    fn a_row_has_one_base_or_none() {
        let codes = in_panels(&some(7));
        let with = |base: u8| numbers(&codes).map(|n| base + n);
        for base in [LEAST, 0x40, MOST] {
            assert_eq!(asked(&codes, &with(base)), Asks::One(base));
        }
        assert_eq!(asked(&codes, &with(MOST + 1)), Asks::Two, "with fifteen more it would be no scale");
        assert_eq!(asked(&codes, &with(LEAST - 1)), Asks::Two, "below the smallest normal number");
        for group in 0..4 {
            let mut scales = with(0x40);
            scales[group] ^= 1;
            assert_eq!(asked(&codes, &scales), Asks::Two, "group {group} has another scale than its codes tell");
            let mut zeros = codes;
            zeros[group * 8..][..8].copy_from_slice(&[0x80, 0x08, 0, 0x88, 0, 0, 0, 0]); // 0 and -0
            let mut scales = numbers(&zeros).map(|n| 0x40 + n);
            scales[group] = 0;
            assert_eq!(asked(&zeros, &scales), Asks::One(0x40), "a group of zeros has any scale");
        }
        assert_eq!(asked(&[0; CODES], &[0, 9, 0, 0x7f]), Asks::None);
    }

    /// Matrices of a small checkpoint: name, rows, columns, split. Every row has a base of its own.
    const MATRICES: [(&str, usize, usize, Split); 4] = [("q", 128, 128, Outputs), ("k", 32, 128, Whole), ("o", 32, 128, Inputs), ("free", 32, 128, Whole)];

    fn base(matrix: usize, row: usize) -> u8 {
        LEAST + (31 * matrix + 7 * row) as u8 % (MOST - LEAST + 1)
    }

    /// As a checkpoint has them: the scales are what the codes tell, but for the last row of "free".
    fn checkpoint() -> Vec<u8> {
        let (mut entries, mut data) = (json::Object::default(), Vec::new());
        let mut add = |name: String, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>| {
            entries.set(name, json::object! { "dtype" => dtype, "shape" => shape, "data_offsets" => vec![data.len(), data.len() + bytes.len()] });
            data.extend(bytes);
        };
        for (i, (name, rows, columns, _)) in MATRICES.into_iter().enumerate() {
            let (mut codes, mut scales) = (Vec::new(), Vec::new());
            for (row, four) in (0..rows).flat_map(|row| (0..columns / 64).map(move |four| (row, four))) {
                let mine = some((1000 * i + 10 * row + four) as u64);
                codes.extend(mine.chunks(2).map(|two| two[0] | two[1] << 4));
                scales.extend(by_hand(&mine).map(|number| base(i, row) + number));
            }
            if name == "free" {
                *scales.last_mut().unwrap() ^= 1;
            }
            add(format!("{name}.weight"), "U8", vec![rows, columns / 2], codes);
            add(format!("{name}.weight_scale"), "F8_E4M3", vec![rows, columns / 16], scales);
            add(format!("{name}.weight_scale_2"), "F32", vec![], 0.5f32.to_le_bytes().to_vec());
        }
        let header = json::Value::Object(entries).to_string();
        [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &data].concat()
    }

    #[test]
    fn a_pack_has_the_bases_of_what_keeps_the_promise() {
        let folder = std::env::temp_dir().join(format!("honeypot-bases-{}", std::process::id()));
        std::fs::create_dir(&folder).unwrap();
        let file = folder.join("model.safetensors");
        std::fs::write(&file, checkpoint()).unwrap();
        let checkpoint = Checkpoint::open(&file).unwrap();
        let bases = all(&checkpoint, 2).unwrap();
        assert_eq!(bases.keys().collect::<Vec<_>>(), ["k.weight", "o.weight", "q.weight"]);
        let source = Source { config_name: "", config: json::Value::Null, raw: Vec::new(), checkpoint, bases };
        for (cards, card) in [(1, 0), (2, 0), (2, 1), (4, 3)] {
            let mut sizes = json::Object::default();
            sizes.set("cards", cards);
            let mut plan = Plan::new(muse::FAMILY, sizes, Rank::new(card, cards).unwrap());
            let mut section = plan.section(&source, "", "layer.");
            let [q, k, o, free] = MATRICES;
            section.panels(&[q, k]).unwrap();
            section.panels(&[o]).unwrap();
            section.panels(&[free]).unwrap();
            let path = folder.join(format!("{cards}-{card}"));
            write_rank(plan, &"0".repeat(64), &path, 2, Crc32c::new().unwrap()).unwrap();
            let pack = Pack::open(&path).unwrap();
            pack.check_scales(2).unwrap();
            pack.check_bases(2).unwrap();
            // Where a row stands in its panel is docs/formats.md's rule. The rows of q are shared out, and everybody has k whole.
            let lane = |row: usize| row / 32 * 32 + row % 4 + 4 * (row % 32 / 8) + 16 * (row / 4 % 2);
            let expect = |matrix: usize, first: usize, rows: usize| {
                let mut all = vec![0; rows];
                (0..rows).for_each(|row| all[lane(row)] = base(matrix, first + row));
                all
            };
            let has = |name: &str| {
                let place = pack.head().bases(name)?;
                let mut bytes = vec![0; place.len()];
                pack.read_at(place.start, &mut bytes).unwrap();
                Some(bytes)
            };
            assert_eq!(has("layer.q.weight"), Some(expect(0, 128 / cards * card, 128 / cards)));
            assert_eq!(has("layer.k.weight"), Some(expect(1, 0, 32)));
            // Of four cards each has 32 of o's columns: half of what four groups tell together.
            assert_eq!(has("layer.o.weight"), (cards < 4).then(|| expect(2, 0, 32)));
            assert_eq!(has("layer.free.weight"), None, "the last of its scales is not what its codes tell");
            // One wrong scale, and one that is no base.
            let at = |name: &str| pack.data_offset() + pack.head().weight(name).unwrap().offset;
            let broken = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            for (place, byte, why) in [
                (at("layer.k.weight_scale") + 5 * 32 + lane(9), 0x55, "layer.k.weight: panel 0, lane 5: the scales of groups 4 to 7 are not those that their codes tell"),
                (at("layer.q.weight_bases") + 128 / cards + 3, MOST + 1, "layer.k.weight: panel 0, lane 3: no base is 0x70"),
            ] {
                let whole = std::fs::read(&path).unwrap()[place];
                broken.write_all_at(&[byte], place as u64).unwrap();
                assert!(pack.check_bases(2).unwrap_err().to_string().starts_with(why), "{cards} cards, {why}");
                broken.write_all_at(&[whole], place as u64).unwrap();
            }
            pack.check_bases(2).unwrap();
            // A head may only give bases to a whole fused group.
            let place = pack.head().tensors.iter().position(|t| t.layout == Layout::Qpn2Bases).unwrap();
            for (name, rows) in [("layer.k.weight_bases", 32), ("layer.q.weight_bases", 128 / cards), ("layer.free.weight_scale_bases", 32)] {
                let mut head = pack.head().clone();
                (head.tensors[place].name, head.tensors[place].shape, head.tensors[place].bytes) = (name.into(), vec![rows], rows);
                assert_eq!(head.validate().unwrap_err().to_string(), format!("{name} are not the bases of a fused group"));
            }
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
