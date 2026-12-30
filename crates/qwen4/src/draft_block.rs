// SPDX-License-Identifier: Apache-2.0
//! The drafter over four cards in two launches for up to sixteen rows: what it keeps of a round's rows (`kernels/draft/qwen_past.cu`), and its five layers (`kernels/draft/qwen_block.cu`).
//!
//! The layers read the planes where the pack's bytes lie. Two of a layer's matrices stand behind what the cards have shared out among them, the heads and the gated columns: of these a card
//! wants all rows and the columns that belong to its own part, where the pack gives it some rows with all columns. That is as many bytes, so [`bind`] puts them in the same place.
use super::{Draft, Planes, TAP_BYTES, round::Writer};
use crate::{memory::Memory, round::Shape};
use doors::draft::{QwenBlock, QwenPast};
use model::{Lay, Spot, Step};
use pack::Pack;
use std::{fs::File, os::unix::fs::FileExt, path::Path};

/// Rows of a launch.
pub(super) const ROWS: i32 = 16;
const CARDS: usize = 4;
/// Rows of a matrix that one card's pack has.
const QUARTER: usize = 512;

pub(super) struct Together {
    layers: Spot,
    /// For the launch of the layers, and for the one before it that keeps the rows: what the cards tell each other, and what a card's blocks do.
    letters: [Letters; 2],
    /// The pack's name of each matrix that lies by columns, and its place.
    turned: Vec<(String, Spot)>,
}

#[derive(Clone, Copy)]
struct Letters {
    post: Spot,
    work: Spot,
}

impl Letters {
    /// This card's post or another's.
    fn on(&self, rank: pack::Rank, card: usize) -> Spot {
        let on = if card == rank.index() { doors::On::Here } else { doors::On::Peer(card as u8) };
        Spot { on, ..self.post }
    }

    fn posts(&self, rank: pack::Rank) -> [Spot; CARDS] {
        std::array::from_fn(|card| self.on(rank, card))
    }
}

impl Together {
    pub fn new(planes: &Planes, lay: &mut Lay, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Result<Self, String> {
        let first = planes["layers.0.input_layernorm.weight"];
        let layers = Spot { bytes: planes["norm.weight"].end() - first.at, ..first };
        if Some(layers.bytes) != QwenBlock::layers_bytes() {
            return Err(format!("the drafter's five layers have {} bytes from the first norm to the last", layers.bytes));
        }
        let turned: Vec<_> = (0..5)
            .flat_map(|i| ["self_attn.o_proj", "mlp.down_proj"].map(|name| format!("layers.{i}.{name}.weight")))
            .map(|name| (format!("dflash2.{name}"), planes[&name]))
            .collect();
        // What `fixed` holds is written behind the pack's planes. The plan names the places here, and `bind`, which has the packs, fills them.
        fixed.extend(turned.iter().map(|(_, plane)| (*plane, vec![0; plane.bytes as usize])));
        let letters = [(QwenBlock::post0_bytes(), QwenBlock::work_bytes()), (QwenPast::post0_bytes(), QwenPast::work_bytes())];
        Ok(Self { layers, letters: letters.map(|(post, work)| Letters { post: lay.fit(post), work: lay.fit(work) }), turned })
    }

    pub fn bytes() -> u64 {
        [QwenBlock::post0_bytes(), QwenBlock::work_bytes(), QwenPast::post0_bytes(), QwenPast::work_bytes()].map(|bytes| bytes.expect("sixteen rows")).iter().sum()
    }

    /// What stays from round to round: this card's posts and the others', and what its blocks have told each other.
    pub fn kept(&self, rank: pack::Rank) -> impl Iterator<Item = Spot> {
        self.letters.into_iter().flat_map(move |letters| letters.posts(rank).into_iter().chain([letters.work]))
    }

    /// Of all rows of these chats, one behind the other in `taps`, the keys and values that this card's queries look at go into the rings. No chat has more rows than a launch.
    pub fn keep(&self, m: &Memory, draft: &Draft, weights: &Planes, shapes: &[Shape], taps: Spot) -> Vec<Step> {
        let rows: Vec<_> = shapes.iter().flat_map(|shape| (0..shape.rows()).map(|nth| (shape.slot as i32, nth as i32))).collect();
        assert_eq!(rows.len() as u64 * TAP_BYTES, taps.bytes);
        let (sheet, slots) = (&draft.sheets[0], draft.sheets.len());
        let within = |spot: Spot| (spot.at - draft.all.at) as i32;
        let [post0, post1, post2, post3] = self.letters[1].posts(m.rank);
        let (rank, whole) = (m.rank.index(), weights["fc.weight"]);
        let quarter = whole.bytes / CARDS as u64;
        let launch = |(i, rows): (usize, &[(i32, i32)])| {
            let of = |what: fn(&(i32, i32)) -> i32| std::array::from_fn(|k| rows.get(k).map_or(0, what));
            QwenPast {
                rank: rank as i32,
                rows: rows.len() as i32,
                slots: slots as i32,
                which: of(|row| row.0),
                nth: of(|row| row.1),
                stride: (draft.all.bytes / slots as u64) as i32,
                first: within(sheet.first),
                angles: within(sheet.angles),
                ring: within(sheet.ring),
                state: m.mesh.as_ref().expect("four cards have a mesh").state(),
                post0,
                post1,
                post2,
                post3,
                work: self.letters[1].work,
                taps: taps.part((i * ROWS as usize) as u64 * TAP_BYTES, rows.len() as u64 * TAP_BYTES),
                matrix: whole.part(rank as u64 * quarter, quarter),
                norm: weights["hidden_norm.weight"],
                layers: self.layers,
                sheets: draft.all,
            }
            .into()
        };
        rows.chunks(ROWS as usize).enumerate().map(launch).collect()
    }

    /// `block` rows of every chat that writes, into the target's rows.
    pub fn steps(&self, m: &Memory, draft: &Draft, writers: &[Writer<'_>], block: i32) -> Vec<Step> {
        let [post0, post1, post2, post3] = self.letters[0].posts(m.rank);
        let slots = draft.sheets.len();
        let within = |spot: Spot| (spot.at - draft.all.at) as i32;
        let sheet = &draft.sheets[0];
        let state = m.mesh.as_ref().expect("four cards have a mesh").state();
        let launch = |(i, group): (usize, &[Writer<'_>])| {
            let of = |what: fn(&Writer<'_>) -> i32| std::array::from_fn(|k| group.get(k).map_or(0, what));
            let row = 4096 * block as u64;
            QwenBlock {
                rank: m.rank.index() as i32,
                rows: group.len() as i32 * block,
                block,
                slots: slots as i32,
                which: of(|w| w.slot as i32),
                guessed: of(|w| i32::from(w.picks > 1)),
                answered: m.reply_bytes as i32,
                stride: (draft.all.bytes / slots as u64) as i32,
                root: within(sheet.root),
                extra: within(sheet.extra),
                anchor: within(sheet.anchor),
                turns: within(sheet.turns),
                ring: within(sheet.ring),
                state,
                post0,
                post1,
                post2,
                post3,
                work: self.letters[0].work,
                embed: m.embed,
                layers: self.layers,
                sheets: draft.all,
                answers: m.plan.answer.part(0, m.reply_bytes * slots as u64),
                output: m.work.hidden.part((i * (ROWS / block) as usize) as u64 * row, group.len() as u64 * row),
            }
            .into()
        };
        writers.chunks((ROWS / block) as usize).enumerate().map(launch).collect()
    }
}

/// Reads the matrices that lie by columns out of all four packs.
pub(super) fn bind(m: &mut Memory, folder: &Path) -> Result<(), String> {
    let Some(together) = m.draft.as_ref().and_then(|draft| draft.program.together()) else { return Ok(()) };
    let packs = (0..CARDS).map(|rank| {
        let file = folder.join(format!("rank{rank}.hpk"));
        let pack = Pack::open(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let open = File::open(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        Ok((file, pack, open))
    });
    let packs = packs.collect::<Result<Vec<_>, String>>()?;
    for (name, plane) in &together.turned {
        let (_, turned) = m.plan.fixed.iter_mut().find(|(at, _)| at == plane).expect("the plan has every plane that is turned");
        let (wide, share) = (turned.len() / QUARTER, turned.len() / CARDS);
        for ((file, pack, open), rows) in packs.iter().zip(turned.chunks_exact_mut(share)) {
            let wrong = |e: &dyn std::fmt::Display| format!("{}: {name}: {e}", file.display());
            let of = pack.head().weight(name).map_err(|e| wrong(&e))?;
            if of.bytes as u64 != plane.bytes {
                return Err(wrong(&format!("{} bytes and not {}", of.bytes, plane.bytes)));
            }
            let mut quarter = vec![0; of.bytes];
            open.read_exact_at(&mut quarter, (pack.data_offset() + of.offset) as u64).map_err(|e| wrong(&e))?;
            columns(&quarter, wide, m.rank.index(), rows);
        }
    }
    Ok(())
}

/// Of rows of `wide` bytes the quarter that is this card's.
fn columns(rows: &[u8], wide: usize, card: usize, out: &mut [u8]) {
    let own = wide / CARDS;
    for (row, out) in rows.chunks_exact(wide).zip(out.chunks_exact_mut(own)) {
        out.copy_from_slice(&row[card * own..][..own]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_cards_turn_their_rows_into_columns() {
        // A matrix of eight rows and eight places, a byte each: 10 times the row and the place. Every card's pack has two rows.
        let whole: Vec<u8> = (0..8).flat_map(|row| (0..8).map(move |place| 10 * row + place)).collect();
        for card in 0..CARDS {
            let mut out = vec![0; 16];
            for (pack, out) in whole.chunks_exact(16).zip(out.chunks_exact_mut(4)) {
                columns(pack, 8, card, out);
            }
            let place = 2 * card as u8;
            assert_eq!(out, (0..8).flat_map(|row| [10 * row + place, 10 * row + place + 1]).collect::<Vec<u8>>());
        }
    }
}
