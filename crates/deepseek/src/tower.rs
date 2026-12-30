// SPDX-License-Identifier: Apache-2.0
//! The tower that looks at pictures, on the first board of any number of cards. Its four cards share a picture's patches out. In every block each card writes the keys and values of its own
//! patches into the memory of all four, they meet, and then each of its patches looks at all of them. At the end all four have the rows for the text in their galleries. A picture that is
//! shared out has the same bits as one on a single card (kernels/vision/tests/flash_tower.py).
//!
//! When it looks at which picture, and where in the gallery the rows go, says the desk (`Order::See`). A part of that work is some of its blocks. Between two parts anybody's round or
//! chunk may run: only the patches' own rows live on (`past`). A chunk with a picture's rows takes them out of the gallery where its words have just been looked up.
use crate::family::{Memory, PASS};
use crate::round::Arrays;
use crate::share::chunk;
use crate::sight;
use desk::{Order, Prompt};
use doors::{attention::LatentPromptMeet, vision};
use images::deepseek::Grid;
use model::{Lay, Letter, Spot, Step};
use pack::{Pack, deepseek_eyes as eyes};
use std::{collections::BTreeMap, ops::Range, sync::Arc};
use units::Rows;

/// Sixteen of the largest pictures. And a part of 30 ms: MEASURED on a V100 at 185 W, 2026-12-30, a card's share of a picture with 184, 444, 602, 727 and 994 rows takes 17, 38, 49, 81 and
/// 111 ms, without what passes between the cards.
pub(crate) const TURNS: desk::Tower = desk::Tower { gallery: Rows(16_384), part: Rows(222) };

/// Of a patch: its bytes, and the numbers of its row, of that row between the two halves of the second product, and of a row of the text.
const PATCH: u64 = 588;
const WIDTH: u64 = 1024;
const MIDDLE: u64 = 2816;
const TEXT: u64 = 5120;
/// No picture has more patches, or more in a line or a column.
const PATCHES: u64 = 9216;
const PLACES: u64 = 3072;
/// For the turns of a line or a column: sixteen cosines and sixteen sines.
const TURN: u64 = 32 * 4;
/// Of `Shared::pairs`: a patch's keys and values.
const PAIR: u64 = 2 * WIDTH * 2;

/// A part of the work on one picture.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) struct See {
    pub grid: Grid,
    pub place: u32,
    pub part: u8,
    pub of: u8,
}

/// Of so many one of the four cards has these.
fn share(all: usize, card: usize) -> Range<usize> {
    all * card / 4..all * (card + 1) / 4
}

impl See {
    pub fn of(order: &Order) -> Option<Self> {
        let Order::See { picture, place, part, of, .. } = order else { return None };
        let grid = picture.picture.grid();
        let see = Self { grid: Grid { lines: grid.height, columns: grid.width }, place: *place, part: *part, of: *of };
        assert_eq!(see.grid.rows(), picture.picture.cells(), "a picture of another model's");
        Some(see)
    }
    /// The smallest that gives every card something to do.
    pub fn least() -> Self {
        Self { grid: Grid { lines: 6, columns: 6 }, place: 0, part: 0, of: 1 }
    }
    fn patches(&self) -> usize {
        self.grid.lines * self.grid.columns
    }
    fn places(&self) -> usize {
        self.grid.lines.max(self.grid.columns)
    }
    fn blocks(&self) -> Range<usize> {
        let at = |part: u8| eyes::BLOCKS * usize::from(part) / usize::from(self.of);
        at(self.part)..at(self.part + 1)
    }
    pub fn begins(&self) -> bool {
        self.part == 0
    }
    fn ends(&self) -> bool {
        self.part + 1 == self.of
    }
    /// Every part of the smallest pictures and of the largest ones, square and in one line of cells, at both ends of the gallery.
    pub fn all() -> impl Iterator<Item = Self> {
        [(6, 6), (39, 39), (93, 93), (3, 3063), (1533, 3)].into_iter().flat_map(|(lines, columns)| {
            let grid = Grid { lines, columns };
            let ends = [0, TURNS.gallery.0 - grid.rows() as u32];
            ends.into_iter().flat_map(move |place| [1, 2, 3, 5, 32].into_iter().flat_map(move |of| (0..of).map(move |part| Self { grid, place, part, of })))
        })
    }
}

/// What the other cards of the board write as well: it lies at one place on all four.
pub(crate) struct Shared {
    gallery: [Spot; 4],
    /// The keys and values of all patches, for the blocks of even and of odd numbers: one card may write those of a block while another still looks at those of the block before.
    pairs: [[Spot; 4]; 2],
}

impl Shared {
    pub fn new(lay: &mut Lay, four: impl Fn(Spot) -> [Spot; 4]) -> Self {
        let mut all = |rows: u64, bytes: u64| four(lay.take(rows * bytes));
        Self { gallery: all(TURNS.gallery.0.into(), TEXT * 2), pairs: [PAIR; 2].map(|bytes| all(PATCHES, bytes)) }
    }
}

pub(crate) struct Tower {
    shared: Shared,
    /// The data of the pictures' file as it is, and its weights by their names.
    file: Spot,
    weights: BTreeMap<String, Spot>,
    patches: Spot,
    angles: Spot,
    past: Spot,
    /// For every row of a chunk where in the gallery it lies, -1 for a word.
    source: Spot,
    open: Option<Arc<Pack>>,
}

impl Tower {
    pub fn new(shared: Shared, lay: &mut Lay, kept: &mut Vec<Spot>) -> Self {
        let (weights, bytes) = eyes::places();
        let file = lay.take(bytes as u64);
        let [patches, angles, past, source] = [PATCHES / 4 * PATCH, PLACES * TURN, PATCHES / 4 * WIDTH * 4, PASS * 4].map(|bytes| lay.take(bytes));
        kept.extend(shared.gallery);
        kept.extend([file, patches, angles, past, source]);
        let weights = weights.into_iter().map(|w| (w.name, file.part(w.offset as u64, w.bytes as u64))).collect();
        Self { shared, file, weights, patches, angles, past, source, open: None }
    }

    /// What a chunk's letter has more, in bytes.
    pub fn letter(&self) -> u64 {
        self.source.bytes
    }

    /// The weights come out of this file.
    pub fn bind(&mut self, file: Arc<Pack>) {
        self.open = Some(file);
    }
    pub fn beside(&self) -> Option<(Arc<Pack>, Spot)> {
        self.open.clone().map(|file| (file, self.file))
    }

    pub fn steps(&self, m: &Memory, see: &See, out: &mut Vec<Step>) {
        let card = m.rank.index() % 4;
        let w = |name: &str| self.weights[name];
        let (Grid { lines, columns }, (down, across)) = (see.grid, see.grid.cells());
        let (patches, taken, own) = (see.patches(), see.grid.rows(), share(see.patches(), card));
        let (rows, first, all, places) = (own.len() as i32, own.start as i32, patches as i32, see.places() as i32);
        // Nobody else has anything there while an order for the tower runs.
        let mut room = Arrays(m.temp);
        let mut take = |rows: usize, width: u64| room.take(rows as u64 * width * 2);
        let [row, q, seen, mid] = [WIDTH, WIDTH, WIDTH, MIDDLE].map(|width| take(own.len(), width));
        let past = self.past.part(0, own.len() as u64 * WIDTH * 4);
        let angles = self.angles.part(0, see.places() as u64 * TURN);
        // Behind it a card may write where another one read before it, and read what the others wrote.
        let meet = |phase: usize| -> Step {
            let [box0, box1, box2, box3] = m.boxes.map(|b| b.part(0, 256));
            LatentPromptMeet { rank: card as i32, rows: taken as i32, layer: 0, phase: (1000 + phase) as i32, meta: m.meta, box0, box1, box2, box3 }.into()
        };
        let center = |weight, row| vision::FlashCenter { rows, first: 0, all: rows, past, weight, out0: row, out1: None, out2: None, out3: None };
        if see.begins() {
            out.push(vision::FlashPatch { rows, input: self.patches.part(0, own.len() as u64 * PATCH), weight: w("vision.patch_embed.proj.weight"), bias: w("vision.patch_embed.proj.bias"), past }.into());
            // The picture before this one may have been left in the middle, and a card may still look at it.
            out.push(meet(eyes::BLOCKS + 2));
        }
        for i in see.blocks() {
            let b = |name: &str| w(&format!("vision.blocks.{i}.{name}"));
            let pairs = self.shared.pairs[i % 2].map(|card| card.part(0, patches as u64 * PAIR));
            let [kv0, kv1, kv2, kv3] = pairs;
            let (kv1, kv2, kv3) = (Some(kv1), Some(kv2), Some(kv3));
            out.push(center(b("norm1.weight"), row).into());
            let (weight, bias) = (b("attn.wqkv.weight"), b("attn.wqkv.bias"));
            out.push(vision::FlashSplit { rows, first, all, columns: columns as i32, places, input: row, weight, bias, angles, q, kv0, kv1, kv2, kv3 }.into());
            out.push(meet(i));
            out.push(vision::FlashAttend { rows, all, q, kv: pairs[card], output: seen }.into());
            out.push(vision::FlashAdd { rows, width: WIDTH as i32, factor: 1.0, input: seen, weight: b("attn.wo.weight"), bias: Some(b("attn.wo.bias")), past }.into());
            out.push(center(b("norm2.weight"), row).into());
            // The largest numbers between the two products stay sixteen times farther from where a half ends.
            out.push(vision::FlashGate { rows, factor: 1.0 / 16.0, input: row, weight: b("mlp.w1.weight"), output: mid }.into());
            out.push(vision::FlashAdd { rows, width: MIDDLE as i32, factor: 16.0, input: mid, weight: b("mlp.w2.weight"), bias: None, past }.into());
        }
        if !see.ends() {
            return;
        }
        // The last block looks at the odd pairs, so the even ones have room for what every card needs now: all patches.
        let last = self.shared.pairs[eyes::BLOCKS % 2].map(|card| card.part(0, patches as u64 * WIDTH * 2));
        let weight = w("vision.norm.weight");
        out.push(vision::FlashCenter { rows, first, all, past, weight, out0: last[0], out1: Some(last[1]), out2: Some(last[2]), out3: Some(last[3]) }.into());
        out.push(meet(eyes::BLOCKS));
        let own = share(down * across, card);
        let (rows, first) = (own.len() as i32, own.start as i32);
        let [cells, wide] = [9 * WIDTH, TEXT].map(|width| take(own.len(), width));
        out.push(vision::FlashCells { cells: rows, first, lines: lines as i32, columns: columns as i32, input: last[card], output: cells }.into());
        out.push(vision::FlashWiden { rows, input: cells, weight: w("aligner.w1.weight"), bias: w("aligner.w1.bias"), output: wide }.into());
        let hung = self.shared.gallery.map(|card| card.part(u64::from(see.place) * TEXT * 2, taken as u64 * TEXT * 2));
        let (weight, bias, across, taken) = (w("aligner.w2.weight"), w("aligner.w2.bias"), across as i32, taken as i32);
        out.push(vision::FlashRows { rows, first, across, taken, input: wide, weight, bias, out0: hung[0], out1: Some(hung[1]), out2: Some(hung[2]), out3: Some(hung[3]) }.into());
        out.push(vision::FlashFrame { lines: down as i32, across, start: w("image_start"), line: w("image_newline"), end: w("image_end"), output: hung[card] }.into());
        out.push(meet(eyes::BLOCKS + 1));
    }

    /// Before its first part a card is told its own patches of the picture, and how far each line and each column turns. `samples`: all patches, none for the first run of the programs.
    pub fn told(&self, card: usize, see: &See, samples: Option<&[u8]>, letter: &mut Letter) {
        let own = share(see.patches(), card);
        let bytes = |patch: usize| patch * PATCH as usize;
        let into = letter.put(self.patches.part(0, bytes(own.len()) as u64));
        match samples {
            Some(all) => into.copy_from_slice(&all[bytes(own.start)..bytes(own.end)]),
            None => into.fill(0),
        }
        letter.numbers(self.angles.part(0, see.places() as u64 * TURN), turns(see.places()).map(|turn| turn.to_bits() as i32));
    }

    /// Where the rows of this chunk's pictures lie.
    pub fn sources(&self, p: &Prompt, letter: &mut Letter) {
        let place = |(at, &word)| {
            if !sight::row(word) {
                return -1;
            }
            let at = p.from.plus(Rows(at as u32));
            let one = p.shown.iter().find(|one| (one.at..one.at.plus(one.rows)).contains(&at)).expect("a picture's row that the desk gives no place");
            assert!(one.place + one.rows.0 <= TURNS.gallery.0, "a picture hangs outside the gallery");
            (one.place + at.since(one.at).0) as i32
        };
        letter.numbers(self.source.part(0, u64::from(p.rows.0) * 4), chunk(p).iter().enumerate().map(place));
    }
    pub fn no_sources(&self, rows: i32, letter: &mut Letter) {
        letter.numbers(self.source.part(0, rows as u64 * 4), (0..rows).map(|_| -1));
    }

    /// Right behind the step that looks up the words: a picture's rows get what the tower saw, in all four streams.
    pub fn over(&self, m: &Memory, rows: i32, wide: Spot) -> Step {
        let kept = self.shared.gallery[m.rank.index() % 4];
        vision::FlashOver { rows, taken: TURNS.gallery.0 as i32, source: self.source.part(0, rows as u64 * 4), kept, wide }.into()
    }
}

/// Of each line or column the cosines of its sixteen turns, then the sines: number k turns by 10000 to the power of -k/16.
fn turns(places: usize) -> impl Iterator<Item = f32> {
    (0..places).flat_map(|place| {
        let turn = move |k: u32| place as f64 * 10_000f64.powf(-f64::from(k) / 16.0);
        (0..16).map(move |k| turn(k).cos() as f32).chain((0..16).map(move |k| turn(k).sin() as f32))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use doors::{Launch, On, Use};
    use model::{Family, Wishes};

    #[test]
    fn lines_and_columns_turn_as_in_the_makers_code() {
        // 1.0 / 10000 ** (arange(0, 32, 2) / 32): the first turns by the number itself, the ninth by a hundredth of it, the thirteenth by a thousandth.
        let all: Vec<_> = turns(101).collect();
        assert_eq!(all.len(), 101 * 32);
        let [cosine, sine] = [0, 16].map(|half| move |place: usize, k: usize| place * 32 + half + k);
        assert!((0..16).all(|k| all[cosine(0, k)] == 1.0 && all[sine(0, k)] == 0.0));
        // cos 1, sin 1, cos 0.1, sin 0.1, cos 2
        for (at, want) in [(cosine(1, 0), 0.540_302_3), (sine(1, 0), 0.841_471), (cosine(10, 8), 0.995_004_2), (sine(100, 12), 0.099_833_42), (cosine(2, 0), -0.416_146_84)] {
            assert!((all[at] - want).abs() < 1e-6, "{at}: {} for {want}", all[at]);
        }
    }

    #[test]
    fn the_parts_of_a_picture_are_all_blocks_once() {
        for of in 1..=32 {
            let blocks: Vec<_> = (0..of).flat_map(|part| See { of, part, ..See::least() }.blocks()).collect();
            assert_eq!(blocks, (0..32).collect::<Vec<_>>());
            // none stands still
            assert!((0..of).all(|part| !See { of, part, ..See::least() }.blocks().is_empty()));
        }
        assert_eq!([0, 1, 2, 3].map(|card| share(10, card)), [0..2, 2..5, 5..7, 7..10]);
    }

    /// Whose memory, which bytes of it, and whether they are written.
    type Touch = (usize, Range<u64>, bool);

    /// What one card's step touches. Where a door names an array that each card fills with rows of its own, only those.
    fn touched(card: usize, step: &Step) -> Vec<Touch> {
        let Step::Run(launch) = step else { panic!("the tower copies nothing") };
        let of = |spot: Spot| match spot.on { On::Here => card, On::Peer(other) => other.into(), On::Host => panic!("the tower has nothing on the host") };
        let rows = |to: [Option<Spot>; 4], bytes: u64, which: Vec<Range<u64>>| -> Vec<Touch> {
            to.into_iter().flatten().flat_map(|to| which.iter().map(move |rows| (of(to), to.at + rows.start * bytes..to.at + rows.end * bytes, true))).collect()
        };
        let own = |first: i32, count: i32| vec![first as u64..(first + count) as u64];
        let (written, exact) = match launch {
            Launch::VisionFlashSplit(d) => (["kv0", "kv1", "kv2", "kv3"], rows([Some(d.kv0), d.kv1, d.kv2, d.kv3], PAIR, own(d.first, d.rows))),
            Launch::VisionFlashCenter(d) => (["out0", "out1", "out2", "out3"], rows([Some(d.out0), d.out1, d.out2, d.out3], WIDTH * 2, own(d.first, d.rows))),
            Launch::VisionFlashRows(d) => {
                let row = |cell: u64| 1 + cell / d.across as u64 * (d.across as u64 + 1) + cell % d.across as u64;
                let cells = own(d.first, d.rows).into_iter().flatten().map(|cell| row(cell)..row(cell) + 1);
                (["out0", "out1", "out2", "out3"], rows([Some(d.out0), d.out1, d.out2, d.out3], TEXT * 2, cells.collect()))
            }
            Launch::VisionFlashFrame(d) => {
                let line = d.across as u64 + 1;
                let marks = [0].into_iter().chain((1..=d.lines as u64).map(|n| n * line)).chain([d.lines as u64 * line + 1]).map(|row| row..row + 1);
                (["output", "", "", ""], rows([Some(d.output), None, None, None], TEXT * 2, marks.collect()))
            }
            _ => ([""; 4], vec![]),
        };
        let others = launch.touches().into_iter().filter(|(_, field, spot)| !written.contains(field) && spot.bytes > 0);
        others.map(|(how, _, spot)| (of(spot), spot.at..spot.end(), how != Use::In)).chain(exact).collect()
    }

    /// Between two meetings each card goes at its own speed. Nowhere there may one write what another reads or writes: not in a picture's blocks, not where a picture was left in the
    /// middle, and not where a chunk takes rows out of the gallery and the next picture comes into their place.
    #[test]
    fn no_card_writes_where_another_still_is() {
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap().planning_pictures();
        let fit = family.fit(32 << 30, &Wishes { longest: Some(units::Pos(4096)), chats: Some(1), ..Wishes::default() }).unwrap();
        let grid = Grid { lines: 93, columns: 93 };
        let see = |place, part, of| See { grid, place, part, of };
        let steps: Vec<Vec<Step>> = fit.parts[..4].iter().map(|part| {
            let (m, tower) = (&part.m, part.m.tower.as_ref().unwrap());
            let mut out = vec![];
            for part in 0..4 { tower.steps(m, &see(0, part, 4), &mut out); }
            out.push(tower.over(m, 4092, m.read.wide));
            // A picture that is left behind each of its blocks, and right behind it another one.
            for part in 0..32 {
                (0..=part).for_each(|part| tower.steps(m, &see(1000, part, 32), &mut out));
                tower.steps(m, &see(0, 0, 1), &mut out);
                out.push(tower.over(m, 4092, m.read.wide));
            }
            out
        }).collect();
        let meets = |step: &Step| matches!(step, Step::Run(Launch::AttentionLatentPromptMeet(_)));
        let spans: Vec<Vec<Vec<Touch>>> = steps.iter().enumerate().map(|(card, steps)| {
            steps.split(meets).map(|steps| steps.iter().flat_map(|step| touched(card, step)).collect()).collect()
        }).collect();
        assert!(spans.iter().all(|own| own.len() == spans[0].len() && own.len() > 1000));
        let mut shared = 0;
        for span in 0..spans[0].len() {
            for (one, other) in (0..4).flat_map(|one| (0..4).filter(move |other| *other != one).map(move |other| (one, other))) {
                for (memory, bytes, _) in spans[one][span].iter().filter(|touch| touch.2) {
                    let mut meet = spans[other][span].iter().filter(|(at, there, _)| at == memory && bytes.start < there.end && there.start < bytes.end);
                    assert!(meet.next().is_none(), "between meetings {span} and {} card {one} writes to card {memory} where card {other} is: {bytes:?}", span + 1);
                    shared += usize::from(*memory != one);
                }
            }
        }
        assert!(shared > 0, "no card has written to another");
    }
}
