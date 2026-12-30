// SPDX-License-Identifier: Apache-2.0
//! What the layers of the text know of pictures. A picture's rows carry no words. To the cards each of them is `PICTURE`, and what the tower saw lies where that line of the table would.
//! In every layer they choose their experts with a bias of their own, the host tables give them nothing, and no text finds words behind them. The drafter knows nothing of them:
//! it drafts words. All of it comes from a file beside the pack's cards (`pack::deepseek_eyes`); a pack without that file takes words alone.
use crate::round::Pass;
use desk::pictures;
use model::{Lay, Spot};
use pack::{Pack, deepseek::VOCAB, deepseek_eyes as eyes};
use std::{collections::BTreeMap, ops::Range, sync::Arc};
use units::Word;

/// Every row of a picture, as the cards are told. Nobody writes it, guesses it or draws it.
pub const PICTURE: Word = Word(eyes::WORD as u32);
/// What the host tables take for a word in front of a text's first, and for a picture's row: their look back ends at a picture, and none has fewer rows than they look back.
pub(crate) const FILLER: Word = Word(2);

/// A word of a text.
pub fn text(word: Word) -> bool {
    word.0 < VOCAB as u32 && word != PICTURE
}
/// A picture's row in the desk's prompts, where each carries its picture's name and its place in it.
pub(crate) fn row(word: Word) -> bool {
    pictures::is_cell(word)
}
pub(crate) fn any(words: &[Word]) -> bool {
    words.iter().copied().any(row)
}

/// A chunk's words as the cards are told them.
pub(crate) fn told(words: &[Word]) -> impl Iterator<Item = i32> {
    words.iter().map(|&word| {
        assert!(text(word) || row(word), "invalid 1214 input");
        if row(word) { PICTURE.0 as i32 } else { word.0 as i32 }
    })
}
/// Which rows of a chunk are a picture's: a byte each.
pub(crate) fn kinds(words: &[Word], into: &mut [u8]) {
    assert_eq!(words.len(), into.len());
    words.iter().zip(into).for_each(|(&word, kind)| *kind = row(word).into());
}

/// How the rows of a layer choose their experts.
pub(crate) struct Choice {
    pub bias: Spot,
    /// Only where a chunk has rows of a picture: a byte for each row that says so, and the bias of those.
    pub kinds: Option<Spot>,
    pub picture_bias: Option<Spot>,
}
fn picture_bias(layer: usize) -> String {
    format!("{layer}.picture_bias")
}
impl Pass<'_> {
    pub(crate) fn choice(&self, layer: usize) -> Choice {
        let own = (self.r.seen && layer < eyes::LAYERS).then(|| self.m.span(&picture_bias(layer)));
        Choice { bias: self.m.span(&format!("{layer}.bias")), kinds: own.map(|_| self.v.kinds.part(0, self.r.rows as u64)), picture_bias: own }
    }
}

/// Whether a pack reads pictures.
#[derive(Clone)]
pub(crate) enum Eyes {
    /// It has no file for it.
    None,
    /// The plan has room for it, and the file is not looked for: a check before a pack is written.
    Planned,
    File(Arc<Pack>),
}

/// What one card keeps of that file: the names there, and where they lie here.
pub(crate) struct Sight(Vec<(String, Spot)>);
impl Sight {
    pub fn new(layers: Range<usize>, lay: &mut Lay, spots: &mut BTreeMap<String, Spot>, kept: &mut Vec<Spot>) -> Self {
        Self(layers.map(|layer| {
            let spot = lay.take(eyes::BIAS as u64);
            spots.insert(picture_bias(layer), spot);
            kept.push(spot);
            (eyes::bias(layer), spot)
        }).collect())
    }
    pub fn read(&self, file: &Pack, fixed: &mut Vec<(Spot, Vec<u8>)>) -> Result<(), String> {
        for (name, spot) in &self.0 {
            fixed.push((*spot, file.weight(name).map_err(|e| format!("{}: {name}: {e}", eyes::FILE))?));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{DeepSeek, Lexicon, Share, share::{chunk, prompt}};
    use desk::{Ask, Command, Desk, Draw, More, Order, Overlap, Prompt, Question, pictures::{Id, Named, Picture}};
    use doors::Launch;
    use images::deepseek::Grid;
    use model::{Family, Letter, Part, Step, Wishes};
    use std::{fs::File, os::unix::fs::FileExt};
    use units::{Pos, Rows, Time};

    /// A picture of so many lines and columns of cells. This byte is all of it, and of its digest.
    pub(crate) fn picture(of: u8, lines: usize, columns: usize) -> Named {
        let grid = Grid { lines: 3 * lines, columns: 3 * columns };
        Named::new(Picture::with_rows(Id([of; 32]), grid.lines, grid.columns, grid.rows(), &vec![[of; 588]; grid.lines * grid.columns]).unwrap()).unwrap()
    }

    #[test]
    fn a_row_is_a_word_of_a_text_or_a_pictures() {
        let words: Vec<_> = [Word(5)].into_iter().chain(picture(1, 2, 2).words().take(2)).chain([Word(129279)]).collect();
        assert_eq!(told(&words).collect::<Vec<_>>(), [5, 129264, 129264, 129279]);
        let mut found = [9; 4];
        kinds(&words, &mut found);
        assert_eq!(found, [0, 1, 1, 0]);
        assert_eq!(words.iter().map(|&w| text(w)).collect::<Vec<_>>(), [true, false, false, true]);
        // Whoever names the word itself names no picture, and behind it the vocabulary ends.
        for none in [129264, 129280] {
            assert!(!text(Word(none)) && !row(Word(none)));
            assert!(std::panic::catch_unwind(|| told(&[Word(none)]).count()).is_err());
        }
    }

    /// Both host tables full of zeros: files with holes, 203 GB long and next to nothing on the drive.
    pub(crate) fn empty_tables() -> Arc<Lexicon> {
        let folder = std::env::temp_dir().join(format!("honeypot-sight-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (mut fields, mut end) = (json::Object::default(), 0usize);
        for (layer, rows) in [1, 14].into_iter().zip(pack::deepseek::TABLES) {
            for (tail, dtype, width) in [("weight", "F8_E4M3", 256), ("scale", "F8_E8M0", 8)] {
                let from = end;
                end += rows * width;
                fields.set(format!("layers.{layer}.engram.embed.{tail}"), json::object! { "dtype" => dtype, "shape" => vec![rows, width], "data_offsets" => vec![from, end] });
            }
        }
        let head = json::Value::Object(fields).to_string();
        let file = File::create(folder.join("model.safetensors")).unwrap();
        file.write_all_at(&(head.len() as u64).to_le_bytes(), 0).unwrap();
        file.write_all_at(head.as_bytes(), 8).unwrap();
        file.set_len((8 + head.len() + end) as u64).unwrap();
        let map: Vec<u8> = (0..VOCAB as u32).flat_map(|i| (if i < 99092 { i } else { 2 }).to_le_bytes()).collect();
        let tables = Lexicon::from_source(&map, pack::safetensors::Checkpoint::open(&folder).unwrap()).unwrap();
        std::fs::remove_dir_all(folder).unwrap();
        Arc::new(tables)
    }

    /// What the desk has the boards read for one prompt.
    fn orders(parts: &model::Fit<Share, crate::Policy>, prompt: Vec<Word>, pictures: Vec<Named>) -> Vec<Order> {
        let mut desk = Desk::new(parts.batching.clone(), parts.settings);
        let question = Question { prompt: prompt.into(), most: Rows(1), ends: [].into(), draw: Draw::Greedy, more: More::with_pictures(None, pictures) };
        desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        let mut all = vec![];
        loop {
            let Some(Command::Pass(order)) = desk.next_pipeline(Time(0)) else { panic!("a prompt that nobody reads on") };
            let last = !order.answers().is_empty();
            if !last { desk.done(order.piece(), vec![]); }
            all.push(order);
            if last { return all; }
        }
    }

    /// The same prompt with two pictures in it and with words in their place. The cards do the same for both, but for this: before the first chunk with rows of a picture the first board looks
    /// at it. Where that chunk's words are looked up, those rows come out of the place where the tower has put them. And in every layer their choice of the experts has the pictures' bias of
    /// that layer: the bytes that the last letters of the chunk brought say which rows take it.
    #[test]
    fn in_every_layer_a_pictures_rows_have_the_bias_of_that_layer() {
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap().planning_pictures();
        let mut fit = family.fit(32 << 30, &Wishes { longest: Some(Pos(32768)), chats: Some(1), ..Wishes::default() }).unwrap();
        let tables = empty_tables();
        fit.parts[..4].iter_mut().for_each(|part| part.bind_source(tables.clone()).unwrap());
        // Seven chunks of 4,092 and an end of 2,560: one picture over the edge of the second and the third, one in the end.
        let words: Vec<_> = (0..31_204).map(|at| Word(1000 + at % 97)).collect();
        let mut seen = words.clone();
        let (large, small) = (picture(1, 31, 31), picture(2, 17, 25));
        for (at, one) in [(8100, &large), (30_016, &small)] {
            seen.splice(at..at + one.picture.cells(), one.words());
        }
        let (plain, pictures) = (orders(&fit, words, vec![]), orders(&fit, seen, vec![large.clone(), small.clone()]));
        let (looks, pictures): (Vec<_>, Vec<_>) = pictures.into_iter().partition(|order| matches!(order, Order::See { .. }));
        // 994 rows go in four parts, 444 in two. So the pieces behind them are as odd or even as those of the words, and a report comes into the same place.
        assert_eq!((plain.len(), looks.len()), (pictures.len(), 6));
        assert!(pictures.iter().any(|order| Overlap::of(order).is_some()), "no shared run");
        let mut place = BTreeMap::new();
        for order in &looks {
            let Order::See { picture, place: at, .. } = order else { unreachable!() };
            assert_eq!(*place.entry(picture.picture.id()).or_insert(*at), *at);
        }
        let mut shown = BTreeMap::<(u64, usize), u32>::new();
        let mut taken = BTreeMap::<u64, usize>::new();
        for (rank, part) in fit.parts.iter_mut().enumerate() {
            let mut room = vec![0; part.plan().letter as usize];
            let mut there = BTreeMap::<u64, u8>::new();
            for (plain, order) in plain.iter().zip(&pictures) {
                let shape = part.shape(plain);
                let without = part.steps(&shape);
                let mut letter = Letter::new(&mut room);
                let shape = part.letter(order, &mut letter);
                let brought = letter.parts().to_vec();
                for (spot, from) in brought {
                    // of the letter only what is not longer than a chunk's kinds
                    if spot.bytes <= 4 * 4092 { there.extend((spot.at..).zip(room[from..from + spot.bytes as usize].iter().copied())); }
                }
                let mut steps = part.steps(&shape);
                if let Some(at) = steps.iter().position(|step| matches!(step, Step::Run(Launch::VisionFlashOver(_)))) {
                    let (Step::Run(Launch::VisionFlashOver(over)), Step::Run(Launch::StateSeed(seed))) = (steps.remove(at), steps[at - 1]) else { panic!("a picture's rows without its words") };
                    assert_eq!((over.wide, over.rows), (seed.wide, seed.rows));
                    let read = entering(order);
                    let row = |at: u64| i32::from_le_bytes(std::array::from_fn(|k| there[&(over.source.at + 4 * at + k as u64)]));
                    for (at, &word) in (0..).zip(chunk(read)) {
                        let own = [&large, &small].into_iter().find_map(|one| Some((place[&one.picture.id()], one.cell(word)?)));
                        assert_eq!(row(at), own.map_or(-1, |(place, row)| place as i32 + row as i32));
                        if rank == 0 && own.is_some() { *taken.entry(read.no.0).or_default() += 1; }
                    }
                }
                assert_eq!(steps.len(), without.len());
                for (step, plain) in steps.into_iter().zip(without) {
                    let Step::Run(Launch::ExpertsFlashChoose(mut d)) = step else {
                        assert_eq!(step, plain, "card {rank}");
                        continue;
                    };
                    if let (Some(kinds), Some(bias)) = (d.kinds.take(), d.picture_bias.take()) {
                        let layer = (0..40).find(|layer| part.m.stage.layers().contains(layer) && part.m.span(&format!("{layer}.bias")) == d.bias).unwrap();
                        assert_eq!(bias, part.m.span(&picture_bias(layer)));
                        let read = of(part, order, kinds);
                        // Behind layer 20 the rows that no answer looks at stay behind.
                        let words = &chunk(read)[(read.rows.0 as usize - d.rows as usize)..];
                        let want: Vec<u8> = words.iter().map(|w| u8::from(w.0 >> 31 == 1)).collect();
                        let has: Vec<_> = (kinds.at..kinds.end()).map(|at| there[&at]).collect();
                        assert!(has == want, "card {rank}, layer {layer}, chunk {:?}", read.no);
                        *shown.entry((read.no.0, layer)).or_default() += 1;
                    } else {
                        assert!(d.kinds.is_none() && d.picture_bias.is_none());
                    }
                    assert_eq!(Step::from(d), plain, "card {rank}");
                }
            }
        }
        // The third chunk begins at 8,184: before it lie 84 of the first picture's 994 rows.
        assert_eq!(taken.into_iter().collect::<Vec<_>>(), [(2, 84), (3, 910), (9, 444)]);
        // Each time on all four cards of a board. Of chunks two and three layer 20 wants only the keys, so their experts work in layers 0 to 19. The other picture lies in the second of the
        // three cuts of the end (1,216, 896 and 448 rows), and an answer 448 rows behind it looks no farther back than 256 + 127 (38 - layer) rows: up to layer 36.
        assert!(shown.values().all(|&cards| cards == 4));
        let layers = |chunk: u64| shown.keys().filter(|(no, _)| *no == chunk).map(|&(_, layer)| layer).collect::<Vec<_>>();
        assert_eq!([2, 3, 9].map(layers), [0..20, 0..20, 0..37].map(Iterator::collect::<Vec<_>>));
        assert_eq!(shown.len(), 20 + 20 + 37);
    }

    /// The chunk whose words the first board looks up in this order.
    fn entering(order: &Order) -> &Prompt {
        match Overlap::of(order) {
            Some(run) => &run.0[0].as_ref().filter(|w| w.first == 0 && w.end > 0).expect("a chunk that enters").chunk,
            None => prompt(order, 0).expect("a chunk on the first board").0,
        }
    }

    /// The chunk whose rows a place for kinds speaks of.
    fn of<'a>(part: &Share, order: &'a Order, kinds: Spot) -> &'a Prompt {
        let board = part.m.rank.index() / 4;
        let Some(run) = Overlap::of(order).filter(|_| board == 0) else { return prompt(order, board).expect("a chunk on this board").0 };
        // Three chunks at once are on the first board, each in a place of its own.
        let banks = &part.m.assist.as_ref().unwrap().rows;
        let mut found = run.0[..3].iter().flatten().filter(|w| w.first < w.end && banks[w.chunk.no.0 as usize % 3].kinds.at == kinds.at);
        let one = found.next().expect("a chunk in this place");
        assert!(found.next().is_none());
        &one.chunk
    }
}
