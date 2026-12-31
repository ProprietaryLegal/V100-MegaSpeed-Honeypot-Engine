// SPDX-License-Identifier: Apache-2.0
//! Expand the form's placeholders while the connection still owns the input.
use crate::{Model, Problem, Result};
use images::{deepseek, muse, qwen4};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use talk::Word;
use talk::pictures::{Id, Named, Picture, is_cell};
use text::Conversation;

type Sum = [u8; 32];
/// So many pictures of one request are cut at the same time.
const HANDS: usize = 4;

pub(crate) struct Support {
    hash: fn(&[u8]) -> Sum,
    generate: bool,
    shelf: Mutex<Shelf>,
}

/// A picture's words in a prompt, and the picture they name.
struct Ready {
    words: Vec<Word>,
    named: Named,
}

/// The pictures that were asked for last, at most `most` bytes of them. A chat sends its files again each turn, so reuse the prepared rows.
struct Shelf {
    most: usize,
    held: usize,
    /// Each with the sum of its file, the longest unused first.
    row: VecDeque<(Sum, Arc<Ready>)>,
}

impl Shelf {
    fn take(&mut self, file: &Sum) -> Option<Arc<Ready>> {
        let at = self.row.iter().position(|(sum, _)| sum == file)?;
        let found = self.row.remove(at)?;
        let ready = found.1.clone();
        self.row.push_back(found);
        Some(ready)
    }

    fn put(&mut self, file: Sum, ready: Arc<Ready>) {
        // another request may have been first
        if self.take(&file).is_some() {
            return;
        }
        self.held += ready.named.picture.samples().len();
        self.row.push_back((file, ready));
        while self.held > self.most {
            let (_, old) = self.row.pop_front().expect("what is held stands in the row");
            self.held -= old.named.picture.samples().len();
        }
    }
}

impl Support {
    pub(crate) fn new(hash: fn(&[u8]) -> Sum, generate: bool) -> Self {
        Self { hash, generate, shelf: Mutex::new(Shelf { most: 512 << 20, held: 0, row: VecDeque::new() }) }
    }

    fn ready(&self, file: &[u8], of_muse: bool, row: Word) -> std::result::Result<Arc<Ready>, String> {
        let sum = (self.hash)(file);
        if let Some(ready) = self.shelf.lock().expect("the shelf").take(&sum) {
            return Ok(ready);
        }
        let cut = Cut::new(file, of_muse, row).map_err(|e| e.0)?;
        let named = Named::new(cut.picture(cut.id(self.hash, sum))?)?;
        let mut rows = named.words();
        let words = cut.words(row).into_iter().map(|word| if word == row { rows.next().expect("a name for each row") } else { word }).collect();
        drop(rows);
        let ready = Arc::new(Ready { words, named });
        self.shelf.lock().expect("the shelf").put(sum, ready.clone());
        Ok(ready)
    }

    /// These files, at the same time.
    fn all(&self, files: &[&Arc<[u8]>], of_muse: bool, row: Word) -> Result<Vec<Arc<Ready>>> {
        std::thread::scope(|scope| {
            let mut hands = vec![];
            for file in files {
                let hand = std::thread::Builder::new().name("picture".into()).spawn_scoped(scope, move || self.ready(file, of_muse, row));
                hands.push(hand.map_err(|e| Problem::new(503, e.to_string()))?);
            }
            hands.into_iter().map(|hand| hand.join().expect("a picture's thread").map_err(Problem::bad)).collect()
        })
    }
}

/// A picture cut as its model reads it.
enum Cut {
    Muse(muse::Input),
    DeepSeek(deepseek::Grid, Vec<[u8; 588]>),
    Qwen4(qwen4::Input),
}

impl Cut {
    fn new(file: &[u8], of_muse: bool, row: Word) -> std::result::Result<Self, images::Wrong> {
        let limits = images::Limits { max_bytes: 32 << 20, max_pixels: 1 << 26, max_side: 16384 };
        let rgb = images::decode(file, limits)?;
        if of_muse {
            return Ok(Self::Muse(muse::prepare(&rgb)?));
        }
        if row == Word(248056) {
            return qwen4::prepare(&rgb).map(Self::Qwen4);
        }
        let (grid, patches) = deepseek::prepare(&rgb)?;
        Ok(Self::DeepSeek(grid, patches))
    }

    /// Its words in a prompt, `row` in the place of each of its rows.
    fn words(&self, row: Word) -> Vec<Word> {
        match self {
            Self::Muse(input) => input.words.iter().copied().map(Word).collect(),
            Self::DeepSeek(grid, _) => vec![row; grid.rows()],
            Self::Qwen4(input) => vec![row; input.rows * input.columns],
        }
    }

    /// What two pictures share only if their tower sees the same. Saved chats carry it: who changes how DeepSeek's are cut counts its number up.
    fn id(&self, hash: fn(&[u8]) -> Sum, file: Sum) -> Id {
        let bytes = match self {
            Self::Muse(input) => {
                let mut bytes = format!("muse-glimmer-1.5\0{} {}\0", input.rows, input.columns).into_bytes();
                bytes.reserve(input.patches.len() * 1176 * 4);
                for x in input.patches.as_flattened() {
                    bytes.extend(x.to_le_bytes());
                }
                bytes
            }
            Self::DeepSeek(..) => [b"deepseek-v4.1-flash 1\0".as_slice(), &file].concat(),
            Self::Qwen4(_) => [b"qwen4-moe 1\0".as_slice(), &file].concat(),
        };
        Id(hash(&bytes))
    }

    fn picture(&self, id: Id) -> std::result::Result<Picture, String> {
        match self {
            Self::Muse(input) => Picture::new(id, input.rows as usize, input.columns as usize, &input.patches),
            Self::DeepSeek(grid, patches) => Picture::with_rows(id, grid.lines, grid.columns, grid.rows(), patches),
            Self::Qwen4(input) => {
                // The transport takes 588-byte blocks. Keep the patches contiguous
                // and pad only the end. Height and cell count recover both axes.
                let width = (input.columns * 3072).div_ceil(588);
                let mut blocks = vec![[0; 588]; input.rows * width];
                let pixels = input.patches.as_flattened();
                blocks.as_flattened_mut()[..pixels.len()].copy_from_slice(pixels);
                Picture::with_rows(id, input.rows, width, input.rows * input.columns, &blocks)
            }
        }
    }
}

/// What the tokenizer calls a word of a prompt: all rows of all pictures have one name there.
pub(crate) fn told(model: &Model) -> impl Fn(Word) -> Word + use<> {
    let row = model.form.picture();
    move |word| row.filter(|_| is_cell(word)).unwrap_or(word)
}

pub(crate) fn prompt(model: &Model, chat: &Conversation, generate: bool) -> Result<(Vec<Word>, Vec<Named>)> {
    let prompt = model.form.prompt(chat)?;
    let files = model.form.files(chat);
    if files.is_empty() {
        return Ok((prompt, vec![]));
    }
    // a form that knows no pictures would leave them out in silence
    let support = model.pictures.as_ref().zip(model.form.picture());
    let (support, row) = support.ok_or_else(|| Problem::bad("image_url and image blocks need a model with picture weights, a pack made with --pictures (DeepSeek and Qwen4 use pack pictures)"))?;
    if generate && !support.generate {
        return Err(Problem::bad("picture answers require a card"));
    }
    if prompt.iter().filter(|word| **word == row).count() != files.len() {
        return Err(Problem::bad("the picture markers do not match the supplied files"));
    }
    let longest = model.engine.facts().longest.0 as usize;
    let mut length = prompt.len();
    let mut between = prompt.split(|word| *word == row);
    let mut words = between.next().expect("what stands before the first picture").to_vec();
    let mut pictures: Vec<Named> = vec![];
    for files in files.chunks(HANDS) {
        for ready in support.all(files, model.form.muse(), row)? {
            length += ready.words.len() - 1;
            if length > longest {
                return Err(Problem::bad(format!("too many picture and text tokens for the {longest} token context")));
            }
            // who only counts wants the vocabulary's words
            words.extend(ready.words.iter().map(|&word| if !generate && is_cell(word) { row } else { word }));
            words.extend(between.next().expect("what stands behind each picture"));
            if !pictures.contains(&ready.named) {
                pictures.push(ready.named.clone());
            }
        }
    }
    Ok((words, pictures))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    static SUMS: AtomicUsize = AtomicUsize::new(0);

    /// Another name for every other of these files.
    fn digest(bytes: &[u8]) -> Sum {
        SUMS.fetch_add(1, Relaxed);
        let mut name = [0; 32];
        for (at, &byte) in bytes.iter().enumerate() {
            name[at % 32] ^= byte.rotate_left((at / 32 % 8) as u32);
        }
        name
    }

    /// A GIF of one pixel in this colour.
    fn dot(colour: u8) -> Arc<[u8]> {
        let mut file = b"GIF89a\x01\0\x01\0\x80\0\0...\0\0\0,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;".to_vec();
        file[13..16].fill(colour);
        file.into()
    }

    #[test]
    fn a_file_is_cut_once_and_the_longest_unused_goes_first() {
        let row = Word(129_264);
        let mut support = Support::new(digest, true);
        let [red, green, blue] = [1, 2, 3].map(dot);
        let first = support.all(&[&red, &green, &red], false, row).unwrap();
        // 544 by 544 pixels: 39 by 39 patches, 13 lines of 13 cells and a mark, start and end
        assert_eq!((first[0].words.len(), first[0].named.picture.samples().len()), (184, 39 * 39 * 588));
        assert!(first[0].words == first[2].words && first[0].words != first[1].words);

        SUMS.store(0, Relaxed);
        let again = support.all(&[&green, &red], false, row).unwrap();
        assert!(Arc::ptr_eq(&again[0], &first[1]) && again[1].named == first[0].named);
        assert_eq!(SUMS.load(Relaxed), 2, "a file on the shelf is only summed");

        let one = first[0].named.picture.samples().len();
        let green_num = (first[1].words.iter().copied().find(|w| is_cell(*w)).unwrap().0 & !(1 << 31)) >> 12;
        drop((first, again));
        support.shelf.get_mut().unwrap().most = 2 * one;
        support.all(&[&red], false, row).unwrap();
        let placed = support.all(&[&blue], false, row).unwrap();
        let blue_num = (placed[0].words.iter().copied().find(|w| is_cell(*w)).unwrap().0 & !(1 << 31)) >> 12;
        let shelf = support.shelf.get_mut().unwrap();
        assert_eq!((shelf.held, shelf.row.len()), (2 * one, 2));
        assert!(shelf.take(&digest(&green)).is_none() && shelf.take(&digest(&red)).is_some() && shelf.take(&digest(&blue)).is_some());
        // Blue was prepared before green left the shelf; once green is gone, a new picture reuses its number.
        assert_ne!(blue_num, green_num);
        let yellow = dot(4);
        let after = support.all(&[&yellow], false, row).unwrap();
        let yellow_num = (after[0].words.iter().copied().find(|w| is_cell(*w)).unwrap().0 & !(1 << 31)) >> 12;
        assert_eq!(yellow_num, green_num);
    }
}
