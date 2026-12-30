// SPDX-License-Identifier: Apache-2.0
//! The cache counts real rows. A picture advances rotary time only by
//! the greater of its height and width. Keep that difference for writes.
use desk::{Prompt, pictures};
use model::{Letter, Spot};
use units::{Pos, Word};

pub(crate) fn token(word: Word) -> Word {
    if pictures::is_cell(word) { Word(pack::qwen4_eyes::IMAGE) } else { word }
}

struct Image {
    at: u32,
    end: u32,
    width: u32,
    skipped: u32,
}

#[derive(Default)]
pub(crate) struct Positions(Vec<Image>);

impl Positions {
    pub fn begin(&mut self, p: &Prompt) {
        self.0.clear();
        if p.pictures.is_empty() {
            return;
        }
        let (mut at, mut skipped) = (0, 0);
        while at < p.words.len() {
            let word = p.words[at];
            if !pictures::is_cell(word) {
                at += 1;
                continue;
            }
            let pic = p.pictures.iter().find(|n| n.cell(word) == Some(0)).expect("start of a picture");
            let (height, width) = crate::tower::grid(&pic.picture);
            let end = at + height * width;
            skipped += (height * width - height.max(width)) as u32;
            self.0.push(Image { at: at as u32, end: end as u32, width: width as u32, skipped });
            at = end;
        }
    }

    fn axes(&self, pos: u32) -> [u32; 3] {
        let i = self.0.partition_point(|pic| pic.end <= pos);
        let shift = if i == 0 { 0 } else { self.0[i - 1].skipped };
        if let Some(pic) = self.0.get(i).filter(|pic| pos >= pic.at) {
            let base = pic.at - shift;
            let cell = pos - pic.at;
            [base, base + cell / pic.width, base + cell % pic.width]
        } else {
            [pos - shift; 3]
        }
    }

    pub fn put(&self, letter: &mut Letter, to: Spot, from: u32, angles: &layers::Angles, rows: usize) {
        if self.0.is_empty() {
            angles.put(letter, to, (from..from + rows as u32).flat_map(|p| [Pos(p), Pos(p - p % 4)]));
            return;
        }
        // Compressed keys turn at the first position of their four rows.
        let places = (from..from + rows as u32).flat_map(|p| [p, p - p % 4]);
        for (dst, p) in letter.put(to).chunks_exact_mut(256).zip(places) {
            let [t, h, w] = self.axes(p);
            dst.copy_from_slice(angles.row(Pos(t)));
            if h != t || w != t {
                let axes = [t, h, w].map(|x| angles.row(Pos(x)));
                // 11 time, 11 line and 10 column frequencies, then their sines.
                for (i, four) in dst.chunks_exact_mut(4).enumerate() {
                    four.copy_from_slice(&axes[i % 32 % 3][4 * i..4 * i + 4]);
                }
            }
        }
    }
}
