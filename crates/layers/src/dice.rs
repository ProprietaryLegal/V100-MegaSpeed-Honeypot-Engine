// SPDX-License-Identifier: Apache-2.0
//! The little-endian letter and answer of the draw doors. Only asking rows have entries.

use desk::Draw;
use model::{Letter, Spot};
use units::{Pos, Word};

/// All rows use the same doors. A changed score or mask also sends greedy rows
/// through the bounded path, since the best word from the head may have changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    Greedy,
    Bounded,
    Full,
}

pub const fn bytes(rows: u64) -> u64 {
    32 * rows
}

fn room(to: Spot, needed: u64) -> Result<Spot, String> {
    if needed > to.bytes {
        return Err(format!("draw letter needs {needed} bytes, got {}", to.bytes));
    }
    Ok(to.part(0, needed))
}

fn write<const N: usize>(into: &mut [u8], values: [u32; N]) {
    for (place, value) in into.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        place.copy_from_slice(&value.to_le_bytes());
    }
}

/// `Pos` is the absolute place being predicted, including the prompt. A draft
/// tree supplies depth plus one, not the physical index of its input row.
pub fn put(letter: &mut Letter, to: Spot, rows: &[(Draw, Pos)]) -> Result<Route, String> {
    if !(1..=160).contains(&rows.len()) {
        return Err(format!("draw needs 1 to 160 rows, got {}", rows.len()));
    }
    let mut route = Route::Greedy;
    for (draw, _) in rows {
        if let Draw::Sampled(d) = draw {
            if d.temperature() == 0. || d.top_p() == 0. {
                return Err("sampled temperature or top_p rounded to zero in FP32".into());
            }
            if d.top_k() == 0 || d.top_k() > 64 {
                route = Route::Full;
            } else if route == Route::Greedy {
                route = Route::Bounded;
            }
        }
    }
    let into = letter.put(room(to, bytes(rows.len() as u64))?);
    for (place, &(draw, pos)) in into.as_chunks_mut::<32>().0.iter_mut().zip(rows) {
        let (t, p, m, k, seed) = match draw {
            Draw::Greedy => (0., 1., 0., 1, 0),
            Draw::Sampled(d) => (d.temperature(), d.top_p(), d.min_p(), d.top_k(), d.seed()),
        };
        write(place, [t.to_bits(), p.to_bits(), m.to_bits(), k, seed as u32, (seed >> 32) as u32, pos.0, 0]);
    }
    Ok(route)
}

/// A row's starting penalties. The caller counts the words on its own branch.
#[derive(Clone, Copy, Debug)]
pub struct Penalties {
    presence: f32,
    frequency: f32,
    repetition: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Change {
    row: u32,
    word: Word,
    bias: f32,
    repetition: f32,
    debit: f32,
}

impl Penalties {
    pub fn new(presence: f32, frequency: f32, repetition: f32) -> Result<Self, String> {
        if !(-2.0..=2.0).contains(&presence) || !(-2.0..=2.0).contains(&frequency) {
            return Err("presence and frequency penalties must be between -2 and 2".into());
        }
        if !repetition.is_finite() || repetition <= 0. {
            return Err("repetition penalty must be positive and finite".into());
        }
        Ok(Self { presence, frequency, repetition })
    }

    /// Prompt words affect repetition only. Output includes this row's input
    /// word on a write and every ancestor draft, each counted once.
    pub fn change(self, row: u32, word: Word, bias: f32, in_prompt: bool, output: u32) -> Result<Change, String> {
        if !(-100.0..=100.0).contains(&bias) {
            return Err("logit bias must be between -100 and 100".into());
        }
        let repetition = if in_prompt || output > 0 { self.repetition } else { 1. };
        let debit = if output > 0 { self.frequency * output as f32 + self.presence } else { 0. };
        Ok(Change { row, word, bias, repetition, debit })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// The actual draw, after filtering.
    Drawn,
    /// Muse's log probabilities before truncation.
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    row: u32,
    top: u8,
    basis: Basis,
}

impl Request {
    pub fn new(row: u32, top: u8, basis: Basis) -> Result<Self, String> {
        if top > 20 {
            return Err(format!("requested {top} top log probabilities, at most 20 fit"));
        }
        Ok(Self { row, top, basis })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Log {
    pub word: Word,
    pub logprob: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Logs {
    pub row: u32,
    pub drawn: Log,
    pub top: Vec<Log>,
}

#[derive(Clone, Copy, Debug)]
pub struct Batch {
    rows: u32,
    words: u32,
}

impl Batch {
    pub fn new(rows: u32, words: u32) -> Result<Self, String> {
        if !(1..=160).contains(&rows) || !(1..=524288).contains(&words) {
            return Err(format!("invalid draw dimensions {rows} by {words}"));
        }
        Ok(Self { rows, words })
    }

    /// Each change owns one score. Check all entries before writing any bytes.
    pub fn changes(self, letter: &mut Letter, to: Spot, changes: &[Change]) -> Result<(), String> {
        self.changes_in(letter, to, changes, changes.len())
    }

    /// `places` leaves at most so many empty.
    pub const EMPTY: usize = 4096;

    /// So many places a list that grows with a chat's words takes: always the same for many words. A round finds its recording again only
    /// if every number in its launches is the same, and how many changes there are is one of them.
    pub fn places(changes: usize) -> usize {
        match changes {
            0 => 0,
            1..=Self::EMPTY => changes.next_power_of_two().max(16),
            _ => changes.next_multiple_of(Self::EMPTY),
        }
    }

    /// The changes in a list of so many places. The rest name a row that no batch has, and the door passes over them.
    pub fn changes_in(self, letter: &mut Letter, to: Spot, changes: &[Change], places: usize) -> Result<(), String> {
        let mut last = None;
        for c in changes {
            let key = (c.row, c.word);
            if c.row >= self.rows || c.word.0 >= self.words || last.is_some_and(|old| old >= key) {
                return Err(format!("draw changes out of range, repeated or out of order at {key:?}"));
            }
            last = Some(key);
        }
        if changes.is_empty() {
            return Err("omit adjust when there are no changes".into());
        }
        if places < changes.len() {
            return Err(format!("{} draw changes in {places} places", changes.len()));
        }
        let into = letter.put(room(to, 20 * places as u64)?);
        let nothing = [u32::MAX, 0, 0, 1f32.to_bits(), 0];
        let entries = changes.iter().map(|c| [c.row, c.word.0, c.bias.to_bits(), c.repetition.to_bits(), c.debit.to_bits()]);
        for (place, entry) in into.as_chunks_mut::<20>().0.iter_mut().zip(entries.chain(std::iter::repeat(nothing))) {
            write(place, entry);
        }
        Ok(())
    }

    fn listed(self, rows: impl Iterator<Item = u32>) -> Result<(), String> {
        let mut last = None;
        for row in rows {
            if row >= self.rows || last.is_some_and(|old| old >= row) {
                return Err(format!("draw list out of range, repeated or out of order at row {row}"));
            }
            last = Some(row);
        }
        last.map(|_| ()).ok_or_else(|| "omit a draw door with no listed rows".into())
    }

    pub fn masks(self, letter: &mut Letter, which: Spot, allowed: Spot, masks: &[(u32, &[u64])]) -> Result<(), String> {
        self.listed(masks.iter().map(|&(r, _)| r))?;
        let width = self.words.div_ceil(64) as usize;
        if masks.iter().any(|(_, bits)| bits.len() != width) {
            return Err(format!("each mask needs {width} groups of 64 bits"));
        }
        let which = room(which, 4 * masks.len() as u64)?;
        let allowed = room(allowed, (8 * width * masks.len()) as u64)?;
        letter.numbers(which, masks.iter().map(|&(r, _)| r as i32));
        let bits = masks.iter().flat_map(|&(_, bits)| bits);
        for (place, group) in letter.put(allowed).as_chunks_mut::<8>().0.iter_mut().zip(bits) {
            place.copy_from_slice(&group.to_le_bytes());
        }
        Ok(())
    }

    pub fn requests(self, letter: &mut Letter, to: Spot, requests: &[Request]) -> Result<(), String> {
        self.listed(requests.iter().map(|r| r.row))?;
        let into = letter.put(room(to, 12 * requests.len() as u64)?);
        for (place, r) in into.as_chunks_mut::<12>().0.iter_mut().zip(requests) {
            write(place, [r.row, u32::from(r.top), u32::from(r.basis == Basis::Full)]);
        }
        Ok(())
    }

    fn word(self, id: i32) -> Result<Word, String> {
        if id == -1 {
            return Err("draw fault (invalid scores, no allowed word or invalid dice)".into());
        }
        if id < 0 || id as u32 >= self.words {
            return Err(format!("draw returned word {id} outside vocabulary of {}", self.words));
        }
        Ok(Word(id as u32))
    }

    /// The runner can return a fixed maximum-size answer. Only these rows asked.
    pub fn words(self, answer: &[u8]) -> Result<Vec<Word>, String> {
        let data = answer.get(..4 * self.rows as usize).ok_or("short draw answer")?;
        model::numbers(data).enumerate().map(|(r, id)| self.word(id).map_err(|e| format!("row {r}: {e}"))).collect()
    }

    fn log(self, entry: &[u8]) -> Result<Option<Log>, String> {
        let id = i32::from_le_bytes(entry[..4].try_into().unwrap());
        let logprob = f32::from_le_bytes(entry[4..].try_into().unwrap());
        if id == -1 && logprob == f32::NEG_INFINITY {
            return Ok(None);
        }
        let word = self.word(id)?;
        if !logprob.is_finite() || logprob > 0. {
            return Err(format!("invalid log probability {logprob} for word {id}"));
        }
        Ok(Some(Log { word, logprob }))
    }

    /// `answer` starts at the logs spot. The first slot must repeat the word
    /// from the draw door. Unused leaders can only trail the last actual one.
    pub fn logprobs(self, answer: &[u8], words: &[Word], requests: &[Request]) -> Result<Vec<Logs>, String> {
        self.listed(requests.iter().map(|r| r.row))?;
        if words.len() != self.rows as usize {
            return Err("wrong number of draws beside log probabilities".into());
        }
        let data = answer.get(..168 * requests.len()).ok_or("short log probability answer")?;
        data.as_chunks::<168>().0.iter().zip(requests).map(|(line, request)| {
            let row = request.row;
            let drawn = self.log(&line[..8])?.ok_or_else(|| format!("missing log probability for row {row}"))?;
            if drawn.word != words[row as usize] {
                return Err(format!("log probability for the wrong word on row {row}"));
            }
            let mut top: Vec<Log> = Vec::with_capacity(request.top as usize);
            for (i, entry) in line[8..].as_chunks::<8>().0.iter().enumerate() {
                let Some(log) = self.log(entry)? else { continue };
                if i != top.len() || i >= request.top as usize || top.iter().any(|a| a.word == log.word)
                    || top.last().is_some_and(|a| a.logprob < log.logprob)
                    || (log.word == drawn.word && log != drawn) {
                    return Err(format!("invalid leader {} on row {row}", i + 1));
                }
                top.push(log);
            }
            if !top.contains(&drawn) && (top.len() < request.top as usize || top.last().is_some_and(|a| a.logprob < drawn.logprob)) {
                return Err(format!("draw missing from leaders on row {row}"));
            }
            Ok(Logs { row, drawn, top })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::On;

    fn here(at: u64, bytes: u64) -> Spot {
        Spot { on: On::Here, at, bytes }
    }

    #[test]
    fn real_letter_muse_settings_same_place_after_moving() {
        let sample = Draw::new(1., 0.95, 64, 0., 0x1234_5678_9abc_def0).unwrap();
        let mut room = [0xff; 96];
        let mut letter = Letter::new(&mut room);
        let draws = [(Draw::Greedy, Pos(1)), (sample, Pos(70)), (sample, Pos(70))];
        assert_eq!(put(&mut letter, here(128, 96), &draws), Ok(Route::Bounded));
        assert_eq!(letter.parts(), &[(here(128, 96), 0)]);
        let encoded: Vec<_> = model::numbers(&room).map(|n| n as u32).collect();
        assert_eq!(&encoded[..8], &[0, 0x3f80_0000, 0, 1, 0, 0, 1, 0]);
        assert_eq!(&encoded[8..16], &[0x3f80_0000, 0x3f73_3333, 0, 64, 0x9abc_def0, 0x1234_5678, 70, 0]);
        assert_eq!(room[32..64], room[64..]);
        let mut alone = [0; 32];
        put(&mut Letter::new(&mut alone), here(0, 32), &draws[1..2]).unwrap();
        assert_eq!(alone, room[32..64]);
        let wide = Draw::new(1., 1., 0, 0.125, 0).unwrap();
        assert_eq!(put(&mut Letter::new(&mut room), here(0, 96), &[(wide, Pos(0))]), Ok(Route::Full));
        assert_eq!(put(&mut Letter::new(&mut room), here(0, 96), &draws[..1]), Ok(Route::Greedy));
        assert!(put(&mut Letter::new(&mut room), here(0, 32), &draws).is_err());
    }

    #[test]
    fn one_adjustment_per_row_and_word_including_branch_history() {
        let batch = Batch::new(3, 202048).unwrap();
        let penalties = Penalties::new(0.5, -0.25, 1.25).unwrap();
        let prompt = penalties.change(0, Word(919), 0., true, 0).unwrap();
        let repeated = penalties.change(1, Word(919), 1., false, 3).unwrap();
        let bias = penalties.change(2, Word(919), -1., false, 0).unwrap();
        let mut room = [0; 60];
        let mut letter = Letter::new(&mut room);
        assert!(batch.changes(&mut letter, here(0, 60), &[prompt, prompt]).is_err());
        assert!(batch.changes(&mut letter, here(0, 60), &[repeated, prompt]).is_err());
        assert!(letter.parts().is_empty());
        batch.changes(&mut letter, here(0, 60), &[prompt, repeated, bias]).unwrap();
        let values: Vec<_> = model::numbers(&room).map(|n| n as u32).collect();
        assert_eq!(values, [0, 919, 0, 0x3fa0_0000, 0, 1, 919, 0x3f80_0000, 0x3fa0_0000, 0xbe80_0000,
                            2, 919, 0xbf80_0000, 0x3f80_0000, 0]);
        // A fourth place names no row: the door looks at the row first and passes over it.
        let mut room = [0; 80];
        let mut letter = Letter::new(&mut room);
        assert!(batch.changes_in(&mut letter, here(0, 80), &[prompt, repeated, bias], 2).is_err());
        batch.changes_in(&mut letter, here(0, 80), &[prompt, repeated, bias], 4).unwrap();
        let more: Vec<_> = model::numbers(&room).map(|n| n as u32).collect();
        assert_eq!((&more[..15], &more[15..]), (&values[..], &[u32::MAX, 0, 0, 0x3f80_0000, 0][..]));
        assert!(Penalties::new(3., 1., 1.).is_err());
        assert!(Penalties::new(0., 0., 0.).is_err());
        assert!(penalties.change(0, Word(919), f32::NAN, false, 0).is_err());
    }

    /// An answer of 4,000 words with a penalty, a new word each time: nine lengths in all.
    #[test]
    fn a_growing_list_of_changes_keeps_its_length_for_many_words() {
        assert_eq!([1, 16, 17, 300, 4096, 4097, 10_000].map(Batch::places), [16, 16, 32, 512, 4096, 8192, 12_288]);
        let lengths = (1..=4096).map(Batch::places).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(lengths.into_iter().collect::<Vec<_>>(), [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]);
        assert!((1..20_000).all(|n| (n..=n + Batch::EMPTY).contains(&Batch::places(n))));
    }

    #[test]
    fn mask_and_requests_travel_only_for_listed_rows() {
        let batch = Batch::new(3, 65).unwrap();
        let mut room = [0xff; 64];
        let mut letter = Letter::new(&mut room);
        assert!(batch.masks(&mut letter, here(0, 4), here(16, 16), &[(1, &[1])]).is_err());
        batch.masks(&mut letter, here(0, 4), here(16, 16), &[(2, &[1 << 63, 1])]).unwrap();
        let wanted = [Request::new(1, 0, Basis::Drawn).unwrap(), Request::new(2, 20, Basis::Full).unwrap()];
        batch.requests(&mut letter, here(32, 24), &wanted).unwrap();
        assert_eq!(&room[..4], &[2, 0, 0, 0]);
        assert_eq!(&room[16..32], &[0, 0, 0, 0, 0, 0, 0, 128, 1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(model::numbers(&room[32..56]).collect::<Vec<_>>(), [1, 0, 0, 2, 20, 1]);
        assert!(Request::new(2, 21, Basis::Full).is_err());
    }

    #[test]
    fn a_short_answer_bad_id_or_spoiled_log_is_a_fault() {
        let batch = Batch::new(2, 202048).unwrap();
        let words = batch.words(&[0x97, 3, 0, 0, 0xe7, 14, 0, 0]).unwrap();
        assert_eq!(words, [Word(919), Word(3815)]);
        assert!(batch.words(&[0; 7]).is_err());
        assert!(batch.words(&[255; 8]).is_err());
        assert!(Batch::new(1, 64).unwrap().words(&64_i32.to_le_bytes()).is_err());
        let request = [Request::new(1, 2, Basis::Drawn).unwrap()];
        let pair = |id: i32, log: f32| [id.to_le_bytes(), log.to_le_bytes()].concat();
        let mut line = pair(-1, f32::NEG_INFINITY).repeat(21);
        let equal = -std::f32::consts::LN_2;
        line[..8].copy_from_slice(&pair(3815, equal));
        line[8..16].copy_from_slice(&pair(919, equal));
        line[16..24].copy_from_slice(&pair(3815, equal));
        let read = |b: &[u8]| batch.logprobs(b, &words, &request);
        let answer = read(&line).unwrap();
        assert_eq!(answer[0].drawn, Log { word: Word(3815), logprob: equal });
        assert_eq!(answer[0].top[0].word, Word(919));
        assert_eq!(answer[0].top.len(), 2);
        assert!(read(&line[..167]).is_err());
        for (at, bad) in [(0, pair(919, equal)), (0, pair(3815, f32::NAN)), (8, pair(919, 0.2)),
                          (16, pair(919, equal)), (24, pair(5, -4.)), (32, pair(-1, 0.))] {
            let mut spoiled = line.clone();
            spoiled[at..at+8].copy_from_slice(&bad);
            assert!(read(&spoiled).is_err());
        }
    }
}
