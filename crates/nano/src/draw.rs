// SPDX-License-Identifier: Apache-2.0
//! Only the target draws. A proposal always goes through target verification.
use crate::family::VOCAB;
use desk::{Batching, Draw, Log, Logs, Scores};
use layers::dice::{self, Basis, Batch, Request};
use model::{Lay, Letter, Spot};
use units::{Pos, Word};

const GROUP: u64 = 8;
const PANEL: i32 = 64;
pub(crate) const LOG_BYTES: u64 = 21 * 8;

/// One chat's asking rows are consecutive, even at the end of a long read.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Choice {
    pub first: i32,
    pub target: i32,
    pub rows: i32,
    pub group: usize,
    pub changes: usize,
    pub offset: u64,
    pub masks: usize,
    pub logs: bool,
    pub preserve: bool,
}

impl Choice {
    fn plain(self) -> bool {
        !self.preserve && !self.logs && self.masks == 0 && self.changes == 0
    }

    fn beside(self, next: Self) -> bool {
        self.plain() && next.plain() && self.first + self.rows == next.first && self.target + self.rows == next.target
    }

    /// Only adjacent hidden rows and target positions can use one
    /// projection. Edits, masks and score requests keep their chat's indices.
    /// Plain neighbours are cut at every eighth row, wherever a chat ends:
    /// rounds of one length then are one shape, however their rows are dealt
    /// out over the chats, and find their recording again.
    pub fn append(self, choices: &mut Vec<Self>) {
        if !self.plain() {
            return choices.push(self);
        }
        let mut rest = Self { group: 0, offset: 0, ..self };
        if let Some(last) = choices.last_mut()
            && last.beside(rest)
        {
            let more = rest.rows.min(GROUP as i32 - last.rows);
            last.rows += more;
            rest = Self { first: rest.first + more, target: rest.target + more, rows: rest.rows - more, ..rest };
        }
        if rest.rows > 0 {
            choices.push(rest);
        }
    }

    /// The narrow scorer reads up to eight rows. Use the 32- or 64-row
    /// projection when adjacent draws fill at least half the smaller tile.
    pub fn panels(mut choices: &[Self]) -> impl Iterator<Item = Self> {
        std::iter::from_fn(move || {
            let (&first, tail) = choices.split_first()?;
            let mut panel = first;
            let mut used = 1;
            for &next in tail {
                if !panel.beside(next) || panel.rows + next.rows > PANEL {
                    break;
                }
                panel.rows += next.rows;
                used += 1;
            }
            if panel.rows < 16 {
                choices = tail;
                Some(first)
            } else {
                choices = &choices[used..];
                Some(panel)
            }
        })
    }
}

pub(crate) struct Drawing {
    pub dice: Spot,
    pub changes: Spot,
    pub which: Spot,
    pub allowed: Spot,
    pub requests: Spot,
    pub scores: Spot,
    pub gathered: Spot,
    pub board: Spot,
    pub drawn: Spot,
}

impl Drawing {
    pub fn new(lay: &mut Lay, chats: u64, cards: u64) -> Self {
        let rows = GROUP * chats;
        let words = VOCAB as u64;
        let batch = rows.min(PANEL as u64);
        Self {
            dice: lay.take(dice::bytes(rows)),
            // Each group's changes start at the next multiple of 16 bytes.
            changes: lay.take(20 * (Batching::CHANGES as u64 + Batch::EMPTY as u64 * chats) + 16 * chats),
            which: lay.take(rows * 4),
            allowed: lay.take(rows * (words / 8)),
            requests: lay.take(rows * 12),
            scores: lay.take(batch * 2 * (words / cards)),
            gathered: lay.take(batch * 2 * words),
            board: lay.fit(doors::draw::Pick::board_bytes(batch as i32)),
            drawn: lay.take(batch * 4),
        }
    }

    /// Random draws follow target order, even when a chat is skipped.
    pub fn dice_at(&self, target: i32, rows: i32) -> Spot {
        self.dice.part(dice::bytes(target as u64), dice::bytes(rows as u64))
    }

    pub fn inputs(&self) -> [Spot; 5] {
        [self.dice, self.changes, self.which, self.allowed, self.requests]
    }

    pub fn log_bytes(chats: u64) -> u64 {
        GROUP * chats * LOG_BYTES
    }

    pub fn write(&self, letter: &mut Letter, group: usize, offset: &mut u64, asking: Asking<'_>) -> Choice {
        let Asking {
            first,
            target,
            rows,
            draw,
            pos,
            scores,
        } = asking;
        let draws = (0..rows).map(|i| (draw, Pos(pos.0 + i as u32))).collect::<Vec<_>>();
        dice::put(letter, self.dice_at(target, rows), &draws).expect("checked Nano dice");
        let batch = Batch::new(rows as u32, VOCAB as u32).expect("one chain");
        let mut changes = vec![];
        let mut masks = vec![];
        let top = scores.first().and_then(|s| s.top);
        assert!(scores.is_empty() || scores.len() == rows as usize);
        for (r, s) in scores.iter().enumerate() {
            assert_eq!(s.top, top);
            let [p, f, rep] = s.penalties;
            let penalties = dice::Penalties::new(p, f, rep).expect("checked penalties");
            for c in &s.changes {
                changes.push(
                    penalties
                        .change(r as u32, c.word, c.bias, c.prompt, c.count)
                        .expect("checked bias"),
                );
            }
            if let Some(bits) = &s.allowed {
                masks.push((r as u32, bits.as_slice()));
            }
        }
        let start = *offset;
        // A chat with a penalty brings another change with nearly every word.
        let places = Batch::places(changes.len());
        if places > 0 {
            batch
                .changes_in(letter, self.changes.from(start), &changes, places)
                .expect("ordered changes");
            *offset += (places as u64 * 20).next_multiple_of(16);
        }
        if !masks.is_empty() {
            batch
                .masks(
                    letter,
                    group_at(self.which, group, 4),
                    group_at(self.allowed, group, VOCAB as u64 / 8),
                    &masks,
                )
                .expect("checked vocabulary masks");
        }
        if let Some(n) = top {
            batch
                .requests(letter, group_at(self.requests, group, 12), &requests(rows as usize, n))
                .expect("checked requests");
        }
        Choice {
            first,
            target,
            rows,
            group,
            changes: places,
            offset: start,
            masks: masks.len(),
            logs: top.is_some(),
            preserve: draw == Draw::Greedy && changes.is_empty() && masks.is_empty(),
        }
    }
}

pub(crate) struct Asking<'a> {
    pub first: i32,
    pub target: i32,
    pub rows: i32,
    pub draw: Draw,
    pub pos: Pos,
    pub scores: &'a [Scores],
}

pub(crate) fn group_at(spot: Spot, group: usize, bytes: u64) -> Spot {
    spot.part(group as u64 * GROUP * bytes, GROUP * bytes)
}

fn requests(rows: usize, top: u8) -> Vec<Request> {
    (0..rows)
        .map(|i| Request::new(i as u32, top, Basis::Full).expect("checked top"))
        .collect()
}

pub(crate) fn read_logs(answer: &[u8], words: &[Word], top: u8) -> Result<Vec<Logs>, String> {
    let batch = Batch::new(words.len() as u32, VOCAB as u32)?;
    let log = |l: dice::Log| Log::new(l.word, l.logprob);
    batch
        .logprobs(answer, words, &requests(words.len(), top))?
        .into_iter()
        .map(|r| {
            Ok(Logs {
                drawn: log(r.drawn)?,
                top: r.top.into_iter().map(log).collect::<Result<_, _>>()?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pieces of a round in which each chat has so many rows. `biased`: one that has a bias for one word.
    fn dealt(rows: &[i32], biased: Option<usize>) -> Vec<Choice> {
        let (mut choices, mut first) = (vec![], 0);
        for (group, &rows) in rows.iter().enumerate() {
            let changes = usize::from(biased == Some(group));
            Choice { first, target: first, rows, group, changes, offset: 0, masks: 0, logs: false, preserve: false }.append(&mut choices);
            first += rows;
        }
        choices
    }

    fn places(choices: &[Choice]) -> Vec<(i32, i32)> {
        choices.iter().map(|c| (c.first, c.rows)).collect()
    }

    /// Three rounds of sixteen chats at temperature 1 as a server at work had them: a chat that repeats an earlier passage gets more rows, others fewer.
    #[test]
    fn rounds_of_one_length_are_one_shape_however_the_rows_are_dealt_out() {
        let even = dealt(&[2; 16], None);
        assert_eq!(places(&even), [(0, 8), (8, 8), (16, 8), (24, 8)]);
        for rows in [[1, 2, 2, 2, 2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1], [4, 4, 1, 1, 1, 1, 1, 1, 2, 4, 2, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 4, 4, 4, 4]] {
            assert_eq!(rows.iter().sum::<i32>(), 32);
            assert_eq!(dealt(&rows, None), even);
        }
    }

    #[test]
    fn a_chat_with_a_bias_keeps_its_own_place() {
        let choices = dealt(&[2, 3, 2, 4, 4], Some(2));
        assert_eq!(places(&choices), [(0, 5), (5, 2), (7, 8)]);
        assert_eq!((choices[1].group, choices[1].changes), (2, 1));
    }
}
