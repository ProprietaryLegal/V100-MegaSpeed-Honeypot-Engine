// SPDX-License-Identifier: Apache-2.0
//! The staged writer uses the same text index as a single board.
use crate::chat::{Doing, Next, Running};
use crate::copies::{Copies, Repeat, Text};
use crate::desk::{Flight, Kind};
use crate::{ChatNo, Desk, Draw, Model, Order, PieceNo, Pos, Proposed, Question, Round, RoundNo, Rows, Word};

const WIDTH: Rows = Rows(6);
// Leave room for the three rounds and a normal restart.
const ROOM: u32 = 4 * WIDTH.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Line {
    Idle,
    Watching(Repeat, Rows),
    OneAhead(Repeat, Rows),
    TwoAhead(Repeat, Rows),
    Broken,
    /// All five guesses of the round that comes next are worth their rows, and no copy goes on behind them. So the last stage guesses on, in this order.
    Asked(PieceNo),
    /// It has. A round on this may go out before the one under way is through.
    Found(Early),
    /// That round stands in line behind the one under way.
    Ahead(Early),
}

/// A round on words that nobody has checked: the one with which the round before it must end, and guesses behind that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Early {
    words: [Word; 5],
    rows: Rows,
}

impl Early {
    fn words(&self) -> &[Word] {
        &self.words[..self.rows.0 as usize]
    }

    /// As many of the words as are worth a row, and none if the round would hardly ever be right or bring next to nothing.
    fn worth(found: &crate::Drafts) -> Option<Self> {
        let words = <[Word; 5]>::try_from(&found.words[..]).ok()?;
        assert_eq!(found.chances.len(), words.len(), "who guesses on says how sure it is");
        let chance = |n: usize| found.chances[n].parts();
        let rows = (0..5).take_while(|&n| 20 * chance(n) >= chance(0)).count();
        // What comes of it if its first word is right: a word a row, as likely as the row's own is.
        let brings = (0..rows).map(chance).sum::<u64>();
        (chance(0) >= crate::Chance::SURE.parts() / 4 && brings >= 2 * chance(0)).then_some(Self { words, rows: Rows(rows as u32) })
    }
}

pub(super) enum Action {
    Ordinary,
    Wait,
    Send(Order),
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(test, derive(Hash))]
pub(super) struct Writer {
    chat: ChatNo,
    /// Answer length at the last proposal. Only confirmed words score it.
    before: usize,
    line: Line,
}

impl Writer {
    pub(super) fn holds(&self, chat: ChatNo) -> bool {
        self.chat == chat && self.line != Line::Idle
    }

    fn confirm(&mut self, index: &mut Copies, text: Text<'_>) {
        index.observe(text.1.len() - self.before - 1);
        index.learn(text);
        self.before = text.1.len();
    }
}

fn limit(q: &Question, longest: Pos) -> u32 {
    longest.0.min(Pos::of(q.prompt.len()).0.saturating_add(q.most.0))
}

/// Nor does anybody guess a row of a picture, though a passage of the prompt may come to one.
fn stops(q: &Question, words: &[Word]) -> bool {
    words.iter().any(|w| *w == Word(129279) || q.ends.contains(w) || talk::pictures::is_cell(*w))
}

fn plain(r: &Running) -> bool {
    let ask = &r.chat.ask;
    let draw = match ask.question.draw {
        Draw::Greedy => true,
        Draw::Sampled(d) => d.top_k() == 0 && d.top_p() == 1. && d.min_p() == 0.,
    };
    !ask.every_row && !ask.alone && ask.question.more.as_ref().is_none_or(|more| !more.changes_scores()) && draw
}

impl<M: Model> Desk<M> {
    /// Learn a chat's prompt into its persistent staged word index while the cards finish reading it.
    pub(crate) fn tidy_staged_copies(&mut self) {
        if !(1..=3).contains(&self.stages()) {
            return;
        }
        let longest = self.settings.longest;
        for r in self.running.iter().filter(|r| r.doing == Doing::FirstWord && plain(r)) {
            let q = &r.chat.ask.question;
            let end = limit(q, longest);
            self.lanes.copies.entry(r.chat.no).or_insert_with(|| {
                let mut index = Copies::new(q.prompt.len(), end as usize, 127);
                index.learn(Text(&q.prompt, &[]));
                index
            });
        }
    }

    /// What the next round of a lone writer has to check. Before a round whose guesses are all worth their rows goes an order for the last stage: behind the round it
    /// would have to wait until that has come through the other stages.
    pub(super) fn prepare_writer(&mut self) -> Option<Order> {
        let stages = self.stages();
        let in_line = self.in_line();
        let copy_width = self.model.copy_write_rows();
        debug_assert!(copy_width >= WIDTH);
        let r = match self.running.as_mut_slice() {
            [r] if self.waiting.is_empty() && self.lanes.is_empty() && self.leaving.is_empty() && plain(r) => r,
            _ => {
                self.lanes.writer = None;
                return None;
            }
        };
        let q = &r.chat.ask.question;
        let prompt = &q.prompt;
        let end = limit(q, self.settings.longest);
        // The word index belongs to the chat and survives interruptions; only the writer's line resets.
        let index = self.lanes.copies.entry(r.chat.no).or_insert_with(|| {
            let mut index = Copies::new(prompt.len(), end as usize, 127);
            index.learn(Text(prompt, &[]));
            index
        });
        let writer = &mut self.lanes.writer;
        if writer.as_ref().is_none_or(|w| w.chat != r.chat.no) {
            index.reset_run();
            *writer = Some(Box::new(Writer { chat: r.chat.no, before: 0, line: Line::Idle }));
        }
        let Doing::Writing { answer, next: Next::Ready { drafts: Proposed::Here(drafts) }, .. } = &mut r.doing else {
            return None;
        };
        let w = writer.as_mut().unwrap();
        // Its order for the last stage has gone out already, and the round itself is next.
        let asked = matches!(w.line, Line::Asked(_) | Line::Found(_));
        // An early round that came to nothing may still be under way. Nobody waits for it: the right one goes in behind it,
        // as long as the pipeline has room so `next_command` will actually issue this round.
        if asked || !self.flight.iter().all(Flight::is_void) || in_line >= stages || !drafts.parents.is_empty() {
            return None;
        }
        let text = Text(prompt, answer);
        // The last stage guesses on from the keys of these five guesses. A void round behind the last one has written over those from the seventh place on, so they are
        // whole only if no such round went out or the last one kept a single word. (By the pieces given out: the void round's answer may be back already.)
        let whole = r.last.0 == self.given.pieces || w.before != 0 && answer.len() == w.before + 1;
        w.confirm(index, text);
        let room = Rows(end - r.done.0 - 1).min(copy_width);
        // Behind a miss the oldest receipt still owns the next drafts.
        let offered = match w.line {
            Line::Broken => None,
            Line::Idle => index.propose(text, room, true),
            _ => unreachable!("the oldest write is still under way"),
        };
        let solo = drafts.solo_count();
        let chosen = offered.filter(|p| index.pays(*p, solo, true));
        if let Some(pick) = chosen {
            *drafts = pick.drafts(text);
        }
        let solo = drafts.solo_count();
        let sent = Rows(1 + solo as u32);
        index.issue(chosen, offered.filter(|_| chosen.is_none()), sent);
        w.line = Line::Idle;
        if stages >= 2 && (sent == copy_width || sent == WIDTH) && room >= sent && !stops(q, &drafts.words[..solo])
            && let Some(source) = index.repeat(text, &drafts.words[..solo])
        {
            w.line = Line::Watching(source, sent);
        } else if stages >= 2 && room >= WIDTH && chosen.is_none() && whole && self.model.guesses_on() && !stops(q, &drafts.words[..solo])
            // One guess at a time: with the three rounds in line that is all a stage ever has before it.
            && self.flight.iter().all(|f| f.kind != Kind::Guess)
            && solo == 5
            && let [a, b, c, d, e] = drafts.words[..]
        {
            let (piece, word) = (PieceNo(self.given.pieces + 1), *answer.last().expect("a writer has a word"));
            w.line = Line::Asked(piece);
            return Some(Order::Guess { piece, chat: r.chat.no, slot: r.slot, from: r.done, words: [word, a, b, c, d, e], draw: q.draw });
        }
        None
    }

    /// The last stage has guessed on. Nobody may want it any more: the round before it is through, or somebody else has come.
    pub(crate) fn guessed(&mut self, piece: PieceNo, found: Proposed) {
        let Proposed::Here(found) = found else { panic!("a guess without its words") };
        if let Some(w) = self.lanes.writer.as_mut().filter(|w| w.line == Line::Asked(piece)) {
            w.line = Early::worth(&found).map_or(Line::Idle, Line::Found);
        }
    }

    /// A round that keeps all its guesses ends with a word that can be guessed too. A round on that goes out while the one before it is still on its way through the
    /// stages, and is right behind it. If it was right, its words come after the time of one stage instead of all of them. If not, the right round follows at once and
    /// nothing is lost: the stages that worked at the wrong one had nothing else to do.
    fn go_early(&mut self) -> Action {
        let w = self.lanes.writer.as_mut().expect("a line has a writer");
        let Some(r) = self.running.iter_mut().find(|r| r.chat.no == w.chat) else {
            // The chat has ended. What it still has under way comes to nothing, and whoever takes its slot stands behind that on every stage.
            self.lanes.writer = None;
            return Action::Ordinary;
        };
        let q = &r.chat.ask.question;
        let Doing::Writing { answer, round, next } = &mut r.doing else { unreachable!("a round without a writer") };
        // First the round on which the last stage guesses on has yet to go out, then it is under way, and then its words are in the answer.
        let (sent, through) = (matches!(next, Next::UnderWay { .. }), answer.len() > w.before);
        match w.line {
            Line::Ahead(early) if through => {
                w.line = Line::Idle;
                let ahead = self.flight.iter_mut().find(|f| f.kind == Kind::Round && f.answers == [w.chat]).expect("the early round is under way");
                if answer.len() - w.before == WIDTH.0 as usize && answer.last() == Some(&early.words[0]) {
                    let index = self.lanes.copies.get_mut(&w.chat).expect("writer has a word index");
                    w.confirm(index, Text(&q.prompt, answer));
                    index.issue(None, None, early.rows);
                    r.last = ahead.piece;
                    r.done = r.done.plus(early.rows);
                    *next = Next::UnderWay { rows: early.rows };
                } else {
                    ahead.answers[0] = ChatNo(0);
                }
                Action::Ordinary
            }
            Line::Ahead(_) => Action::Wait,
            Line::Asked(_) if !through => Action::Ordinary,
            Line::Found(_) if !sent && !through => Action::Ordinary,
            Line::Found(early) if sent && self.waiting.is_empty() && limit(q, self.settings.longest) - r.done.0 >= ROOM && !stops(q, early.words()) => {
                // As with copies the slot remembers the furthest place that may be written over.
                let slot = &mut self.slots[r.slot.0 as usize];
                self.model.ordered(&mut slot.memory, r.done.plus(early.rows), &q.prompt);
                slot.cache.version = self.cache_clock.next();
                *round = RoundNo(round.0 + 1);
                w.line = Line::Ahead(early);
                let order = Round {
                    chat: w.chat, slot: r.slot, no: *round, from: r.done, rows: early.rows, draw: q.draw, words: early.words().to_vec(),
                    parents: vec![], pages: Default::default(), scores: vec![], beside_prompt: false, copies_on: false,
                };
                Action::Send(Order::Write { piece: PieceNo(self.given.pieces + 1), rounds: vec![order] })
            }
            Line::Asked(_) | Line::Found(_) => {
                w.line = Line::Idle;
                Action::Ordinary
            }
            _ => unreachable!("a line of copies"),
        }
    }

    /// The ordinary receipt path advances only the oldest round. Before
    /// taking another event, promote its successor or retire its followers.
    pub(super) fn follow(&mut self) -> Action {
        let full = self.in_line() >= self.stages();
        let Some(w) = &mut self.lanes.writer else { return Action::Ordinary };
        match w.line {
            Line::Idle => return Action::Ordinary,
            Line::Asked(_) | Line::Found(_) | Line::Ahead(_) => return self.go_early(),
            Line::Watching(..) | Line::OneAhead(..) | Line::TwoAhead(..) | Line::Broken => (),
        }
        let Some(r) = self.running.iter_mut().find(|r| r.chat.no == w.chat) else {
            // End, length, disconnect or stop text. Desk::done already
            // discards a departed chat's receipts. Keep its slot until then.
            if !self.flight.is_empty() {
                return Action::Wait;
            }
            self.lanes.writer = None;
            return Action::Ordinary;
        };
        if w.line == Line::Broken {
            return if self.flight.is_empty() { Action::Ordinary } else { Action::Wait };
        }
        let q = &r.chat.ask.question;
        let Doing::Writing { answer, round, next } = &mut r.doing else { unreachable!("a copy without a writer") };
        let text = Text(&q.prompt, answer);
        if matches!(next, Next::Ready { .. }) {
            assert!(self.flight.iter().all(|f| f.piece != r.last), "writing receipts must arrive in order");
            let (source, width, shorter) = match w.line {
                Line::Watching(..) => {
                    assert!(self.flight.iter().all(Flight::is_void));
                    w.line = Line::Idle;
                    return Action::Ordinary;
                }
                Line::OneAhead(s, width) => (s, width, Line::Watching(s, width)),
                Line::TwoAhead(s, width) => (s, width, Line::OneAhead(s, width)),
                _ => unreachable!(),
            };
            let before = Text(&q.prompt, &answer[..w.before]);
            if answer[w.before..] != source.take(before, 0, width.0 as usize) {
                // The guesses alone do not prove the next anchor.
                // Keep the receipt count, retire only the delivery address.
                for flight in self.flight.iter_mut().filter(|f| !f.is_void()) {
                    assert_eq!(flight.answers, [w.chat]);
                    flight.answers[0] = ChatNo(0);
                }
                w.line = Line::Broken;
                return Action::Wait;
            }
            let index = self.lanes.copies.get_mut(&w.chat).expect("writer has a word index");
            w.confirm(index, text);
            index.issue(Some(source.pick_wide(text, width)), None, width);
            w.line = shorter;
            r.last = self.flight.iter().find(|f| !f.is_void()).expect("the passage goes on").piece;
            r.done = r.done.plus(width);
            *next = Next::UnderWay { rows: width };
        }
        let (count, source, width, longer) = match w.line {
            Line::Watching(s, width) => (1, s, width, Line::OneAhead(s, width)),
            Line::OneAhead(s, width) => (2, s, width, Line::TwoAhead(s, width)),
            Line::TwoAhead(..) => return Action::Wait,
            _ => unreachable!(),
        };
        // A round begun early that came to nothing may still stand before these.
        let mut own = self.flight.iter().filter(|f| !f.is_void());
        assert_eq!(own.next().map(|f| f.piece), Some(r.last), "writing receipts must arrive in order");
        assert_eq!(1 + own.count(), count);
        if full || !self.waiting.is_empty() {
            return Action::Wait;
        }
        let from = r.done.plus(Rows((count as u32 - 1) * width.0));
        if limit(q, self.settings.longest) - from.0 < 4 * width.0 {
            return Action::Wait;
        }
        let words = source.take(text, count * width.0 as usize - 1, width.0 as usize);
        if stops(q, &words) {
            return Action::Wait;
        }
        // Record the furthest possible ring overwrite now. The chat's
        // logical position still belongs to the oldest outstanding write.
        let slot = &mut self.slots[r.slot.0 as usize];
        self.model.ordered(&mut slot.memory, from.plus(width), &q.prompt);
        slot.cache.version = self.cache_clock.next();
        *round = RoundNo(round.0 + 1);
        w.line = longer;
        let order = Round {
            chat: w.chat, slot: r.slot, no: *round, from, rows: width, draw: q.draw, words,
            parents: vec![], pages: Default::default(), scores: vec![], beside_prompt: false, copies_on: false,
        };
        Action::Send(Order::Write { piece: PieceNo(self.given.pieces + 1), rounds: vec![order] })
    }
}

#[cfg(test)]
mod tests {
    use crate::{Ask, Command, DeepSeekV41, Desk, Draw, Order, Pos, Question, Rows, Said, Settings, Time, Word};
    use std::collections::VecDeque;
    use std::time::Instant;

    /// The `Copies` index belongs to the chat and survives interruptions; only the writer's line
    /// resets, resuming in microseconds rather than rebuilding 500,000 words, and freeing the index
    /// when the chat leaves.
    #[test]
    fn finding_7_prepare_writer_rebuilds_500k_index_on_every_interruption() {
        let mut desk = Desk::new(
            DeepSeekV41::three_stages(),
            Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
        );
        let ask = |n: u32, salt: u32, most: u32| Ask {
            question: Question {
                prompt: (0..n).map(|i| Word(100 + ((i + salt * 131) % 50_000))).collect(),
                most: Rows(most),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let mut now = Time(1_000);
        let long = desk.arrive(ask(500_000, 1, 50), now).unwrap();
        let mut line = VecDeque::new();
        let finish_one = |desk: &mut Desk<DeepSeekV41>, line: &mut VecDeque<Order>, now: &mut Time| -> Order {
            let o = line.pop_front().expect("desk must have an order in flight");
            now.0 += 15_000;
            let said = if o.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(200)], logs: None, drafts: Rows(0) }]
            };
            desk.done(o.piece(), said);
            o
        };
        // Drive Chat 1 until it completes one writing round alone and holds its Copies index.
        loop {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                line.push_back(o);
            }
            let o = finish_one(&mut desk, &mut line, &mut now);
            if matches!(o, Order::Write { .. }) {
                break;
            }
        }
        assert!(desk.lanes.writer.as_ref().is_some_and(|w| w.chat == long));
        assert!(desk.lanes.copies.contains_key(&long));
        // A 10-word chat arrives and finishes.
        let short = desk.arrive(ask(10, 2, 1), now).unwrap();
        let mut short_done = false;
        while !short_done {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                line.push_back(o);
            }
            let o = line.pop_front().expect("desk must not stall");
            now.0 += 15_000;
            let said = if o.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(200)], logs: None, drafts: Rows(0) }]
            };
            for got in desk.done(o.piece(), said) {
                if got.chat == short && got.finish.is_some() {
                    short_done = true;
                }
            }
        }
        // Drain any remaining in-flight write of `long` without calling next_pipeline yet.
        while let Some(o) = line.pop_front() {
            now.0 += 15_000;
            let said = if o.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(200)], logs: None, drafts: Rows(0) }]
            };
            desk.done(o.piece(), said);
        }
        assert!(desk.lanes.writer.is_none(), "interruption resets only the writer's line");
        let retained = desk.lanes.copies.contains_key(&long);
        let t0 = Instant::now();
        let cmd = desk.next_pipeline(now);
        let resume_time = t0.elapsed();
        assert!(matches!(cmd, Some(Command::Pass(Order::Write { .. }))));
        assert!(
            retained,
            "500,000-word Copies index was dropped on a 10-word interruption (resume took {resume_time:?})",
        );
        assert!(
            resume_time < std::time::Duration::from_millis(2),
            "resuming after interruption took {resume_time:?}, expected no 500k index rebuild",
        );
        // Leaving returns the chat's word index memory.
        assert!(desk.leave(long));
        assert!(!desk.lanes.copies.contains_key(&long), "chat's Copies index must be freed on leave");
    }
}
