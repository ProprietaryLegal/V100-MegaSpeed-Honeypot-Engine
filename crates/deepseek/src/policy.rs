// SPDX-License-Identifier: Apache-2.0
use desk::{Cut, DeepSeekV41, Depth, Drafts, Ending, Layers, Memory, Model, Prompt, Reading, Record, Save, Sizes, Start};
use std::sync::Arc;
use units::{Pos, Rows, Word};
use crate::{family::PASS, read::sweep::{Cuts, Group}};

/// Use the actual staged desk. The host carries five ids instead of a count.
/// That also lets X look up Engram for proposals while preparing a letter.
#[derive(Clone, Debug)]
pub struct Policy {
    desk: DeepSeekV41,
    /// The last of three boards has the drafter in one launch a step, which can guess on behind guesses, and nothing else to do until the first two are through a round.
    /// Not on two boards. MEASURED there, code and prose behind 1,000 words, with and without it by turns on one server: 1.5 % fewer words a second. A round begun
    /// early on two boards costs half a round, not a third, and it brings two words where another round brings four.
    onward: bool,
    /// Resident fast packs with two or three boards pack 2..=4 concurrent writers or single-chat copy rounds up to 8 rows.
    multi_write: bool,
    pieces: u32,
    paired: bool,
    /// Where the pack has its pictures.
    tower: Option<desk::Tower>,
}

impl Policy {
    pub(crate) const PAIR_AT: u32 = 60_000;

    pub fn new(cards: usize) -> Result<Self, String> {
        Self::with_pass_for(cards, Rows(PASS as u32), cards != 12)
    }

    pub(crate) fn with_pass_for(cards: usize, pass: Rows, offloaded: bool) -> Result<Self, String> {
        let pieces = pass.0 / PASS as u32;
        if !pass.0.is_multiple_of(PASS as u32) || !(1..=8).contains(&pieces) || (!offloaded && pieces != 1) {
            return Err("1214 expects a pass of 4092 rows, or two to eight such pieces on one or two boards".into());
        }
        // Only packs with experts in ordinary memory end a prompt alone; resident packs use Exact.
        let ending = if offloaded { Ending::Alone } else { Ending::Exact };
        match cards {
            4 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 40, full_ms: 34. }], lag: vec![], ending, lends: false },
                onward: false,
                multi_write: false,
                pieces,
                paired: false,
                tower: None,
            }),
            12 => Ok(Self { desk: DeepSeekV41::three_stages(), onward: true, multi_write: true, pieces, paired: false, tower: None }),
            // Estimate from the same desk at 30 and 34 ms/layer.
            8 => Ok(Self {
                desk: DeepSeekV41 { stages: vec![Layers { count: 20, full_ms: 30. }, Layers { count: 20, full_ms: 34. }], lag: vec![if pieces > 1 { 1 } else { 2 }], ending, lends: false },
                onward: false,
                multi_write: !offloaded,
                pieces,
                paired: false,
                tower: None,
            }),
            _ => Err("expected one, two or three four-card boards".into()),
        }
    }

    /// Adjust the three-board layer split when a twelve-card pack moves layer 28 from P to Y (`14 / 29 / 40`).
    pub(crate) fn with_yp(mut self, yp: usize) -> Self {
        if self.desk.stages.len() == 3 {
            self.desk.stages[1].count = (yp - 14) as u8;
            self.desk.stages[2].count = (40 - yp) as u8;
        }
        self
    }

    pub(crate) fn paired(self, paired: bool) -> Self {
        Self { paired, ..self }
    }

    /// Whether the last board can answer for the first one, guess on behind guesses, or pack multi-chat rounds hangs on the pack: it needs the planes.
    pub(crate) fn lending(mut self, planes: bool) -> Self {
        self.desk.lends &= planes;
        self.onward &= planes;
        self.multi_write &= planes;
        self
    }

    /// Enable or disable two-board attention assist on an eight-card resident EXL3 pack.
    pub(crate) fn lending_two(mut self, on: bool) -> Self {
        self.desk.lends = on;
        self
    }

    /// What is left of a prompt as one group, however wide. None where the cards read chunk by chunk, or all in one.
    fn rest(&self, r: &Reading) -> Option<Cuts> {
        let alone = self.pieces > 1 && !r.every_row && self.next_chunk(r).depth != Depth::All;
        alone.then(|| Cuts::new(r.end.since(r.at).0 as usize, true))
    }

    /// So many full pieces the widest group has.
    pub(crate) fn capacity(&self, longest: Pos) -> u64 {
        // The desk must leave room for at least one answer.
        let all = Reading { began: Pos::ZERO, at: Pos::ZERO, end: Pos(longest.0 - 1), every_row: false, from_edge: true };
        self.rest(&all).map_or(0, |cuts| cuts.keys().min(self.pieces as usize) as u64)
    }

    /// The first board looks at pictures.
    pub fn seeing(self, pictures: bool) -> Self {
        Self { tower: pictures.then_some(crate::tower::TURNS), ..self }
    }
}

impl Model for Policy {
    type Memory = Memory;
    type Proposal = Drafts;
    fn sizes(&self) -> Sizes {
        self.desk.sizes()
    }
    fn lag(&self) -> &[u8] {
        self.desk.lag()
    }
    fn lends(&self) -> bool {
        self.desk.lends()
    }
    fn guesses_on(&self) -> bool {
        self.onward
    }
    fn multi_write_rows(&self) -> usize {
        if self.multi_write { 8 } else { 1 }
    }
    fn write_times(&self) -> Option<&desk::WriteTimes> {
        if !self.multi_write {
            return None;
        }
        match self.desk.stages.len() {
            3 => Some(&DeepSeekV41::THREE_BOARD_TIMES),
            2 => Some(&DeepSeekV41::TWO_BOARD_EXL3_TIMES),
            _ => None,
        }
    }
    fn copy_write_rows(&self) -> Rows {
        if self.multi_write { Rows(8) } else { Rows(6) }
    }
    /// As many pieces as one, so that an expert missing in a layer is fetched once for all of them. The last group takes the prompt's end along.
    fn group(&self, r: &Reading) -> Option<Cut> {
        let rest = self.rest(r)?;
        // Spread the cost of a fetch evenly: nine full pieces go as five and four.
        let left = rest.keys();
        let count = left.div_ceil(left.div_ceil(self.pieces as usize));
        let ends = count == left;
        let cuts = if ends { rest } else { Cuts::new(count * PASS as usize, false) };
        Some(Cut {
            rows: Rows(cuts.rows() as u32),
            depth: if ends { Depth::Alone { from: 20 } } else { Depth::First { layers: 21 } },
            // Through layer 19 every piece's attention and then all their experts, a layer at a time. What is behind them lies on the second
            // board or on the same one: one part for the keys of layer 20 and, on the same board, the end's place, and then the end's layers.
            parts: {
                let (sweeps, last) = (20 * (cuts.count() + 1), if ends { 20 } else { 0 });
                if self.lag().is_empty() { vec![(sweeps + 1 + last) as u8] } else { vec![sweeps as u8, last.max(1) as u8] }
            },
            save: ends.then_some(Save::Prompt),
        })
    }
    fn lone_group(&self, r: &Reading) -> Option<Cut> {
        let mut cut = self.group(r)?;
        if !self.paired || r.end.since(r.began).0 < Self::PAIR_AT {
            return Some(cut);
        }
        // Match P's last return to X's ending, including the
        // active part that joins the restores and makes layer 20 keys.
        if cut.save.is_none() {
            assert!(cut.rows.0 >= 6 * PASS as u32);
            cut.parts.fill(crate::read::sweep::PARTS);
            let remaining = Cuts::new(r.end.since(r.at.plus(cut.rows)).0 as usize, true);
            if remaining.keys() <= self.pieces as usize {
                cut.parts[1] = remaining.ending_parts();
            }
        } else if r.at != r.began {
            cut.parts[0] = Cuts::new(cut.rows.0 as usize, true).ending_parts();
        }
        Some(cut)
    }
    fn reserves_stages(&self, parts: &[u8]) -> bool {
        self.paired && matches!(parts, [crate::read::sweep::PARTS, _])
    }
    fn is_group(&self, chunk: &Prompt) -> bool {
        self.pieces > 1 && Group::is(chunk)
    }
    fn tower(&self) -> Option<desk::Tower> {
        self.tower
    }
    fn next_chunk(&self, r: &Reading) -> Cut {
        let mut cut = self.desk.next_chunk_with_staged_rows(r);
        // A separate store is not bound. Do not advertise interior saves.
        if cut.save == Some(Save::Place) {
            cut.save = None;
        }
        cut
    }
    fn unused(&self) -> Memory {
        self.desk.unused()
    }
    fn reach(&self) -> Rows {
        self.desk.reach()
    }
    fn begin(&self, m: &mut Memory, start: Start, saved: Option<Memory>) {
        assert!(
            matches!(start, Start::Empty | Start::Slot { .. }) && saved.is_none(),
            "no external store"
        );
        self.desk.begin(m, start, None);
    }
    fn ordered(&self, m: &mut Memory, to: Pos, prompt: &Arc<[Word]>) {
        self.desk.ordered(m, to, prompt);
    }
    fn pick_up(&self, m: &Memory, r: Option<&Record>, words: &[Word]) -> Option<Start> {
        self.desk.pick_up(m, r, words)
    }
    fn pick_up_with_prefix<'a>(
        &self,
        m: &Memory,
        r: Option<&Record>,
        words: &[Word],
        rp: Option<&desk::Prefix>,
        cp: Option<&desk::Prefix>,
        qp: &dyn Fn() -> Option<&'a desk::Prefix>,
    ) -> Option<Start> {
        self.desk.pick_up_with_prefix(m, r, words, rp, cp, qp)
    }
}

/// Number of target inputs to keep. Row zero consumes the anchor even
/// when the first proposal loses. The final output is the next anchor.
pub fn verify(inputs: &[Word], target: &[Word]) -> Result<Rows, String> {
    if !(1..=8).contains(&inputs.len())
        || target.len() != inputs.len()
        || !inputs.iter().chain(target).copied().all(crate::text)
    {
        return Err("expected one to eight text inputs with matching target rows".into());
    }
    Ok(Rows(1 + inputs[1..].iter().zip(target).take_while(|(a, b)| a == b).count() as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The legal and law1 prompts from served.jsonl first diverged at
    // tokens 31 and 32 when read with the old equal-thirds ending.
    #[test]
    fn legal_and_law1_follow_the_twelve_card_cuts() {
        let mut law1 = vec![4092; 12];
        law1.extend([2747, 1216, 896, 448]);
        for (len, cuts) in [(6695, vec![3879, 1408, 960, 448]), (54411, law1)] {
            let skips = |end| if len - end >= 2560 { Depth::First { layers: 21 } } else { Depth::All };
            follow(12, 0, len, &cuts, skips);
        }
    }

    fn follow(cards: usize, began: u32, end: u32, cuts: &[u32], depth: impl Fn(u32) -> Depth) {
        let policy = Policy::new(cards).unwrap();
        let mut read = Reading { began: Pos(began), at: Pos(began), end: Pos(end), every_row: false, from_edge: began == 0 };
        for &rows in cuts {
            let cut = policy.next_chunk(&read);
            let to = read.at.0 + rows;
            assert_eq!((cut.rows, cut.depth), (Rows(rows), depth(to)), "{cards} cards, {began}..{end} at {}", read.at.0);
            assert_eq!(cut.parts.len(), cards / 4);
            assert!(cut.parts.iter().all(|n| *n > 0));
            if cards == 8 && matches!(cut.depth, Depth::First { .. }) {
                assert_eq!(cut.parts[1], 1, "only layer 20 remains on board P");
            }
            assert_eq!(cut.save, (to == end).then_some(desk::Save::Prompt));
            read.at = Pos(to);
        }
        assert_eq!(read.at, read.end);
    }

    /// By hand: 512 rows and the rest of a division by four end a read, full chunks lie before them, and a rest below 64 takes 64
    /// from the chunk before it. A read counts from where the chat goes on.
    #[test]
    fn with_experts_in_the_hosts_memory_a_prompt_ends_by_itself() {
        let mut law1 = vec![4092; 13];
        law1.extend([700, 515]);
        for (began, len, cuts) in [
            (0, 768, vec![256, 512]),
            (0, 984, vec![472, 512]),
            (0, 4604, vec![4092, 512]),
            (0, 4608, vec![4032, 64, 512]),
            (0, 4667, vec![4088, 64, 515]),
            (0, 4668, vec![4092, 64, 512]),
            (0, 6695, vec![4092, 2088, 515]),
            (0, 54411, law1),
            (128_000, 1001, vec![488, 513]),
        ] {
            let end = began + len;
            for cards in [8, 4] {
                follow(cards, began, end, &cuts, |to| if to == end { Depth::Alone { from: 20 } } else { Depth::First { layers: 21 } });
                follow(cards, began, began + 767, &[767], |_| Depth::All);
                follow(cards, began, began + 5, &[5], |_| Depth::All);
            }
        }
        // Scores for every row need all of them.
        let mut read = Reading { began: Pos(0), at: Pos(0), end: Pos(6695), every_row: true, from_edge: true };
        while read.at < read.end {
            let cut = Policy::new(4).unwrap().next_chunk(&read);
            assert_eq!(cut.depth, Depth::All);
            read.at = read.at.plus(cut.rows);
        }
    }

    #[test]
    fn first_disagreement_is_the_next_anchor() {
        // Two public prompts with a common beginning, then the next real word.
        let [we, the, people, end] = [Word(2581), Word(270), Word(9637), Word(1)];
        assert_eq!(verify(&[we, the, people], &[the, people, end]), Ok(Rows(3)));
        assert_eq!(verify(&[we, the, people], &[the, end, people]), Ok(Rows(2)));
        assert_eq!(verify(&[we, the, people], &[people, the, end]), Ok(Rows(1)));
        assert!(verify(&[we, the], &[the]).is_err());
    }

    /// On 12 cards, an active 500,000-word reader must get its next chunk after at most 8 short
    /// questions or 4,092 short rows have jumped ahead of it, finishing in the exact predicted
    /// number of orders, while no short question waits behind more than one long chunk.
    #[test]
    fn finding_4_long_prompt_starves_under_short_questions() {
        use desk::{Ask, Command, Desk, Draw, Order, Question, Said, Settings};
        use std::collections::VecDeque;
        use units::Time;

        let ask = |n: u32, salt: u32, most: u32| Ask {
            question: Question {
                prompt: (0..n).map(|i| Word(100 + ((i + salt * 131) % 90_000))).collect(),
                most: Rows(most),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        // 1) Under a continuous stream of short questions beside a writer, the 500k reader makes
        //    steady progress instead of getting 0 orders across 200 short questions.
        {
            let mut desk = Desk::new(
                Policy::new(12).unwrap(),
                Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
            );
            let mut now = Time(1_000);
            let writer = desk.arrive(ask(64, 0, 5000), now).unwrap();
            let mut line = VecDeque::new();
            let drive_one = |desk: &mut Desk<Policy>, line: &mut VecDeque<Order>, now: &mut Time| -> Order {
                while let Some(Command::Pass(o)) = desk.next_pipeline(*now) {
                    line.push_back(o);
                }
                let o = line.pop_front().expect("desk must not stall");
                now.0 += 15_000;
                let said = if o.answers().is_empty() {
                    vec![]
                } else {
                    vec![Said { words: vec![Word(200)], logs: None, drafts: Drafts::default() }]
                };
                desk.done(o.piece(), said);
                o
            };
            while !matches!(drive_one(&mut desk, &mut line, &mut now), Order::Write { .. }) {}
            let long = desk.arrive(ask(500_000, 1, 16), now).unwrap();
            let mut long_chunks = 0usize;
            while long_chunks == 0 {
                let o = drive_one(&mut desk, &mut line, &mut now);
                if let Order::Part { work, out: Some(no), .. } = &o
                    && work.last().and_then(Option::as_ref).is_some_and(|w| w.chunk.chat == long && w.chunk.no == *no)
                {
                    long_chunks += 1;
                }
            }
            let mut short_sent = 0u32;
            let mut short_done = 0u32;
            let mut long_orders_after = 0usize;
            let mut active_short = 0usize;
            for _ in 0..4 {
                short_sent += 1;
                desk.arrive(ask(500, 10 + short_sent, 1), now).unwrap();
                active_short += 1;
            }
            while short_done < 205 {
                while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                    if short_done >= 5 {
                        let touches_long = match &o {
                            Order::Part { work, .. } => work.iter().flatten().any(|w| w.chunk.chat == long),
                            Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() == long),
                            _ => false,
                        };
                        if touches_long {
                            long_orders_after += 1;
                        }
                    }
                    line.push_back(o);
                }
                let o = line.pop_front().expect("desk must not stall");
                now.0 += 15_000;
                let said = if o.answers().is_empty() {
                    vec![]
                } else {
                    vec![Said { words: vec![Word(200)], logs: None, drafts: Drafts::default() }]
                };
                for got in desk.done(o.piece(), said) {
                    if got.chat != writer && got.chat != long && got.finish.is_some() {
                        short_done += 1;
                        active_short -= 1;
                        while short_sent < 230 && active_short < 4 {
                            short_sent += 1;
                            desk.arrive(ask(500, 10 + short_sent, 1), now).unwrap();
                            active_short += 1;
                        }
                    }
                }
            }
            assert!(
                long_orders_after > 0,
                "active 500,000-word reader got 0 orders across 200 consecutive short questions",
            );
        }

        // 2) Exact predicted order count for a 500,000-word prompt (125 chunks: 121*4092 + 2308 + 1216 + 896 + 448)
        //    with a fresh short question arriving at every step, testing BOTH the 8-question cap and the 4,092-row cap:
        //    - 500 words (1 chunk/short): 8 shorts/gap (8-question cap, 4,000 <= 4,092 rows) -> 125*8 + 132 = 1132 orders
        //    - 1,000 words (2 chunks/short: 552 + 448): 4 shorts/gap (4,092-row cap, 4,000 rows) -> 125*(4*2) + 132 = 1132 orders
        //    - 1,001 words (1 chunk/short): 4 shorts/gap (4,092-row cap, 4,004 rows) -> 125*4 + 132 = 632 orders
        for (short_len, shorts_per_gap, chunks_per_short) in [
            (500u32, 8usize, 1usize),
            (1_000u32, 4usize, 2usize),
            (1_001u32, 4usize, 1usize),
        ] {
            let mut desk = Desk::new(
                Policy::new(12).unwrap(),
                Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
            );
            let mut now = Time(1_000);
            let long = desk.arrive(ask(500_000, 1, 1), now).unwrap();
            let mut line = VecDeque::new();
            let mut short_seq = 0u32;
            let mut total_orders = 0usize;
            let mut shorts_started_before_final = 0usize;
            let mut long_chunks_between_shorts = 0usize;
            let mut max_long_chunks_between_shorts = 0usize;
            let mut long_finished = false;
            let mut long_chunks_seen = 0usize;
            short_seq += 1;
            desk.arrive(ask(short_len, 100 + short_seq, 1), now).unwrap();
            let mut live_shorts = 1usize;
            while !long_finished {
                while live_shorts < 4 {
                    short_seq += 1;
                    desk.arrive(ask(short_len, 100 + short_seq, 1), now).unwrap();
                    live_shorts += 1;
                }
                while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                    total_orders += 1;
                    let is_long_start = match &o {
                        Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() == long),
                        Order::Part { work, .. } => work[0].as_ref().is_some_and(|w| w.chunk.chat == long),
                        _ => false,
                    };
                    let short_new = match &o {
                        Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() != long && matches!(c, desk::Chunk::Read(p) if p.start.is_some())),
                        Order::Part { work, .. } => work[0].as_ref().is_some_and(|w| w.chunk.chat != long && w.chunk.start.is_some() && w.first == 0),
                        _ => false,
                    };
                    let is_short_start = match &o {
                        Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() != long),
                        Order::Part { work, .. } => work[0].as_ref().is_some_and(|w| w.chunk.chat != long),
                        _ => false,
                    };
                    if is_long_start {
                        long_chunks_seen += 1;
                        long_chunks_between_shorts += 1;
                        max_long_chunks_between_shorts = max_long_chunks_between_shorts.max(long_chunks_between_shorts);
                    } else if is_short_start {
                        if short_new && long_chunks_seen < 125 {
                            shorts_started_before_final += 1;
                        }
                        long_chunks_between_shorts = 0;
                    }
                    line.push_back(o);
                }
                let o = line.pop_front().expect("desk must not stall");
                now.0 += 30_000;
                let said = if o.answers().is_empty() {
                    vec![]
                } else {
                    vec![Said { words: vec![Word(200)], logs: None, drafts: Drafts::default() }]
                };
                for got in desk.done(o.piece(), said) {
                    if got.chat == long && got.finish.is_some() {
                        long_finished = true;
                    } else if got.chat != long && got.finish.is_some() {
                        live_shorts -= 1;
                    }
                }
            }
            // Predicted orders (500,000 words = 121*4092 + 2308 + 1216 + 896 + 448 = 125 chunks):
            // - Before each of chunks 1..=125, `shorts_per_gap` short questions enter, each taking `chunks_per_short` Order::Reads.
            // - Chunks 1..=124 each take 1 Order::Read (124 orders).
            // - Final chunk 125 (448 rows, parts [3, 3, 3], lag [1, 2]) enters via ordinary_part(Parts::All)
            //   (1 order on X), then interrupted() finishes it with Parts::One (3 on Y + 1 lag + 3 on P = 7),
            //   for 8 orders total.
            let predicted = 125 * shorts_per_gap * chunks_per_short + 124 + 8;
            assert_eq!(shorts_started_before_final, 125 * shorts_per_gap);
            assert_eq!(
                total_orders, predicted,
                "500k prompt with {short_len}-word shorts (cap {shorts_per_gap}/gap): got {total_orders}, expected {predicted}",
            );
            assert!(
                max_long_chunks_between_shorts <= 1,
                "short question waited behind {max_long_chunks_between_shorts} consecutive long chunks (max allowed: 1)",
            );
        }
    }

    /// While a 500,000-word prompt reads alone in `Overlap`, `lanes.rs:167` keeps `self.lanes.shared`
    /// as `Some(empty)` until the last chunk leaves Y and P, and `lanes.rs:336` only clears an empty
    /// `shared` when `writes == true`. A 100-word question arriving mid-run waits through multiple full
    /// `Parts::All` turns, including 2 full turns where Board X (`work[0..3]`) is completely idle.
    #[test]
    fn finding_6_short_question_waits_for_empty_overlap_drain() {
        use desk::{Ask, Command, Desk, Draw, Order, Question, Said, Settings};
        use std::collections::VecDeque;
        use units::Time;

        let mut desk = Desk::new(
            Policy::new(12).unwrap(),
            Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
        );
        let ask = |n: u32, salt: u32, most: u32| Ask {
            question: Question {
                prompt: (0..n).map(|i| Word(100 + ((i + salt * 131) % 90_000))).collect(),
                most: Rows(most),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let mut now = Time(1_000);
        desk.arrive(ask(500_000, 1, 16), now).unwrap();
        let mut line = VecDeque::new();
        let mut orders = vec![];
        // Run until Overlap reaches steady state (all 3 X banks populated).
        loop {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                orders.push(o.clone());
                line.push_back(o);
            }
            let o = line.pop_front().expect("desk must not stall");
            let full_x = matches!(&o, Order::Part { work, .. } if work.len() == 5 && work[..3].iter().all(Option::is_some));
            now.0 += 280_000;
            desk.done(o.piece(), vec![]);
            if full_x {
                break;
            }
        }
        // Arrive while the server is in steady state.
        let short = desk.arrive(ask(100, 2, 1), now).unwrap();
        let mut waited_orders = 0usize;
        let mut idle_x_orders = 0usize;
        let mut entered = false;
        while !entered {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                let has_short = match &o {
                    Order::Read { chunks, .. } => chunks.iter().any(|c| c.chat() == short),
                    Order::Part { work, .. } => work.iter().flatten().any(|w| w.chunk.chat == short),
                    _ => false,
                };
                if has_short {
                    entered = true;
                } else {
                    waited_orders += 1;
                    if let Order::Part { work, .. } = &o
                        && work.len() == 5
                        && work[..3].iter().all(Option::is_none)
                    {
                        idle_x_orders += 1;
                    }
                }
                orders.push(o.clone());
                line.push_back(o);
            }
            if entered {
                break;
            }
            let o = line.pop_front().expect("desk must not stall");
            now.0 += 280_000;
            let said = if o.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(200)], logs: None, drafts: Drafts::default() }]
            };
            desk.done(o.piece(), said);
        }
        assert_eq!(
            idle_x_orders, 0,
            "100-word short question waited behind {waited_orders} full Overlap orders including \
             {idle_x_orders} full turns where Board X (work[0..3]) was completely idle",
        );
        // Drain to idle and verify the 12-card rail protocol carries out every Overlap->ordinary_part handoff cleanly.
        assert!(desk.leave(units::ChatNo(1)));
        loop {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                orders.push(o.clone());
                line.push_back(o);
            }
            let Some(o) = line.pop_front() else { break };
            now.0 += 280_000;
            let said = if o.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(200)], logs: None, drafts: Drafts::default() }]
            };
            desk.done(o.piece(), said);
        }
        let mut pipeline = runner::pipeline::Pipeline::new(3).unwrap();
        for o in &orders {
            if let Order::Part { work, .. } = o {
                pipeline.advance(work).unwrap();
            }
        }
        assert!(pipeline.empty());
        use model::Family;
        let root = json::parse(include_bytes!("../tests/1214.json")).unwrap();
        let family = crate::DeepSeek::with_planes(root.at("config").object().unwrap()).unwrap();
        let fit = family.fit(44 << 30, &model::Wishes { longest: Some(Pos(524_288)), chats: Some(2), ..Default::default() }).unwrap();
        assert!(crate::strangers::packets(&fit.parts, &orders) > 0);
    }

    /// On 8 cards (`stages() == 2`), `next_pipeline()` lets a short question pass a waiting
    /// long prompt and enter right behind the in-flight chunk without extra long chunks.
    #[test]
    fn finding_9_eight_card_short_question_blocked_by_long_waiter_and_double_chunk() {
        use desk::{Ask, Command, Desk, Draw, Order, Question, Said, Settings};
        use std::collections::VecDeque;
        use units::Time;

        let mut desk = Desk::new(
            Policy::new(8).unwrap(),
            Settings { slots: 8, longest: Pos(524_288), company_us: 60_000_000 },
        );
        let ask = |n: u32, salt: u32, most: u32| Ask {
            question: Question {
                prompt: (0..n).map(|i| Word(100 + ((i + salt * 131) % 90_000))).collect(),
                most: Rows(most),
                ends: [Word(1)].into(),
                draw: Draw::Greedy,
                more: None,
            },
            alone: false,
            every_row: false,
        };
        let mut now = Time(1_000);
        let active_long = desk.arrive(ask(500_000, 1, 16), now).unwrap();
        let mut line = VecDeque::new();
        // Admit active_long and let its first 4,092-row chunk start.
        let Some(Command::Pass(first)) = desk.next_pipeline(now) else { panic!("expected first chunk") };
        line.push_back(first);
        // Now a 100,000-word waiter and a 100-word short question arrive.
        let waiting_long = desk.arrive(ask(100_000, 2, 16), now).unwrap();
        let short = desk.arrive(ask(100, 3, 1), now).unwrap();
        let mut long_chunks_before_short = 0usize;
        let mut waiting_long_entered_first = false;
        let mut short_entered = false;
        while !short_entered {
            while let Some(Command::Pass(o)) = desk.next_pipeline(now) {
                let chat_of = match &o {
                    Order::Read { chunks, .. } => Some(chunks[0].chat()),
                    Order::Part { work, .. } => work[0].as_ref().map(|w| w.chunk.chat),
                    _ => None,
                };
                if chat_of == Some(short) {
                    short_entered = true;
                } else if chat_of == Some(active_long) || chat_of == Some(waiting_long) {
                    long_chunks_before_short += 1;
                    if chat_of == Some(waiting_long) {
                        waiting_long_entered_first = true;
                    }
                }
                line.push_back(o);
            }
            if short_entered {
                break;
            }
            let o = line.pop_front().expect("desk must not stall");
            now.0 += 200_000;
            let said = if o.answers().is_empty() {
                vec![]
            } else {
                vec![Said { words: vec![Word(200)], logs: None, drafts: Drafts::default() }]
            };
            desk.done(o.piece(), said);
        }
        assert!(
            !waiting_long_entered_first && long_chunks_before_short == 0,
            "on 8 cards, 100-word short question waited behind {long_chunks_before_short} newly issued \
             4,092-row long chunks (100,000-word waiter admitted ahead of short: {waiting_long_entered_first})",
        );
    }
}
