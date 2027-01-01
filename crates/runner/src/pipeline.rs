// SPDX-License-Identifier: Apache-2.0
//! Check each Part before a letter touches a slot. Every runner sees the
//! whole order. Works are FIFO on each edge, even after the client leaves.
use desk::{Depth, Overlap, OverlapTwo, Start, Work};
use units::{ChatNo, ChunkNo, Pos, Rows, SlotNo};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Chunk {
    chat: ChatNo,
    no: ChunkNo,
    slot: SlotNo,
    from: Pos,
    rows: Rows,
    depth: Depth,
    last: bool,
}

impl From<&desk::Prompt> for Chunk {
    fn from(p: &desk::Prompt) -> Self {
        Self { no: p.no, chat: p.chat, slot: p.slot, from: p.from, rows: p.rows, depth: p.depth, last: p.last.is_some() }
    }
}

// The small final passes move one stage at a time. Accept a simultaneous
// send and receive only for consecutive chunks (different banks modulo
// three) on distinct slots. advance checks the exact previous chunk again
// as it consumes the incoming edge before installing the new one.
fn final_handoff(old: Chunk, next: &Work, downstream: &[Option<Work>]) -> bool {
    let last = |w: &Work| {
        let p = &w.chunk;
        (w.first, w.end, w.of) == (0, 1, 1) && p.last.is_some() && matches!(p.depth, Depth::All | Depth::Alone { .. })
            && p.start.is_none() && (1..=576).contains(&p.rows.0)
            && p.from.0 as usize + p.rows.0 as usize == p.words.len()
    };
    old.last && last(next) && old.no.0.checked_add(1) == Some(next.chunk.no.0)
        && downstream[0].as_ref().is_some_and(last)
        && downstream.iter().flatten().all(|w| w.chunk.chat != next.chunk.chat && w.chunk.slot != next.chunk.slot)
}

#[derive(Clone, Copy, Debug)]
struct Running {
    chunk: Chunk,
    next: u8,
    of: u8,
}

/// An edge holds one completed prompt chunk. A board can have a different
/// chunk open, with all its live rows intact over an intervening Write.
#[derive(Clone, Debug)]
pub struct Pipeline {
    boards: Vec<Option<Running>>,
    edges: Vec<Option<Chunk>>,
    /// The chunks of a shared run on the first board, the youngest first, each with the piece it goes on with.
    shared: [Option<(Chunk, u8)>; 3],
}

impl Pipeline {
    pub fn new(stages: usize) -> Result<Self, String> {
        if !(2..=3).contains(&stages) {
            return Err(format!("expected two or three stages, got {stages}"));
        }
        Ok(Self { boards: vec![None; stages], edges: vec![None; stages - 1], shared: [None; 3] })
    }

    pub fn empty(&self) -> bool {
        self.shared.iter().all(Option::is_none) && self.boards.iter().all(Option::is_none) && self.edges.iter().all(Option::is_none)
    }

    /// A failed transition ends the pipeline. No later order may run.
    pub fn advance(&mut self, work: &[Option<Work>]) -> Result<usize, String> {
        if let Ok(overlap) = <&[_; 5]>::try_from(work) {
            return self.overlap(overlap);
        }
        if let Ok(overlap) = <&[_; 4]>::try_from(work) {
            return self.overlap_two(overlap);
        }
        if self.shared.iter().any(Option::is_some) {
            return Err("ordinary part before shared chunks left the first board".into());
        }
        if work.len() != self.boards.len() {
            return Err(format!("{} parts for {} stages", work.len(), self.boards.len()));
        }
        // An ordinary part reserves the landing through the part that takes it.
        for (stage, pending) in self.edges.iter().enumerate() {
            if let Some(old) = pending && let Some(w) = &work[stage] && w.end == w.of
                && !(work.len() == 3 && final_handoff(*old, w, &work[stage + 1..]))
            {
                return Err(format!("stage {stage} would overwrite {old:?}"));
            }
        }
        self.go_on(0, work)
    }

    /// What the boards from `from` on do in one part, and how many chunks they hand on.
    fn go_on(&mut self, from: usize, work: &[Option<Work>]) -> Result<usize, String> {
        let mut transfers = 0;
        // An arrival consumes only something sent in an earlier part.
        for (behind, item) in work.iter().enumerate().rev() {
            let (stage, Some(w)) = (from + behind, item) else { continue };
            let p = &w.chunk;
            let chunk = Chunk::from(p);
            if w.first >= w.end || w.end > w.of {
                return Err(format!("stage {stage} invalid part {}..{} of {}", w.first, w.end, w.of));
            }
            match self.boards[stage].take() {
                Some(open) if open.chunk == chunk && open.next == w.first && open.of == w.of => (),
                None if w.first == 0 => {
                    if stage != 0 && self.edges[stage - 1].take() != Some(chunk) {
                        return Err(format!("stage {stage} wrong incoming {chunk:?}"));
                    }
                }
                other => return Err(format!("stage {stage} cannot run {chunk:?} at {} after {other:?}", w.first)),
            }
            if w.end != w.of {
                self.boards[stage] = Some(Running { chunk, next: w.end, of: w.of });
            } else if let Some(edge) = self.edges.get_mut(stage) {
                *edge = Some(chunk);
                transfers += 1;
            }
        }
        Ok(transfers)
    }

    /// The first board has pieces of up to three chunks, the others go on as in an ordinary part. Three banks of a rail take turns: a chunk may be sent while the
    /// one before it is taken in, and not while that one still waits.
    fn overlap(&mut self, work: &[Option<Work>; 5]) -> Result<usize, String> {
        let (first, behind) = work.split_at(3);
        if self.boards.len() != 3 || self.boards[0].is_some() || work.iter().flatten().all(|w| w.first >= w.end) {
            return Err("a shared pass needs three stages, the first one without a chunk of its own, and something to do".into());
        }
        let sends = [first[2].as_ref(), behind[0].as_ref()].map(|w| w.is_some_and(|w| w.first < w.end && w.end == w.of));
        for (stage, pending) in self.edges.iter().enumerate() {
            let taken_in = behind[stage].as_ref().is_some_and(|w| w.first == 0 && Some(Chunk::from(&w.chunk)) == *pending);
            if sends[stage] && !taken_in && let Some(old) = pending {
                return Err(format!("stage {stage} would overwrite {old:?}"));
            }
        }
        let mut transfers = self.go_on(1, behind)?;

        let mut now = [None; 3];
        for (age, item) in first.iter().enumerate() {
            let Some(w) = item else { continue };
            let (p, (from, to, of)) = (&w.chunk, Overlap::PARTS[age]);
            // The first chunk of a chat opens a run or goes over the boards by itself.
            let begins = p.start.map_or(p.from != Pos::ZERO, |start| start.at() == p.from && matches!(start, Start::Empty | Start::Slot { .. }));
            if w.of != of || !(from <= w.first && w.first <= w.end && w.end <= to) || p.last.is_some() || !begins
                || p.depth != (Depth::First { layers: 21 }) || p.rows != Rows(4092)
                || !p.from.0.is_multiple_of(4) || p.from.0 as usize + 4092 + Overlap::MIN_TAIL.0 as usize > p.words.len()
                || ((p.from.0 + 4092) / 2).is_power_of_two()
            {
                return Err(format!("invalid shared piece for age {age}"));
            }
            now[age] = Some((Chunk::from(p), w));
        }
        // Behind a whole turn every chunk is one age older.
        let over = self.shared.iter().zip(Overlap::PARTS).all(|(one, (_, to, _))| one.is_none_or(|(_, next)| next == to));
        let mut before = self.shared;
        if over {
            before = [None, before[0], before[1]];
        }
        let enters = over && before[0].is_none() && now[0].is_some();
        for age in usize::from(enters)..3 {
            if before[age] != now[age].map(|(chunk, w)| (chunk, w.first)) {
                return Err(format!("lost, replaced or misplaced shared chunk of age {age}: {:?}", before[age]));
            }
        }
        if enters && let Some((new, w)) = now[0] {
            let follows = |(prior, _): (Chunk, u8)| prior.chat == new.chat && prior.slot == new.slot && w.chunk.start.is_none()
                && prior.from.plus(prior.rows) == new.from && prior.no.0.checked_add(1) == Some(new.no.0);
            if w.first != 0 || !(before[1].is_some_and(follows) || before[1].is_none() && before[2].is_none()) {
                return Err("shared chunks are not contiguous".into());
            }
            // The last board answers from what lies where its own layers would put their streams.
            let skips = |chunk: &Chunk| chunk.depth == Depth::First { layers: 21 };
            if !self.boards.iter().flatten().map(|r| &r.chunk).chain(self.edges.iter().flatten()).all(skips) {
                return Err("a shared pass begins beside a chunk that goes through all layers".into());
            }
        }
        // P answers the preceding piece in TURN. Advancing one chunk past
        // a gap in another would ask P to take an unsent question.
        let mut left = false;
        for (age, piece) in Overlap::TURN {
            let Some((_, w)) = now[age] else { continue };
            if piece >= w.end {
                left = true;
            } else if left {
                return Err(format!("shared turn skipped a piece before age {age} piece {piece}"));
            }
        }
        self.shared = now.map(|one| one.map(|(chunk, w)| (chunk, w.end)));
        if let Some((oldest, Overlap::PIECES)) = self.shared[2] {
            self.shared[2] = None;
            self.edges[0] = Some(oldest);
            transfers += 1;
        }
        Ok(transfers)
    }

    /// Two-board shared pass: three chunks on X (21 pieces in thirds of 7), layer 20 on P.
    fn overlap_two(&mut self, work: &[Option<Work>; 4]) -> Result<usize, String> {
        let (first, behind) = work.split_at(3);
        if self.boards.len() != 2 || self.boards[0].is_some() || work.iter().flatten().all(|w| w.first >= w.end) {
            return Err("a two-board shared pass needs two stages, the first one without a chunk of its own, and something to do".into());
        }
        let sends = first[2].as_ref().is_some_and(|w| w.first < w.end && w.end == w.of);
        let taken_in = behind[0].as_ref().is_some_and(|w| w.first == 0 && Some(Chunk::from(&w.chunk)) == self.edges[0]);
        if sends && !taken_in && let Some(old) = self.edges[0] {
            return Err(format!("stage 0 would overwrite {old:?}"));
        }
        let mut transfers = self.go_on(1, behind)?;

        let mut now = [None; 3];
        for (age, item) in first.iter().enumerate() {
            let Some(w) = item else { continue };
            let (p, (from, to, of)) = (&w.chunk, OverlapTwo::PARTS[age]);
            let begins = p.start.map_or(p.from != Pos::ZERO, |start| start.at() == p.from && matches!(start, Start::Empty | Start::Slot { .. }));
            if w.of != of || !(from <= w.first && w.first <= w.end && w.end <= to) || p.last.is_some() || !begins
                || p.depth != (Depth::First { layers: 21 }) || p.rows != Rows(4092)
                || !p.from.0.is_multiple_of(4) || p.from.0 as usize + 4092 + OverlapTwo::MIN_TAIL.0 as usize > p.words.len()
                || ((p.from.0 + 4092) / 2).is_power_of_two()
            {
                return Err(format!("invalid two-board shared piece for age {age}"));
            }
            now[age] = Some((Chunk::from(p), w));
        }
        let over = self.shared.iter().zip(&OverlapTwo::PARTS[..3]).all(|(one, (_, to, _))| one.is_none_or(|(_, next)| next == *to));
        let mut before = self.shared;
        if over {
            before = [None, before[0], before[1]];
        }
        let enters = over && before[0].is_none() && now[0].is_some();
        for age in usize::from(enters)..3 {
            if before[age] != now[age].map(|(chunk, w)| (chunk, w.first)) {
                return Err(format!("lost, replaced or misplaced two-board shared chunk of age {age}: {:?}", before[age]));
            }
        }
        if enters && let Some((new, w)) = now[0] {
            let follows = |(prior, _): (Chunk, u8)| prior.chat == new.chat && prior.slot == new.slot && w.chunk.start.is_none()
                && prior.from.plus(prior.rows) == new.from && prior.no.0.checked_add(1) == Some(new.no.0);
            if w.first != 0 || !(before[1].is_some_and(follows) || before[1].is_none() && before[2].is_none()) {
                return Err("two-board shared chunks are not contiguous".into());
            }
            let skips = |chunk: &Chunk| chunk.depth == Depth::First { layers: 21 };
            if !self.boards.iter().flatten().map(|r| &r.chunk).chain(self.edges.iter().flatten()).all(skips) {
                return Err("a two-board shared pass begins beside a chunk that goes through all layers".into());
            }
        }
        let mut left = false;
        for (age, piece) in OverlapTwo::TURN {
            let Some((_, w)) = now[age] else { continue };
            if piece >= w.end {
                left = true;
            } else if left {
                return Err(format!("two-board shared turn skipped a piece before age {age} piece {piece}"));
            }
        }
        self.shared = now.map(|one| one.map(|(chunk, w)| (chunk, w.end)));
        if let Some((oldest, OverlapTwo::PIECES)) = self.shared[2] {
            self.shared[2] = None;
            self.edges[0] = Some(oldest);
            transfers += 1;
        }
        Ok(transfers)
    }
}

#[test]
fn assisted_last_full_pass() {
    use desk::{Ask, Command, DeepSeekV41, Desk, Draw, Order, Question, Settings, Time, Word};
    // Seven full passes. The desk lends seven, then drains four ages. The
    // last lent pass leaves exactly 40 stripes of 64.
    let prompt = [Word(2581), Word(270), Word(9637)].into_iter().cycle().take(7 * 4092 + 2560).collect();
    let question = Question { prompt, most: Rows(32), ends: [Word(1)].into(), draw: Draw::Greedy, more: None };
    let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 1, longest: Pos(32768), company_us: 0 });
    desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
    let mut pipeline = Pipeline::new(3).unwrap();
    let mut ticks = 0;
    while let Some(Command::Pass(order)) = desk.next_pipeline(Time(1)) {
        if let Order::Part { work, .. } = &order {
            if ticks == 6 {
                let mut bad = work.clone();
                let last = &mut bad[0].as_mut().expect("seventh shared pass").chunk;
                assert_eq!(last.from, Pos(6 * 4092));
                last.words = last.words[..7 * 4092 + 2559].into();
                assert!(pipeline.clone().advance(&bad).is_err());
            }
            pipeline.advance(work).unwrap();
            ticks += 1;
        }
        if !order.answers().is_empty() { break; }
        desk.done(order.piece(), vec![]);
    }
    assert_eq!(ticks, 7 + 4);
    assert!(pipeline.empty());
}

#[test]
fn different_last_cuts_can_pass_on_adjacent_banks() {
    use desk::{Ask, Command, DeepSeekV41, Desk, Draw, Order, Question, Said, Settings, Time, Word};

    for cancel in [false, true] {
        let mut desk = Desk::new(DeepSeekV41::three_stages(), Settings { slots: 3, longest: Pos(270336), company_us: 60_000_000 });
        for _ in 0..3 {
            let prompt = [Word(2581), Word(270), Word(9637)].into_iter().cycle().take(32768).collect();
            let question = Question { prompt, most: Rows(1024), ends: [Word(107300)].into(), draw: Draw::Greedy, more: None };
            desk.arrive(Ask { question, alone: false, every_row: false }, Time(0)).unwrap();
        }
        let mut pipeline = Pipeline::new(3).unwrap();
        let mut tick = 0;
        let mut replies = Vec::new();
        while let Some(Command::Pass(o)) = desk.next_pipeline(Time(1)) {
            if let Order::Part { work, .. } = &o {
                if work.len() == 3 {
                    // A on X, then B/A, C/B/A, -/C/B, -/-/C.
                    for (stage, w) in work.iter().enumerate() {
                        let age = tick + 1 - stage as i32;
                        assert_eq!(w.as_ref().map(|v| v.chunk.chat), (1..=3).contains(&age).then_some(ChatNo(age as u64)));
                    }
                    if tick == 0 && cancel { assert!(desk.leave(ChatNo(1))); }
                    if tick == 1 {
                        let mut bad = work.clone();
                        bad[1] = None;
                        assert!(pipeline.clone().advance(&bad).is_err(), "lost the reader of the old bank");
                        let mut stale = work.clone();
                        stale[1].as_mut().unwrap().chunk.no.0 -= 3;
                        assert!(pipeline.clone().advance(&stale).is_err(), "late packet on the same bank");
                        let mut wrong = work.clone();
                        wrong[0].as_mut().unwrap().chunk.slot = SlotNo(0);
                        assert!(pipeline.clone().advance(&wrong).is_err(), "slot still owned by A");
                        let mut reused = work.clone();
                        reused[0].as_mut().unwrap().chunk.no.0 += 2;
                        assert!(pipeline.clone().advance(&reused).is_err(), "sent on the bank still being read");
                    }
                    tick += 1;
                }
                pipeline.advance(work).unwrap();
            } else {
                assert!(pipeline.empty());
            }
            let said = o.answers().iter().map(|_| Said { words: vec![Word(107300)], logs: None, drafts: Rows(0) }).collect();
            replies.extend(desk.done(o.piece(), said).into_iter().map(|g| g.chat));
        }
        assert_eq!(tick, 5);
        assert_eq!(replies, [ChatNo(1), ChatNo(2), ChatNo(3)][usize::from(cancel)..]);
        assert!(pipeline.empty() && desk.is_idle());
    }
}
