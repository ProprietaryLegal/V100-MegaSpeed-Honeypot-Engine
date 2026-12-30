// SPDX-License-Identifier: Apache-2.0
use crate::Sizes;
use crate::memory::{Memory, Operator};
use crate::positions::token;
use crate::tower::{See, Tower};
use crate::round::{Batch, Drafter, End, Shape, steps};
use crate::slot::{Boundary, Context, Lexicon, Recent, Slot};
use desk::{Chunk, Depth, Draw, Order, Pages, Save, Start};
use desk::{Log, Logs, Scores};
use layers::dice::{self, Route};
use model::{Letter, Part, Plan, Said, Spot, Step};
use pack::qwen4::draft::WINDOW;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use units::{ChatNo, PAGE, Pos, Word};

pub struct Share {
    pub(crate) tower: Option<Tower>,
    pub(crate) angles: Arc<layers::Angles>,
    pub(crate) sizes: Sizes,
    pub(crate) memory: Memory,
    pub(crate) slots: Vec<Slot>,
    pub(crate) lexicon: Option<Arc<Lexicon>>,
    pub(crate) table: Arc<OnceLock<Result<Arc<Lexicon>, String>>>,
}

struct Input<'a> {
    prompt: Option<&'a desk::Prompt>,
    slot: usize,
    chat: ChatNo,
    start: Option<Start>,
    from: Pos,
    words: &'a [Word],
    pages: &'a Pages,
    draw: Draw,
    scores: &'a [Scores],
    end: End,
    drafter: Drafter,
}

fn inputs(order: &Order) -> Vec<Input<'_>> {
    match order {
        Order::Read { chunks, .. } => chunks
            .iter()
            .map(|chunk| {
                let Chunk::Read(p) = chunk else { panic!("mixed orders disabled") };
                assert!(p.depth == Depth::All);
                assert!(matches!(p.save, None | Some(Save::Prompt)), "store checkpoints require a named state copy");
                let at = p.from.0 as usize;
                Input {
                    prompt: Some(p),
                    slot: usize::from(p.slot.0),
                    chat: p.chat,
                    start: p.start,
                    from: p.from,
                    words: &p.words[at..at + p.rows.0 as usize],
                    pages: &p.pages.common,
                    draw: p.last.unwrap_or(Draw::Greedy),
                    scores: p.scores.as_slice(),
                    end: End::Prompt { last: p.last.is_some(), save: p.save.is_some() },
                    // A replay of the final pass ends at the same word. Only the drafter's last window matters.
                    drafter: if p.words.len() - at - p.rows.0 as usize >= WINDOW as usize { Drafter::Rests } else { Drafter::Guesses },
                }
            })
            .collect(),
        Order::Write { rounds, .. } => rounds
            .iter()
            .map(|r| {
                assert!(r.parents.is_empty(), "Qwen4 verifies chains only");
                assert_eq!(r.words.len(), r.rows.0 as usize);
                Input {
                    prompt: None,
                    slot: usize::from(r.slot.0),
                    chat: r.chat,
                    start: None,
                    from: r.from,
                    words: &r.words,
                    pages: &r.pages.common,
                    draw: r.draw,
                    scores: &r.scores,
                    end: End::Verify,
                    drafter: if r.copies_on { Drafter::Keeps } else { Drafter::Guesses },
                }
            })
            .collect(),
        _ => panic!("expected a Qwen4 read or write"),
    }
}

fn join(index: usize, slot: &mut Slot, pages: &Pages, m: &Memory, letter: &mut Letter) {
    slot.pages.join_with(pages, &m.pool, letter, |letter, source, dest, rows| {
        assert_eq!(rows, pages.read_only.0 % PAGE);
        let bytes = u64::from(rows / 4) * 256;
        for layer in &m.layers {
            if bytes > 0
                && let Operator::Indexed { pages: cache, .. } = layer.mixer
            {
                let index = |p: u32| cache.index.part(u64::from(p) * 1024, bytes);
                letter.copy(index(dest), index(source));
            }
        }
    });
    if !pages.add.is_empty() {
        let to = m.sheets[index].table.part(u64::from(pages.first.0 / PAGE) * 4, pages.add.len() as u64 * 4);
        letter.numbers(to, pages.add.iter().map(|p| p.0 as i32));
    }
}

fn requests(scores: &[Scores]) -> Vec<dice::Request> {
    scores
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.top.map(|top| dice::Request::new(i as u32, top, dice::Basis::Full).expect("checked top count")))
        .collect()
}

impl Part for Share {
    type Shape = Batch;
    /// Bind once before sending orders. There is no device copy of this table.
    fn bind(&mut self, folder: &Path) -> Result<(), String> {
        if self.lexicon.is_some() {
            return Err("Qwen4 host table already bound".into());
        }
        crate::draft::bind(&mut self.memory, folder)?;
        crate::sift::bind(&mut self.memory, folder)?;
        self.lexicon = Some(self.table.get_or_init(|| Lexicon::open(folder, &self.sizes).map(Arc::new)).clone()?);
        Ok(())
    }
    fn plan(&self) -> &Plan {
        &self.memory.plan
    }
    fn beside(&self) -> Vec<(Arc<pack::Pack>, Spot)> {
        self.tower.iter().map(Tower::beside).collect()
    }
    fn answer_bytes(&self, batch: &Batch) -> u64 {
        if matches!(batch.0[0].end, End::See(_)) {
            return 0;
        }
        batch
            .0
            .iter()
            .map(|shape| {
                self.memory.reply_bytes * shape.slot as u64
                    + if shape.logs > 0 {
                        Memory::LOG_OFFSET + shape.logs as u64 * 168
                    } else if self.memory.draft.is_some() && shape.asking() != 0 && shape.drafter == Drafter::Guesses {
                        crate::draft::REPLY
                    } else {
                        (shape.asking() as u64 * 4).max(4)
                    }
            })
            .max()
            .expect("nonempty order")
    }
    fn recorded(&self) -> Vec<Batch> {
        Shape::all().into_iter().chain(self.memory.draft.is_some().then(Shape::copying)).map(|s| Batch(vec![s])).collect()
    }
    fn comes_again(&self, batch: &Batch) -> bool {
        // The preset graphs cover slot zero with a greedy head. The
        // runner records other recurring writer groups by slot and draw.
        batch.0.iter().all(|shape| shape.end == End::Verify)
    }
    fn others(&self) -> Vec<Batch> {
        let mut scored = Shape::new(1, End::Verify);
        scored.route = Route::Bounded;
        scored.changes = 1;
        scored.masks = 1;
        scored.logs = 1;
        [Route::Bounded, Route::Full]
            .into_iter()
            .map(|route| {
                let mut shape = Shape::new(8, End::Verify);
                shape.route = route;
                shape
            })
            .chain([scored])
            .chain((self.memory.pass > 8).then(|| Shape::new(self.memory.pass as usize, End::Prompt { last: true, save: true })))
            .map(|s| Batch(vec![s]))
            .chain((self.slots.len() > 1).then(|| {
                Batch(
                    (0..self.slots.len())
                        .map(|slot| {
                            let mut group = Shape::new(1, End::Verify);
                            group.slot = slot;
                            group
                        })
                        .collect(),
                )
            }))
            .chain(self.tower.iter().map(|_| See::warm().batch()))
            .collect()
    }
    fn shorter(&self, batch: &Batch, rows: u32) -> Option<Batch> {
        let [shape] = batch.0[..] else { return None };
        (matches!(shape.end, End::Prompt { .. }) && (9..shape.rows()).contains(&(rows as usize))).then(|| Batch(vec![Shape::new(rows as usize, shape.end)]))
    }
    fn steps(&self, shape: &Batch) -> Vec<Step> {
        let end = shape.0[0].end;
        if let End::See(see) = end {
            return self.tower.as_ref().expect("pictures.hpk").steps(see);
        }
        let mut out = steps(&self.memory, shape, self.sizes.scale);
        if let Some(tower) = &self.tower && matches!(end, End::Prompt { .. }) {
            tower.over(self.memory.work.words, &mut out);
        }
        out
    }

    fn blank(&self, batch: &Batch, letter: &mut Letter) {
        if let Some(tower) = &self.tower {
            match batch.0[0].end {
                End::See(see) => return tower.tell(see, None, letter),
                End::Prompt { .. } => tower.sources(letter, batch.rows(), std::iter::empty()),
                End::Verify => (),
            }
        }
        letter.numbers(self.memory.work.words.part(0, batch.rows() as u64 * 4), std::iter::repeat_n(-1, batch.rows()));
        for shape in &batch.0 {
            let s = &self.memory.sheets[shape.slot];
            let n = shape.rows();
            if let Some(draft) = &self.memory.draft {
                draft.put(letter, *shape, 0, None);
            }
            letter.numbers(s.words.part(0, n as u64 * 4), std::iter::repeat_n(-1, n));
            letter.numbers(s.places.part(0, n as u64 * 4), std::iter::repeat_n(-2, n));
            letter.numbers(s.first, [0]);
            letter.numbers(s.pending.part(0, 4), [Boundary::Empty.pending().0]);
            letter.put(s.angles.part(0, n as u64 * 512)).fill(0);
            letter.put(s.features.part(0, n as u64 * 2048)).fill(0);
            if shape.asking() != 0 {
                let draw = match shape.route {
                    Route::Greedy => Draw::Greedy,
                    Route::Bounded => Draw::new(1., 0.95, 64, 0., 0).unwrap(),
                    Route::Full => Draw::new(1., 1., 0, 0., 0).unwrap(),
                };
                dice::put(letter, s.dice, &vec![(draw, Pos(1)); shape.asking()]).expect("valid warmup draw");
                if shape.logs > 0 {
                    let b = dice::Batch::new(1, crate::WORDS).unwrap();
                    let change = dice::Penalties::new(0., 0., 1.).unwrap().change(0, Word(0), 0., false, 0).unwrap();
                    b.changes(letter, s.changes, &[change]).unwrap();
                    let bits = vec![u64::MAX; crate::WORDS.div_ceil(64) as usize];
                    b.masks(letter, s.which, s.allowed, &[(0, &bits)]).unwrap();
                    b.requests(letter, s.requests, &[dice::Request::new(0, 20, dice::Basis::Full).unwrap()]).unwrap();
                }
            }
        }
    }
    fn letter(&mut self, order: &Order, letter: &mut Letter) -> Batch {
        if let Order::See { picture, .. } = order {
            let see = See::of(order).unwrap();
            self.tower.as_ref().expect("pictures.hpk").tell(see, Some(picture.picture.samples()), letter);
            return see.batch();
        }
        let groups = inputs(order);
        let words = groups.iter().flat_map(|g| g.words.iter().map(|&w| token(w).0 as i32));
        let rows: usize = groups.iter().map(|g| g.words.len()).sum();
        if let Some(tower) = &self.tower && groups[0].prompt.is_some() {
            tower.sources(letter, rows, groups.iter().map(|g| g.prompt));
        }
        letter.numbers(self.memory.work.words.part(0, rows as u64 * 4), words);
        Batch(groups.into_iter().map(|row| self.put(row, letter)).collect())
    }
    fn said(&self, order: &Order, answer: &[u8]) -> Result<Vec<Said>, String> {
        if matches!(order, Order::See { .. }) { return Ok(vec![]); }
        let mut all = Vec::new();
        for row in inputs(order) {
            let offset = row.slot * self.memory.reply_bytes as usize;
            all.extend(self.read(row, answer.get(offset..).ok_or("missing Qwen4 slot answer")?)?);
        }
        Ok(all)
    }
}

impl Share {
    fn put(&mut self, row: Input<'_>, letter: &mut Letter) -> Shape {
        let mut shape = Shape::new(row.words.len(), row.end);
        shape.slot = row.slot;
        shape.drafter = if self.memory.draft.is_some() { row.drafter } else { Drafter::Guesses };
        let table = self.lexicon.as_ref().expect("bind Qwen4 host table before sending orders");
        let fork = match row.start {
            Some(Start::Fork { from, at }) => {
                let writer = usize::from(from.0);
                assert_ne!(writer, row.slot);
                Some((writer, self.slots[writer].resume(at, true).1))
            }
            _ => None,
        };
        let (m, slot) = (&self.memory, &mut self.slots[row.slot]);
        let s = &m.sheets[row.slot];
        assert!(row.from.0 as usize + shape.rows() <= m.slots as usize);
        let (source, mut context) = match row.start {
            Some(start) => {
                slot.positions.begin(row.prompt.expect("a chat begins with a prompt"));
                assert_eq!(start.at(), row.from);
                slot.pages = layers::Held::default();
                match start {
                    Start::Empty => {
                        slot.saved = None;
                        (Boundary::Empty, Context::empty(self.sizes.eos))
                    }
                    Start::Slot { at, from_copy } => slot.resume(at, from_copy),
                    Start::Fork { .. } => {
                        slot.saved = None;
                        let (writer, tail) = fork.unwrap();
                        for track in &m.tracks {
                            track.at(row.slot).fork(track.at(writer), letter);
                        }
                        (Boundary::Incoming, tail)
                    }
                    _ => panic!("Qwen4 cannot resume without a slot snapshot"),
                }
            }
            None => {
                assert_eq!(slot.recent.as_ref().map(|r| r.chat), Some(row.chat));
                slot.resume(row.from, false)
            }
        };
        for track in &m.tracks {
            track.at(row.slot).restore(source, m.zero, letter);
        }
        let (pending, own) = source.pending();
        letter.numbers(s.pending.part(0, 4), [pending]);
        let tape = (m.taped && row.end == End::Verify).then_some(own);
        join(row.slot, slot, row.pages, m, letter);
        if let Some(draft) = m.draft.as_ref().filter(|_| shape.drafter != Drafter::Rests) {
            let saved = match row.start {
                Some(Start::Fork { from, .. }) => Some(usize::from(from.0)),
                Some(Start::Slot { from_copy: true, .. }) => Some(row.slot),
                _ => None,
            };
            draft.put(letter, shape, row.from.0, saved);
        }
        let incoming = context;
        if shape.asking() != 0 && (m.draft.is_some() || m.mesh.is_some() || row.draw != Draw::Greedy || !row.scores.is_empty()) {
            let draws =
                (shape.rows() - shape.asking()..shape.rows()).map(|i| (row.draw, Pos(row.from.0 + i as u32 + 1))).collect::<Vec<_>>();
            shape.route = dice::put(letter, s.dice, &draws).expect("valid draw");
            let b = dice::Batch::new(shape.asking() as u32, crate::WORDS).unwrap();
            let mut changes = Vec::new();
            let mut masks = Vec::new();
            for (i, score) in row.scores.iter().enumerate() {
                let [p, f, r] = score.penalties;
                let penalties = dice::Penalties::new(p, f, r).expect("checked penalties");
                for c in &score.changes {
                    changes.push(penalties.change(i as u32, c.word, c.bias, c.prompt, c.count).expect("checked bias"));
                }
                if let Some(bits) = &score.allowed {
                    masks.push((i as u32, bits.as_slice()));
                }
            }
            let logs = requests(row.scores);
            shape.changes = changes.len() as i32;
            shape.masks = masks.len() as i32;
            shape.logs = logs.len() as i32;
            if shape.changes > 0 {
                b.changes(letter, s.changes, &changes).unwrap();
            }
            if shape.masks > 0 {
                b.masks(letter, s.which, s.allowed, &masks).unwrap();
            }
            if shape.logs > 0 {
                b.requests(letter, s.requests, &logs).unwrap();
            }
            if shape.route == Route::Greedy && (shape.changes > 0 || shape.masks > 0) {
                shape.route = Route::Bounded;
            }
        }
        let mut tails = [context; 8];
        let n = shape.rows() as u64;
        let bytes = letter.put(s.features.part(0, n * 2048));
        for (i, &word) in row.words.iter().enumerate() {
            let word = token(word);
            assert!(word.0 < crate::WORDS, "Qwen4 token outside vocabulary");
            table.gather(context.indices(word, &self.sizes), &mut bytes[2048 * i..2048 * (i + 1)]);
            context = context.push(word, self.sizes.eos);
            tails[if shape.rows() > 8 { 0 } else { i }] = context;
        }
        if matches!(row.end, End::Prompt { save: true, .. }) {
            slot.saved = Some((Pos(row.from.0 + shape.rows() as u32), context));
        }
        slot.recent = Some(Recent { chat: row.chat, from: row.from, incoming, rows: shape.rows(), tails, tape });
        if m.draft.is_some() {
            letter.numbers(s.words.part(0, n * 4), row.words.iter().map(|&w| token(w).0 as i32));
        }
        let places =
            (row.from.0..row.from.0 + n as u32).map(|pos| if pos < row.pages.read_only.0 { -1 } else { slot.pages.place(Pos(pos)) });
        letter.numbers(s.places.part(0, n * 4), places);
        letter.numbers(s.first, [row.from.0 as i32]);
        slot.positions.put(letter, s.angles.part(0, n * 512), row.from.0, &self.angles, shape.rows());
        shape
    }

    fn read(&self, rows: Input<'_>, answer: &[u8]) -> Result<Vec<Said>, String> {
        let count = Shape::new(rows.words.len(), rows.end).asking();
        if count == 0 {
            return Ok(vec![]);
        }
        let batch = dice::Batch::new(count as u32, crate::WORDS)?;
        let mut words = batch.words(answer)?;
        let req = requests(rows.scores);
        let mut logs = if req.is_empty() {
            None
        } else {
            if req.len() != count {
                return Err("incomplete Qwen4 log requests".into());
            }
            let offset = Memory::LOG_OFFSET as usize;
            let data = answer.get(offset..).ok_or("missing Qwen4 logs")?;
            let log = |v: dice::Log| Log::new(v.word, v.logprob);
            Some(
                batch
                    .logprobs(data, &words, &req)?
                    .into_iter()
                    .map(|item| Ok(Logs { drawn: log(item.drawn)?, top: item.top.into_iter().map(log).collect::<Result<_, _>>()? }))
                    .collect::<Result<Vec<_>, String>>()?,
            )
        };
        // Include the correction for the first refused draft. Its position
        // is the next input, so its own state has not been calculated yet.
        if rows.end == End::Verify {
            let accepted = words.iter().zip(&rows.words[1..]).take_while(|(a, b)| a == b).count();
            words.truncate(accepted + 1);
            if let Some(l) = &mut logs {
                l.truncate(accepted + 1);
            }
        }
        let drafts = match &self.memory.draft {
            Some(draft) if rows.drafter == Drafter::Guesses => draft.reply(answer, *words.last().ok_or("missing Qwen4 target root")?)?,
            _ => Default::default(),
        };
        Ok(vec![Said { words, logs, drafts }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use desk::{Prompt, Tables};
    use units::{ChunkNo, PieceNo, Rows, SlotNo};

    #[test]
    fn of_a_long_prompt_the_drafter_wants_the_passes_that_hold_one_of_the_last_2048_words() {
        // 10,240 words. When they have been read the window begins with word 8,192.
        let words: Arc<[Word]> = (0..10_240).map(Word).collect();
        let pass = |from: u32, to: u32| {
            let prompt = Prompt {
                pictures: Default::default(),
                shown: vec![],
                scores: None,
                words: words.clone(),
                no: ChunkNo(1),
                chat: ChatNo(1),
                slot: SlotNo(0),
                start: (from == 0).then_some(Start::Empty),
                pages: Tables::default(),
                from: Pos(from),
                rows: Rows(to - from),
                depth: Depth::All,
                last: (to == 10_240).then_some(Draw::Greedy),
                save: (to == 10_240).then_some(Save::Prompt),
            };
            inputs(&Order::Read { piece: PieceNo(1), chunks: vec![Chunk::Read(prompt)] })[0].drafter
        };
        for (from, to, want) in [
            (0, 4096, Drafter::Rests),
            (4096, 8192, Drafter::Rests),
            (4097, 8193, Drafter::Guesses),
            (6144, 10_240, Drafter::Guesses),
            (10_239, 10_240, Drafter::Guesses),
        ] {
            assert_eq!(pass(from, to), want, "words {from} to {to}");
        }
    }
}
