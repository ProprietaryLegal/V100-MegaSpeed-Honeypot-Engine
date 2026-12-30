// SPDX-License-Identifier: Apache-2.0
use crate::Share;
use crate::draw::{Asking, Choice, LOG_BYTES, group_at, read_logs};
use crate::family::ROW_BYTES;
use desk::{Chunk, Depth, Draw, Order, Pages, Prompt, Round, Save, Start};
use model::{Letter, Part, Plan, Said, Spot, Step, numbers};
use units::{CardNo, ChatNo, PAGE, Pos, Word};

// Only the span letter changes between equal shapes. A pass without a
// final row has no asks and therefore no head or winner exchange.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Shape {
    pub(crate) rows: i32,
    pub(crate) groups: i32,
    pub(crate) asks: i32,
    /// So many words the drafter offers each chat.
    pub(crate) guesses: i32,
    pub(crate) choices: Vec<Choice>,
}

/// A slot's banks as `kernels/state/banks.cuh` has them: a round begins in one of the first nine and leaves what each of its rows makes in those behind that, going round. The last one keeps
/// the end of a prompt.
const BANKS: u64 = 10;
const ROUND_BANKS: u32 = 9;
const PROMPT_BANK: u64 = 9;

/// Where a chat's mixers go on.
#[derive(Clone, Copy)]
enum Seed {
    Empty,
    Prompt,
    Bank(u32),
}

#[derive(Clone)]
struct Recent {
    chat: ChatNo,
    from: Pos,
    end: Pos,
    /// Where what came before `from` lies.
    bank: u32,
}

#[derive(Default, Clone)]
pub(crate) struct Slot {
    recent: Option<Recent>,
    prompt: Option<Pos>,
    pages: Vec<i32>,
}

impl Slot {
    fn seed(&mut self, row: &Span<'_>) -> Seed {
        if let Some(start) = row.start {
            assert_eq!(start.at(), row.from);
            self.pages.clear();
            match start {
                Start::Empty => {
                    self.prompt = None;
                    return Seed::Empty;
                }
                Start::Slot { at, from_copy: true } => {
                    assert_eq!(self.prompt, Some(at), "no matching Nano prompt snapshot");
                    return Seed::Prompt;
                }
                Start::Slot { from_copy: false, .. } => (),
                Start::Pages { .. } | Start::Fork { .. } | Start::Store { .. } => panic!("Nano needs GDP and convolution history with its pages"),
            }
        }
        let recent = self.recent.as_ref().expect("missing Nano slot");
        if row.start.is_none() {
            assert_eq!(row.chat, recent.chat)
        }
        assert!(
            (recent.from..=recent.end).contains(&row.from),
            "requested boundary outside Nano tape"
        );
        let offset = row.from.0 - recent.from.0;
        if recent.end.0 - recent.from.0 > 8 && offset != 0 {
            assert_eq!(row.from, recent.end, "long reads retain only the last boundary");
            Seed::Bank((recent.bank + 1) % ROUND_BANKS)
        } else {
            Seed::Bank((recent.bank + offset) % ROUND_BANKS)
        }
    }
}

enum Ask {
    None,
    Last,
    Chain,
}

struct Span<'a> {
    chat: ChatNo,
    slot: usize,
    from: Pos,
    start: Option<Start>,
    pages: &'a Pages,
    words: &'a [Word],
    save: bool,
    ask: Ask,
    draw: Draw,
    scores: &'a [desk::Scores],
}

impl<'a> Span<'a> {
    fn prompt(p: &'a Prompt) -> Self {
        assert_eq!(p.depth, Depth::All, "full Nano prompt required");
        assert!(matches!(p.save, None | Some(Save::Prompt)), "Nano has no host snapshot store");
        let first = p.from.0 as usize;
        Self {
            chat: p.chat,
            slot: p.slot.0.into(),
            from: p.from,
            start: p.start,
            pages: &p.pages.common,
            words: &p.words[first..first + p.rows.0 as usize],
            save: p.save.is_some(),
            ask: if p.last.is_some() { Ask::Last } else { Ask::None },
            draw: p.last.unwrap_or(Draw::Greedy),
            scores: p.scores.as_slice(),
        }
    }
    fn round(r: &'a Round) -> Self {
        assert!(r.parents.is_empty(), "Nano verifies chains");
        assert_eq!(r.rows.0 as usize, r.words.len());
        assert!((1..=8).contains(&r.words.len()));
        Self {
            chat: r.chat,
            slot: r.slot.0.into(),
            from: r.from,
            start: None,
            pages: &r.pages.common,
            words: &r.words,
            save: false,
            ask: Ask::Chain,
            draw: r.draw,
            scores: &r.scores,
        }
    }
    fn all(order: &'a Order) -> Vec<Self> {
        match order {
            Order::Read { chunks, .. } => chunks
                .iter()
                .map(|c| match c {
                    Chunk::Read(p) => Self::prompt(p),
                    Chunk::Write(r) => Self::round(r),
                })
                .collect(),
            Order::Write { rounds, .. } => rounds.iter().map(Self::round).collect(),
            Order::Part { .. } | Order::Guess { .. } | Order::See { .. } => panic!("Nano has one stage, and no eyes"),
        }
    }

    /// The spans in the sequence in which their rows lie, each with its place in the order. In a round the chats that draw stand in front, side by side, those with
    /// score edits behind them, then those that take the best word: drawn rows then share one projection and one exchange, whoever else writes, and a round of
    /// so many drawn rows is one shape wherever these chats sit.
    fn laid(order: &'a Order) -> Vec<(usize, Self)> {
        let mut spans: Vec<_> = Self::all(order).into_iter().enumerate().collect();
        if matches!(order, Order::Write { .. }) {
            spans.sort_by_key(|(_, s)| if !s.scores.is_empty() { 1 } else if s.draw != Draw::Greedy { 0 } else { 2 });
        }
        spans
    }
}

fn put(letter: &mut Letter, spot: Spot, values: &[i32]) {
    if !values.is_empty() {
        letter.numbers(spot.part(0, 4 * values.len() as u64), values.iter().copied());
    }
}

impl Share {
    /// So many words the drafter offers each chat in a pass of so many.
    fn guesses(&self, chats: i32) -> i32 {
        self.draft.as_ref().map_or(0, |m| m.pass.guesses(CardNo(self.rank.index() as u8), chats as usize).0 as i32)
    }

    /// The bank that this span begins in. From one round to the next nothing is copied: sixty-five copies a chat took a fifteenth of a round of one chat, and of eight ever more.
    fn resume(&mut self, row: &Span<'_>, letter: &mut Letter) -> u32 {
        let count = self.slots.len() as u64;
        let slot = &mut self.slots[row.slot];
        let seed = slot.seed(row);
        let mut first = |whence: Option<u64>| {
            let planes = self
                .tapes
                .iter()
                .flat_map(|t| [t.state, t.tail])
                .chain(self.draft.iter().map(|m| m.history));
            for plane in planes {
                let bytes = plane.bytes / (count * BANKS);
                let bank = |k| plane.part((row.slot as u64 * BANKS + k) * bytes, bytes);
                letter.copy(bank(0), whence.map_or(self.zero.part(0, bytes), bank));
            }
            0
        };
        let bank = match seed {
            Seed::Empty => first(None),
            Seed::Prompt => first(Some(PROMPT_BANK)),
            Seed::Bank(k) => k,
        };
        let p = row.pages;
        if !p.add.is_empty() {
            let previous = slot.pages.len();
            assert_eq!(p.first.0 as usize, previous * PAGE as usize);
            assert!(previous + p.add.len() <= self.columns as usize);
            slot.pages.extend(p.add.iter().map(|id| {
                assert!(id.0 < self.pages);
                id.0 as i32
            }));
            let at = (row.slot as u64 * u64::from(self.columns) + previous as u64) * 4;
            put(letter, self.table.from(at), &slot.pages[previous..]);
        }
        if let Some((src, n)) = p.fork {
            assert!(src.0 < self.pages && n.0 > 0 && n.0 == p.read_only.0 % PAGE);
            let dest = slot.pages[(p.read_only.0 / PAGE) as usize] as u32;
            assert_ne!(dest, src.0);
            for cache in &self.cache {
                let piece = |page: u32| cache.part(u64::from(page * PAGE) * ROW_BYTES, u64::from(n.0) * ROW_BYTES);
                letter.copy(piece(dest), piece(src.0));
            }
        }
        let end = Pos(row.from.0 + row.words.len() as u32);
        assert!(end.0 <= self.sizes.longest && end.0.div_ceil(PAGE) as usize <= slot.pages.len());
        slot.recent = Some(Recent {
            chat: row.chat,
            from: row.from,
            end,
            bank,
        });
        if row.save {
            slot.prompt = Some(end)
        }
        bank
    }
}

impl Part for Share {
    type Shape = Shape;
    fn bind(&mut self, folder: &std::path::Path) -> Result<(), String> {
        self.bind_head(folder)?;
        self.bind_heads(folder)
    }
    fn begin(&self) -> Vec<Step> {
        self.fold_asks()
    }
    fn plan(&self) -> &Plan {
        &self.plan
    }
    fn recorded(&self) -> Vec<Shape> {
        (1..=8)
            .map(|n| Shape {
                rows: n,
                groups: 1,
                asks: n,
                guesses: self.guesses(1),
                choices: vec![],
            })
            .chain((2..=self.slots.len() as i32).map(|n| Shape {
                rows: n,
                groups: n,
                asks: n,
                guesses: self.guesses(n),
                choices: vec![],
            }))
            .collect()
    }
    fn comes_again(&self, s: &Shape) -> bool {
        // The letter carries fresh tokens, page addresses, seeds and score edits.
        // Only the layout of a complete verification round can be reused here.
        // Those recorded at the start are there already, unless the start chose another number of guesses.
        s.asks == s.rows
    }
    fn others(&self) -> Vec<Shape> {
        let groups = self.slots.len() as i32;
        let round = crate::family::round_rows(self.rank.count(), groups as u32) as i32;
        vec![
            Shape {
                rows: self.read as i32,
                groups: 1,
                asks: 1,
                guesses: self.guesses(1),
                choices: vec![],
            },
            Shape {
                rows: round,
                groups,
                asks: round,
                guesses: self.guesses(groups),
                choices: vec![],
            },
        ]
    }
    fn shorter(&self, s: &Shape, rows: u32) -> Option<Shape> {
        (s.groups == 1 && s.asks == 1 && (8..s.rows).contains(&(rows as i32))).then(|| Shape { rows: rows as i32, ..s.clone() })
    }
    fn steps(&self, s: &Shape) -> Vec<Step> {
        self.compile(s)
    }
    fn blank(&self, s: &Shape, letter: &mut Letter) {
        let n = s.rows as usize;
        put(letter, self.tokens, &vec![-1; n]);
        put(letter, self.positions, &[-1, 0].repeat(n));
        put(letter, self.places, &vec![-2; n]);
        put(letter, self.asks, &vec![0; s.asks as usize]);
        if let Some(m) = &self.draft {
            put(letter, m.ranges, &vec![0; 2 * s.groups as usize]);
        }
        let mut spans = Vec::new();
        for i in 0..s.groups {
            let first = i * s.rows / s.groups;
            spans.extend([first, (i + 1) * s.rows / s.groups - first, -1, 0]);
        }
        put(letter, self.spans, &spans);
    }

    fn letter(&mut self, order: &Order, letter: &mut Letter) -> Shape {
        let input = Span::laid(order);
        let groups = input.len() as i32;
        assert!(!input.is_empty() && input.len() <= self.slots.len());
        let mut seen = vec![false; self.slots.len()];
        let (mut spans, mut tokens, mut positions, mut places, mut asks) = (vec![], vec![], vec![], vec![], vec![]);
        let mut ranges = Vec::new();
        let mut choices = vec![];
        let mut offset = 0;
        for (group, (_, row)) in input.into_iter().enumerate() {
            assert!(!std::mem::replace(&mut seen[row.slot], true), "duplicate Nano slot");
            assert!(!row.words.is_empty());
            let bank = self.resume(&row, letter) as i32;
            let pages = &self.slots[row.slot].pages;
            let first = tokens.len() as i32;
            spans.extend([first, row.words.len() as i32, row.slot as i32, 16 * bank + i32::from(row.save)]);
            for (k, word) in row.words.iter().enumerate() {
                assert!(word.0 < self.sizes.vocab);
                let p = row.from.0 + k as u32;
                tokens.push(word.0 as i32);
                positions.extend([row.slot as i32, p as i32]);
                let place = pages[(p / PAGE) as usize] * PAGE as i32 + (p % PAGE) as i32;
                places.push(if p < row.pages.read_only.0 { -1 } else { place });
            }
            let end = tokens.len() as i32;
            let begin = asks.len() as i32;
            match row.ask {
                Ask::None => (),
                Ask::Last => asks.push(end - 1),
                Ask::Chain => asks.extend(first..end),
            }
            let n = asks.len() as i32 - begin;
            if n > 0 && (row.draw != Draw::Greedy || !row.scores.is_empty()) {
                let choice = self.drawing.write(
                    letter,
                    group,
                    &mut offset,
                    Asking {
                        first: end - n,
                        target: begin,
                        rows: n,
                        draw: row.draw,
                        pos: Pos(row.from.0 + (end - first - n + 1) as u32),
                        scores: row.scores,
                    },
                );
                choice.append(&mut choices);
            }
            ranges.extend([begin, n]);
        }
        assert!(tokens.len() <= self.rows as usize && asks.len() <= self.slots.len() * 8);
        put(letter, self.spans, &spans);
        put(letter, self.tokens, &tokens);
        put(letter, self.positions, &positions);
        put(letter, self.places, &places);
        put(letter, self.asks, &asks);
        if let Some(m) = &self.draft {
            put(letter, m.ranges, &ranges);
        }
        Shape {
            rows: tokens.len() as i32,
            groups,
            asks: asks.len() as i32,
            guesses: self.guesses(groups),
            choices,
        }
    }

    fn said(&self, order: &Order, answer: &[u8]) -> Result<Vec<Said>, String> {
        // runner::answer has already checked each rank and removed its status.
        if answer.len() != self.plan.answer.bytes as usize - 16 {
            return Err("wrong length for Nano words and proposals".into());
        }
        let data = answer;
        let mut ids = numbers(&data[..self.best.bytes as usize]);
        let mut result = Vec::new();
        let spans = Span::laid(order);
        let groups = spans.len() as i32;
        for (group, (place, row)) in spans.into_iter().enumerate() {
            let count = match row.ask {
                Ask::None => continue,
                Ask::Last => 1,
                Ask::Chain => row.words.len(),
            };
            let mut words = Vec::new();
            for _ in 0..count {
                let x = ids.next().ok_or("missing Nano prediction")? as u32;
                if x >= self.sizes.vocab {
                    return Err(format!("invalid Nano word {x}"));
                }
                words.push(Word(x));
            }
            let mut logs = if let Some(top) = row.scores.first().and_then(|s| s.top) {
                let start = (group_at(self.logs, group, LOG_BYTES).at - self.best.at) as usize;
                Some(read_logs(data.get(start..).ok_or("missing Nano scores")?, &words, top)?)
            } else {
                None
            };
            // The first prediction is unconditional. Only a matching proposal
            // makes the next prediction (and its score) part of the answer.
            let kept = 1 + words
                .iter()
                .zip(&row.words[1..count])
                .take_while(|(x, y)| x == y)
                .count();
            words.truncate(kept);
            if let Some(values) = &mut logs {
                values.truncate(kept);
            }
            let mut drafts = desk::Drafts::default();
            if let Some(m) = &self.draft {
                for result in &m.predictions[..self.guesses(groups) as usize] {
                    let at = (result.at - self.best.at) as usize + group * 4;
                    let token = numbers(data.get(at..at + 4).ok_or("missing Nano draft")?)
                        .next()
                        .expect("one word") as u32;
                    if token >= self.sizes.vocab {
                        return Err(format!("invalid Nano draft {token}"));
                    }
                    drafts.words.push(Word(token));
                }
            }
            result.push((place, Said { words, logs, drafts }));
        }
        result.sort_by_key(|&(place, _)| place);
        Ok(result.into_iter().map(|(_, said)| said).collect())
    }
}

#[cfg(all(test, feature = "registered"))]
mod tests {
    use super::*;
    use crate::Nano;
    use model::{Family, Wishes};
    use pack::Pack;
    use std::path::PathBuf;
    use units::Rows;

    // The public 800-word panel uses one accepted token and three guesses per chat.
    fn writers() -> Result<Vec<Share>, String> {
        let dir = PathBuf::from(std::env::var_os("NANO_PACK").expect("set NANO_PACK to the four Nano HPKs"));
        let packs = (0..4)
            .map(|i| Pack::open(dir.join(format!("rank{i}.hpk"))).unwrap())
            .collect::<Vec<_>>();
        let model = Nano::read(&packs.iter().map(Pack::head).collect::<Vec<_>>())?;
        let wishes = Wishes {
            drafts: Some(Rows(3)),
            longest: Some(Pos(9216)),
            chats: Some(24),
            ..Default::default()
        };
        Ok(model.fit(32 << 30, &wishes)?.parts)
    }

    fn sampled(part: &Share, groups: i32) -> Shape {
        let mut bytes = vec![0; part.plan().letter as usize];
        let mut letter = Letter::new(&mut bytes);
        let mut offset = 0;
        let mut choices = vec![];
        for i in 0..groups {
            part.drawing
                .write(
                    &mut letter,
                    i as usize,
                    &mut offset,
                    Asking {
                        first: 4 * i,
                        target: 4 * i,
                        rows: 4,
                        draw: Draw::new(1., 1., 0, 0., i as u64 + 1).unwrap(),
                        pos: Pos(8000),
                        scores: &[],
                    },
                )
                .append(&mut choices);
        }
        Shape { rows: 4 * groups, groups, asks: 4 * groups, guesses: 3, choices }
    }

    #[test]
    fn repeated_chains() -> Result<(), String> {
        for part in writers()? {
            for n in [1, 2, 4, 8, 16, 24] {
                let mut s = sampled(&part, n);
                assert!(part.comes_again(&s), "{n} sampled chains");
                s.choices.clear();
                assert!(part.recorded().contains(&s) || part.comes_again(&s), "{n} greedy chains");
                s.asks = 1;
                assert!(!part.comes_again(&s), "partial prompt");
            }
        }
        Ok(())
    }

    #[test]
    fn one_score_exchange_per_panel() -> Result<(), String> {
        for part in writers()? {
            for (chats, panels) in [(4, 1), (8, 1), (16, 1), (24, 2)] {
                let steps = part.steps(&sampled(&part, chats));
                part.plan().audit(&steps)?;
                for name in ["links_scores", "draw_pick"] {
                    let count = steps.iter().filter(|s| matches!(s, Step::Run(l) if l.name() == name)).count();
                    assert_eq!(count, panels, "{chats} chains, {name}");
                }
            }
        }
        Ok(())
    }
}
