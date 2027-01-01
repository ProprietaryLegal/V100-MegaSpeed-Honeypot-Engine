// SPDX-License-Identifier: Apache-2.0
//! Muse Glimmer 1.5 (Meta): 52 layers. Three of four look back 2,048 rows and turn queries and keys by their place; every fourth sees the whole chat and knows no
//! places. Attention has a gate, every part stands between two norms, and each multiply reads the layout of its weights.
//!
//! [`Muse`] is the model as its packs give it, [`Share`] what one card does of it.

#[path = "draft.rs"]
mod assistant;
mod draft {
    pub(crate) use super::assistant::{DraftMemory, DraftWeights, Work, finish, matrices, pieces, tap, unseen, BLOCKS};
    use super::{Pass, Proposal, Rows, Wishes, assistant};
    use units::CardNo;

    /// The desk may check a longer copy. Only the card's own limit controls the next proposal.
    pub(crate) struct Policy {
        pub limits: Vec<Rows>,
        rank: CardNo,
        pass: Pass,
        widths: [assistant::Policy; 8],
    }

    impl Policy {
        pub fn new(rank: CardNo, pass: &Pass, chats: u8, wishes: &Wishes) -> Self {
            let widths = std::array::from_fn(|n| {
                let drafts = Some(Rows(n as u32).min(wishes.drafts.unwrap_or(Rows(7))));
                assistant::Policy::new(1, chats, &Wishes { drafts, ..*wishes })
            });
            Self { limits: widths[7].limits.clone(), rank, pass: pass.clone(), widths }
        }

        pub fn proposal(&self, chats: usize) -> Proposal {
            if chats == 0 { return Proposal::None }
            let width = self.pass.guesses(self.rank, chats);
            self.widths[width.0 as usize].proposal(chats)
        }
    }
}
pub mod eyes;
mod memory;
mod mesh;
mod round;
mod share;
// The assistant constructor takes the legal widths before a card is warm. They depend only
// on the room in a round, including the waiting word, never on the number of ranks.
mod times {
    pub struct Capacity {
        pub guesses: [u32; 16],
    }

    pub fn of(_: usize) -> Capacity {
        Capacity { guesses: std::array::from_fn(|i| (super::memory::ROUND / (i as u32 + 1) - 1).min(super::memory::GROUP - 1)) }
    }
}
mod sizes;

pub use assistant::Proposal;
pub use memory::{Memory, Need, Table};
pub use round::{Asks, Look, Shape};
/// The keys of warm bodies stay with their recordings for the life of the card. When
/// timing changes the solo proposal, record the new round with its draw and draft together,
/// just as for several chats. Never replace or orphan the warm CUDA graphs.
pub struct Share {
    inner: share::Share,
    warm: Vec<Shape>,
}

impl Share {
    pub fn memory(&self) -> &Memory { self.inner.memory() }
}

impl model::Part for Share {
    type Shape = Shape;

    fn recorded(&self) -> Vec<Shape> { self.warm.clone() }
    fn drawing(&self, shape: &Shape) -> Option<(Shape, Option<u32>)> {
        self.inner.drawing(shape).filter(|(key, _)| self.warm.contains(key))
    }
    fn comes_again(&self, shape: &Shape) -> bool {
        self.inner.comes_again(shape) || matches!(shape, Shape::Alone { .. }) && !self.warm.contains(shape) && self.drawing(shape).is_none()
    }

    fn bind(&mut self, folder: &std::path::Path) -> Result<(), String> { self.inner.bind(folder) }
    fn settle(&mut self) -> Result<(), String> { self.inner.settle() }
    fn plan(&self) -> &model::Plan { self.inner.plan() }
    fn replicated_tail(&self) -> Option<doors::Spot> { self.memory().replicated }
    fn verification(&self, batching: Batching) -> Batching { self.inner.verification(batching) }
    fn page_pools(&self) -> Option<model::PagePools> { self.inner.page_pools() }
    fn answer_bytes(&self, shape: &Shape) -> u64 { self.inner.answer_bytes(shape) }
    fn others(&self) -> Vec<Shape> { self.inner.others() }
    fn shorter(&self, shape: &Shape, rows: u32) -> Option<Shape> { self.inner.shorter(shape, rows) }
    fn steps(&self, shape: &Shape) -> Vec<model::Step> { self.inner.steps(shape) }
    fn draw_steps(&self, shape: &Shape) -> Vec<model::Step> { self.inner.draw_steps(shape) }
    fn blank(&self, shape: &Shape, letter: &mut model::Letter) { self.inner.blank(shape, letter) }
    fn warmed(&mut self) -> Result<(), String> { self.inner.warmed() }
    fn letter(&mut self, order: &desk::Order, letter: &mut model::Letter) -> Shape { self.inner.letter(order, letter) }
    fn said(&self, order: &desk::Order, answer: &[u8]) -> Result<Vec<desk::Said>, String> { self.inner.said(order, answer) }
}
pub use sizes::{Cache, Reach, Sizes};

use desk::{Batching, Pass, Settings, Window};
use layers::Angles;
use model::{Family, Fit, Wishes};
use pack::Head;
use std::sync::Arc;
use units::{Pos, Rows, Time};

/// By this name a pack says that it is one of these.
pub const FAMILY: &str = "muse_glimmer";

/// How a card's room is divided between the two sorts of pages. Pages of the window are few and large: 128 for each chat that can go on from where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pages {
    pub common: u32,
    pub window: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tower {
    #[default]
    Auto,
    Host,
    Card,
}

pub struct Muse {
    head: Head,
    tower: Tower,
    others: Vec<Head>,
    drafter: Option<draft::DraftWeights>,
    pub sizes: Sizes,
}

// Prefix scores for greedy trees only, fitted to the decisions at b428228 on the 7,708
// recorded offers. Every prefix that won must outscore the others. Each weight is the
// geometric middle of the bounds these comparisons give, in ten-millionths. A split
// has its own reduction order. Neither wall time nor the size of a proposal comes from here.
fn greedy_tree(ranks: usize) -> [u32; 5] {
    match ranks {
        1 => [9932958, 9818386, 9743468, 9651955, 9651791],
        2 => [9858779, 9813233, 9630839, 9575596, 9472992],
        4 => [9833527, 9657061, 9497184, 9373061, 9182972],
        _ => unreachable!("a checked Muse split"),
    }
}

impl Muse {
    /// Resolve automatic placement only when the free bytes and window count are known.
    pub fn tower(&mut self, choice: Tower) -> Result<(), String> {
        if choice == Tower::Host && (!self.head.pictures || self.others.is_empty()) {
            return Err("a host tower requires a two- or four-card Muse pack with pictures".into());
        }
        self.tower = choice;
        Ok(())
    }

    fn groups(&self, automatic: bool) -> Result<Option<eyes::Groups>, String> {
        let table = memory::resident(&self.head) < self.head.data_bytes as u64;
        let host = self.tower == Tower::Host || (self.tower == Tower::Auto && self.head.pictures && (table || automatic));
        host.then(|| eyes::Groups::read(&self.head)).transpose()
    }

    /// The pages that fit a card with so many bytes free. `windows`: so many chats can be there with their windows at the same time.
    pub fn pages(&self, room: u64, windows: u32, need: Need) -> Result<Pages, String> {
        memory::pages(&self.sizes, &self.head, room, windows, need, self.drafter.is_some(), self.groups(false)?.as_ref())
    }

    /// One card's share with these pages.
    pub fn share(&self, pages: Pages, need: Need) -> Result<Share, String> {
        self.share_with(pages, need, &Wishes::default())
    }

    fn drafting(&self, wishes: &Wishes) -> bool {
        self.drafter.is_some() && wishes.drafts != Some(Rows(0))
    }

    /// A fixed page budget with the same proposal policy used by fit.
    pub fn share_with(&self, pages: Pages, need: Need, wishes: &Wishes) -> Result<Share, String> {
        self.shares(pages, need, wishes).map(|mut parts| parts.remove(0))
    }

    /// All ranks with an explicit page budget, including streamed weight tests.
    pub fn shares(&self, pages: Pages, need: Need, wishes: &Wishes) -> Result<Vec<Share>, String> {
        self.planned(pages, need, wishes, self.groups(false)?.as_ref()).map(|(parts, _)| parts)
    }

    fn planned(&self, pages: Pages, need: Need, wishes: &Wishes, groups: Option<&eyes::Groups>) -> Result<(Vec<Share>, Pass), String> {
        let draft = self.drafter.as_ref().filter(|_| self.drafting(wishes)).cloned();
        // Use the read estimate for the planning bound until the team has timed its writes.
        let bound = Pass::new(memory::ROUND, 30_000 + u64::from(memory::ROUND) * 770);
        let ranks = self.others.len() + 1;
        let pass = if draft.is_some() {
            bound.drafting(ranks, &assistant::Policy::new(ranks, need.chats, wishes).limits, (!wishes.chain).then(|| greedy_tree(ranks)))
        } else {
            bound.measure()
        };
        // At the length limit the last block is still computed before the desk cuts the answer.
        let extra = if draft.is_some() { 2 * memory::GROUP } else { 0 };
        let angles = Arc::new(Angles::new(self.sizes.theta, Pos(need.longest.0 + extra)));
        let parts = std::iter::once(&self.head).chain(&self.others).map(|head| {
            let policy = draft.as_ref().map(|_| draft::Policy::new(units::CardNo(head.rank.index() as u8), &pass, need.chats, wishes));
            let memory = Memory::with(&self.sizes, head, pages, need, draft.clone(), groups)?;
            let inner = share::Share::new(self.sizes.clone(), memory, need.chats.into(), angles.clone(), policy);
            Ok(Share { warm: model::Part::recorded(&inner), inner })
        }).collect::<Result<_, String>>()?;
        Ok((parts, pass))
    }
}

impl Family for Muse {
    type Part = Share;
    type Policy = Batching;
    fn policy(batching: Batching) -> Self::Policy {
        batching
    }

    fn read(heads: &[&Head]) -> Result<Self, String> {
        let sizes = mesh::read(heads)?;
        let head = heads[0];
        let drafter = head.drafter.as_ref().map(|_| draft::DraftWeights::read(head, &sizes)).transpose()?;
        Ok(Muse { head: head.clone(), tower: Tower::Auto, others: heads[1..].iter().copied().cloned().collect(), sizes, drafter })
    }

    fn fit(&self, room: u64, wishes: &Wishes) -> Result<Fit<Share>, String> {
        let chats = wishes.chats.unwrap_or(16);
        if !(1..=memory::ROUND as u8).contains(&chats) {
            return Err(format!("{chats} chats at the same time; a round has room for 1 to {}", memory::ROUND));
        }
        let pass = wishes.pass.map_or(memory::usual_pass(1 + self.others.len()), |rows| rows.0);
        if !(memory::GROUP..=memory::PASS).contains(&pass) {
            return Err(format!("passes of {pass} words; {} to {} are possible", memory::GROUP, memory::PASS));
        }
        // the tables of pages are cut for the longest chat there can be; that costs little
        let need = Need { longest: self.sizes.longest, chats, pass };
        let windows = wishes.windows.unwrap_or_else(|| memory::windows(&self.sizes, &self.head, room, need, self.drafting(wishes)));
        let automatic = self.tower == Tower::Auto && self.head.pictures && !self.others.is_empty()
            && memory::stage_tower(&self.sizes, &self.head, room, windows, need, self.drafting(wishes), wishes.longest)?;
        let groups = self.groups(automatic)?;
        let pages = memory::pages(&self.sizes, &self.head, room, windows, need, self.drafting(wishes), groups.as_ref())?;
        let most = Pos((pages.common * units::PAGE).min(self.sizes.longest.0));
        let longest = wishes.longest.unwrap_or(most);
        if longest > most || longest == Pos::ZERO {
            return Err(format!("chats of {} words; there is room for {}", longest.0, most.0));
        }
        let cards = 1 + self.others.len();
        let sizes = [8, 64, 256, 512, 1024, 2048, 4096].into_iter().filter(|rows| *rows < pass).chain([pass]);
        let read = sizes.map(|rows| reading(rows, cards)).collect();
        let (parts, write) = self.planned(pages, Need { longest, ..need }, wishes, groups.as_ref())?;
        model::check_room(&parts, room)?;
        let batching = Batching {
            company: vec![],
            common: pages.common,
            window: Window::Paged { pages: pages.window, rows: Rows(sizes::WINDOW) },
            drafts: parts[0].inner.limits(wishes.drafts),
            read,
            write: vec![write],
            mixed: false,
            max_wait: BETWEEN_TWO_WORDS,
        };
        let settings = Settings { slots: chats, longest, company_us: 0 };
        Ok(Fit { parts, batching, settings, words: self.sizes.words as u32 })
    }
}

/// A pass over so many rows, and what the desk is told that it takes. ESTIMATE from the reference on one V100 at 200 W: a round of a group takes 30 ms, and a prompt goes at 1,300
/// words a second a card. What was measured is in the tests; it lies within a tenth.
///
/// Four cards read 4,350 to 4,560 words a second in passes of 1,024 and only 4,470 to 4,680 in passes of 2,048. For that nobody who writes need wait half a second instead of a
/// quarter while one prompt is read. When several wait for each other it counts for the last of them. One card would lose an eighth of its speed with 256 words instead of 512.
fn reading(rows: u32, cards: usize) -> Pass {
    let pass = Pass::new(rows, 30_000 + u64::from(rows) * 770 / cards as u64);
    if cards > 1 && pass.cost > Time(300_000) { pass.for_several() } else { pass }
}

/// So long may who writes wait for the next word because others read.
const BETWEEN_TWO_WORDS: Time = Time(600_000);

#[cfg(test)]
mod tests {
    use super::*;
    use model::Part;
    use units::{CardNo, Word};

    #[test]
    fn greedy_tree_keeps_its_prefix_across_changes_in_round_prices() {
        // An offer the drafter made, and how many of its guesses one, two and four cards checked.
        let offer = [56591, 31350, 7941, 2794, 2188, 1695, 1376].map(|p| desk::Chance::of(p as f32 / 65535.).unwrap());
        for (ranks, expected) in [(1, 7), (2, 4), (4, 3)] {
            let pass = Pass::new(8, 100).drafting(ranks, &[Rows(7)], Some(greedy_tree(ranks)));
            let plan = Batching {
                common: 16, window: Window::None, drafts: vec![Rows(7)], read: vec![Pass::new(8, 1)],
                write: vec![pass], mixed: false, max_wait: Time(1000), company: vec![],
            };
            // Flat prices take all positive chances. If each row costs a whole extra word,
            // no uncertain guess can earn its place. Neither can move the greedy tree.
            for (row, sampled) in [([1; 8], 7), ([1, 2, 3, 4, 5, 6, 7, 8], 0)] {
                let priced = plan.clone().with_times(vec![row.map(Time).to_vec()]).unwrap();
                assert_eq!(priced.checks(&[offer.to_vec()], true), [expected]);
                assert_eq!(priced.checks(&[offer.to_vec()], false), [sampled]);
            }
        }
    }

    /// MEASURED 2026-12-29 on V100s at 185 W with `honeypot time`: so many cards read so many rows in so many milliseconds. For four cards first behind 1,000 words, then behind 12,000.
    const PASSES: [(usize, u32, f64); 17] = [
        (1, 256, 211.5), (1, 512, 419.2), (1, 1024, 783.8), (1, 2048, 1543.0), (1, 4096, 2972.2),
        (4, 256, 73.5), (4, 512, 128.5), (4, 1024, 224.8), (4, 2048, 437.6), (4, 4096, 853.4), (4, 8192, 1683.5),
        (4, 256, 77.0), (4, 512, 134.8), (4, 1024, 235.4), (4, 2048, 458.6), (4, 4096, 892.3), (4, 8192, 1761.7),
    ];

    #[test]
    fn a_pass_takes_what_the_desk_is_told_within_a_tenth() {
        for (cards, rows, measured) in PASSES {
            let told = reading(rows, cards).cost.0 as f64 / 1000.;
            assert!((told / measured - 1.).abs() < 0.1, "{rows} rows on {cards} cards: {told} ms, measured {measured}");
        }
    }

    /// A chat writes, and one or three with 20,000 words come. Between two words of the first so much is read as fits its wait by the measured times, a full round of 64 rows included
    /// (81 ms on one card, 30 on four). With half as much a prompt that is read alone would lose more than a tenth of its speed.
    #[test]
    fn who_writes_waits_for_as_much_as_reads_well_and_no_more() {
        for (cards, prompts, rows, round) in [(1, 1, 512, 81.), (1, 3, 512, 81.), (4, 1, 1024, 30.), (4, 3, 2048, 30.)] {
            let plan = Batching {
                common: 4000, window: Window::Paged { pages: 1000, rows: Rows(sizes::WINDOW) }, drafts: vec![Rows(0); 16],
                read: [8, 64, 256, 512, 1024, 2048, 4096].map(|rows| reading(rows, cards)).to_vec(),
                write: vec![Pass::new(64, 1)], mixed: false, max_wait: BETWEEN_TWO_WORDS, company: vec![],
            };
            let plan = plan.with_times(vec![vec![Time((round * 1000.) as u64); 64]; 16]).unwrap();
            let mut desk = desk::Desk::new(plan, Settings { slots: 16, longest: Pos(30_000), company_us: 0 });
            let ask = |words: u32, first: u32| {
                let question = desk::Question { prompt: (first..first + words).map(Word).collect(), most: Rows(500), ends: [].into(), draw: desk::Draw::Greedy, more: None };
                desk::Ask { question, alone: false, every_row: false }
            };
            desk.arrive(ask(100, 0), Time(0)).unwrap();
            let mut read = vec![];
            for turn in 0..9 {
                let order = desk.next(Time(turn)).unwrap();
                let (desk::Order::Read { piece, .. } | desk::Order::Write { piece, .. }) = &order else { panic!("{order:?}") };
                if turn > 0 && let desk::Order::Read { chunks, .. } = &order {
                    read.push(chunks.iter().map(|chunk| if let desk::Chunk::Read(prompt) = chunk { prompt.rows.0 } else { 0 }).sum::<u32>());
                }
                let said = order.answers().iter().map(|_| desk::Said { words: vec![Word(7)], logs: None, drafts: desk::Drafts::default() }).collect();
                desk.done(*piece, said);
                if turn == 0 {
                    for k in 1..=prompts { desk.arrive(ask(20_000, k * 30_000), Time(0)).unwrap(); }
                }
            }
            assert_eq!(read, [rows; 4], "{cards} cards, {prompts} prompts");
            let times = |rows| PASSES.iter().filter(move |(with, of, _)| (*with, *of) == (cards, rows)).map(|(.., pass)| pass + round);
            for (whole, half) in times(rows).zip(times(rows / 2)) {
                assert!(whole * 1000. <= BETWEEN_TWO_WORDS.0 as f64);
                assert!(prompts > 1 || f64::from(rows / 2) / half < 0.9 * f64::from(rows) / whole);
            }
        }
    }

    #[test]
    #[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
    fn changed_solo_width_uses_a_complete_round_and_keeps_the_warm_keys() {
        use doors::Launch;
        use model::Step;
        let pack = pack::Pack::open(concat!(env!("PACKS"), "/tp1/rank0.hpk")).unwrap();
        let muse = Muse::read(&[pack.head()]).unwrap();
        let fit = muse.fit(32 << 30, &Wishes { chats: Some(1), ..Wishes::default() }).unwrap();
        let part = &fit.parts[0];
        let warm = part.recorded();
        for width in [0, 3, 7] {
            fit.batching.write[0].set_guesses(CardNo(0), 1, Rows(width));
            assert_eq!(part.recorded(), warm);
            let shape = part.others().into_iter().find(|s| matches!(s, Shape::Alone { rows: 1, .. })).unwrap();
            assert_eq!(shape.drafts().steps(), width as i32);
            if width == 7 {
                assert!(warm.contains(&part.drawing(&shape).unwrap().0));
            } else {
                assert!(part.drawing(&shape).is_none());
                assert!(part.comes_again(&shape));
                let steps = part.steps(&shape);
                let draw = steps.iter().position(|s| matches!(s, Step::Run(Launch::DrawChoose(_)))).unwrap();
                let proposal = steps.iter().position(|s| matches!(s, Step::Run(Launch::DraftPropose(_))));
                assert_eq!(proposal.is_some(), width > 0);
                if let Some(propose) = proposal { assert!(draw < propose) }
            }
        }
    }

    #[test]
    #[cfg_attr(not(packs), ignore = "needs Muse's packs: HONEYPOT_PACKS, docs/testing.md")]
    fn prices_change_the_card_proposals_on_this_team_alone() {
        let pack = pack::Pack::open(concat!(env!("PACKS"), "/tp1/rank0.hpk")).unwrap();
        let muse = Muse::read(&[pack.head()]).unwrap();
        let wishes = Wishes { chats: Some(4), drafts: Some(Rows(5)), ..Wishes::default() };
        let first = muse.fit(32 << 30, &wishes).unwrap();
        let other = muse.fit(32 << 30, &wishes).unwrap();
        let steps = |fit: &Fit<Share>| fit.parts[0].others().into_iter().find(|s| s.drafts().chats() == 4).unwrap().drafts().steps();
        assert!(first.batching.write.last().unwrap().drafter().is_some());
        assert_eq!(steps(&first), 5);
        first.batching.write.last().unwrap().set_guesses(CardNo(0), 4, Rows(2));
        assert_eq!(steps(&first), 2);
        assert_eq!(steps(&other), 5);
    }
}
