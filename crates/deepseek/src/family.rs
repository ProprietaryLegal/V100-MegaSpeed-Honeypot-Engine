// SPDX-License-Identifier: Apache-2.0
use crate::share::{Experts, HostFiles};
use crate::read::{assist, sweep};
use crate::sight::{Eyes, Sight};
use crate::tower::{self, Tower};
use crate::{Image, Policy, Share, Sizes, Stage};
use desk::Settings;
use model::{Family, Fit, Lay, On, Plan, Spot, Wishes};
use pack::{Head, Rank, deepseek::Choices};
use pack::deepseek::{QUARTER, ROUTED, recut::LAYER};
use crate::places::{Bank, Cache, DIRECTORY, places};
use crate::processor::service::{BYTES, Duty, Team};
use std::{collections::BTreeMap, sync::Arc};
use units::{LastRow, Pos, Rows};

pub struct DeepSeek {
    processor: Option<Duty>,
    pub sizes: Sizes,
    images: Vec<Image>,
    // Only the recut packs need to bind another file for each rank.
    panel_heads: Vec<Arc<Head>>,
    host: Arc<HostFiles>,
    eyes: Eyes,
}

pub(crate) const PASS: u64 = 4092;
pub(crate) const RING: u64 = 256 * 512 * 2;
pub(crate) const FEATURES: u64 = 24 * 264;
pub(crate) const STRIDE: u64 = PASS * 5120 * 2;
const BOX: u64 = 256 + 6 * STRIDE;
const RAIL: u64 = 64 + PASS * 22621;
const BANK: u64 = (RAIL + 255) & !255;
/// A round's packet: six rows at most.
const FRAME: u64 = (64 + 6 * 22621 + 255) & !255;
const RECEIPTS: u64 = 4 * 4 * BANK;
pub(crate) const SHUTTLES: u64 = RECEIPTS + 8 * 2 * 64;
const PANELS: u64 = (RECEIPTS + 4 * 2 * 64).next_multiple_of(4096);

#[cfg(test)]
mod sweep_tests;

impl DeepSeek {
    /// Inspect the memory cost before writing any weights. Family::read
    /// performs the additional rank, format, extent and provenance checks.
    pub fn describe(config: &json::Object, cards: usize) -> Result<Self, String> {
        Self::with_choices(config, cards, &Choices::published())
    }
    pub fn with_choices(config: &json::Object, cards: usize, choices: &Choices) -> Result<Self, String> {
        Self::of(config, cards, |sizes, rank| Image::with_choices(sizes, rank, choices))
    }
    /// As a pack with the fast round's arrays describes itself, on twelve cards.
    pub fn with_planes(config: &json::Object) -> Result<Self, String> {
        Self::of(config, 12, Image::with_planes)
    }
    fn of(
        config: &json::Object,
        cards: usize,
        image: impl Fn(&Sizes, Rank) -> std::io::Result<Image>,
    ) -> Result<Self, String> {
        Policy::new(cards)?;
        let sizes = Sizes::read(config).map_err(|e| e.to_string())?;
        let images: Vec<_> = (0..cards)
            .map(|r| image(&sizes, Rank::new(r, cards)?))
            .collect::<std::io::Result<_>>()
            .map_err(|e| e.to_string())?;
        let processor = if !images[0].offloaded() {
            None
        } else if cfg!(feature = "host-experts") {
            Some(Duty::ReadsAndWrites)
        } else if cards != 8 {
            None
        } else if crate::processor::able() {
            Some(Duty::Reads)
        } else {
            eprintln!("1214 fetches every missing expert: to compute some of them this processor lacks AVX2, FMA or F16C");
            None
        };
        Ok(Self {
            processor,
            sizes,
            images,
            panel_heads: Vec::new(),
            host: Arc::new(HostFiles::new(config.clone())),
            eyes: Eyes::None,
        })
    }
    /// Reads pictures too, if `folder` has the file for it beside the cards of this pack.
    pub fn with_pictures(self, folder: &std::path::Path, pack: &Head) -> Result<Self, String> {
        let file = pack::deepseek_eyes::open(folder, pack).map_err(|e| e.to_string())?;
        Ok(Self { eyes: file.map_or(Eyes::None, |file| Eyes::File(Arc::new(file))), ..self })
    }
    /// As such a pack plans its cards. For checks before it is written.
    pub fn planning_pictures(self) -> Self {
        Self { eyes: Eyes::Planned, ..self }
    }
    /// Whether it reads pictures.
    pub fn sees(&self) -> bool {
        !matches!(self.eyes, Eyes::None)
    }
    /// Choose the tables before fitting or sharing the family with any team.
    pub fn with_engram(mut self, mode: crate::Engram, tables: std::path::PathBuf) -> Result<Self, String> {
        Arc::get_mut(&mut self.host).ok_or("Engram tables already shared")?.select(mode, tables)?;
        Ok(self)
    }
    /// All teams of this pack settle on the same checked open files.
    pub fn prepare_host(&self, folder: &std::path::Path) -> Result<(), String> {
        self.host.begin(folder)
    }

    /// Each team pins its own expert panels. Every card maps them all,
    /// and the memory plan reserves page tables for exactly one copy.
    pub fn check_cards(&self, cards: usize) -> Result<(), String> {
        let ranks = self.images.len();
        if self.images[0].offloaded() && cards != ranks {
            return Err(format!("DeepSeek host experts need one team of {ranks} cards, got {cards}"));
        }
        if cards == 0 || !cards.is_multiple_of(ranks) {
            return Err(format!("expected a multiple of {ranks} cards"));
        }
        Ok(())
    }

    /// Choose how to serve misses on the recut packs before fitting them.
    pub fn using_processor(mut self, enabled: bool) -> Self {
        self.processor = (enabled && self.images[0].offloaded()).then_some(Duty::ReadsAndWrites);
        self
    }

    /// The start option. `on` asks for what a pack with experts in host memory does by itself, and fails where it cannot.
    pub fn with_processor(self, on: bool) -> Result<Self, String> {
        match (on, self.processor) {
            (true, None) => Err("--processor on: with this pack or on this processor the cards compute every expert".into()),
            (true, Some(_)) => Ok(self),
            (false, _) => Ok(Self { processor: None, ..self }),
        }
    }

    /// Number of cards in one team of this pack.
    pub fn cards(&self) -> usize {
        self.images.len()
    }

    /// Number of CUDA graphs recorded per card at startup for `chats` slots.
    pub fn recorded_rounds(&self, chats: u8) -> usize {
        let per_chat = if self.images[0].planes() && self.images.len() == 12 { 13 } else { 12 };
        usize::from(chats) * per_chat
    }

    /// Common pinned address space for stage traffic, expert rows and receipts.
    pub fn host_bytes(&self) -> u64 {
        let cards = self.images.len();
        let exchange = if self.processor.is_some() { cards as u64 / 4 * BYTES } else { 0 };
        if cards == 4 {
            return exchange;
        }
        if self.images[0].offloaded() {
            // The host table 'routed' already accounts for the weights after the stage buffers.
            return RECEIPTS + 4 * 2 * 64 + exchange;
        }
        if self.images[0].planes() { SHUTTLES + assist::HOST } else { RECEIPTS + (cards as u64 - 4) * 2 * 64 }
    }
}

impl Family<Policy> for DeepSeek {
    type Part = Share;
    type Policy = Policy;
    fn policy(schedule: Policy) -> Policy {
        schedule
    }
    fn row(&self) -> LastRow {
        self.host.row.clone()
    }
    fn read(heads: &[&Head]) -> Result<Self, String> {
        let first = heads.first().ok_or("missing heads")?;
        Policy::new(heads.len())?;
        let choices = Choices::from_heads(heads).map_err(|e| e.to_string())?;
        let mut this = Self::of(&first.sizes, heads.len(), |sizes, rank| {
            Image::of_head(sizes, heads[rank.index()], &choices)
        })?;
        for (img, head) in this.images.iter().zip(heads) {
            let mut expected = first.sizes.clone();
            img.describe_head(&mut expected);
            if first.fingerprint != head.fingerprint
                || expected != head.sizes
                || first.tokenizer != head.tokenizer
                || first.chat_form != head.chat_form
            {
                return Err("1214 ranks describe different packs".into());
            }
            img.verify(head).map_err(|e| e.to_string())?;
            if img.offloaded() {
                this.panel_heads.push(Arc::new((**head).clone()));
            }
        }
        Ok(this)
    }

    fn fit(&self, room: u64, wishes: &Wishes) -> Result<Fit<Share, Policy>, String> {
        let longest = wishes.longest.unwrap_or(Pos(524288));
        let slots = wishes.chats.unwrap_or(3);
        if longest.0 < 2
            || longest.0 > self.sizes.longest
            || slots == 0
            || wishes.windows.is_some()
            || wishes.drafts.is_some_and(|r| r.0 != 5)
        {
            return Err("1214 expects 2..1048576 tokens, nonzero slots, fixed rings and five drafts".into());
        }
        // Two boards with experts in the host's memory read a long prompt in groups of eight pieces, so that what a layer misses is fetched once for all of them.
        let grouped = self.images.len() == 8 && self.images[0].planes() && self.images[0].offloaded();
        let pass = wishes.pass.unwrap_or(Rows(PASS as u32 * if grouped { 8 } else { 1 }));
        let batching = Policy::with_pass(self.images.len(), pass)?.lending(self.images[0].planes()).seeing(self.sees());
        let pieces = batching.capacity(longest);
        if u64::from(pass.0) > PASS && !(self.images[0].planes() && self.images[0].offloaded()) {
            return Err("a pass of more than 4092 rows needs the experts in the host's memory".into());
        }
        let mut parts = Vec::new();
        let team = self.processor.map(|duty| Arc::new(Team::new(self.images.len(), duty)));
        for img in &self.images {
            let from = match img.stage {
                Stage::P if img.planes() => Some(Partner::Questions(&self.images[img.rank.index() % 4])),
                Stage::First if pieces > 0 => {
                    let peer = img.rank.index() + 4;
                    let head = self.panel_heads.get(peer).ok_or("missing layer 20 pack head")?;
                    Some(Partner::Prefix(&self.images[peer], head.clone()))
                }
                _ => None,
            };
            let mut m = Memory::new(img, longest.0, slots, from, self.sees());
            if img.offloaded() {
                m.team = team.clone();
                if pieces > 0 && img.stage.layers().start == 0 {
                    m.streams = Some(sweep::Space::new(&mut m.plan, pieces));
                }
                m.place(room, m.streams.is_some())?;
            }
            if m.plan.here > room {
                return Err(format!(
                    "rank {} needs {} bytes for {slots} chats at {} tokens, have {room}",
                    img.rank.index(),
                    m.plan.here,
                    longest.0
                ));
            }
            let experts = if img.offloaded() {
                let head = self.panel_heads.get(img.rank.index()).ok_or("missing checked expert pack head")?;
                Experts::Waiting(head.clone())
            } else {
                Experts::Resident
            };
            let share = Share::new(m, slots, &self.host, self.eyes.clone(), experts);
            share.audit_shapes()?;
            parts.push(share);
        }
        Ok(Fit {
            parts,
            batching,
            settings: Settings {
                slots,
                longest,
                company_us: 60_000_000,
            },
            words: self.sizes.vocab,
        })
    }
}

/// All histories other than full-length compressed rows can be copied
/// in one operation. The prefix of each append-only cache is immutable.
pub(crate) struct Slot {
    pub history: Spot,
    pub saved: Spot,
    pub rings: BTreeMap<usize, Spot>,
    pub tails: BTreeMap<usize, Spot>,
    pub cache: BTreeMap<usize, Spot>,
}

impl Slot {
    fn new(lay: &mut Lay, stage: Stage, cap: u64) -> Self {
        let layers = stage.layers();
        let last = layers.end == 40;
        let ids = layers.clone().chain(40..if last { 43 } else { 40 });
        let rings: BTreeMap<_, _> = ids.map(|i| (i, lay.take(RING))).collect();
        let tails: BTreeMap<_, _> = [2, 8, 14]
            .into_iter()
            .filter(|i| layers.contains(i))
            .map(|i| (i, lay.take(256 * 2 * 512 * 4)))
            .collect();
        let at = rings[&layers.start].at;
        let history = Spot {
            on: On::Here,
            at,
            bytes: lay.used() - at,
        };
        let saved = lay.take(history.bytes);
        let mut cache = BTreeMap::new();
        for i in [2, 8, 14, 20] {
            if layers.contains(&i) || (stage == Stage::P && i == 20) {
                cache.insert(i, lay.take(356 * if i == 20 { cap } else { cap.div_ceil(2) }));
            }
        }
        Self {
            history,
            saved,
            rings,
            tails,
            cache,
        }
    }
}

/// A pass crossing a board boundary has all its rows. A parked piece
/// keeps only this rank's contiguous stripe of the residual and pre.
#[derive(Clone, Copy)]
pub(crate) enum Streams {
    Whole,
    Local,
}

/// State that must survive a writer between two parts of a read.
#[derive(Clone, Copy)]
pub(crate) struct Live {
    pub streams: Streams,
    pub wide: Spot,
    pub pre: Spot,
    pub chosen: Spot,
    pub blocks: Spot,
    pub taps: [Spot; 3],
    /// Which rows are a picture's, a byte each. Only a pass over a prompt has it, and only where the pack has its pictures.
    pub kinds: Spot,
}
impl Live {
    pub fn local(&self, at: u64) -> (Spot, Spot) {
        match self.streams {
            Streams::Whole => (self.wide.from(at * 81920), self.pre.from(at * 16)),
            Streams::Local => (self.wide, self.pre),
        }
    }

    fn new(lay: &mut Lay, stage: Stage, n: u64, kinds: u64, mirror: u64) -> Self {
        Self {
            streams: Streams::Whole,
            wide: lay.take((n * 4 * 5120 * 4).max(mirror)),
            pre: lay.take(n * 4 * 4),
            chosen: lay.take(n * 512 * 4),
            blocks: lay.take(if stage.layers().end > 20 { n * 2048 * 4 } else { 0 }),
            taps: std::array::from_fn(|_| lay.take(if stage.layers().end == 40 { n * 5120 * 2 } else { 0 })),
            kinds: lay.take(kinds),
        }
    }
}

/// What the guesses of a round have of their own on board P: kernels/draft/spark_{open,settle}.cu.
pub(crate) struct Guesses {
    pub mail: [Spot; 4],
    /// Zero between two launches.
    pub count: Spot,
    /// The squares of the guesses in the last settle, whose signs turn with every launch.
    pub told: Spot,
    pub sums: Spot,
    pub logits: Spot,
}

/// What `latent_attend` and `latent_near` read in every layer of a round, made once where a board begins.
#[derive(Clone, Copy)]
pub(crate) struct Reading {
    /// Positions, which rows there are, and their turns: for layers without picks, then for the others, whose turns are slower.
    pub clocks: [Spot; 2],
    /// Each launch of `latent_attend` leaves these as it found them: no score, nobody has taken one, and zeros behind the rows' own keys.
    pub scores: Spot,
    pub taken: Spot,
    pub made: Spot,
    /// The same: no output of the reading, none of the first product behind it, and no block that has read those.
    pub seen: Spot,
    pub mid: Spot,
    pub laid: Spot,
}
impl Reading {
    /// Positions, valid, angles.
    pub fn clock(&self, indexed: bool) -> [Spot; 3] {
        let one = self.clocks[usize::from(indexed)];
        [one.part(0, 48), one.part(256, 6), one.part(512, 1536)]
    }
}

/// A quarter of the head for draft.spark_scan and draft.spark_sift: its panel, and how far a word's score from it can miss.
#[derive(Clone, Copy)]
pub(crate) struct Few {
    pub panel: Spot,
    pub miss: Spot,
}

/// What a round of up to six rows has of its own on a card of a pack with planes: kernels/{attention/latent_*,experts/six*,links/six.cu}.
pub(crate) struct Fast {
    /// The boxes and mails of a board's four cards.
    pub board: crate::attend::Board,
    /// On board P the mails of the round's words, two exchanges, and of the guesses' draw: 1,280 bytes each.
    pub score: [Spot; 4],
    /// The head in five bits, on board P: what a card makes of the full one before its first round.
    pub few: Option<Few>,
    pub guesses: Option<Guesses>,
    /// The mails of the Engram's gather, on board X.
    pub gather: Option<[Spot; 4]>,
    pub settle: [Spot; 4],
    /// The squares of the rows of the last settle, whose signs turn with every launch.
    pub told: Spot,
    /// How far the experts are. Zero between two launches.
    pub work: Spot,
    pub reading: Reading,
    /// No part, and coefficients that leave the streams as they are: a settle with both only reads them for the next half.
    pub nothing: Spot,
    pub same: Spot,
    pub sums: Spot,
    pub ids: Spot,
    pub weights: Spot,
    pub perm: Spot,
    pub experts: Spot,
    pub starts: Spot,
    pub middle: Spot,
    pub routes: Spot,
    /// The router's sums, and what a round asks of the experts.
    pub scores: Spot,
    pub jobs: Spot,
}

const FAST_MAIL: u64 = 491520;
const GUESS_MAIL: u64 = 819200;
const ENGRAM_MAIL: u64 = 614656;
impl Fast {
    /// First of all what the other cards write, so that it lies at one place on all four.
    fn new(l: &mut Lay, four: impl Fn(Spot) -> [Spot; 4], stage: Stage, cap: u32, begin: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        let mut first = |bytes: u64, fill: &dyn Fn(u64) -> u8| {
            let spot = l.take(bytes);
            begin.push((spot, (0..bytes).map(fill).collect()));
            spot
        };
        let empty = 0x7f; // two halves of it are the word that no sum can be
        let split = four(first(21504, &|_| empty));
        let asks = first(16, &|_| 0);
        let boxes = 12 * u64::from(cap).next_multiple_of(512);
        let search = four(first(boxes + 196864, &|at| if at < boxes { 0xff } else { 0 }));
        let last = stage.layers().end == 40;
        let score = if last { 3 * 1280 } else { 0 };
        let score = four(first(score, &|at| if (16..1040).contains(&(at % 1280)) { empty } else { 0 }));
        let settle = four(first(FAST_MAIL, &|_| empty));
        let guesses = last.then(|| {
            let mail = four(first(GUESS_MAIL, &|_| empty));
            (mail, first(4, &|_| 0), first(50 * 256, &|_| 0))
        });
        let gather = (stage.layers().start == 0).then(|| four(first(ENGRAM_MAIL, &|at| if at < 256 { 0 } else { empty })));
        let (told, work) = (first(60 * 256, &|_| 0), first(64 * 4, &|_| 0));
        let (scores, taken, made) = (first(6 * 16 * 640 * 4, &|_| 0xff), first(6 * 2 * 4 * 4, &|_| 0), first(7 * 512 * 2, &|_| 0));
        let (seen, mid, laid) = (first(6 * 8192 * 2, &|_| 0xff), first(6 * 2048 * 2, &|_| 0xff), first(4, &|_| 0));
        let nothing = first(6 * 5120 * 2, &|_| 0);
        let one = 1f32.to_le_bytes();
        // Of a row's twenty: four gains, then a transport of four by four.
        let same = first(6 * 20 * 4, &|at| if at % 80 >= 16 && (at % 80 - 16) / 4 % 5 == 0 { one[at as usize % 4] } else { 0 });
        Self {
            board: crate::attend::Board { split, asks, search },
            score,
            few: last.then(|| Few { panel: l.take(1010 * 80 * 1344), miss: l.take(32320 * 4) }),
            guesses: guesses.map(|(mail, count, told)| Guesses { mail, count, told, sums: l.take(5 * 80 * 32 * 4), logits: l.take(5 * 128 * 4) }),
            gather,
            settle,
            told,
            work,
            reading: Reading { clocks: [l.take(2048), l.take(2048)], scores, taken, made, seen, mid, laid },
            nothing,
            same,
            sums: l.take(6 * 80 * 32 * 4),
            ids: l.take(36 * 4),
            weights: l.take(36 * 4),
            perm: l.take(36 * 4),
            experts: l.take(36 * 4),
            starts: l.take(37 * 4),
            middle: l.take((36 + 6) * 1152 * 2),
            routes: l.take(36 * 5120 * 2),
            scores: l.take(5 * 6 * 384 * 4),
            jobs: l.take(37 * 16),
        }
    }
    fn kept(&self) -> impl Iterator<Item = Spot> {
        let guesses = self.guesses.iter().flat_map(|g| g.mail.into_iter().chain([g.count, g.told]));
        let boards = [self.board.split, self.board.search, self.score, self.settle].into_iter().chain(self.gather);
        let few = self.few.iter().flat_map(|f| [f.panel, f.miss]);
        boards.flatten().chain([self.told, self.work]).chain(guesses).chain(few)
    }
}

/// Five rows for the drafter as a letter brings them: where they stand, in the numbers of `Memory::meta`, and their words.
#[derive(Clone, Copy)]
pub(crate) struct Five {
    pub meta: Spot,
    pub words: Spot,
}

pub(crate) struct Memory {
    pub team: Option<Arc<Team>>,
    // One exchange per board. Only its first rank posts requests.
    pub processor_mail: Option<Spot>,
    // Words 20..32 of the board mailbox are visible to all four ranks.
    pub prices: Option<Spot>,
    pub panels: Option<Spot>,
    pub bank: Option<Bank>,
    pub streams: Option<sweep::Space>,
    pub caches: BTreeMap<usize, Cache>,
    pub preload: Vec<model::Step>,
    /// Only where the pack has planes.
    pub fast: Option<Fast>,
    /// Of `desk::Order::Guess`, on board P: the last of the words that are being checked, and four places to fill.
    pub onward: Option<Five>,
    pub plan: Plan,
    pub rank: Rank,
    pub stage: Stage,
    pub cap: u32,
    pub borrow: Option<crate::borrow::Borrow>,
    pub sight: Option<Sight>,
    /// On the first board, where the pack has its pictures.
    pub tower: Option<Tower>,
    pub assist: Option<assist::Space>,
    pub slots: Vec<Slot>,
    pub read: Live,
    pub write: Live,
    /// The first numbers of a letter in one piece: `meta`, then `dice`.
    pub head: Spot,
    pub meta: Spot,
    /// How the chat's words are drawn: the key in two halves, then the bits of the temperature and of a row's part of a full round.
    pub dice: Spot,
    pub ids: Spot,
    pub features: [Spot; 2],
    pub next: Spot,
    pub noise: Spot,
    pub confidence: Spot,
    pub mix: Spot,
    pub hidden: Spot,
    pub result: Spot,
    pub low: Spot,
    pub q: Spot,
    pub window: Spot,
    pub temp: Spot,
    pub route: [Spot; 4],
    pub boxes: [Spot; 4],
    pub mails: [Spot; 4],
    weights: BTreeMap<String, Spot>,
}

enum Partner<'a> {
    Questions(&'a Image),
    Prefix(&'a Image, Arc<Head>),
}

impl Memory {
    fn new(image: &Image, cap: u32, slots: u8, from: Option<Partner<'_>>, pictures: bool) -> Self {
        let stage = image.stage;
        let rank = image.rank;
        let mut l = Lay::default();
        let own = l.take(BOX);
        if rank.count() == 12 && rank.index() / 4 == 1 {
            assert_eq!(l.take(4 * BANK).at, BOX);
        }
        let boxes = std::array::from_fn(|i| {
            if rank.index() % 4 == i {
                own
            } else {
                Spot {
                    on: On::Peer((rank.index() / 4 * 4 + i) as u8),
                    ..own
                }
            }
        });
        // All ranks on a board agree on the offset even with uneven expert banks.
        let mail = l.take(6 * (768 + 16 * 5120));
        let mails = boxes.map(|b| Spot { on: b.on, ..mail });
        let mut fixed = Vec::new();
        let four = |spot: Spot| boxes.map(|b| Spot { on: b.on, ..spot });
        let fast = image.planes().then(|| Fast::new(&mut l, four, stage, cap, &mut fixed));
        let shared = (pictures && stage.layers().start == 0).then(|| tower::Shared::new(&mut l, four));
        let weight = l.take(image.bytes() as u64);
        let mut weights: BTreeMap<_, _> = image
            .spans
            .iter()
            .map(|(k, s)| (k.clone(), weight.part(s.start as u64, s.len() as u64)))
            .collect();
        for (i, lines) in &image.banks {
            let data: Vec<u8> = lines.iter().flat_map(|line| line.words()).flat_map(u32::to_le_bytes).collect();
            let spot = l.take(data.len() as u64);
            weights.insert(format!("{i}.lines"), spot);
            fixed.push((spot, data));
        }
        let mut kept = boxes.to_vec();
        let mirror = if matches!(from, Some(Partner::Prefix(..))) { 356 * u64::from(cap) } else { 0 };
        let borrow = from.map(|partner| match partner {
            Partner::Questions(x) => crate::borrow::Borrow::plan(x, &mut l, &mut weights, &mut kept),
            Partner::Prefix(p, head) => crate::borrow::Borrow::prefix(p, head, &mut l, &mut weights, &mut kept),
        });
        kept.extend(mails);
        kept.extend(fast.iter().flat_map(Fast::kept));
        let mut slots: Vec<_> = (0..slots).map(|_| Slot::new(&mut l, stage, u64::from(cap))).collect();
        for s in &slots {
            kept.extend([s.history, s.saved]);
            kept.extend(s.cache.values().copied());
        }
        let read = Live::new(&mut l, stage, PASS, if pictures { PASS } else { 0 }, mirror);
        let write = Live::new(&mut l, stage, 6, 0, 0);
        kept.extend([read.wide, read.pre, read.chosen, read.blocks, read.kinds, write.wide, write.pre, write.blocks]);
        kept.extend(read.taps);
        if image.planes() && !image.offloaded() {
            // Every card maps the same extent, including Y which does not
            // issue shuttles. The stage and receipt offsets stay unchanged.
            kept.push(Spot { on: On::Host, at: SHUTTLES, bytes: assist::HOST });
        }
        let assist = (image.planes() && matches!(stage, Stage::X | Stage::P))
            .then(|| assist::Space::new(stage, cap, read, &mut slots, &mut l, &mut kept));
        let head = l.take(48);
        let (meta, dice) = (head.part(0, 32), head.part(32, 16));
        let ids = l.take(PASS * 4);
        let features = std::array::from_fn(|_| l.take(if stage.layers().start == 0 { PASS * FEATURES } else { 0 }));
        // Unstaged teams return the local status with the fourteen report words.
        let answer = l.take(14 * 4 + u64::from(stage == Stage::Only) * 16);
        kept.extend([head, ids, answer, features[0], features[1]]);
        let onward = (stage == Stage::P && fast.is_some()).then(|| Five { meta: l.take(32), words: l.take(20) });
        kept.extend(onward.iter().flat_map(|five| [five.meta, five.words]));
        let next = l.take(32);
        let noise = l.take(20);
        let confidence = l.take(20);
        let mix = l.take(PASS * 20 * 4);
        let hidden = l.take(STRIDE);
        if fast.is_some() {
            // The six-row programs read six rows. Rows that a round does not have are any numbers, and nothing comes of them.
            let six = hidden.part(0, 6 * 5120 * 2);
            fixed.push((six, vec![0; six.bytes as usize]));
        }
        let result = l.take(STRIDE);
        let low = l.take(PASS * 1280 * 2);
        let q = l.take(PASS * 8192 * 2);
        let window = l.take(PASS * 512 * 2);
        // The Engram's vectors on the first board; with planes a read's six routes a row, before they are added.
        let temp = PASS * 4 * if stage.layers().start == 0 { 25600 } else { 10240 };
        let temp = l.take(if image.planes() { temp.max(6 * STRIDE) } else { temp });
        let route = std::array::from_fn(|_| l.take((PASS * 6 + 1) * 4));
        for edge in 0..rank.count() / 4 - 1 {
            for bank in 0..4 {
                if rank.index() / 4 == edge || rank.index() / 4 == edge + 1 {
                    kept.push(Self::rail(rank, edge, bank));
                }
            }
            for parity in 0..2 {
                kept.push(Self::mail(rank, edge, parity));
            }
        }
        let sight = pictures.then(|| Sight::new(stage.layers(), &mut l, &mut weights, &mut kept));
        let tower = shared.map(|shared| Tower::new(shared, &mut l, &mut kept));
        kept.retain(|s| s.bytes != 0);
        let plan = Plan {
            here: l.used(),
            weights: weight,
            fixed,
            kept,
            letter: 64 + ids.bytes + features[0].bytes * 2 + u64::from(assist.is_some()) * 96 + read.kinds.bytes.next_multiple_of(16) + tower.as_ref().map_or(0, Tower::letter).next_multiple_of(16),
            answer,
        };
        Self {
            panels: None,
            team: None,
            processor_mail: None,
            prices: None,
            bank: None,
            streams: None,
            caches: BTreeMap::new(),
            preload: Vec::new(),
            fast,
            onward,
            plan,
            borrow,
            sight,
            tower,
            assist,
            rank,
            stage,
            cap,
            slots,
            read,
            write,
            head,
            meta,
            dice,
            ids,
            features,
            next,
            noise,
            confidence,
            mix,
            hidden,
            result,
            low,
            q,
            window,
            temp,
            route,
            boxes,
            mails,
            weights,
        }
    }

    /// Divide the remaining quarters across layers. Each cache has
    /// complete quarters. A miss reads the same planes at their original address.
    fn place(&mut self, room: u64, grouped: bool) -> Result<(), String> {
        let rank = self.rank.index();
        let layers = self.stage.layers();
        let width = LAYER as u64;
        let bytes = layers.len() as u64 * width;
        let single = self.stage == Stage::Only;
        let all = Spot { on: On::Host, at: if single { 0 } else { PANELS }, bytes: ROUTED as u64 };
        let mine = all.part(rank as u64 * bytes, bytes);
        let exchange = self.team.as_ref().map(|_| Spot {
            on: On::Host, at: all.end(), bytes: if single { BYTES } else { 2 * BYTES },
        });
        // runner::rails::extent adds one packet and four Engram rooms on the first board.
        // ESTIMATE: one device address per 4 KiB host page, rounded up to
        // a 64 MiB slab. Each card sees the whole host range. The original
        // 256 MiB for alignment and recorded launches alone ran out on X+P.
        let extent = exchange.map_or(all.end(), |s| s.end());
        let maps = (extent.div_ceil(4096) * 8).next_multiple_of(64 << 20);
        let tables = if rank < 4 { 4 * (PASS * FEATURES).next_multiple_of(256) } else { 0 };
        let start = self.plan.here.next_multiple_of(256);
        let runner = if single { 0 } else { BANK + tables };
        let count = layers.len() as u64;
        let base = start + runner + maps + (256 << 20);
        let bank = grouped.then(|| Bank::reserve(start, room.saturating_sub(base), count));
        let next = bank.map_or(start, Bank::end);
        let fixed = base + (next - start);
        let unit = QUARTER as u64;
        // All grouped layers use the same bank. Each needs
        // its own directory and at least one resident slot.
        let needed = fixed + if bank.is_some() { count * (unit + DIRECTORY) } else { 0 };
        if room < needed {
            return Err(format!(
                "rank {rank} needs {needed} bytes for {} chats at {} tokens, short by {} bytes",
                self.slots.len(), self.cap, needed - room
            ));
        }
        let free = room - fixed;
        let directories = (free / (unit + DIRECTORY)).min(count);
        let total = if directories < count {
            directories
        } else {
            ((free - count * DIRECTORY) / unit).min(384 * count)
        };
        let hot = total * unit;
        self.panels = Some(mine);
        self.bank = bank;
        if let Some(bank) = bank {
            bank.begin(&mut self.plan);
        }
        self.plan.kept.push(all);
        self.plan.kept.extend(exchange);
        self.prices = exchange.map(|area| area.part(rank as u64 / 4 * BYTES + 20 * 4, 12 * 4));
        if rank.is_multiple_of(4) {
            self.processor_mail = exchange.map(|area| area.part(rank as u64 / 4 * BYTES, BYTES));
        }
        self.plan.here = next;
        let places = places(bank, layers.clone(), total).ok_or("too few places for the layers that read in groups")?;
        for (n, i) in layers.enumerate() {
            let panel = mine.part(n as u64 * width, width);
            let here = places[i];
            if here > 0 {
                self.caches.insert(i, Cache::make(i, here, panel, bank, &mut self.plan, &mut self.preload));
            }
            let down = 2 * (width / 3);
            self.weights.insert(format!("{i}.up"), panel.part(0, down));
            self.weights.insert(format!("{i}.down"), panel.from(down));
        }
        if rank.is_multiple_of(4) {
            let cold = bytes - hot;
            // PLI-Host, docs/v100/sources/pcie. One complete read of
            // the four ranks' missing quarters on one board by itself.
            let ms = (cold * 4).div_ceil(26_500_000);
            eprintln!(
                "1214 ranks {rank}..={} each use {fixed} fixed bytes including {maps} estimated for mappings, \
                 {} bytes for what a group misses, {hot} bytes cached in {total} places, {} bytes for directories, \
                 {cold} bytes over PCIe on demand, {bytes} bytes pinned. ESTIMATE {ms} ms for one full transfer \
                 on this board alone at 26.5 GB/s",
                rank + 3, next - start, directories * DIRECTORY,
            );
            let range = self.stage.layers();
            eprintln!("1214 places by layer {}..={} {:?}", range.start, range.end - 1, &places[range.clone()]);
        }
        Ok(())
    }

    pub fn span(&self, k: &str) -> Spot {
        *self.weights.get(k).unwrap_or_else(|| panic!("rank {} of {} has no array {k}", self.rank.index(), self.rank.count()))
    }
    pub fn rail(rank: Rank, edge: usize, bank: usize) -> Spot {
        let lane = (rank.index() % 4) as u64;
        if rank.count() == 12 && edge == 0 {
            return Spot {
                on: if rank.index() < 4 { On::Peer(4 + lane as u8) } else { On::Here },
                at: BOX + bank as u64 * BANK,
                bytes: RAIL,
            };
        }
        Spot {
            on: On::Host,
            at: (4 * lane + bank as u64) * BANK,
            bytes: RAIL,
        }
    }
    /// Where a round's packet goes. Two of them lie in bank zero by turns, so that a board goes on while the next one has yet to take the last.
    pub fn frame(rank: Rank, edge: usize, parity: usize) -> Spot {
        Self::rail(rank, edge, 0).from(parity as u64 * FRAME)
    }
    pub fn mail(rank: Rank, edge: usize, parity: usize) -> Spot {
        let lane = (4 * edge + rank.index() % 4) as u64;
        Spot {
            on: On::Host,
            at: RECEIPTS + (2 * lane + parity as u64) * 64,
            bytes: 64,
        }
    }
}
