// SPDX-License-Identifier: Apache-2.0
use crate::guessers::{self, Guessers};
use crate::share::{Experts, HostFiles, SHORT};
use crate::read::{assist, sweep};
use crate::sight::{Eyes, Sight};
use crate::tower::{self, Tower};
use crate::{Image, Policy, Share, Sizes, Stage};
use desk::Settings;
use model::{Away, Family, Fit, Lay, On, Plan, Spot, Wishes};
use pack::{Head, Rank, deepseek::Choices};
use pack::deepseek::words::{LAYER, PLANES, QUARTER, ROUTED};
use crate::keeper::{self, Hand, Keeper};
use crate::places::{Bank, Cache, DIRECTORY, Keys, Pool, least, most_used, places};
use crate::processor::service::{BYTES, Team};
use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};
use units::{LastRow, Pos, Rows};

pub struct DeepSeek {
    /// It computes some of the experts that have no place on the cards.
    processor: bool,
    /// Eight-card host-experts paired reads (`fp-join`); off by default until partner weights are lent back while idle.
    paired: bool,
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
/// Scratch needed for single-wave `experts_exl3_read` across all `4,092 * 6 = 24,552` routes.
const EXL3_FULL_TEMP: u64 = 524_288 + (PASS * 6) * 21_760;

const BOX: u64 = 256 + 6 * STRIDE;
const RAIL: u64 = 64 + PASS * 23133;
const BANK: u64 = (RAIL + 255) & !255;
/// A round's packet: six rows where a build has no multi-chat rounds, eight rows otherwise.
const FRAME_SIX: u64 = (64 + 6 * 23133 + 255) & !255;
const FRAME_EIGHT: u64 = (64 + 8 * 23133 + 255) & !255;
/// Each host receipt mailbox holds up to 4 chats x 56 B + 16 B header = 256 B (single-chat uses the first 64 B).
const MAIL_STRIDE: u64 = 256;
const RECEIPTS: u64 = 4 * 4 * BANK;
pub(crate) const SHUTTLES: u64 = RECEIPTS + 8 * Mailbox::ALL.len() as u64 * MAIL_STRIDE;

/// Where the last board puts its report of a piece for an earlier one, by the parity of the piece. Behind a round the host there takes it, and that may be late: the same thread puts
/// the passes behind the round in line first, and with a round behind those it waits until they are through. In a pass the card takes it, as soon as it finds one. So neither
/// may find the other's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Mailbox {
    Round(usize),
    Pass(usize),
}

impl Mailbox {
    pub const ALL: [Self; 4] = [Self::Round(0), Self::Round(1), Self::Pass(0), Self::Pass(1)];

    pub fn of(order: &desk::Order) -> Self {
        let parity = order.piece().0 as usize % 2;
        if order.reads() { Self::Pass(parity) } else { Self::Round(parity) }
    }

    fn place(self) -> u64 {
        match self {
            Self::Round(parity) => parity as u64,
            Self::Pass(parity) => 2 + parity as u64,
        }
    }
}

#[cfg(test)]
mod sweep_tests;

/// What all cards come to in the host's memory, before the experts if those are there.
#[derive(Clone, Copy)]
pub(crate) struct Front {
    /// The words' table, once for all cards, behind what the boards send each other. A round reads six of its rows, 60 KB, and on every card it would take the room of 291
    /// experts or of four chats. Three boards have that room.
    pub table: Option<Spot>,
    pub bytes: u64,
}

/// Resident fast packs with two or three boards (12-card fast and 8-card EXL3) pack up to 4 chats / 8 rows per round.
fn has_multi(image: &Image) -> bool {
    image.planes() && !image.offloaded() && matches!(image.rank.count(), 8 | 12)
}

impl Front {
    pub(crate) fn of(image: &Image) -> Self {
        let sent = match image.stage {
            Stage::Only => 0,
            Stage::X | Stage::Y | Stage::P if image.planes() => SHUTTLES + assist::HOST,
            Stage::First | Stage::Last if image.arrays == pack::deepseek::Arrays::Exl3 => SHUTTLES + assist::HOST,
            _ => RECEIPTS + (image.rank.count() as u64 - 4) * Mailbox::ALL.len() as u64 * if has_multi(image) { MAIL_STRIDE } else { 64 },
        };
        let table = match image.stage {
            // The pack's data begin with it.
            Stage::Only | Stage::First | Stage::Last => Some(Spot { on: On::Host, at: sent.next_multiple_of(4096), bytes: image.spans["embed"].end as u64 }),
            Stage::X | Stage::Y | Stage::P => None,
        };
        let bytes = table.map_or(sent, |table| table.end());
        // What one card alone sees of the host's memory comes in whole pages of 2 MiB, and so does what lies before it.
        Self { table, bytes: if image.offloaded() { bytes.next_multiple_of(2 << 20) } else { bytes } }
    }
}

/// Twelve-card resident fast packs leave the on-disk byte scales in `Away` and pack them to 3.2-bit `words::pack` on load.
pub(crate) fn packs_scales(image: &Image) -> bool {
    image.planes() && !image.offloaded() && image.rank.count() == 12
}

/// One target layer's raw byte-scale span in the rank `.hpk` and the packed `u64` spot on the card (`half`: 0=up, 1=down).
#[derive(Clone, Copy)]
pub(crate) struct ScalePack {
    pub raw_offset: usize,
    pub raw_bytes: usize,
    pub half: usize,
    pub spot: Spot,
}

/// Of the pack's data what a card does not have: the words' table where the host has it, raw byte scales on twelve-card fast packs (packed on load), and where the model's own experts need the room, the drafter's that nobody asks for.
fn away(image: &Image) -> Away {
    let drafts = image.offloaded() && image.spans.contains_key("40.up");
    let mut parts = if drafts { guessers::away(image) } else { vec![] };
    if let Some(table) = Front::of(image).table {
        parts.push(0..table.bytes);
    }
    if packs_scales(image) {
        let up_codes = 384 * PLANES[0];
        let down_codes = 384 * PLANES[2];
        for i in image.layers.clone() {
            let up = &image.spans[&format!("{i}.up")];
            let down = &image.spans[&format!("{i}.down")];
            assert_eq!(up.len(), up_codes + 384 * 1152 * 160);
            assert_eq!(down.len(), down_codes + 384 * 5120 * 18);
            parts.push((up.start + up_codes) as u64..up.end as u64);
            parts.push((down.start + down_codes) as u64..down.end as u64);
        }
    }
    Away::new(parts)
}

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
    /// As a twelve-card pack with planes describes itself at an explicit Y/P cut (`28` or `29`).
    pub fn with_planes_cut(config: &json::Object, yp: usize) -> Result<Self, String> {
        Self::of(config, 12, |sizes, rank| Image::with_planes_cut(sizes, rank, yp))
    }
    /// Eight-card resident mixed native (`words.rs`) + four-part EXL3 (`exl3-8r-v3`), with no host experts.
    pub fn with_exl3(
        config: &json::Object,
        layers: impl Fn(Rank) -> BTreeMap<usize, pack::deepseek::LayerExl3>,
    ) -> Result<Self, String> {
        Self::of(config, 8, |sizes, rank| Image::with_exl3(sizes, rank, layers(rank)))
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
        let processor = images[0].offloaded() && crate::processor::able();
        if images[0].offloaded() && !processor {
            eprintln!("1214 fetches every missing expert: to compute some of them this processor lacks AVX2, FMA or F16C");
        }
        Ok(Self {
            processor,
            paired: false,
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
        self.processor = enabled && self.images[0].offloaded();
        self
    }

    #[cfg(test)]
    pub(crate) fn using_paired(mut self, enabled: bool) -> Self {
        self.paired = enabled;
        self
    }

    /// The start option. `on` asks for what a pack with experts in host memory does by itself, and fails where it cannot.
    pub fn with_processor(self, on: bool) -> Result<Self, String> {
        match (on, self.processor) {
            (true, false) => Err("--processor on: with this pack or on this processor the cards compute every expert".into()),
            (true, true) => Ok(self),
            (false, _) => Ok(Self { processor: false, ..self }),
        }
    }

    fn yp(&self) -> usize {
        if self.images.len() == 12 { self.images[4].layers.end } else { pack::deepseek::DEFAULT_YP }
    }

    /// Number of cards in one team of this pack.
    pub fn cards(&self) -> usize {
        self.images.len()
    }

    /// Number of CUDA graphs recorded per card at startup for `chats` slots (at `cap >= 8`).
    pub fn recorded_rounds(&self, chats: u8) -> usize {
        self.recorded_rounds_at(chats, 8)
    }

    fn recorded_rounds_at(&self, chats: u8, cap: u32) -> usize {
        let fast12 = self.images[0].planes() && self.images.len() == 12;
        let multi_pack = has_multi(&self.images[0]);
        let six = 2 * usize::try_from(cap.min(6)).unwrap();
        let wide = if multi_pack { 2 * usize::try_from(cap.min(8).saturating_sub(6)).unwrap() } else { 0 };
        let guess = usize::from(fast12);
        let multi = if multi_pack && chats >= 2 { 2 } else { 0 };
        usize::from(chats) * (six + wide + guess) + multi
    }

    /// Common pinned address space for stage traffic, expert rows, receipts and what all cards of a board read.
    pub fn host_bytes(&self) -> u64 {
        // The host table 'routed' already accounts for the experts between these two.
        let exchange = if self.processor { self.images.len() as u64 / 4 * BYTES } else { 0 };
        Front::of(&self.images[0]).bytes + exchange
    }
    /// Board P's minimum card memory without and with its paired-read loan, from the plan alone.
    fn partner_needs(&self, longest: u32, slots: u8, team: &Option<Arc<Team>>) -> (u64, u64) {
        let yp = self.yp();
        let mut alone = Memory::new(&self.images[4], yp, longest, slots, None, self.sees());
        alone.team = team.clone();
        let mut with_loan = Memory::new(&self.images[4], yp, longest, slots, Some(Partner::Paired(&self.images[0])), self.sees());
        with_loan.team = team.clone();
        sweep::reserve(&mut with_loan);
        (alone.needed(false), with_loan.needed(true))
    }
    /// Decide paired reads once for all eight cards from board P's planned needs.
    fn paired_decision(&self, room: u64, longest: u32, slots: u8, team: &Option<Arc<Team>>) -> (bool, Option<String>) {
        if !self.paired {
            return (false, None);
        }
        let (unpaired, paired) = self.partner_needs(longest, slots, team);
        if room >= paired {
            (true, None)
        } else {
            let note = (room >= unpaired).then(|| {
                format!(
                    "1214 paired read off: board P needs {paired} bytes for its loan, short by {} bytes",
                    paired - room
                )
            });
            (false, note)
        }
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
            if img.arrays != this.images[0].arrays {
                return Err(format!(
                    "1214 rank {} has different array layout from rank 0",
                    img.rank.index()
                ));
            }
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
        for board in this.images.chunks_exact(4) {
            for img in &board[1..] {
                if img.layers != board[0].layers {
                    return Err(format!(
                        "1214 rank {} has layers {:?}, board leader has {:?}",
                        img.rank.index(),
                        img.layers,
                        board[0].layers
                    ));
                }
            }
        }
        let mut cursor = 0usize;
        for board in this.images.chunks_exact(4) {
            if board[0].layers.start != cursor {
                return Err(format!(
                    "1214 board {} starts at layer {}, expected {cursor}",
                    board[0].rank.index() / 4,
                    board[0].layers.start
                ));
            }
            cursor = board[0].layers.end;
        }
        if cursor != 40 {
            return Err(format!("1214 boards end at layer {cursor}, expected 40"));
        }
        if this.images[0].arrays == pack::deepseek::Arrays::Exl3 {
            for board in this.images.chunks_exact(4) {
                let first_rank = &board[0];
                for img in &board[1..] {
                    for (&layer, &want) in &first_rank.exl3 {
                        let got = img.exl3.get(&layer).ok_or_else(|| {
                            format!(
                                "1214 EXL3 layer {layer} missing on rank {} (present on rank {})",
                                img.rank.index(),
                                first_rank.rank.index()
                            )
                        })?;
                        if got.native != want.native || got.held != want.held {
                            return Err(format!(
                                "1214 EXL3 split disagrees on layer {layer}: rank {} has {} native / {} held, rank {} has {} native / {} held",
                                first_rank.rank.index(),
                                want.native,
                                want.held,
                                img.rank.index(),
                                got.native,
                                got.held
                            ));
                        }
                    }
                }
                for pair in board.chunks_exact(2) {
                    let (a, b) = (&pair[0], &pair[1]);
                    for (&layer, &wa) in &a.exl3 {
                        let wb = b.exl3[&layer];
                        if wa.tr_words != wb.tr_words {
                            return Err(format!(
                                "1214 EXL3 trellis words disagree on layer {layer}: rank {} has {}, rank {} has {}",
                                a.rank.index(),
                                wa.tr_words,
                                b.rank.index(),
                                wb.tr_words
                            ));
                        }
                    }
                }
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
        // With experts in the host's memory a long prompt is read in groups of eight pieces, so that what a layer misses is fetched once for all of them.
        let offloaded = self.images[0].offloaded();
        let planes = self.images[0].planes();
        let pass = wishes.pass.unwrap_or(Rows(PASS as u32 * if offloaded { 8 } else { 1 }));
        let yp = self.yp();
        let batching = Policy::with_pass_for(self.images.len(), pass, offloaded)?
            .with_yp(yp)
            .lending(planes)
            .seeing(self.sees());
        let pieces = batching.capacity(longest);
        let candidate = offloaded && self.images.len() == 8 && pieces == 8 && longest.0 > Policy::PAIR_AT && longest.0 <= 524288;
        if u64::from(pass.0) > PASS && !offloaded {
            return Err("a pass of more than 4092 rows needs the experts in the host's memory".into());
        }
        let exl3_two = self.images[0].arrays == pack::deepseek::Arrays::Exl3;
        let (two_assist, prebuilt) = if exl3_two {
            let graphs = model::graph_bytes(self.recorded_rounds_at(slots, longest.0));
            let planned: Vec<_> = self
                .images
                .iter()
                .map(|img| {
                    let from = match img.stage {
                        Stage::Last => Some(Partner::Questions(&self.images[img.rank.index() % 4], 19, 4)),
                        Stage::First => Some(Partner::Layer20(&self.images[img.rank.index() + 4])),
                        _ => None,
                    };
                    Memory::new(img, yp, longest.0, slots, from, self.sees())
                })
                .collect();
            let mut max_need = 0u64;
            let mut over: Option<(usize, u64)> = None;
            for (rank, m) in planned.iter().enumerate() {
                let block = model::block_bytes_for(m.plan.here, RAIL, true, rank, self.images.len(), m.plan.letter)?;
                let need = block.checked_add(graphs).ok_or("model exceeds the card's address space")?;
                max_need = max_need.max(need);
                if need > room && over.is_none_or(|(_, prev)| need > prev) {
                    over = Some((rank, need));
                }
            }
            if let Some((rank, need)) = over {
                eprintln!(
                    "1214 eight-card EXL3: two-board attention assist off (rank {rank} needs {need} bytes with helper for {slots} chats at {} tokens, have {room})",
                    longest.0
                );
                (false, None)
            } else {
                eprintln!(
                    "1214 eight-card EXL3: two-board attention assist on (max rank needs {max_need} bytes for {slots} chats at {} tokens, have {room})",
                    longest.0
                );
                (true, Some(planned))
            }
        } else {
            (false, None)
        };
        let fits_without_assist = |want_slots: u8| -> bool {
            let graphs = model::graph_bytes(self.recorded_rounds_at(want_slots, longest.0));
            let team = self.processor.then(|| Arc::new(Team::new(self.images.len())));
            for img in &self.images {
                let from = match img.stage {
                    Stage::P if img.planes() => Some(Partner::Questions(&self.images[img.rank.index() % 4], 13, 8)),
                    Stage::First if pieces > 0 => {
                        let peer = img.rank.index() + 4;
                        let Ok(head) = self.panel_heads.get(peer).ok_or(()) else { return false };
                        Some(Partner::Prefix(&self.images[peer], head.clone()))
                    }
                    _ => None,
                };
                let mut m = Memory::new(img, yp, longest.0, want_slots, from, self.sees());
                if img.offloaded() {
                    m.team = team.clone();
                    if pieces > 0 && img.stage.layers().start == 0 {
                        m.streams = Some(sweep::Space::new(&mut m.plan, pieces));
                    }
                    let mut k = None;
                    if m.place(room, m.streams.is_some(), false, &mut k).is_err() {
                        return false;
                    }
                }
                if m.plan.here > room {
                    return false;
                }
                let shuttles = self.images.len() == 12 && units::shuttle_peer(self.images.len(), img.rank.index()).is_some();
                let rail_bytes = if self.images.len() > 4 { RAIL } else { 0 };
                let Ok(block) = model::block_bytes_for(m.plan.here, rail_bytes, shuttles, img.rank.index(), self.images.len(), m.plan.letter) else {
                    return false;
                };
                if block.checked_add(graphs).is_none_or(|need| need > room) {
                    return false;
                }
            }
            true
        };
        let with_capacity = |err: String| -> String {
            let max_slots = (1..slots).rev().find(|&s| fits_without_assist(s)).unwrap_or(0);
            let note = match max_slots {
                0 => format!("no chats fit at {} tokens", longest.0),
                1 => format!("at most 1 chat fits at {} tokens", longest.0),
                n => format!("at most {n} chats fit at {} tokens", longest.0),
            };
            format!("{err}; {note}")
        };
        let mut parts = Vec::new();
        let mut keepers = vec![None; self.images.len() / 4];
        let team = self.processor.then(|| Arc::new(Team::new(self.images.len())));
        // Decide paired reads once for all eight cards from board P's planned needs.
        let (paired, loan_note) = if candidate {
            self.paired_decision(room, longest.0, slots, &team)
        } else {
            (false, None)
        };
        let mut planned = prebuilt.into_iter().flatten();
        for img in &self.images {
            let mut m = if let Some(m) = planned.next() {
                m
            } else {
                let from = match img.stage {
                    Stage::P if img.planes() => Some(Partner::Questions(&self.images[img.rank.index() % 4], 13, 8)),
                    Stage::Last if paired => Some(Partner::Paired(&self.images[img.rank.index() % 4])),
                    Stage::First if pieces > 0 => {
                        let peer = img.rank.index() + 4;
                        let head = self.panel_heads.get(peer).ok_or("missing layer 20 pack head")?;
                        Some(Partner::Prefix(&self.images[peer], head.clone()))
                    }
                    _ => None,
                };
                Memory::new(img, yp, longest.0, slots, from, self.sees())
            };
            if img.offloaded() {
                m.team = team.clone();
                if pieces > 0 && img.stage.layers().start == 0 {
                    m.streams = Some(sweep::Space::new(&mut m.plan, pieces));
                }
                let loans = (paired && img.stage == Stage::Last).then(|| sweep::reserve(&mut m));
                let initial = m.place(room, m.streams.is_some(), paired, &mut keepers[img.rank.index() / 4]).map_err(with_capacity)?;
                if let Some(directories) = loans {
                    sweep::borrow(&mut m, directories, &initial[sweep::PARTNER]);
                }
            }
            if m.plan.here > room {
                return Err(with_capacity(format!(
                    "rank {} needs {} bytes for {slots} chats at {} tokens, have {room}, short by {} bytes",
                    img.rank.index(),
                    m.plan.here,
                    longest.0,
                    m.plan.here - room
                )));
            }
            let experts = if img.offloaded() {
                let head = self.panel_heads.get(img.rank.index()).ok_or("missing checked expert pack head")?;
                Experts::Waiting(head.clone())
            } else {
                Experts::Resident
            };
            parts.push(Share::new(m, slots, &self.host, self.eyes.clone(), experts));
        }
        let keepers: Vec<_> = keepers.into_iter().flatten().collect();
        for (keeper, board) in keepers.iter().zip(parts.chunks(4)) {
            // One account for four cards: a place in which one of them works is empty on all.
            let all = |rows| board.iter().flat_map(|part| part.works_in(rows)).collect::<BTreeSet<_>>().into_iter().collect();
            keeper.short(SHORT.map(|rows| (rows, all(rows))).into())?;
        }
        parts.last_mut().expect("a pack has cards").keepers = keepers;
        model::check_room(&parts, room).map_err(with_capacity)?;
        let batching = if two_assist { batching.lending_two(true) } else { batching };
        if exl3_two {
            // Grow `m.temp` toward `EXL3_FULL_TEMP` (24,552 slots) per board only from card
            // memory left after counting mapped rails and recorded CUDA graphs (`model::card_bytes`).
            // If full 24,552 slots do not fit, take the largest 64-slot multiple that fits instead
            // of dropping all the way back to the default scratch, and log the shortfall.
            let cards = parts.len();
            let slots_of = |bytes: u64| {
                let avail = bytes.saturating_sub(524_288) / 21_760;
                if avail >= 24_552 { 24_552 } else { (avail & !63).clamp(8_448, 24_552) }
            };
            let set_temp = |board: &mut [Share], old: &[(u64, u64)], target: Option<u64>| {
                for (part, &(temp_bytes, here)) in board.iter_mut().zip(old) {
                    match target {
                        Some(bytes) if bytes > temp_bytes => {
                            part.m.temp.bytes = bytes;
                            part.m.plan.here = part.m.temp.end().next_multiple_of(256);
                        }
                        _ => {
                            part.m.temp.bytes = temp_bytes;
                            part.m.plan.here = here;
                        }
                    }
                }
            };
            let max_short = |board: &[Share], board_idx: usize| -> Option<u64> {
                let mut short = 0u64;
                for (i, part) in board.iter().enumerate() {
                    let need = model::card_bytes(part, board_idx * 4 + i, cards).ok()?;
                    short = short.max(need.saturating_sub(room));
                }
                Some(short)
            };
            for (board_idx, board) in parts.chunks_mut(4).enumerate() {
                let old: Vec<(u64, u64)> = board.iter().map(|p| (p.m.temp.bytes, p.m.plan.here)).collect();
                for part in board.iter() {
                    if part.m.temp.bytes < EXL3_FULL_TEMP {
                        assert!(part.m.plan.here - part.m.temp.end() < 256);
                    }
                }
                set_temp(board, &old, Some(EXL3_FULL_TEMP));
                if max_short(board, board_idx) == Some(0) {
                    continue;
                }
                let short = max_short(board, board_idx).unwrap_or(u64::MAX);
                let base_slots = slots_of(old[0].0);
                let mut lo = base_slots / 64;
                let mut hi = (24_552 / 64) - 1;
                let mut best = lo;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let target = (mid * 64 > base_slots).then(|| 524_288 + (mid * 64) * 21_760);
                    set_temp(board, &old, target);
                    if max_short(board, board_idx) == Some(0) {
                        best = mid;
                        lo = mid + 1;
                    } else if mid == 0 {
                        break;
                    } else {
                        hi = mid - 1;
                    }
                }
                let best_slots = best * 64;
                let target = (best_slots > base_slots).then(|| 524_288 + best_slots * 21_760);
                set_temp(board, &old, target);
                eprintln!(
                    "1214 exl3 scratch on board {board_idx}: {best_slots} of 24552 slots (room {room}, short by {short} bytes)"
                );
            }
        }
        parts.iter().try_for_each(Share::audit_shapes)?;
        model::check_room(&parts, room)?;
        if let Some(note) = loan_note {
            eprintln!("{note}");
        }
        Ok(Fit {
            parts,
            batching: batching.paired(paired),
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
    fn new(lay: &mut Lay, stage: Stage, layers: &std::ops::Range<usize>, cap: u64) -> Self {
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

    fn new(lay: &mut Lay, layers: &std::ops::Range<usize>, n: u64, kinds: u64, mirror: u64) -> Self {
        Self {
            streams: Streams::Whole,
            wide: lay.take((n * 4 * 5120 * 4).max(mirror)),
            pre: lay.take(n * 4 * 4),
            chosen: lay.take(n * 512 * 4),
            blocks: lay.take(if layers.end > 20 { n * 2048 * 4 } else { 0 }),
            taps: std::array::from_fn(|_| lay.take(if layers.end == 40 { n * 5120 * 2 } else { 0 })),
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

/// Contiguous 20-row (4 chats x 5 guesses) drafter buffers on board P for layer-by-layer and batched multi-chat drafting.
#[derive(Clone, Copy)]
pub(crate) struct MultiDraft {
    pub mail: [Spot; 4],
    pub told: Spot,
    pub nothing: Spot,
    pub wide: Spot,
    pub pre: Spot,
    pub mix: Spot,
    pub hidden: Spot,
    pub result: Spot,
    pub sums: Spot,
    pub middle: Spot,
    pub routes: Spot,
    pub logits: Spot,
    pub probs: Spot,
    pub perm: Spot,
    pub ids: Spot,
    pub off: Spot,
    pub flat: Spot,
    pub woven: Spot,
    pub places: [Spot; 4],
}

impl MultiDraft {
    fn new(l: &mut Lay, four: &impl Fn(Spot) -> [Spot; 4], begin: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        let mut init = |bytes: u64, byte: u8| {
            let spot = l.take(bytes);
            begin.push((spot, vec![byte; bytes as usize]));
            spot
        };
        let mail = four(init(3_276_800, 0x7f));
        let told = init(200 * 256, 0);
        let nothing = init(20 * 5120 * 2, 0);
        let woven = init(3 * 640 * 8 * 8 * 2, 0);
        Self {
            mail,
            told,
            nothing,
            wide: l.take(20 * 4 * 5120 * 4),
            pre: l.take(20 * 4 * 4),
            mix: l.take(20 * 20 * 4),
            hidden: l.take(20 * 5120 * 2),
            result: l.take(20 * 5120 * 2),
            sums: l.take(20 * 80 * 32 * 4),
            middle: l.take(4 * 20 * 1152 * 2),
            routes: l.take(4 * 20 * 5120 * 2),
            logits: l.take(20 * 128 * 4),
            probs: l.take(4 * 16 * 4),
            perm: l.take(4 * 16 * 4),
            ids: l.take(4 * 16 * 4),
            off: l.take(4 * 16 * 4),
            flat: l.take(20 * 5120 * 4),
            woven,
            places: std::array::from_fn(|_| l.take(20480)),
        }
    }

    fn kept(&self) -> impl Iterator<Item = Spot> {
        self.mail.into_iter().chain([self.told, self.nothing, self.woven])
    }
}

/// Buffers for multi-chat writing rounds of up to 4 chats and 8 rows on resident fast packs (12-card and 8-card EXL3).
pub(crate) struct Multi {
    pub split: [Spot; 4],
    pub settle: [Spot; 4],
    pub gather: Option<[Spot; 4]>,
    pub draft: Option<MultiDraft>,
    pub told: Spot,
    pub nothing: Spot,
    pub same: Spot,
    pub sums: Spot,
    pub ids: Spot,
    pub weights: Spot,
    pub middle: Spot,
    pub routes: Spot,
    pub scores: Spot,
    pub jobs: Spot,
    /// `[8][16][640]` FP32 scoreboard (`0xffffffff`), `[8][2][4]` clear counters (`0`), `[512]` half zeros for `eight_mixed`.
    pub attn_scores: Spot,
    pub attn_taken: Spot,
    pub zero: Spot,
    /// `[12][8192]` half attention output, `[12][8192]` query, `[12][512]` window (12 rows covers wide-single's second 6-row slice at off=6), and `[82048]` woven buffers isolated from `Order::Read`.
    pub seen: Spot,
    pub q: Spot,
    pub window: Spot,
    pub woven: Spot,
    /// Per-chat `[meta(32), dice(16)]` for chats 1..4 (`chat 0` uses `Memory::head`).
    pub extra_heads: [Spot; 3],
    pub extra_next: [Spot; 3],
    pub extra_noise: [Spot; 3],
    /// Per-chat `[non-indexed, indexed]` LatentClock buffers for chats 0..4.
    pub clocks: [[Spot; 2]; 4],
}

impl Multi {
    fn new(l: &mut Lay, four: impl Fn(Spot) -> [Spot; 4], stage: Stage, begin: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        let mut first = |bytes: u64, fill: &dyn Fn(u64) -> u8| {
            let spot = l.take(bytes);
            begin.push((spot, (0..bytes).map(fill).collect()));
            spot
        };
        let empty = 0x7f;
        let split = four(first(8 * 1792 * 2, &|_| empty));
        let settle = four(first(655360, &|_| empty));
        let gather = (stage.layers().start == 0).then(|| four(first(819456, &|at| if at < 256 { 0 } else { empty })));
        let told = first(80 * 256, &|_| 0);
        let nothing = first(8 * 5120 * 2, &|_| 0);
        let one = 1f32.to_le_bytes();
        let same = first(8 * 20 * 4, &|at| if at % 80 >= 16 && (at % 80 - 16) / 4 % 5 == 0 { one[at as usize % 4] } else { 0 });
        let attn_scores = first(8 * 16 * 640 * 4, &|_| 0xff);
        let attn_taken = first(8 * 2 * 4 * 4, &|_| 0);
        let zero = first(512 * 2, &|_| 0);
        let seen = first(12 * 8192 * 2, &|_| 0);
        let q = first(12 * 8192 * 2, &|_| 0);
        let window = first(12 * 512 * 2, &|_| 0);
        let woven = first(8 * 5120 * 2 + 128, &|_| 0);
        let draft = (stage.layers().end == 40).then(|| MultiDraft::new(l, &four, begin));
        Self {
            split,
            settle,
            gather,
            draft,
            told,
            nothing,
            same,
            sums: l.take(8 * 80 * 32 * 4),
            ids: l.take(48 * 4),
            weights: l.take(48 * 4),
            middle: l.take(56 * 1152 * 2),
            routes: l.take(48 * 5120 * 2),
            scores: l.take(5 * 8 * 384 * 4),
            jobs: l.take(49 * 16),
            attn_scores,
            attn_taken,
            zero,
            seen,
            q,
            window,
            woven,
            extra_heads: std::array::from_fn(|_| l.take(48)),
            extra_next: std::array::from_fn(|_| l.take(32)),
            extra_noise: std::array::from_fn(|_| l.take(20)),
            clocks: std::array::from_fn(|_| [l.take(2048), l.take(2048)]),
        }
    }

    pub(crate) fn clock(&self, chat: usize, indexed: bool) -> [Spot; 3] {
        let one = self.clocks[chat][usize::from(indexed)];
        [one.part(0, 48), one.part(256, 6), one.part(512, 1536)]
    }

    fn kept(&self) -> impl Iterator<Item = Spot> {
        let boards = [self.split, self.settle].into_iter().chain(self.gather);
        let draft = self.draft.iter().flat_map(MultiDraft::kept);
        boards.flatten().chain([self.told]).chain(self.extra_heads).chain(draft)
    }
}

/// What a round of up to six rows has of its own on a card of a pack with planes: kernels/{attention/latent_*,experts/six*,links/six.cu}.
pub(crate) struct Fast {
    /// Multi-chat 8-row round buffers (12-card and 8-card resident EXL3 fast packs).
    pub multi: Option<Multi>,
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
    fn new(l: &mut Lay, four: impl Fn(Spot) -> [Spot; 4], stage: Stage, cap: u32, with_multi: bool, begin: &mut Vec<(Spot, Vec<u8>)>) -> Self {
        let mut first = |bytes: u64, fill: &dyn Fn(u64) -> u8| {
            let spot = l.take(bytes);
            begin.push((spot, (0..bytes).map(fill).collect()));
            spot
        };
        let empty = 0x7f; // two halves of it are the word that no sum can be
        let split = four(first(21504, &|_| empty));
        let asks = first(16, &|_| 0);
        // Single-chat (`search_four`, 12 * pitch + 196,704 B mail) and multi-chat (`search_eight`,
        // 16 * pitch + 262,272 B mail) share this area because they never run at the same time on a
        // board and every search returns all boxes to 0xff and all mail bytes to 0 before leaving.
        let boxes = (if with_multi { 16 } else { 12 }) * u64::from(cap).next_multiple_of(512);
        let mail = if with_multi { 262400 } else { 196864 };
        let search = four(first(boxes + mail, &|at| if at < boxes { 0xff } else { 0 }));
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
        let multi = with_multi.then(|| Multi::new(l, &four, stage, begin));
        Self {
            multi,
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
        let multi = self.multi.iter().flat_map(Multi::kept);
        boards.flatten().chain([self.told, self.work]).chain(guesses).chain(few).chain(multi)
    }
}

/// Five rows for the drafter as a letter brings them: where they stand, in the numbers of `Memory::meta`, and their words.
#[derive(Clone, Copy)]
pub(crate) struct Five {
    pub meta: Spot,
    pub words: Spot,
}

/// Resident native (`words.rs`) + four-part EXL3 (`exl3-8r-v3`) spans of one layer on this card.
#[derive(Clone, Copy)]
pub(crate) struct Exl3Layer {
    pub native_count: i32,
    pub held: i32,
    pub words: i32,
    pub native_local: Spot,
    pub native_cache: Spot,
    pub local: Spot,
    pub blocks: Spot,
    pub bits: Spot,
    pub off: Spot,
    pub scales: Spot,
    pub tr: Spot,
}

impl Exl3Layer {
    fn slice(base: Spot, range: std::ops::Range<usize>) -> Spot {
        base.part(range.start as u64, (range.end - range.start) as u64)
    }

    fn new(spec: pack::deepseek::LayerExl3, native: Spot, exl3: Spot) -> Self {
        let ns = pack::deepseek::exl3::NativeSpans::new(spec.native).expect("checked native spans");
        let bs = pack::deepseek::exl3::BankSpans::new(spec.held, spec.tr_words).expect("checked EXL3 spans");
        Self {
            native_count: i32::try_from(spec.native).expect("native count fits i32"),
            held: i32::try_from(spec.held).expect("EXL3 held fits i32"),
            words: i32::try_from(spec.tr_words).expect("EXL3 words fits i32"),
            native_local: Self::slice(native, ns.local),
            native_cache: Self::slice(native, ns.cache),
            local: Self::slice(exl3, bs.local),
            blocks: Self::slice(exl3, bs.blocks),
            bits: Self::slice(exl3, bs.bits),
            off: Self::slice(exl3, bs.off),
            scales: Self::slice(exl3, bs.scales),
            tr: Self::slice(exl3, bs.tr),
        }
    }
}

pub(crate) struct Memory {
    pub team: Option<Arc<Team>>,
    // One exchange per board. Only its first rank posts requests.
    pub processor_mail: Option<Spot>,
    // Words 20..32 of the board mailbox are visible to all four ranks.
    pub prices: Option<Spot>,
    /// The same mailbox on all four cards: a round's rows and sums go by each card's own quarter of the columns.
    pub quarters: Option<Spot>,
    pub panels: Option<Spot>,
    pub bank: Option<Bank>,
    pub streams: Option<sweep::Space>,
    pub pool: Option<Pool>,
    pub caches: BTreeMap<usize, Cache>,
    /// Resident mixed native + four-part EXL3 layers on an eight-card EXL3 pack.
    pub exl3: BTreeMap<usize, Exl3Layer>,
    /// Target-layer byte scales in the rank `.hpk` packed to 3.2-bit `u64` words on load (12-card fast packs).
    pub scale_packs: Vec<ScalePack>,
    /// Where the host says which experts are on the cards.
    pub hand: Option<Hand>,
    pub preload: Vec<model::Step>,
    /// Only where the pack has planes.
    pub fast: Option<Fast>,
    /// Of `desk::Order::Guess`, on board P: the last of the words that are being checked, and four places to fill.
    pub onward: Option<Five>,
    pub plan: Plan,
    pub rank: Rank,
    pub stage: Stage,
    pub layers: std::ops::Range<usize>,
    pub yp: usize,
    pub cap: u32,
    pub borrow: Option<crate::borrow::Borrow>,
    pub sight: Option<Sight>,
    /// On the first board, where the pack has its pictures.
    pub tower: Option<Tower>,
    pub assist: Option<assist::Space>,
    pub slots: Vec<Slot>,
    pub front: Front,
    pub away: Away,
    /// The drafter's experts by layer, where a card has not all of them.
    pub guessers: Vec<Guessers>,
    /// What of the host's memory no other card reads.
    pub alone: Option<Spot>,
    /// What of the host's memory is shared with just one partner rank (X's layers 9..20 for paired reads).
    pub partner_host: Option<(Spot, usize)>,
    pub read: Live,
    pub write: Live,
    /// The first numbers of a letter in one piece: `meta`, then `dice`.
    pub head: Spot,
    pub meta: Spot,
    /// How the chat's words are drawn: the key in two halves, then the bits of the temperature and of a row's part of a full round.
    pub dice: Spot,
    /// Right behind `head`: the round's number for the processor (kernels/common/mailbox.cuh).
    pub turn: Spot,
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

pub(crate) enum Partner<'a> {
    Questions(&'a Image, usize, isize),
    Paired(&'a Image),
    Layer20(&'a Image),
    Prefix(&'a Image, Arc<Head>),
}

impl Memory {
    /// The Y/P stage boundary (`28` by default, `29` on a `14 / 29 / 40` pack).
    pub(crate) fn yp_cut(&self) -> usize {
        self.yp
    }

    pub(crate) fn chat_head(&self, chat: usize) -> Spot {
        if chat == 0 { self.head } else { self.fast.as_ref().and_then(|f| f.multi.as_ref()).expect("multi buffers").extra_heads[chat - 1] }
    }
    pub(crate) fn chat_meta(&self, chat: usize) -> Spot {
        self.chat_head(chat).part(0, 32)
    }
    pub(crate) fn chat_dice(&self, chat: usize) -> Spot {
        self.chat_head(chat).part(32, 16)
    }
    pub(crate) fn chat_next(&self, chat: usize) -> Spot {
        if chat == 0 { self.next } else { self.fast.as_ref().and_then(|f| f.multi.as_ref()).expect("multi buffers").extra_next[chat - 1] }
    }
    pub(crate) fn chat_noise(&self, chat: usize) -> Spot {
        if chat == 0 { self.noise } else { self.fast.as_ref().and_then(|f| f.multi.as_ref()).expect("multi buffers").extra_noise[chat - 1] }
    }
    pub(crate) fn chat_report(&self, chat: usize) -> Spot {
        self.plan.answer.part(chat as u64 * 56, 56)
    }

    pub(crate) fn new(image: &Image, yp: usize, cap: u32, slots: u8, from: Option<Partner<'_>>, pictures: bool) -> Self {
        let two_assist = matches!(from, Some(Partner::Layer20(_) | Partner::Questions(_, 19, 4)));
        let stage = image.stage;
        let layers = image.layers.clone();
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
        let with_multi = has_multi(image);
        let fast = image.planes().then(|| Fast::new(&mut l, four, stage, cap, with_multi, &mut fixed));
        let shared = (pictures && stage.layers().start == 0).then(|| tower::Shared::new(&mut l, four));
        let (front, away) = (Front::of(image), away(image));
        let weight = l.take(image.bytes() as u64 - away.bytes());
        let place = |s: &std::ops::Range<usize>| match front.table {
            Some(table) if s.end as u64 <= table.bytes => table.part(s.start as u64, s.len() as u64),
            _ => {
                let there = away.place(&(s.start as u64..s.end as u64));
                weight.part(there.start, there.end - there.start)
            }
        };
        let guessers = if image.offloaded() && image.spans.contains_key("40.up") { (0..3).map(|k| (k, &image.spans[&format!("{}.six.open", 40 + k)])).map(|(k, open)| Guessers::new(k, open, place(open))).collect() } else { vec![] };
        let mut weights: BTreeMap<_, _> = image.spans.iter().map(|(k, s)| (k.clone(), place(s))).collect();
        let mut kept = boxes.to_vec();
        let mut scale_packs = Vec::new();
        if packs_scales(image) {
            let up_codes = 384 * PLANES[0];
            let down_codes = 384 * PLANES[2];
            for i in layers.clone() {
                let up = &image.spans[&format!("{i}.up")];
                let down = &image.spans[&format!("{i}.down")];
                let up_spot = l.take(384 * PLANES[1] as u64);
                let down_spot = l.take(384 * PLANES[3] as u64);
                weights.insert(format!("{i}.up_scale"), up_spot);
                weights.insert(format!("{i}.down_scale"), down_spot);
                kept.extend([up_spot, down_spot]);
                scale_packs.push(ScalePack { raw_offset: up.start + up_codes, raw_bytes: up.end - (up.start + up_codes), half: 0, spot: up_spot });
                scale_packs.push(ScalePack { raw_offset: down.start + down_codes, raw_bytes: down.end - (down.start + down_codes), half: 1, spot: down_spot });
            }
        }
        for (i, lines) in &image.banks {
            let data: Vec<u8> = lines.iter().flat_map(|line| line.words()).flat_map(u32::to_le_bytes).collect();
            let spot = l.take(data.len() as u64);
            weights.insert(format!("{i}.lines"), spot);
            fixed.push((spot, data));
        }
        kept.extend(front.table);
        let mirror = if matches!(from, Some(Partner::Prefix(..))) { 356 * u64::from(cap) } else { 0 };
        let borrow = from.map(|partner| match partner {
            Partner::Questions(x, layers, offset) => crate::borrow::Borrow::plan(x, layers, offset, &mut l, &mut weights, &mut kept),
            Partner::Paired(x) => crate::borrow::Borrow::paired(x, 4, &mut l, &mut weights, &mut kept),
            Partner::Layer20(p) => crate::borrow::Borrow::layer20_mix(p, -4, &mut l, &mut weights, &mut kept),
            Partner::Prefix(p, head) => crate::borrow::Borrow::prefix(p, head, &mut l, &mut weights, &mut kept),
        });
        kept.extend(mails);
        kept.extend(fast.iter().flat_map(Fast::kept));
        let mut slots: Vec<_> = (0..slots).map(|_| Slot::new(&mut l, stage, &layers, u64::from(cap))).collect();
        for s in &slots {
            kept.extend([s.history, s.saved]);
            kept.extend(s.cache.values().copied());
        }
        let read = Live::new(&mut l, &layers, PASS, if pictures { PASS } else { 0 }, mirror);
        let mut write = Live::new(&mut l, &layers, if with_multi { 8 } else { 6 }, 0, 0);
        if with_multi && write.chosen.bytes > 0 {
            // Wide-single (7..8 rows of one chat) runs LatentMixed on slice 1 at off=6 (6 + 6 = 12 rows).
            write.chosen = l.take(12 * 512 * 4);
        }
        kept.extend([read.wide, read.pre, read.chosen, read.blocks, read.kinds, write.wide, write.pre, write.chosen, write.blocks]);
        kept.extend(read.taps);
        if (image.planes() && !image.offloaded() && image.rank.count() == 12) || two_assist {
            // Every card maps the same extent, including Y which does not
            // issue shuttles. The stage and receipt offsets stay unchanged.
            kept.push(Spot { on: On::Host, at: SHUTTLES, bytes: assist::HOST });
        }
        let assist = ((image.planes() && matches!(stage, Stage::X | Stage::P))
            || (two_assist && matches!(stage, Stage::First | Stage::Last)))
            .then(|| assist::Space::new(stage, cap, read, &mut slots, &mut l, &mut kept));
        let all = l.take(48 + 4);
        let (head, turn) = (all.part(0, 48), all.part(48, 4));
        let (meta, dice) = (head.part(0, 32), head.part(32, 16));
        let ids = l.take(PASS * 4);
        let features = std::array::from_fn(|_| l.take(if stage.layers().start == 0 { PASS * FEATURES } else { 0 }));
        // Unstaged teams return the local status with the fourteen report words.
        // Resident fast packs (12-card and 8-card EXL3) reserve 4 x 56 B so multi-chat rounds return one report per chat.
        let answer = l.take((if with_multi { 4 } else { 1 }) * 14 * 4 + u64::from(stage == Stage::Only) * 16);
        kept.extend([all, ids, answer, features[0], features[1]]);
        let onward = (stage == Stage::P && fast.is_some()).then(|| Five { meta: l.take(32), words: l.take(20) });
        kept.extend(onward.iter().flat_map(|five| [five.meta, five.words]));
        let next = l.take(32);
        let noise = l.take(20);
        let confidence = l.take(20);
        let mix = l.take(PASS * 20 * 4);
        let hidden = l.take(STRIDE);
        if fast.is_some() {
            // The six-row (and eight-row) programs read padded rows. Trailing 128 B cover woven row offsets in spark_sift.
            let pad = hidden.part(0, if with_multi { 8 * 5120 * 2 + 128 } else { 6 * 5120 * 2 });
            fixed.push((pad, vec![0; pad.bytes as usize]));
        }
        let result = l.take(STRIDE);
        let low = l.take(PASS * 1280 * 2);
        let q = l.take(PASS * 8192 * 2);
        let window = l.take(PASS * 512 * 2);
        let route = std::array::from_fn(|_| l.take((PASS * 6 + 1) * 4));
        for edge in 0..rank.count() / 4 - 1 {
            for bank in 0..4 {
                if rank.index() / 4 == edge || rank.index() / 4 == edge + 1 {
                    kept.push(Self::rail(rank, edge, bank));
                }
            }
            for mailbox in Mailbox::ALL {
                kept.push(Self::mail(rank, edge, mailbox, with_multi));
            }
        }
        let sight = pictures.then(|| Sight::new(layers.clone(), &mut l, &mut weights, &mut kept));
        let tower = shared.map(|shared| Tower::new(shared, &mut l, &mut kept));
        // The Engram's vectors on the first board; with planes a read's six routes a row, before they are added.
        // Laid last so `fit` can grow it in place to `EXL3_FULL_TEMP` when card memory allows.
        let grouped = image.offloaded() && stage == Stage::Last && borrow.is_some();
        let temp = PASS * 4 * if stage.layers().start == 0 || grouped { 25600 } else { 10240 };
        let temp = l.take(if image.planes() { temp.max(6 * STRIDE) } else { temp });
        kept.retain(|s| s.bytes != 0);
        let plan = Plan {
            here: l.used(),
            weights: weight,
            fixed,
            kept,
            letter: 128 + u64::from(with_multi) * 144 + ids.bytes + features[0].bytes + features[1].bytes + u64::from(assist.is_some()) * 96 + read.kinds.bytes.next_multiple_of(16) + tower.as_ref().map_or(0, Tower::letter).next_multiple_of(16),
            answer,
        };
        let exl3: BTreeMap<_, _> = image
            .exl3
            .iter()
            .map(|(&i, &spec)| {
                let native = weights[&format!("{i}.native")];
                let bank = weights[&format!("{i}.exl3")];
                (i, Exl3Layer::new(spec, native, bank))
            })
            .collect();
        Self {
            panels: None,
            team: None,
            processor_mail: None,
            prices: None,
            quarters: None,
            bank: None,
            streams: None,
            pool: None,
            caches: BTreeMap::new(),
            exl3,
            scale_packs,
            hand: None,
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
            layers,
            yp,
            cap,
            slots,
            front,
            away,
            guessers,
            alone: None,
            partner_host: None,
            read,
            write,
            head,
            turn,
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

    pub(crate) fn reads_engram(&self) -> bool {
        self.features.iter().any(|s| s.bytes != 0)
    }

    fn overhead(&self) -> (Spot, Spot, Option<Spot>, u64, u64, u64) {
        let rank = self.rank.index();
        let layers = self.layers.clone();
        let width = LAYER as u64;
        let bytes = layers.len() as u64 * width;
        let single = self.stage == Stage::Only;
        let all = Spot { on: On::Host, at: self.front.bytes, bytes: ROUTED as u64 };
        let mine = all.part(rank as u64 * bytes, bytes);
        let exchange = self.team.as_ref().map(|_| Spot {
            on: On::Host, at: all.end(), bytes: if single { BYTES } else { 2 * BYTES },
        });
        let partner = if self.stage == Stage::Last && self.borrow.is_some() { sweep::PARTNER.len() as u64 * width } else { 0 };
        let extent = exchange.map_or(all.end(), |s| s.end()) - (all.bytes - mine.bytes) + partner;
        // What the driver takes for itself: one device address per 4 KiB host page (rounded to a
        // 64 MiB slab on multi-board), plus the unified recorded-round reserve (`model::graph_bytes`,
        // MEASURED 1 Jan 2027, `answers/graph-mem2.txt`).
        const SLAB: u64 = 64 << 20;
        let host_maps = extent.div_ceil(4096) * 8;
        let maps = if single { host_maps } else { host_maps.next_multiple_of(SLAB) }
            + model::graph_bytes(2 * usize::try_from(self.cap.min(6)).unwrap() * self.slots.len());
        // runner::rails::extent adds one packet and four Engram rooms on each board that reads Engram tables.
        let tables = if self.reads_engram() { 4 * (PASS * FEATURES).next_multiple_of(256) } else { 0 };
        let start = self.plan.here.next_multiple_of(256);
        let runner = if single { 0 } else { BANK + tables };
        let base = start + runner + maps;
        (all, mine, exchange, maps, start, base)
    }

    fn needed(&self, grouped: bool) -> u64 {
        let count = self.stage.layers().len() as u64;
        self.overhead().5 + if grouped { Bank::minimum(count) } else { Pool::head(count) + QUARTER as u64 }
    }

    /// Divide the remaining quarters across layers. Each cache has
    /// complete quarters. A miss reads the same planes at their original address.
    /// Returns each local layer's initial range of places in `Pool::own`.
    fn place(&mut self, room: u64, grouped: bool, paired: bool, keeper: &mut Option<Arc<Keeper>>) -> Result<Vec<std::ops::Range<u64>>, String> {
        let rank = self.rank.index();
        let layers = self.stage.layers();
        let width = LAYER as u64;
        let bytes = layers.len() as u64 * width;
        let count = layers.len() as u64;
        let (all, mine, exchange, maps, start, base) = self.overhead();
        // No card has addresses for another one's experts, except board X's layers 9..20 shared with its partner on board P.
        if paired && self.stage == Stage::First {
            let split = sweep::PARTNER.start as u64 * width;
            self.alone = Some(mine.part(0, split));
            self.partner_host = Some((mine.from(split), rank + 4));
        } else {
            self.alone = Some(mine);
            self.partner_host = None;
        }
        let bank = grouped.then(|| Bank::reserve(start, room.saturating_sub(base), count));
        let next = bank.map_or(start, Bank::end);
        let fixed = base + (next - start);
        let unit = QUARTER as u64;
        let head = Pool::head(count);
        // All grouped layers use the same bank, and each needs at least one resident slot. Without a bank one is enough for all:
        // the programs that read experts from the host's memory know them by their directory.
        let needed = fixed + head + if bank.is_some() { count * unit } else { unit };
        if room < needed {
            return Err(format!(
                "rank {rank} needs {needed} bytes for {} chats at {} tokens, short by {} bytes",
                self.slots.len(), self.cap, needed - room
            ));
        }
        let total = ((room - fixed - head) / unit).min(384 * count);
        let hot = total * unit;
        self.panels = Some(mine);
        self.bank = bank;
        let loans = self.loans();
        if let Some(bank) = bank {
            bank.begin(&mut self.plan);
        }
        // The host's block has one end for all cards, whatever each of them comes to.
        self.plan.kept.extend([mine, all.from(all.bytes)]);
        self.plan.kept.extend(exchange);
        self.prices = exchange.map(|area| area.part(rank as u64 / 4 * BYTES + 20 * 4, 12 * 4));
        self.quarters = exchange.map(|area| area.part(rank as u64 / 4 * BYTES, BYTES));
        self.processor_mail = self.quarters.filter(|_| rank % 4 == 0);
        self.plan.here = next;
        const FEW: &str = "too few places for the layers that read in groups";
        // The processor computes what a round misses, and beside the rounds the host brings what the chat uses.
        let kept = self.team.is_some();
        let least: Vec<_> = layers.clone().map(|i| least(bank, layers.clone(), i).unwrap_or(0) as u16).collect();
        let here = if kept {
            keeper::first(layers.clone(), &least, total).ok_or(FEW)?
        } else {
            let places = places(bank, layers.clone(), total).ok_or(FEW)?;
            layers.clone().map(|i| most_used(i, places[i])).collect()
        };
        // Only the host can empty places in time for a prompt.
        let keys = self.keys();
        let (pool, places) = Pool::new(layers.clone(), total, if kept { &loans } else { &[] }, if kept { &keys } else { &[] }, &mut self.plan);
        self.pool = Some(pool);
        let mut before = u64::from(places.own.start);
        let [lent, beyond] = [places.lent.len(), places.keys.len()];
        if kept {
            let keeper = keeper.get_or_insert_with(|| Arc::new(Keeper::new(rank / 4, layers.clone(), &here, places.clone(), least, self.slots.len())));
            if keeper.places != places {
                return Err(format!("rank {rank} has {places:?} for experts where the others have {:?}", keeper.places));
            }
            self.hand = Some(Hand::new(keeper.clone(), rank % 4, pool, mine, bank));
            self.plan.letter += [pool.directory(), pool.history(), pool.shares()].map(|part| part.bytes + 16).iter().sum::<u64>();
        }
        let mut initial = Vec::with_capacity(here.len());
        for (n, i) in layers.enumerate() {
            let panel = mine.part(n as u64 * width, width);
            self.caches.insert(i, Cache::make(i, pool, (before, &here[n]), panel, bank, &mut self.plan, &mut self.preload));
            let end = before + here[n].len() as u64;
            initial.push(before..end);
            before = end;
            let down = 384 * (PLANES[0] + PLANES[1]) as u64;
            self.weights.insert(format!("{i}.up"), panel.part(0, down));
            self.weights.insert(format!("{i}.down"), panel.from(down));
        }
        if rank.is_multiple_of(4) {
            let cold = bytes - hot;
            // PLI-Host, docs/v100/sources/pcie. One complete read of
            // the four ranks' missing quarters on one board by itself.
            let ms = (cold * 4).div_ceil(26_500_000);
            eprintln!(
                "1214 ranks {rank}..={} each use {fixed} fixed bytes including {maps} for the driver, \
                 {} bytes for what a group misses, {hot} bytes cached in {total} places, {lent} more while no prompt is read and {beyond} while the chats are short, {} bytes for directories, \
                 {cold} bytes over PCIe on demand, {bytes} bytes pinned. ESTIMATE {ms} ms for one full transfer \
                 on this board alone at 26.5 GB/s",
                rank + 3, next - start, count * DIRECTORY,
            );
            let range = self.layers.clone();
            let places: Vec<_> = here.iter().map(Vec::len).collect();
            eprintln!("1214 places by layer {}..={} {places:?}{}", range.start, range.end - 1, if kept { ", and the host changes them while a chat writes" } else { "" });
        }
        Ok(initial)
    }

    /// What only prompts work in. No round touches it (`Share::audit_shapes`), so it may hold experts between two prompts. Of an array that rounds use for their six rows
    /// the first eight rows are left out.
    fn loans(&self) -> Vec<Spot> {
        let rows = |array: Spot| array.from(array.bytes / PASS * 8);
        let read = &self.read;
        let mut loans = vec![read.wide, read.pre, read.chosen, read.blocks];
        loans.extend(read.taps);
        if self.stage.layers().start == 0 {
            loans.extend(self.features.map(rows));
        }
        loans.extend([self.hidden, self.result, self.low, self.q, self.window].map(rows));
        loans.push(self.temp.from(4 << 20));
        loans.extend(self.route);
        loans.extend(self.streams.iter().map(sweep::Space::works));
        loans.extend(self.bank.map(|bank| bank.pool));
        loans.retain(|array| array.bytes > 0);
        loans.sort_by_key(|array| array.at);
        // Between two of them lies at most what their alignment asks for.
        let mut joined: Vec<Spot> = vec![];
        for array in loans {
            match joined.last_mut() {
                Some(last) if array.at <= last.end() + 255 => last.bytes = last.end().max(array.end()) - last.at,
                _ => joined.push(array),
            }
        }
        joined
    }

    /// Where the chats have their keys: layer 20 a row for each word, those before it one for two.
    fn keys(&self) -> Vec<Keys> {
        let own = self.stage.layers();
        let words = |layer| if layer == 20 { 1 } else { 2 };
        let of = |(slot, chat): (usize, &Slot)| {
            chat.cache.iter().filter(|&(&layer, _)| own.contains(&layer))
                .map(move |(&layer, &array)| Keys { slot, array, words: words(layer) })
                .collect::<Vec<_>>()
        };
        self.slots.iter().enumerate().flat_map(of).collect()
    }

    pub fn span(&self, k: &str) -> Spot {
        *self.weights.get(k).unwrap_or_else(|| panic!("rank {} of {} has no array {k}", self.rank.index(), self.rank.count()))
    }
    pub fn try_span(&self, k: &str) -> Option<Spot> {
        self.weights.get(k).copied()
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
    pub fn frame(rank: Rank, edge: usize, parity: usize, multi: bool) -> Spot {
        let frame = if multi { FRAME_EIGHT } else { FRAME_SIX };
        Self::rail(rank, edge, 0).from(parity as u64 * frame)
    }
    pub fn mail(rank: Rank, edge: usize, mailbox: Mailbox, multi: bool) -> Spot {
        let lane = (4 * edge + rank.index() % 4) as u64;
        let stride = if multi { MAIL_STRIDE } else { 64 };
        Spot {
            on: On::Host,
            at: RECEIPTS + (Mailbox::ALL.len() as u64 * lane + mailbox.place()) * stride,
            bytes: stride,
        }
    }
}
