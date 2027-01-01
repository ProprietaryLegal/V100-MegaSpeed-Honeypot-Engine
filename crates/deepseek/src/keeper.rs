// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Proprietary Legal Intelligence LLC
//! Which experts have a place on a board's cards, and how that changes while it writes.
//!
//! A board has places for about a third of its experts, and each card has its quarter of an expert in the same place as the three others: one account serves all four.
//! While rounds are written the host keeps it. It sees what every round chose, and brings what is worth more than the least that is there beside the rounds
//! (`Part::carry`). While a prompt is read the cards keep it themselves, for there every missing expert comes by anyway. Behind each part of a prompt the first card
//! says what it has left.
//!
//! ```text
//! an expert   Away --it is worth more than somebody who is here--> Coming --all four cards have it--> Here --another one is to have its place--> Away
//! a place     Here --its expert goes, and nobody in line reads it any more--> Coming --> Here
//! a lent one  Shut --all prompts are through--> Free --> Coming --> Here --a prompt gets its letter--> Shut
//! the account Host --a prompt is in line--> Cards --its last part is through, and the first card has told--> Host
//! ```
//! A chat's keys have room for all the words that it may ever have, and one behind the other they fill that only slowly: until a chat gets there experts lie in it (`Beyond`).
//!
//! An order uses what the directory in its letter names. The first card's thread to come to an order settles what that says, and the others take the same. So no round
//! waits for a copy, and a place is written over only when the last order that could know it is through on all four cards.
//!
//! What a prompt works in is lent to the experts between two prompts (`Places`). With the letter of the next one they are gone from there, and it begins only when no
//! copy to such a place is on its way any more (`Part::clears`). A short prompt comes to the front rows of its arrays only, which is less than a tenth of those places
//! (`Share::works_in`), and the experts in the others stay. Should a longer one come before the host has the account again the cards themselves forget who lies there.

mod rule;
mod stock;

use crate::places::{Bank, Beyond, Places, Pool, partner_table};
use crate::read::sweep::{Group, Loan, PARTNER, Paired};
use crate::processor::service::{Link, Mail, room};
use crate::share::{prompt, reaches};
use desk::{Order, Start};
use model::{Carry, Letter, Spot, Step};
use pack::deepseek::words::LAYER;
use rule::Rule;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use stock::{Move, Stock};
use units::PieceNo;

pub(crate) use rule::first;

pub(crate) const CARDS: usize = 4;
pub(crate) const EXPERTS: usize = 384;
/// A round has six rows at most, and each has six experts in a layer.
const PICKS: usize = 6;

/// The place of an expert, or -1, as the cards are to have it from an order on.
#[derive(Debug, PartialEq)]
enum Directory {
    /// Of these. All others are where they were.
    Moved(Vec<(u16, i32)>),
    /// Of every one.
    Whole(Vec<i32>),
}

/// The cards take so many numbers from anywhere in the letter with one launch (`Kernels::letter`), and a round changes twenty to sixty. The whole directory has 61 KB.
const FEW: usize = 120;

/// What an order's letter says of the experts.
#[derive(Clone, Default)]
pub(crate) struct Told {
    /// None: as the order before it left them.
    directory: Option<Arc<Directory>>,
    /// What each is worth to the chat whose prompt begins, as the cards count it.
    history: Option<Arc<Vec<u32>>>,
    /// How much of what a round misses the cards compute (kernels/experts/host.cuh, tiles).
    shares: Option<[i32; 3]>,
    /// Lent or key places shut by this order, where an expert was or may be on its way to.
    clears: Option<Arc<Vec<u16>>>,
    /// Drain any in-flight carrier copies on the card before a loan opens (even if prompt scratch was already shut).
    drain: bool,
    /// Live partner directories for layers `9..20` when board P opens a paired-read loan.
    loan: Option<Arc<Vec<[i32; EXPERTS]>>>,
    /// What this card is bringing has no place any more.
    void: bool,
    /// The cards have the account, and they are to forget who lies in lent places.
    forgets: bool,
}

/// An order between its first letter and its last end.
struct InLine {
    piece: PieceNo,
    number: u64,
    /// Dispatched through `round::six_layers` (`ExpertsHostSix` + `LinksHostSettle`) on this board.
    six_layers: bool,
    /// `Order::Write`: its `room::log` lane is read and cleared by `Board::hears`, not `Board::end`.
    write: bool,
    told: Told,
    /// Whose letters have been written.
    letters: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Account {
    Host,
    /// `until`: the last order of a prompt so far. `open`: more parts of that chunk come, and between two of them nothing may be taken from under it.
    Cards { until: u64, open: bool },
}

/// Why this board still owns its lent places behind a group that moved on to the next board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Parked {
    /// No group awaits hand-off or key return on the next board.
    None,
    /// An unpaired group's rows wait here until the next board takes them at part 0.
    Handoff,
    /// A paired group's rows and returned keys (layers 9..20, including layer 14 in `m.q`) belong here until the next board finishes its last part.
    Paired,
}

/// What a board's part of a prompt means for its account.
struct Reading {
    slot: usize,
    /// It is the first of its chat's prompt: whether nothing of the chat was there before.
    begins: Option<bool>,
    /// The last part of a chunk.
    closes: bool,
    /// Behind it the rows of a group stay where they are until the next board takes them (and, for a paired group, returns layers 9..20).
    parks: Parked,
    /// Behind it layer 0's missing experts are already on their way for the next group (`Group::follows(19)`).
    head_start: bool,
}

impl Reading {
    fn of(order: &Order, board: usize) -> Option<Self> {
        let (p, first, end, of) = prompt(order, board)?;
        let parks = if end == of && Group::is(p) && matches!(order, Order::Part { work, .. } if board + 1 < work.len()) {
            if of == usize::from(crate::read::sweep::PARTS) { Parked::Paired } else { Parked::Handoff }
        } else {
            Parked::None
        };
        let head_start = end == of && Group::has_head_start(p, of);
        let closes = match Loan::of(order, board) {
            Some(Loan::Open | Loan::Hold) => false,
            Some(Loan::Close) => true,
            None => end == of,
        };
        Some(Self { slot: p.slot.0.into(), begins: p.start.filter(|_| first == 0).map(|start| matches!(start, Start::Empty)), closes, parks, head_start })
    }
}

/// Whether the next board carries a paired group (`of > 20`) returning layers 9..20 (and layer 14 keys) into this board's lent places, and whether this is its last part.
fn paired_return(order: &Order, board: usize) -> Option<bool> {
    (board == 0).then(|| Paired::of(order)?.last.map(|w| w.end == w.of)).flatten()
}

/// Whether this board gives the next one an unpaired group that it has read: in the order in which that one takes it.
fn hands_over(order: &Order, board: usize) -> bool {
    matches!(order, Order::Part { work, .. } if work.get(board + 1).is_some_and(|next| next.as_ref().is_some_and(|next| next.first == 0 && next.of <= 20 && Group::is(&next.chunk))))
}

/// A round in line or just through, and nobody has looked at what it chose yet.
struct Running {
    piece: PieceNo,
    number: u64,
    slot: usize,
    rows: usize,
}

impl Running {
    /// The experts of each row, layer by layer, once all of them are there: the last layer's come more than a millisecond before the round's words do. Also those of rows
    /// whose guess proves wrong. REPLAYED with recorded chats: the account learns from these, too, and all kinds of text are written 1 to 2.5 % faster than without them.
    fn chosen(&self, layers: &Range<usize>, words: Mail) -> Option<Result<Vec<[u16; PICKS]>, String>> {
        let log = &words[room::log(layers, self.piece)];
        let expert = |word: &AtomicU32| room::logged(word.load(Relaxed), self.piece);
        // The first card writes from the first layer to the last, but what it writes may pass each other.
        if log.iter().rev().any(|word| expert(word).is_none()) {
            return None;
        }
        let rows = log.as_chunks::<{ 6 * PICKS }>().0.iter().flat_map(|layer| &layer.as_chunks::<PICKS>().0[..self.rows]);
        let chosen: Vec<_> = rows.map(|row| row.each_ref().map(|word| expert(word).expect("all are there"))).collect();
        let good = chosen.iter().flatten().all(|&expert| usize::from(expert) < EXPERTS);
        Some(good.then_some(chosen).ok_or_else(|| format!("{:?} says that it chose an expert that cannot be", self.piece)))
    }
}

/// With HONEYPOT_TRACE_LINE: how well the places fit the chat, told every 32 rounds.
#[derive(Default)]
struct Fit {
    rounds: u32,
    missed: usize,
    /// So many had come when the count began.
    came: u64,
    rows: usize,
    since: Option<std::time::Instant>,
}

/// Who works where places are lent.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Works {
    /// It comes to the experts there by their numbers, and to nothing else. Or it does nothing.
    Round,
    /// A chunk of so many rows that all forty layers read one after the other.
    Rows(u32),
    /// A group, or the end of one.
    Everywhere,
}

impl Works {
    /// Where an order has a board work. That may be nowhere, while another one reads.
    fn of(order: &Order, board: usize) -> Self {
        if Loan::of(order, board).is_some() || paired_return(order, board).is_some() {
            return Self::Everywhere;
        }
        match prompt(order, board) {
            Some((p, ..)) if Group::is(p) => Self::Everywhere,
            _ if hands_over(order, board) || matches!(order, Order::See { .. }) => Self::Everywhere,
            Some((p, ..)) => Self::Rows(p.rows.0),
            None => Self::Round,
        }
    }
}

/// The lent places, and those of them in which prompts of up to so many rows work, fewer rows first.
struct Lent {
    all: Vec<u16>,
    short: Vec<(u32, Vec<u16>)>,
    /// Where the chats would have keys if they were longer, and how many words each of them has with all that is in line.
    keys: Vec<Beyond>,
    words: Vec<u32>,
}

impl Lent {
    fn of(&self, works: Works) -> &[u16] {
        let short = match works {
            Works::Round => return &[],
            Works::Rows(rows) => self.short.iter().find(|(most, _)| rows <= *most),
            Works::Everywhere => None,
        };
        short.map_or(&self.all, |(_, places)| places)
    }

    /// A chat gets so far, and what of that is where it had nothing before. `begins`: whoever was in the slot has left it.
    fn grows(&mut self, slot: usize, words: u32, begins: bool) -> Vec<u16> {
        let before = if begins { 0 } else { self.words[slot] };
        self.words[slot] = before.max(words);
        self.keys.iter().filter(|keys| keys.slot == slot && (before..words).contains(&keys.words)).map(|keys| keys.place).collect()
    }

    fn has_keys(&self, place: u16) -> bool {
        self.keys.iter().any(|keys| keys.place == place && keys.words < self.words[keys.slot])
    }
}

struct Board {
    /// Which of the pack's boards.
    at: usize,
    layers: Range<usize>,
    lent: Lent,
    fit: Option<Fit>,
    account: Account,
    rule: Rule,
    stock: Stock,
    line: VecDeque<InLine>,
    /// The last order that works where places are lent, and the last one behind which they were opened again.
    works: u64,
    opened: Option<u64>,
    /// A group's rows or paired key returns still own this board's lent places until the next board finishes with them.
    parked: Parked,
    /// Layer 0's missing experts are already on their way for the next group; keep lent places shut until the next order decides whether it came.
    head_start: bool,
    /// The last order that begins with the cards forgetting who lies in lent places.
    forgets: u64,
    /// Orders with a letter on each card, and those that are through there.
    begun: [u64; CARDS],
    ended: [u64; CARDS],
    /// Warm-up tags have been cleared once behind `Runner::warm`.
    warmed: bool,
    /// What the cards have been told, or have told themselves, with all letters so far: the directory as it was at this version of the stock, and the table of shares.
    known: Vec<i32>,
    version: u64,
    shared: [i32; 3],
    rounds: VecDeque<Running>,
}

pub(crate) struct Keeper {
    at: usize,
    pub(crate) places: Places,
    layers: Range<usize>,
    board: Mutex<Board>,
    words: OnceLock<Mail>,
    /// So many moves are there to be begun, from the start on. None while the cards keep the account.
    offered: AtomicU64,
    /// Up to this one they come beside the processor's work.
    hurried: AtomicU64,
    /// The first round whose choice nobody has looked at, by its piece and one more. None: 0.
    awaited: AtomicU64,
}

impl Keeper {
    /// `at`: which of the pack's boards it is for. `here`: the experts of these layers that have a place at the start, in the order of the places. `least`: a layer keeps so many.
    pub(crate) fn new(at: usize, layers: Range<usize>, here: &[Vec<u16>], places: Places, least: Vec<u16>, slots: usize) -> Self {
        // A layer that has all its experts keeps them: its programs look for no other.
        let least = least.into_iter().zip(here).map(|(least, here)| if here.len() == EXPERTS { EXPERTS as u16 } else { least }).collect();
        let (rule, stock) = (Rule::new(layers.clone(), slots), Stock::new(here, &places, least));
        let known = stock.directory().to_vec();
        // A card runs every kind of pass once before the first order, and that may exchange experts. The first prompt's end says what is there.
        let account = Account::Cards { until: 0, open: true };
        let fit = std::env::var_os("HONEYPOT_TRACE_LINE").map(|_| Fit::default());
        let board = Board {
            at, layers: layers.clone(), lent: Lent { all: places.lent.clone(), short: vec![], keys: places.keys.clone(), words: vec![0; slots] }, fit, account, rule, stock, line: VecDeque::new(), works: 0, opened: None, parked: Parked::None, head_start: false, forgets: 0, begun: [0; CARDS], ended: [0; CARDS], warmed: false, known,
            version: 0, shared: [0; 3], rounds: VecDeque::new(),
        };
        Self { at, places, layers, board: Mutex::new(board), words: OnceLock::new(), offered: AtomicU64::new(0), hurried: AtomicU64::new(0), awaited: AtomicU64::new(0) }
    }

    /// In which lent places prompts of up to so many rows work, fewer rows first. Without this all prompts work in every one.
    pub(crate) fn short(&self, prompts: Vec<(u32, Vec<u16>)>) -> Result<(), String> {
        self.lock()?.lent.short = prompts;
        Ok(())
    }

    /// The board's exchange, once the last card has it.
    pub(crate) fn bind(&self, words: Mail) -> Result<(), String> {
        self.words.set(words).map_err(|_| "a board's exchange came twice")?;
        room::clear_logs(&self.layers, words);
        room::clear_mailbox(words);
        Ok(())
    }

    /// Clear warm-up tags from the board's exchange once warm-up rounds are through.
    pub(crate) fn warmed(&self) -> Result<(), String> {
        let mut board = self.lock()?;
        if board.begun.iter().any(|&b| b > 0) {
            return Err("warmed called after real orders have begun".into());
        }
        if !board.warmed {
            let words = self.words()?;
            room::clear_logs(&self.layers, words);
            room::clear_mailbox(words);
            board.warmed = true;
        }
        Ok(())
    }

    fn words(&self) -> Result<Mail, String> {
        self.words.get().copied().ok_or_else(|| "no exchange for the experts' account".into())
    }

    fn lock(&self) -> Result<MutexGuard<'_, Board>, String> {
        self.board.lock().map_err(|_| "the experts' account failed on another card".into())
    }

    fn offer(&self, board: &Board) {
        let [offered, hurried] = if board.account == Account::Host { board.stock.offered() } else { [0; 2] };
        self.hurried.store(hurried, Relaxed);
        self.offered.store(offered, Release);
        self.awaited.store(board.rounds.front().map_or(0, |round| round.piece.0 + 1), Release);
    }

    /// With the letter of an order, on each card.
    fn begin(&self, card: usize, order: &Order) -> Result<Told, String> {
        let mut board = self.lock()?;
        // The letter is to say what the last round has changed.
        board.hears(self.words()?)?;
        let mut told = board.begin(card, order, self.words()?)?;
        told.void = board.stock.void(card);
        self.offer(&board);
        Ok(told)
    }

    fn ended(&self, card: usize, order: &Order) -> Result<(), String> {
        let mut board = self.lock()?;
        let words = self.words()?;
        let number = board.end(card, order.piece(), words)?;
        if card == 0 && let Some(reading) = Reading::of(order, self.at) {
            board.left(number, &reading, words, order.piece())?;
        }
        self.offer(&board);
        Ok(())
    }

    /// Looks at what a round chose as soon as all of that is there. Until then this costs next to nothing.
    fn thinks(&self) -> Result<(), String> {
        let Some(piece) = self.awaited.load(Acquire).checked_sub(1).map(PieceNo) else { return Ok(()) };
        let words = self.words()?;
        if words[room::log(&self.layers, piece)].last().is_none_or(|word| room::logged(word.load(Acquire), piece).is_none()) {
            return Ok(());
        }
        let mut board = self.lock()?;
        board.hears(words)?;
        self.offer(&board);
        Ok(())
    }
}

impl Board {
    fn begin(&mut self, card: usize, order: &Order, words: Mail) -> Result<Told, String> {
        let number = self.begun[card] + 1;
        if self.last() < number {
            let told = self.settle(order, number, words)?;
            let write = matches!(order, Order::Write { .. });
            let six_layers = crate::round::order_runs_six(order, self.at, &self.layers);
            self.line.push_back(InLine { piece: order.piece(), number, six_layers, write, told, letters: 0 });
        }
        let one = self.line.iter_mut().find(|one| one.number == number).ok_or("a card begins an order that is through")?;
        if one.piece != order.piece() {
            return Err(format!("card {card} begins {:?} where another one has begun {:?}", order.piece(), one.piece));
        }
        self.begun[card] += 1;
        one.letters += 1;
        let told = one.told.clone();
        if usize::from(one.letters) == CARDS {
            one.told = Told::default();
        }
        Ok(told)
    }

    /// The last order that a card has begun.
    fn last(&self) -> u64 {
        self.line.back().map_or(self.ended[0], |last| last.number)
    }

    /// What this order's letter says, the same on all cards.
    fn settle(&mut self, order: &Order, number: u64, words: Mail) -> Result<Told, String> {
        let loan = Loan::of(order, self.at);
        if self.stock.is_loaned() && loan.is_none() {
            return Err(format!("order {:?} arrived on board {} while places are lent", order.piece(), self.at));
        }
        let mut told = Told::default();
        if let Order::Write { rounds, .. } = order {
            self.rounds.push_back(Running { piece: order.piece(), number, slot: rounds[0].slot.0.into(), rows: rounds[0].words.len() });
        }
        let mut works = reaches(order, self.at).map_or(vec![], |(slot, words, begins)| self.lent.grows(slot, words, begins));
        let kind = Works::of(order, self.at);
        if !matches!(kind, Works::Round) {
            self.works = number;
            works.extend(self.lent.of(kind));
        }
        if let Some(last) = paired_return(order, self.at) {
            if self.parked != Parked::Paired {
                return Err(format!("paired return {:?} arrived on board {} without owning its lent places ({:?})", order.piece(), self.at, self.parked));
            }
            if last {
                self.parked = Parked::None;
            }
        } else if hands_over(order, self.at) && self.parked == Parked::Handoff {
            self.parked = Parked::None;
        }
        self.head_start = false;
        let mut new = self.stock.shut(&works, number);
        if !new.is_empty() {
            if self.account != Account::Host {
                // A shorter prompt is in line before it, and what the cards have exchanged for that one is not known here.
                let all: Vec<u16> = self.lent.all.iter().copied().chain(self.lent.keys.iter().map(|keys| keys.place)).collect();
                new.extend(self.stock.shut(&all, number));
                told.forgets = true;
                self.forgets = number;
            }
            told.clears = Some(Arc::new(new));
        }
        if self.account == Account::Host {
            self.stock.show();
            if self.version != self.stock.version() {
                told.directory = self.moved().map(Arc::new);
            }
        }
        match loan {
            Some(Loan::Open) => {
                let loaned = self.stock.lend(PARTNER)?;
                let tables: Vec<[i32; EXPERTS]> = loaned
                    .iter()
                    .enumerate()
                    .map(|(k, places)| partner_table(PARTNER.start + k, places.iter().map(|&p| i32::from(p))))
                    .collect();
                told.loan = Some(Arc::new(tables));
                told.drain = self.stock.has_in_flight();
                self.account = Account::Cards { until: number, open: true };
            }
            Some(Loan::Hold) => {
                if !self.stock.is_loaned() {
                    return Err(format!("paired read {:?} continued on board {} without an open loan", order.piece(), self.at));
                }
                if let Some(reading) = Reading::of(order, self.at)
                    && let Some(new) = reading.begins
                {
                    self.rule.begins(reading.slot, new);
                    told.history = Some(Arc::new(self.rule.told()));
                }
                self.account = Account::Cards { until: number, open: true };
            }
            Some(Loan::Close) => {
                self.stock.return_loan(number)?;
                self.account = Account::Cards { until: number, open: false };
            }
            None => {
                if let Some(reading) = Reading::of(order, self.at) {
                    if reading.parks != Parked::None {
                        self.parked = reading.parks;
                    }
                    self.head_start = reading.head_start;
                    if let Some(new) = reading.begins {
                        self.rule.begins(reading.slot, new);
                        told.history = Some(Arc::new(self.rule.told()));
                    }
                    self.account = Account::Cards { until: number, open: !reading.closes };
                }
            }
        }
        // The cards compute a part of what a round misses, with weights that come by PCIe. While a prompt's experts or many in a hurry come that way the processor has it all.
        let takes = self.account == Account::Host && !self.stock.rushes();
        let shares = if takes { room::shares(words) } else { [0; 3] };
        if std::mem::replace(&mut self.shared, shares) != shares {
            told.shares = Some(shares);
        }
        Ok(told)
    }

    /// What the cards do not know yet of the directory. From now on they do.
    fn moved(&mut self) -> Option<Directory> {
        self.version = self.stock.version();
        let now = self.stock.directory();
        let mut moved = vec![];
        // Most experts stay where they are, and the processor sees sixteen at once that did.
        for (k, (known, now)) in self.known.as_chunks_mut::<16>().0.iter_mut().zip(now.as_chunks::<16>().0).enumerate() {
            if known != now {
                moved.extend((0..16).filter(|&i| known[i] != now[i]).map(|i| ((16 * k + i) as u16, now[i])));
                *known = *now;
            }
        }
        match moved.len() {
            0 => None,
            1..=FEW => Some(Directory::Moved(moved)),
            _ => Some(Directory::Whole(now.to_vec())),
        }
    }

    fn end(&mut self, card: usize, piece: PieceNo, words: Mail) -> Result<u64, String> {
        let next = self.ended[card] + 1;
        let expected = (next <= self.begun[card])
            .then(|| self.line.iter().find(|one| one.number == next))
            .flatten()
            .ok_or_else(|| format!("card {card} ends {piece:?}, which it has not begun"))?;
        if expected.piece != piece {
            return Err(format!("card {card} ends {piece:?} while {:?} is next", expected.piece));
        }
        self.ended[card] += 1;
        let all = *self.ended.iter().min().expect("four cards");
        while self.line.front().is_some_and(|one| one.number <= all) {
            let one = self.line.pop_front().expect("checked");
            if one.six_layers {
                room::clear_turn(one.piece, words);
                if !one.write {
                    // `Order::Write` logs are read and cleared by `Board::hears`; short prompts are not in `self.rounds`.
                    room::clear_log(&self.layers, one.piece, words);
                }
            }
        }
        self.stock.ended(all);
        self.lend();
        Ok(next)
    }

    /// Once everything is through that works in the lent places experts may come there. The host chooses them only now: before, somebody would have to go for each.
    fn lend(&mut self) {
        let through = self.parked == Parked::None && !self.head_start && self.ended.iter().all(|&ended| ended >= self.works);
        if through && self.account == Account::Host && self.opened != Some(self.works) {
            self.opened = Some(self.works);
            if self.stock.open(|place| self.lent.has_keys(place)) {
                self.decide();
            }
        }
    }

    /// Behind a part of a prompt: what the first card has written into the exchange.
    fn left(&mut self, number: u64, reading: &Reading, words: Mail, piece: PieceNo) -> Result<(), String> {
        let [directory, history] = room::left(&self.layers, piece).map(|area| &words[area]);
        if reading.closes {
            self.rule.counted(reading.slot, history.iter().map(|word| word.load(Relaxed)));
        }
        if self.account == (Account::Cards { until: number, open: false }) {
            let places: Vec<i32> = directory.iter().map(|word| word.load(Relaxed) as i32).collect();
            // Another chat's round may be in line already with which the cards forget the lent places.
            self.stock.adopt(&places, self.forgets > number)?;
            (self.known, self.version) = (self.stock.directory().to_vec(), self.stock.version());
            self.account = Account::Host;
            self.lend();
        }
        Ok(())
    }

    fn decide(&mut self) {
        self.stock.decide(&self.rule, self.last() + 1);
    }

    /// The rounds in line, one behind the other, as far as all that they chose is there.
    fn hears(&mut self, words: Mail) -> Result<(), String> {
        while let Some(round) = self.rounds.front() {
            let Some(chosen) = round.chosen(&self.layers, words) else {
                return if round.number <= self.ended[0] { Err(format!("{:?} is through, and what it chose has not come", round.piece)) } else { Ok(()) };
            };
            let (piece, slot, rows, chosen) = (round.piece, round.slot, round.rows, chosen?);
            self.rounds.pop_front();
            // Card 0 has written every word of this round's log and no later round can begin on this lane until `hears` returns.
            room::clear_log(&self.layers, piece, words);
            self.hear(slot, rows, &chosen);
        }
        Ok(())
    }

    fn hear(&mut self, slot: usize, rows: usize, chosen: &[[u16; PICKS]]) {
        if let Some(fit) = &mut self.fit {
            let mut asked: Vec<_> = chosen.iter().enumerate().flat_map(|(k, row)| row.map(|expert| k / rows * EXPERTS + usize::from(expert))).collect();
            asked.sort_unstable();
            asked.dedup();
            fit.missed += asked.iter().filter(|&&expert| self.stock.directory()[expert] == -1).count();
            fit.rounds += 1;
            fit.rows += rows;
            if fit.rounds == 32 {
                let (came, now) = (self.stock.came(), std::time::Instant::now());
                let ms = fit.since.map_or(0., |since| (now - since).as_secs_f32() * 1000. / 32.);
                eprintln!("1214 experts of the last 32 rounds: {:.1} missing and {:.1} brought in each, {:.2} rows in {ms:.1} ms, board {}, shares {:?}", fit.missed as f32 / 32., (came - fit.came) as f32 / 32., fit.rows as f32 / 32., self.at, self.shared.map(i32::to_le_bytes).as_flattened());
                *fit = Fit { came, since: Some(now), ..Fit::default() };
            }
        }
        self.rule.seen(slot, chosen, rows);
        if self.account == Account::Host {
            self.decide();
        }
    }
}

/// The pieces of a quarter, by plane: where in it one begins, and its bytes. The driver brings one in 10 us, and what is in line cannot be held back.
const PIECE: u64 = 256 << 10;
/// Microseconds before the processor's expected answer after which no new piece starts, so the link is clear when the answer comes.
const ANSWER_LEAD_US: u32 = 120;

/// What one card does for the account.
pub(crate) struct Hand {
    keeper: Arc<Keeper>,
    card: usize,
    pool: Pool,
    /// This card's quarters of all the board's experts, as the pack has them.
    panel: Spot,
    /// What has yet to go of the expert that it brings.
    now: VecDeque<(Spot, Spot)>,
    begun: u64,
    given: u64,
    /// At so many copies the next experts are whole.
    whole: VecDeque<u64>,
    /// What a group misses lies in lent places, too, and this says which.
    bank: Option<Bank>,
    /// Partner directories for layers `9..20` on board P when paired reads are enabled.
    partner: [Option<Spot>; 11],
    clears: bool,
}

impl Hand {
    pub(crate) fn new(keeper: Arc<Keeper>, card: usize, pool: Pool, panel: Spot, bank: Option<Bank>) -> Self {
        Self { keeper, card, pool, panel, now: VecDeque::new(), begun: 0, given: 0, whole: VecDeque::new(), bank, partner: [None; 11], clears: false }
    }

    pub(crate) fn set_partner(&mut self, partner: [Spot; 11]) {
        self.partner = partner.map(Some);
    }

    /// Whether the card itself has to forget who lies in lent places.
    pub(crate) fn letter(&mut self, order: &Order, letter: &mut Letter) -> bool {
        let told = self.keeper.begin(self.card, order).unwrap_or_else(|why| panic!("{why}"));
        // Only the account knows whether that is so: this card may be late with its letter, and what it brings then has got a place that was taken back and given away again.
        if told.void && !self.now.is_empty() {
            self.now.clear();
            self.whole.push_back(self.given);
        }
        // Zero the bank's tags only when this order shuts places in which the bank lies:
        //   round            no bank places unless `forgets` shuts an open bank behind a short prompt -> unchanged during a group, zeroed only if open bank places shut
        //   short prompt     front lent places only (not the bank), unless `forgets` shuts all -> unchanged, or zeroed if `forgets` shuts open bank places
        //   group            all lent places including the bank -> zeroed when an open bank shuts before layer 0; unchanged across the group's parts and across a head-start boundary
        //   end of a group   bank is already shut (and stays shut across a head start until the next order decides whether another group came) -> unchanged
        //   next board's     bank stays shut while parked -> unchanged (reopens only after hand-off ends alone)
        //   a picture        all lent places -> zeroed if the bank was open, unchanged if already shut (the tower does not touch the bank)
        // No expert that came between prompts can be taken for a bank quarter: `lend` must open the bank's places before any copy goes there, and shutting them
        // again zeroes the tags so the next `choose` starts empty. Nor the other way round: shutting removes those places from the directory and drains copies
        // (`clears`) before any `BankBring`, and `lend` reopens them only after `account == Host`, `!parked`, and all work in them has ended on all four cards.
        if told.drain {
            self.clears = true;
        }
        if let Some(shut) = told.clears {
            self.clears = true;
            if let Some(bank) = self.bank
                && shut.iter().any(|&place| self.pool.place(place.into()).meets(bank.pool))
            {
                for table in bank.tags() {
                    letter.numbers(table, [0]);
                }
            }
        }
        if let Some(loan) = told.loan {
            for (spot, table) in self.partner.iter().zip(loan.iter()) {
                letter.apart();
                letter.numbers(spot.expect("partner directory for paired loan"), table.iter().copied());
            }
        }
        match told.directory.as_deref() {
            Some(Directory::Moved(moved)) => moved.iter().for_each(|&(expert, place)| {
                letter.apart();
                letter.numbers(self.pool.directory().part(4 * u64::from(expert), 4), [place]);
            }),
            Some(Directory::Whole(places)) => letter.numbers(self.pool.directory(), places.iter().copied()),
            None => (),
        }
        if let Some(history) = told.history {
            letter.numbers(self.pool.history(), history.iter().map(|&worth| worth as i32));
        }
        if let Some(shares) = told.shares {
            letter.numbers(self.pool.shares(), shares);
        }
        told.forgets
    }

    /// Where experts stay in lent places beside this work. Of the places for a chat's keys all, for which of them has some is not seen in a launch.
    pub(crate) fn beside(&self, works: Works) -> Result<Vec<Spot>, String> {
        self.beside_places(works, true)
    }

    /// Only the prompt-scratch lent places that stay beside this work (excluding `Beyond` key places).
    pub(crate) fn beside_scratch(&self, works: Works) -> Result<Vec<Spot>, String> {
        self.beside_places(works, false)
    }

    fn beside_places(&self, works: Works, with_keys: bool) -> Result<Vec<Spot>, String> {
        let lent = &self.keeper.lock()?.lent;
        let works = lent.of(works);
        let mut places: Vec<u16> = lent.all.iter().filter(|place| !works.contains(place)).copied().collect();
        if with_keys {
            places.extend(lent.keys.iter().map(|keys| keys.place));
        }
        places.sort_unstable();
        let mut spans: Vec<Spot> = vec![];
        for place in places.into_iter().map(|place| self.pool.place(place.into())) {
            match spans.last_mut() {
                Some(last) if last.end() == place.at => last.bytes += place.bytes,
                _ => spans.push(place),
            }
        }
        Ok(spans)
    }

    /// The lent places that meet these spots.
    pub(crate) fn met(&self, spots: &[Spot]) -> Vec<u16> {
        let meets = |place: Spot| spots.iter().any(|spot| spot.meets(place));
        self.keeper.places.lent.iter().copied().filter(|&place| meets(self.pool.place(place.into()))).collect()
    }

    /// Whether the last letter was of an order that works where copies may still be on their way to.
    pub(crate) fn clears(&mut self) -> bool {
        std::mem::take(&mut self.clears)
    }

    /// Behind part of a prompt the first card copies the directory and how much each expert is used to the exchange. `turn`: the order's place there.
    pub(crate) fn tell(&self, turn: u64, mail: Spot) -> [Step; 2] {
        let [directory, history] = room::left(&self.keeper.layers, PieceNo(turn)).map(|area| mail.part(4 * area.start as u64, 4 * area.len() as u64));
        [Step::Copy { to: directory, from: self.pool.directory() }, Step::Copy { to: history, from: self.pool.history() }]
    }

    pub(crate) fn warmed(&self) -> Result<(), String> {
        self.keeper.warmed()
    }

    pub(crate) fn ended(&self, order: &Order) -> Result<(), String> {
        self.keeper.ended(self.card, order)
    }

    /// While a round is under way the first card's thread looks at what it chose, once that is there, and says who comes and who goes. The next letter needs that; if nobody has
    /// done it by then whoever writes it does.
    pub(crate) fn thinks(&self) -> Result<(), String> {
        if self.card == 0 { self.keeper.thinks() } else { Ok(()) }
    }

    pub(crate) fn carry(&mut self, through: u64, between: bool) -> Result<Carry, String> {
        while self.whole.pop_front_if(|at| *at <= through).is_some() {
            self.keeper.lock()?.stock.landed(self.card);
        }
        let offered = self.keeper.offered.load(Acquire);
        if offered == 0 {
            // A prompt is read, and the link is for what that misses. What has begun goes on behind it.
            return Ok(Carry::Nothing);
        }
        if between {
            return Ok(Carry::Later);
        }
        while self.now.is_empty() {
            if offered <= self.begun {
                return Ok(Carry::Nothing);
            }
            let Some(it) = self.keeper.lock()?.stock.take(self.card) else { return Ok(Carry::Later) };
            self.begun += 1;
            if it.void {
                self.whole.push_back(self.given);
            } else {
                self.now = self.pieces(it);
            }
        }
        // An expert that is in a hurry comes also while the processor is at work, but nothing is to be in line when the answer is there.
        let hurries = self.begun <= self.keeper.hurried.load(Relaxed);
        match Link::of(self.keeper.words()?) {
            Link::Free => (),
            Link::Work(left) if hurries && left > ANSWER_LEAD_US => (),
            Link::Work(_) | Link::Answer => return Ok(Carry::Later),
        }
        let (to, from) = self.now.pop_front().expect("an expert has pieces");
        self.given += 1;
        if self.now.is_empty() {
            self.whole.push_back(self.given);
        }
        Ok(Carry::Copy { to, from })
    }

    fn pieces(&self, it: Move) -> VecDeque<(Spot, Spot)> {
        let (layer, expert) = (it.expert as usize / EXPERTS, u64::from(it.expert) % EXPERTS as u64);
        let source = self.panel.part(layer as u64 * LAYER as u64, LAYER as u64);
        let planes = crate::places::planes(expert, source, self.pool.place(it.place.into()));
        let cut = |(to, from): (Spot, Spot)| (0..to.bytes).step_by(PIECE as usize).map(move |at| {
            let bytes = PIECE.min(to.bytes - at);
            (to.part(at, bytes), from.part(at, bytes))
        });
        planes.into_iter().flat_map(cut).collect()
    }
}

#[cfg(test)]
mod on_a_plan;
#[cfg(test)]
mod tests;
