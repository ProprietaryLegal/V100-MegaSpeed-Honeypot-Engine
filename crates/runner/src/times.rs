// SPDX-License-Identifier: Apache-2.0
//! HONEYPOT_TRACE_LINE: when each round of writing and each part of a prompt began and ended on each card while others are in line. It waits for nothing, so
//! they take the time they always take.
use card::{Card, Done, Queue, Stamp, stands};
use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};
use units::{CardNo, PieceNo};

/// A set of stamps comes back so many rounds later. By then the card is long through with it.
const SETS: usize = 8;

struct Seen {
    what: &'static str,
    piece: PieceNo,
    /// So many were in line before it.
    before: usize,
    /// The host took the order, had its letter ready, had it all in line, and saw its end.
    host: [Duration; 4],
}

struct Set<'id> {
    /// The queue comes to its letter; its layers are done; its answer is there.
    card: [Stamp<'id>; 3],
    seen: Option<Seen>,
}

pub(crate) struct Times<'id> {
    me: CardNo,
    zero: Stamp<'id>,
    sets: Vec<Set<'id>>,
    next: usize,
}

/// One clock for all threads of the program.
pub fn clock() -> Duration {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}

impl<'id> Times<'id> {
    pub(crate) fn new(card: &Card<'id>, me: CardNo, main: &Queue<'id>) -> Done<Self> {
        let stamps = || Ok([card.stamp()?, card.stamp()?, card.stamp()?]);
        let sets = (0..SETS).map(|_| Ok(Set { card: stamps()?, seen: None })).collect::<Done<_>>()?;
        let zero = card.stamp()?;
        main.look(&zero)?;
        Ok(Self { me, zero, sets, next: 0 })
    }

    /// A first run: the host had it all in line so long after all cards met, and the card was through with it so long after. `calls`: when each step of a pass was
    /// in line. The three that held the host longest are named.
    pub(crate) fn first(&mut self, shape: &impl std::fmt::Debug, [met, sent, end]: [Duration; 3], calls: &[(&'static str, Duration)]) {
        stands::record(format_args!("line-first {} sent {} end {} {shape:?}", self.me.0, (sent - met).as_micros(), (end - met).as_micros()));
        let mut held: Vec<_> = calls.windows(2).enumerate().map(|(n, two)| ((two[1].1 - two[0].1).as_micros(), n, two[1].0)).collect();
        held.sort_by(|a, b| b.cmp(a));
        for (micros, n, name) in held.into_iter().take(3) {
            stands::record(format_args!("line-first-call {} {micros} step {n} {name}", self.me.0));
        }
    }

    pub(crate) fn begins(&mut self, main: &Queue<'id>, what: &'static str, piece: PieceNo, before: usize, taken: Duration) -> Done {
        let set = &mut self.sets[self.next];
        set.seen = Some(Seen { what, piece, before, host: [taken, clock(), Duration::ZERO, Duration::ZERO] });
        main.look(&set.card[0])
    }

    pub(crate) fn placed(&mut self, main: &Queue<'id>, back: &Queue<'id>) -> Done {
        let set = &mut self.sets[self.next];
        self.next = (self.next + 1) % SETS;
        main.look(&set.card[1])?;
        back.look(&set.card[2])?;
        set.seen.as_mut().expect("a round that began").host[2] = clock();
        // This order is on its way. What the next set knows of one long over is read now, before it is needed.
        let set = &mut self.sets[self.next];
        if let Some(Seen { what, piece, before, host }) = set.seen.take() {
            let [letter, layers, answer] = [0, 1, 2].map(|k| set.card[k].since(&self.zero).map(|t| t.as_micros()));
            let [taken, put, sent, end] = host.map(|t| t.as_micros());
            stands::record(format_args!("line-{what} {} {} before {before} host {taken} {put} {sent} {end} card {} {} {}", piece.0, self.me.0, letter?, layers?, answer?));
        }
        Ok(())
    }

    pub(crate) fn ends(&mut self, piece: PieceNo) {
        if let Some(seen) = self.sets.iter_mut().filter_map(|set| set.seen.as_mut()).find(|seen| seen.piece == piece) {
            seen.host[3] = clock();
        }
    }
}
