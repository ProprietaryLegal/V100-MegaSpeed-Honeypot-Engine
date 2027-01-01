// SPDX-License-Identifier: Apache-2.0
//! The queue on which the experts that a prompt's group misses come, beside everything else.
//!
//! The card names them (`BankChoose`, `BankRest`), and this thread has the copy engine send for them. MEASURED, 2026-12-30, on four V100s that share
//! 26.6 GB/s to the host: a program that copies gets 21.7 of them while the card computes, and for its whole time takes most of the card's memory
//! from whatever runs beside it. The copy engine gets 26.5 and costs the others 2 %.
use super::{PLANES, *};
use card::{Event, Pair};
use doors::Launch;
use doors::experts::BankBring;
use std::cell::RefCell;
use std::ops::Range;

const EXPERTS: u64 = 384;

/// So many different lists (places/bank.rs of the model has ten for each of two layers), each on a page of the host.
const LISTS: usize = 20;
const PAGE: usize = 4096;

pub(super) struct Beside<'id> {
    queue: Queue<'id>,
    /// The main queue is through with the places that the next copies go to.
    free: Event<'id>,
    /// Gate and up have come, down has come.
    come: [Event<'id>; 2],
    /// What the choices say, as the host sees it, and when each is told.
    said: HostBlock<'id>,
    told: Vec<Event<'id>>,
    /// Where the card writes them, in the order in which they first came.
    lists: RefCell<Vec<Spot>>,
}

impl<'id> Beside<'id> {
    pub(super) fn new(card: &Card<'id>) -> Done<Self> {
        Ok(Self {
            queue: card.queue(1, 0)?,
            free: card.event()?,
            come: [card.event()?, card.event()?],
            said: card.host_block(LISTS * PAGE)?,
            told: (0..LISTS).map(|_| card.event()).collect::<Done<_>>()?,
            lists: RefCell::default(),
        })
    }

    pub(super) fn come(&self, half: usize) -> &Event<'id> {
        &self.come[half]
    }

    pub(super) fn after(&self, event: &Event<'id>) -> Done {
        self.queue.after(event)
    }

    pub(super) fn finish(&self, limit: Duration) -> Done {
        self.queue.finish(limit)
    }

    /// `graphs::put` for a step of a pass over a prompt.
    pub(super) fn put(
        &self,
        kernels: &Kernels,
        ground: &Ground<'id>,
        main: &Queue<'id>,
        step: &Step,
        before_copy: impl FnOnce(Spot, u64, Range<usize>) -> Done,
    ) -> Done {
        let Step::Run(launch) = step else { return graphs::put(kernels, ground, main, step) };
        match launch {
            Launch::ExpertsBankBring(d) => return self.send_for(ground, main, d, before_copy),
            Launch::ExpertsBankGate(_) => main.after(&self.come[0])?,
            Launch::ExpertsBankDown(_) => main.after(&self.come[1])?,
            _ => (),
        }
        graphs::put(kernels, ground, main, step)?;
        match launch {
            Launch::ExpertsBankChoose(d) => self.tell(ground, main, d.arrivals),
            Launch::ExpertsBankRest(d) => self.tell(ground, main, d.arrivals),
            _ => Ok(()),
        }
    }

    fn tell(&self, ground: &Ground<'id>, main: &Queue<'id>, list: Spot) -> Done {
        let mut lists = self.lists.borrow_mut();
        let k = lists.iter().position(|&of| of == list).unwrap_or(lists.len());
        if k == lists.len() {
            lists.push(list);
        }
        let to = self.said.place().part((k * PAGE) as u64, list.bytes).filter(|_| list.bytes <= PAGE as u64);
        main.copy(to.ok_or_else(|| Fault::refused("more lists of experts than the host has room for"))?, ground.place(list)?)?;
        main.set(&self.told[k])
    }

    fn send_for(
        &self,
        ground: &Ground<'id>,
        main: &Queue<'id>,
        d: &BankBring,
        before_copy: impl FnOnce(Spot, u64, Range<usize>) -> Done,
    ) -> Done {
        d.check().map_err(Fault::refused)?;
        let k = self.lists.borrow().iter().position(|&of| of == d.arrivals).ok_or_else(|| Fault::refused("experts are sent for that nobody chose"))?;
        // The step stands where the card has work left for the time that this takes.
        self.told[k].finish(START)?;
        let word = |n: usize| self.said.word(k * PAGE / 4 + n);
        let count = word(0) as usize;
        if count > EXPERTS as usize {
            return Err(Fault::refused(format!("a choice of {count} experts")));
        }
        let arrivals: Vec<_> = (0..count).map(|i| [2 + 2 * i, 3 + 2 * i].map(|n| u64::from(word(n)))).collect();
        let halves = match d.half {
            0 => 0..1,
            1 => 1..2,
            _ => 0..2,
        };
        let copies = copies(d, &arrivals, halves.clone())?;
        if copies.is_empty() {
            return Ok(());
        }
        before_copy(d.pool, d.width as u64, halves.clone())?;
        if d.behind == 1 {
            main.set(&self.free)?;
            self.queue.after(&self.free)?;
        }
        let pairs = copies.iter().map(|(to, from)| Ok((ground.place(*to)?, ground.place(*from)?))).collect::<Done<Vec<Pair>>>()?;
        self.queue.copies(&pairs)?;
        halves.into_iter().try_for_each(|half| self.queue.set(&self.come[half]))
    }
}

/// The same as kernels/experts/bank.cuh, bring: neighbours that go to neighbouring places go together.
fn copies(d: &BankBring, arrivals: &[[u64; 2]], halves: std::ops::Range<usize>) -> Done<Vec<(Spot, Spot)>> {
    let width = d.width as u64;
    if arrivals.len() as u64 > width || arrivals.iter().any(|&[expert, place]| expert >= EXPERTS || place >= width) {
        return Err(Fault::refused(format!("{} arrivals in a bank of {width}: {arrivals:?}", arrivals.len())));
    }
    let mut out = vec![];
    for plane in 2 * halves.start..2 * halves.end {
        let (before, size) = (PLANES[..plane].iter().sum::<u64>(), PLANES[plane]);
        for run in arrivals.chunk_by(|a, b| a.map(|n| n + 1) == *b) {
            let ([expert, place], bytes) = (run[0], run.len() as u64 * size);
            out.push((d.pool.part(before * width + place * size, bytes), d.source.part(before * EXPERTS + expert * size, bytes)));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doors::On;

    #[test]
    fn neighbours_travel_together_and_every_byte_goes_where_the_programs_look_for_it() {
        const QUARTER: u64 = 4_538_368;
        assert_eq!(PLANES.iter().sum::<u64>(), QUARTER);
        let spot = |on, at, bytes| Spot { on, at, bytes };
        let d = BankBring {
            status: spot(On::Here, 0, 4), half: 2, behind: 0, width: 5, arrivals: spot(On::Here, 8, 3080),
            source: spot(On::Host, 0, 384 * QUARTER), pool: spot(On::Here, 1 << 20, 5 * QUARTER),
        };
        // Experts 7, 8 and 9 go to places 1, 2 and 4: two of them are neighbours on both sides.
        let sent = [[7, 1], [8, 2], [9, 4]];
        let all = copies(&d, &sent, 0..2).unwrap();
        assert_eq!(all.len(), 2 * 4);
        let up = |n: u64| (1 << 20) + n * 2_949_120;
        assert_eq!(all[0], (spot(On::Here, up(1), 2 * 2_949_120), spot(On::Host, 7 * 2_949_120, 2 * 2_949_120)));
        assert_eq!(all[1], (spot(On::Here, up(4), 2_949_120), spot(On::Host, 9 * 2_949_120, 2_949_120)));
        // Down lies behind all gates and ups of its side: 3,022,848 bytes for each of 5 and of 384.
        assert_eq!(all[4], (spot(On::Here, (1 << 20) + 5 * 3_022_848 + 1_474_560, 2 * 1_474_560), spot(On::Host, 384 * 3_022_848 + 7 * 1_474_560, 2 * 1_474_560)));
        assert_eq!([copies(&d, &sent, 0..1).unwrap(), copies(&d, &sent, 1..2).unwrap()].concat(), all);
        assert!(copies(&d, &[[384, 0]], 0..2).is_err() && copies(&d, &[[0, 5]], 0..2).is_err());
    }
}
